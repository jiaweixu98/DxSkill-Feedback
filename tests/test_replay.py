"""Behavioral-gate selection, acceptance, recovery, and isolation invariants."""

import json
import hashlib
import shutil
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

from clinical_skill_loop.agent.settings import HarnessSettings
from clinical_skill_loop.agent.settings import render_prompt
from clinical_skill_loop.agent.patch import baseline_patch, ALLOWED_TOOLS
from clinical_skill_loop.agent.skills import snapshot
from clinical_skill_loop.learning.replay import ReplayConfig, run_gate, select_positions
from clinical_skill_loop.evaluation.replay import audit_gate


class ReplayTests(unittest.TestCase):
    def test_selection_never_sees_current_future_or_labels(self):
        config = ReplayConfig()
        self.assertEqual(select_positions(0, config), [])
        self.assertEqual(select_positions(3, config), [0, 1, 2])
        for position in (8, 9, 50, 250):
            selected = select_positions(position, config)
            self.assertEqual(len(selected), min(position, 8))
            self.assertEqual(len(set(selected)), len(selected))
            self.assertTrue(all(0 <= i < position for i in selected))
            self.assertEqual(selected, select_positions(position, config))
        self.assertNotEqual(select_positions(250, config), select_positions(250, replace(config, selection_seed=2)))

    def test_configuration_rejects_unknown_or_invalid_rules(self):
        for kwargs in ({"setting": "unknown"}, {"buffer_size": 0}, {"repetitions": True}, {"selection_seed": -1}):
            with self.assertRaises(ValueError):
                ReplayConfig(**kwargs)

    def setup_run(self, root, outcomes):
        empty = root / "empty"
        empty.mkdir()
        parent = root / "parent"
        snapshot(empty, parent)
        source = root / "source"
        source.mkdir()
        (source / "rule.md").write_text("Synthetic rule")
        candidate = root / "candidate"
        snapshot(source, candidate)
        calls = []
        def runner(observations, directory, endpoint, settings, prompt, skill_source):
            directory.mkdir(parents=True)
            condition = skill_source.parent.name
            calls.append((observations, condition, endpoint))
            digest = json.loads((skill_source.parent / "manifest.json").read_text())["tree_sha256"]
            outcome = outcomes[condition]
            result = {"status": outcome.get("status", "completed"), "endpoint": endpoint,
                      "session_id": str(directory),
                      "skill_hash_before": digest, "skill_hash_after": digest,
                      "final_response": json.dumps({"diagnosis": outcome.get("diagnosis", "appendicitis"), "treatment": "Synthetic"}),
                      "elapsed_seconds": 1, "usage": {"inputTokens": 5, "outputTokens": 2},
                      **{k: v for k, v in outcome.items() if k == "error_type"}}
            (directory / "result.json").write_text(json.dumps(result))
            snapshot(skill_source, directory / "skills-before")
            snapshot(skill_source, directory / "skills-after")
            (directory / "prompt.md").write_text(render_prompt(prompt, settings))
            (directory / "patch.yml").write_text(json.dumps(baseline_patch(directory, endpoint, settings, prompt)))
            tools = [{"name": name} for name in sorted(ALLOWED_TOOLS)]
            (directory / "tools.json").write_text(json.dumps(tools))
            events = [{"type": "request/header", "data": {"header": {"tools": tools}}},
                      {"type": "assistant/message", "data": {"message": {"content": [{"type": "text", "text": result["final_response"]}]}}}]
            (directory / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events))
            return result
        kwargs = dict(config=ReplayConfig(buffer_size=2), position=3,
                      training_cases=[{"admission_id": i, "pathology": "appendicitis"} for i in range(4)],
                      parent=parent, candidate=candidate, repository=SimpleNamespace(get=lambda admission: admission),
                      settings=HarnessSettings(), prompt="Synthetic",
                      endpoints=["http://127.0.0.1:8001/v1", "http://127.0.0.1:8002/v1"], runner=runner)
        return kwargs, calls

    def test_regression_rejected_and_resume_reuses_completed_sessions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            kwargs, calls = self.setup_run(root, {"parent": {}, "candidate": {"diagnosis": "pancreatitis"}})
            result = run_gate(root / "gate", **kwargs)
            self.assertFalse(result["accepted"])
            self.assertEqual(result["correct"], {"parent": 4, "candidate": 0})
            self.assertEqual(len(calls), 8)
            self.assertTrue(all(call[0] < 3 for call in calls))
            self.assertEqual(result["usage"]["inputTokens"], 40)
            again = run_gate(root / "gate", **kwargs)
            self.assertEqual(again["sessions"], result["sessions"])
            self.assertEqual(len(calls), 8)
            with self.assertRaises(RuntimeError):
                run_gate(root / "gate", **{**kwargs, "prompt": "Changed"})

    def test_ties_pass_but_incomplete_answers_are_not_correct(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            kwargs, _ = self.setup_run(root, {"parent": {"status": "incomplete"}, "candidate": {"status": "incomplete"}})
            result = run_gate(root / "gate", **kwargs)
            self.assertTrue(result["accepted"])
            self.assertEqual(result["correct"], {"parent": 0, "candidate": 0})

    def test_first_case_and_identical_libraries_skip_without_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            kwargs, calls = self.setup_run(root, {"parent": {}, "candidate": {}})
            first = run_gate(root / "first", **{**kwargs, "position": 0})
            self.assertEqual(first["skipped"], "no-earlier-training-patients")
            same = run_gate(root / "same", **{**kwargs, "candidate": kwargs["parent"]})
            self.assertEqual(same["skipped"], "unchanged-library")
            self.assertEqual(calls, [])

    def test_infrastructure_error_halts_instead_of_publishing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            kwargs, _ = self.setup_run(root, {"parent": {"status": "error", "error_type": "ConnectionError"}, "candidate": {}})
            with self.assertRaises(RuntimeError):
                run_gate(root / "gate", **kwargs)
            self.assertFalse((root / "gate/decision.json").exists())

    def test_audit_recomputes_scores_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            kwargs, _ = self.setup_run(root, {"parent": {}, "candidate": {"diagnosis": "pancreatitis"}})
            step_root = root / "steps/0003"
            decision = run_gate(step_root / "replay", **kwargs)
            shutil.copytree(kwargs["parent"], root / "skills/v0")
            attempt = step_root / "reflection/attempts/attempt-0001/snapshot"
            shutil.copytree(kwargs["candidate"], attempt)
            (step_root / "reflection/selected.json").write_text(json.dumps({"validation_id": "attempt-0001"}))
            (root / "solve-prompt.md").write_text(kwargs["prompt"])
            manifest = {"update_gate": asdict(kwargs["config"]), "cases": kwargs["training_cases"],
                        "settings": asdict(kwargs["settings"]), "replay_endpoints": kwargs["endpoints"],
                        "prompt_sha256": hashlib.sha256(kwargs["prompt"].encode()).hexdigest()}
            step = {"position": 3, "version_before": 0, "update_status": "rejected",
                    "replay_gate": {"accepted": False, "correct": decision["correct"]}}
            self.assertEqual(audit_gate(root, manifest, step), 8)
            shared_sessions = set()
            self.assertEqual(audit_gate(root, manifest, step, seen_sessions=shared_sessions), 8)
            self.assertEqual(len(shared_sessions), 8)
            with self.assertRaisesRegex(ValueError, "duplicate session"):
                audit_gate(root, manifest, step, seen_sessions=shared_sessions)
            decision["sessions"][0]["correct"] = not decision["sessions"][0]["correct"]
            (step_root / "replay/decision.json").write_text(json.dumps(decision))
            with self.assertRaisesRegex(ValueError, "recomputed score"):
                audit_gate(root, manifest, step)


if __name__ == "__main__":
    unittest.main()
