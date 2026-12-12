"""Release-level tests use synthetic inputs and never start a model server."""

import json
import tempfile
import unittest
from pathlib import Path

from clinical_skill_loop.agent.skills import snapshot
from clinical_skill_loop.data.archive import sha256_file
from clinical_skill_loop.experiments.config import load_config
from scripts.evaluation.clinical_cost import price, summarize
from scripts.evaluation.clinical_cost_prices import MAP, RATES, reduce_codes
from scripts.paper import CUTOFFS, EVAL, TRAIN, eval_commands, frozen_snapshot, parser, train_commands


def command(*args):
    return parser().parse_args(
        [*args, "synthetic.zip", "--manifest", "server.json", "--output", "runs/synthetic", "--dry-run"]
    )


class PaperTests(unittest.TestCase):
    def test_student_conditions_bind_the_prompt_and_the_feedback(self):
        modes = (
            "trajectory-only",
            "score-only-trajectory",
            "score-gold-trajectory",
            "score-gold-guideline-trajectory",
            "score-gold-trajectory",
        )
        for student in ("gemma", "qwen"):
            for i, mode in enumerate(modes, start=1):
                flags = ["--teacher-manifest", "teacher.json"] if i == 5 else []
                args = command("train", f"F{i}", "--student", student, *flags)
                train, audit = train_commands(args)
                for option in ("--config", "--feedback-config"):
                    cfg = load_config(Path(train[train.index(option) + 1]))
                    self.assertIn(student, cfg.agent.model.lower())
                self.assertEqual(mode, train[train.index("--feedback-mode") + 1])
                self.assertEqual("--teacher-config" in train, i == 5)
                self.assertNotIn("--reflection-endpoint", train)
                self.assertEqual(train[train.index("--stop-after") + 1], 250)
                self.assertIn(TRAIN, train)
                self.assertIn("--partial", audit)

    def test_teacher_editing_uses_a_different_model_without_advice(self):
        for condition in ("F1", "F2", "F3"):
            train, _ = train_commands(
                command("train", condition, "--teacher-edits", "--teacher-manifest", "teacher.json")
            )
            cfg = load_config(Path(train[train.index("--feedback-config") + 1]))
            self.assertIn("Qwen3.8", cfg.agent.model)
            self.assertNotIn("--teacher-config", train)
            self.assertIn("--reflection-endpoint", train)
        with self.assertRaises(ValueError):
            train_commands(command("train", "F5"))
        with self.assertRaises(ValueError):
            train_commands(command("train", "F4", "--teacher-edits", "--teacher-manifest", "x"))

    def test_empty_baseline_has_no_snapshot(self):
        evaluate, audit = eval_commands(command("evaluate", "--empty"))
        self.assertNotIn("--skills-snapshot", evaluate)
        self.assertIn(EVAL, evaluate)
        self.assertIn(EVAL, audit)

    def test_checkpoint_uses_published_version_and_rejects_a_changed_skill(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dest = root / "skills/v2"
            dest.parent.mkdir()
            seed = root / "seed"
            seed.mkdir()
            (seed / "SKILL.md").write_text("Synthetic")
            digest = snapshot(seed, dest)["tree_sha256"]
            (root / "manifest.json").write_text("{}")
            (root / "audit.json").write_text(
                json.dumps(
                    {
                        "verified_training_cases": 250,
                        "manifest_sha256": sha256_file(root / "manifest.json"),
                    }
                )
            )
            (root / "checkpoints.json").write_text(
                json.dumps([{"training_cases": n, "version": 2, "tree_sha256": digest} for n in CUTOFFS])
            )
            for n in CUTOFFS:
                self.assertEqual(frozen_snapshot(root, n), dest)
            (dest / "skills/SKILL.md").write_text("Different")
            with self.assertRaises(ValueError):
                frozen_snapshot(root, 250)


def call(name, **args):
    return {"type": "tool/call", "data": {"name": "mcp__clinical__" + name, "arguments": args}}


class CostTests(unittest.TestCase):
    def test_prices_and_deduplication(self):
        for codes in MAP.values():
            self.assertTrue(set(codes).issubset(RATES))
        self.assertEqual(reduce_codes({"80053", "80076"}), {"80053", "82248"})
        lab = call("laboratory_tests", tests=["CBC", "complete blood count", "unmapped"])
        exam = call("physical_examination")
        row = price([exam, exam, lab, lab, exam])
        self.assertEqual(row["visit_usd"], 600)
        self.assertEqual(row["unpriced_lab_names"], 2)
        self.assertAlmostEqual(row["lab_usd"], 2 * RATES["85025"])

    def test_aggregate_keeps_attempts_with_no_actions_and_checks_event_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "manifest.json").write_text(json.dumps({"partition": "holdout", "cases": [{}, {}]}))
            hashes = {}
            for index, events in enumerate([[], [call("imaging", region="abdomen", modality="CT")]]):
                name = f"cases/{index:04d}/events.jsonl"
                path = root / name
                path.parent.mkdir(parents=True)
                path.write_text("".join(json.dumps(e) + "\n" for e in events))
                hashes[name] = sha256_file(path)
            (root / "audit.json").write_text(
                json.dumps(
                    {
                        "verified_cases": 2,
                        "artifact_sha256": hashes,
                        "manifest_sha256": sha256_file(root / "manifest.json"),
                    }
                )
            )
            result = summarize(root)
            self.assertEqual(result["mean_per_attempt"]["total_usd"], 300 + 325 / 2)
            path.write_text("")
            with self.assertRaises(ValueError):
                summarize(root)
