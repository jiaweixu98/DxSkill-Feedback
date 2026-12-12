"""A real reflection session repairs a rejected candidate and submits its retry."""

import importlib.util
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from clinical_skill_loop.agent.settings import HarnessSettings
from clinical_skill_loop.learning.reflection import reflect
from clinical_skill_loop.learning.library import apply_proposal, publish
from clinical_skill_loop.agent.skills import snapshot
from clinical_skill_loop.agent.harness import run_case
from harness_sync import wait_for_tool_result
from test_clinical import synthetic_case
from clinical_skill_loop.learning.feedback import loaded_native_skills


@unittest.skipUnless(importlib.util.find_spec("deepseek_harness"), "Install the baseline extra")
class ReflectionIntegrationTests(unittest.TestCase):
    def test_agent_receives_failure_repairs_and_submits_validated_skill(self):
        self.run_reflection("score-gold-trajectory")

    def test_guideline_uses_native_skills_and_does_not_leak_into_diagnosis(self):
        self.run_reflection("score-gold-guideline-trajectory")

    def test_score_only_hides_gold_from_initial_message_and_both_feedback_tools(self):
        self.run_reflection("score-only-trajectory")

    def test_trajectory_only_hides_score_and_gold_from_real_model_requests(self):
        self.run_reflection("trajectory-only")

    def test_gemma_explicit_schema_uses_native_skills(self):
        self.run_reflection("score-only-trajectory", model="google/gemma-4-12B-it")

    def run_reflection(self, feedback_mode, model="synthetic"):
        requests = []
        final_response = "Repaired and submitted the skill."
        proposal = {"changes": [
            {"action": "upsert", "name": "synthetic-retry", "description": "Use for synthetic testing",
             "body": "UPDATED_SKILL_BODY " + "x" * 33000}]}
        actions = [
            ("read_case", {"position": 0, "offset": 0}), ("list_history", {}),
            ("validate_skills", {"proposal": proposal}),
            ("skill", {"name": "synthetic-retry"}),
            ("validate_skills", {"proposal": proposal}),
            ("submit_skills", {"validation_id": "attempt-0002"}),
        ]

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                step = len(requests)
                requests.append(payload)
                if step < len(actions):
                    name, arguments = actions[step]
                    if step and actions[step - 1][0] == "skill":
                        wait_for_tool_result(root / "reflection", payload["messages"][-1]["tool_call_id"])
                    delta = {"role": "assistant", "tool_calls": [{"index": 0, "id": f"call_{step}",
                             "type": "function", "function": {"name": name if name == "skill" else "mcp__feedback__" + name,
                             "arguments": json.dumps(arguments)}}]}
                    finish = "tool_calls"
                else:
                    delta, finish = {"role": "assistant", "content": final_response}, "stop"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for content, reason in [(delta, None), ({}, finish)]:
                    chunk = {"id": "reflection-test", "object": "chat.completion.chunk", "created": 1,
                             "model": "synthetic", "choices": [{"index": 0, "delta": content, "finish_reason": reason}]}
                    self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")

            def log_message(self, *_args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                case, library = root / "case", root / "library"
                case.mkdir()
                empty = root / "empty"; empty.mkdir()
                apply_proposal(empty, library, {"changes": [
                    {"action": "upsert", "name": "synthetic-retry", "description": "Visible catalog summary",
                     "body": "PRIVATE_OLD_SKILL_BODY"},
                    {"action": "upsert", "name": "unrelated-skill", "description": "Unrelated catalog summary",
                     "body": "UNRELATED_BODY_MUST_NOT_BE_LOADED"}]})
                before = snapshot(library, root / "original")
                original = {"expected_label": "SECRET_GOLD_SENTINEL", "score": {"correct": False},
                            "future_gold_field": "SECRET_GOLD_SENTINEL", "final_response": "My own diagnosis"}
                if feedback_mode == "score-gold-guideline-trajectory":
                    original["expected_label"] = "appendicitis"
                (case / "prediction.json").write_text(json.dumps(original))
                (case / "trajectory.json").write_text("Synthetic full trajectory")
                result = reflect(root / "reflection", f"http://127.0.0.1:{server.server_port}/v1",
                                 HarnessSettings(model=model, reasoning_effort=None),
                                 "Synthetic reflection", [case], library, feedback_mode=feedback_mode)
                self.assertEqual(result["status"], "completed", result)
                attempts = root / "reflection/attempts"
                first = json.loads((attempts / "attempt-0001/validation.json").read_text())
                second = json.loads((attempts / "attempt-0002/validation.json").read_text())
                self.assertEqual(first["status"], "failed", first)
                self.assertIn("Load existing skills", first["error"])
                self.assertEqual(second["status"], "passed", second)
                self.assertEqual(json.loads((root / "reflection/selected.json").read_text())["validation_id"], "attempt-0002")
                self.assertIn("Load existing skills", json.dumps(requests))
                self.assertIn("Visible catalog summary", json.dumps(requests[0]))
                self.assertIn("Unrelated catalog summary", json.dumps(requests[0]))
                self.assertIn("Current library: 2 skills", json.dumps(requests[0]))
                self.assertNotIn("PRIVATE_OLD_SKILL_BODY", json.dumps(requests[0]))
                self.assertIn("PRIVATE_OLD_SKILL_BODY", json.dumps(requests))
                self.assertNotIn("UNRELATED_BODY_MUST_NOT_BE_LOADED", json.dumps(requests))
                self.assertEqual(loaded_native_skills(root / "reflection/events.jsonl"), {"synthetic-retry"})
                names = {x["function"]["name"] for x in requests[0]["tools"]}
                self.assertIn("skill", names)
                self.assertNotIn("mcp__feedback__read_library", names)
                if feedback_mode in {"score-only-trajectory", "trajectory-only"}:
                    self.assertNotIn("SECRET_GOLD_SENTINEL", json.dumps(requests))
                    self.assertNotIn("expected_label", json.dumps(requests))
                    self.assertIn("My own diagnosis", json.dumps(requests))
                    if feedback_mode == "trajectory-only":
                        # Check field names in every actual HTTP request, including escaped tool JSON.
                        wire = json.dumps(requests).replace(chr(92), "")
                        self.assertNotIn('"correct"', wire)
                        self.assertNotIn('"score"', wire)
                else:
                    self.assertIn("SECRET_GOLD_SENTINEL", json.dumps(requests))
                if feedback_mode == "score-gold-guideline-trajectory":
                    self.assertIn("WSES Jerusalem", json.dumps(requests[0]))
                    self.assertIn("clinical_guideline", json.dumps(requests))
                    self.assertNotIn("Tokyo Guidelines", json.dumps(requests))
                self.assertEqual(json.loads((case / "prediction.json").read_text()), original)
                self.assertEqual(snapshot(library, root / "after"), before)
                # Publish and use the learned snapshot in a fresh diagnostic session.
                versions = root / "versions"
                snapshot(library, versions / "v0")
                version, manifest = publish(attempts / "attempt-0002/snapshot/skills", versions, 0)
                self.assertEqual(version, 1)
                requests.clear()
                actions[:] = [("skill", {"name": "synthetic-retry"})]
                final_response = '{"diagnosis":"synthetic","treatment":"synthetic"}'
                diagnosis = run_case(synthetic_case("AFTER_LEARNING"), root / "diagnosis",
                    f"http://127.0.0.1:{server.server_port}/v1",
                    HarnessSettings(model=model, reasoning_effort=None),
                    skill_source=versions / "v1/skills")
                self.assertEqual(diagnosis["status"], "completed", diagnosis)
                self.assertEqual(diagnosis["skill_hash_before"], manifest["tree_sha256"])
                self.assertEqual(diagnosis["skill_hash_after"], manifest["tree_sha256"])
                self.assertNotIn("UPDATED_SKILL_BODY", json.dumps(requests[0]))
                self.assertIn("UPDATED_SKILL_BODY", json.dumps(requests[1]))
                self.assertNotIn("UNRELATED_BODY_MUST_NOT_BE_LOADED", json.dumps(requests))
                self.assertNotIn("mcp__feedback__", json.dumps(requests[0]["tools"]))
                self.assertNotIn("SECRET_GOLD_SENTINEL", json.dumps(requests))
                self.assertNotIn("WSES Jerusalem", json.dumps(requests))
        finally:
            server.shutdown(); thread.join(); server.server_close()


if __name__ == "__main__":
    unittest.main()
