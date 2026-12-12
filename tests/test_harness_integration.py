"""Real Harness and MCP subprocesses with a deterministic synthetic model server."""

import hashlib
import shutil
import importlib.util
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from clinical_skill_loop.agent.harness import HarnessSettings, run_case
from test_clinical import synthetic_case


@unittest.skipUnless(importlib.util.find_spec("deepseek_harness"), "Install the baseline extra")
class HarnessIntegrationTests(unittest.TestCase):
    def test_tools_reasoning_replay_and_fresh_sessions(self):
        requests = []

        def run_with_retention_check(*args, **kwargs):
            # SDK builds differ in internal session serialization. Check that
            # cleanup preserves exactly what this build actually persisted.
            before = {}
            original_remove = shutil.rmtree

            def remove(path, *remove_args, **remove_kwargs):
                path = Path(path)
                if path.name == "node_modules":
                    sessions = path.parent.parent / "sessions"
                    before["root"] = sessions
                    before["files"] = {
                        str(p.relative_to(sessions)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sessions.rglob("*") if p.is_file()
                    }
                return original_remove(path, *remove_args, **remove_kwargs)

            with patch("clinical_skill_loop.agent.harness.shutil.rmtree", side_effect=remove):
                result = run_case(*args, **kwargs)
            self.assertIn("root", before, "Runtime cleanup was not exercised")
            sessions = before["root"]
            self.assertTrue(sessions.is_dir())
            after = {
                str(p.relative_to(sessions)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sessions.rglob("*") if p.is_file()
            }
            self.assertEqual(after, before["files"])
            return result

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(payload)
                step = sum(m["role"] == "tool" for m in payload["messages"])
                calls = [("physical_examination", {}), ("laboratory_tests", {"tests": ["CBC"]}),
                         ("imaging", {"region": "Abdomen", "modality": "CT"})]
                if step < len(calls):
                    name, arguments = calls[step]
                    delta = {"role": "assistant", "reasoning_content": "Check the recorded observation.",
                             "tool_calls": [{"index": 0, "id": f"call_{step}", "type": "function",
                                             "function": {"name": "mcp__clinical__" + name,
                                                          "arguments": json.dumps(arguments)}}]}
                    finish = "tool_calls"
                else:
                    delta = {"role": "assistant", "content": json.dumps(
                        {"diagnosis": "appendicitis", "treatment": "Synthetic treatment"})}
                    finish = "stop"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for d, f in [(delta, None), ({}, finish)]:
                    chunk = {"id": "synthetic", "object": "chat.completion.chunk", "created": 1,
                             "model": "synthetic", "choices": [{"index": 0, "delta": d, "finish_reason": f}]}
                    self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")

            def log_message(self, *_args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                endpoint = f"http://127.0.0.1:{server.server_port}/v1"
                a = run_with_retention_check(synthetic_case("CASE_A"), root / "a", endpoint, HarnessSettings(model="synthetic"))
                b = run_with_retention_check(synthetic_case("CASE_B"), root / "b", endpoint, HarnessSettings(model="synthetic"))
                self.assertEqual(a["status"], "completed", a)
                self.assertEqual(b["status"], "completed", b)
                self.assertNotEqual(a["session_id"], b["session_id"])
                self.assertEqual(a["skill_hash_before"], a["skill_hash_after"])
                self.assertEqual(len(requests), 8)
                expected = {"mcp__clinical__physical_examination", "mcp__clinical__laboratory_tests",
                            "mcp__clinical__imaging", "skill"}
                for payload in requests:
                    self.assertEqual({t["function"]["name"] for t in payload["tools"]}, expected)
                    self.assertEqual(payload["reasoning_effort"], "low")
                self.assertIn("CASE_A synthetic exam", json.dumps(requests[1]))
                self.assertIn('"value": "12"', str(requests[2]["messages"]))
                self.assertIn("synthetic first report", json.dumps(requests[3]))
                self.assertNotIn("CASE_A", json.dumps(requests[4:]))
                assistant = next(m for m in requests[1]["messages"] if m["role"] == "assistant")
                self.assertIn("Check the recorded observation.", assistant["reasoning_content"])
                c = run_with_retention_check(synthetic_case("CASE_C"), root / "c", endpoint,
                             HarnessSettings(model="synthetic", reasoning_effort=None, max_steps=4),
                             system_prompt="CUSTOM_PROMPT: Finish within {{max_steps}} steps.")
                self.assertEqual(c["status"], "completed", c)
                self.assertEqual((root / "c/prompt.md").read_text(), "CUSTOM_PROMPT: Finish within 4 steps.")
                self.assertNotIn(c["session_id"], {a["session_id"], b["session_id"]})
                self.assertEqual(len(requests), 12)
                for case in ("a", "b", "c"):
                    home = root / case / ".runtime/home"
                    self.assertFalse((home / "profiles/node_modules").exists())
                    for artifact in ("trace.md", "events.jsonl", "tools.json", "result.json"):
                        self.assertTrue((root / case / artifact).is_file())
                for payload in requests[8:]:
                    self.assertIn("CUSTOM_PROMPT: Finish within 4 steps.", json.dumps(payload["messages"]))
                    self.assertNotIn("reasoning_effort", payload)
                    self.assertEqual({t["function"]["name"] for t in payload["tools"]}, expected)
                    self.assertNotIn("CASE_A", json.dumps(payload))
        finally:
            server.shutdown()
            thread.join()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
