"""Verify skill discovery and loading using the installed Harness, without a GPU."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from ..agent.harness import run_session
from ..agent.patch import baseline_patch
from ..agent.settings import HarnessSettings


def validate_runtime(source: Path, output: Path) -> dict:
    """Drive real Harness skill calls with deterministic synthetic model responses.

    This checks format and runtime compatibility, not the clinical correctness of
    the generated advice. Validation sessions never participate in evaluation.
    """
    expected = {p.parent.name: p.read_text(encoding="utf-8").split("---", 2)[2].strip()
                for p in sorted(source.glob("*/SKILL.md"))}
    if not expected:
        return {"status": "passed", "skills": []}
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(payload)
            if not any(m["role"] == "tool" for m in payload["messages"]):
                delta = {"role": "assistant", "tool_calls": [
                    {"index": i, "id": f"validate_{i}", "type": "function",
                     "function": {"name": "skill", "arguments": json.dumps({"name": name})}}
                    for i, name in enumerate(expected)]}
                finish = "tool_calls"
            else:
                delta, finish = {"role": "assistant", "content": "Validation complete."}, "stop"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for content, reason in [(delta, None), ({}, finish)]:
                chunk = {"id": "skill-validation", "object": "chat.completion.chunk", "created": 1,
                         "model": "synthetic", "choices": [{"index": 0, "delta": content, "finish_reason": reason}]}
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *_args):
            pass

    def patch(root, endpoint, settings, prompt):
        result = baseline_patch(root, endpoint, settings, prompt)
        result[-1]["insert"] = [p for p in result[-1]["insert"] if p["id"] != "clinical-mcp"]
        return result

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        result = run_session(output, f"http://127.0.0.1:{server.server_port}/v1",
                             HarnessSettings(model="synthetic", reasoning_effort=None, max_steps=3,
                                             max_tokens=128, timeout_seconds=30),
                             "Load the specified skills for a format compatibility check.",
                             "Validate all available skills.", skill_source=source,
                             patch_factory=patch, allowed_tools={"skill"})
        if result["status"] != "completed" or len(requests) != 2:
            raise ValueError(f"Harness skill validation did not complete: {result}")
        catalog = "\n".join(str(m.get("content", "")) for m in requests[0]["messages"] if m["role"] == "user")
        loaded = [m for m in requests[1]["messages"] if m["role"] == "tool"]
        if len(loaded) != len(expected):
            raise ValueError("Harness did not return every requested skill")
        for (name, body), message in zip(expected.items(), loaded):
            if name not in catalog or body not in str(message.get("content", "")):
                raise ValueError(f"Harness could not discover/load skill: {name}")
        events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
        for event in events:
            if event["type"] == "tool/result":
                if event["data"].get("error") or any(b.get("isError") for b in event["data"]["message"]["content"]):
                    raise ValueError("Harness rejected a generated skill")
        return {"status": "passed", "skills": list(expected), "session_id": result["session_id"]}
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
