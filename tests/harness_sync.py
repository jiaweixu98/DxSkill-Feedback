"""Synchronize scripted model responses with the Harness event recorder."""

import json
import time
from pathlib import Path


def wait_for_tool_result(session: Path, call_id: str, *, timeout: float = 5.0) -> None:
    """Wait for this call's receipt. The real validator still checks its content."""
    trace = session / "events.jsonl"
    deadline = time.monotonic() + timeout
    while True:
        if trace.exists():
            # The SDK delivers events asynchronously. Ignore an unfinished final line.
            for line in trace.read_bytes().split(b"\n")[:-1]:
                event = json.loads(line)
                if event["type"] == "tool/result":
                    source = event["data"]["message"]["source"]
                    if source["callId"] == call_id:
                        return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Missing tool/result for {call_id} in {trace}")
        time.sleep(0.01)
