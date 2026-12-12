"""Scripted responses may arrive before the SDK has logged the tool result."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness_sync import wait_for_tool_result


def receipt(call_id):
    return json.dumps({"type": "tool/result", "data": {"message": {"source": {"callId": call_id}}}})


class HarnessSyncTests(unittest.TestCase):
    def test_waits_for_complete_matching_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "events.jsonl"
            records = receipt("earlier") + "\n" + receipt("current")
            trace.write_text(records[:-1])
            with patch("harness_sync.time.sleep", side_effect=lambda _: trace.write_text(records + "\n")) as pause:
                wait_for_tool_result(trace.parent, "current")
            pause.assert_called_once()

    def test_unrelated_result_does_not_release_waiter(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "events.jsonl"
            trace.write_text(receipt("earlier") + "\n")
            with self.assertRaisesRegex(TimeoutError, "current"):
                wait_for_tool_result(trace.parent, "current", timeout=0)
