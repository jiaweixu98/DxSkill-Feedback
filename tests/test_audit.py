"""Verify that attempted unknown tools cannot pass the audit as executed tools."""

import unittest

from scripts.evaluation.audit import verify_rejected_tools


class RejectedToolTests(unittest.TestCase):
    def test_missing_or_successful_unknown_tool_fails(self):
        call = {'type': 'tool/call', 'data': {'name': 'shell', 'callId': 'a'}}
        with self.assertRaises(AssertionError):
            verify_rejected_tools([call])
        result = {'type': 'tool/result', 'data': {
            'message': {'source': {'callId': 'a'}, 'content': [
                {'type': 'tool-result', 'isError': False}]}}}
        with self.assertRaises(AssertionError):
            verify_rejected_tools([call, result])

    def test_explicit_runtime_rejection_is_recorded(self):
        events = [
            {'type': 'tool/call', 'data': {'name': 'shell', 'callId': 'a'}},
            {'type': 'tool/result', 'data': {
                'error': {'code': 'UNKNOWN_TOOL'},
                'message': {'source': {'callId': 'a'}, 'content': [
                    {'type': 'tool-result', 'isError': True}]}}},
        ]
        self.assertEqual(verify_rejected_tools(events), {'shell': 1})


class InitializationTimeoutTests(unittest.TestCase):
    def example(self):
        return dict(status="error", error_type="TimeoutError",
                    error="initialize timed out waiting for DeepSeek Harness runtime\nstderr tail:",
                    final_response="", finish_reason=None, steps=0, tool_calls={},
                    usage=dict(inputTokens=0, outputTokens=0, totalTokens=0), score=dict(correct=False))

    def test_preserves_genuine_unstarted_failure(self):
        from scripts.evaluation.audit import verify_initialization_timeout
        self.assertTrue(verify_initialization_timeout(self.example(), []))
        self.assertFalse(verify_initialization_timeout(self.example(), [{"type": "step/start"}]))

    def test_rejects_missing_trace_with_activity_or_success(self):
        from scripts.evaluation.audit import verify_initialization_timeout
        for field, value in [("status", "completed"), ("steps", 1), ("final_response", "answer"),
                             ("error", "Case wall-time budget exhausted"), ("score", {"correct": True}),
                             ("usage", dict(inputTokens=1, outputTokens=0, totalTokens=1)),
                             ("tool_calls", {"read_skill": 1})]:
            with self.subTest(field=field), self.assertRaises(AssertionError):
                verify_initialization_timeout(dict(self.example(), **{field: value}), [])
