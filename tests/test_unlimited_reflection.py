"""No step cap for opted-in reflection; diagnosis and wall-time stay bounded."""
import signal
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from clinical_skill_loop.agent.harness import run_session, wall_time_limit
from clinical_skill_loop.agent.settings import HarnessSettings, render_prompt
from clinical_skill_loop.experiments.config import load_config

ROOT = Path(__file__).resolve().parents[1]

class UnlimitedReflectionTests(unittest.TestCase):
    def run_fake(self, unlimited, *, silent=False, context_error=False):
        class Harness:
            def __init__(self, **kwargs): pass
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def run(self, message, *, session_id, on_notification):
                if silent:
                    time.sleep(1)
                for step in range(1, 26):
                    on_notification(types.SimpleNamespace(method='session.event', payload={
                        'event': {'type': 'step/start', 'data': {'step': step}}}))
                if context_error:
                    on_notification(types.SimpleNamespace(method='session.event', payload={
                        'event': {'type': 'turn/end', 'data': {'reason': {'error': {
                            'code': 'CONTEXT_WINDOW_EXCEEDED', 'message': 'context full'}}}}}))
                return types.SimpleNamespace(final_response='done',
                    finish_reason='error' if context_error else 'completed')
        with tempfile.TemporaryDirectory() as tmp, patch.dict('sys.modules', {
            'deepseek_harness': types.SimpleNamespace(DeepSeekHarness=Harness)}):
            return run_session(Path(tmp), 'http://localhost:1/v1',
                HarnessSettings(unlimited_steps=unlimited, timeout_seconds=.05 if silent else 10),
                None, 'synthetic')

    def test_over_twenty_steps_only_with_opt_in(self):
        limited = self.run_fake(False)
        self.assertEqual(limited['error_type'], 'StepBudgetExceeded')
        unlimited = self.run_fake(True)
        self.assertEqual(unlimited['status'], 'completed')
        self.assertEqual(unlimited['steps'], 25)

    def test_silent_sdk_still_times_out_and_restores_alarm(self):
        before = signal.getsignal(signal.SIGALRM)
        result = self.run_fake(True, silent=True)
        self.assertEqual(result['error_type'], 'TimeoutError')
        self.assertEqual(signal.getsignal(signal.SIGALRM), before)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0, 0))

    def test_context_exhaustion_is_not_success(self):
        result = self.run_fake(True, context_error=True)
        self.assertEqual(result['status'], 'error')
        self.assertEqual(result['error_type'], 'ContextBudgetExceeded')

    def test_existing_alarm_is_not_overwritten(self):
        signal.setitimer(signal.ITIMER_REAL, 30)
        try:
            with self.assertRaises(RuntimeError):
                with wall_time_limit(1): pass
            self.assertGreater(signal.getitimer(signal.ITIMER_REAL)[0], 20)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

    def test_configs_and_rendered_prompts(self):
        for path in (ROOT/'configs').rglob('*-unlimited.toml'):
            with self.subTest(path=path):
                config = load_config(path)
                self.assertTrue(config.agent.unlimited_steps)
                self.assertEqual(config.agent.timeout_seconds, 900)
                rendered = render_prompt(config.prompt_template, config.agent)
                self.assertNotIn('at most 20 model steps', rendered)
                self.assertNotIn('20 steps are finite', rendered)
                self.assertIn('no model-step limit', rendered)
                old = load_config(path.with_name(path.name.replace('-unlimited', '')))
                self.assertFalse(old.agent.unlimited_steps)
        for name in ['learning.toml', 'diagnosis-32k-probe.toml', 'gemma/learning.toml', 'gemma/evaluation.toml']:
            settings = load_config(ROOT/'configs'/name).agent
            self.assertFalse(settings.unlimited_steps)
            self.assertEqual(settings.max_steps, 20)

    def test_non_boolean_flag_rejected(self):
        path = ROOT/'configs/feedback-64k-unlimited.toml'
        with patch.object(Path, 'read_text', return_value=path.read_text().replace('unlimited_steps = true', 'unlimited_steps = "false"')):
            with self.assertRaisesRegex(ValueError, 'must be a boolean'):
                load_config(path)
