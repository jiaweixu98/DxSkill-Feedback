"""A configured run records its effective prompt and refuses changed-prompt resume."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from clinical_skill_loop.experiments import baseline
from test_clinical import synthetic_case


class RunnerConfigurationTests(unittest.TestCase):
    def test_prompt_override_is_executed_recorded_and_protected_on_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'default.md').write_text('Default instructions')
            (root / 'override.md').write_text('Override with {{max_steps}} steps')
            (root / 'agent.toml').write_text(
                'model_revision = "fixed"\nprompt = "default.md"\n[agent]\n'
                'model = "synthetic"\nmax_steps = 3\nreasoning_effort = "none"\n')
            (root / 'split.json').write_text(json.dumps({'archive_sha256': 'fixture', 'train': [
                {'admission_id': '1', 'patient_id': '2', 'pathology': 'appendicitis'}], 'holdout': []}))
            output = root / 'run'
            argv = ['baseline', str(root / 'archive.zip'), '--config', str(root / 'agent.toml'),
                    '--prompt', str(root / 'override.md'), '--split', str(root / 'split.json'),
                    '--partition', 'train', '--limit', '1', '--output', str(output)]
            calls = []

            def solve(observation, directory, endpoint, settings, system_prompt, skill_source=None):
                self.assertIsNone(skill_source)
                calls.append((settings, system_prompt))
                directory.mkdir(parents=True)
                return {'session_id': 'synthetic-session', 'status': 'completed',
                        'final_response': '{"diagnosis":"appendicitis","treatment":"synthetic"}',
                        'elapsed_seconds': 1, 'steps': 1, 'tool_calls': {},
                        'skill_hash_before': 'empty', 'skill_hash_after': 'empty',
                        'usage': {'inputTokens': 1, 'outputTokens': 1, 'totalTokens': 2}}

            with patch('sys.argv', argv), patch.object(baseline, 'validate_split'), \
                    patch.object(baseline, 'ObservationRepository') as repository, \
                    patch.object(baseline, 'run_case', side_effect=solve), \
                    patch.object(baseline.subprocess, 'check_output', return_value='synthetic-commit'), \
                    patch.object(baseline.importlib.metadata, 'version', return_value='synthetic'), \
                    contextlib.redirect_stdout(io.StringIO()):
                repository.return_value.get.return_value = synthetic_case('fixture')
                baseline.main()
                self.assertEqual(calls[0][1], 'Override with 3 steps')
                self.assertEqual(calls[0][0].max_steps, 3)
                self.assertEqual((output / 'prompt.md').read_text(), 'Override with 3 steps')
                self.assertEqual((output / "config.toml").read_bytes(), (root / "agent.toml").read_bytes())
                resolved = json.loads((output / 'resolved_config.json').read_text())
                self.assertIsNone(resolved['agent']['reasoning_effort'])
                self.assertEqual(len((output / 'progress.jsonl').read_text().splitlines()), 1)
                before = (output / 'manifest.json').read_bytes()
                (root / 'override.md').write_text('Changed instructions')
                with self.assertRaisesRegex(ValueError, 'Resume configuration/source differs'):
                    baseline.main()
                self.assertEqual((output / 'manifest.json').read_bytes(), before)
                self.assertEqual(len(calls), 1)
