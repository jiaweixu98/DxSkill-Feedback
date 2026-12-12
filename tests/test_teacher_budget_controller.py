"""Exercise budget failure recovery without requiring a model runtime."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from clinical_skill_loop.agent.skills import snapshot, verify_snapshot
from clinical_skill_loop.experiments import learning
from clinical_skill_loop.learning import teacher
from test_dual_model import serving


class TeacherBudgetControllerTests(unittest.TestCase):
    def test_exhaustion_preserves_library_and_next_case_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'prompt.md').write_text('Synthetic prompt')
            (root / 'config.toml').write_text('model_revision="fixed"\nprompt="prompt.md"\n[agent]\nmodel="synthetic"\nreasoning_effort="none"\ncontext_window=65536\n')
            (root / 'serving.json').write_text(json.dumps(serving('synthetic', 8000, 65536, False)))
            cases = [dict(admission_id=str(i), patient_id=str(i), pathology='appendicitis') for i in range(2)]
            (root / 'split.json').write_text(json.dumps(dict(archive_sha256='synthetic', train=cases, holdout=[])))
            output = root / 'run'
            args = ['learning', str(root / 'archive.zip'), '--split', str(root / 'split.json'),
                    '--config', str(root / 'config.toml'), '--feedback-config', str(root / 'config.toml'),
                    '--serving-manifest', str(root / 'serving.json'), '--teacher-config', str(root / 'config.toml'),
                    '--teacher-serving-manifest', str(root / 'serving.json'), '--teacher-endpoint', 'http://127.0.0.1:8000/v1',
                    '--output', str(output)]

            def solve(observation, directory, endpoint, settings, prompt, skill_source):
                directory.mkdir(parents=True)
                digest = verify_snapshot(skill_source.parent)['tree_sha256']
                result = dict(status='completed', final_response='{"diagnosis":"appendicitis"}',
                              elapsed_seconds=1, skill_hash_before=digest, skill_hash_after=digest,
                              steps=1, tool_calls={}, usage=dict(inputTokens=1, outputTokens=1, totalTokens=2))
                (directory / 'result.json').write_text(json.dumps(result))
                return result

            def session(directory, endpoint, settings, prompt, message, **kwargs):
                digest = verify_snapshot(kwargs['skill_source'].parent)['tree_sha256']
                exhausted = directory.parent.name == '0000'
                result = dict(status='incomplete' if exhausted else 'completed',
                              finish_reason='max-tokens' if exhausted else 'completed',
                              skill_hash_before=digest, skill_hash_after=digest)
                (directory / 'result.json').write_text(json.dumps(result))
                if not exhausted:
                    (directory / 'advice.json').write_text('{"test":"valid advice"}')
                return result

            def reflect(directory, endpoint, settings, prompt, completed, library, **kwargs):
                self.assertEqual(directory.parent.name, '0001')
                self.assertEqual(kwargs['teacher_advice'], {'test': 'valid advice'})
                attempt = directory / 'attempts/attempt-0001'
                attempt.mkdir(parents=True)
                state = snapshot(library, attempt / 'snapshot')
                (attempt / 'proposal.json').write_text('{"changes":[]}')
                (directory / 'selected.json').write_text(json.dumps(dict(validation_id='attempt-0001', tree_sha256=state['tree_sha256'])))
                (directory / 'teacher-advice.json').write_text(json.dumps(kwargs['teacher_advice']))
                result = dict(status='completed', elapsed_seconds=1, skill_hash_before=state['tree_sha256'], skill_hash_after=state['tree_sha256'])
                (directory / 'result.json').write_text(json.dumps(result))
                return result

            with patch('sys.argv', args), patch.object(learning, 'validate_split'), \
                 patch.object(learning, 'ObservationRepository'), patch.object(learning, 'run_case', side_effect=solve) as solve_mock, \
                 patch.object(learning, 'reflect', side_effect=reflect) as reflect_mock, \
                 patch.object(teacher, 'run_session', side_effect=session) as sessions, \
                 patch.object(teacher, 'validate_advice'), patch.object(learning, 'trajectory', return_value='trace'), \
                 patch.object(learning, 'evidence_was_read', return_value=True), \
                 patch.object(learning.importlib.metadata, 'version', return_value='test'), \
                 patch.object(learning.subprocess, 'check_output', return_value='synthetic'), \
                 contextlib.redirect_stdout(io.StringIO()):
                # Stop after the failed result has been saved but before committing the step.
                with patch.object(teacher, 'read_advice', side_effect=RuntimeError('interrupted')):
                    with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                        learning.main()
                failed_bytes = (output / 'steps/0000/teacher/result.json').read_bytes()
                args.append('--resume')
                learning.main()
                steps = json.loads((output / 'steps.json').read_text())
                self.assertEqual([s['update_status'] for s in steps], ['rejected', 'unchanged'])
                self.assertEqual([s['version_after'] for s in steps], [0, 0])
                self.assertEqual(steps[0]['tree_sha256'], steps[1]['tree_sha256'])
                self.assertEqual(steps[0]['reflection_status'], 'skipped')
                self.assertFalse((output / 'steps/0000/reflection').exists())
                self.assertEqual(failed_bytes, (output / 'steps/0000/teacher/result.json').read_bytes())
                self.assertEqual(sessions.call_count, 2)
                self.assertEqual(reflect_mock.call_count, 1)
                self.assertEqual(solve_mock.call_count, 2)
                self.assertEqual(json.loads((output / 'summary.json').read_text())['training_cases'], 2)
                learning.main()
                self.assertEqual(sessions.call_count, 2)
