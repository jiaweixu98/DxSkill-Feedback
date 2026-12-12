"""Different phase models, endpoint binding, and restart provenance."""
import contextlib
import copy
import io
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from clinical_skill_loop.agent.patch import baseline_patch
from clinical_skill_loop.agent.settings import HarnessSettings
from clinical_skill_loop.experiments import learning
from clinical_skill_loop.experiments.config import ExperimentConfig
from clinical_skill_loop.experiments.serving import check_serving_resume, validate_serving, validate_phase_connection
from test_clinical import synthetic_case


def serving(model, port, context, thinking):
    return {'model_manifest': {'model': model, 'revision': 'fixed', 'files': {}},
            'engine_seed': 1, 'generation_defaults': {'enable_thinking': thinking},
            'servers': [{'pid': 10, 'gpu_ids': '0', 'argv': ['python', '/bin/vllm', 'serve', model,
                         '--served-model-name', model, '--revision', 'fixed', '--port', str(port),
                         '--max-model-len', str(context), '--seed', '1']}]}


class DualModelTests(unittest.TestCase):
    def test_server_binding_and_resume_reject_changes(self):
        config = ExperimentConfig(HarnessSettings(model='editor', context_window=65536), 'fixed', 'prompt')
        original = serving('editor', 8001, 65536, True)
        validate_serving(original, config, 'http://127.0.0.1:8001/v1')
        restarted = copy.deepcopy(original)
        restarted['servers'][0]['pid'] = 20
        check_serving_resume(original, restarted)
        for key, value in [('engine_seed', 0), ('model_manifest', {'model': 'other'})]:
            changed = copy.deepcopy(original)
            changed[key] = value
            with self.assertRaises(ValueError):
                check_serving_resume(original, changed)
        with self.assertRaises(ValueError):
            validate_serving(original, config, 'http://127.0.0.1:8000/v1')
        changed = copy.deepcopy(original)
        changed['servers'][0]['argv'][-3] = '16384'
        with self.assertRaises(ValueError):
            validate_serving(changed, config, 'http://127.0.0.1:8001/v1')
        phase = baseline_patch(Path('/tmp/phase'), 'http://127.0.0.1:8001/v1', config.agent, 'prompt')
        validate_phase_connection(phase, {'endpoint': 'http://127.0.0.1:8001/v1'}, asdict(config.agent), 'http://127.0.0.1:8001/v1')
        with self.assertRaises(ValueError):
            validate_phase_connection(phase, {'endpoint': 'http://127.0.0.1:8000/v1'}, asdict(config.agent), 'http://127.0.0.1:8001/v1')

    def test_learning_routes_phases_and_resumes_committed_prefix(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'prompt.md').write_text('Fixed prompt {{max_steps}}')
            for name, model, context, effort in [('solve', 'solver', 16384, 'none'), ('feedback', 'editor', 65536, 'low')]:
                (root/f'{name}.toml').write_text(f'model_revision = "fixed"\nprompt = "prompt.md"\n[agent]\nmodel = "{model}"\ncontext_window = {context}\nreasoning_effort = "{effort}"\n')
            cases = [{'admission_id': str(i), 'patient_id': str(i), 'pathology': 'appendicitis'} for i in range(2)]
            (root/'split.json').write_text(json.dumps({'archive_sha256': 'synthetic', 'train': cases, 'holdout': []}))
            for name, model, port, context, thinking in [('solve', 'solver', 8000, 16384, False), ('feedback', 'editor', 8001, 65536, True)]:
                (root/f'{name}.json').write_text(json.dumps(serving(model, port, context, thinking)))
            output = root/'run'
            args = ['learning', str(root/'archive.zip'), '--split', str(root/'split.json'), '--config', str(root/'solve.toml'),
                    '--feedback-config', str(root/'feedback.toml'), '--serving-manifest', str(root/'solve.json'),
                    '--reflection-serving-manifest', str(root/'feedback.json'), '--reflection-endpoint', 'http://127.0.0.1:8001/v1',
                    '--output', str(output), '--stop-after', '1']
            routes = []
            def solve(observation, directory, endpoint, settings, prompt, skill_source):
                routes.append((settings.model, endpoint))
                directory.mkdir(parents=True)
                result = {'session_id': 'solve-'+directory.parent.name, 'status': 'completed', 'endpoint': endpoint,
                          'final_response': '{"diagnosis":"appendicitis","treatment":"synthetic"}', 'elapsed_seconds': 1,
                          'skill_hash_before': 'empty', 'skill_hash_after': 'empty',
                          'steps': 1, 'tool_calls': {}, 'usage': {'inputTokens': 1, 'outputTokens': 1, 'totalTokens': 2}}
                (directory/'result.json').write_text(json.dumps(result))
                return result
            def reflect(directory, endpoint, settings, prompt, completed, library):
                routes.append((settings.model, endpoint))
                directory.mkdir(parents=True)
                result = {'session_id': 'reflection-'+directory.parent.name, 'status': 'error', 'elapsed_seconds': 1}
                (directory/'result.json').write_text(json.dumps(result))
                return result
            with patch('sys.argv', args), patch.object(learning, 'validate_split'), \
                 patch.object(learning, 'ObservationRepository') as repository, \
                 patch.object(learning, 'run_case', side_effect=solve), patch.object(learning, 'reflect', side_effect=reflect), \
                 patch.object(learning, 'trajectory', return_value='synthetic trace'), \
                 patch.object(learning.importlib.metadata, 'version', return_value='test'), \
                 contextlib.redirect_stdout(io.StringIO()):
                repository.return_value.get.return_value = synthetic_case('test')
                learning.main()
                self.assertEqual(routes, [('solver','http://127.0.0.1:8000/v1'), ('editor','http://127.0.0.1:8001/v1')])
                saved = (output/'steps/0000/step.json').read_bytes()
                stop_file = root/'window-ended'
                stop_file.touch()
                base = args[:-2] + ['--stop-file', str(stop_file)]
                args[:] = base + ['--resume', '--stop-after', '2']
                learning.main()
                self.assertEqual(len(routes), 2)
                args[:] = base[:-2] + ['--resume', '--stop-after', '1000']
                learning.main()
                self.assertEqual(len(routes), 4)
                self.assertTrue(stop_file.exists())
                self.assertEqual(saved, (output/'steps/0000/step.json').read_bytes())
                self.assertEqual(json.loads((output/'summary.json').read_text())['rejected_updates'], 2)
                changed = json.loads((root/'feedback.json').read_text())
                changed['servers'][0]['gpu_ids'] = '2'
                (root/'feedback.json').write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, 'GPU assignments'):
                    learning.main()
                self.assertEqual(len(routes), 4)
