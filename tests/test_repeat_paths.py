"""Replay paths belong to the current checkout, not the original experiment host."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from clinical_skill_loop.data.archive import sha256_file
from scripts.experiments.repeat import server_command, verify_model_files


class RepeatPathTests(unittest.TestCase):
    def test_relocation_preserves_inference_flags_and_seed(self):
        server = {'argv': ['/old/env/python', '/old/env/vllm', 'serve', '/old/weights/model',
                           '--port', '8000', '--revision', 'fixed', '--seed', '0']}
        command = server_command(server, 7, 'publisher/model', Path('/new/env/python'),
                                 Path('/new/env/vllm'), Path('/new/weights'))
        self.assertEqual(command[:4], ['/new/env/python', '/new/env/vllm', 'serve', '/new/weights/model'])
        self.assertEqual(command[4:], ['--port', '8000', '--revision', 'fixed', '--seed', '7'])
        self.assertEqual(server['argv'][-1], '0')
        server['argv'] = server['argv'][:-2]
        self.assertEqual(server_command(server, 7, 'publisher/model', Path('python'),
                                       Path('vllm'), Path('models'))[-2:], ['--seed', '7'])

    def test_relocated_weights_require_original_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'model').mkdir()
            weight = root / 'model/weights.bin'
            weight.write_bytes(b'synthetic')
            manifest = {'files': {'weights.bin': sha256_file(weight)}}
            verify_model_files(root, 'publisher/model', manifest)
            weight.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'checksum differs'):
                verify_model_files(root, 'publisher/model', manifest)
            with self.assertRaisesRegex(ValueError, 'Invalid recorded'):
                verify_model_files(root, 'publisher/model', {'files': {'../outside': 'unused'}})

    def test_dry_run_resolves_inputs_before_changing_directory(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/experiments/repeat.py'
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'original').mkdir()
            manifest = {'settings': {'model': 'publisher/model'}, 'serving': {'servers': [
                {'argv': ['/old/python', '/old/vllm', 'serve', '/old/model', '--port', '8000']}]}}
            (root / 'original/manifest.json').write_text(json.dumps(manifest))
            result = subprocess.run([sys.executable, str(script), 'archive.zip', '--seed', '2',
                                     '--runs', 'original', '--model-root', 'weights', '--dry-run'],
                                    cwd=root, capture_output=True, text=True, check=True)
            command = json.loads(result.stdout)['commands'][0]
            self.assertEqual(command[3], str(root.resolve() / 'weights/model'))
            self.assertFalse((root / 'original-seed2').exists())
            self.assertNotIn('/old/', result.stdout)


if __name__ == '__main__':
    unittest.main()
