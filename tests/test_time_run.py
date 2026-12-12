"""A timer can start before the baseline creates its output directory."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest


@unittest.skipUnless(sys.platform.startswith('linux'), 'Uses Linux process start records')
class RunTimerTests(unittest.TestCase):
    def test_observer_before_run_directory_preserves_real_process_start(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/experiments/time_run.py'
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output, release = root / 'not-created-yet/run', root / 'release'
            code = (
                'import pathlib,sys,time; output=pathlib.Path(sys.argv[2]); '
                'release=pathlib.Path(sys.argv[3]); '
                '\nwhile not release.exists(): time.sleep(.05)'
                '\noutput.mkdir(parents=True,exist_ok=True)'
                '\n(output/"summary.json").write_text("{}\\n")'
            )
            baseline = subprocess.Popen([sys.executable, '-c', code,
                'clinical_skill_loop.experiments.baseline', str(output), str(release)])
            timer = None
            try:
                self.assertFalse(output.exists())
                time.sleep(.1)
                observed = time.time()
                timer = subprocess.Popen([sys.executable, str(script), str(output), '--pid', str(baseline.pid)],
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                deadline = time.monotonic() + 15
                while not (output / 'timing.json').exists() and timer.poll() is None and time.monotonic() < deadline:
                    time.sleep(.05)
                self.assertTrue((output / 'timing.json').exists())
                live = json.loads((output / 'timing.json').read_text())
                self.assertEqual(live['status'], 'running')
                self.assertEqual(live['pid'], baseline.pid)
                self.assertLessEqual(live['started_at_unix'], observed + 1)
                self.assertIn('/proc', live['start_source'])
                release.touch()
                self.assertEqual(baseline.wait(timeout=10), 0)
                stdout, stderr = timer.communicate(timeout=10)
                self.assertEqual(timer.returncode, 0, stdout + stderr)
                finished = json.loads((output / 'timing.json').read_text())
                self.assertEqual(finished['status'], 'completed')
                self.assertEqual(finished['started_at_unix'], live['started_at_unix'])
                self.assertEqual(len(finished['summary_sha256']), 64)
            finally:
                for process in (baseline, timer):
                    if process is not None and process.poll() is None:
                        process.terminate()
                        process.wait(timeout=10)
                if timer is not None:
                    timer.communicate()
