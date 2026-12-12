"""Reporting must reject incomplete or changed experiment provenance."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from clinical_skill_loop.data.archive import sha256_file
from clinical_skill_loop.evaluation.artifacts import read_run


class RunArtifactTests(unittest.TestCase):
    def test_matching_run_and_tampered_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)

            def write(name, value):
                (root / name).write_text(json.dumps(value))

            manifest = {"model": "synthetic"}
            write("manifest.json", manifest)
            digest = sha256_file(root / "manifest.json")
            summary = {"cases": 400, "manifest_sha256": digest}
            audit = {"verified_cases": 400, "unique_sessions": 400, "manifest_sha256": digest}
            write("summary.json", summary)
            write("audit.json", audit)
            timing = {"status": "completed", "summary_sha256": sha256_file(root / "summary.json")}
            write("timing.json", timing)
            self.assertEqual(read_run(root), (manifest, summary, timing))
            for filename, replacement, message in (
                ("manifest.json", {"model": "changed"}, "Manifest"),
                ("summary.json", {**summary, "accuracy": 1}, "timing"),
                ("audit.json", {**audit, "unique_sessions": 399}, "unique sessions"),
                ("timing.json", {**timing, "status": "running"}, "timing"),
            ):
                with self.subTest(filename=filename):
                    before = (root / filename).read_bytes()
                    write(filename, replacement)
                    with self.assertRaisesRegex(ValueError, message):
                        read_run(root)
                    (root / filename).write_bytes(before)

    def test_optimized_python_cannot_skip_experiment_validation(self):
        root = Path(__file__).resolve().parents[1]
        for script in ("evaluation/audit.py", "evaluation/compare.py", "serving/record.py",
                       "experiments/repeat.py", "evaluation/compare_seeds.py"):
            with self.subTest(script=script):
                result = subprocess.run(
                    [sys.executable, "-O", str(root / "scripts" / script), "--help"],
                    capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("validation requires assertions", result.stderr)


if __name__ == "__main__":
    unittest.main()
