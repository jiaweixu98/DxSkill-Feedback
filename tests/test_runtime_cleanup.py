"""Generated module shims are disposable; recorded session evidence is not."""

import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from clinical_skill_loop.agent.harness import run_session
from clinical_skill_loop.agent.settings import HarnessSettings


class RuntimeCleanupTests(unittest.TestCase):
    def run_fake(self, root, *, fail=False, cleanup_error=False):
        class Harness:
            def __init__(self, **kwargs):
                self.home = Path(kwargs["dsh_home"])

            def __enter__(self):
                modules = self.home / "profiles/node_modules/example"
                modules.mkdir(parents=True)
                (modules / "entry.js").write_text("generated shim")
                (self.home / "sessions").mkdir()
                (self.home / "sessions/evidence.json").write_text("session evidence")
                return self

            def run(self, *args, **kwargs):
                if fail:
                    raise TimeoutError("synthetic timeout")
                return types.SimpleNamespace(final_response="done", finish_reason="completed")

            def __exit__(self, *args):
                (self.home / "closed").touch()

        import shutil
        original = shutil.rmtree

        def remove(path):
            self.assertTrue((root / ".runtime/home/closed").exists())
            self.assertTrue((root / "result.json").is_file())
            self.assertTrue((root / "trace.md").is_file())
            if cleanup_error:
                raise PermissionError("synthetic cleanup failure")
            original(path)

        with patch.dict("sys.modules", {"deepseek_harness": types.SimpleNamespace(DeepSeekHarness=Harness)}):
            with patch("clinical_skill_loop.agent.harness.shutil.rmtree", side_effect=remove):
                return run_session(root, "http://127.0.0.1:1/v1", HarnessSettings(), None, "synthetic")

    def test_cleanup_after_success_and_failure_preserves_evidence(self):
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                result = self.run_fake(root, fail=fail)
                self.assertEqual(result["status"], "error" if fail else "completed")
                self.assertFalse((root / ".runtime/home/profiles/node_modules").exists())
                self.assertEqual((root / ".runtime/home/sessions/evidence.json").read_text(), "session evidence")
                self.assertTrue((root / ".runtime/workspace").is_dir())
                self.assertTrue((root / "skills-before/manifest.json").is_file())

    def test_cleanup_error_is_recorded_without_changing_outcome(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = self.run_fake(root, cleanup_error=True)
            self.assertEqual(result["status"], "completed")
            self.assertIn("synthetic cleanup failure", result["runtime_cleanup_error"])
            self.assertEqual(json.loads((root / "result.json").read_text()), result)
            self.assertTrue((root / ".runtime/home/sessions/evidence.json").is_file())
