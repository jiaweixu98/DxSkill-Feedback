"""An audited interrupted prefix can continue without rewriting its old manifest."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from clinical_skill_loop.agent.skills import snapshot
from clinical_skill_loop.data.archive import sha256_file
from clinical_skill_loop.learning.state import parent_state


class PartialParentTests(unittest.TestCase):
    def make_parent(self, root, planned, completed):
        (root / 'empty').mkdir()
        snapshot(root / 'empty', root / 'skills/v0')
        manifest = {'cases': planned, 'settings': {}, 'model_revision': 'pinned',
                    'reflection_settings': {}}
        (root / 'manifest.json').write_text(json.dumps(manifest))
        (root / 'solve-prompt.md').write_text('fixed prompt')
        (root / 'summary.json').write_text(json.dumps({'training_cases': completed, 'skill_versions': 0}))
        (root / 'evidence.json').write_text('unchanged evidence')
        audit = {'verified_training_cases': completed,
                 'manifest_sha256': sha256_file(root / 'manifest.json'),
                 'artifact_sha256': {'evidence.json': sha256_file(root / 'evidence.json')}}
        (root / 'audit.json').write_text(json.dumps(audit))

    def test_partial_parent_preserves_original_plan_and_evidence(self):
        cases = [{'patient': i} for i in range(4)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_parent(root, cases, 2)
            before = (root / 'manifest.json').read_bytes()
            with patch('clinical_skill_loop.learning.state.verify_sources'):
                parent = parent_state(root, cases, {}, 'pinned', 'fixed prompt')
            self.assertEqual(parent['training_cases'], 2)
            self.assertEqual(parent['manifest']['cases'], cases)
            self.assertEqual((root / 'manifest.json').read_bytes(), before)
            changed_future = cases[:2] + list(reversed(cases[2:]))
            with self.assertRaises(ValueError):
                parent_state(root, changed_future, {}, 'pinned', 'fixed prompt')
            (root / 'evidence.json').write_text('changed')
            with patch('clinical_skill_loop.learning.state.verify_sources'), self.assertRaises(ValueError):
                parent_state(root, cases, {}, 'pinned', 'fixed prompt')

    def test_completed_shorter_parent_still_extends(self):
        cases = [{'patient': i} for i in range(4)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_parent(root, cases[:2], 2)
            with patch('clinical_skill_loop.learning.state.verify_sources'):
                self.assertEqual(parent_state(root, cases, {}, 'pinned', 'fixed prompt')['training_cases'], 2)

    def test_invalid_count_is_rejected(self):
        cases = [{'patient': i} for i in range(4)]
        for count in (0, 5):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.make_parent(root, cases, count)
                with self.assertRaises(ValueError):
                    parent_state(root, cases, {}, 'pinned', 'fixed prompt')
