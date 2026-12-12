"""Learning invariants: evidence boundaries, atomic proposals, checkpoint reuse."""

import json
import importlib.util
import tempfile
import unittest
from pathlib import Path

from clinical_skill_loop.agent.skills import snapshot
from clinical_skill_loop.experiments.learning import checkpoint_plan
from clinical_skill_loop.learning.feedback import FeedbackReader, evidence_was_read
from clinical_skill_loop.learning.library import apply_proposal, publish


class LearningTests(unittest.TestCase):
    def test_versions_change_only_with_content(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            empty = root / "empty"
            empty.mkdir()
            versions = root / "versions"
            snapshot(empty, versions / "v0")
            proposal = {"rationale": "Synthetic lesson", "changes": [{"action": "upsert", "name": "test-skill",
                        "description": "Synthetic use", "body": "Check the evidence."}]}
            apply_proposal(empty, root / "a", proposal)
            version, manifest = publish(root / "a", versions, 0)
            self.assertEqual(version, 1)
            apply_proposal(versions / "v1/skills", root / "b", proposal)
            self.assertEqual(publish(root / "b", versions, 1), (1, manifest))
            invalid = {"rationale": "Invalid", "changes": [{"action": "delete", "name": "../outside"}]}
            with self.assertRaises(ValueError):
                apply_proposal(empty, root / "invalid", invalid)
            self.assertFalse((root / "invalid").exists())
            self.assertEqual(list(empty.iterdir()), [])

    def test_only_completed_history_and_full_evidence_coverage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            case = root / "case"
            case.mkdir()
            (case / "prediction.json").write_text(json.dumps({"expected_label": "synthetic", "score": {"correct": True}}))
            (case / "trajectory.json").write_text("X" * 7000)
            library = root / "library"
            library.mkdir()
            log = root / "access.jsonl"
            reader = FeedbackReader({"cases": [str(case)], "library": str(library)}, log)
            with self.assertRaises(ValueError):
                reader.read_case(1)
            with self.assertRaises(ValueError):
                reader.read_case(-1)
            first = reader.read_case(0)
            self.assertEqual(first["next_offset"], 6000)
            reader.read_library()
            self.assertFalse(evidence_was_read(log, 0, 7000))
            reader.read_case(0, 6000)
            self.assertTrue(evidence_was_read(log, 0, 7000))

    @unittest.skipUnless(importlib.util.find_spec("deepseek_harness"), "Install the baseline extra")
    def test_generated_skills_load_in_real_harness(self):
        from clinical_skill_loop.learning.validation import validate_runtime
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "empty").mkdir()
            apply_proposal(root / "empty", root / "skills", {
                "rationale": "Synthetic compatibility check",
                "changes": [{"action": "upsert", "name": "synthetic-check",
                             "description": 'Use for synthetic checks: "quoted" text.',
                             "body": "Synthetic guidance.\n\nSecond paragraph."}]})
            result = validate_runtime(root / "skills", root / "validation")
            self.assertEqual(result["status"], "passed")
            self.assertEqual(result["skills"], ["synthetic-check"])

    def test_checkpoint_deduplication_including_return_to_empty(self):
        steps = [{"version_after": 1, "tree_sha256": "learned"},
                 {"version_after": 1, "tree_sha256": "learned"},
                 {"version_after": 2, "tree_sha256": "empty"}]
        plan = checkpoint_plan(steps, "empty", [0, 1, 2, 3])
        self.assertEqual(plan[0]["reuse"], "existing-empty-skill-baseline")
        self.assertTrue(plan[1]["evaluate"])
        self.assertEqual(plan[2]["reuse"], "after-001")
        self.assertEqual(plan[3]["reuse"], "existing-empty-skill-baseline")


if __name__ == "__main__":
    unittest.main()

class NativeLibraryLimitsTests(unittest.TestCase):
    def test_no_byte_limit_optional_rationale_but_twelve_skill_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); empty = root / 'empty'; empty.mkdir()
            changes = [{'action': 'upsert', 'name': 'skill-' + chr(97+i),
                        'description': 'Synthetic', 'body': 'x' * 4000} for i in range(12)]
            apply_proposal(empty, root / 'large', {'changes': changes})
            from clinical_skill_loop.learning.library import library_stats
            self.assertGreater(library_stats(root / 'large')['total_bytes'], 32000)
            self.assertEqual(library_stats(root / 'large')['remaining_slots'], 0)
            new = {'action': 'upsert', 'name': 'thirteenth', 'description': 'Synthetic', 'body': 'body'}
            with self.assertRaisesRegex(ValueError, '13 skills; maximum is 12'):
                apply_proposal(root / 'large', root / 'bad', {'changes': [new]})
            self.assertFalse((root / 'bad').exists())
            apply_proposal(root / 'large', root / 'replace', {'changes': [
                {'action': 'delete', 'name': 'skill-a'}, new]})
            self.assertEqual(library_stats(root / 'replace')['skill_count'], 12)
