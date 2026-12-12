"""Preserve held-out patients, committed cases, and skill versions on continuation."""

import json
import tempfile
import unittest
from pathlib import Path

from clinical_skill_loop.agent.skills import snapshot
from clinical_skill_loop.data.archive import CaseIndex
from clinical_skill_loop.data.extension import extend_training
from clinical_skill_loop.data.splits import make_split
from clinical_skill_loop.learning.library import apply_proposal, publish
from clinical_skill_loop.learning.state import committed_steps, preserve_incomplete


class ContinuationTests(unittest.TestCase):
    def test_extension_keeps_training_prefix_and_holdout_patients(self):
        cases = [CaseIndex(str(i), str(i // 2), "synthetic") for i in range(80)]
        original = make_split(cases, 5, 10, 42)
        extended = extend_training(cases, original, 25)
        self.assertEqual(extended["train"][:5], original["train"])
        self.assertEqual(extended["holdout"], original["holdout"])
        patients = [c["patient_id"] for c in extended["train"] + extended["holdout"]]
        self.assertEqual(len(patients), len(set(patients)))
        self.assertEqual(extended, extend_training(list(reversed(cases)), original, 25))
        self.assertEqual(len(original["train"]), 5)
        with self.assertRaises(ValueError):
            extend_training(cases, original, 31)

    def test_recover_publication_before_step_commit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "empty").mkdir()
            snapshot(root / "empty", root / "skills/v0")
            proposal = {"rationale": "Synthetic", "changes": [{"action": "upsert", "name": "test",
                        "description": "Test loading", "body": "Synthetic body"}]}
            apply_proposal(root / "empty", root / "candidate", proposal)
            first = publish(root / "candidate", root / "skills", 0)
            # Simulate a crash after publication but before the case commit.
            self.assertEqual(publish(root / "candidate", root / "skills", 0), first)
            self.assertFalse((root / "skills/v2").exists())
            step = root / "steps/0000"
            step.mkdir(parents=True)
            (step / "step.json").write_text(json.dumps({"position": 0, "version_before": 0,
                "version_after": 1, "tree_sha256": first[1]["tree_sha256"]}))
            self.assertEqual(len(committed_steps(root)), 1)
            (step / "reflection").mkdir()
            (step / "reflection/events.jsonl").write_text("retained evidence")
            preserve_incomplete(step / "reflection")
            self.assertEqual((step / "interrupted/reflection-0001/events.jsonl").read_text(), "retained evidence")
            self.assertTrue((step / "step.json").exists())


if __name__ == "__main__":
    unittest.main()
