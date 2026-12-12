"""Publication eligibility must not depend on an updater's claimed diagnosis."""

import tempfile
import unittest
from pathlib import Path

from clinical_skill_loop.agent.skills import snapshot, verify_snapshot
from clinical_skill_loop.learning.library import apply_proposal
from clinical_skill_loop.learning.publication import (
    PublicationPolicy, audit_publication, publish_candidate,
)


class PublicationPolicyTests(unittest.TestCase):
    def test_only_completed_correct_answers_authorize_changed_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty = root / "empty"
            empty.mkdir()
            versions = root / "versions"
            initial = snapshot(empty, versions / "v0")
            apply_proposal(empty, root / "proposed", {
                "rationale": "The updater claims this rule is correct.",
                "changes": [{"action": "upsert", "name": "synthetic-rule",
                             "description": "Synthetic test", "body": "Check evidence."}],
            })
            snapshot(root / "proposed", root / "candidate")
            policy = PublicationPolicy("correct-cases")
            for status, correct in (("completed", False), ("incomplete", True), ("error", False)):
                with self.subTest(status=status):
                    v, manifest, outcome, decision = publish_candidate(
                        root / "candidate", versions, 0, policy,
                        solve_status=status, correct=correct)
                    self.assertEqual((v, manifest, outcome), (0, initial, "blocked"))
                    self.assertFalse((versions / "v1").exists())
                    self.assertTrue((root / "candidate/skills/synthetic-rule/SKILL.md").exists())
                    step = dict(version_before=0, version_after=v, update_status=outcome,
                                publication_policy=decision)
                    audit_publication(policy, step, status, correct, True)
                    with self.assertRaises(ValueError):
                        audit_publication(policy, {**step, "update_status": "accepted"}, status, correct, True)
                    with self.assertRaises(ValueError):
                        audit_publication(policy, {**step, "version_after": 1}, status, correct, True)
            v, manifest, outcome, decision = publish_candidate(
                root / "candidate", versions, 0, policy, solve_status="completed", correct=True)
            self.assertEqual((v, outcome), (1, "accepted"))
            self.assertEqual(verify_snapshot(versions / "v1"), manifest)
            # A crash after publication but before step commit must reuse v1.
            recovered = publish_candidate(root / "candidate", versions, 0, policy,
                                          solve_status="completed", correct=True)
            self.assertEqual(recovered, (v, manifest, outcome, decision))

    def test_control_allows_errors_and_identical_candidates_remain_no_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "empty").mkdir()
            versions = root / "versions"
            snapshot(root / "empty", versions / "v0")
            value = publish_candidate(versions / "v0", versions, 0,
                                      PublicationPolicy("correct-cases"),
                                      solve_status="completed", correct=False)
            self.assertEqual(value[2], "unchanged")
            self.assertFalse(value[3]["eligible"])
            self.assertFalse(value[3]["blocked"])
        self.assertFalse(PublicationPolicy().decision("error", False, True)["blocked"])

    def test_configuration_and_audit_fail_closed(self):
        with self.assertRaises(ValueError):
            PublicationPolicy("correct-ish")
        with self.assertRaises(ValueError):
            PublicationPolicy().decision("completed", "false", True)
        policy = PublicationPolicy("correct-cases")
        step = dict(version_before=0, version_after=1, update_status="accepted",
                    publication_policy=policy.decision("completed", True, True))
        with self.assertRaises(ValueError):
            audit_publication(policy, step, "completed", False, True)


if __name__ == "__main__":
    unittest.main()
