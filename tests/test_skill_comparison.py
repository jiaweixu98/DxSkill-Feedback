"""Test set comparisons remain valid when only the training partition expands."""

import unittest

from scripts.evaluation.compare_skills import check_holdout


class HoldoutComparisonTests(unittest.TestCase):
    def test_training_extension_preserves_comparability(self):
        original = {"partition": "holdout", "archive_sha256": "archive",
                    "cases": ["a", "b"], "split_sha256": "original"}
        reference = check_holdout(original, None)
        self.assertEqual(check_holdout({**original, "split_sha256": "expanded"}, reference), reference)
        for changed in ({"cases": ["b", "a"]}, {"cases": ["a", "c"]},
                        {"archive_sha256": "different"}, {"partition": "train"}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                check_holdout({**original, **changed}, reference)


if __name__ == "__main__":
    unittest.main()
