import unittest
from pathlib import Path

from scripts.evaluation.audit_learning import validate_context_paths


class RelocatedLearningAuditTests(unittest.TestCase):
    def test_original_references_are_preserved(self):
        original = Path('/original/run')
        context = {'cases': ['/original/run/steps/0000/solve'],
                   'library': '/original/run/skills/v0/skills'}
        validate_context_paths(context, original, 0, 0)
        with self.assertRaises(AssertionError):
            validate_context_paths(context, Path('/relocated/run'), 0, 0)

    def test_wrong_case_order_and_library_are_rejected(self):
        original = Path('/original/run')
        for context in [
            {'cases': ['/original/run/steps/0001/solve'],
             'library': '/original/run/skills/v0/skills'},
            {'cases': ['/original/run/steps/0000/solve'],
             'library': '/original/run/skills/v1/skills'},
        ]:
            with self.assertRaises(AssertionError):
                validate_context_paths(context, original, 0, 0)


if __name__ == '__main__':
    unittest.main()
