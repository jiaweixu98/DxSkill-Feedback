import unittest
from dataclasses import asdict

from clinical_skill_loop.data.archive import CaseIndex
from scripts.evaluation.prepare_confirmation_split import make_confirmation_split, validate_confirmation


class ConfirmationSplitTests(unittest.TestCase):
    def setUp(self):
        self.cases = [CaseIndex(str(i), str(i), 'a' if i % 2 else 'b') for i in range(40)]
        self.parent = {'archive_sha256': 'fixture', 'train': [asdict(c) for c in self.cases[:4]],
                       'holdout': [asdict(c) for c in self.cases[4:8]]}

    def make(self, cases=None, seed=7):
        return make_confirmation_split(self.cases if cases is None else cases, self.parent, seed, 'parent-fixture')

    def test_deterministic_index_order_independent_and_parent_unchanged(self):
        split = self.make()
        self.assertEqual(split, self.make(list(reversed(self.cases))))
        validate_confirmation(split, self.parent)
        self.assertEqual(split['train'], self.parent['train'])
        self.assertEqual(split['confirmation']['class_counts'], {'a': 2, 'b': 2})
        self.assertEqual(split['confirmation']['eligible_patients_before_selection'], 32)
        self.assertEqual(split['confirmation']['eligible_patients_after_selection'], 28)

    def test_excludes_other_admissions_of_parent_patients(self):
        cases = self.cases + [CaseIndex('extra', '0', 'a')]
        split = self.make(cases)
        self.assertNotIn('0', {c['patient_id'] for c in split['holdout']})
        self.assertEqual(split['confirmation']['eligible_patients_before_selection'], 32)

    def test_mixed_cohort_patient_selected_at_most_once(self):
        cases = self.cases + [CaseIndex('extra', '10', 'a')]
        for seed in range(30):
            split = self.make(cases, seed)
            validate_confirmation(split, self.parent)
            ids = [c['patient_id'] for c in split['holdout']]
            self.assertEqual(len(ids), len(set(ids)))

    def test_rejects_duplicate_admission_and_bad_parent(self):
        with self.assertRaises(ValueError):
            self.make(self.cases + [self.cases[-1]])
        self.parent['holdout'][0]['patient_id'] = 'not-the-archive-patient'
        with self.assertRaises(ValueError):
            self.make()

    def test_rejects_insufficient_new_class_members(self):
        with self.assertRaisesRegex(ValueError, 'Insufficient'):
            self.make(self.cases[:9])

    def test_validation_rejects_overlap_and_training_reordering(self):
        split = self.make()
        split['holdout'][0] = self.parent['holdout'][0]
        with self.assertRaisesRegex(ValueError, 'overlap'):
            validate_confirmation(split, self.parent)
        split = self.make()
        split['train'].reverse()
        with self.assertRaisesRegex(ValueError, 'order'):
            validate_confirmation(split, self.parent)


if __name__ == '__main__':
    unittest.main()
