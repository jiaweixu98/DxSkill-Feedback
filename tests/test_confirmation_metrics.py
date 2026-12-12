import unittest
from scripts.evaluation.paired import paired_seeds, percentile


def row(position, correct, label='appendicitis'):
    return {'position': position, 'label': label, 'correct': correct, 'status': 'completed'}


class ConfirmationMetricsTests(unittest.TestCase):
    def test_opposite_seed_effects_cancel_for_each_patient(self):
        before = {0: [row(0, False), row(1, True)], 1: [row(0, True), row(1, False)]}
        after = {0: [row(0, True), row(1, False)], 1: [row(0, False), row(1, True)]}
        result = paired_seeds(before, after, repetitions=200)
        self.assertEqual(result['patients'], 2)
        self.assertEqual(result['sessions_per_condition'], 4)
        self.assertEqual(result['mean_accuracy_delta_pp'], 0)
        self.assertEqual(result['patient_bootstrap_95_percentile_pp'], [0, 0])

    def test_fixed_class_counts_and_half_point_per_patient(self):
        before = {seed: [row(0, False, 'a'), row(1, False, 'b')] for seed in [0, 1]}
        after = {0: [row(0, True, 'a'), row(1, True, 'b')], 1: [row(0, False, 'a'), row(1, True, 'b')]}
        result = paired_seeds(before, after, repetitions=200)
        self.assertEqual(result['mean_accuracy_delta_pp'], 75)
        self.assertEqual(result['patient_bootstrap_95_percentile_pp'], [75, 75])
        self.assertEqual(result, paired_seeds(before, after, repetitions=200))

    def test_requires_both_seeds_and_matching_patients(self):
        with self.assertRaisesRegex(ValueError, 'Both inference'):
            paired_seeds({0: [row(0, True)]}, {0: [row(0, False)]})
        before = {0: [row(0, True)], 1: [row(1, True)]}
        with self.assertRaisesRegex(ValueError, 'alignment'):
            paired_seeds(before, before)

    def test_percentile_interpolates(self):
        self.assertEqual(percentile([0, 10, 20], .25), 5)


if __name__ == '__main__':
    unittest.main()
