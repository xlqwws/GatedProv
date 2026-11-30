import unittest

from experiments.paired_significance import (
    exact_sign_flip_pvalue,
    paired_bootstrap_ci,
)


class PairedSignificanceTests(unittest.TestCase):
    def test_exact_sign_flip_extreme_four_phase_result(self):
        self.assertEqual(exact_sign_flip_pvalue([1.0, 1.0, 1.0, 1.0]), 0.125)

    def test_zero_difference_is_not_significant(self):
        self.assertEqual(exact_sign_flip_pvalue([0.0, 0.0]), 1.0)

    def test_bootstrap_is_deterministic_and_bounded(self):
        first = paired_bootstrap_ci([0.1, 0.2, 0.3], samples=200, seed=7)
        second = paired_bootstrap_ci([0.1, 0.2, 0.3], samples=200, seed=7)
        self.assertEqual(first, second)
        self.assertGreaterEqual(first[0], 0.1)
        self.assertLessEqual(first[1], 0.3)


if __name__ == "__main__":
    unittest.main()
