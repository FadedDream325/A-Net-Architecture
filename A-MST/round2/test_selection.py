import math
import unittest

import numpy as np

from selection import DELTA, NULL_Q, NULL_TAIL_SECOND, estimate_risk, fit, rank_splits, run, select


class SelectionTests(unittest.TestCase):
    def test_cap_strict_threshold_and_stable_ties(self):
        np.testing.assert_array_equal(
            rank_splits(np.array([[2, 2, 2, 1], [1, 0, 1, 2]]), 1),
            [[True, True, False, False], [False, False, False, True]],
        )

    def test_selection_uses_selection_and_fit_sample_sizes(self):
        batch = np.array([[[1., 2., 4., 0.], [0., 0., 0., 0.]]])
        np.testing.assert_array_equal(select(batch, 1, 8), [[False, True, True, False]])
        np.testing.assert_array_equal(select(batch, 2, 1), [[False, True, True, False]])
        np.testing.assert_array_equal(select(batch, 1, 1), [[False, False, True, False]])
        np.testing.assert_array_equal(
            fit(batch, np.array([[False, True, False, True]])),
            [[[0.5, 2., 2., 0.], [0.5, 0., 2., 0.]]],
        )

    def test_analytic_oracle_risks_including_exact_ties(self):
        for n, splits, risk in ((8, 0, 85 / 256), (32, 1, 25 / 256),
                                (128, 2, 7 / 256), (512, 2, 5 / 512)):
            with self.subTest(n=n):
                mask = rank_splits(DELTA**2, 2 / n)
                self.assertEqual(mask.sum(), splits)
                self.assertEqual(estimate_risk(mask, n), risk)

    def test_zero_difference_predictions(self):
        self.assertAlmostEqual(NULL_Q, 0.157299207050285)
        self.assertAlmostEqual(NULL_TAIL_SECOND, NULL_Q + 2 / (math.e * math.sqrt(math.pi)))

    def test_reproducible_paired_output_and_fold_budget(self):
        result = run(trials=2048, sample_sizes=(128,), seed=17)
        self.assertEqual(result, run(trials=2048, sample_sizes=(128,), seed=17))
        self.assertTrue(result["strict_budget_passed"])
        self.assertTrue(result["numerical_checks_passed"])
        strategies = result["four_coordinate_comparisons"][0]["strategies"]
        self.assertEqual(strategies["oracle"]["difference_from_oracle"], {"mean": 0, "se": 0})
        self.assertGreater(strategies["crossfit"]["selection"]["over_cap_count"], 0)
        for fold in strategies["crossfit"]["fold_selection"].values():
            self.assertEqual(fold["over_cap_count"], 0)
            self.assertEqual(sum(fold["split_count_distribution"]), 2048)


if __name__ == "__main__":
    unittest.main()
