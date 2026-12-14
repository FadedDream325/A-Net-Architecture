import unittest
from fractions import Fraction

from experiments import sharing


class SharingTests(unittest.TestCase):
    def test_coordinate_risks_score_both_targets(self):
        shared, split = sharing.coordinate_risks(1.0, -0.5, 0.25, -0.25)
        self.assertEqual(shared, 1 / 8)
        self.assertEqual(split, 5 / 16)

    def test_protocol_preserves_exact_ties(self):
        expected = ((0, 1, "85/256"), (1, 2, "25/256"), (2, 3, "7/256"))
        for sample_size, (first, second, risk) in zip(sharing.SAMPLE_SIZES, expected):
            with self.subTest(n=sample_size):
                _, strategy_risks = sharing.exact_predictions(sample_size)
                minimum = min(strategy_risks)
                self.assertEqual(minimum, Fraction(risk))
                self.assertEqual([p for p, value in enumerate(strategy_risks) if value == minimum],
                                 [first, second])

    def test_seeded_experiment(self):
        result = sharing.run_experiment()
        self.assertEqual(result["summary"]["checks"], 42)
        self.assertEqual(result["summary"]["failures"], 0)
        for sample_size in result["by_sample_size"]:
            strategies = sample_size["strategies"]
            self.assertEqual([row["unique_parameters"] for row in strategies], list(range(4, 9)))
            self.assertEqual([row["active_parameters_per_task"] for row in strategies], [4] * 5)
            best_pair = sample_size["predicted_minimizers"]
            pairwise = sample_size["strategy_comparisons_high_minus_low"]
            tied = next(row for row in pairwise if [row["p_low"], row["p_high"]] == best_pair)
            self.assertEqual(tied["predicted_minimizers"], best_pair)
            self.assertEqual(tied["predicted_mean_exact"], "0")


if __name__ == "__main__":
    unittest.main()
