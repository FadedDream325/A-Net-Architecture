import unittest
from fractions import Fraction

from experiments.imdt_check import hrl_results, majority_mean, majority_results, majority_step, product


class ImdtChecks(unittest.TestCase):
    def test_majority_from_independent_vote_enumeration(self):
        for mean in (Fraction(-1), Fraction(-2, 5), Fraction(0), Fraction(1, 5), Fraction(1)):
            with self.subTest(mean=mean):
                self.assertEqual(majority_mean(mean), majority_step(Fraction(0), mean))

    def test_majority_regimes_and_critical_rate(self):
        result = majority_results()
        self.assertEqual(result["critical_alpha"], "1/3")
        by_alpha = result["by_alpha"]
        self.assertAlmostEqual(by_alpha["1/4"]["bias_at_step"]["10000"], 1 / 3**0.5)
        self.assertLess(by_alpha["1/2"]["bias_at_step"]["100"], 1e-12)
        self.assertAlmostEqual(result["critical_sqrt_t_times_bias_at_10000"], (3 / 2)**0.5, delta=0.002)

    def test_chronological_matrix_order(self):
        modes = {"A": ((1, 2), (0, 1)), "B": ((1, 0), (3, 1))}
        self.assertEqual(product(modes, "AB"), ((1, 2), (3, 7)))
        self.assertEqual(product(modes, "BA"), ((7, 2), (3, 1)))

    def test_hrl_fixed_and_switching_regimes(self):
        results = hrl_results()
        common = results["hrl_01_common_correction"]
        self.assertAlmostEqual(common["A"]["per_step_growth"], 0.9)
        self.assertAlmostEqual(common["AB"]["per_step_growth"], 1.2)
        h1 = results["hrl_02_h1"]
        for word, expected in (("A", 0.945), ("B", 0.615), ("AB", 0.9788508420410713), ("AAB", 1.0332745702140742)):
            with self.subTest(word=word):
                self.assertAlmostEqual(h1[word]["per_step_growth"], expected, places=12)
        self.assertEqual(h1["AAB"]["det_identity_minus_product_exact"], "-328746167321/4000000000000")
        self.assertEqual(h1["AB"]["trace_exact"], h1["BA"]["trace_exact"])


if __name__ == "__main__":
    unittest.main()
