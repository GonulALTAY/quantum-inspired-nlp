"""Tests use synthetic scores only, never research data."""
import json
import math
import tempfile
import unittest
from pathlib import Path

from scipy.stats import t
from statistics_tools import analyze_results as analysis


class AnalysisTests(unittest.TestCase):
    def test_mean_and_t_interval(self):
        r = analysis.summarize([1, 2, 3, 4, 5])
        self.assertEqual(r["n_seeds"], 5)
        self.assertAlmostEqual(r["mean"], 3)
        self.assertAlmostEqual(r["sample_sd"], math.sqrt(2.5))
        self.assertAlmostEqual(r["ci_upper"], 3 + t.ppf(.975, 4) * math.sqrt(.5))

    def test_single_observation(self):
        r = analysis.summarize([0.5])
        self.assertIsNone(r["sample_sd"])
        self.assertIsNone(r["ci_lower"])
        self.assertIsNone(r["ci_upper"])

    def test_exact_all_differences_positive(self):
        r = analysis.paired_analysis([1, 2, 3, 4, 5], [0, 0, 0, 0, 0], resamples=500)
        self.assertAlmostEqual(r["two_sided_permutation_p"], 2 / 32)
        self.assertEqual(r["permutation_draws"], 32)

    def test_identical_pairs(self):
        r = analysis.paired_analysis([.1, .2], [.1, .2], resamples=100)
        self.assertEqual(r["two_sided_permutation_p"], 1.0)
        self.assertEqual(r["bootstrap_ci_lower"], 0)
        self.assertEqual(r["bootstrap_ci_upper"], 0)

    def test_sign_symmetry(self):
        a, b = [1, 3, 5, 7], [2, 2, 2, 2]
        r1 = analysis.paired_analysis(a, b, resamples=500)
        r2 = analysis.paired_analysis(b, a, resamples=500)
        self.assertEqual(r1["two_sided_permutation_p"], r2["two_sided_permutation_p"])
        self.assertAlmostEqual(r1["mean_difference_a_minus_b"], -r2["mean_difference_a_minus_b"])
        self.assertAlmostEqual(r1["bootstrap_ci_lower"], -r2["bootstrap_ci_upper"])

    def test_invalid_inputs(self):
        for a, b in [([1], [1]), ([1, 2], [1]), ([1, math.nan], [1, 2])]:
            with self.assertRaises(ValueError):
                analysis.paired_analysis(a, b)

    def test_monte_carlo_reproducibility(self):
        r = analysis.paired_analysis([1] * 17, [0] * 17, resamples=100)
        r2 = analysis.paired_analysis([1] * 17, [0] * 17, resamples=100)
        self.assertEqual(r, r2)
        self.assertGreaterEqual(r["two_sided_permutation_p"], 1 / 101)

    @staticmethod
    def write_summary(root, seed, mode, **scores):
        d = root / f"seed_{seed}"
        d.mkdir(exist_ok=True)
        (d / f"test_summary__{mode}.json").write_text(json.dumps(scores))

    def test_seed_matching_and_aggregation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for seed, beam, sample in [(2, .4, .2), (11, .7, .4)]:
                self.write_summary(root, seed, "beam", rouge1=beam)
                self.write_summary(root, seed, "sampling", rouge1=sample)
            r = analysis.compare(root, "rouge1", 100)
            self.assertEqual(r["seed_ids"], [2, 11])
            self.assertAlmostEqual(r["mean_difference_a_minus_b"], .25)
            self.assertEqual(len(analysis.aggregate(root)), 2)
            self.write_summary(root, 7, "beam", rouge1=.5)
            with self.assertRaisesRegex(ValueError, "same nonempty set"):
                analysis.compare(root, "rouge1", 100)

    def test_metric_missing_from_pair(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.write_summary(root, 1, "beam", rouge1=.3)
            self.write_summary(root, 1, "sampling", rouge2=.2)
            with self.assertRaisesRegex(ValueError, "Missing rouge1"):
                analysis.compare(root, "rouge1", 100)


if __name__ == "__main__":
    unittest.main()
