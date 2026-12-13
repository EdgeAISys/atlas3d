"""Unit tests for exact two-sided cluster sign-flip DP and Monte Carlo cluster tests."""

import math
import unittest

from atlas3d_v2.stats_twosided import (
    exact_cluster_signflip_dp_twosided,
    mc_cluster_signflip_twosided,
    paired_cluster_bootstrap_ci,
)


class TestTwoSidedClusterStats(unittest.TestCase):
    def test_exact_dp_matches_binomial_unit_clusters(self):
        # 5 positive unit clusters -> exact two-sided p = 2 / 2^5 = 0.0625
        p = exact_cluster_signflip_dp_twosided([1, 1, 1, 1, 1])
        self.assertAlmostEqual(p, 2.0 / 32.0, places=12)

    def test_exact_dp_symmetry_and_zero_clusters(self):
        p_pos = exact_cluster_signflip_dp_twosided([2, 1, -1, 0, 0, 3])
        p_neg = exact_cluster_signflip_dp_twosided([-2, -1, 1, 0, -3])
        self.assertAlmostEqual(p_pos, p_neg, places=12)
        self.assertEqual(exact_cluster_signflip_dp_twosided([0, 0, 0]), 1.0)
        self.assertEqual(exact_cluster_signflip_dp_twosided([2, -2]), 1.0)

    def test_exact_dp_mmsi_33_vs_24_paired_example(self):
        # 33 wins, 24 losses as unit clusters (n=57 nonzero): exact two-sided binomial p
        clusters = [1] * 33 + [-1] * 24
        p_dp = exact_cluster_signflip_dp_twosided(clusters)
        tail = sum(math.comb(57, k) for k in range(33, 58))
        p_binom = 2.0 * tail / (2 ** 57)
        self.assertAlmostEqual(p_dp, p_binom, places=12)

    def test_mc_signflip_agrees_with_exact_dp(self):
        clusters = [1, 1, 1, 1, 1, 1, -1, 2]
        p_exact = exact_cluster_signflip_dp_twosided(clusters)
        p_mc = mc_cluster_signflip_twosided(clusters, n_resamples=20_000, seed=7)
        self.assertLess(abs(p_mc - p_exact), 0.015)

    def test_bootstrap_ci_brackets_mean(self):
        diffs = [0.1, 0.2, 0.15, 0.05, 0.25, 0.18, 0.12]
        mean_v, lo, hi = paired_cluster_bootstrap_ci(diffs, n_resamples=2_000, seed=11)
        self.assertGreater(mean_v, 0.0)
        self.assertLessEqual(lo, mean_v)
        self.assertGreaterEqual(hi, mean_v)


if __name__ == "__main__":
    unittest.main()
