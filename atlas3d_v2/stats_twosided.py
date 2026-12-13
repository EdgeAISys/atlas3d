"""Exact two-sided cluster sign-flip DP, Monte Carlo sign-flip, and cluster bootstrap tests.

Used for all primary main-text hypothesis tests (Tables 4--8) and Supplemental Tables S17--S18.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np


def exact_cluster_signflip_dp_twosided(cluster_sums: Sequence[int]) -> float:
    """Exact two-sided cluster sign-flip p-value via dynamic programming on integer cluster sums.

    Computes P(|sum_c s_c * d_c| >= |sum_c d_c|) under independent uniform signs s_c in {-1, +1}.
    Zero-sum clusters cancel identically and are excluded from the DP state space.
    """
    nz = [abs(int(x)) for x in cluster_sums if int(x) != 0]
    if not nz:
        return 1.0
    obs = abs(sum(int(x) for x in cluster_sums))
    if obs == 0:
        return 1.0

    # dp[s] = number of sign assignments yielding subset-sum offset s (shifted by total_abs)
    # Using subset sum on non-negative weights: sum s_c w_c = 2*A - W, where A is sum of +1 subset.
    total_w = sum(nz)
    # |2*A - W| >= obs  <=>  A >= ceil((W + obs)/2) or A <= floor((W - obs)/2)
    # By symmetry A <-> W - A, count A >= ceil((W + obs)/2) and double (minus overlap if obs==0).
    dp: Dict[int, int] = {0: 1}
    for w in nz:
        nxt = dict(dp)
        for s, cnt in dp.items():
            nxt[s + w] = nxt.get(s + w, 0) + cnt
        dp = nxt

    total_assign = 1 << len(nz)
    tail_cnt = 0
    for s, cnt in dp.items():
        if abs(2 * s - total_w) >= obs:
            tail_cnt += cnt
    return float(min(1.0, tail_cnt / total_assign))


def mc_cluster_signflip_twosided(
    cluster_diffs: Sequence[float],
    n_resamples: int = 100_000,
    seed: int = 20261201,
) -> float:
    """Monte Carlo two-sided cluster sign-flip p-value with +1 Phipson-Smyth correction."""
    arr = np.asarray(cluster_diffs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 1.0
    obs = float(abs(np.mean(arr)))
    if obs <= 1e-15:
        return 1.0
    rng = np.random.default_rng(seed)
    chunk = 10_000
    ge = 0
    rem = int(n_resamples)
    while rem > 0:
        b = min(chunk, rem)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(b, arr.size))
        perm_means = np.abs(signs @ arr) / float(arr.size)
        ge += int(np.sum(perm_means >= obs - 1e-15))
        rem -= b
    return float((ge + 1) / (int(n_resamples) + 1))


def paired_cluster_bootstrap_ci(
    cluster_diffs: Sequence[float],
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 20261201,
) -> Tuple[float, float, float]:
    """Paired cluster bootstrap mean and (1 - alpha) percentile confidence interval."""
    arr = np.asarray(cluster_diffs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(int(n_resamples), arr.size))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return float(np.mean(arr)), lo, hi
