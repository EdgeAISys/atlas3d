"""Exact McNemar tests, Clopper-Pearson bounds, heterogeneous e-values, and resumable logging."""

import json
import os
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.stats import beta as beta_dist, binom


def exact_mcnemar(b: int, c: int) -> Dict[str, float]:
    d = b + c
    if d == 0:
        return {"b": 0, "c": 0, "D": 0, "p_one_sided_gt": 1.0, "p_two_sided": 1.0}
    p_one = float(binom.sf(b - 1, d, 0.5))
    k_min = min(b, c)
    p_two = float(min(1.0, 2.0 * binom.cdf(k_min, d, 0.5)))
    return {"b": b, "c": c, "D": d, "p_one_sided_gt": p_one, "p_two_sided": p_two}


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.025) -> float:
    if n <= 0 or k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))


def conservative_u95_iid(N: int, b: int, c: int, alpha_each: float = 0.025) -> float:
    """Double one-sided 97.5% Clopper-Pearson upper bound: U_95 = U(D;N) * max(0, 2*U(b;D) - 1)."""
    D = b + c
    d_U = clopper_pearson_upper(D, N, alpha=alpha_each)
    q_U = clopper_pearson_upper(b, D, alpha=alpha_each) if D > 0 else 1.0
    return float(d_U * max(0.0, 2.0 * q_U - 1.0))


def fixed_quota_e_stop(N: int, b: int, c: int, delta: float = 0.06, lam: float = 0.30) -> float:
    """Compute the finite-sample e-value for heterogeneous paired outcomes.
       E^-_delta = prod_i [1 + lam*(delta - X_i)] = (1+lam*(delta-1))^b * (1+lam*(delta+1))^c * (1+lam*delta)^(N-D).
       For delta=0.06, lam=0.30: 0.718^b * 1.318^c * 1.018^(N-D). E >= 20 excludes average effect >= delta at alpha=0.05.
    """
    D = b + c
    if D > N or b < 0 or c < 0:
        raise ValueError(f"Invalid counts: N={N}, b={b}, c={c}")
    t_b = 1.0 + lam * (delta - 1.0)
    t_c = 1.0 + lam * (delta + 1.0)
    t_0 = 1.0 + lam * delta
    return float((t_b ** b) * (t_c ** c) * (t_0 ** (N - D)))


def paired_decision_summary(
    N: int,
    b: int,
    c: int,
    practical_delta: float = 0.06,
    alpha_one: float = 0.05,
    budget_censored: bool = False,
) -> Dict:
    mc = exact_mcnemar(b, c)
    delta_hat = (b - c) / float(N) if N > 0 else 0.0
    u95 = conservative_u95_iid(N, b, c, alpha_each=0.025)
    e_minus = fixed_quota_e_stop(N, b, c, delta=practical_delta, lam=0.30)

    if budget_censored:
        verdict = "BUDGET_CENSORED"
    elif mc["p_one_sided_gt"] <= alpha_one and delta_hat > 0.0:
        verdict = "PASS_POSITIVE"
    elif u95 < practical_delta or e_minus >= 20.0:
        verdict = "STOP_PRACTICAL_EFFECT_EXCLUDED"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "N": N,
        "b": b,
        "c": c,
        "D": b + c,
        "delta_hat": delta_hat,
        "p_one_sided_gt": mc["p_one_sided_gt"],
        "p_two_sided": mc["p_two_sided"],
        "u95_iid": u95,
        "e_minus_fixed_quota": e_minus,
        "practical_delta": practical_delta,
        "verdict": verdict,
    }


def cluster_bootstrap_ci(
    records: List[Dict],
    cluster_key: str = "scene_id",
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    clusters: Dict[str, List[float]] = {}
    for r in records:
        clusters.setdefault(str(r[cluster_key]), []).append(float(r["arm_a_correct"]) - float(r["arm_b_correct"]))
    keys = sorted(clusters.keys())
    c_sums = np.array([sum(clusters[k]) for k in keys], dtype=np.float64)
    c_cnts = np.array([len(clusters[k]) for k in keys], dtype=np.float64)
    pt = float(c_sums.sum() / c_cnts.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boots = c_sums[idx].sum(axis=1) / c_cnts[idx].sum(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return pt, float(lo), float(hi)


class ResumableKeyedLogger:
    """Atomic resumable JSONL logger keyed by unique (scene_id, question_id, arm)."""

    def __init__(self, path: str):
        self.path = path
        self.done: Dict[Tuple[str, str, str], Dict] = {}
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        key = (str(rec["scene_id"]), str(rec["question_id"]), str(rec["arm"]))
                        self.done[key] = rec
                    except Exception:
                        continue

    def has(self, scene_id: str, question_id: str, arm: str) -> bool:
        return (str(scene_id), str(question_id), str(arm)) in self.done

    def record(self, rec: Dict) -> bool:
        key = (str(rec["scene_id"]), str(rec["question_id"]), str(rec["arm"]))
        if key in self.done:
            return False  # Strictly prevent duplicate arm writes on resume
        self.done[key] = rec
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return True
