"""Paired statistics, within-source AUROC, public-input validation, and resumable logging."""

import hashlib
import json
import math
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import beta as beta_dist, binom


def exact_mcnemar(b: int, c: int) -> Dict[str, float]:
    d = b + c
    if d == 0:
        return {"b": 0, "c": 0, "D": 0, "p_one_sided_gt": 1.0, "p_two_sided": 1.0}
    p_one = float(binom.sf(b - 1, d, 0.5))
    p_two = float(min(1.0, 2.0 * binom.cdf(min(b, c), d, 0.5)))
    return {"b": b, "c": c, "D": d, "p_one_sided_gt": p_one, "p_two_sided": p_two}


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.025) -> float:
    if n <= 0 or k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))


def conservative_u95_iid(N: int, b: int, c: int) -> float:
    D = b + c
    d_U = clopper_pearson_upper(D, N, 0.025)
    q_U = clopper_pearson_upper(b, D, 0.025) if D > 0 else 1.0
    return float(d_U * max(0.0, 2.0 * q_U - 1.0))


def fixed_quota_e_stop(N: int, b: int, c: int, delta: float = 0.06, lam: float = 0.30) -> float:
    D = b + c
    t1 = 1.0 + lam * (delta - 1.0)
    t2 = 1.0 + lam * (delta + 1.0)
    t3 = 1.0 + lam * delta
    if (t1 <= 0.0 and b > 0) or (t2 <= 0.0 and c > 0) or (t3 <= 0.0 and (N - D) > 0):
        return 0.0
    log_e = 0.0
    if b > 0:
        log_e += b * math.log(t1)
    if c > 0:
        log_e += c * math.log(t2)
    if (N - D) > 0:
        log_e += (N - D) * math.log(t3)
    return float(math.exp(min(709.0, log_e)))


def compute_auroc(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    """Exact rank-based AUROC with exact tie handling (0.5). Returns None if single-class."""
    pos = [float(s) for s, l in zip(scores, labels) if int(l) == 1]
    neg = [float(s) for s, l in zip(scores, labels) if int(l) == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for q in neg:
            if p > q:
                wins += 1.0
            elif p == q:
                wins += 0.5
    return float(wins / (len(pos) * len(neg)))


def stratified_auroc_report(records: Sequence[Dict[str, Any]], score_key: str, label_key: str, group_key: str = "source") -> Dict[str, Any]:
    """Report pooled AUROC and AUROC computed separately within each source."""
    pooled = compute_auroc([r[score_key] for r in records], [r[label_key] for r in records])
    by_g: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_g[str(r[group_key])].append(r)
    within = {}
    for g, sub in sorted(by_g.items()):
        n_pos = sum(int(r[label_key]) for r in sub)
        within[g] = {
            "n": len(sub),
            "n_pos": n_pos,
            "n_neg": len(sub) - n_pos,
            "auroc": compute_auroc([r[score_key] for r in sub], [r[label_key] for r in sub]),
        }
    return {"pooled_auroc": pooled, "within_source": within}


VALID_OPS = {"CAM", "POSE", "SECTOR", "DIST", "DYN", "CHAIN", "UNK"}


def parse_strict_compiler_json(raw_text: str, n_views: int) -> Dict[str, Any]:
    """Validate compiler JSON and reject truncated JSON, duplicate keys,
    boolean values for integer fields, out-of-bounds views, and invalid operators.
    """
    s = (raw_text or "").strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            s = "\n".join(lines[1:-1]).strip()

    def reject_dup_keys(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate key: {k}")
            out[k] = v
        return out

    try:
        obj = json.loads(s, object_pairs_hook=reject_dup_keys)
    except Exception as e:
        return {"status": "PARSE_ERROR", "reason": str(e), "parsed": None}

    if not isinstance(obj, dict):
        return {"status": "PARSE_ERROR", "reason": "Root must be object", "parsed": None}

    op = obj.get("op")
    if not isinstance(op, str) or op not in VALID_OPS:
        return {"status": "INVALID_OP", "reason": f"op={op}", "parsed": None}

    views = obj.get("views", [])
    if not isinstance(views, list):
        return {"status": "INVALID_VIEWS", "reason": "views not list", "parsed": None}
    for v in views:
        if isinstance(v, bool) or not isinstance(v, int) or v < 1 or v > n_views:
            return {"status": "INVALID_VIEWS", "reason": f"view={v} out of [1,{n_views}]", "parsed": None}

    return {"status": "OK", "reason": "VALID", "parsed": obj}


def parse_strict_boxes_1000(raw_text: str, expected_len: int) -> Dict[str, Any]:
    """Strict validator for single-frame bbox_1000 grounding output: {'boxes': [[x1,y1,x2,y2]|null, ...]}."""
    s = (raw_text or "").strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            s = "\n".join(lines[1:-1]).strip()

    def reject_dup(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate key: {k}")
            out[k] = v
        return out

    try:
        obj = json.loads(s, object_pairs_hook=reject_dup)
    except Exception as e:
        return {"status": "PARSE_ERROR", "boxes": [None] * expected_len, "reason": str(e)}

    boxes = obj.get("boxes") if isinstance(obj, dict) else None
    if not isinstance(boxes, list) or len(boxes) != expected_len:
        return {"status": "INVALID_LEN", "boxes": [None] * expected_len, "reason": "length mismatch"}

    clean = []
    for b in boxes:
        if b is None:
            clean.append(None)
            continue
        if not isinstance(b, list) or len(b) != 4:
            return {"status": "INVALID_BOX", "boxes": [None] * expected_len, "reason": f"bad box {b}"}
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in b):
            return {"status": "INVALID_BOX", "boxes": [None] * expected_len, "reason": f"non-numeric box {b}"}
        x1, y1, x2, y2 = [float(v) for v in b]
        if not (0.0 <= x1 < x2 <= 1000.0 and 0.0 <= y1 < y2 <= 1000.0):
            return {"status": "DEGENERATE_BOX", "boxes": [None] * expected_len, "reason": f"degenerate {b}"}
        clean.append([x1, y1, x2, y2])
    return {"status": "OK", "boxes": clean, "reason": "VALID"}


def strip_private_fields_whitelist(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only public inference fields, excluding gold and private metadata."""
    allowed = ("scene_id", "question_id", "frame_hashes", "n_frames", "question", "options_shuffled", "perm_new_to_old", "perm_old_to_new")
    return {k: rec[k] for k in allowed if k in rec}


def verify_frame_fusion_contract(obs_frame_id: int, obs_hash: str, geom_frame_id: int, geom_hash: str, obs_size: Tuple[int, int], geom_size: Tuple[int, int]):
    """Reject mismatched frame index, image hash, or crop/size before lifting."""
    if obs_frame_id != geom_frame_id or obs_hash != geom_hash or tuple(obs_size) != tuple(geom_size):
        raise ValueError(
            f"Frame fusion contract violation: obs=({obs_frame_id},{obs_hash},{obs_size}) vs geom=({geom_frame_id},{geom_hash},{geom_size})"
        )


def nearest_rank_quantile(values: Sequence[float], q: float = 0.80) -> Optional[float]:
    """Exact nearest-rank quantile on dev-only scores: ceil(q * n)-th 1-based order statistic."""
    clean = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not clean:
        return None
    idx = max(0, min(len(clean) - 1, math.ceil(float(q) * len(clean)) - 1))
    return float(clean[idx])


class FrozenConfigGuard:
    """Store a configuration snapshot and reject candidates with a different digest."""

    def __init__(self, config: Dict[str, Any]):
        self._canonical = json.dumps(config, sort_keys=True, ensure_ascii=False)
        self.sha256 = hashlib.sha256(self._canonical.encode("utf-8")).hexdigest()
        self._config = json.loads(self._canonical)

    def get(self) -> Dict[str, Any]:
        return json.loads(self._canonical)

    def assert_unchanged(self, candidate_config: Dict[str, Any]) -> None:
        h = hashlib.sha256(json.dumps(candidate_config, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        if h != self.sha256:
            raise RuntimeError(f"Frozen Step-1B config mutation detected! expected={self.sha256} got={h}")


class ResumableArmStore:
    """Atomic resumable JSONL store with exact key deduplication and BUDGET_CENSORED status."""

    def __init__(self, path: str, id_field: str = "scene_id"):
        self.path = path
        self.id_field = id_field
        self._records: Dict[Tuple[str, str], Dict[str, Any]] = {}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    uid = rec.get(self.id_field, rec.get("scene_id"))
                    key = (str(rec["arm"]), str(uid))
                    self._records[key] = rec

    def has(self, arm: str, uid: str) -> bool:
        return (str(arm), str(uid)) in self._records

    def append(self, rec: Dict[str, Any]) -> None:
        uid = rec.get(self.id_field, rec.get("scene_id"))
        key = (str(rec["arm"]), str(uid))
        if key in self._records:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self._records[key] = rec

    def all_for_arm(self, arm: str) -> Dict[str, Dict[str, Any]]:
        return {sid: rec for (a, sid), rec in self._records.items() if a == str(arm)}

    def arm_completion_status(self, arm: str, expected_scene_ids: Sequence[str], deadline_hit: bool = False) -> str:
        got = self.all_for_arm(arm)
        if all(str(s) in got for s in expected_scene_ids):
            return "COMPLETE"
        return "BUDGET_CENSORED" if deadline_hit else "INCOMPLETE"
