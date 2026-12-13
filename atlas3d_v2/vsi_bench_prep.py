"""VSI-Bench task routing, scoring, and video-clustered statistics.

Route eight task types and mark unsupported temporal and counting tasks
OUT_OF_SCOPE_OP. Distinguish multiple-choice items by their nonempty option
lists and compute mean relative accuracy for numeric answers using exact
decimal comparisons. Run paired inference by video cluster.
"""

from collections import defaultdict
from decimal import Decimal, InvalidOperation
import math
from typing import Any, Dict, List, Sequence

import numpy as np

from atlas3d_v2.step2_core import cluster_sign_flip_exact


VSI_TASK_ROUTING: Dict[str, str] = {
    "object_rel_direction": "L1_SECTOR_STATIC",
    "object_rel_direction_easy": "L1_SECTOR_STATIC",
    "object_rel_direction_medium": "L1_SECTOR_STATIC",
    "object_rel_direction_hard": "L1_SECTOR_STATIC",
    "object_rel_distance": "L1_DIST_ORDER_STATIC",
    "object_abs_distance": "L1_DIST_METRIC_CALIB",
    "object_size_estimation": "L1_EXTENT_METRIC_CALIB",
    "object_counting": "OUT_OF_SCOPE_OP",
    "room_size_estimation": "L1_AREA_METRIC_CALIB",
    "route_planning": "OUT_OF_SCOPE_OP",
    "appearance_order": "OUT_OF_SCOPE_OP",
    "obj_appearance_order": "OUT_OF_SCOPE_OP",
}

MRA_THRESHOLDS = ("0.50", "0.55", "0.60", "0.65", "0.70", "0.75", "0.80", "0.85", "0.90", "0.95")


def _vsi_video_id(rec: Dict[str, Any]) -> str:
    if "video_id" in rec and rec["video_id"] is not None:
        return str(rec["video_id"])
    ds = str(rec.get("dataset", rec.get("source", "unk")))
    sc = str(rec.get("scene_name", ""))
    return f"{ds}/{sc}" if sc else ds


def route_vsi_task(question_type: str) -> str:
    qt = str(question_type or "").strip().lower()
    if qt.startswith("object_rel_direction"):
        return "L1_SECTOR_STATIC"
    return VSI_TASK_ROUTING.get(qt, "OUT_OF_SCOPE_OP")


def compute_mra_single(pred: float, gt: float) -> float:
    """Mean Relative Accuracy across theta in {0.50, 0.55, ..., 0.95} using exact Decimal arithmetic."""
    try:
        pf = float(pred)
        gf = float(gt)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(pf) or not math.isfinite(gf):
        return 0.0
    try:
        dp = Decimal(str(pred))
        dg = Decimal(str(gt))
    except InvalidOperation:
        return 0.0
    if abs(dg) < Decimal("1e-9"):
        return 1.0 if abs(dp) < Decimal("1e-9") else 0.0
    rel_err = abs(dp - dg) / abs(dg)
    hits = sum(1 for th in MRA_THRESHOLDS if rel_err < (Decimal("1.00") - Decimal(th)))
    return float(hits / len(MRA_THRESHOLDS))


def sample_stratified_vsi_pilot(
    records: Sequence[Dict[str, Any]],
    n_videos: int = 24,
    seed: int = 20261126,
) -> List[Dict[str, Any]]:
    by_video: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    vid_source: Dict[str, str] = {}
    for r in records:
        vid = _vsi_video_id(r)
        by_video[vid].append(r)
        vid_source[vid] = str(r.get("dataset", r.get("source", "UNK")))

    by_src: Dict[str, List[str]] = defaultdict(list)
    for vid, src in vid_source.items():
        by_src[src].append(vid)
    rng = np.random.default_rng(seed)
    for src in by_src:
        by_src[src].sort()
        rng.shuffle(by_src[src])

    chosen_vids: List[str] = []
    srcs = sorted(by_src.keys())
    while len(chosen_vids) < min(n_videos, len(by_video)):
        added_any = False
        for src in srcs:
            if by_src[src]:
                chosen_vids.append(by_src[src].pop(0))
                added_any = True
                if len(chosen_vids) >= n_videos:
                    break
        if not added_any:
            break

    keep_set = set(chosen_vids)
    return [r for r in records if _vsi_video_id(r) in keep_set]


def _score_row(pr: Dict[str, Any], g: Dict[str, Any]) -> float:
    opts = g.get("options")
    if isinstance(opts, list) and len(opts) > 0:
        return 1.0 if str(pr["pred"]).strip().upper() == str(g["ground_truth"]).strip().upper() else 0.0
    return compute_mra_single(pr["pred"], g["ground_truth"])


def score_vsi_predictions(
    preds: Dict[str, Dict[str, Any]],
    gold_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    by_task: Dict[str, List[float]] = defaultdict(list)
    by_video: Dict[str, List[float]] = defaultdict(list)
    route_counts: Dict[str, int] = defaultdict(int)

    for g in gold_records:
        qid = str(g["id"] if "id" in g else g["question_id"])
        qt = str(g["question_type"])
        vid = _vsi_video_id(g)
        route = route_vsi_task(qt)
        route_counts[route] += 1
        pr = preds.get(qid)
        if pr is None:
            raise RuntimeError(f"Missing VSI prediction for {qid}")
        sc = _score_row(pr, g)
        by_task[qt].append(sc)
        by_video[vid].append(sc)

    vid_means = {v: float(np.mean(vs)) for v, vs in by_video.items()}
    return {
        "n_questions": len(gold_records),
        "n_videos": len(by_video),
        "macro_video_score": round(float(np.mean(list(vid_means.values()))) if vid_means else 0.0, 4),
        "micro_row_score": round(float(np.mean([s for vs in by_task.values() for s in vs])) if by_task else 0.0, 4),
        "by_task": {t: {"n": len(vs), "route": route_vsi_task(t), "score": round(float(np.mean(vs)), 4)} for t, vs in sorted(by_task.items())},
        "route_counts": dict(sorted(route_counts.items())),
    }


def compare_vsi_video_paired(
    preds_a: Dict[str, Dict[str, Any]],
    preds_b: Dict[str, Dict[str, Any]],
    gold_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Paired video-clustered inference (cluster mean diff across video_ids)."""
    by_vid_diff: Dict[str, List[float]] = defaultdict(list)
    row_diffs: List[float] = []
    for g in gold_records:
        qid = str(g["id"] if "id" in g else g["question_id"])
        vid = _vsi_video_id(g)
        sa = _score_row(preds_a[qid], g)
        sb = _score_row(preds_b[qid], g)
        d = sa - sb
        by_vid_diff[vid].append(d)
        row_diffs.append(d)

    vid_means = [float(np.mean(ds)) for _, ds in sorted(by_vid_diff.items())]
    csf = cluster_sign_flip_exact(vid_means)
    return {
        "n_videos": len(vid_means),
        "n_questions": len(row_diffs),
        "macro_video_delta_pp": round(100.0 * float(np.mean(vid_means)) if vid_means else 0.0, 2),
        "micro_row_delta_pp": round(100.0 * float(np.mean(row_diffs)) if row_diffs else 0.0, 2),
        "video_cluster_csf": csf,
    }
