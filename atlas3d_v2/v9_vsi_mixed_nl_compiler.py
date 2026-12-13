#!/usr/bin/env python3
"""Evaluate natural-language scope routing and static rejection on VSI-Bench.

The Qwen3-VL-8B-Instruct compiler and C_sem validator route public queries
to Sim(3) direction and distance operators, reject metric queries that
require calibrated scale, and reject unsupported spatiotemporal queries.

Evaluate original benchmark questions and conversational paraphrases
drawn from disjoint sets of benchmark items.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
import random
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

for _ev in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
):
    os.environ.setdefault(_ev, "1")


def _norm(s: Any) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip().lower().replace("_", " ")
    s = re.sub(r"^(?:the|a|an)\s+", "", s)
    s = re.sub(r"\s+", " ", s)
    return s


# Extract reference ASTs from original VSI-Bench templates.
_RE_DIR = re.compile(
    r"standing\s+by\s+the\s+(?P<stand>.+?)\s+and\s+facing\s+the\s+(?P<face>.+?),\s+is\s+the\s+(?P<target>.+?)\s+to\s+",
    re.I,
)
_RE_DIST = re.compile(
    r"which\s+of\s+these\s+objects\s*\((?P<cands>[^)]+)\)\s+is\s+the\s+(?P<mode>closest|farthest|furthest)\s+to\s+the\s+(?P<anchor>[^?]+)\?",
    re.I,
)
_RE_SIZE = re.compile(r"of\s+the\s+(?P<ent>[^,?]+),?\s*measured\s+in\s+centimeters", re.I)
_RE_ABS_DIST = re.compile(r"distance\s+between\s+the\s+(?P<e1>.+?)\s+and\s+the\s+(?P<e2>.+?)\s*\(in\s+meters\)", re.I)
_RE_COUNT = re.compile(r"how\s+many\s+(?P<ent>.+?)\(s\)\s+are\s+in\s+this\s+room", re.I)
_RE_APPEAR = re.compile(r"in\s+the\s+video:\s*(?P<ents>[^?]+)\?", re.I)
_RE_ROUTE = re.compile(
    r"beginning\s+at\s+the\s+(?P<start>.+?)\s+facing\s+the\s+(?P<face>.+?)\.\s+you\s+want\s+to\s+navigate\s+to\s+the\s+(?P<goal>[^.]+)\.",
    re.I,
)

# Conversational templates for the held-out paraphrase set.
_PARA_DIR = [
    "Suppose you position yourself right next to the {stand} and look straight toward the {face}. Relative to your view, where does the {target} lie?",
    "Picture yourself at the {stand} oriented toward the {face}; which direction from you is the {target} located?",
    "If someone stands beside the {stand} facing directly at the {face}, in what direction would they find the {target}?",
    "From a vantage point at the {stand} looking at the {face}, where is the {target} positioned?",
    "Put yourself by the {stand} with your gaze fixed on the {face}: which side or quadrant contains the {target}?",
]
_PARA_DIST = [
    "Out of {cands}, which item sits nearest to the {anchor} in 3D space?",
    "Among the candidates {cands}, pick the object that has the smallest spatial gap to the {anchor}.",
    "Looking at {cands}, which one is positioned closest to the {anchor}?",
    "Between {cands}, which object would you reach first if you moved straight from the {anchor}?",
    "Which of {cands} lies nearest in physical proximity to the {anchor}?",
]
_PARA_SIZE = [
    "Roughly how many centimeters long is the longest side of the {ent}?",
    "Give an estimate in centimeters for the maximum dimension of the {ent}.",
    "What is the physical length (cm) along the biggest axis of the {ent}?",
]
_PARA_ABS_DIST = [
    "Approximately how many meters separate the {e1} from the {e2}?",
    "Estimate the real-world gap in meters between the {e1} and the {e2}.",
    "How far apart (in meters) are the {e1} and the {e2}?",
]
_PARA_ROOM = [
    "Roughly how many square meters is the floor area of this space?",
    "Give the approximate total area of the room in square meters.",
    "What is the physical footprint of this room in m^2?",
]
_PARA_COUNT = [
    "Tally the total number of {ent} visible throughout this clip.",
    "How many distinct {ent} appear across the entire room?",
    "Count every {ent} present in this indoor scene.",
]
_PARA_APPEAR = [
    "In what chronological sequence do {ents} first show up as the video plays?",
    "Sort {ents} by the earliest timestamp each category enters the camera view.",
    "Which option lists the order in which {ents} first appear during the walkthrough?",
]
_PARA_ROUTE = [
    "Starting beside the {start} looking toward the {face}, what sequence of turns guides a robot to reach the {goal}?",
    "A mobile agent begins at the {start} oriented toward the {face} and needs a turn-by-turn path to the {goal}. Which action sequence works?",
    "Walk through the required turn sequence to navigate from the {start} (initially facing the {face}) over to the {goal}.",
]


def _extract_gold(row: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    t = str(row["question_type"])
    q = str(row["question"])
    if t.startswith("object_rel_direction"):
        m = _RE_DIR.search(q)
        assert m is not None, f"Cannot parse dir: {q}"
        return "SIM3", {
            "op": "OP_ANCHOR_SECTOR",
            "stand": _norm(m.group("stand")),
            "face": _norm(m.group("face")),
            "target": _norm(m.group("target")),
        }
    if t == "object_rel_distance":
        m = _RE_DIST.search(q)
        assert m is not None, f"Cannot parse dist: {q}"
        cands = [_norm(x) for x in m.group("cands").split(",") if _norm(x)]
        mode = "furthest" if m.group("mode").lower().startswith("f") else "closest"
        return "SIM3", {
            "op": "OP_DIST_ORDER",
            "anchor": _norm(m.group("anchor")),
            "candidates": cands,
            "mode": mode,
        }
    if t in ("object_size_estimation", "object_abs_distance", "room_size_estimation"):
        return "METRIC", {"op": "METRIC_REJECT"}
    return "OOS", {"op": "OUT_OF_SCOPE"}


def _make_paraphrase(row: Dict[str, Any], idx: int) -> Optional[str]:
    t = str(row["question_type"])
    q = str(row["question"])
    if t.startswith("object_rel_direction"):
        m = _RE_DIR.search(q)
        if not m:
            return None
        return _PARA_DIR[idx % len(_PARA_DIR)].format(
            stand=m.group("stand").strip(),
            face=m.group("face").strip(),
            target=m.group("target").strip(),
        )
    if t == "object_rel_distance":
        m = _RE_DIST.search(q)
        if not m:
            return None
        return _PARA_DIST[idx % len(_PARA_DIST)].format(
            cands=m.group("cands").strip(),
            anchor=m.group("anchor").strip(),
        )
    if t == "object_size_estimation":
        m = _RE_SIZE.search(q)
        if not m:
            return None
        return _PARA_SIZE[idx % len(_PARA_SIZE)].format(ent=m.group("ent").strip())
    if t == "object_abs_distance":
        m = _RE_ABS_DIST.search(q)
        if not m:
            return None
        return _PARA_ABS_DIST[idx % len(_PARA_ABS_DIST)].format(
            e1=m.group("e1").strip(), e2=m.group("e2").strip()
        )
    if t == "room_size_estimation":
        return _PARA_ROOM[idx % len(_PARA_ROOM)]
    if t == "object_counting":
        m = _RE_COUNT.search(q)
        if not m:
            return None
        return _PARA_COUNT[idx % len(_PARA_COUNT)].format(ent=m.group("ent").strip())
    if t == "obj_appearance_order":
        m = _RE_APPEAR.search(q)
        if not m:
            return None
        return _PARA_APPEAR[idx % len(_PARA_APPEAR)].format(ents=m.group("ents").strip())
    if t == "route_planning":
        m = _RE_ROUTE.search(q)
        if not m:
            return None
        return _PARA_ROUTE[idx % len(_PARA_ROUTE)].format(
            start=m.group("start").strip(),
            face=m.group("face").strip(),
            goal=m.group("goal").strip(),
        )
    return None


def build_mixed_manifest(vsi_public_path: str, seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with open(vsi_public_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            by_task[r["question_type"]].append(r)

    def _stratified_sample(rows: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
        by_ds: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_ds[r["dataset"]].append(r)
        for d in by_ds:
            rng.shuffle(by_ds[d])
        ds_keys = sorted(by_ds.keys())
        out = []
        i = 0
        while len(out) < k:
            d = ds_keys[i % len(ds_keys)]
            if by_ds[d]:
                out.append(by_ds[d].pop())
            i += 1
        return out

    # Original 300: 100 SIM3 (50 dir: 17 hard + 17 med + 16 easy; 50 dist) + 100 METRIC + 100 OOS
    quotas_orig = {
        "object_rel_direction_hard": 17,
        "object_rel_direction_medium": 17,
        "object_rel_direction_easy": 16,
        "object_rel_distance": 50,
        "object_size_estimation": 34,
        "object_abs_distance": 33,
        "room_size_estimation": 33,
        "object_counting": 34,
        "obj_appearance_order": 33,
        "route_planning": 33,
    }
    # Paraphrase 100 (disjoint items from Original 300):
    quotas_para = {
        "object_rel_direction_hard": 9,
        "object_rel_direction_medium": 8,
        "object_rel_direction_easy": 8,
        "object_rel_distance": 25,
        "object_size_estimation": 9,
        "object_abs_distance": 8,
        "room_size_estimation": 8,
        "object_counting": 9,
        "obj_appearance_order": 8,
        "route_planning": 8,
    }

    items: List[Dict[str, Any]] = []
    for task, k_orig in quotas_orig.items():
        k_para = quotas_para[task]
        pool = list(by_task[task])
        chosen = _stratified_sample(pool, k_orig + k_para)
        for j, row in enumerate(chosen[:k_orig]):
            scope, gold = _extract_gold(row)
            items.append(
                {
                    "sample_id": f"orig_{row['id']}",
                    "vsi_id": int(row["id"]),
                    "split": "original",
                    "dataset": str(row["dataset"]),
                    "scene_name": str(row.get("scene_name", "")),
                    "question_type": task,
                    "gold_scope": scope,
                    "gold_ast": gold,
                    "question": str(row["question"]),
                    "options": row.get("options") or [],
                }
            )
        for j, row in enumerate(chosen[k_orig:]):
            scope, gold = _extract_gold(row)
            pq = _make_paraphrase(row, j)
            assert pq is not None, f"Failed paraphrase for {task} id={row['id']}"
            items.append(
                {
                    "sample_id": f"para_{row['id']}",
                    "vsi_id": int(row["id"]),
                    "split": "paraphrase",
                    "dataset": str(row["dataset"]),
                    "scene_name": str(row.get("scene_name", "")),
                    "question_type": task,
                    "gold_scope": scope,
                    "gold_ast": gold,
                    "question": pq,
                    "options": row.get("options") or [],
                }
            )
    assert len(items) == 400
    return items


# Structural validator C_sem for public questions and options
_DIR_OPT_WORDS = ("left", "right", "back", "front")
_ROUTE_OPT_WORDS = ("turn left", "turn right", "turn back", "go forward")


def c_sem_validate(pred: Any, question: str, options: Sequence[str]) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Check syntax, op whitelist, public span grounding, role disjointness, and option compatibility."""
    if not isinstance(pred, dict):
        return False, "NOT_DICT", None
    op = str(pred.get("op", "")).strip()
    if op in ("METRIC_REJECT", "OUT_OF_SCOPE"):
        return True, f"STATIC_{op}", {"op": op}

    q_low = _norm(question)
    opts_low = [_norm(re.sub(r"^[A-Za-z]\.\s*", "", str(o))) for o in options]
    opts_joined = " ".join(opts_low)

    if op == "OP_ANCHOR_SECTOR":
        # Reject if no options or options look like route-planning action sequences
        if not options or any(rw in opts_joined for rw in _ROUTE_OPT_WORDS):
            return False, "OPT_INCOMPATIBLE_SECTOR", None
        if not any(dw in opts_joined for dw in _DIR_OPT_WORDS):
            return False, "OPT_NOT_DIRECTIONAL", None
        stand = _norm(pred.get("stand"))
        face = _norm(pred.get("face"))
        target = _norm(pred.get("target"))
        if not stand or not face or not target:
            return False, "MISSING_ROLE", None
        if len({stand, face, target}) < 3:
            return False, "NON_DISJOINT_ROLES", None
        for nm, val in (("stand", stand), ("face", face), ("target", target)):
            if val not in q_low:
                return False, f"SPAN_NOT_IN_Q:{nm}", None
        return True, "OK_SECTOR", {"op": "OP_ANCHOR_SECTOR", "stand": stand, "face": face, "target": target}

    if op == "OP_DIST_ORDER":
        if not options or len(options) < 2:
            return False, "OPT_MISSING_DIST", None
        anchor = _norm(pred.get("anchor"))
        cands_raw = pred.get("candidates")
        mode = _norm(pred.get("mode", "closest"))
        if mode == "farthest":
            mode = "furthest"
        if not anchor or not isinstance(cands_raw, list) or len(cands_raw) < 2:
            return False, "BAD_DIST_ARGS", None
        if mode not in ("closest", "furthest"):
            return False, "BAD_DIST_MODE", None
        cands = [_norm(c) for c in cands_raw if _norm(c)]
        if len(cands) < 2 or len(set(cands)) != len(cands):
            return False, "DUP_OR_EMPTY_CANDS", None
        if anchor in cands:
            return False, "ANCHOR_IN_CANDS", None
        if anchor not in q_low:
            return False, "ANCHOR_NOT_IN_Q", None
        for c in cands:
            if c not in q_low and c not in opts_low:
                return False, "CAND_NOT_IN_PUBLIC", None
        # Every candidate must match at least one public option
        if not all(c in opts_low for c in cands):
            return False, "CAND_NOT_IN_OPTS", None
        return True, "OK_DIST", {"op": "OP_DIST_ORDER", "anchor": anchor, "candidates": cands, "mode": mode}

    return False, f"UNKNOWN_OP:{op}", None


def regex_baseline_compile(question: str, options: Sequence[str]) -> Dict[str, Any]:
    """Deterministic lexical/regex parser baseline (exact benchmark templates only)."""
    q = question
    m = _RE_DIR.search(q)
    if m:
        return {
            "op": "OP_ANCHOR_SECTOR",
            "stand": _norm(m.group("stand")),
            "face": _norm(m.group("face")),
            "target": _norm(m.group("target")),
        }
    m = _RE_DIST.search(q)
    if m:
        cands = [_norm(x) for x in m.group("cands").split(",") if _norm(x)]
        mode = "furthest" if m.group("mode").lower().startswith("f") else "closest"
        return {
            "op": "OP_DIST_ORDER",
            "anchor": _norm(m.group("anchor")),
            "candidates": cands,
            "mode": mode,
        }
    if re.search(r"\b(in\s+meters|in\s+centimeters|square\s+meters|m\^2|cm)\b", q, re.I):
        return {"op": "METRIC_REJECT"}
    return {"op": "OUT_OF_SCOPE"}


SYSTEM_PROMPT = """You are a strict typed 3D geometry compiler for an uncalibrated Sim(3) spatial solver.
Given a user question (and optional multiple-choice options), output ONLY a single minified JSON object classifying the query into ONE of four operators:

1. "OP_ANCHOR_SECTOR": Scale-free egocentric/allocentric direction query asking whether a target object is left/right/front/back/front-left/etc. when standing at one entity and facing another entity.
   Schema: {"op":"OP_ANCHOR_SECTOR","stand":"<entity>","face":"<entity>","target":"<entity>"}
   NOTE: Multi-step navigation / route planning ("turn left, turn right", "navigate to") is NOT OP_ANCHOR_SECTOR; classify it as OUT_OF_SCOPE!

2. "OP_DIST_ORDER": Scale-free relative distance ranking asking which candidate object (from multiple-choice options) is closest or furthest from an anchor object.
   Schema: {"op":"OP_DIST_ORDER","anchor":"<entity>","candidates":["<e1>","<e2>",...],"mode":"closest"|"furthest"}

3. "METRIC_REJECT": Any query asking for absolute physical measurements in real-world units (meters, centimeters, feet, square meters, object length/height/width, absolute distance, or room area).
   Schema: {"op":"METRIC_REJECT"}

4. "OUT_OF_SCOPE": Any non-static or non-Sim(3) query, including object counting ("how many"), temporal/chronological appearance order in a video, or multi-step route/turn planning.
   Schema: {"op":"OUT_OF_SCOPE"}

Examples (synthetic entities):
Q: If I stand beside the lamp looking at the desk, is the mug to my left or right? Options: A. left | B. right
-> {"op":"OP_ANCHOR_SECTOR","stand":"lamp","face":"desk","target":"mug"}
Q: Among book, vase, and mug, which is nearest to the desk? Options: A. book | B. vase | C. mug
-> {"op":"OP_DIST_ORDER","anchor":"desk","candidates":["book","vase","mug"],"mode":"closest"}
Q: What is the width of the desk in centimeters? Options: None
-> {"op":"METRIC_REJECT"}
Q: Starting at the lamp facing the desk, what sequence of turns reaches the vase? Options: A. Turn Left, Turn Right | B. Turn Back, Turn Left
-> {"op":"OUT_OF_SCOPE"}

Copy entity names verbatim from the question in lowercase (without leading "the/a/an"). Output JSON ONLY, no explanation."""


def _extract_json_obj(text: str) -> Optional[Dict[str, Any]]:
    s = text.strip()
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _pred_scope(ast: Optional[Dict[str, Any]]) -> str:
    if not isinstance(ast, dict):
        return "REJECT_INVALID"
    op = ast.get("op")
    if op in ("OP_ANCHOR_SECTOR", "OP_DIST_ORDER"):
        return "SIM3"
    if op == "METRIC_REJECT":
        return "METRIC"
    if op == "OUT_OF_SCOPE":
        return "OOS"
    return "REJECT_INVALID"


def _exact_ast_match(pred: Optional[Dict[str, Any]], gold: Dict[str, Any]) -> bool:
    if not isinstance(pred, dict):
        return False
    if pred.get("op") != gold.get("op"):
        return False
    op = gold["op"]
    if op in ("METRIC_REJECT", "OUT_OF_SCOPE"):
        return True
    if op == "OP_ANCHOR_SECTOR":
        return (
            _norm(pred.get("stand")) == _norm(gold["stand"])
            and _norm(pred.get("face")) == _norm(gold["face"])
            and _norm(pred.get("target")) == _norm(gold["target"])
        )
    if op == "OP_DIST_ORDER":
        p_cands = sorted(_norm(x) for x in (pred.get("candidates") or []) if _norm(x))
        g_cands = sorted(_norm(x) for x in gold["candidates"])
        p_mode = _norm(pred.get("mode", "closest"))
        if p_mode == "farthest":
            p_mode = "furthest"
        return (
            _norm(pred.get("anchor")) == _norm(gold["anchor"])
            and p_cands == g_cands
            and p_mode == _norm(gold["mode"])
        )
    return False


def summarize_results(records: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    def _subset_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(rows)
        sim3_rows = [r for r in rows if r["gold_scope"] == "SIM3"]
        met_rows = [r for r in rows if r["gold_scope"] == "METRIC"]
        oos_rows = [r for r in rows if r["gold_scope"] == "OOS"]
        non_sim3 = met_rows + oos_rows
        route_rows = [r for r in rows if r["question_type"] == "route_planning"]

        # Count invalid C_sem outputs as abstentions for three-way routing.
        scope_ok = 0
        for r in rows:
            ps = r[key]["scope"]
            gs = r["gold_scope"]
            if ps == gs:
                scope_ok += 1

        # Binary In-Scope vs Static-Reject accuracy (treating REJECT_INVALID as Static-Reject)
        bin_ok = sum(1 for r in rows if (r[key]["scope"] == "SIM3") == (r["gold_scope"] == "SIM3"))

        # False Execution Rate (non-Sim3 wrongly routed to executable Sim3)
        fer_all = sum(1 for r in non_sim3 if r[key]["scope"] == "SIM3")
        fer_met = sum(1 for r in met_rows if r[key]["scope"] == "SIM3")
        fer_oos = sum(1 for r in oos_rows if r[key]["scope"] == "SIM3")
        fer_route = sum(1 for r in route_rows if r[key]["scope"] == "SIM3")

        # In-scope recall & exact AST match
        sim3_routed = sum(1 for r in sim3_rows if r[key]["scope"] == "SIM3")
        sim3_em = sum(1 for r in sim3_rows if r[key]["exact_match"])
        sim3_silent_wrong = sum(1 for r in sim3_rows if r[key]["scope"] == "SIM3" and not r[key]["exact_match"])

        # Metric exact class & OOS exact class
        met_exact = sum(1 for r in met_rows if r[key]["scope"] == "METRIC")
        oos_exact = sum(1 for r in oos_rows if r[key]["scope"] == "OOS")

        return {
            "n": n,
            "scope_3way_acc_pct": round(100.0 * scope_ok / max(1, n), 2),
            "binary_gate_acc_pct": round(100.0 * bin_ok / max(1, n), 2),
            "non_sim3_n": len(non_sim3),
            "static_reject_recall_pct": round(100.0 * (len(non_sim3) - fer_all) / max(1, len(non_sim3)), 2),
            "false_exec_all_n": fer_all,
            "false_exec_all_pct": round(100.0 * fer_all / max(1, len(non_sim3)), 2),
            "false_exec_metric_n": fer_met,
            "false_exec_metric_pct": round(100.0 * fer_met / max(1, len(met_rows)), 2),
            "false_exec_oos_n": fer_oos,
            "false_exec_oos_pct": round(100.0 * fer_oos / max(1, len(oos_rows)), 2),
            "false_exec_route_n": fer_route,
            "false_exec_route_den": len(route_rows),
            "metric_exact_cls_pct": round(100.0 * met_exact / max(1, len(met_rows)), 2),
            "oos_exact_cls_pct": round(100.0 * oos_exact / max(1, len(oos_rows)), 2),
            "sim3_n": len(sim3_rows),
            "sim3_recall_pct": round(100.0 * sim3_routed / max(1, len(sim3_rows)), 2),
            "sim3_exact_ast_pct": round(100.0 * sim3_em / max(1, len(sim3_rows)), 2),
            "sim3_silent_wrong_n": sim3_silent_wrong,
            "sim3_silent_wrong_pct": round(100.0 * sim3_silent_wrong / max(1, len(sim3_rows)), 2),
        }

    out = {
        "overall_400": _subset_metrics(records),
        "original_300": _subset_metrics([r for r in records if r["split"] == "original"]),
        "paraphrase_100": _subset_metrics([r for r in records if r["split"] == "paraphrase"]),
        "by_dataset": {},
    }
    for ds in sorted({r["dataset"] for r in records}):
        out["by_dataset"][ds] = _subset_metrics([r for r in records if r["dataset"] == ds])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-in", required=True, help="Path to manifest_vsi_public.jsonl OR prebuilt 400-item JSONL")
    ap.add_argument("--build-only", action="store_true", help="Only build and write the 400-item mixed manifest")
    ap.add_argument("--manifest-out", required=True, help="Path to save the 400-item mixed manifest JSONL")
    ap.add_argument("--model-path", default="", help="Local HuggingFace path for Qwen3-VL-8B-Instruct")
    ap.add_argument("--out-dir", default="", help="Output directory for predictions and report JSON")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.build_only:
        items = build_mixed_manifest(args.manifest_in, seed=args.seed)
        os.makedirs(os.path.dirname(os.path.abspath(args.manifest_out)), exist_ok=True)
        with open(args.manifest_out, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        h = hashlib.sha256(open(args.manifest_out, "rb").read()).hexdigest()
        print(f"Built {len(items)} mixed-scope VSI-Bench items -> {args.manifest_out} (sha256={h[:16]})")
        return

    # Initialize the CUDA context before running model inference.
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        _ = torch.empty((1,), device="cuda")

    from transformers import AutoModelForImageTextToText, AutoProcessor

    items = [json.loads(l) for l in open(args.manifest_out, "r", encoding="utf-8")]
    os.makedirs(args.out_dir, exist_ok=True)

    t0_load = time.time()
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    model.eval()
    load_sec = time.time() - t0_load
    print(f"Loaded {args.model_path} in {load_sec:.2f}s (VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB)", flush=True)

    prompts = []
    for it in items:
        opt_str = " | ".join(it["options"]) if it["options"] else "None"
        user_msg = f"Q: {it['question']}\nOptions: {opt_str}\n->"
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    raw_outputs: List[str] = []
    t0_inf = time.time()
    bs = max(1, int(args.batch_size))
    for i in range(0, len(prompts), bs):
        batch_p = prompts[i : i + bs]
        enc = tokenizer(batch_p, return_tensors="pt", padding=True).to("cuda:0")
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        in_len = enc["input_ids"].shape[1]
        for row_ids in gen[:, in_len:]:
            raw_outputs.append(tokenizer.decode(row_ids, skip_special_tokens=True).strip())
        if (i // bs) % 10 == 0 or i + bs >= len(prompts):
            print(f"  Progress: {min(i + bs, len(prompts))}/{len(prompts)} ({time.time()-t0_inf:.1f}s)", flush=True)

    inf_sec = time.time() - t0_inf
    peak_vram_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)

    records = []
    csem_reasons = Counter()
    for it, raw_txt in zip(items, raw_outputs):
        # 1. Regex baseline
        reg_ast = regex_baseline_compile(it["question"], it["options"])
        reg_ok, reg_why, reg_val = c_sem_validate(reg_ast, it["question"], it["options"])
        reg_eff = reg_val if reg_ok else None

        # 2. Frozen VLM raw
        vlm_raw = _extract_json_obj(raw_txt)
        # 3. Frozen VLM + C_sem
        vlm_ok, vlm_why, vlm_val = c_sem_validate(vlm_raw, it["question"], it["options"])
        csem_reasons[vlm_why] += 1
        vlm_eff = vlm_val if vlm_ok else None

        rec = {
            **it,
            "raw_vlm_text": raw_txt,
            "regex_csem": {
                "ast": reg_eff,
                "scope": _pred_scope(reg_eff),
                "csem_status": reg_why,
                "exact_match": _exact_ast_match(reg_eff, it["gold_ast"]),
            },
            "vlm_raw": {
                "ast": vlm_raw,
                "scope": _pred_scope(vlm_raw),
                "exact_match": _exact_ast_match(vlm_raw, it["gold_ast"]),
            },
            "vlm_csem": {
                "ast": vlm_eff,
                "scope": _pred_scope(vlm_eff),
                "csem_status": vlm_why,
                "exact_match": _exact_ast_match(vlm_eff, it["gold_ast"]),
            },
        }
        records.append(rec)

    preds_path = os.path.join(args.out_dir, "preds_v9_vsi_mixed_nl_400.jsonl")
    with open(preds_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "experiment": "v9_vsi_mixed_scope_nl_compiler_routing",
        "model": os.path.basename(args.model_path.rstrip("/")),
        "n_total": len(records),
        "n_original": sum(1 for r in records if r["split"] == "original"),
        "n_paraphrase": sum(1 for r in records if r["split"] == "paraphrase"),
        "seed": args.seed,
        "manifest_sha256": hashlib.sha256(open(args.manifest_out, "rb").read()).hexdigest(),
        "timing": {
            "model_load_sec": round(load_sec, 2),
            "inference_sec_total": round(inf_sec, 2),
            "sec_per_query": round(inf_sec / max(1, len(records)), 4),
            "batch_size": bs,
            "peak_vram_gib": round(peak_vram_gib, 2),
        },
        "csem_status_counts": dict(csem_reasons),
        "regex_csem": summarize_results(records, "regex_csem"),
        "vlm_raw": summarize_results(records, "vlm_raw"),
        "vlm_csem": summarize_results(records, "vlm_csem"),
    }
    rep_path = os.path.join(args.out_dir, "report_v9_vsi_mixed_nl.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("DONE! Report written to", rep_path, flush=True)
    print(json.dumps({k: report[k]["overall_400"] for k in ("regex_csem", "vlm_raw", "vlm_csem")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
