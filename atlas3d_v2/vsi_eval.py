#!/usr/bin/env python3
"""Compile and ground VSI-Bench queries for factorized 3D evaluation.

Build SpecTable controls and score predictions with video-clustered statistics.
"""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from atlas3d.geometry import HeadingSource, build_right_handed_basis
from atlas3d_v2.batch4_worker import Batch4VLMWorker, resize_max_pixels
from atlas3d_v2.contract_guard_v1 import (
    model_artifact_digest,
    verify_uid_exact_set,
    write_pre_score_seal,
)
from atlas3d_v2.cuda_runtime import _early_cuda_pin
from atlas3d_v2.spec_table_v2 import (
    SPEC_TABLE_V2_VERSION,
    _rfloat,
    _rvec,
    _strict_no_dup_pairs,
    assert_spec_table_v2_roundtrip,
    match_vsi_option_exact_first,
    solve_vsi_from_spec_table_v2,
    validate_vsi_zero_string_leak,
)
from atlas3d_v2.step1b_factorized_eval import load_jsonl
from atlas3d_v2.step2_core import strip_single_fence
from atlas3d_v2.step3_3dsr_adapter import OPTION_LETTERS_9, canonical_entity_key
from atlas3d_v2.step3_3dsr_pipeline import _atomic_append_jsonl
from atlas3d_v2.step3_core import (
    _so3_equivariant_center,
    extract_core_gated_foreground_cloud,
    measure_world_extents,
)
from atlas3d_v2.vsi_bench_prep import (
    compare_vsi_video_paired,
    score_vsi_predictions,
)

# Public question templates supported by the VSI-Bench compiler.
RX_REL_DIST = re.compile(r"which of these objects \(([^)]+)\) is the (closest|furthest) to the (.+?)\?\s*$", re.I)
RX_REL_DIR_E = re.compile(r"If I am standing by the (.+?) and facing the (.+?), is the (.+?) to the left or the right of", re.I)
RX_REL_DIR_M = re.compile(r"If I am standing by the (.+?) and facing the (.+?), is the (.+?) to my left, right, or back\?", re.I)
RX_REL_DIR_H = re.compile(r"If I am standing by the (.+?) and facing the (.+?), is the (.+?) to my front-left, front-right, back-left, or back-right\?", re.I)
RX_ABS_DIST = re.compile(r"what is the distance between the (.+?) and the (.+?) \(in meters\)\?\s*$", re.I)
RX_OBJ_SIZE = re.compile(r"longest dimension \(length, width, or height\) of the (.+?), measured in (centimeters|meters)\?\s*$", re.I)

IN_SCOPE_SIM3_TYPES = {
    "object_rel_distance",
    "object_rel_direction_easy",
    "object_rel_direction_medium",
    "object_rel_direction_hard",
}
METRIC_TYPES = {"object_abs_distance", "object_size_estimation", "room_size_estimation"}


def compile_vsi_question(rec: Dict[str, Any]) -> Dict[str, Any]:
    qt = str(rec["question_type"]).strip()
    q_line = str(rec["question"]).splitlines()[0].strip()

    if qt == "object_rel_distance":
        m = RX_REL_DIST.search(q_line)
        if not m:
            raise ValueError(f"Unparsed object_rel_distance: {q_line}")
        cands = [canonical_entity_key(c) for c in m.group(1).split(",") if c.strip()]
        mode = m.group(2).lower()
        anchor = canonical_entity_key(m.group(3))
        return {
            "op": "OP_DIST_ORDER",
            "anchor": anchor,
            "candidates": cands,
            "mode": mode,
            "entities": sorted(set([anchor] + cands)),
        }

    if qt in ("object_rel_direction_easy", "object_rel_direction_medium", "object_rel_direction_hard"):
        rx = RX_REL_DIR_E if qt.endswith("_easy") else (RX_REL_DIR_M if qt.endswith("_medium") else RX_REL_DIR_H)
        m = rx.search(q_line)
        if not m:
            raise ValueError(f"Unparsed {qt}: {q_line}")
        stand = canonical_entity_key(m.group(1))
        face = canonical_entity_key(m.group(2))
        target = canonical_entity_key(m.group(3))
        return {
            "op": "OP_ANCHOR_SECTOR",
            "granularity": qt.split("_")[-1],
            "stand": stand,
            "face": face,
            "target": target,
            "entities": sorted({stand, face, target}),
        }

    if qt == "object_abs_distance":
        m = RX_ABS_DIST.search(q_line)
        if not m:
            raise ValueError(f"Unparsed object_abs_distance: {q_line}")
        a = canonical_entity_key(m.group(1))
        b = canonical_entity_key(m.group(2))
        return {"op": "OP_METRIC_SURF_DIST", "anchor": a, "target": b, "unit": "meters", "entities": sorted({a, b})}

    if qt == "object_size_estimation":
        m = RX_OBJ_SIZE.search(q_line)
        if not m:
            raise ValueError(f"Unparsed object_size_estimation: {q_line}")
        t = canonical_entity_key(m.group(1))
        return {"op": "OP_METRIC_OBB_EXTENT", "target": t, "unit": m.group(2).lower(), "entities": [t]}

    if qt == "room_size_estimation":
        return {"op": "OP_METRIC_ALPHA_AREA", "unit": "sqm", "entities": []}

    return {"op": "OUT_OF_SCOPE_OP", "entities": []}


def cmd_compile_vsi(args: argparse.Namespace) -> None:
    recs = load_jsonl(args.manifest)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_file)), exist_ok=True)
    op_counts: Dict[str, int] = defaultdict(int)
    vid_nouns: Dict[str, set] = defaultdict(set)
    with open(args.out_file, "w", encoding="utf-8") as fw:
        for r in recs:
            prog = compile_vsi_question(r)
            op_counts[prog["op"]] += 1
            for e in prog.get("entities", []):
                vid_nouns[str(r["video_id"])].add(e)
            fw.write(json.dumps({
                "question_id": str(r["question_id"]),
                "video_id": str(r["video_id"]),
                "question_type": str(r["question_type"]),
                "program": prog,
            }, ensure_ascii=False) + "\n")
    print(f"[VSI compile DONE] n={len(recs)} ops={dict(sorted(op_counts.items()))} unique_vid_nouns={sum(len(v) for v in vid_nouns.values())} -> {args.out_file}", flush=True)


def _generate_text(worker: Batch4VLMWorker, imgs: Sequence[Image.Image], prompt: str, max_px: int, max_new_tokens: int) -> str:
    if worker.backend == "mock":
        return "__MOCK__"
    inputs, seq_len = worker._prepare_inputs(imgs, prompt, max_px=max_px)
    tok = getattr(worker.processor, "tokenizer", worker.processor)
    with worker.torch.inference_mode():
        out_ids = worker.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=getattr(tok, "eos_token_id", None),
        )
    gen = out_ids[0][seq_len:]
    return tok.decode(gen, skip_special_tokens=True).strip()


def _generate_text_batch(
    worker: Batch4VLMWorker,
    items: Sequence[Tuple[Sequence[Image.Image], str]],
    max_px: int,
    max_new_tokens: int,
) -> List[str]:
    if worker.backend == "mock":
        return ["__MOCK__" for _ in items]
    if len(items) == 1:
        return [_generate_text(worker, items[0][0], items[0][1], max_px=max_px, max_new_tokens=max_new_tokens)]
    tok = getattr(worker.processor, "tokenizer", worker.processor)
    orig_pad = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    try:
        texts = []
        flat_imgs: List[Image.Image] = []
        for imgs, pr in items:
            scaled = [resize_max_pixels(im.convert("RGB"), max_px) for im in imgs]
            flat_imgs.extend(scaled)
            content = [{"type": "image", "image": im} for im in scaled]
            content.append({"type": "text", "text": pr})
            texts.append(worker.processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True))
        inputs = worker.processor(text=texts, images=flat_imgs, padding=True, return_tensors="pt")
        first_dev = next(worker.model.parameters()).device
        inputs = {k: (v.to(first_dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
        in_len = int(inputs["input_ids"].shape[1])
        with worker.torch.inference_mode():
            out_ids = worker.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=getattr(tok, "eos_token_id", None),
            )
        return [tok.decode(row[in_len:], skip_special_tokens=True).strip() for row in out_ids]
    finally:
        tok.padding_side = orig_pad


def _parse_multi_phrase_boxes_strict(
    raw_text: str, phrases: Sequence[str], orig_w: int, orig_h: int
) -> Tuple[Dict[str, List[float]], str]:
    if raw_text == "__MOCK__":
        # Deterministic distinct boxes for mock E2E testing
        out = {}
        for i, ph in enumerate(phrases):
            x1 = 0.08 * orig_w + ((i * 97) % max(10, int(0.45 * orig_w)))
            y1 = 0.12 * orig_h + ((i * 53) % max(10, int(0.35 * orig_h)))
            x2 = min(orig_w - 2.0, x1 + 0.25 * orig_w)
            y2 = min(orig_h - 2.0, y1 + 0.30 * orig_h)
            out[ph] = [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
        return out, "MOCK"

    txt = strip_single_fence(raw_text)
    pos = txt.find("{")
    if pos < 0:
        return {}, "NO_JSON_OBJ"
    try:
        dec = json.JSONDecoder(object_pairs_hook=_strict_no_dup_pairs)
        data, _end = dec.raw_decode(txt, pos)
    except Exception:
        return {}, "JSON_PARSE_FAIL"
    if not isinstance(data, dict):
        return {}, "NOT_DICT"
    low_map = {canonical_entity_key(k): v for k, v in data.items()}
    boxes: Dict[str, List[float]] = {}
    bad_coords = False
    for ph in phrases:
        val = low_map.get(canonical_entity_key(ph))
        if val is None:
            continue
        if not isinstance(val, (list, tuple)) or len(val) != 4:
            bad_coords = True
            continue
        if any(isinstance(c, bool) for c in val):
            bad_coords = True
            continue
        try:
            x1, y1, x2, y2 = [float(c) for c in val]
        except (TypeError, ValueError):
            bad_coords = True
            continue
        if not all(math.isfinite(c) for c in (x1, y1, x2, y2)):
            bad_coords = True
            continue
        if not (0.0 <= x1 < x2 <= 1000.0 and 0.0 <= y1 < y2 <= 1000.0):
            bad_coords = True
            continue
        # Interpret coordinates on the [0, 1000] scale specified in the grounding prompt.
        x1, x2 = (x1 / 1000.0) * orig_w, (x2 / 1000.0) * orig_w
        y1, y2 = (y1 / 1000.0) * orig_h, (y2 / 1000.0) * orig_h
        x1 = max(0.0, min(float(orig_w - 1), x1))
        y1 = max(0.0, min(float(orig_h - 1), y1))
        x2 = max(0.0, min(float(orig_w), x2))
        y2 = max(0.0, min(float(orig_h), y2))
        if x2 - x1 >= 4.0 and y2 - y1 >= 4.0:
            boxes[ph] = [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
    status = "OK" if (boxes or not bad_coords) else "COORDS_REJECTED"
    return boxes, status


def _parse_multi_phrase_boxes(raw_text: str, phrases: Sequence[str], orig_w: int, orig_h: int) -> Dict[str, List[float]]:
    boxes, _ = _parse_multi_phrase_boxes_strict(raw_text, phrases, orig_w, orig_h)
    return boxes


def cmd_ground_vsi(args: argparse.Namespace) -> None:
    _pins = _early_cuda_pin(args.backend, "single")
    recs = load_jsonl(args.manifest)
    comps = {str(c["question_id"]): c["program"] for c in load_jsonl(args.compile_file)}
    vid_nouns: Dict[str, set] = defaultdict(set)
    vid_frames: Dict[str, List[str]] = {}
    for r in recs:
        vid = str(r["video_id"])
        vid_frames[vid] = list(r["frames_32"])
        pr = comps[str(r["question_id"])]
        for e in pr.get("entities", []):
            vid_nouns[vid].add(e)

    slots = [int(s) for s in args.slots.split(",") if s.strip()]
    target_vids = sorted(vid_nouns.keys())
    if args.pilot_json:
        pinfo = json.load(open(args.pilot_json, "r", encoding="utf-8"))
        pset = set(pinfo["video_ids"])
        target_vids = [v for v in target_vids if v in pset]
    n_shards = int(getattr(args, "num_shards", 1))
    shard_idx = int(getattr(args, "shard_idx", 0))
    if n_shards > 1:
        if not (0 <= shard_idx < n_shards):
            raise ValueError(f"Invalid --shard-idx={shard_idx} for --num-shards={n_shards}")
        target_vids = [v for i, v in enumerate(target_vids) if (i % n_shards) == shard_idx]

    reqs: List[Tuple[str, int, str, List[str]]] = []
    for vid in target_vids:
        nouns = sorted(vid_nouns[vid])
        if not nouns:
            continue
        f32 = vid_frames[vid]
        for s in slots:
            reqs.append((vid, s, f32[s], nouns))

    done = {}
    if os.path.exists(args.out_file):
        for r in load_jsonl(args.out_file):
            done[(str(r["video_id"]), int(r["slot"]))] = r
    pending = [req for req in reqs if (req[0], req[1]) not in done]
    print(f"[VSI ground] shard={shard_idx}/{n_shards} vids={len(target_vids)} slots={slots} total_calls={len(reqs)} pending={len(pending)}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_file)), exist_ok=True)
    if pending:
        worker = Batch4VLMWorker(args.family, args.backend, args.model_dir, device_mode="single", use_logits_to_keep=True)
        bs = max(1, int(getattr(args, "batch_size", 8)))
        try:
            t0 = time.time()
            done_n = 0
            for start in range(0, len(pending), bs):
                chunk = pending[start : start + bs]
                batch_in: List[Tuple[Sequence[Image.Image], str]] = []
                meta_chunk: List[Tuple[str, int, List[str], int, int]] = []
                for vid, slot, fpath, nouns in chunk:
                    if args.backend == "mock":
                        ow, oh = 640, 480
                        im = Image.new("RGB", (64, 64), (100, 120, 140))
                    else:
                        with Image.open(fpath) as im_f:
                            ow, oh = im_f.size
                            im = resize_max_pixels(im_f.convert("RGB"), 240000)
                    prompt = (
                        "Detect each listed object ONLY if clearly visible in this image. "
                        "Return ONLY a JSON object mapping each object name to [x1, y1, x2, y2] "
                        "in normalized integer coordinates (0 to 1000) or null if absent.\n"
                        f"Objects: {json.dumps(nouns)}"
                    )
                    batch_in.append(([im], prompt))
                    meta_chunk.append((vid, slot, nouns, ow, oh))
                raws = _generate_text_batch(worker, batch_in, max_px=240000, max_new_tokens=192)
                for (vid, slot, nouns, ow, oh), raw in zip(meta_chunk, raws):
                    boxes, pstat = _parse_multi_phrase_boxes_strict(raw, nouns, ow, oh)
                    rec = {
                        "video_id": vid,
                        "slot": slot,
                        "orig_wh": [ow, oh],
                        "phrases": nouns,
                        "boxes": boxes,
                        "parse_status": pstat,
                        "raw_text": raw,
                    }
                    _atomic_append_jsonl(args.out_file, rec)
                    done[(vid, slot)] = rec
                    done_n += 1
                if done_n % 80 == 0 or done_n == len(pending) or (done_n // 80) > ((done_n - len(chunk)) // 80):
                    vr = worker.vram_stats_mib()
                    print(f"[VSI ground] {done_n}/{len(pending)} elapsed={time.time()-t0:.1f}s vram={vr.get('peak_reserved_mib')}MiB", flush=True)
        finally:
            worker.close()

    # Compute grounding recall stats across unique (video_id, noun)
    found_pairs = set()
    all_pairs = set()
    for vid in target_vids:
        for n in vid_nouns[vid]:
            all_pairs.add((vid, n))
        for s in slots:
            r = done.get((vid, s))
            if r:
                for n in r["boxes"]:
                    found_pairs.add((vid, n))
    print(f"[VSI ground DONE] pair_recall={len(found_pairs)}/{len(all_pairs)} ({100.0*len(found_pairs)/max(1,len(all_pairs)):.2f}%) -> {args.out_file}", flush=True)


def _pairwise_surface_q05_witness(
    pts_a: np.ndarray, pts_b: np.ndarray
) -> Tuple[List[float], List[float], List[float], List[float], float, float]:
    pa = pts_a[:: max(1, len(pts_a) // 160)]
    pb = pts_b[:: max(1, len(pts_b) // 160)]
    dmat = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=-1).reshape(-1)
    order = np.argsort(dmat, kind="mergesort")
    pos = 0.05 * (len(dmat) - 1)
    k0 = int(math.floor(pos))
    k1 = int(math.ceil(pos))
    alpha = float(pos - k0)
    idx0 = int(order[k0])
    idx1 = int(order[k1])
    nb = len(pb)
    d_q05 = float((1.0 - alpha) * dmat[idx0] + alpha * dmat[idx1])
    return (
        _rvec(pa[idx0 // nb]),
        _rvec(pb[idx0 % nb]),
        _rvec(pa[idx1 // nb]),
        _rvec(pb[idx1 % nb]),
        _rfloat(alpha),
        d_q05,
    )


def _pairwise_surface_q05(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    return _pairwise_surface_q05_witness(pts_a, pts_b)[-1]


def _world_extents_with_intervals(pts_w: np.ndarray, up_world: np.ndarray) -> Dict[str, Any]:
    """Compute world extents matching step3_core.measure_world_extents plus raw [lo, hi] interval endpoints."""
    from scipy.spatial import ConvexHull

    u = np.asarray(up_world, dtype=np.float64)
    u = u / max(1e-9, float(np.linalg.norm(u)))
    ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.8 else np.array([0.0, 0.0, 1.0])
    e1 = ref - (ref @ u) * u
    e1 /= max(1e-9, float(np.linalg.norm(e1)))
    e2 = np.cross(u, e1)
    z = pts_w @ u
    h_lo, h_hi = float(np.percentile(z, 3)), float(np.percentile(z, 97))
    p = np.column_stack([pts_w @ e1, pts_w @ e2])
    if len(p) >= 2:
        p_c = p - np.mean(p, axis=0)
        cov = np.cov(p_c.T) if len(p) > 2 else np.eye(2)
        _, vecs = np.linalg.eigh(cov)
        vt = vecs[:, ::-1].T
        proj = p_c @ vt.T
        if len(p) >= 8:
            lo = np.percentile(proj, 3, axis=0)
            hi = np.percentile(proj, 97, axis=0)
            keep = np.all((proj >= lo) & (proj <= hi), axis=1)
            q = p[keep] if keep.sum() >= 4 else p
        else:
            q = p
        try:
            hull = q[ConvexHull(q).vertices]
            best_area = float("inf")
            best_uv = ([0.0, 0.0], [0.0, 0.0])
            for i in range(len(hull)):
                edge = hull[(i + 1) % len(hull)] - hull[i]
                en = float(np.linalg.norm(edge))
                if en < 1e-12:
                    continue
                bu = edge / en
                bv = np.array([-bu[1], bu[0]], dtype=np.float64)
                pu = hull @ bu
                pv = hull @ bv
                u_lo, u_hi = float(np.min(pu)), float(np.max(pu))
                v_lo, v_hi = float(np.min(pv)), float(np.max(pv))
                area = (u_hi - u_lo) * (v_hi - v_lo)
                if area < best_area:
                    best_area = area
                    if (u_hi - u_lo) >= (v_hi - v_lo):
                        best_uv = ([u_lo, u_hi], [v_lo, v_hi])
                    else:
                        best_uv = ([v_lo, v_hi], [u_lo, u_hi])
        except Exception:
            q_pc = (q - np.mean(q, axis=0)) @ vt.T
            p0_lo, p0_hi = float(np.min(q_pc[:, 0])), float(np.max(q_pc[:, 0]))
            p1_lo, p1_hi = float(np.min(q_pc[:, 1])), float(np.max(q_pc[:, 1]))
            best_uv = ([p0_lo, p0_hi], [p1_lo, p1_hi]) if (p0_hi - p0_lo) >= (p1_hi - p1_lo) else ([p1_lo, p1_hi], [p0_lo, p0_hi])
    else:
        best_uv = ([0.0, 0.0], [0.0, 0.0])
    ext_ref = measure_world_extents(pts_w, up_world)
    return {
        "height_q03_q97_m": [_rfloat(h_lo), _rfloat(h_hi)],
        "horiz_u_m": [_rfloat(best_uv[0][0]), _rfloat(best_uv[0][1])],
        "horiz_v_m": [_rfloat(best_uv[1][0]), _rfloat(best_uv[1][1])],
        "ext": ext_ref,
    }


def _fuse_entity_clouds(
    obs_list: Sequence[Dict[str, Any]],
    scene_scale: float,
    two_view_mode: str = "legacy",
) -> Optional[Dict[str, Any]]:
    if not obs_list:
        return None
    cents = np.stack([o["centroid_w"] for o in obs_list], axis=0)
    if len(obs_list) >= 3:
        med_c = _so3_equivariant_center(cents)
        dists = np.linalg.norm(cents - med_c, axis=-1)
        mad = float(np.median(dists))
        thr = max(0.35 * scene_scale, 2.5 * mad)
        kept = [o for o, d in zip(obs_list, dists) if d <= thr]
        if len(kept) < 2:
            order = np.argsort(dists)[:2]
            kept = [obs_list[int(k)] for k in order]
    elif len(obs_list) == 2 and two_view_mode == "reject":
        if float(np.linalg.norm(cents[0] - cents[1])) > 0.35 * scene_scale:
            return {"ambiguous_2view": True}
        kept = list(obs_list)
    else:
        kept = list(obs_list)

    all_pts = np.concatenate([o["pts_w"] for o in kept], axis=0)
    non_trunc = [o for o in kept if not o["trunc_any"]]
    non_trunc_pts = np.concatenate([o["pts_w"] for o in non_trunc], axis=0) if non_trunc else None
    return {
        "n_obs": len(kept),
        "n_non_trunc": len(non_trunc),
        "pts_w": all_pts,
        "pts_w_non_trunc": non_trunc_pts,
        "centroid_w": _so3_equivariant_center(all_pts),
    }


def _legacy_match_option_str(options: Sequence[str], target_text: str) -> Optional[str]:
    tl = target_text.strip().lower()
    for opt in options:
        m = re.match(r"^\s*([A-I])\.\s*(.+?)\s*$", str(opt), re.I)
        if m:
            letter, body = m.group(1).upper(), m.group(2).strip().lower()
            if body == tl or tl in body.split():
                return letter
    for i, opt in enumerate(options):
        if tl == str(opt).strip().lower():
            return OPTION_LETTERS_9[i]
    return None


def _match_option_str(options: Sequence[str], target_text: str) -> Optional[str]:
    return match_vsi_option_exact_first(options, target_text)


def _resolve_vsi_slot_to_row(z: Any, n_geom: int) -> Dict[int, int]:
    if "slots" in z:
        return {int(sl): gi for gi, sl in enumerate(np.asarray(z["slots"], dtype=np.int32).tolist())}
    if n_geom <= 0 or 32 % n_geom != 0:
        raise ValueError(f"Cannot infer frame slots from len(Q)={n_geom} without explicit slots array in npz")
    step_g = 32 // n_geom
    return {gi * step_g: gi for gi in range(n_geom)}


def cmd_merge_ground_shards(args: argparse.Namespace) -> None:
    recs = load_jsonl(args.manifest)
    comps = {str(c["question_id"]): c["program"] for c in load_jsonl(args.compile_file)}
    slots = [int(s) for s in args.slots.split(",") if s.strip()]
    exp_vids = sorted({
        str(r["video_id"])
        for r in recs
        if comps[str(r["question_id"])].get("entities")
    })
    exp_keys = {(vid, s) for vid in exp_vids for s in slots}
    merged: Dict[Tuple[str, int], Dict[str, Any]] = {}
    shard_vid_sets: List[set] = []
    for sp in args.shard_files:
        rows = load_jsonl(sp)
        svids = set()
        for r in rows:
            k = (str(r["video_id"]), int(r["slot"]))
            svids.add(k[0])
            if k in merged:
                raise RuntimeError(f"Duplicate grounded key {k} across shards (overlap at {sp})")
            merged[k] = r
        shard_vid_sets.append(svids)
    for i in range(len(shard_vid_sets)):
        for j in range(i + 1, len(shard_vid_sets)):
            ov = shard_vid_sets[i] & shard_vid_sets[j]
            if ov:
                raise RuntimeError(f"Shard video overlap between shard {i} and {j}: {sorted(ov)[:5]}")
    missing = exp_keys - set(merged.keys())
    extra = set(merged.keys()) - exp_keys
    if missing or extra:
        raise RuntimeError(f"Merged ground keys mismatch: missing={len(missing)} extra={len(extra)}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out_file)), exist_ok=True)
    tmp = f"{args.out_file}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fw:
        for k in sorted(merged.keys()):
            fw.write(json.dumps(merged[k], ensure_ascii=False) + "\n")
    os.replace(tmp, args.out_file)
    print(f"[VSI merge-ground-shards DONE] merged={len(merged)} keys (exp={len(exp_keys)}) -> {args.out_file}", flush=True)


def cmd_solve_vsi(args: argparse.Namespace) -> None:
    recs = load_jsonl(args.manifest)
    comps = {str(c["question_id"]): c["program"] for c in load_jsonl(args.compile_file)}
    g_by_vid_slot: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for g in load_jsonl(args.ground_file):
        g_by_vid_slot[(str(g["video_id"]), int(g["slot"]))] = g

    if args.pilot_json:
        pinfo = json.load(open(args.pilot_json, "r", encoding="utf-8"))
        pset = set(pinfo["video_ids"])
        recs = [r for r in recs if str(r["video_id"]) in pset]

    by_vid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by_vid[str(r["video_id"])].append(r)

    slots = sorted({s for (_, s) in g_by_vid_slot.keys()})
    is_metric = bool(args.is_metric)
    two_view_mode = getattr(args, "two_view_mode", "legacy")
    opt_mode = getattr(args, "option_matcher", "exact_first")
    match_fn = match_vsi_option_exact_first if opt_mode == "exact_first" else _legacy_match_option_str

    out_rows: Dict[str, Dict[str, Any]] = {}
    tbl_by_qid: Dict[str, str] = {}
    reason_counts: Dict[str, int] = defaultdict(int)
    adopted_by_qt: Dict[str, int] = defaultdict(int)
    total_by_qt: Dict[str, int] = defaultdict(int)
    n_replayed = 0

    for vid, vrows in sorted(by_vid.items()):
        slug = vid.replace("/", "__")
        npz_path = os.path.join(args.geom_dir, "scenes", f"{slug}.npz")
        if not os.path.exists(npz_path):
            raise FileNotFoundError(f"Missing geometry npz: {npz_path}")
        with np.load(npz_path, allow_pickle=False) as z:
            Q = np.asarray(z["Q_c2w"], dtype=np.float64)
            C = np.asarray(z["C_w"], dtype=np.float64)
            lp = np.asarray(z["local_pts_128"], dtype=np.float64)
            cf = np.asarray(z["conf_128"], dtype=np.float64)
            affs = np.asarray(z["affines"], dtype=np.float64)
            whs = np.asarray(z["orig_wh"], dtype=np.int32)
            scene_scale = max(0.05, float(np.asarray(z["scene_scale"]).reshape(-1)[0]))
            slot_to_row = _resolve_vsi_slot_to_row(z, len(Q))

        # SO(3)-equivariant averaged camera upright (-Y_cam)
        u_raw = -np.sum(Q[:, :, 1], axis=0)
        un = float(np.linalg.norm(u_raw))
        u_w = (u_raw / un) if un > 1e-9 else np.array([0.0, -1.0, 0.0], dtype=np.float64)

        # Fuse observed entities across grounded slots using explicit slot->row mapping
        needed_ents = set()
        for r in vrows:
            needed_ents.update(comps[str(r["question_id"])].get("entities", []))

        fused_ents: Dict[str, Optional[Dict[str, Any]]] = {}
        for ent in sorted(needed_ents):
            obs = []
            for s in slots:
                gi = slot_to_row.get(s)
                if gi is None:
                    continue
                gr = g_by_vid_slot.get((vid, s))
                if not gr or ent not in gr["boxes"]:
                    continue
                fg = extract_core_gated_foreground_cloud(
                    gr["boxes"][ent], (int(whs[gi][0]), int(whs[gi][1])),
                    affs[gi], lp[gi], cf[gi], Q[gi], C[gi], scene_scale,
                )
                if fg is not None:
                    obs.append(fg)
            fused_ents[ent] = _fuse_entity_clouds(obs, scene_scale, two_view_mode=two_view_mode)

        for r in vrows:
            qid = str(r["question_id"])
            qt = str(r["question_type"])
            total_by_qt[qt] += 1
            prog = comps[qid]
            op = prog["op"]
            sol: Dict[str, Any] = {"question_id": qid, "video_id": vid, "question_type": qt, "op": op, "adopted": False, "pred": None, "status": "UNSET"}
            spec_state: Optional[Dict[str, Any]] = None

            if op == "OUT_OF_SCOPE_OP":
                sol["status"] = "OUT_OF_SCOPE_OP"
            elif (op in ("OP_METRIC_SURF_DIST", "OP_METRIC_OBB_EXTENT", "OP_METRIC_ALPHA_AREA")) and not is_metric:
                sol["status"] = "UNIDENTIFIABLE_METRIC_SCALE"
            elif op == "OP_DIST_ORDER":
                anch = fused_ents.get(prog["anchor"])
                c_map = {c: fused_ents.get(c) for c in prog["candidates"]}
                if anch is None or any(v is None for v in c_map.values()):
                    sol["status"] = "ENTITY_ABSENT"
                elif anch.get("ambiguous_2view") or any(v.get("ambiguous_2view") for v in c_map.values()):
                    sol["status"] = "AMBIGUOUS_2VIEW_ENTITY"
                else:
                    raw_dists = [(c, _pairwise_surface_q05(anch["pts_w"], c_map[c]["pts_w"])) for c in prog["candidates"]]
                    sorted_dists = sorted([(d, c) for c, d in raw_dists], key=lambda x: x[0], reverse=(prog["mode"] == "furthest"))
                    margin = abs(sorted_dists[1][0] - sorted_dists[0][0]) / scene_scale
                    if margin < 0.03:
                        sol["status"] = "AMBIGUOUS_MARGIN"
                    else:
                        letter = match_fn(r["options"], sorted_dists[0][1])
                        if letter is None:
                            sol["status"] = "OPTION_MATCH_FAIL"
                        else:
                            sol.update({"adopted": True, "pred": letter, "status": "ADOPTED_OK"})
                            spec_state = {
                                "schema_ver": SPEC_TABLE_V2_VERSION,
                                "suite": "VSI",
                                "op": "OP_DIST_ORDER",
                                "scene_scale": _rfloat(scene_scale),
                                "anchor_obj": {"phrase": prog["anchor"], "centroid_w": _rvec(anch["centroid_w"])},
                                "cands": [
                                    {
                                        "cand_idx": idx_c,
                                        "phrase": c_ph,
                                        "centroid_w": _rvec(c_map[c_ph]["centroid_w"]),
                                        "surf_q05_sc": _rfloat(d_val / scene_scale),
                                    }
                                    for idx_c, (c_ph, d_val) in enumerate(raw_dists)
                                ],
                            }
            elif op == "OP_ANCHOR_SECTOR":
                es = fused_ents.get(prog["stand"])
                ef = fused_ents.get(prog["face"])
                et = fused_ents.get(prog["target"])
                if es is None or ef is None or et is None:
                    sol["status"] = "ENTITY_ABSENT"
                elif es.get("ambiguous_2view") or ef.get("ambiguous_2view") or et.get("ambiguous_2view"):
                    sol["status"] = "AMBIGUOUS_2VIEW_ENTITY"
                else:
                    f_raw = ef["centroid_w"] - es["centroid_w"]
                    b = build_right_handed_basis(f_raw, u_w, HeadingSource.DIRECTED_PART_ENDPOINTS, min_proj_norm=0.04 * scene_scale)
                    if b["status"] != "OK":
                        sol["status"] = b["status"]
                    else:
                        d_vec = et["centroid_w"] - es["centroid_w"]
                        pr = float(b["right"] @ d_vec)
                        pf = float(b["forward"] @ d_vec)
                        hr = float(math.hypot(pr, pf))
                        if hr < 0.04 * scene_scale:
                            sol["status"] = "ORIGIN_COINCIDENT"
                        else:
                            az = math.degrees(math.atan2(pr, pf))
                            gran = prog["granularity"]
                            if gran == "easy":
                                clr = min(abs(az), 180.0 - abs(az))
                                lbl = "right" if az > 0.0 else "left"
                                cutoffs = [0.0, 180.0]
                            elif gran == "medium":
                                clr = min(abs(az), abs(abs(az) - 135.0))
                                lbl = "back" if abs(az) >= 135.0 else ("right" if az > 0.0 else "left")
                                cutoffs = [0.0, 135.0]
                            else:
                                clr = min(abs(az), 180.0 - abs(az), abs(abs(az) - 90.0))
                                cutoffs = [0.0, 90.0, 180.0]
                                if 0.0 <= az < 90.0:
                                    lbl = "front-right"
                                elif -90.0 <= az < 0.0:
                                    lbl = "front-left"
                                elif az >= 90.0:
                                    lbl = "back-right"
                                else:
                                    lbl = "back-left"
                            if clr < 4.5:
                                sol["status"] = "BOUNDARY_AMBIGUOUS"
                            else:
                                letter = match_fn(r["options"], lbl)
                                if letter is None:
                                    sol["status"] = "OPTION_MATCH_FAIL"
                                else:
                                    sol.update({"adopted": True, "pred": letter, "status": "ADOPTED_OK"})
                                    spec_state = {
                                        "schema_ver": SPEC_TABLE_V2_VERSION,
                                        "suite": "VSI",
                                        "op": "OP_ANCHOR_SECTOR",
                                        "scene_scale": _rfloat(scene_scale),
                                        "up_axis": _rvec(u_w),
                                        "stand_obj": {"phrase": prog["stand"], "centroid_w": _rvec(es["centroid_w"])},
                                        "face_obj": {"phrase": prog["face"], "centroid_w": _rvec(ef["centroid_w"])},
                                        "query_obj": {"phrase": prog["target"], "centroid_w": _rvec(et["centroid_w"])},
                                        "pr_sc": _rfloat(pr / scene_scale),
                                        "pf_sc": _rfloat(pf / scene_scale),
                                        "az_deg": _rfloat(az),
                                        "sector_cutoffs_deg": cutoffs,
                                    }
            elif op == "OP_METRIC_SURF_DIST":
                ea = fused_ents.get(prog["anchor"])
                eb = fused_ents.get(prog["target"])
                if ea is None or eb is None:
                    sol["status"] = "ENTITY_ABSENT"
                elif ea.get("ambiguous_2view") or eb.get("ambiguous_2view"):
                    sol["status"] = "AMBIGUOUS_2VIEW_ENTITY"
                else:
                    p0a, p0b, p1a, p1b, alpha_q, dist_m = _pairwise_surface_q05_witness(ea["pts_w"], eb["pts_w"])
                    sol.update({"adopted": True, "pred": round(dist_m, 3), "status": "ADOPTED_OK"})
                    spec_state = {
                        "schema_ver": SPEC_TABLE_V2_VERSION,
                        "suite": "VSI",
                        "op": "OP_METRIC_SURF_DIST",
                        "scene_scale": _rfloat(scene_scale),
                        "anchor_obj": {"phrase": prog["anchor"], "centroid_w": _rvec(ea["centroid_w"])},
                        "query_obj": {"phrase": prog["target"], "centroid_w": _rvec(eb["centroid_w"])},
                        "p_lo_a": p0a,
                        "p_lo_b": p0b,
                        "p_hi_a": p1a,
                        "p_hi_b": p1b,
                        "alpha_q05": alpha_q,
                    }
            elif op == "OP_METRIC_OBB_EXTENT":
                et = fused_ents.get(prog["target"])
                if et is None:
                    sol["status"] = "ENTITY_ABSENT"
                elif et.get("ambiguous_2view"):
                    sol["status"] = "AMBIGUOUS_2VIEW_ENTITY"
                elif et["pts_w_non_trunc"] is None:
                    sol["status"] = "EXTENT_CROPPED"
                else:
                    wres = _world_extents_with_intervals(et["pts_w_non_trunc"], u_w)
                    ext = wres["ext"]
                    val_m = max(ext["HEIGHT"], ext["HORIZ_LENGTH"], ext["HORIZ_WIDTH"])
                    val = val_m * (100.0 if prog["unit"] == "centimeters" else 1.0)
                    sol.update({"adopted": True, "pred": round(val, 2), "status": "ADOPTED_OK"})
                    spec_state = {
                        "schema_ver": SPEC_TABLE_V2_VERSION,
                        "suite": "VSI",
                        "op": "OP_METRIC_OBB_EXTENT",
                        "scene_scale": _rfloat(scene_scale),
                        "up_axis": _rvec(u_w),
                        "query_obj": {"phrase": prog["target"], "centroid_w": _rvec(et["centroid_w"])},
                        "height_q03_q97_m": wres["height_q03_q97_m"],
                        "horiz_u_m": wres["horiz_u_m"],
                        "horiz_v_m": wres["horiz_v_m"],
                    }
            elif op == "OP_METRIC_ALPHA_AREA":
                g_vecs = np.asarray([Q[s_i] @ np.array([0.0, 0.0, 1.0]) for s_i in range(len(Q))])
                b_ref = build_right_handed_basis(g_vecs[0], u_w, HeadingSource.CAMERA_AXIS)
                if b_ref["status"] != "OK":
                    sol["status"] = "BASIS_FAIL"
                else:
                    angs = [math.atan2(float(b_ref["right"] @ g), float(b_ref["forward"] @ g)) for g in g_vecs]
                    span_deg = math.degrees(max(angs) - min(angs))
                    if span_deg < 60.0:
                        sol["status"] = "PARTIAL_ROOM_OBSERVED"
                    else:
                        from scipy.spatial import ConvexHull
                        pts_all = np.einsum("sij,shwj->shwi", Q, lp) + C[:, None, None, :]
                        mask_all = np.all(np.isfinite(pts_all), axis=-1) & (cf > float(np.percentile(cf[cf > 0], 25)) if np.any(cf > 0) else True)
                        pw = pts_all[mask_all]
                        if len(pw) < 100:
                            sol["status"] = "SPARSE_POINTS"
                        else:
                            sub = pw[:: max(1, len(pw) // 4000)]
                            xy = np.column_stack([sub @ b_ref["right"], sub @ b_ref["forward"]])
                            lo = np.percentile(xy, 2, axis=0)
                            hi = np.percentile(xy, 98, axis=0)
                            xy_c = xy[np.all((xy >= lo) & (xy <= hi), axis=1)]
                            if len(xy_c) >= 16:
                                hull = ConvexHull(xy_c)
                                verts = xy_c[hull.vertices]
                                area = float(hull.volume)
                            else:
                                verts = np.zeros((0, 2), dtype=np.float64)
                                area = 0.0
                            if area <= 0.5 or len(verts) < 3:
                                sol["status"] = "DEGENERATE_AREA"
                            else:
                                sol.update({"adopted": True, "pred": round(area, 2), "status": "ADOPTED_OK"})
                                spec_state = {
                                    "schema_ver": SPEC_TABLE_V2_VERSION,
                                    "suite": "VSI",
                                    "op": "OP_METRIC_ALPHA_AREA",
                                    "scene_scale": _rfloat(scene_scale),
                                    "up_axis": _rvec(u_w),
                                    "obs_span_deg": _rfloat(span_deg),
                                    "hull_vertices_xy_m": [[_rfloat(pt[0]), _rfloat(pt[1])] for pt in verts.tolist()],
                                }

            reason_counts[sol["status"]] += 1
            if sol["adopted"]:
                if spec_state is None:
                    raise RuntimeError(f"Missing spec_state for adopted qid={qid} op={op}")
                validate_vsi_zero_string_leak(spec_state, prog.get("entities", []))
                tbl_txt = assert_spec_table_v2_roundtrip(spec_state)
                replay_pred = solve_vsi_from_spec_table_v2(
                    tbl_txt, r, match_option_fn=match_fn, allowed_entities=prog.get("entities", [])
                )
                if replay_pred != sol["pred"]:
                    raise AssertionError(
                        f"VSI SPEC_TABLE_v2 replay mismatch qid={qid} op={op}: replay={replay_pred!r} != sol={sol['pred']!r}"
                    )
                n_replayed += 1
                adopted_by_qt[qt] += 1
                tbl_by_qid[qid] = tbl_txt
            out_rows[qid] = sol

    os.makedirs(args.out_dir, exist_ok=True)
    cpu_path = os.path.join(args.out_dir, "solver_vsi.jsonl")
    with open(cpu_path, "w", encoding="utf-8") as fw:
        for r in recs:
            fw.write(json.dumps(out_rows[str(r["question_id"])], ensure_ascii=False) + "\n")
    tbl_path = os.path.join(args.out_dir, "spec_tables_vsi.json")
    with open(tbl_path, "w", encoding="utf-8") as ft:
        json.dump(
            {
                "schema_ver": SPEC_TABLE_V2_VERSION,
                "is_metric": is_metric,
                "two_view_mode": two_view_mode,
                "option_matcher": opt_mode,
                "n_replayed": n_replayed,
                "replay_mismatches": 0,
                "tbl_by_qid": tbl_by_qid,
            },
            ft,
            ensure_ascii=False,
        )
    meta = {
        "n_rows": len(recs),
        "n_adopted": len(tbl_by_qid),
        "n_replayed": n_replayed,
        "replay_mismatches": 0,
        "is_metric": is_metric,
        "two_view_mode": two_view_mode,
        "option_matcher": opt_mode,
        "reason_counts": dict(sorted(reason_counts.items())),
        "adopted_by_qt": {qt: {"adopted": adopted_by_qt[qt], "total": total_by_qt[qt]} for qt in sorted(total_by_qt)},
    }
    with open(os.path.join(args.out_dir, "solver_vsi_summary.json"), "w", encoding="utf-8") as fm:
        json.dump(meta, fm, indent=2)
    print(f"[VSI solve DONE] adopted={len(tbl_by_qid)}/{len(recs)} replayed={n_replayed} mismatches=0 reasons={meta['reason_counts']}", flush=True)


def _format_vsi_prompt(rec: Dict[str, Any], tbl_str: str = "") -> Tuple[str, bool]:
    opts = rec.get("options")
    is_mc = isinstance(opts, list) and len(opts) > 0
    q = str(rec["question"]).strip()
    if tbl_str:
        extra = (
            f"\nExplicit Computed 3D Geometry Table:\n{tbl_str}\n"
            "Frame note: az_deg = atan2(pr_sc, pf_sc) in [-180, 180] deg around up_axis "
            "(0 deg = forward, +90 deg = right, -90 deg = left); surf_q05_sc is scene-scale-normalized 5th-percentile surface distance.\n"
        )
    else:
        extra = "\n"
    if is_mc:
        opt_block = "\n".join(str(o) for o in opts)
        return f"{q}{extra}Options:\n{opt_block}\nAnswer with ONE option letter ONLY.", True
    return f"{q}{extra}Answer with ONE numeric value ONLY (no units, words, or explanation).", False


_STRICT_NUM_RE = re.compile(
    r"^\s*([-+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d+\.?|\.\d+)(?:[eE][-+]?\d+)?)\s*%?\s*$"
)
_ANY_NUM_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])([-+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d+\.?|\.\d+)(?:[eE][-+]?\d+)?)(?![A-Za-z0-9_])"
)


def _parse_numeric_answer_strict(txt: str) -> Tuple[float, str]:
    s = str(txt).strip()
    if s == "__MOCK__":
        return 1.5, "MOCK"
    if not s:
        return 0.0, "EMPTY"
    # Strip benign single-line label prefix like "Answer: 1.85"
    s_clean = re.sub(r"^(?:final\s+)?answer\s*[:=]\s*", "", s, flags=re.I).strip()
    m = _STRICT_NUM_RE.fullmatch(s_clean)
    if m:
        try:
            v = float(m.group(1).replace(",", ""))
            if math.isfinite(v):
                return v, "EXACT_NUMERIC"
        except ValueError:
            pass
    # Detect comma-decimal or mixed text/multi-number ambiguity explicitly
    scrubbed = re.sub(r"(?i)\b(?:2d|3d|v[0-9]+)\b", " ", s_clean)
    toks = _ANY_NUM_TOKEN_RE.findall(scrubbed)
    if not toks:
        return 0.0, "NON_NUMERIC"
    if len(toks) > 1 or re.search(r"\d,\d", s_clean):
        return 0.0, "AMBIGUOUS_MULTI_NUM"
    return 0.0, "FORMAT_REJECTED"


def _parse_numeric_answer(txt: str) -> float:
    val, _ = _parse_numeric_answer_strict(txt)
    return val


def _vsi_req_digest(arm_label: str, mfp: str, k_frames: int, max_px: int, qid: str, prompt: str, tbl_str: str) -> str:
    h = hashlib.sha256()
    h.update(json.dumps({
        "arm": arm_label, "mfp": mfp, "k": int(k_frames), "max_px": int(max_px),
        "qid": qid, "prompt": prompt, "tbl": tbl_str,
    }, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def cmd_eval_vlm_vsi(args: argparse.Namespace) -> None:
    _pins = _early_cuda_pin(args.backend, args.device_mode)
    recs = load_jsonl(args.manifest)
    if args.pilot_json:
        pset = set(json.load(open(args.pilot_json, "r", encoding="utf-8"))["video_ids"])
        recs = [r for r in recs if str(r["video_id"]) in pset]
    rec_qids = [str(r["question_id"]) for r in recs]

    tbl_meta = json.load(open(args.spec_tables_json, "r", encoding="utf-8")) if args.spec_tables_json else {}
    tbl_by_qid = tbl_meta.get("tbl_by_qid", {}) if tbl_meta else {}
    solver_rows = {str(r["question_id"]): r for r in load_jsonl(args.solver_file)}
    if args.strict_adopted_count > 0 and len(tbl_by_qid) != int(args.strict_adopted_count):
        raise RuntimeError(f"Expected {args.strict_adopted_count} spec tables, got {len(tbl_by_qid)}")
    exp_adopted = {q for q in rec_qids if solver_rows[q].get("adopted")}
    if tbl_by_qid and set(tbl_by_qid.keys()) != exp_adopted:
        raise RuntimeError(f"Spec table QID set mismatch vs solver adopted set: {len(tbl_by_qid)} vs {len(exp_adopted)}")

    n_frames_key = f"frames_{args.k_frames}"
    max_px = args.max_px
    os.makedirs(args.out_dir, exist_ok=True)
    tag_l = args.model_tag.lower()
    spec_tag = str(getattr(args, "spec_tag", "") or "").strip().lower()
    nat_path = args.existing_native or os.path.join(args.out_dir, f"native_{tag_l}.jsonl")
    spec_fname = f"spec_v2_{spec_tag}_{tag_l}.jsonl" if spec_tag else f"spec_v2_{tag_l}.jsonl"
    spec_path = os.path.join(args.out_dir, spec_fname)

    mfp = model_artifact_digest(args.model_dir, backend=args.backend)
    only_spec = bool(getattr(args, "only_spec_v2", False))
    run_spec = bool(args.run_spec_v2) or only_spec
    include_spec = run_spec or bool(getattr(args, "include_spec_v2", False))

    if only_spec and not args.existing_native:
        raise ValueError("--only-spec-v2 requires --existing-native pointing to frozen NATIVE jsonl")
    if args.existing_native:
        ex_rows = verify_uid_exact_set(load_jsonl(nat_path), rec_qids, arm_name=f"EXISTING_NATIVE_{args.model_tag}")
        ex_fps = {str(r.get("model_fp", "")) for r in ex_rows.values()}
        if ex_fps != {mfp} and args.backend != "mock":
            raise RuntimeError(f"Existing native model_fp mismatch: {sorted(ex_fps)} != {mfp}")

    jobs = []
    if not args.existing_native:
        jobs.append((f"NATIVE_{args.model_tag}", recs, nat_path, False))
    if run_spec:
        if not tbl_by_qid:
            raise ValueError("SPEC_V2 requested but --spec-tables-json has empty tbl_by_qid")
        ad_recs = [r for r in recs if str(r["question_id"]) in tbl_by_qid]
        jobs.append((f"SPEC_V2_{args.model_tag}" + (f"_{spec_tag.upper()}" if spec_tag else ""), ad_recs, spec_path, True))

    worker: Optional[Batch4VLMWorker] = None
    try:
        for arm_label, target_recs, out_path, is_spec in jobs:
            exp_digests: Dict[str, str] = {}
            exp_prompts: Dict[str, str] = {}
            for r in target_recs:
                qid = str(r["question_id"])
                tbl = tbl_by_qid[qid] if is_spec else ""
                pr, _ = _format_vsi_prompt(r, tbl)
                exp_prompts[qid] = pr
                exp_digests[qid] = _vsi_req_digest(arm_label, mfp, args.k_frames, max_px, qid, pr, tbl)

            done = {}
            if os.path.exists(out_path):
                for r in load_jsonl(out_path):
                    rq = str(r.get("question_id", ""))
                    if rq in exp_digests and (r.get("req_digest") in (None, exp_digests[rq])) and r.get("model_fp") == mfp:
                        done[rq] = r
            pending = [r for r in target_recs if str(r["question_id"]) not in done]
            print(f"[VSI {arm_label}] k={args.k_frames} total={len(target_recs)} pending={len(pending)}", flush=True)
            if pending:
                if worker is None:
                    worker = Batch4VLMWorker(args.family, args.backend, args.model_dir, device_mode=args.device_mode, use_logits_to_keep=True)
                by_vid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
                for r in pending:
                    by_vid[str(r["video_id"])].append(r)
                t0 = time.time()
                cnt = 0
                for vid, vrows in sorted(by_vid.items()):
                    fpaths = vrows[0][n_frames_key]
                    if args.backend == "mock":
                        imgs = [Image.new("RGB", (64, 64), (100, 120, 140)) for _ in fpaths]
                    else:
                        imgs = []
                        for fp in fpaths:
                            with Image.open(fp) as im_f:
                                imgs.append(resize_max_pixels(im_f.convert("RGB"), max_px))
                    for r in vrows:
                        qid = str(r["question_id"])
                        pr = exp_prompts[qid]
                        is_mc = isinstance(r.get("options"), list) and len(r["options"]) > 0
                        rec_out: Dict[str, Any] = {
                            "question_id": qid,
                            "video_id": vid,
                            "arm": arm_label,
                            "model_fp": mfp,
                            "k_frames": int(args.k_frames),
                            "max_px": int(max_px),
                            "req_digest": exp_digests[qid],
                        }
                        if is_mc:
                            p_idx, m_meta = worker.score_mc(imgs, pr, n_opts=len(r["options"]), max_px=max_px)
                            rec_out["pred"] = OPTION_LETTERS_9[int(p_idx)]
                            rec_out["logits_to_keep_used"] = m_meta.get("logits_to_keep_used")
                            rec_out["logits_shape"] = m_meta.get("logits_shape")
                        else:
                            raw = _generate_text(worker, imgs, pr, max_px=max_px, max_new_tokens=24)
                            pred_val, pstat = _parse_numeric_answer_strict(raw)
                            rec_out["pred"] = pred_val
                            rec_out["raw_text"] = raw
                            rec_out["parse_status"] = pstat
                        _atomic_append_jsonl(out_path, rec_out)
                        done[qid] = rec_out
                        cnt += 1
                        if cnt % 200 == 0 or cnt == len(pending):
                            vr = worker.vram_stats_mib()
                            print(f"[VSI {arm_label}] {cnt}/{len(pending)} elapsed={time.time()-t0:.1f}s vram={vr.get('peak_reserved_mib')}MiB", flush=True)
    finally:
        if worker is not None:
            worker.close()

    nat_map = verify_uid_exact_set(load_jsonl(nat_path), rec_qids, arm_name=f"NATIVE_{args.model_tag}")
    seal_files = [args.manifest, args.gold_file, args.solver_file, nat_path]
    hyb_sol = {}
    for q in rec_qids:
        sr = solver_rows[q]
        hyb_sol[q] = {"pred": sr["pred"]} if sr["adopted"] else {"pred": nat_map[q]["pred"]}

    arms: Dict[str, Dict[str, Dict[str, Any]]] = {
        f"NATIVE_{args.model_tag}": nat_map,
        f"HYBRID_{args.model_tag}_SOLVER": hyb_sol,
    }
    spec_arm_name = f"HYBRID_{args.model_tag}_SPEC_V2" + (f"_{spec_tag.upper()}" if spec_tag else "")
    if include_spec:
        if not os.path.exists(spec_path):
            raise FileNotFoundError(f"Expected SPEC_V2 output missing: {spec_path}")
        spec_map = verify_uid_exact_set(load_jsonl(spec_path), sorted(tbl_by_qid.keys()), arm_name=spec_arm_name)
        seal_files.append(spec_path)
        arms[spec_arm_name] = {
            q: (spec_map[q] if q in spec_map else nat_map[q]) for q in rec_qids
        }

    seal_suffix = f"_{spec_tag}" if spec_tag else ""
    seal_path = os.path.join(args.out_dir, f"PRE_SCORE_SEAL_VSI_{args.model_tag}{seal_suffix}.sha256")
    write_pre_score_seal(seal_path, seal_files)

    # Seal predictions and inputs before loading gold labels.
    gold = {str(k): v for k, v in json.load(open(args.gold_file, "r", encoding="utf-8")).items()}
    gold_list = [gold[q] for q in rec_qids]

    geom_sim3 = [g for g in gold_list if g["question_type"] in IN_SCOPE_SIM3_TYPES]
    adopted_sim3 = [g for g in geom_sim3 if solver_rows[str(g["question_id"])]["adopted"]]
    geom_metric = [g for g in gold_list if g["question_type"] in METRIC_TYPES]
    geom_all = [g for g in gold_list if g["question_type"] in (IN_SCOPE_SIM3_TYPES | METRIC_TYPES)]
    deb_list = [g for g in gold_list if g.get("is_debiased", True)]

    parse_fails: Dict[str, int] = {}
    for an, ap in arms.items():
        parse_fails[an] = sum(
            1 for r in ap.values()
            if r.get("parse_status") not in (None, "EXACT_NUMERIC", "MOCK")
        )

    rep: Dict[str, Any] = {
        "model_tag": args.model_tag,
        "spec_tag": spec_tag,
        "k_frames": args.k_frames,
        "max_px": max_px,
        "seal_file": seal_path,
        "numeric_parse_fail_counts": parse_fails,
        "cohorts": {},
    }
    for cname, gsub in (
        ("ALL", gold_list),
        ("IN_SCOPE_SIM3", geom_sim3),
        ("ADOPTED_SIM3", adopted_sim3),
        ("IN_SCOPE_METRIC", geom_metric),
        ("IN_SCOPE_GEOM_6", geom_all),
        ("DEBIASED", deb_list),
    ):
        if not gsub:
            continue
        scores = {an: score_vsi_predictions(ap, gsub) for an, ap in arms.items()}
        c_entry: Dict[str, Any] = {
            "scores": scores,
            "paired_hybrid_vs_native": compare_vsi_video_paired(
                arms[f"HYBRID_{args.model_tag}_SOLVER"],
                arms[f"NATIVE_{args.model_tag}"],
                gsub,
            ),
        }
        if spec_arm_name in arms:
            c_entry["paired_solver_vs_spec_v2"] = compare_vsi_video_paired(
                arms[f"HYBRID_{args.model_tag}_SOLVER"],
                arms[spec_arm_name],
                gsub,
            )
            c_entry["paired_spec_v2_vs_native"] = compare_vsi_video_paired(
                arms[spec_arm_name],
                arms[f"NATIVE_{args.model_tag}"],
                gsub,
            )
        rep["cohorts"][cname] = c_entry

    rep_fname = getattr(args, "report_name", "") or f"report_vsi_{tag_l}{seal_suffix}.json"
    out_json = os.path.join(args.out_dir, rep_fname)
    with open(out_json, "w", encoding="utf-8") as fw:
        json.dump(rep, fw, indent=2)
    print(f"[VSI eval DONE] -> {out_json}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Stage G3 VSI-Bench end-to-end evaluator.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("compile-vsi")
    pc.add_argument("--manifest", required=True)
    pc.add_argument("--out-file", required=True)

    pg = sub.add_parser("ground-vsi")
    pg.add_argument("--manifest", required=True)
    pg.add_argument("--compile-file", required=True)
    pg.add_argument("--pilot-json", default="")
    pg.add_argument("--slots", default="0,4,8,12,16,20,24,28")
    pg.add_argument("--shard-idx", type=int, default=0)
    pg.add_argument("--num-shards", type=int, default=1)
    pg.add_argument("--family", choices=["qwen", "gemma3"], default="qwen")
    pg.add_argument("--model-dir", required=True)
    pg.add_argument("--batch-size", type=int, default=8)
    pg.add_argument("--backend", choices=["real", "mock"], default="real")
    pg.add_argument("--out-file", required=True)

    pm = sub.add_parser("merge-ground-shards")
    pm.add_argument("--manifest", required=True)
    pm.add_argument("--compile-file", required=True)
    pm.add_argument("--slots", required=True)
    pm.add_argument("--shard-files", nargs="+", required=True)
    pm.add_argument("--out-file", required=True)

    ps = sub.add_parser("solve-vsi")
    ps.add_argument("--manifest", required=True)
    ps.add_argument("--compile-file", required=True)
    ps.add_argument("--ground-file", required=True)
    ps.add_argument("--geom-dir", required=True)
    ps.add_argument("--pilot-json", default="")
    ps.add_argument("--is-metric", action="store_true")
    ps.add_argument("--two-view-mode", choices=["legacy", "reject"], default="legacy")
    ps.add_argument("--option-matcher", choices=["exact_first", "legacy"], default="exact_first")
    ps.add_argument("--out-dir", required=True)

    pe = sub.add_parser("eval-vlm-vsi")
    pe.add_argument("--manifest", required=True)
    pe.add_argument("--gold-file", required=True)
    pe.add_argument("--solver-file", required=True)
    pe.add_argument("--spec-tables-json", default="")
    pe.add_argument("--pilot-json", default="")
    pe.add_argument("--family", choices=["qwen", "gemma3"], default="qwen")
    pe.add_argument("--model-tag", required=True)
    pe.add_argument("--model-dir", required=True)
    pe.add_argument("--device-mode", choices=["single", "balanced_2gpu"], default="single")
    pe.add_argument("--k-frames", type=int, choices=[8, 16, 32], default=8)
    pe.add_argument("--max-px", type=int, default=120000)
    pe.add_argument("--run-spec-v2", action="store_true")
    pe.add_argument("--only-spec-v2", action="store_true")
    pe.add_argument("--include-spec-v2", action="store_true")
    pe.add_argument("--spec-tag", default="")
    pe.add_argument("--existing-native", default="")
    pe.add_argument("--strict-adopted-count", type=int, default=0)
    pe.add_argument("--report-name", default="")
    pe.add_argument("--backend", choices=["real", "mock"], default="real")
    pe.add_argument("--out-dir", required=True)

    args = p.parse_args()
    if args.cmd == "compile-vsi":
        cmd_compile_vsi(args)
    elif args.cmd == "ground-vsi":
        cmd_ground_vsi(args)
    elif args.cmd == "merge-ground-shards":
        cmd_merge_ground_shards(args)
    elif args.cmd == "solve-vsi":
        cmd_solve_vsi(args)
    else:
        cmd_eval_vlm_vsi(args)


if __name__ == "__main__":
    main()
