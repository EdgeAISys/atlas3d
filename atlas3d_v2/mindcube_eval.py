#!/usr/bin/env python3
"""Evaluate MindCube-Tiny with fixed ATLAS-3D Sim(3) operators.

Compile public queries with Protocol II and C_sem+, ground entities with
Qwen3-VL-4B-Instruct, and lift them using VGGT-1B geometry. The geometric
solver supports camera motion, turn-and-approach, and relative direction,
with a horizontal baseline threshold of 0.04 times scene scale and a
decision-boundary margin of 4.5 degrees where applicable.

Write sealed predictions for geometric, native, and same-evidence SpecTable evaluation.
"""
import gc
import os
import sys
import time

# Initialize the CUDA context on device 0.
import torch
if torch.cuda.is_available():
    torch.cuda.set_device(0)
    _GPU_PIN = torch.empty((1,), device="cuda:0")

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

WORK = "./data"

from atlas3d_v2.batch4_worker import resize_max_pixels
from atlas3d_v2.vsi_eval import (
    extract_core_gated_foreground_cloud,
    _fuse_entity_clouds,
)
from atlas3d_v2.run_native_mc import format_native_prompt
from atlas3d_v2.so3_operators import build_right_handed_basis, HeadingSource
from atlas3d_v2.step3_3dsr_adapter import OPTION_LETTERS_9

PUB_MANIFEST = f"{WORK}/exp51_mindcube/manifest_mindcube_public.jsonl"
IMG_ROOT = f"{WORK}/MindCube_unpacked/MindCube/data"
GEOM_DIR = f"{WORK}/out/exp51_mindcube/vggt_scenes"
MODEL_DIR = f"{WORK}/models/Qwen3-VL-4B-Instruct"
OUT_DIR = f"{WORK}/out/exp51_mindcube"


def _resolve_img_paths(rec: Dict[str, Any]) -> List[str]:
    out = []
    for ap in rec["image_paths"]:
        idx = ap.find("other_all_image/")
        out.append(os.path.join(IMG_ROOT, ap[idx:]))
    return out


class Qwen3VL4BWorker:
    def __init__(self, model_dir: str):
        from transformers import AutoTokenizer, Qwen2VLImageProcessorPil, Qwen3VLForConditionalGeneration
        t0 = time.time()
        print(f"[Qwen3VL4B] Loading {model_dir}...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.image_processor = Qwen2VLImageProcessorPil.from_pretrained(model_dir)
        self.merge_len = int(self.image_processor.merge_size) ** 2
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_dir, dtype=torch.bfloat16, device_map="cuda:0"
        ).eval()
        # Single-token option IDs
        self.letter_ids = {}
        for L in OPTION_LETTERS_9:
            ids = self.tokenizer.encode(L, add_special_tokens=False)
            assert len(ids) == 1, f"Non-single token for {L}: {ids}"
            self.letter_ids[L] = ids[0]
        torch.cuda.synchronize()
        print(f"[Qwen3VL4B] Loaded in {time.time()-t0:.1f}s | letters={self.letter_ids}", flush=True)

    def _prepare(self, imgs: Sequence[Image.Image], prompt: str, max_px: int):
        scaled = [resize_max_pixels(im.convert("RGB"), max_px) for im in imgs]
        content = [{"type": "image"} for _ in scaled]
        content.append({"type": "text", "text": prompt})
        msgs = [{"role": "user", "content": content}]
        text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        img_inputs = self.image_processor(images=scaled, return_tensors="pt")
        for grid in img_inputs["image_grid_thw"]:
            n_toks = int(grid.prod().item()) // self.merge_len
            text = text.replace("<|image_pad|>", "<|__IMG_PH__|>" * n_toks, 1)
        text = text.replace("<|__IMG_PH__|>", "<|image_pad|>")
        text_inputs = self.tokenizer([text], return_tensors="pt")
        inputs = {**text_inputs, **img_inputs}
        dev = next(self.model.parameters()).device
        if "image_grid_thw" in inputs:
            inputs["mm_token_type_ids"] = (inputs["input_ids"] == int(self.model.config.image_token_id)).to(torch.int64)
        inputs = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
        return inputs, int(inputs["input_ids"].shape[1])

    def score_mc(self, imgs: Sequence[Image.Image], prompt: str, n_opts: int, max_px: int = 240000):
        letters = OPTION_LETTERS_9[:n_opts]
        inputs, seq_len = self._prepare(imgs, prompt, max_px=max_px)
        with torch.inference_mode():
            out = self.model(**inputs, use_cache=False, logits_to_keep=1)
            last_logits = out.logits[0, -1, :].float()
            scores = {L: float(last_logits[self.letter_ids[L]].item()) for L in letters}
        pred_L = max(letters, key=lambda x: scores[x])
        return letters.index(pred_L), pred_L, {k: round(v, 4) for k, v in scores.items()}

    def ground_entities_in_view(self, im: Image.Image, phrases: List[str], max_px: int = 360000) -> Dict[str, List[float]]:
        """Frozen 2D grounding prompt matching ATLAS-3D atomic grounding."""
        ph_list = ", ".join(f'"{p}"' for p in phrases)
        prompt = (
            f"Locate each visible object from this list in the image: [{ph_list}].\n"
            'Respond ONLY with a JSON array of objects [{"label": "<exact phrase>", "bbox_2d": [x1, y1, x2, y2]}] '
            "with integer coordinates in [0, 1000]. Omit any object that is not clearly visible in this image."
        )
        inputs, seq_len = self._prepare([im], prompt, max_px=max_px)
        with torch.inference_mode():
            gen = self.model.generate(**inputs, max_new_tokens=256, do_sample=False, use_cache=True)
        raw = self.tokenizer.decode(gen[0, seq_len:], skip_special_tokens=True).strip()
        # Parse the grounding response as a JSON array.
        m = re.search(r"\[.*\]", raw, re.S)
        boxes = {}
        if not m:
            return boxes
        try:
            arr = json.loads(m.group(0))
        except Exception:
            return boxes
        if not isinstance(arr, list):
            return boxes
        ph_norm = {p.lower().strip(): p for p in phrases}
        for item in arr:
            if not isinstance(item, dict):
                continue
            lbl = str(item.get("label", "")).lower().strip()
            bb = item.get("bbox_2d")
            if lbl in ph_norm and isinstance(bb, list) and len(bb) == 4:
                try:
                    coords = [float(x) for x in bb]
                    if coords[2] > coords[0] + 5 and coords[3] > coords[1] + 5:
                        boxes[ph_norm[lbl]] = coords
                except Exception:
                    pass
        return boxes


# Protocol II compiler and C_sem+ validator for MindCube public queries
# Map supported spatial queries to typed L_geo operators.
CAM_DIR_SECTORS = {
    "directly forward": 0.0,
    "forward": 0.0,
    "straight forward": 0.0,
    "diagonally forward and right": 45.0,
    "forward and right": 45.0,
    "front-right": 45.0,
    "directly right": 90.0,
    "right": 90.0,
    "diagonally backward and right": 135.0,
    "backward and right": 135.0,
    "back-right": 135.0,
    "directly backward": 180.0,
    "backward": 180.0,
    "directly back": 180.0,
    "diagonally backward and left": -135.0,
    "backward and left": -135.0,
    "back-left": -135.0,
    "directly left": -90.0,
    "left": -90.0,
    "diagonally forward and left": -45.0,
    "forward and left": -45.0,
    "front-left": -45.0,
}

VIEW_WORDS = {"first": 0, "second": 1, "third": 2, "fourth": 3, "1": 0, "2": 1, "3": 2, "4": 3}

RX_CAM_MOVE = re.compile(
    r"in which direction did (?:i|the camera) move from the (first|second|third|fourth|\d+)(?:st|nd|rd|th)? (?:view|image) to the (first|second|third|fourth|\d+)(?:st|nd|rd|th)? (?:view|image)",
    re.I,
)
RX_EGO_TURN_CLOSER = re.compile(
    r"standing at the same spot and facing the same direction as shown in image (\d+),?\s*then i turn (left|right|around|back) and move forward,?\s*will i get closer to (?:the )?(.+?)\??$",
    re.I,
)
RX_EGO_MOVE_CLOSER = re.compile(
    r"standing at the same spot and facing the same direction as shown in image (\d+),?\s*then i move (forward|backward|left|right),?\s*will i get closer to (?:the )?(.+?)\??$",
    re.I,
)
RX_VIEW_REL_WHAT = re.compile(
    r"from the viewpoint presented in image (\d+),?\s*what is (?:to the )?(left|right|behind|in front of) (?:of )?(?:the )?(.+?)\??$",
    re.I,
)
RX_VIEW_REL_YESNO = re.compile(
    r"from the viewpoint presented in image (\d+),?\s*is (?:there )?(?:a |an |the )?(.+?) (to the left of|to the right of|behind|in front of) (?:the )?(.+?)\??$",
    re.I,
)


def _ang_diff_deg(a: float, b: float) -> float:
    d = (a - b + 180.0) % 360.0 - 180.0
    return abs(d)


def compile_mindcube_frozen(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Compile and validate a typed L_geo program using the public question and options."""
    q = rec["question"].strip()
    opts = [o.strip() for o in rec["options"]]
    n_f = int(rec["n_frames"])

    # 1. OP_CAM_MOTION (pure camera-to-camera Sim(3) displacement direction)
    m = RX_CAM_MOVE.search(q)
    if m and len(opts) >= 2:
        src = VIEW_WORDS.get(m.group(1).lower())
        dst = VIEW_WORDS.get(m.group(2).lower())
        if src is not None and dst is not None and 0 <= src < n_f and 0 <= dst < n_f and src != dst:
            opt_angles = []
            ok = True
            for oi, o in enumerate(opts):
                k = o.lower().rstrip(".").strip()
                if k in CAM_DIR_SECTORS:
                    opt_angles.append((oi, CAM_DIR_SECTORS[k]))
                else:
                    ok = False
                    break
            if ok and len(set(a for _, a in opt_angles)) == len(opt_angles):
                return {"op": "OP_CAM_MOTION", "src": src, "dst": dst, "opt_angles": opt_angles, "entities": []}

    # 2. OP_EGO_TURN_CLOSER ("standing/facing as in image k, turn left/right/around and move forward, closer to X?")
    m2 = RX_EGO_TURN_CLOSER.search(q)
    if m2 and len(opts) == 2 and {o.lower().rstrip(".") for o in opts} == {"yes", "no"}:
        vk = int(m2.group(1)) - 1
        turn = m2.group(2).lower()
        tgt = m2.group(3).strip().rstrip("?.")
        if 0 <= vk < n_f and tgt:
            return {"op": "OP_EGO_TURN_CLOSER", "view": vk, "turn": turn, "target": tgt, "entities": [tgt]}

    m2b = RX_EGO_MOVE_CLOSER.search(q)
    if m2b and len(opts) == 2 and {o.lower().rstrip(".") for o in opts} == {"yes", "no"}:
        vk = int(m2b.group(1)) - 1
        mv = m2b.group(2).lower()
        turn_map = {"forward": "forward", "backward": "around", "left": "left", "right": "right"}
        tgt = m2b.group(3).strip().rstrip("?.")
        if 0 <= vk < n_f and tgt:
            return {"op": "OP_EGO_TURN_CLOSER", "view": vk, "turn": turn_map[mv], "target": tgt, "entities": [tgt]}

    # 3. OP_VIEW_REL_WHAT ("From the viewpoint presented in image k, what is to the right/left/behind/in front of [anchor]?")
    m3 = RX_VIEW_REL_WHAT.search(q)
    if m3 and len(opts) >= 2 and not ({o.lower().rstrip(".") for o in opts} <= {"yes", "no"}):
        vk = int(m3.group(1)) - 1
        rel = m3.group(2).lower().strip()
        anchor = m3.group(3).strip().rstrip("?.")
        cands = [o.rstrip(".").strip() for o in opts]
        if 0 <= vk < n_f and anchor and all(cands):
            return {
                "op": "OP_VIEW_REL_WHAT", "view": vk, "rel": rel, "anchor": anchor,
                "candidates": cands, "entities": sorted(set([anchor] + cands)),
            }

    # 4. OP_VIEW_REL_YESNO ("From the viewpoint presented in image k, is there [target] behind/left/right/in front of [anchor]?")
    m4 = RX_VIEW_REL_YESNO.search(q)
    if m4 and len(opts) == 2 and {o.lower().rstrip(".") for o in opts} == {"yes", "no"}:
        vk = int(m4.group(1)) - 1
        tgt = m4.group(2).strip().rstrip("?.")
        rel_raw = m4.group(3).lower().strip()
        anchor = m4.group(4).strip().rstrip("?.")
        rel_norm = "left" if "left" in rel_raw else ("right" if "right" in rel_raw else ("behind" if "behind" in rel_raw else "in front of"))
        if 0 <= vk < n_f and tgt and anchor:
            return {
                "op": "OP_VIEW_REL_YESNO", "view": vk, "rel": rel_norm,
                "anchor": anchor, "target": tgt, "entities": sorted(set([anchor, tgt])),
            }

    return {"op": "OUT_OF_SCOPE_OP", "entities": []}


def solve_mindcube_sim3(prog: Dict[str, Any], rec: Dict[str, Any], z: Dict[str, Any], fused_ents: Dict[str, Any]) -> Tuple[bool, Optional[int], str, Optional[str]]:
    """Execute the Sim(3) solver with geometric observability and decision-margin checks."""
    op = prog["op"]
    if op == "OUT_OF_SCOPE_OP":
        return False, None, "OUT_OF_SCOPE_OP", None

    Q = np.asarray(z["Q_c2w"], dtype=np.float64)
    C = np.asarray(z["C_w"], dtype=np.float64)
    scene_scale = max(0.05, float(np.asarray(z["scene_scale"]).reshape(-1)[0]))
    # SO(3)-equivariant averaged camera upright (-Y_cam)
    u_raw = -np.sum(Q[:, :, 1], axis=0)
    un = float(np.linalg.norm(u_raw))
    u_w = (u_raw / un) if un > 1e-9 else np.array([0.0, -1.0, 0.0], dtype=np.float64)

    opts = [o.strip() for o in rec["options"]]
    yes_idx = next((i for i, o in enumerate(opts) if o.lower().rstrip(".") == "yes"), None)
    no_idx = next((i for i, o in enumerate(opts) if o.lower().rstrip(".") == "no"), None)

    if op == "OP_CAM_MOTION":
        s, d = prog["src"], prog["dst"]
        # Source camera forward (+Z_cam) projected orthogonal to gravity u_w
        b = build_right_handed_basis(Q[s, :, 2], u_w, HeadingSource.CAMERA_AXIS, min_proj_norm=0.04)
        if b["status"] != "OK":
            return False, None, f"BASIS_{b['status']}", None
        delta_w = C[d] - C[s]
        pr = float(b["right"] @ delta_w)
        pf = float(b["forward"] @ delta_w)
        hr = float(math.hypot(pr, pf))
        if hr < 0.04 * scene_scale:
            return False, None, "ORIGIN_COINCIDENT", None
        az = math.degrees(math.atan2(pr, pf))  # 0=fwd, +90=right, -90=left, +-180=back
        # Rank option sectors by angular distance.
        scored = sorted([( _ang_diff_deg(az, ang), oi, ang) for oi, ang in prog["opt_angles"]], key=lambda x: x[0])
        # Require a decision-boundary margin of at least 4.5 degrees, computed as 0.5*(d2 - d1).
        boundary_clr = 0.5 * (scored[1][0] - scored[0][0])
        if boundary_clr < 4.5:
            return False, None, "BOUNDARY_AMBIGUOUS", None
        spec_txt = (
            f"OP=CAM_MOTION | src_view={s+1} dst_view={d+1} | "
            f"delta_right_sc={pr/scene_scale:+.3f} delta_forward_sc={pf/scene_scale:+.3f} "
            f"az_deg={az:+.1f} (0=forward,+90=right,-90=left,180=backward)"
        )
        return True, int(scored[0][1]), "ADOPTED_OK", spec_txt

    if op == "OP_EGO_TURN_CLOSER":
        vk = prog["view"]
        et = fused_ents.get(prog["target"])
        if et is None:
            return False, None, "ENTITY_ABSENT", None
        b = build_right_handed_basis(Q[vk, :, 2], u_w, HeadingSource.CAMERA_AXIS, min_proj_norm=0.04)
        if b["status"] != "OK":
            return False, None, f"BASIS_{b['status']}", None
        # Turned step direction in horizontal plane
        turn = prog["turn"]
        if turn == "right":
            step_dir = b["right"]
        elif turn == "left":
            step_dir = -b["right"]
        elif turn == "around":
            step_dir = -b["forward"]
        else:
            step_dir = b["forward"]
        rel_w = et["centroid_w"] - C[vk]
        rel_h = rel_w - float(rel_w @ u_w) * u_w
        hr = float(np.linalg.norm(rel_h))
        if hr < 0.04 * scene_scale:
            return False, None, "ORIGIN_COINCIDENT", None
        cos_ang = max(-1.0, min(1.0, float((rel_h / hr) @ step_dir)))
        # Closer iff angle between rel_h and step_dir < 90 deg (dot > 0); clearance to 90 deg boundary:
        ang_deg = math.degrees(math.acos(cos_ang))
        clr = abs(90.0 - ang_deg)
        if clr < 4.5:
            return False, None, "BOUNDARY_AMBIGUOUS", None
        pred_idx = yes_idx if ang_deg < 90.0 else no_idx
        spec_txt = (
            f"OP=EGO_TURN_CLOSER | view={vk+1} turn={turn} target={prog['target']} | "
            f"proj_step_sc={float(rel_h @ step_dir)/scene_scale:+.3f} angle_to_step_deg={ang_deg:.1f}"
        )
        return True, pred_idx, "ADOPTED_OK", spec_txt

    if op == "OP_VIEW_REL_WHAT":
        vk = prog["view"]
        ea = fused_ents.get(prog["anchor"])
        c_ents = {c: fused_ents.get(c) for c in prog["candidates"]}
        if ea is None or any(v is None for v in c_ents.values()):
            return False, None, "ENTITY_ABSENT", None
        b = build_right_handed_basis(Q[vk, :, 2], u_w, HeadingSource.CAMERA_AXIS, min_proj_norm=0.04)
        if b["status"] != "OK":
            return False, None, f"BASIS_{b['status']}", None
        rel_target_deg = {"in front of": 0.0, "right": 90.0, "behind": 180.0, "left": -90.0}[prog["rel"]]
        cand_scores = []
        spec_lines = [f"OP=VIEW_REL_WHAT | view={vk+1} rel={prog['rel']} anchor={prog['anchor']}"]
        for oi, c in enumerate(prog["candidates"]):
            dv = c_ents[c]["centroid_w"] - ea["centroid_w"]
            pr = float(b["right"] @ dv)
            pf = float(b["forward"] @ dv)
            hr = float(math.hypot(pr, pf))
            if hr < 0.04 * scene_scale:
                return False, None, "ORIGIN_COINCIDENT", None
            az = math.degrees(math.atan2(pr, pf))
            err_deg = _ang_diff_deg(az, rel_target_deg)
            cand_scores.append((err_deg, oi, c, az))
            spec_lines.append(f"  cand[{OPTION_LETTERS_9[oi]}]={c}: right_sc={pr/scene_scale:+.3f} fwd_sc={pf/scene_scale:+.3f} az_deg={az:+.1f}")
        cand_scores.sort(key=lambda x: x[0])
        if (cand_scores[1][0] - cand_scores[0][0]) < 9.0:  # >= 4.5 deg boundary margin
            return False, None, "BOUNDARY_AMBIGUOUS", None
        return True, int(cand_scores[0][1]), "ADOPTED_OK", "\n".join(spec_lines)

    if op == "OP_VIEW_REL_YESNO":
        vk = prog["view"]
        ea = fused_ents.get(prog["anchor"])
        et = fused_ents.get(prog["target"])
        if ea is None or et is None:
            return False, None, "ENTITY_ABSENT", None
        b = build_right_handed_basis(Q[vk, :, 2], u_w, HeadingSource.CAMERA_AXIS, min_proj_norm=0.04)
        if b["status"] != "OK":
            return False, None, f"BASIS_{b['status']}", None
        dv = et["centroid_w"] - ea["centroid_w"]
        pr = float(b["right"] @ dv)
        pf = float(b["forward"] @ dv)
        hr = float(math.hypot(pr, pf))
        if hr < 0.04 * scene_scale:
            return False, None, "ORIGIN_COINCIDENT", None
        az = math.degrees(math.atan2(pr, pf))
        # Half-plane test for left/right/behind/in front of with 4.5 deg boundary clearance
        rel = prog["rel"]
        if rel == "right":
            clr = min(abs(az), 180.0 - abs(az))
            is_yes = az > 0.0
        elif rel == "left":
            clr = min(abs(az), 180.0 - abs(az))
            is_yes = az < 0.0
        elif rel == "behind":
            # In camera frame, behind anchor = farther in +forward (depth > anchor)
            clr = abs(abs(az) - 90.0)
            is_yes = abs(az) < 90.0
        else:
            clr = abs(abs(az) - 90.0)
            is_yes = abs(az) > 90.0
        if clr < 4.5:
            return False, None, "BOUNDARY_AMBIGUOUS", None
        pred_idx = yes_idx if is_yes else no_idx
        spec_txt = (
            f"OP=VIEW_REL_YESNO | view={vk+1} rel={rel} anchor={prog['anchor']} target={prog['target']} | "
            f"right_sc={pr/scene_scale:+.3f} fwd_sc={pf/scene_scale:+.3f} az_deg={az:+.1f}"
        )
        return True, pred_idx, "ADOPTED_OK", spec_txt

    return False, None, "UNSUPPORTED_OP", None


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    assert os.path.isdir(MODEL_DIR), f"Model directory not found: {MODEL_DIR}"
    rows = [json.loads(l) for l in open(PUB_MANIFEST, encoding="utf-8") if l.strip()]
    qid_to_seq = json.load(open(os.path.join(GEOM_DIR, "qid_to_seq.json")))
    print(f"[Exp 5.1 MindCube] Loaded {len(rows)} public queries (ZERO GT loaded!)", flush=True)

    # Compile public queries with the fixed Protocol II compiler.
    progs = {r["question_id"]: compile_mindcube_frozen(r) for r in rows}
    op_counts = Counter(p["op"] for p in progs.values())
    print(f"[Exp 5.1 MindCube] Frozen compiler ops: {dict(op_counts)}", flush=True)

    worker = Qwen3VL4BWorker(MODEL_DIR)

    # Deduplicate grounding requests for queries that reference entities.
    needed_by_img = defaultdict(set)
    for r in rows:
        p = progs[r["question_id"]]
        if p["entities"]:
            for ip in _resolve_img_paths(r):
                needed_by_img[ip].update(p["entities"])
    print(f"[Exp 5.1 MindCube] Grounding {len(needed_by_img)} unique images for entity-bearing queries...", flush=True)
    ground_cache_p = os.path.join(OUT_DIR, "ground_mindcube_qwen4b.json")
    if os.path.exists(ground_cache_p):
        ground_cache = json.load(open(ground_cache_p))
    else:
        ground_cache = {}
        t_g = time.time()
        for idx, (ip, ents) in enumerate(sorted(needed_by_img.items()), 1):
            im = Image.open(ip).convert("RGB")
            ground_cache[ip] = worker.ground_entities_in_view(im, sorted(ents), max_px=360000)
            if idx % 100 == 0 or idx == len(needed_by_img):
                print(f"[Grounding] {idx}/{len(needed_by_img)} elapsed={time.time()-t_g:.1f}s", flush=True)
        with open(ground_cache_p, "w") as f:
            json.dump(ground_cache, f)

    # Produce geometric, native, and same-evidence SpecTable predictions.
    preds_path = os.path.join(OUT_DIR, "preds_mindcube_qwen4b_sealed.jsonl")
    done_qids = set()
    if os.path.exists(preds_path):
        for l in open(preds_path):
            if l.strip():
                done_qids.add(json.loads(l)["question_id"])

    status_counts = Counter()
    t_eval = time.time()
    geom_cache = {}

    for idx, rec in enumerate(rows, 1):
        qid = rec["question_id"]
        if qid in done_qids:
            continue
        prog = progs[qid]
        seq_key = qid_to_seq[qid]
        if seq_key not in geom_cache:
            z_raw = np.load(os.path.join(GEOM_DIR, f"{seq_key}.npz"), allow_pickle=False)
            geom_cache[seq_key] = {k: z_raw[k] for k in z_raw.files}
        z = geom_cache[seq_key]

        img_paths = _resolve_img_paths(rec)
        imgs = [Image.open(p).convert("RGB") for p in img_paths]
        n_opts = len(rec["options"])

        # Lift grounded entities if needed
        fused_ents = {}
        if prog["entities"]:
            Q = np.asarray(z["Q_c2w"], dtype=np.float64)
            C = np.asarray(z["C_w"], dtype=np.float64)
            lp = np.asarray(z["local_pts_128"], dtype=np.float64)
            cf = np.asarray(z["conf_128"], dtype=np.float64)
            affs = np.asarray(z["affines"], dtype=np.float64)
            whs = np.asarray(z["orig_wh"], dtype=np.int32)
            sc = max(0.05, float(np.asarray(z["scene_scale"]).reshape(-1)[0]))
            for ent in prog["entities"]:
                obs = []
                for vi, ip in enumerate(img_paths):
                    rel_ip = ip[ip.find("other_all_image/"):] if "other_all_image/" in ip else ip
                    boxes = ground_cache.get(ip) or ground_cache.get(rel_ip, {})
                    if ent in boxes:
                        fg = extract_core_gated_foreground_cloud(
                            boxes[ent], (int(whs[vi][0]), int(whs[vi][1])),
                            affs[vi], lp[vi], cf[vi], Q[vi], C[vi], sc,
                        )
                        if fg is not None:
                            obs.append(fg)
                fused_ents[ent] = _fuse_entity_clouds(obs, sc, two_view_mode="legacy")

        adopted, sol_idx, sol_status, spec_txt = solve_mindcube_sim3(prog, rec, z, fused_ents)
        status_counts[f"{prog['op']}:{sol_status}"] += 1

        # Native 1-token deterministic MC
        nat_prompt = format_native_prompt(rec["question"], rec["options"], len(imgs))
        nat_idx, nat_L, nat_scores = worker.score_mc(imgs, nat_prompt, n_opts=n_opts, max_px=240000)

        # SpecTable 1-token deterministic MC (only on adopted queries; fallback native elsewhere)
        if adopted and spec_txt is not None:
            opts_lines = "\n".join(f"{OPTION_LETTERS_9[i]}. {o}" for i, o in enumerate(rec["options"]))
            sp_prompt = (
                f"Look carefully at the {len(imgs)} scene view(s) and the extracted 3D geometry table below.\n"
                f"3D GEOMETRY TABLE:\n{spec_txt}\n\n"
                f"Question: {rec['question']}\nOptions:\n{opts_lines}\n"
                "Answer with ONLY the single option letter."
            )
            spec_idx, spec_L, _ = worker.score_mc(imgs, sp_prompt, n_opts=n_opts, max_px=240000)
            hyb_idx = sol_idx
        else:
            spec_idx, spec_L = nat_idx, nat_L
            hyb_idx = nat_idx

        out_rec = {
            "question_id": qid,
            "scene_id": rec["scene_id"],
            "category": rec["category"],
            "op": prog["op"],
            "adopted": bool(adopted),
            "solver_status": sol_status,
            "solver_pred_letter": OPTION_LETTERS_9[sol_idx] if (adopted and sol_idx is not None) else None,
            "native_pred_letter": nat_L,
            "spec_pred_letter": spec_L,
            "hybrid_pred_letter": OPTION_LETTERS_9[hyb_idx],
            "nat_scores": nat_scores,
        }
        with open(preds_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            f.flush()
        if idx % 100 == 0 or idx == len(rows):
            print(f"[MindCube Eval] {idx}/{len(rows)} elapsed={time.time()-t_eval:.1f}s", flush=True)

    # Seal prediction files before scoring against gold labels.
    sha = hashlib.sha256(open(preds_path, "rb").read()).hexdigest()
    seal_path = os.path.join(OUT_DIR, "PRE_SCORE_SEAL_MINDCUBE_QWEN4B.sha256")
    with open(seal_path, "w") as f:
        f.write(f"{sha}  preds_mindcube_qwen4b_sealed.jsonl\n")
    summary_meta = {
        "n_total": len(rows),
        "op_counts": dict(op_counts),
        "status_counts": dict(sorted(status_counts.items())),
        "pre_score_seal_sha256": sha,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(OUT_DIR, "mindcube_qwen4b_prereg_seal_meta.json"), "w") as f:
        json.dump(summary_meta, f, indent=2)
    print("[SEALED MINDCUBE-TINY PRE-SCORE]", json.dumps(summary_meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
