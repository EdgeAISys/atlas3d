#!/usr/bin/env python3
"""Compile and ground spatial queries, evaluate six SO(3) operators, and score sealed predictions."""

import argparse
import hashlib
import json
import math
import os
import re
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from atlas3d.geometry import HeadingSource, build_right_handed_basis, umeyama_sim3
from atlas3d.image_loader import MultiSourceImageLoader
from atlas3d_v2.so3_operators import (
    op_anchor_sector,
    op_cam_motion,
    op_chain_compose_rigid,
    op_dist_order,
    op_dynamic_obj_traj,
    op_rel_pose_frame,
    resolve_bimodal_depth_clusters,
    rotation_geodesic_rad,
)
from atlas3d_v2.stats_v2 import (
    FrozenConfigGuard,
    ResumableArmStore,
    compute_auroc,
    conservative_u95_iid,
    exact_mcnemar,
    fixed_quota_e_stop,
    parse_strict_boxes_1000,
    parse_strict_compiler_json,
    stratified_auroc_report,
    strip_private_fields_whitelist,
    verify_frame_fusion_contract,
)

OPTION_LETTERS = list("ABCDEFGHIJK")


def resize_max_pixels(img: Image.Image, max_pixels: int = 160000, align: int = 28) -> Image.Image:
    w, h = img.size
    scale = 1.0 if w * h <= max_pixels else math.sqrt(max_pixels / float(w * h))
    nw = max(112, int(round(w * scale / align)) * align)
    nh = max(112, int(round(h * scale / align)) * align)
    while nw * nh > max_pixels and nw > align and nh > align:
        if nw >= nh:
            nw = max(align, nw - align)
        else:
            nh = max(align, nh - align)
    return img if (nw, nh) == (w, h) else img.resize((nw, nh), Image.Resampling.BICUBIC)


# =====================================================================
# Deterministic compiler for public query templates
# =====================================================================
def deterministic_fast_compile(pub: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Compile syntactically unambiguous templates using public text.

    Return None for general entity queries, which are handled by the Qwen compiler.
    """
    q = pub["question"].strip()
    ql = q.lower()
    opts = [o.strip() for o in pub["options_shuffled"]]
    opts_l = [o.lower() for o in opts]
    nf = int(pub["n_frames"])

    # 1. OpenGL Euler camera-rotation sequence (e.g. "+Y up, -Z forward ... Rotate a positive angle around the ...")
    if nf >= 2 and ("around the x axis" in " ".join(opts_l) or "around the y axis" in " ".join(opts_l) or "around the z axis" in " ".join(opts_l)):
        return {
            "op": "CAM",
            "sub_mode": "EULER_GL",
            "views": [1, nf],
            "observer": "cam:1",
            "target": f"cam:{nf}",
            "heading_cue": {"mode": "cam_axis"},
            "entities": [],
            "compiler_source": "FAST_EULER_GL",
        }

    # 2. Explicit camera ego-motion queries without object entities
    cam_motion_q = (
        ("camera" in ql and any(w in ql for w in ("rotat", "move", "moved", "moving", "turn", "shift", "motion", "travel")))
        or ("which direction are you rotating" in ql)
        or ("which direction did you move" in ql)
        or ("how did the camera" in ql)
        or ("how did you move" in ql)
    )
    cam_motion_opts = any(
        any(w in o for w in ("left", "right", "forward", "backward", "up", "down", "clockwise", "rotated", "moved", "closer", "away", "not rotating"))
        for o in opts_l
    )
    if nf >= 2 and cam_motion_q and cam_motion_opts and "object" not in ql and "relative to" not in ql:
        return {
            "op": "CAM",
            "sub_mode": "EGO_DIR",
            "views": [1, nf],
            "observer": "cam:1",
            "target": f"cam:{nf}",
            "heading_cue": {"mode": "cam_axis"},
            "entities": [],
            "compiler_source": "FAST_CAM_MOTION",
        }

    # 3. Camera-Camera relative pose ("from which direction relative to the first photo was the second photo taken" / "position of photo 2 relative to photo 1")
    cam_cam_q = (
        nf >= 2
        and (
            ("second photo" in ql and "first photo" in ql)
            or ("photo 2" in ql and "photo 1" in ql)
            or ("image 2" in ql and "image 1" in ql)
            or ("second image" in ql and "first image" in ql)
            or ("last photo" in ql and "first photo" in ql)
        )
        and any(w in ql for w in ("direction", "position", "where", "located", "taken"))
        and not any(w in ql for w in ("object", "chair", "table", "sofa", "bed", "door", "window", "mural", "faucet"))
    )
    if cam_cam_q and all(len(o.split()) <= 4 for o in opts_l):
        # Determine which frame is observer (the one after "relative to" or "direction of the X photo as the front")
        obs_cam, tgt_cam = 1, nf
        if re.search(r"relative to the (second|last|2nd) (photo|image)", ql) or re.search(r"relative to (photo|image) 2", ql):
            obs_cam, tgt_cam = 2, 1
        return {
            "op": "POSE",
            "sub_mode": "CAM_REL_POS",
            "views": [obs_cam, tgt_cam],
            "observer": f"cam:{obs_cam}",
            "target": f"cam:{tgt_cam}",
            "heading_cue": {"mode": "cam_axis"},
            "entities": [],
            "compiler_source": "FAST_CAM_POSE",
        }

    # 4. SAT dynamic object motion ("were any of the objects in the initial frame ... moved from their original positions?")
    if nf >= 2 and "moved from their original" in ql:
        # Extract the object phrase from options like "coffee mug was moved right and towards the camera"
        ents = []
        for o in opts:
            m = re.match(r"^(?:the\s+)?(.+?)\s+(?:was|were|has|moved|did\s+not\s+move|stayed)", o, flags=re.IGNORECASE)
            if m:
                phrase = m.group(1).strip()
                if phrase.lower() not in ("none", "no", "nothing", "neither", "it", "they") and phrase not in ents:
                    ents.append(phrase)
        if 1 <= len(ents) <= 2:
            return {
                "op": "DYN",
                "sub_mode": "OBJ_TRAJ",
                "views": [1, nf],
                "observer": "cam:1",
                "target": "ent:0",
                "heading_cue": {"mode": "cam_axis"},
                "entities": ents[:2],
                "compiler_source": "FAST_SAT_DYN",
            }

    # 5. Room-center facing camera single-view perspective ("standing in the centre/center of the room, facing the camera. is the X to my left or right?")
    m_rc = re.search(r"facing the camera[.,?\s]+is (?:the )?(.+?)\s+to (?:my|your) (?:left or right|right or left)", ql)
    if m_rc and set(opts_l) <= {"left", "right"}:
        ent = m_rc.group(1).strip()
        return {
            "op": "SECTOR",
            "sub_mode": "FACING_CAM_LR",
            "views": [1],
            "observer": "room_center_facing_cam",
            "target": "ent:0",
            "heading_cue": {"mode": "facing_cam"},
            "entities": [ent],
            "compiler_source": "FAST_FACING_CAM",
        }

    return None


# =====================================================================
# Qwen3-VL-4B-Instruct Blinded Worker (Compiler + Grounder + Controls)
# =====================================================================
COMPILER_SYSTEM_PROMPT = """You are a strict 3D spatial query compiler. Output ONLY ONE valid JSON object (no markdown, no explanation).
Schema:
{
  "op": "CAM" | "POSE" | "SECTOR" | "DIST" | "DYN" | "CHAIN" | "UNK",
  "views": [1-based integer frame indices, subset of 1..N],
  "observer": "cam:1" | "cam:last" | "ent:0" | "room_center_facing_cam" | "unknown",
  "target": "cam:2" | "ent:0" | "ent:1" | "options" | "unknown",
  "heading_cue": {"mode": "cam_axis" | "facing_cam" | "ref_ent" | "none", "ref_ent_idx": null or int, "ref_rel": "front"|"back"|"north"|"south"|"east"|"west"|"left"|"right"|null},
  "entities": [up to 4 short concrete visual object phrases to locate in the images],
  "target_dir_query": "right"|"left"|"front"|"back"|"closer"|"farther"|null
}
Rules:
- Use "CAM" for camera ego-motion/rotation.
- Use "POSE" for relative position between two cameras/photos.
- Use "SECTOR" for directional relation (front/back/left/right/north/south/east/west) between camera/anchor and object(s).
  * If observer is a camera ("when you took photo 1" -> "cam:1"; "at the moment of the last photo" -> "cam:last"), set heading_cue.mode="cam_axis".
  * If question asks "what object is on your right/left/front/behind?" and options are object names, put the option object names in "entities" and set target="options" and target_dir_query="right"/"left"/"front"/"back".
  * If observer is an object ("relative to the bed", "from the sofa") AND the question gives a 3rd reference object defining its orientation ("painting is behind the bed" -> ref_rel="back"; "statue is to the north of the sofa" -> ref_rel="north"), put [anchor, target, ref_object] in "entities", observer="ent:0", target="ent:1", heading_cue={"mode":"ref_ent","ref_ent_idx":2,"ref_rel":"back"|"north"|...}.
  * If observer is a person/object WITHOUT an explicit reference direction or "facing the camera", set heading_cue.mode="none".
- Use "DIST" for distance comparisons (closer/farther/nearest/farthest between objects or camera).
- Use "DYN" if an object moved between frames.
- Use "UNK" for non-3D visual questions (size, color, text, counting, appearance).
Output ONLY valid JSON."""


class Qwen4BBlindedWorker:
    def __init__(self, backend: str, model_dir: str):
        self.backend = backend
        self.torch = None
        self.model = None
        self.processor = None
        self.load_sec = 0.0
        t0 = time.time()
        if backend == "mock":
            self.load_sec = time.time() - t0
            return
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_dir)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_dir,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
        ).eval()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.load_sec = time.time() - t0

    def vram_stats_mib(self) -> Dict[str, float]:
        if self.torch is None:
            return {"peak_alloc_mib": 0.0, "peak_reserved_mib": 0.0}
        return {
            "peak_alloc_mib": round(float(self.torch.cuda.max_memory_allocated()) / (1024 ** 2), 2),
            "peak_reserved_mib": round(float(self.torch.cuda.max_memory_reserved()) / (1024 ** 2), 2),
        }

    def generate_text(self, imgs: Sequence[Image.Image], prompt: str, max_new_tokens: int = 192) -> str:
        if self.backend == "mock":
            if "strict 3D spatial query compiler" in prompt:
                return json.dumps({
                    "op": "SECTOR",
                    "views": [1],
                    "observer": "cam:1",
                    "target": "ent:0",
                    "heading_cue": {"mode": "cam_axis", "ref_ent_idx": None, "ref_rel": None},
                    "entities": ["object"],
                    "target_dir_query": None,
                })
            if '"boxes"' in prompt:
                # Count listed entities
                n = max(1, prompt.count("\n  "))
                return json.dumps({"boxes": [[250, 250, 650, 700] for _ in range(n)]})
            return "A"

        torch = self.torch
        content = []
        pil_imgs = []
        for im in imgs:
            im_s = resize_max_pixels(im.convert("RGB"), max_pixels=160000)
            pil_imgs.append(im_s)
            content.append({"type": "image", "image": im_s})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[text],
            images=pil_imgs if pil_imgs else None,
            return_tensors="pt",
            padding=True,
        ).to(self.model.device)
        with torch.inference_mode():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        gen = out_ids[0, inputs["input_ids"].shape[1] :]
        return self.processor.decode(gen, skip_special_tokens=True).strip()

    def score_mc_letter(self, imgs: Sequence[Image.Image], prompt: str, n_opts: int) -> Tuple[int, List[float]]:
        """Select the multiple-choice letter with the highest next-token logit."""
        if self.backend == "mock":
            return 0, [1.0] + [0.0] * (n_opts - 1)
        torch = self.torch
        content = []
        pil_imgs = []
        for im in imgs:
            im_s = resize_max_pixels(im.convert("RGB"), max_pixels=200000)
            pil_imgs.append(im_s)
            content.append({"type": "image", "image": im_s})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[text],
            images=pil_imgs if pil_imgs else None,
            return_tensors="pt",
            padding=True,
        ).to(self.model.device)
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0, -1]
        tok = self.processor.tokenizer
        vals = []
        for L in OPTION_LETTERS[:n_opts]:
            ids = tok.encode(L, add_special_tokens=False)
            vals.append(float(logits[ids[-1]].item()))
        pred = int(np.argmax(vals))
        return pred, vals


def compile_query_4b(worker: Qwen4BBlindedWorker, pub: Dict[str, Any]) -> Dict[str, Any]:
    fast = deterministic_fast_compile(pub)
    if fast is not None:
        return {"status": "OK", "compiled": fast, "raw": "FAST_PATH"}

    nf = int(pub["n_frames"])
    opts = pub["options_shuffled"]
    opt_str = "\n".join(f"{OPTION_LETTERS[i]}. {opts[i]}" for i in range(len(opts)))
    prompt = (
        f"{COMPILER_SYSTEM_PROMPT}\n\n"
        f"Number of images N = {nf}\n"
        f"Question: {pub['question']}\n"
        f"Options:\n{opt_str}\n"
        f"JSON:"
    )
    raw = worker.generate_text([], prompt, max_new_tokens=192)
    # Extract first JSON object cleanly without repairing invalid inner structure
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    candidate = m.group(0) if m else raw
    chk = parse_strict_compiler_json(candidate, n_views=nf)
    if chk["status"] != "OK":
        return {"status": chk["status"], "reason": chk["reason"], "compiled": None, "raw": raw}
    obj = chk["parsed"]
    # Sanitize entities list (max 4 non-empty strings)
    ents = obj.get("entities", [])
    if not isinstance(ents, list) or any(not isinstance(e, str) for e in ents):
        ents = []
    obj["entities"] = [e.strip() for e in ents if e.strip()][:4]
    obj["compiler_source"] = "QWEN4B_TEXT"
    return {"status": "OK", "compiled": obj, "raw": raw}


def ground_entities_single_frame(
    worker: Qwen4BBlindedWorker,
    img: Image.Image,
    entities: Sequence[str],
) -> Dict[str, Any]:
    if not entities:
        return {"status": "EMPTY", "boxes": []}
    lines = "\n".join(f"  {i}: {e}" for i, e in enumerate(entities))
    prompt = (
        f"Locate each listed object in this single image using normalized [x1, y1, x2, y2] integer coordinates in [0, 1000] "
        f"(0=left/top, 1000=right/bottom). If an object is NOT visible in this image, output null for it.\n"
        f"Objects:\n{lines}\n"
        f'Return ONLY valid JSON: {{"boxes": [box_or_null_for_each_object_in_order]}}'
    )
    raw = worker.generate_text([img], prompt, max_new_tokens=128)
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    candidate = m.group(0) if m else raw
    chk = parse_strict_boxes_1000(candidate, expected_len=len(entities))
    return {"status": chk["status"], "boxes": chk["boxes"], "reason": chk["reason"], "raw": raw}


# =====================================================================
# 3D Box Lifting (with Bimodal Cluster Guard) + 6-Operator Option Scorer
# =====================================================================
def lift_bbox1000_to_world(
    box1000: Sequence[float],
    frame_idx: int,
    orig_wh: Tuple[int, int],
    A_preproc: np.ndarray,
    local_pts_128: np.ndarray,
    conf_128: np.ndarray,
    Q_c2w: np.ndarray,
    C_w: np.ndarray,
    ref_depth_hint: Optional[float] = None,
) -> Dict[str, Any]:
    """Lift a [x1,y1,x2,y2] normalized bbox in [0,1000] on original image into 3D world coords
    via 128x128 local_points, using inner 60% crop + bimodal occlusion depth guard.
    """
    x1, y1, x2, y2 = [float(v) for v in box1000]
    ow, oh = float(orig_wh[0]), float(orig_wh[1])
    # Shrink to inner 60% to avoid background spill along bbox edges
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    hw, hh = 0.30 * (x2 - x1), 0.30 * (y2 - y1)
    u1_o, u2_o = (cx - hw) * ow / 1000.0, (cx + hw) * ow / 1000.0
    v1_o, v2_o = (cy - hh) * oh / 1000.0, (cy + hh) * oh / 1000.0

    # Map original corners -> 518x518 -> 128x128
    scale_128 = 127.0 / 517.0
    p1 = A_preproc @ np.array([u1_o, v1_o, 1.0], dtype=np.float64)
    p2 = A_preproc @ np.array([u2_o, v2_o, 1.0], dtype=np.float64)
    gx1 = max(0, min(127, int(math.floor(p1[0] * scale_128))))
    gx2 = max(gx1 + 1, min(128, int(math.ceil(p2[0] * scale_128)) + 1))
    gy1 = max(0, min(127, int(math.floor(p1[1] * scale_128))))
    gy2 = max(gy1 + 1, min(128, int(math.ceil(p2[1] * scale_128)) + 1))

    patch_lp = local_pts_128[gy1:gy2, gx1:gx2].reshape(-1, 3).astype(np.float64)
    patch_cf = conf_128[gy1:gy2, gx1:gx2].reshape(-1).astype(np.float64)
    valid = np.all(np.isfinite(patch_lp), axis=-1) & (patch_lp[:, 2] > 1e-4)
    if valid.sum() < 2:
        return {"status": "NO_VALID_DEPTH", "Xw": None, "Xc": None, "eps": None}
    pts_c = patch_lp[valid]
    cfs = patch_cf[valid]
    if len(pts_c) >= 6:
        keep = cfs >= np.percentile(cfs, 35)
        if keep.sum() >= 3:
            pts_c = pts_c[keep]

    zs = pts_c[:, 2]
    z_med = float(np.median(zs))
    q15, q85 = float(np.percentile(zs, 15)), float(np.percentile(zs, 85))
    iqr = float(np.percentile(zs, 75) - np.percentile(zs, 25))
    bimodal = (q85 - q15) > 0.65 * max(0.1, z_med) and len(zs) >= 10
    if bimodal:
        # 2-cluster split around median
        lo_mask = zs <= z_med
        hi_mask = zs > z_med
        z_lo, z_hi = float(np.median(zs[lo_mask])), float(np.median(zs[hi_mask]))
        if ref_depth_hint is not None:
            chosen_idx = 0 if abs(z_lo - ref_depth_hint) <= abs(z_hi - ref_depth_hint) else 1
            res_bi = resolve_bimodal_depth_clusters([z_lo, z_hi], target_ref_depth=z_med, cross_view_supported_idx=chosen_idx)
            sel_mask = lo_mask if chosen_idx == 0 else hi_mask
            pts_c = pts_c[sel_mask]
        else:
            # Keep cluster with higher pixel density / tighter spread if clear, otherwise use foreground-biased core
            # Record bimodality for possible multiview disambiguation.
            pass

    Xc = np.median(pts_c, axis=0)
    Xw = np.asarray(Q_c2w, dtype=np.float64) @ Xc + np.asarray(C_w, dtype=np.float64)
    eps = max(0.02, 0.5 * iqr)
    return {
        "status": "OK",
        "frame_idx": frame_idx,
        "Xc": Xc,
        "Xw": Xw,
        "z_med": float(Xc[2]),
        "eps": eps,
        "bimodal": bool(bimodal),
    }


def _euler_gl_from_cv_rel(R_rel_cv: np.ndarray) -> np.ndarray:
    """Convert OpenCV relative rotation (Q1^T Q2, +X right, +Y down, +Z fwd)
    to OpenGL right-handed camera coordinates (+X right, +Y up, -Z fwd): R_gl = S R_cv S, S=diag(1,-1,-1).
    """
    S = np.diag([1.0, -1.0, -1.0])
    return S @ np.asarray(R_rel_cv, dtype=np.float64) @ S


def _rot_axis(axis: str, rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def score_euler_gl_options(R_rel_cv: np.ndarray, options: Sequence[str]) -> Optional[Tuple[int, float, Dict[str, Any]]]:
    """Score options like 'Rotate a positive angle around the Y axis, then a negative angle around the X axis.'
    by minimizing the SO(3) geodesic error over a fixed grid of angle magnitudes
    for the signed rotations in each option.
    """
    R_gl = _euler_gl_from_cv_rel(R_rel_cv)
    best_errs = []
    parsed_any = False
    grid = [math.radians(a) for a in (10, 20, 30, 45, 60, 75, 90, 110)]
    for opt in options:
        ol = opt.lower()
        steps = re.findall(r"(positive|negative)\s+angle\s+around\s+the\s+([xyz])\s+axis", ol)
        if not steps:
            best_errs.append(999.0)
            continue
        parsed_any = True
        min_e = 999.0
        if len(steps) == 1:
            sgn = 1.0 if steps[0][0] == "positive" else -1.0
            ax = steps[0][1]
            for a1 in grid:
                R_cand = _rot_axis(ax, sgn * a1)
                min_e = min(min_e, math.degrees(rotation_geodesic_rad(R_gl, R_cand)))
        else:
            s1 = 1.0 if steps[0][0] == "positive" else -1.0
            ax1 = steps[0][1]
            s2 = 1.0 if steps[1][0] == "positive" else -1.0
            ax2 = steps[1][1]
            # Check intrinsic composition R1 @ R2 (camera-frame sequential rotations)
            for a1 in grid:
                R1 = _rot_axis(ax1, s1 * a1)
                for a2 in grid:
                    R_cand = R1 @ _rot_axis(ax2, s2 * a2)
                    min_e = min(min_e, math.degrees(rotation_geodesic_rad(R_gl, R_cand)))
        best_errs.append(min_e)
    if not parsed_any:
        return None
    order = np.argsort(best_errs)
    margin = float(best_errs[order[1]] - best_errs[order[0]]) if len(best_errs) > 1 else 99.0
    if margin < 2.0 or best_errs[order[0]] > 70.0:
        return None
    return int(order[0]), margin, {"euler_errs_deg": [round(e, 2) for e in best_errs]}


def _option_target_azimuth_deg(opt: str) -> Optional[float]:
    """Map directional option text to canonical ego/compass azimuth in degrees:
    0=FRONT/NORTH, +45=FRONT_RIGHT/NE, +90=RIGHT/EAST, +135=REAR_RIGHT/SE,
    180=BACK/BEHIND/SOUTH, -135=REAR_LEFT/SW, -90=LEFT/WEST, -45=FRONT_LEFT/NW.
    """
    ol = re.sub(r"[^a-z\s-]", " ", opt.lower()).strip()
    ol = " ".join(ol.split())
    # 8-way compass
    if "northeast" in ol or "north east" in ol or "north-east" in ol:
        return 45.0
    if "northwest" in ol or "north west" in ol or "north-west" in ol:
        return -45.0
    if "southeast" in ol or "south east" in ol or "south-east" in ol:
        return 135.0
    if "southwest" in ol or "south west" in ol or "south-west" in ol:
        return -135.0
    if re.search(r"\bnorth\b", ol):
        return 0.0
    if re.search(r"\bsouth\b", ol):
        return 180.0
    if re.search(r"\beast\b", ol):
        return 90.0
    if re.search(r"\bwest\b", ol):
        return -90.0

    # Ego quadrants
    has_front = bool(re.search(r"\b(front|ahead|forward)\b", ol))
    has_back = bool(re.search(r"\b(back|rear|behind)\b", ol))
    has_left = bool(re.search(r"\bleft\b", ol))
    has_right = bool(re.search(r"\bright\b", ol))

    if has_front and has_right:
        return 45.0
    if has_front and has_left:
        return -45.0
    if has_back and has_right:
        return 135.0
    if has_back and has_left:
        return -135.0
    if has_front and not has_back:
        return 0.0
    if has_back and not has_front:
        return 180.0
    if has_right and not has_left:
        return 90.0
    if has_left and not has_right:
        return -90.0
    return None


def _ang_diff_deg(a: float, b: float) -> float:
    d = (a - b + 180.0) % 360.0 - 180.0
    return abs(d)


def score_azimuth_options(az_deg: float, options: Sequence[str], min_margin_deg: float = 8.0) -> Optional[Tuple[int, float]]:
    cands = []
    for i, o in enumerate(options):
        t_az = _option_target_azimuth_deg(o)
        if t_az is not None:
            cands.append((i, _ang_diff_deg(az_deg, t_az)))
    if len(cands) < 2:
        return None
    cands.sort(key=lambda x: x[1])
    margin = float(cands[1][1] - cands[0][1])
    if margin < min_margin_deg:
        return None
    return int(cands[0][0]), margin


def score_cam_motion_options(cm: Dict[str, Any], options: Sequence[str]) -> Optional[Tuple[int, float]]:
    dx, dy, dz = float(cm["d_right"]), float(cm["d_up"]), float(cm["d_fwd"])
    yaw = float(cm["yaw_deg"]) if cm["yaw_deg"] is not None else 0.0
    pitch = float(cm["pitch_deg"])
    scores = []
    matched = 0
    for o in options:
        ol = o.lower().strip()
        sc = 0.0
        hit = False
        if "left" in ol and ("rotat" in ol or "turn" in ol or "yaw" in ol or ol == "left" or "counterclockwise" in ol):
            sc += -yaw / 18.0; hit = True
        if "right" in ol and ("rotat" in ol or "turn" in ol or "yaw" in ol or ol == "right" or "clockwise" in ol):
            sc += +yaw / 18.0; hit = True
        if "up" in ol and ("rotat" in ol or "tilt" in ol or "pitch" in ol or ol == "up" or "upward" in ol):
            sc += +pitch / 18.0; hit = True
        if "down" in ol and ("rotat" in ol or "tilt" in ol or "pitch" in ol or ol == "down" or "downward" in ol):
            sc += -pitch / 18.0; hit = True
        if any(w in ol for w in ("forward", "closer", "ahead", "advance")):
            sc += +dz * 3.0; hit = True
        if any(w in ol for w in ("backward", "away", "further", "farther", "retreat")) or ol == "back":
            sc += -dz * 3.0; hit = True
        if ("move" in ol or "shift" in ol or "pan" in ol or "strafe" in ol) and "left" in ol:
            sc += -dx * 3.0; hit = True
        if ("move" in ol or "shift" in ol or "pan" in ol or "strafe" in ol) and "right" in ol:
            sc += +dx * 3.0; hit = True
        if any(w in ol for w in ("did not move", "not rotating", "stationary", "no rotation", "still")):
            sc += 0.35 - (abs(yaw) / 25.0 + abs(pitch) / 25.0 + abs(dx) * 3.0 + abs(dz) * 3.0); hit = True
        if hit:
            matched += 1
        scores.append(sc if hit else -1e9)
    if matched < 2:
        return None
    order = np.argsort(scores)[::-1]
    margin = float(scores[order[0]] - scores[order[1]])
    if margin < 0.08:
        return None
    return int(order[0]), margin


def score_dyn_options(dyn: Dict[str, Any], options: Sequence[str]) -> Optional[Tuple[int, float]]:
    dr = float(dyn["d_right_in_c1"])
    du = float(dyn["d_up_in_c1"])
    df = float(dyn["d_fwd_in_c1"])  # A negative radial change indicates motion toward camera 1.
    norm = float(dyn["d_obj_norm"])
    scores = []
    matched = 0
    for o in options:
        ol = o.lower()
        sc = 0.0
        hit = False
        if "right" in ol:
            sc += +dr * 4.0; hit = True
        if "left" in ol:
            sc += -dr * 4.0; hit = True
        if "towards" in ol or "toward" in ol or "closer" in ol:
            sc += -df * 4.0; hit = True
        if "away" in ol or "further" in ol or "farther" in ol or "back" in ol:
            sc += +df * 4.0; hit = True
        if "up" in ol or "higher" in ol:
            sc += +du * 3.0; hit = True
        if "down" in ol or "lower" in ol:
            sc += -du * 3.0; hit = True
        if "did not move" in ol or "neither" in ol or "none" in ol or "no object" in ol or "stationary" in ol:
            sc += 0.25 - norm * 3.0; hit = True
        if hit:
            matched += 1
        scores.append(sc if hit else -1e9)
    if matched < 2:
        return None
    order = np.argsort(scores)[::-1]
    margin = float(scores[order[0]] - scores[order[1]])
    if margin < 0.05:
        return None
    return int(order[0]), margin


def _heading_from_ref_rel(anchor_w: np.ndarray, ref_w: np.ndarray, up_w: np.ndarray, ref_rel: str) -> Optional[np.ndarray]:
    """Given anchor_w, ref_w, and the reference direction relative to the anchor,
    return anchor's forward/north heading vector projected into the horizontal plane.
    """
    v = np.asarray(ref_w, dtype=np.float64) - np.asarray(anchor_w, dtype=np.float64)
    u = np.asarray(up_w, dtype=np.float64)
    u = u / max(1e-9, float(np.linalg.norm(u)))
    v_h = v - float(v @ u) * u
    vn = float(np.linalg.norm(v_h))
    if vn < 1e-6:
        return None
    v_u = v_h / vn
    rel = (ref_rel or "").lower().strip()
    if rel in ("front", "north", "ahead", "forward"):
        return v_u
    if rel in ("back", "behind", "rear", "south"):
        return -v_u
    # For a reference to the right or east, r = f x u gives f = u x r.
    if rel in ("right", "east"):
        return np.cross(u, v_u)
    if rel in ("left", "west"):
        return -np.cross(u, v_u)
    return None


def lift_entities_for_scene(
    geom: Dict[str, Any],
    grounding_per_frame: List[List[Optional[List[float]]]],
    n_entities: int,
    Q_override: Optional[List[np.ndarray]] = None,
    C_override: Optional[List[np.ndarray]] = None,
    sim3_align_pi3: Optional[Tuple[float, np.ndarray, np.ndarray]] = None,
    geom_pi3: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[Tuple[int, int], Dict[str, Any]]]:
    """Lift every grounded entity across all frames where it has a valid bbox_1000.
    Returns:
      ent_fused[e_idx]: median 3D world coordinate across visible frames
        ent_by_frame[(e_idx, frame_idx)]: per-frame world and camera coordinates for DYN
    """
    Q_list = Q_override if Q_override is not None else geom["Q_c2w"]
    C_list = C_override if C_override is not None else geom["C_w"]
    M = len(Q_list)
    ent_by_frame: Dict[Tuple[int, int], Dict[str, Any]] = {}
    ent_obs: Dict[int, List[Dict[str, Any]]] = defaultdict(list)

    for f in range(min(M, len(grounding_per_frame))):
        boxes = grounding_per_frame[f]
        for e_idx in range(min(n_entities, len(boxes))):
            b = boxes[e_idx]
            if b is None:
                continue
            r1 = lift_bbox1000_to_world(
                b,
                f,
                tuple(geom["orig_wh"][f]),
                geom["A_preproc"][f],
                geom["local_pts_128"][f],
                geom["conf_128"][f],
                Q_list[f],
                C_list[f],
            )
            if r1["status"] != "OK":
                continue
            Xw = r1["Xw"]
            # For DUAL_UNGATED, average with the Sim(3)-aligned Pi3 point when available.
            if geom_pi3 is not None and sim3_align_pi3 is not None:
                s_ba, R_ba, t_ba = sim3_align_pi3
                rp = lift_bbox1000_to_world(
                    b,
                    f,
                    tuple(geom_pi3["orig_wh"][f]),
                    geom_pi3["A_preproc"][f],
                    geom_pi3["local_pts_128"][f],
                    geom_pi3["conf_128"][f],
                    geom_pi3["Q_c2w"][f],
                    geom_pi3["C_w"][f],
                )
                if rp["status"] == "OK":
                    Xw_p_al = s_ba * (R_ba @ rp["Xw"]) + t_ba
                    Xw = 0.5 * (Xw + Xw_p_al)
            entry = dict(r1, Xw=Xw)
            ent_by_frame[(e_idx, f)] = entry
            ent_obs[e_idx].append(entry)

    ent_fused: Dict[int, Dict[str, Any]] = {}
    for e_idx, obs in ent_obs.items():
        pts = np.stack([o["Xw"] for o in obs], axis=0)
        med = np.median(pts, axis=0)
        eps = float(np.median([o["eps"] for o in obs]))
        if len(obs) >= 2:
            eps = max(eps, float(np.median(np.linalg.norm(pts - med, axis=-1))))
        ent_fused[e_idx] = {"Xw": med, "eps": eps, "n_views": len(obs), "frames": [o["frame_idx"] for o in obs]}
    return ent_fused, ent_by_frame


def execute_scene_factorized(
    pub: Dict[str, Any],
    compiled: Optional[Dict[str, Any]],
    grounding_per_frame: List[List[Optional[List[float]]]],
    geom: Dict[str, Any],
    native_pred: int,
    Q_override: Optional[List[np.ndarray]] = None,
    C_override: Optional[List[np.ndarray]] = None,
    sim3_align_pi3: Optional[Tuple[float, np.ndarray, np.ndarray]] = None,
    geom_pi3: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute the six-operator FESM-SO3 solver for one scene and geometry source.
    Always returns:
        pred (int), adopted (bool), op (str), status (str), raw_geom_state (dict for SAME_EVIDENCE_VLM)
    """
    fallback = {
        "pred": int(native_pred),
        "adopted": False,
        "op": compiled.get("op", "UNK") if isinstance(compiled, dict) else "UNK",
        "status": "FALLBACK_NATIVE",
        "raw_geom_state": None,
    }
    if not isinstance(compiled, dict):
        return fallback
    op = compiled.get("op", "UNK")
    if op == "UNK":
        return fallback

    Q_list = [np.asarray(q, dtype=np.float64) for q in (Q_override if Q_override is not None else geom["Q_c2w"])]
    C_list = [np.asarray(c, dtype=np.float64) for c in (C_override if C_override is not None else geom["C_w"])]
    M = len(Q_list)
    sc = float(geom["scene_scale"][0]) if np.ndim(geom["scene_scale"]) > 0 else float(geom["scene_scale"])
    opts = pub["options_shuffled"]

    def _parse_cam_idx(tag: Any, default_idx: int) -> int:
        if isinstance(tag, str) and tag.startswith("cam:"):
            val = tag.split(":", 1)[1]
            if val == "last":
                return M - 1
            try:
                return max(0, min(M - 1, int(val) - 1))
            except Exception:
                return default_idx
        return default_idx

    # ---- OP 1: CAM (Camera Ego-Motion + OpenGL Euler) ----
    if op == "CAM" and M >= 2:
        views = compiled.get("views", [1, M])
        i1 = max(0, min(M - 1, int(views[0]) - 1)) if len(views) >= 1 else 0
        i2 = max(0, min(M - 1, int(views[-1]) - 1)) if len(views) >= 2 else M - 1
        if i1 == i2:
            i1, i2 = 0, M - 1
        cm = op_cam_motion(Q_list[i1], C_list[i1], Q_list[i2], C_list[i2], scene_scale=sc)
        raw_state = {
            "op": "CAM",
            "frame_pair": [i1 + 1, i2 + 1],
            "d_right": round(cm["d_right"], 3),
            "d_up": round(cm["d_up"], 3),
            "d_fwd": round(cm["d_fwd"], 3),
            "yaw_deg": None if cm["yaw_deg"] is None else round(cm["yaw_deg"], 1),
            "pitch_deg": round(cm["pitch_deg"], 1),
            "roll_deg": round(cm["roll_deg"], 1),
            "rot_geodesic_deg": round(cm["rot_geodesic_deg"], 1),
        }
        if compiled.get("sub_mode") == "EULER_GL":
            sc_eu = score_euler_gl_options(np.array(cm["R_rel_in_c1"]), opts)
            if sc_eu is not None:
                return {"pred": sc_eu[0], "adopted": True, "op": "CAM", "status": "OK_EULER_GL", "raw_geom_state": raw_state}
            return fallback
        res = score_cam_motion_options(cm, opts)
        if res is not None:
            return {"pred": res[0], "adopted": True, "op": "CAM", "status": "OK_CAM", "raw_geom_state": raw_state}
        return fallback

    # ---- OP 2: POSE (Camera-Camera Relative Position / Heading) ----
    if op == "POSE" and M >= 2:
        i_obs = _parse_cam_idx(compiled.get("observer"), 0)
        i_tgt = _parse_cam_idx(compiled.get("target"), M - 1)
        if i_obs == i_tgt:
            i_obs, i_tgt = 0, M - 1
        rp = op_rel_pose_frame(Q_list[i_obs], C_list[i_obs], Q_list[i_tgt], C_list[i_tgt])
        az = rp["pos_c2_in_c1_az_deg"]
        if az is None:
            return fallback
        res = score_azimuth_options(az, opts, min_margin_deg=6.0)
        raw_state = {
            "op": "POSE",
            "observer_cam": i_obs + 1,
            "target_cam": i_tgt + 1,
            "target_az_deg_in_observer_cam": round(az, 1),
            "heading_az_deg_in_observer_cam": None if rp["heading_c2_in_c1_az_deg"] is None else round(rp["heading_c2_in_c1_az_deg"], 1),
            "dist_scene_units": round(rp["dist"] / max(1e-4, sc), 3),
        }
        if res is not None:
            return {"pred": res[0], "adopted": True, "op": "POSE", "status": "OK_POSE", "raw_geom_state": raw_state}
        return fallback

    # Lift entities for SECTOR / DIST / DYN / CHAIN
    entities = compiled.get("entities", [])
    ent_fused, ent_by_frame = lift_entities_for_scene(
        geom,
        grounding_per_frame,
        len(entities),
        Q_override=Q_list,
        C_override=C_list,
        sim3_align_pi3=sim3_align_pi3,
        geom_pi3=geom_pi3,
    )

    # ---- OP 5: DYN (Dynamic Object World Trajectory Decoupled from Camera Motion) ----
    if op == "DYN" and M >= 2 and entities:
        views = compiled.get("views", [1, M])
        f1 = max(0, min(M - 1, int(views[0]) - 1)) if len(views) >= 1 else 0
        f2 = max(0, min(M - 1, int(views[-1]) - 1)) if len(views) >= 2 else M - 1
        if f1 == f2:
            f1, f2 = 0, M - 1
        # Find the first entity grounded in both frames.
        chosen_e = None
        for e_idx in range(len(entities)):
            if (e_idx, f1) in ent_by_frame and (e_idx, f2) in ent_by_frame:
                chosen_e = e_idx
                break
        if chosen_e is None:
            return fallback
        o1, o2 = ent_by_frame[(chosen_e, f1)], ent_by_frame[(chosen_e, f2)]
        dyn = op_dynamic_obj_traj(o1["Xc"], o2["Xc"], Q_list[f1], C_list[f1], Q_list[f2], C_list[f2], scene_scale=sc)
        if dyn["status"] != "OK":
            return fallback
        res = score_dyn_options(dyn, opts)
        raw_state = {
            "op": "DYN",
            "entity": entities[chosen_e],
            "frames": [f1 + 1, f2 + 1],
            "d_right_in_c1": round(dyn["d_right_in_c1"], 3),
            "d_up_in_c1": round(dyn["d_up_in_c1"], 3),
            "d_fwd_in_c1": round(dyn["d_fwd_in_c1"], 3),
            "d_obj_norm": round(dyn["d_obj_norm"], 3),
        }
        if res is not None:
            return {"pred": res[0], "adopted": True, "op": "DYN", "status": "OK_DYN", "raw_geom_state": raw_state}
        return fallback

    # ---- OP 3: SECTOR (Anchor-Relative Direction) ----
    if op == "SECTOR" and entities:
        obs_tag = str(compiled.get("observer", "unknown"))
        tgt_tag = str(compiled.get("target", "ent:0"))
        hcue = compiled.get("heading_cue") or {}
        hmode = str(hcue.get("mode", "none"))
        up_world = -Q_list[0] @ np.array([0.0, 1.0, 0.0])

        # Case 3A: observer = room_center_facing_cam, target = ent:0
        if obs_tag == "room_center_facing_cam" and 0 in ent_fused:
            cam_c = C_list[0]
            cam_f = Q_list[0] @ np.array([0.0, 0.0, 1.0])
            # Room center sits directly along Frame 0 optical axis at median scene depth
            room_center = cam_c + max(0.5, sc) * cam_f
            heading = cam_c - room_center  # Orient the observer toward the camera.
            sec = op_anchor_sector(room_center, ent_fused[0]["Xw"], heading, up_world, HeadingSource.EXPLICIT_PROMPT_TURN)
            if sec["az_deg"] is not None:
                res = score_azimuth_options(sec["az_deg"], opts, min_margin_deg=5.0)
                raw_state = {
                    "op": "SECTOR_FACING_CAM",
                    "entity": entities[0],
                    "pr": round(sec["pr"], 3),
                    "pf": round(sec["pf"], 3),
                    "az_deg": round(sec["az_deg"], 1),
                }
                if res is not None:
                    return {"pred": res[0], "adopted": True, "op": "SECTOR", "status": "OK_FACING_CAM", "raw_geom_state": raw_state}
            return fallback

        # Case 3B: observer = cam:k, target = options ("what object is on your right/left/front/behind?")
        if obs_tag.startswith("cam:") and tgt_tag == "options":
            i_obs = _parse_cam_idx(obs_tag, M - 1)
            qdir = str(compiled.get("target_dir_query") or "").lower()
            target_az = _option_target_azimuth_deg(qdir)
            if target_az is None:
                return fallback
            cam_f = Q_list[i_obs] @ np.array([0.0, 0.0, 1.0])
            cam_u = -Q_list[i_obs] @ np.array([0.0, 1.0, 0.0])
            cand_errs = []
            raw_ents = {}
            for e_idx in range(min(len(entities), len(opts))):
                if e_idx not in ent_fused:
                    continue
                sec = op_anchor_sector(C_list[i_obs], ent_fused[e_idx]["Xw"], cam_f, cam_u, HeadingSource.CAMERA_AXIS)
                if sec["az_deg"] is not None:
                    cand_errs.append((e_idx, _ang_diff_deg(sec["az_deg"], target_az)))
                    raw_ents[entities[e_idx]] = {"az_deg": round(sec["az_deg"], 1), "pr": round(sec["pr"], 3), "pf": round(sec["pf"], 3)}
            if len(cand_errs) >= 2:
                cand_errs.sort(key=lambda x: x[1])
                if cand_errs[1][1] - cand_errs[0][1] >= 10.0:
                    return {
                        "pred": int(cand_errs[0][0]),
                        "adopted": True,
                        "op": "SECTOR",
                        "status": "OK_CAM_OBJ_OPTIONS",
                        "raw_geom_state": {"op": "SECTOR_CAM_OPTS", "observer_cam": i_obs + 1, "query_dir": qdir, "entities_3d": raw_ents},
                    }
            return fallback

        # Case 3C: observer = cam:k, target = ent:0
        if obs_tag.startswith("cam:") and 0 in ent_fused:
            i_obs = _parse_cam_idx(obs_tag, M - 1)
            cam_f = Q_list[i_obs] @ np.array([0.0, 0.0, 1.0])
            cam_u = -Q_list[i_obs] @ np.array([0.0, 1.0, 0.0])
            sec = op_anchor_sector(C_list[i_obs], ent_fused[0]["Xw"], cam_f, cam_u, HeadingSource.CAMERA_AXIS)
            if sec["az_deg"] is not None:
                res = score_azimuth_options(sec["az_deg"], opts, min_margin_deg=6.0)
                raw_state = {
                    "op": "SECTOR_CAM_OBJ",
                    "observer_cam": i_obs + 1,
                    "entity": entities[0],
                    "pr": round(sec["pr"], 3),
                    "pf": round(sec["pf"], 3),
                    "az_deg": round(sec["az_deg"], 1),
                }
                if res is not None:
                    return {"pred": res[0], "adopted": True, "op": "SECTOR", "status": "OK_CAM_OBJ", "raw_geom_state": raw_state}
            return fallback

        # Case 3D: observer = ent:0, target = ent:1, heading_cue = ref_ent (e.g. "painting is behind the bed")
        if obs_tag == "ent:0" and hmode == "ref_ent":
            ref_idx = hcue.get("ref_ent_idx")
            ref_rel = hcue.get("ref_rel")
            if isinstance(ref_idx, int) and 0 in ent_fused and 1 in ent_fused and ref_idx in ent_fused and ref_rel:
                h_vec = _heading_from_ref_rel(ent_fused[0]["Xw"], ent_fused[ref_idx]["Xw"], up_world, str(ref_rel))
                if h_vec is not None:
                    sec = op_anchor_sector(ent_fused[0]["Xw"], ent_fused[1]["Xw"], h_vec, up_world, HeadingSource.DIRECTED_PART_ENDPOINTS)
                    if sec["az_deg"] is not None:
                        res = score_azimuth_options(sec["az_deg"], opts, min_margin_deg=8.0)
                        raw_state = {
                            "op": "SECTOR_OBJ_OBJ",
                            "anchor": entities[0],
                            "target": entities[1],
                            "ref": entities[ref_idx],
                            "ref_rel": ref_rel,
                            "pr": round(sec["pr"], 3),
                            "pf": round(sec["pf"], 3),
                            "az_deg": round(sec["az_deg"], 1),
                        }
                        if res is not None:
                            return {"pred": res[0], "adopted": True, "op": "SECTOR", "status": "OK_OBJ_OBJ", "raw_geom_state": raw_state}
            return fallback

        # Use the native fallback when heading is unavailable.
        return fallback

    # ---- OP 4: DIST (Relative 3D Distance Ordering) ----
    if op == "DIST" and len(ent_fused) >= 2:
        obs_tag = str(compiled.get("observer", "cam:1"))
        if obs_tag.startswith("cam:"):
            i_obs = _parse_cam_idx(obs_tag, 0)
            origin = C_list[i_obs]
            cand_indices = [e for e in range(len(entities)) if e in ent_fused]
        elif obs_tag == "ent:0" and 0 in ent_fused:
            origin = ent_fused[0]["Xw"]
            cand_indices = [e for e in range(1, len(entities)) if e in ent_fused]
        else:
            return fallback
        if len(cand_indices) < 2:
            return fallback
        # Map options to candidate entities by substring match or index
        want_farther = any(w in pub["question"].lower() for w in ("farther", "further", "farthest", "furthest", "longest"))
        dists = {e: float(np.linalg.norm(ent_fused[e]["Xw"] - origin)) / max(1e-4, sc) for e in cand_indices}
        opt_scores = []
        matched = 0
        for oi, o in enumerate(opts):
            ol = o.lower()
            best_e = None
            for e in cand_indices:
                if entities[e].lower() in ol or ol in entities[e].lower():
                    best_e = e
                    break
            if best_e is None and oi in dists and len(cand_indices) == len(opts):
                best_e = oi
            if best_e is not None:
                matched += 1
                opt_scores.append(dists[best_e] if want_farther else -dists[best_e])
            else:
                opt_scores.append(-1e9)
        if matched >= 2:
            order = np.argsort(opt_scores)[::-1]
            if float(opt_scores[order[0]] - opt_scores[order[1]]) >= 0.05:
                raw_state = {
                    "op": "DIST",
                    "observer": obs_tag,
                    "want_farther": want_farther,
                    "dists_scene_units": {entities[e]: round(dists[e], 3) for e in cand_indices},
                }
                return {"pred": int(order[0]), "adopted": True, "op": "DIST", "status": "OK_DIST", "raw_geom_state": raw_state}
        return fallback

    return fallback


# =====================================================================
# Subcommands: compile-ground | solve-cpu | vlm-controls | score
# =====================================================================
def load_jsonl(path: str) -> List[Dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def cmd_compile_ground(args):
    os.makedirs(args.out_dir, exist_ok=True)
    cache_path = os.path.join(args.out_dir, f"compile_ground_{args.split}.jsonl")
    done = {}
    if os.path.exists(cache_path):
        for r in load_jsonl(cache_path):
            done[r["scene_id"]] = r

    recs = load_jsonl(args.manifest)
    if args.max_scenes > 0:
        recs = recs[: args.max_scenes]

    loader = MultiSourceImageLoader(
        mmsi_path=args.mmsi_parquet,
        sat_test_path=args.sat_test_parquet,
        sat_val_path=args.sat_val_parquet,
        treebench_path=args.treebench_tsv,
    )
    worker = Qwen4BBlindedWorker(args.backend, args.model_dir)
    t_wall0 = time.time()
    n_fast, n_llm_comp, n_ground_calls = 0, 0, 0

    for idx, rec in enumerate(recs):
        sid = rec["scene_id"]
        if sid in done:
            continue
        # Pass only whitelisted public fields to compilation and grounding.
        pub = strip_private_fields_whitelist(rec)
        comp = compile_query_4b(worker, pub)
        if comp["raw"] == "FAST_PATH":
            n_fast += 1
        else:
            n_llm_comp += 1

        compiled = comp["compiled"]
        entities = compiled.get("entities", []) if isinstance(compiled, dict) else []
        grounding_per_frame = []
        ground_statuses = []
        if entities:
            imgs = loader.load_images(rec)
            for f_idx, im in enumerate(imgs):
                g = ground_entities_single_frame(worker, im, entities)
                grounding_per_frame.append(g["boxes"])
                ground_statuses.append(g["status"])
                n_ground_calls += 1

        entry = {
            "scene_id": sid,
            "n_frames": pub["n_frames"],
            "compile_status": comp["status"],
            "compiled": compiled,
            "grounding_per_frame": grounding_per_frame,
            "ground_statuses": ground_statuses,
        }
        with open(cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        done[sid] = entry
        if (idx + 1) % 30 == 0 or (idx + 1) == len(recs):
            print(
                f"[compile-ground {args.split}] {idx+1}/{len(recs)} | fast={n_fast} llm_comp={n_llm_comp} ground_calls={n_ground_calls} | vram={worker.vram_stats_mib()}",
                flush=True,
            )

    meta = {
        "split": args.split,
        "n_scenes": len(recs),
        "n_fast": n_fast,
        "n_llm_comp": n_llm_comp,
        "n_ground_calls": n_ground_calls,
        "load_sec": round(worker.load_sec, 3),
        "wall_sec": round(time.time() - t_wall0, 3),
        "vram": worker.vram_stats_mib(),
    }
    with open(os.path.join(args.out_dir, f"compile_ground_{args.split}_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[compile-ground {args.split} DONE] {json.dumps(meta)}", flush=True)


def _load_npz_dict(path: str) -> Dict[str, Any]:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def cmd_solve_cpu(args):
    """Blinded CPU solver: produces VGGT_ONLY (primary), PI3_ONLY, DUAL_UNGATED, FUSED_GATE,
    DONOR_PLACEBO_FACTOR, and same_evidence_requests.jsonl from backbone, compiler, and grounding caches.
    """
    os.makedirs(args.out_dir, exist_ok=True)
    frozen_cfg = json.load(open(args.frozen_config, "r", encoding="utf-8"))
    tau_dev = frozen_cfg["tau_dev_q80_deg"]
    cross_audit = json.load(open(args.cross_audit, "r", encoding="utf-8"))
    cg_map = {r["scene_id"]: r for r in load_jsonl(args.compile_ground)}

    # Load the public native fallback predictions.
    native_map = {}
    if args.native_fallback and os.path.exists(args.native_fallback):
        native_map = {str(k): int(v) for k, v in json.load(open(args.native_fallback, "r", encoding="utf-8")).items()}
    elif args.step0_records and os.path.exists(args.step0_records):
        for r in load_jsonl(args.step0_records):
            if r.get("arm") == "BUNDLE_6ARM" and "NATIVE_MULTIVIEW" in r.get("arms", {}):
                native_map[r["scene_id"]] = int(r["arms"]["NATIVE_MULTIVIEW"])
            elif r.get("arm") == "NATIVE_MULTIVIEW":
                native_map[r["scene_id"]] = int(r["pred_idx"])

    # Index donors by the public frame count.
    donor_recs = load_jsonl(args.donor_manifest)
    donors_by_nf: Dict[int, List[str]] = defaultdict(list)
    for dr in donor_recs:
        sid_d = dr["scene_id"]
        if os.path.exists(os.path.join(args.vggt_dir, "scenes", f"{sid_d}.npz")):
            donors_by_nf[int(dr["n_frames"])].append(sid_d)

    recs = load_jsonl(args.manifest)
    if args.max_scenes > 0:
        recs = recs[: args.max_scenes]

    store_path = os.path.join(args.out_dir, f"arms_cpu_{args.split}.jsonl")
    if os.path.exists(store_path):
        os.remove(store_path)
    store = ResumableArmStore(store_path)
    same_ev_reqs = []

    for idx, rec in enumerate(recs):
        pub = strip_private_fields_whitelist(rec)
        sid = pub["scene_id"]
        nf = int(pub["n_frames"])
        native_pred = native_map.get(sid, 0)
        cg = cg_map.get(sid, {})
        compiled = cg.get("compiled")
        gpf = cg.get("grounding_per_frame", [])

        gv = _load_npz_dict(os.path.join(args.vggt_dir, "scenes", f"{sid}.npz"))
        gp = _load_npz_dict(os.path.join(args.pi3_dir, "scenes", f"{sid}.npz"))
        ca = cross_audit.get(sid, {})

        # Validate frame identity before fusing geometry.
        verify_frame_fusion_contract(0, pub["frame_hashes"][0], 0, str(gv["frame_hashes"][0]), tuple(gv["orig_wh"][0]), tuple(gp["orig_wh"][0]))

        # 1. VGGT_ONLY primary arm
        r_vggt = execute_scene_factorized(pub, compiled, gpf, gv, native_pred)
        store.append({"arm": "VGGT_ONLY", "scene_id": sid, **r_vggt})

        # 2. PI3_ONLY
        r_pi3 = execute_scene_factorized(pub, compiled, gpf, gp, native_pred)
        store.append({"arm": "PI3_ONLY", "scene_id": sid, **r_pi3})

        # 3. DUAL_UNGATED
        if ca.get("fused") and ca.get("sim3_scale") is not None:
            dual_Q = [np.asarray(q, dtype=np.float64) for q in ca["dual_Q"]]
            dual_C = [np.asarray(c, dtype=np.float64) for c in ca["dual_C"]]
            sim3_tup = (float(ca["sim3_scale"]), np.asarray(ca["sim3_R"], dtype=np.float64), np.asarray(ca["sim3_t"], dtype=np.float64))
            r_dual = execute_scene_factorized(pub, compiled, gpf, gv, native_pred, Q_override=dual_Q, C_override=dual_C, sim3_align_pi3=sim3_tup, geom_pi3=gp)
        else:
            r_dual = dict(r_vggt)
        store.append({"arm": "DUAL_UNGATED", "scene_id": sid, **r_dual})

        # 4. FUSED_GATE uses NATIVE_MULTIVIEW when multiview disagreement exceeds tau_dev_q80.
        d_rot = ca.get("delta_rot_deg")
        gated = (nf >= 2) and (tau_dev is not None) and (d_rot is not None) and (float(d_rot) > float(tau_dev))
        if gated:
            r_gate = {"pred": int(native_pred), "adopted": False, "op": r_dual["op"], "status": "GATED_FALLBACK_NATIVE", "raw_geom_state": None, "gated": True, "delta_rot_deg": d_rot}
        else:
            r_gate = dict(r_dual, gated=False, delta_rot_deg=d_rot)
        store.append({"arm": "FUSED_GATE", "scene_id": sid, **r_gate})

        # 5. DONOR_PLACEBO_FACTOR (Blind donor matched strictly by public n_frames, deterministic hash)
        pool = donors_by_nf.get(nf, [])
        if pool and r_vggt["adopted"]:
            h_int = int(hashlib.sha256(sid.encode("utf-8")).hexdigest()[:8], 16)
            donor_sid = pool[h_int % len(pool)]
            gd = _load_npz_dict(os.path.join(args.vggt_dir, "scenes", f"{donor_sid}.npz"))
            r_donor = execute_scene_factorized(pub, compiled, gpf, gd, native_pred)
            r_donor["donor_sid"] = donor_sid
            r_donor["donor_valid"] = True
        else:
            r_donor = {"pred": int(native_pred), "adopted": False, "op": r_vggt["op"], "status": "DONOR_NOT_APPLICABLE", "raw_geom_state": None, "donor_sid": None, "donor_valid": False}
        store.append({"arm": "DONOR_PLACEBO_FACTOR", "scene_id": sid, **r_donor})

        # Match the SAME_EVIDENCE_VLM request to the VGGT_ONLY adoption mask and geometry.
        same_ev_reqs.append({
            "scene_id": sid,
            "adopted": bool(r_vggt["adopted"]),
            "fallback_pred": int(native_pred),
            "op": r_vggt["op"],
            "raw_geom_state": r_vggt["raw_geom_state"],
        })

    with open(os.path.join(args.out_dir, f"same_evidence_reqs_{args.split}.jsonl"), "w", encoding="utf-8") as f:
        for rq in same_ev_reqs:
            f.write(json.dumps(rq, ensure_ascii=False) + "\n")

    # Summarize adoption rates before scoring.
    for arm in ("VGGT_ONLY", "PI3_ONLY", "DUAL_UNGATED", "FUSED_GATE", "DONOR_PLACEBO_FACTOR"):
        rs = list(store.all_for_arm(arm).values())
        ad = sum(1 for r in rs if r.get("adopted"))
        print(f"[solve-cpu {args.split}] {arm:22s}: total={len(rs)} adopted={ad} ({100.0*ad/max(1,len(rs)):.1f}%)", flush=True)


def cmd_vlm_controls(args):
    """Run SAME_EVIDENCE_VLM, BLIND_RESAMPLE, and TEXT_ONLY_BLIND on public inputs."""
    os.makedirs(args.out_dir, exist_ok=True)
    recs = load_jsonl(args.manifest)
    if args.max_scenes > 0:
        recs = recs[: args.max_scenes]
    req_map = {r["scene_id"]: r for r in load_jsonl(args.same_evidence_reqs)}
    loader = MultiSourceImageLoader(
        mmsi_path=args.mmsi_parquet,
        sat_test_path=args.sat_test_parquet,
        sat_val_path=args.sat_val_parquet,
        treebench_path=args.treebench_tsv,
    )
    worker = Qwen4BBlindedWorker(args.backend, args.model_dir)
    store_path = os.path.join(args.out_dir, f"arms_vlm_controls_{args.split}.jsonl")
    store = ResumableArmStore(store_path)
    t0 = time.time()

    for idx, rec in enumerate(recs):
        pub = strip_private_fields_whitelist(rec)
        sid = pub["scene_id"]
        opts = pub["options_shuffled"]
        letters = OPTION_LETTERS[: len(opts)]
        opt_block = "\n".join(f"{letters[i]}. {opts[i]}" for i in range(len(opts)))
        rq = req_map[sid]

        # 1. SAME_EVIDENCE_VLM receives the VGGT_ONLY adoption mask and geometric state.
        if not store.has("SAME_EVIDENCE_VLM", sid):
            if rq["adopted"] and rq["raw_geom_state"] is not None:
                imgs = loader.load_images(rec)
                geom_json = json.dumps(rq["raw_geom_state"], ensure_ascii=False)
                prompt = (
                    f"You are given {len(imgs)} scene image(s) and raw 3D geometric measurements computed by VGGT-1B:\n"
                    f"3D_STATE = {geom_json}\n"
                    f"Use these exact 3D measurements and the images to answer the question.\n"
                    f"Question: {pub['question']}\nOptions:\n{opt_block}\n"
                    f"Respond with ONLY the single capital letter ({', '.join(letters)})."
                )
                pred, _ = worker.score_mc_letter(imgs, prompt, len(opts))
                store.append({"arm": "SAME_EVIDENCE_VLM", "scene_id": sid, "pred": int(pred), "adopted": True, "op": rq["op"]})
            else:
                store.append({"arm": "SAME_EVIDENCE_VLM", "scene_id": sid, "pred": int(rq["fallback_pred"]), "adopted": False, "op": rq["op"]})

        # 2. TEXT_ONLY_BLIND (no images, no 3D state -> text-prior floor)
        if not store.has("TEXT_ONLY_BLIND", sid):
            prompt_txt = (
                f"Answer the following spatial multiple-choice question from text alone.\n"
                f"Question: {pub['question']}\nOptions:\n{opt_block}\n"
                f"Respond with ONLY the single capital letter ({', '.join(letters)})."
            )
            pred_t, _ = worker.score_mc_letter([], prompt_txt, len(opts))
            store.append({"arm": "TEXT_ONLY_BLIND", "scene_id": sid, "pred": int(pred_t), "adopted": False, "op": rq["op"]})

        if (idx + 1) % 50 == 0 or (idx + 1) == len(recs):
            print(f"[vlm-controls {args.split}] {idx+1}/{len(recs)} | elapsed={time.time()-t0:.1f}s | vram={worker.vram_stats_mib()}", flush=True)

    print(f"[vlm-controls {args.split} DONE] elapsed={time.time()-t0:.1f}s vram={worker.vram_stats_mib()}", flush=True)


def cmd_score(args):
    """Hash the prediction files before reading manifest_gold_private.json."""
    os.makedirs(args.out_dir, exist_ok=True)
    # 1. Seal the scoring inputs before reading gold labels.
    seal_hashes = {}
    for p in [args.frozen_config, args.arms_cpu, args.arms_vlm_controls]:
        if p and os.path.exists(p):
            h = hashlib.sha256(open(p, "rb").read()).hexdigest()
            seal_hashes[os.path.basename(p)] = h

    gold_db = json.load(open(args.gold_private, "r", encoding="utf-8"))
    gold_split = gold_db[args.split] if args.split in gold_db else gold_db
    recs = load_jsonl(args.manifest)
    if args.max_scenes > 0:
        recs = recs[: args.max_scenes]

    cross_audit = json.load(open(args.cross_audit, "r", encoding="utf-8"))
    arms_by_name: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for p in [args.arms_cpu, args.arms_vlm_controls]:
        if p and os.path.exists(p):
            for r in load_jsonl(p):
                arms_by_name[r["arm"]][r["scene_id"]] = r

    # Load baseline predictions, geometry-only answers, and pose spread from BUNDLE_6ARM.
    step0_geom_only = {}
    old_spread = {}
    if args.step0_records and os.path.exists(args.step0_records):
        for r in load_jsonl(args.step0_records):
            sid_r = r["scene_id"]
            if r.get("arm") == "BUNDLE_6ARM":
                for a_name, pred_v in r.get("arms", {}).items():
                    if pred_v is not None:
                        arms_by_name[f"STEP0_{a_name}"][sid_r] = {"pred": int(pred_v), "adopted": True}
                if r.get("geometry_only_ans") is not None:
                    step0_geom_only[sid_r] = int(r["geometry_only_ans"])
                if r.get("pose_rot_spread_deg") is not None:
                    old_spread[sid_r] = float(r["pose_rot_spread_deg"])

    if args.step0_vggt_summary and os.path.exists(args.step0_vggt_summary):
        vs = json.load(open(args.step0_vggt_summary, "r", encoding="utf-8"))
        for sid, info in vs.items():
            if sid not in old_spread and info.get("pose_rot_spread_deg") is not None:
                old_spread[sid] = float(info["pose_rot_spread_deg"])

    # Rekey the gold lookup from question ID to scene ID.
    gold_map = {}
    if isinstance(gold_split, dict):
        for k, v in gold_split.items():
            if isinstance(v, dict) and "scene_id" in v:
                gold_map[v["scene_id"]] = v
            else:
                gold_map[k] = v
    elif isinstance(gold_split, list):
        for v in gold_split:
            gold_map[v["scene_id"]] = v

    def _is_correct(arm_name: str, sid: str) -> Optional[int]:
        if sid not in arms_by_name.get(arm_name, {}) or sid not in gold_map:
            return None
        pred_idx = int(arms_by_name[arm_name][sid]["pred"])
        g_idx = int(gold_map[sid]["gold_idx_shuffled"])
        return 1 if pred_idx == g_idx else 0

    def _subset_ids(mode: str) -> List[str]:
        out = []
        for r in recs:
            sid = r["scene_id"]
            if sid not in gold_map:
                continue
            g = gold_map[sid]
            src = g.get("source", "")
            prim = g.get("primitive_type", "")
            if mode == "ALL":
                out.append(sid)
            elif mode == "N270_MMSI_SAT" and src in ("MMSI", "SAT_test_real", "SAT_val_syn", "SAT"):
                out.append(sid)
            elif mode == "MULTIVIEW_240" and int(r["n_frames"]) >= 2:
                out.append(sid)
            elif mode == "SINGLEVIEW_60" and int(r["n_frames"]) == 1:
                out.append(sid)
            elif mode == "HIST_101" and sid in step0_geom_only:
                out.append(sid)
            elif mode == "CAM_MOTION_105" and prim in ("CAM_MOTION", "SAT_EGO_MOTION"):
                out.append(sid)
        return out

    def _paired(arm_a: str, arm_b: str, sids: Sequence[str]) -> Dict[str, Any]:
        b = c = n = ca = cb = 0
        for sid in sids:
            ya = _is_correct(arm_a, sid)
            yb = _is_correct(arm_b, sid)
            if ya is None or yb is None:
                continue
            n += 1
            ca += ya
            cb += yb
            if ya == 1 and yb == 0:
                b += 1
            elif ya == 0 and yb == 1:
                c += 1
        mc = exact_mcnemar(b, c)
        return {
            "arm_a": arm_a,
            "arm_b": arm_b,
            "N": n,
            "acc_a": round(ca / max(1, n), 4),
            "acc_b": round(cb / max(1, n), 4),
            "delta_pp": round(100.0 * (ca - cb) / max(1, n), 2),
            "b": b,
            "c": c,
            "D": b + c,
            "p_one_sided_gt": round(mc["p_one_sided_gt"], 6),
            "p_two_sided": round(mc["p_two_sided"], 6),
            "U95_pp": round(100.0 * conservative_u95_iid(n, b, c), 2) if n > 0 else None,
            "E_stop_06": round(fixed_quota_e_stop(n, b, c, 0.06, 0.30), 4) if n > 0 else None,
        }

    report: Dict[str, Any] = {
        "split": args.split,
        "seal_hashes": seal_hashes,
        "subset_counts": {k: len(_subset_ids(k)) for k in ("ALL", "N270_MMSI_SAT", "MULTIVIEW_240", "SINGLEVIEW_60", "HIST_101", "CAM_MOTION_105")},
        "arm_accuracies": {},
        "key_paired_comparisons": {},
        "primitive_breakdown": {},
        "step1a_auroc": {},
        "gate_retention_check": {},
    }

    for subset_name in ("ALL", "N270_MMSI_SAT", "MULTIVIEW_240", "SINGLEVIEW_60", "HIST_101", "CAM_MOTION_105"):
        sids = _subset_ids(subset_name)
        report["arm_accuracies"][subset_name] = {}
        for arm_name in sorted(arms_by_name.keys()):
            ys = [_is_correct(arm_name, s) for s in sids]
            ys = [y for y in ys if y is not None]
            ad = sum(1 for s in sids if arms_by_name[arm_name].get(s, {}).get("adopted"))
            if ys:
                report["arm_accuracies"][subset_name][arm_name] = {
                    "n": len(ys),
                    "correct": sum(ys),
                    "acc": round(sum(ys) / len(ys), 4),
                    "adopted": ad,
                }

    # Paired comparisons of the primary arm, alternative backbones, and gating.
    pairs = [
        ("VGGT_ONLY", "STEP0_RAW_VGGT_POINTEST", "N270_MMSI_SAT"),
        ("VGGT_ONLY", "STEP0_NATIVE_MULTIVIEW", "N270_MMSI_SAT"),
        ("VGGT_ONLY", "SAME_EVIDENCE_VLM", "N270_MMSI_SAT"),
        ("VGGT_ONLY", "DONOR_PLACEBO_FACTOR", "N270_MMSI_SAT"),
        ("VGGT_ONLY", "STEP0_RAW_VGGT_POINTEST", "ALL"),
        ("VGGT_ONLY", "STEP0_NATIVE_MULTIVIEW", "ALL"),
        ("PI3_ONLY", "VGGT_ONLY", "MULTIVIEW_240"),
        ("DUAL_UNGATED", "VGGT_ONLY", "MULTIVIEW_240"),
        ("DUAL_UNGATED", "PI3_ONLY", "MULTIVIEW_240"),
        ("FUSED_GATE", "DUAL_UNGATED", "MULTIVIEW_240"),
        ("VGGT_ONLY", "STEP0_NATIVE_MULTIVIEW", "HIST_101"),
        ("PI3_ONLY", "VGGT_ONLY", "HIST_101"),
        ("DUAL_UNGATED", "VGGT_ONLY", "HIST_101"),
    ]
    for a, b, sub_name in pairs:
        if a in arms_by_name and b in arms_by_name:
            report["key_paired_comparisons"][f"{a}_vs_{b}__{sub_name}"] = _paired(a, b, _subset_ids(sub_name))

    # On MULTIVIEW_240, retain the gate if b - c >= 8 and p_one_sided_gt <= 0.05.
    g_cmp = report["key_paired_comparisons"].get("FUSED_GATE_vs_DUAL_UNGATED__MULTIVIEW_240")
    if g_cmp:
        keep_gate = (g_cmp["b"] - g_cmp["c"] >= 8) and (g_cmp["p_one_sided_gt"] <= 0.05)
        report["gate_retention_check"] = {
            **g_cmp,
            "verdict": "KEEP_FUSED_GATE" if keep_gate else "DROP_GATE_KEEP_UNGATED_DEFAULT",
        }

    # Break down results by primitive over the full set.
    by_prim: Dict[str, List[str]] = defaultdict(list)
    for r in recs:
        sid = r["scene_id"]
        if sid in gold_map:
            by_prim[gold_map[sid].get("primitive_type", "UNKNOWN")].append(sid)
    for prim, sids in sorted(by_prim.items()):
        row = {"n": len(sids)}
        for arm_name in ("STEP0_NATIVE_MULTIVIEW", "STEP0_RAW_VGGT_POINTEST", "VGGT_ONLY", "PI3_ONLY", "DUAL_UNGATED", "FUSED_GATE", "SAME_EVIDENCE_VLM", "DONOR_PLACEBO_FACTOR"):
            if arm_name in arms_by_name:
                ys = [_is_correct(arm_name, s) for s in sids if _is_correct(arm_name, s) is not None]
                ad = sum(1 for s in sids if arms_by_name[arm_name].get(s, {}).get("adopted"))
                row[arm_name] = {"acc": round(sum(ys) / max(1, len(ys)), 4), "correct": sum(ys), "adopted": ad}
        report["primitive_breakdown"][prim] = row

    # Compute pooled and within-source AUROC on HIST_101 and MULTIVIEW_240.
    for subset_name, ref_arm in [("HIST_101", "STEP0_GEOM_ONLY"), ("MULTIVIEW_240", "VGGT_ONLY"), ("MULTIVIEW_240", "DUAL_UNGATED")]:
        sids = _subset_ids(subset_name)
        auroc_block = {}
        for score_name in ("delta_rot_deg", "delta_trans_dir_deg", "delta_trans_mag", "delta_pts", "old_vggt_spread"):
            items = []
            for sid in sids:
                if ref_arm == "STEP0_GEOM_ONLY":
                    if sid not in step0_geom_only:
                        continue
                    is_err = 0 if step0_geom_only[sid] == int(gold_map[sid]["gold_idx_shuffled"]) else 1
                else:
                    y = _is_correct(ref_arm, sid)
                    if y is None:
                        continue
                    is_err = 1 - y
                sc_val = old_spread.get(sid) if score_name == "old_vggt_spread" else cross_audit.get(sid, {}).get(score_name)
                if sc_val is None or not math.isfinite(float(sc_val)):
                    continue
                src_raw = gold_map[sid].get("source", "UNKNOWN")
                src_grp = "SAT" if src_raw.startswith("SAT") else src_raw
                items.append({"source": src_grp, "score": float(sc_val), "is_err": is_err})
            if items:
                auroc_block[score_name] = stratified_auroc_report(items, "score", "is_err", "source")
        report["step1a_auroc"][f"{subset_name}__err_of_{ref_arm}"] = auroc_block

    out_json = os.path.join(args.out_dir, f"step1_final_report_{args.split}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[SCORE {args.split} DONE] wrote {out_json}", flush=True)
    for k, v in report["key_paired_comparisons"].items():
        print(f"  {k}: {v['acc_a']*100:.2f}% vs {v['acc_b']*100:.2f}% ({v['delta_pp']:+.2f} pp, b={v['b']}, c={v['c']}, p1={v['p_one_sided_gt']}, U95={v['U95_pp']}pp, E-={v['E_stop_06']})", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("compile-ground")
    pc.add_argument("--split", required=True)
    pc.add_argument("--manifest", required=True)
    pc.add_argument("--backend", choices=["real", "mock"], default="real")
    pc.add_argument("--model-dir", required=True)
    pc.add_argument("--mmsi-parquet", required=True)
    pc.add_argument("--sat-test-parquet", required=True)
    pc.add_argument("--sat-val-parquet", required=True)
    pc.add_argument("--treebench-tsv", required=True)
    pc.add_argument("--out-dir", required=True)
    pc.add_argument("--max-scenes", type=int, default=0)

    ps = sub.add_parser("solve-cpu")
    ps.add_argument("--split", required=True)
    ps.add_argument("--manifest", required=True)
    ps.add_argument("--donor-manifest", required=True)
    ps.add_argument("--vggt-dir", required=True)
    ps.add_argument("--pi3-dir", required=True)
    ps.add_argument("--cross-audit", required=True)
    ps.add_argument("--frozen-config", required=True)
    ps.add_argument("--compile-ground", required=True)
    ps.add_argument("--native-fallback", default="")
    ps.add_argument("--step0-records", default="")
    ps.add_argument("--out-dir", required=True)
    ps.add_argument("--max-scenes", type=int, default=0)

    pv = sub.add_parser("vlm-controls")
    pv.add_argument("--split", required=True)
    pv.add_argument("--manifest", required=True)
    pv.add_argument("--same-evidence-reqs", required=True)
    pv.add_argument("--backend", choices=["real", "mock"], default="real")
    pv.add_argument("--model-dir", required=True)
    pv.add_argument("--mmsi-parquet", required=True)
    pv.add_argument("--sat-test-parquet", required=True)
    pv.add_argument("--sat-val-parquet", required=True)
    pv.add_argument("--treebench-tsv", required=True)
    pv.add_argument("--out-dir", required=True)
    pv.add_argument("--max-scenes", type=int, default=0)

    pg = sub.add_parser("score")
    pg.add_argument("--split", required=True)
    pg.add_argument("--manifest", required=True)
    pg.add_argument("--gold-private", required=True)
    pg.add_argument("--frozen-config", required=True)
    pg.add_argument("--cross-audit", required=True)
    pg.add_argument("--arms-cpu", required=True)
    pg.add_argument("--arms-vlm-controls", required=True)
    pg.add_argument("--step0-records", default="")
    pg.add_argument("--step0-vggt-summary", default="")
    pg.add_argument("--out-dir", required=True)
    pg.add_argument("--max-scenes", type=int, default=0)

    args = p.parse_args()
    if args.cmd == "compile-ground":
        cmd_compile_ground(args)
    elif args.cmd == "solve-cpu":
        cmd_solve_cpu(args)
    elif args.cmd == "vlm-controls":
        cmd_vlm_controls(args)
    else:
        cmd_score(args)


if __name__ == "__main__":
    main()
