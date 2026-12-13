"""Public manifests, matched donor placebos, bird's-eye rendering, and prefix cache keys."""

import hashlib
import json
import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple
from PIL import Image, ImageDraw


PUBLIC_STRUCTURAL_KEYS = ("primitive_type", "n_frames", "n_entities", "missing_template", "canvas_size")


def build_public_inference_input(
    item: Dict[str, Any],
    seed: int,
) -> Dict[str, Any]:
    """Strictly strip gold answers, explanations, and GT boxes before generating inference inputs."""
    qid = str(item["question_id"])
    opts = list(item["options"])
    h = int(hashlib.sha256(f"opt:{seed}:{qid}".encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(h)
    perm = list(range(len(opts)))
    rng.shuffle(perm)
    shuffled_opts = [opts[i] for i in perm]
    inv_perm = [0] * len(perm)
    for new_i, old_i in enumerate(perm):
        inv_perm[old_i] = new_i

    return {
        "scene_id": str(item["scene_id"]),
        "question_id": qid,
        "frame_hashes": list(item["frame_hashes"]),
        "question": str(item["question"]),
        "options_shuffled": shuffled_opts,
        "perm_new_to_old": perm,
        "perm_old_to_new": inv_perm,
        "primitive_type": str(item["primitive_type"]),
        "n_frames": int(item["n_frames"]),
        "n_entities": int(item.get("n_entities", 2)),
        "missing_template": str(item.get("missing_template", "NONE")),
        "canvas_size": list(item.get("canvas_size", [336, 336])),
    }


def match_donor_payload(
    target_public: Dict[str, Any],
    donor_pool: Sequence[Dict[str, Any]],
    seed: int,
) -> Dict[str, Any]:
    """Draw a complete, internally consistent 3D placebo payload from a fixed donor pool.
    Match donors using public structural keys and a different scene ID.
    """
    target_scene = str(target_public["scene_id"])
    target_qid = str(target_public["question_id"])
    target_sig = tuple(target_public.get(k) for k in PUBLIC_STRUCTURAL_KEYS)

    eligible = [
        d for d in donor_pool
        if str(d["scene_id"]) != target_scene
        and tuple(d.get(k) for k in PUBLIC_STRUCTURAL_KEYS) == target_sig
    ]
    if not eligible:
        return {"status": "NO_ELIGIBLE_DONOR", "donor_id": None, "payload": None}

    eligible_sorted = sorted(eligible, key=lambda x: (str(x["scene_id"]), str(x["question_id"])))
    h = int(hashlib.sha256(f"donor:{seed}:{target_qid}".encode("utf-8")).hexdigest()[:8], 16)
    chosen = eligible_sorted[h % len(eligible_sorted)]
    return {
        "status": "OK",
        "donor_id": str(chosen["question_id"]),
        "donor_scene_id": str(chosen["scene_id"]),
        "payload": chosen["payload"],
    }


def visual_prefix_cache_key(
    visual_token_hashes: Sequence[str],
    prompt_prefix_text: str,
) -> Tuple[str, int]:
    """Computes cache key & reusable prefix boundary; changing the first visual token changes both."""
    v_joined = "|".join(visual_token_hashes)
    key = hashlib.sha256(f"{v_joined}::{prompt_prefix_text}".encode("utf-8")).hexdigest()
    return key, len(visual_token_hashes)


def reusable_prefix_length(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Exact longest common prefix length of visual/text token IDs."""
    k = 0
    for a, b in zip(seq_a, seq_b):
        if a != b:
            break
        k += 1
    return k


def render_bev_diagram(
    cameras_xz: Sequence[Tuple[float, float, float, str]],
    entities_xz: Sequence[Tuple[float, float, str]],
    size: Tuple[int, int] = (336, 336),
    title: str = "Top-Down 3D Frame (XZ)",
) -> Image.Image:
    """Deterministic high-contrast bird's-eye polar/XZ diagram aligned to exact patch size (336x336).
    cameras_xz: list of (x, z, yaw_rad, label)
    entities_xz: list of (x, z, label)
    """
    w, h = size
    im = Image.new("RGB", (w, h), color=(248, 250, 252))
    draw = ImageDraw.Draw(im)

    pts = [(x, z) for x, z, _, _ in cameras_xz] + [(x, z) for x, z, _ in entities_xz]
    if not pts:
        draw.text((12, 12), f"{title} [NO POINTS]", fill=(30, 30, 30))
        return im

    xs = [p[0] for p in pts] + [0.0]
    zs = [p[1] for p in pts] + [0.0]
    span = max(1e-3, max(max(xs) - min(xs), max(zs) - min(zs))) * 1.35
    cx_w = 0.5 * (max(xs) + min(xs))
    cz_w = 0.5 * (max(zs) + min(zs))

    margin = 44
    scale = (min(w, h) - 2 * margin) / span

    def to_px(x: float, z: float) -> Tuple[int, int]:
        px = int(round(w * 0.5 + (x - cx_w) * scale))
        py = int(round(h * 0.5 - (z - cz_w) * scale))  # +z = forward/up on diagram
        return max(8, min(w - 8, px)), max(24, min(h - 8, py))

    # Draw subtle coordinate axes & concentric rings around origin
    ox, oy = to_px(0.0, 0.0)
    draw.line([(margin, oy), (w - margin, oy)], fill=(203, 213, 225), width=1)
    draw.line([(ox, margin), (ox, h - margin)], fill=(203, 213, 225), width=1)
    for r_frac in (0.25, 0.5, 0.75):
        r_px = int(round(r_frac * (min(w, h) * 0.5 - margin)))
        draw.ellipse([ox - r_px, oy - r_px, ox + r_px, oy + r_px], outline=(226, 232, 240), width=1)

    # Draw camera trajectory & frustum arrows (blue)
    prev_cam = None
    for x, z, yaw, lbl in cameras_xz:
        px, py = to_px(x, z)
        if prev_cam is not None:
            draw.line([prev_cam, (px, py)], fill=(59, 130, 246), width=3)
        prev_cam = (px, py)
        ax = int(round(px + 22 * math.sin(yaw)))
        ay = int(round(py - 22 * math.cos(yaw)))
        draw.line([(px, py), (ax, ay)], fill=(29, 78, 216), width=3)
        draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=(37, 99, 235), outline=(15, 23, 42))
        draw.text((px + 8, py - 10), lbl, fill=(30, 58, 138))

    # Draw entities (red/orange)
    for x, z, lbl in entities_xz:
        px, py = to_px(x, z)
        draw.rectangle([px - 6, py - 6, px + 6, py + 6], fill=(220, 38, 38), outline=(15, 23, 42))
        draw.text((px + 8, py + 2), lbl, fill=(153, 27, 27))

    draw.text((10, 6), title, fill=(15, 23, 42))
    draw.text((w - 58, 6), "+FWD ^", fill=(71, 85, 105))
    return im
