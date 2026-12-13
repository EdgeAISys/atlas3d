"""Compile and evaluate single-view 3DSRBench spatial queries.

Compile public questions into typed operators and lift grounded boxes from
pixel-center samples using camera-frame medians. Estimate gravity from
horizontal support or corroborating vertical walls and interpret crop
headings in the horizontal basis of the object viewing ray.

Report CircularEval and FlipEval results with paired cluster sign-flip tests
and cluster bootstrap confidence intervals.
"""

from collections import defaultdict
import hashlib
import json
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import binom

from atlas3d_v2.stats_v2 import exact_mcnemar, fixed_quota_e_stop

PUBLIC_FIELDS_3DSR = (
    "question_id",
    "base_qid",
    "scene_id",
    "n_frames",
    "frame_hashes",
    "image_paths",
    "orig_wh",
    "question",
    "options_shuffled",
)

OPTION_LETTERS_9 = ("A", "B", "C", "D", "E", "F", "G", "H", "I")

HEADING_CHOICES = [
    ("TOWARD_CAMERA", "facing directly toward the camera (toward the viewer)"),
    ("AWAY_FROM_CAMERA", "facing directly away from the camera (into the background)"),
    ("IMAGE_LEFT", "facing toward the left side of the image"),
    ("IMAGE_RIGHT", "facing toward the right side of the image"),
    ("FRONT_LEFT", "facing diagonally toward the camera and to the image left"),
    ("FRONT_RIGHT", "facing diagonally toward the camera and to the image right"),
    ("BACK_LEFT", "facing diagonally away from the camera and to the image left"),
    ("BACK_RIGHT", "facing diagonally away from the camera and to the image right"),
    ("INDETERMINATE", "unclear, symmetric object without a distinct front, or cannot be determined"),
]

HEADING_CODES = tuple(code for code, _ in HEADING_CHOICES)

THREEDSR_MACRO_MAPPING = {
    "height": ["height_higher"],
    "location": ["location_above", "location_closer_to_camera", "location_next_to"],
    "orientation": ["orientation_in_front_of", "orientation_on_the_left", "orientation_viewpoint"],
    "multi_object": [
        "multi_object_closer_to",
        "multi_object_facing",
        "multi_object_viewpoint_towards_object",
        "multi_object_parallel",
        "multi_object_same_direction",
    ],
}
THREEDSR_TYPES = ("height", "location", "orientation", "multi_object")
THREEDSR_SUBTYPES = tuple(sub for t in THREEDSR_TYPES for sub in THREEDSR_MACRO_MAPPING[t])

REGIME1_OPS = {"ALTITUDE_CMP", "CAM_DIST", "OBJ_DIST", "VERTICAL_ABOVE", "NEXT_TO"}
REGIME2_OPS = {
    "ORIENT_TO_CAM",
    "ORIENT_TO_OBJ",
    "OBJ_CENTRIC_FB",
    "OBJ_CENTRIC_LR",
    "MULTI_ORIENT_FACING",
    "PAIR_PARALLEL_PERP",
    "PAIR_SAME_DIR",
}


def strip_3dsr_public_whitelist(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Keep public question fields and validate their types before compilation."""
    q = rec.get("question")
    opts = rec.get("options_shuffled")
    if not isinstance(q, str) or not isinstance(opts, list) or not all(isinstance(x, str) for x in opts):
        raise ValueError("Invalid 3DSRBench public record: 'question' must be str and 'options_shuffled' list[str]")
    out = {k: rec[k] for k in PUBLIC_FIELDS_3DSR if k in rec}
    out["question"] = str(q)
    out["options_shuffled"] = [str(x) for x in opts]
    return out


def clean_entity_phrase(text: str) -> str:
    """Normalize extracted English noun phrase without altering internal modifiers."""
    s = (text or "").replace("\u2019", "'").replace("\u2018", "'")
    s = re.sub(r"\s+", " ", s.strip())
    s = re.sub(r"^(?:the\s+)+", "", s, flags=re.IGNORECASE).strip()
    return s


def canonical_entity_key(text: str) -> str:
    return re.sub(r"\s+", " ", clean_entity_phrase(text).lower())


def _split_quote_aware_and(text: str) -> Optional[Tuple[str, str]]:
    """Split 'entA and entB' cleanly without breaking inside quotes or compound adjectives like 'black and white dog'."""
    s = (text or "").strip()
    in_q = False
    cand_indices: List[Tuple[int, int]] = []  # (start_of_' and ', end_of_' and ')
    i = 0
    while i < len(s):
        ch = s[i]
        if ch in ('"', "'"):
            in_q = not in_q
            i += 1
            continue
        if not in_q and s[i : i + 5].lower() == " and ":
            cand_indices.append((i, i + 5))
            i += 5
            continue
        i += 1
    if not cand_indices:
        return None
    if len(cand_indices) == 1:
        a, b = cand_indices[0]
        return clean_entity_phrase(s[:a]), clean_entity_phrase(s[b:])
    # Multiple 'and': prefer split immediately before an article ('the '/'a '/'an ')
    art_splits = [
        (a, b) for (a, b) in cand_indices if re.match(r"^(?:the|a|an)\s+", s[b:], flags=re.IGNORECASE)
    ]
    if len(art_splits) == 1:
        a, b = art_splits[0]
        return clean_entity_phrase(s[:a]), clean_entity_phrase(s[b:])
    # Reject an ambiguous split when multiple conjunctions remain.
    return None


def _match_two_options_tail(tail: str, opts: Sequence[str]) -> Optional[str]:
    """Extract reference anchor before ', <optA> or <optB>?' strictly matching normalized public options."""
    if len(opts) != 2:
        return None
    t_clean = tail.strip().rstrip("?").strip()
    o0, o1 = clean_entity_phrase(opts[0]), clean_entity_phrase(opts[1])
    for a, b in ((o0, o1), (o1, o0)):
        if not a or not b:
            continue
        pat = rf"^(?P<head>.+?),\s*(?:the\s+)*{re.escape(a)}\s+or\s+(?:the\s+)*{re.escape(b)}$"
        m = re.match(pat, t_clean, flags=re.IGNORECASE)
        if m:
            return clean_entity_phrase(m.group("head"))
    return None


def _normalize_question_text(q_raw: str) -> str:
    q = (q_raw or "").replace("\u2019", "'").replace("\u2018", "'").strip()
    q = re.sub(r"^Consider the real-world 3D locations(?: and orientations)? of the objects\.\s*", "", q, flags=re.IGNORECASE)
    q = re.sub(r"^Consider the real-world 3D orientations of the objects\.\s*", "", q, flags=re.IGNORECASE)
    q = re.sub(r"^Consider the real-world 3D location of the objects\.\s*", "", q, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", q).strip()


def compile_3dsr_l1(pub: Dict[str, Any]) -> Dict[str, Any]:
    """Compile an L1 program from the public question and shuffled options."""
    q = _normalize_question_text(pub.get("question", ""))
    opts = [str(x).strip() for x in pub.get("options_shuffled", []) if isinstance(x, str) and str(x).strip()]

    # 1. height_higher
    m = re.match(r"^Which object has a (higher|lower) location\??$", q, flags=re.IGNORECASE)
    if m and len(opts) == 2:
        return {
            "op": "ALTITUDE_CMP",
            "regime": 1,
            "polarity": m.group(1).upper(),
            "entities": [clean_entity_phrase(o) for o in opts],
            "heading_entities": [],
            "anchor": None,
            "target": None,
        }

    # 2. location_closer_to_camera
    m = re.match(r"^Which object is (closer to|further away from|farther away from|farther from|further from) the camera\??$", q, flags=re.IGNORECASE)
    if m and len(opts) == 2:
        pol = "CLOSER" if m.group(1).lower().startswith("closer") else "FARTHER"
        return {
            "op": "CAM_DIST",
            "regime": 1,
            "polarity": pol,
            "entities": [clean_entity_phrase(o) for o in opts],
            "heading_entities": [],
            "anchor": None,
            "target": None,
        }

    # 3. location_above (ABOVE / UNDERNEATH)
    m = re.match(r"^Is\s+(.+?)\s+directly\s+(above|on top of|underneath|below|beneath)\s+(.+?)\??$", q, flags=re.IGNORECASE)
    if m and len(opts) == 2:
        rel = m.group(2).lower()
        pol = "ABOVE" if rel in ("above", "on top of") else "UNDERNEATH"
        a = clean_entity_phrase(m.group(1))
        b = clean_entity_phrase(m.group(3))
        return {
            "op": "VERTICAL_ABOVE",
            "regime": 1,
            "polarity": pol,
            "entities": [a, b],
            "heading_entities": [],
            "anchor": a,
            "target": b,
        }

    # 4. location_next_to (quote-aware split)
    m = re.match(r"^Are\s+(.+?)\s+next to each other or far away from each other\??$", q, flags=re.IGNORECASE)
    if m and len(opts) == 2:
        pair = _split_quote_aware_and(m.group(1))
        if pair is not None:
            return {
                "op": "NEXT_TO",
                "regime": 1,
                "polarity": "NEXT_TO",
                "entities": [pair[0], pair[1]],
                "heading_entities": [],
                "anchor": pair[0],
                "target": pair[1],
            }

    # 5. multi_object_closer_to
    m = re.match(r"^Which is (closer to|further from|farther from|further away from|farther away from)\s+(.+)$", q, flags=re.IGNORECASE)
    if m and len(opts) == 2:
        pol = "CLOSER" if m.group(1).lower().startswith("closer") else "FARTHER"
        ref_obj = _match_two_options_tail(m.group(2), opts)
        if ref_obj:
            cand0, cand1 = clean_entity_phrase(opts[0]), clean_entity_phrase(opts[1])
            return {
                "op": "OBJ_DIST",
                "regime": 1,
                "polarity": pol,
                "entities": [ref_obj, cand0, cand1],
                "heading_entities": [],
                "anchor": ref_obj,
                "target": [cand0, cand1],
            }

    # 6. multi_object_facing (both 'Which object is X facing towards, ...' and published 'Is X facing towards A or B?')
    m = re.match(r"^Which object is\s+(.+?)\s+facing towards,\s*(.+)$", q, flags=re.IGNORECASE)
    if m and len(opts) == 2:
        anc = clean_entity_phrase(m.group(1))
        cand0, cand1 = clean_entity_phrase(opts[0]), clean_entity_phrase(opts[1])
        return {
            "op": "MULTI_ORIENT_FACING",
            "regime": 2,
            "polarity": "FACING",
            "entities": [anc, cand0, cand1],
            "heading_entities": [anc],
            "anchor": anc,
            "target": [cand0, cand1],
        }
    m = re.match(r"^Is\s+(.+?)\s+facing towards\s+(.+?)\??$", q, flags=re.IGNORECASE)
    if m and len(opts) == 2:
        anc = clean_entity_phrase(m.group(1))
        cand0, cand1 = clean_entity_phrase(opts[0]), clean_entity_phrase(opts[1])
        tail_ok = re.match(
            rf"^(?:the\s+)*(?:{re.escape(cand0)}|{re.escape(cand1)})\s+or\s+(?:the\s+)*(?:{re.escape(cand0)}|{re.escape(cand1)})$",
            clean_entity_phrase(m.group(2)),
            flags=re.IGNORECASE,
        )
        if tail_ok:
            return {
                "op": "MULTI_ORIENT_FACING",
                "regime": 2,
                "polarity": "FACING",
                "entities": [anc, cand0, cand1],
                "heading_entities": [anc],
                "anchor": anc,
                "target": [cand0, cand1],
            }

    # 7. multi_object_parallel (handles A and B + plural 'the couches')
    m = re.match(
        r"^What is the relationship between the orientations of\s+(.+?),\s*parallel\s+(?:of|or)\s+perpendicular to each other\??$",
        q,
        flags=re.IGNORECASE,
    )
    if m and len(opts) == 2:
        pair = _split_quote_aware_and(m.group(1))
        if pair is not None:
            return {
                "op": "PAIR_PARALLEL_PERP",
                "regime": 2,
                "polarity": "PARALLEL_PERP",
                "entities": [pair[0], pair[1]],
                "heading_entities": [pair[0], pair[1]],
                "anchor": pair[0],
                "target": pair[1],
            }
        # Plural phrasing e.g. 'the couches' (multiple instances of same category -> solver requires >=2 boxes or abstains)
        return {
            "op": "PAIR_PARALLEL_PERP",
            "regime": 2,
            "polarity": "PARALLEL_PERP_PLURAL",
            "entities": [clean_entity_phrase(m.group(1))],
            "heading_entities": [clean_entity_phrase(m.group(1))],
            "anchor": clean_entity_phrase(m.group(1)),
            "target": None,
        }

    # 8. multi_object_same_direction (handles A and B + plural 'the couches')
    m = re.match(
        r"^Are\s+(.+?)\s+facing same or similar directions,\s*or very different directions\??$",
        q,
        flags=re.IGNORECASE,
    )
    if m and len(opts) == 2:
        pair = _split_quote_aware_and(m.group(1))
        if pair is not None:
            return {
                "op": "PAIR_SAME_DIR",
                "regime": 2,
                "polarity": "SAME_DIR",
                "entities": [pair[0], pair[1]],
                "heading_entities": [pair[0], pair[1]],
                "anchor": pair[0],
                "target": pair[1],
            }
        return {
            "op": "PAIR_SAME_DIR",
            "regime": 2,
            "polarity": "SAME_DIR_PLURAL",
            "entities": [clean_entity_phrase(m.group(1))],
            "heading_entities": [clean_entity_phrase(m.group(1))],
            "anchor": clean_entity_phrase(m.group(1)),
            "target": None,
        }

    # 9. Match orientation_viewpoint before multi_object_viewpoint_towards_object.
    m = re.match(r"^Which side of\s+(.+?)\s+is facing the camera\??$", q, flags=re.IGNORECASE)
    if m and len(opts) == 4:
        anc = clean_entity_phrase(m.group(1))
        return {
            "op": "ORIENT_TO_CAM",
            "regime": 2,
            "polarity": "SIDE_TO_CAM",
            "entities": [anc],
            "heading_entities": [anc],
            "anchor": anc,
            "target": None,
        }

    # 10. multi_object_viewpoint_towards_object
    m = re.match(r"^Which side of\s+(.+?)\s+is facing\s+(.+?)\??$", q, flags=re.IGNORECASE)
    if m and len(opts) == 4:
        anc = clean_entity_phrase(m.group(1))
        tgt = clean_entity_phrase(m.group(2))
        return {
            "op": "ORIENT_TO_OBJ",
            "regime": 2,
            "polarity": "SIDE_TO_OBJ",
            "entities": [anc, tgt],
            "heading_entities": [anc],
            "anchor": anc,
            "target": tgt,
        }

    # 11. orientation_in_front_of (standing at an object's position or location)
    m = re.match(
        r"^If I stand at\s+(?:the location of\s+)?(.+?)(?:'s|')?\s*(?:position\s+)?facing where it is facing,\s*is\s+(.+?)\s+in front of(?: me)? or behind(?: me)?\??$",
        q,
        flags=re.IGNORECASE,
    )
    if m and len(opts) == 2:
        anc = clean_entity_phrase(m.group(1))
        tgt = clean_entity_phrase(m.group(2))
        return {
            "op": "OBJ_CENTRIC_FB",
            "regime": 2,
            "polarity": "FB",
            "entities": [anc, tgt],
            "heading_entities": [anc],
            "anchor": anc,
            "target": tgt,
        }

    # 12. orientation_on_the_left (left or right from an object's location)
    m = re.match(
        r"^If I stand at\s+(?:the location of\s+)?(.+?)(?:'s|')?\s*(?:position\s+)?facing where it is facing,\s*is\s+(.+?)\s+on the left or right(?: side)? of me\??$",
        q,
        flags=re.IGNORECASE,
    )
    if m and len(opts) == 2:
        anc = clean_entity_phrase(m.group(1))
        tgt = clean_entity_phrase(m.group(2))
        return {
            "op": "OBJ_CENTRIC_LR",
            "regime": 2,
            "polarity": "LR",
            "entities": [anc, tgt],
            "heading_entities": [anc],
            "anchor": anc,
            "target": tgt,
        }

    return {
        "op": "UNK",
        "regime": 0,
        "polarity": "NONE",
        "entities": [],
        "heading_entities": [],
        "anchor": None,
        "target": None,
    }


def validate_l1_3dsr_program(prog: Dict[str, Any]) -> bool:
    if not isinstance(prog, dict):
        return False
    op = prog.get("op")
    if op == "UNK":
        return True
    if op not in REGIME1_OPS and op not in REGIME2_OPS:
        return False
    ents = prog.get("entities")
    if not isinstance(ents, list) or not all(isinstance(x, str) and x.strip() for x in ents):
        return False
    return True


def atomic_3dsr_req_key(
    frame_hash: str,
    phrase: str,
    family: str,
    kind: str = "box",
    prompt_ver: str = "",
    model_tag: str = "",
    extra_tag: str = "",
) -> str:
    payload = f"{kind}|{family}|{prompt_ver}|{model_tag}|{extra_tag}|{frame_hash}|{canonical_entity_key(phrase)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:28]


def _normalize(v: np.ndarray, eps: float = 1e-9) -> Optional[np.ndarray]:
    a = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if not math.isfinite(n) or n < eps:
        return None
    return a / n


def estimate_monocular_gravity_up(
    local_pts_hw3: np.ndarray,
    conf_hw: np.ndarray,
    Q_c2w: np.ndarray,
    C_w: np.ndarray,
    stride: int = 2,
) -> Dict[str, Any]:
    """Deterministic single-view (M=1) RANSAC gravity up estimation.

    Validates all 5 stencil points (center + 4 finite-diff neighbors), separates horizontal
    support planes (within 55 deg of camera-up; ceilings signed upward) from vertical walls,
    and reject calibration unless there is horizontal support or at least two
    corroborating noncollinear vertical wall normals. Check inliers and score
    gain after IRLS refinement.
    """
    Q = np.asarray(Q_c2w, dtype=np.float64)
    C = np.asarray(C_w, dtype=np.float64)
    lp = np.asarray(local_pts_hw3, dtype=np.float64)
    cf = np.asarray(conf_hw, dtype=np.float64)
    u_cam = _normalize(Q @ np.array([0.0, -1.0, 0.0], dtype=np.float64))
    if u_cam is None:
        u_cam = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    H, W, _ = lp.shape
    d = int(stride)
    if H < 2 * d + 4 or W < 2 * d + 4:
        return {"u_w": u_cam, "u_cam": u_cam, "status": "FALLBACK_SMALL_GRID", "angle_deg": 0.0, "h_inliers": 0, "v_inliers": 0}

    pts_w = np.einsum("ij,hwj->hwi", Q, lp) + C.reshape(1, 1, 3)

    # Require valid samples at the center and all four stencil neighbors.
    pt_ok = np.all(np.isfinite(lp), axis=-1) & (lp[..., 2] > 0.05) & np.all(np.isfinite(pts_w), axis=-1) & np.isfinite(cf) & (cf > 0.0)
    if int(pt_ok.sum()) < 60:
        return {"u_w": u_cam, "u_cam": u_cam, "status": "FALLBACK_LOW_VALID", "angle_deg": 0.0, "h_inliers": 0, "v_inliers": 0}
    q25 = float(np.percentile(cf[pt_ok], 25))
    pt_ok = pt_ok & (cf >= max(1e-6, q25))

    s_c = pt_ok[d:-d, d:-d]
    s_r = pt_ok[d:-d, 2 * d :]
    s_l = pt_ok[d:-d, : -2 * d]
    s_d = pt_ok[2 * d :, d:-d]
    s_u = pt_ok[: -2 * d, d:-d]
    stencil_ok = s_c & s_r & s_l & s_d & s_u

    p_c = pts_w[d:-d, d:-d]
    cf_c = cf[d:-d, d:-d]
    dx = pts_w[d:-d, 2 * d :] - pts_w[d:-d, : -2 * d]
    dy = pts_w[2 * d :, d:-d] - pts_w[: -2 * d, d:-d]
    n_raw = np.cross(dx, dy)
    n_norm = np.linalg.norm(n_raw, axis=-1)

    valid = stencil_ok & np.all(np.isfinite(n_raw), axis=-1) & (n_norm > 1e-8)
    if int(valid.sum()) < 40:
        return {"u_w": u_cam, "u_cam": u_cam, "status": "FALLBACK_LOW_VALID", "angle_deg": 0.0, "h_inliers": 0, "v_inliers": 0}

    normals = n_raw[valid] / n_norm[valid, None]
    to_cam = C.reshape(1, 3) - p_c[valid]
    flip_cam = np.sum(normals * to_cam, axis=-1) < 0.0
    normals[flip_cam] *= -1.0
    weights = np.clip(cf_c[valid], 1e-3, 100.0)

    # Floors and ceilings with opposite signed normals define the same vertical axis.
    dot_ucam = normals @ u_cam
    cos55 = math.cos(math.radians(55.0))
    sin35 = math.sin(math.radians(35.0))

    h_mask = np.abs(dot_ucam) > cos55
    v_mask = np.abs(dot_ucam) < sin35

    h_normals = normals[h_mask].copy()
    h_flip = (h_normals @ u_cam) < 0.0
    h_normals[h_flip] *= -1.0  # Canonicalize horizontal plane axis toward +u_cam
    h_w = weights[h_mask]

    v_normals = normals[v_mask]
    v_w = weights[v_mask]

    cands: List[np.ndarray] = [u_cam]
    if len(h_normals) > 0:
        h_mean = _normalize(np.sum(h_normals * h_w[:, None], axis=0))
        if h_mean is not None and float(h_mean @ u_cam) > cos55:
            cands.append(h_mean)
        step_h = max(1, len(h_normals) // 72)
        for cand in h_normals[::step_h][:72]:
            cands.append(cand)

    # Check if walls span >=2 non-collinear azimuths
    wall_pairs: List[np.ndarray] = []
    if len(v_normals) >= 30:
        step_v = max(1, len(v_normals) // 18)
        v_sub = v_normals[::step_v][:18]
        for i in range(len(v_sub)):
            for j in range(i + 1, len(v_sub)):
                if abs(float(v_sub[i] @ v_sub[j])) < 0.72:
                    cr = _normalize(np.cross(v_sub[i], v_sub[j]))
                    if cr is not None:
                        if float(cr @ u_cam) < 0.0:
                            cr = -cr
                        if float(cr @ u_cam) > cos55:
                            wall_pairs.append(cr)
                            cands.append(cr)

    if len(h_normals) < 35 and (len(v_normals) < 60 or not wall_pairs):
        return {"u_w": u_cam, "u_cam": u_cam, "status": "FALLBACK_NO_PLANES", "angle_deg": 0.0, "h_inliers": int(len(h_normals)), "v_inliers": int(len(v_normals))}

    C_mat = np.stack(cands, axis=0)
    cos10 = math.cos(math.radians(10.0))
    cos5 = math.cos(math.radians(5.0))
    cos8 = math.cos(math.radians(8.0))
    sin8 = math.sin(math.radians(8.0))

    def _score_axis(u_vec: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        hm = (h_normals @ u_vec) > cos10 if len(h_normals) > 0 else np.zeros(0, dtype=bool)
        hm5 = (h_normals @ u_vec) > cos5 if len(h_normals) > 0 else np.zeros(0, dtype=bool)
        vm = np.abs(v_normals @ u_vec) < sin8 if len(v_normals) > 0 else np.zeros(0, dtype=bool)
        sc = float(h_w[hm].sum() + 0.5 * h_w[hm5].sum() + 0.30 * v_w[vm].sum())
        return sc, hm, vm

    scores = np.zeros(len(C_mat), dtype=np.float64)
    if len(h_normals) > 0:
        hd = C_mat @ h_normals.T
        scores += (hd > cos10) @ h_w
        scores += 0.5 * ((hd > cos5) @ h_w)
    if len(v_normals) > 0:
        vd = np.abs(C_mat @ v_normals.T)
        scores += 0.30 * ((vd < sin8) @ v_w)

    best_idx = int(np.argmax(scores))
    u_best = C_mat[best_idx]
    _, h_mask_b, v_mask_b = _score_axis(u_best)
    h_inliers_pre = int(h_mask_b.sum())
    v_inliers_pre = int(v_mask_b.sum())

    if h_inliers_pre >= 35:
        tight = (h_normals @ u_best) > cos8
        if int(tight.sum()) < 25:
            tight = h_mask_b
        u_ref = _normalize(np.sum(h_normals[tight] * h_w[tight, None], axis=0))
        if u_ref is not None and float(u_ref @ u_cam) > cos55:
            u_best = u_ref
    elif v_inliers_pre >= 60 and wall_pairs:
        vw_in = v_normals[v_mask_b]
        # Check that wall inliers span at least two distinct normal directions.
        _, svals, vt = np.linalg.svd(vw_in * np.sqrt(v_w[v_mask_b, None]), full_matrices=False)
        if len(svals) < 2 or svals[1] < 0.28 * svals[0]:
            return {"u_w": u_cam, "u_cam": u_cam, "status": "FALLBACK_SINGLE_WALL", "angle_deg": 0.0, "h_inliers": h_inliers_pre, "v_inliers": v_inliers_pre}
        u_ref = _normalize(vt[-1])
        if u_ref is None:
            return {"u_w": u_cam, "u_cam": u_cam, "status": "FALLBACK_WALL_SVD", "angle_deg": 0.0, "h_inliers": h_inliers_pre, "v_inliers": v_inliers_pre}
        if float(u_ref @ u_cam) < 0.0:
            u_ref = -u_ref
        if float(u_ref @ u_cam) <= cos55:
            return {"u_w": u_cam, "u_cam": u_cam, "status": "FALLBACK_TILT_LIMIT", "angle_deg": 0.0, "h_inliers": h_inliers_pre, "v_inliers": v_inliers_pre}
        u_best = u_ref
    else:
        return {"u_w": u_cam, "u_cam": u_cam, "status": "FALLBACK_INSUFFICIENT_INLIERS", "angle_deg": 0.0, "h_inliers": h_inliers_pre, "v_inliers": v_inliers_pre}

    # Check inlier support and score gain over camera up for the refined axis.
    ref_score, ref_hm, ref_vm = _score_axis(u_best)
    raw_score, _, _ = _score_axis(u_cam)
    h_inliers = int(ref_hm.sum())
    v_inliers = int(ref_vm.sum())
    if h_inliers < 35:
        if v_inliers < 60 or len(v_normals) == 0:
            return {"u_w": u_cam, "u_cam": u_cam, "status": "FALLBACK_REFINED_INLIERS", "angle_deg": 0.0, "h_inliers": h_inliers, "v_inliers": v_inliers}
        _, svals_r, _ = np.linalg.svd(v_normals[ref_vm] * np.sqrt(v_w[ref_vm, None]), full_matrices=False)
        if len(svals_r) < 2 or svals_r[1] < 0.28 * svals_r[0]:
            return {"u_w": u_cam, "u_cam": u_cam, "status": "FALLBACK_SINGLE_WALL", "angle_deg": 0.0, "h_inliers": h_inliers, "v_inliers": v_inliers}

    ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(u_best @ u_cam)))))
    if ang_deg > 2.5 and ref_score < 1.03 * raw_score:
        return {"u_w": u_cam, "u_cam": u_cam, "status": "FALLBACK_WEAK_GAIN", "angle_deg": 0.0, "h_inliers": h_inliers, "v_inliers": v_inliers}

    return {
        "u_w": u_best,
        "u_cam": u_cam,
        "status": "PLANE_CALIBRATED",
        "angle_deg": float(ang_deg),
        "h_inliers": h_inliers,
        "v_inliers": v_inliers,
    }


def lift_single_view_box(
    geom: Dict[str, Any],
    px_box: Sequence[float],
    u_w: np.ndarray,
) -> Dict[str, Any]:
    """Lift an original-image box [x1, y1, x2, y2] using valid samples inside its transformed edges.

    Select cached 128x128 samples within the transformed bounds, including the
    endpoints. Compute the median in camera coordinates and lift it to the
    world frame with Q_c2w @ p_cam + C_w.
    """
    Q = np.asarray(geom["Q_c2w"][0], dtype=np.float64)
    C = np.asarray(geom["C_w"][0], dtype=np.float64)
    A = np.asarray(geom["A_preproc"][0], dtype=np.float64)
    lp = np.asarray(geom["local_pts_128"][0], dtype=np.float64)
    cf = np.asarray(geom["conf_128"][0], dtype=np.float64)
    H, W = lp.shape[:2]

    x1, y1, x2, y2 = [float(v) for v in px_box]
    if not (x2 > x1 and y2 > y1):
        return {"status": "INVALID_BOX"}

    # Pixel-center bounds: box edge [x1, x2] encloses pixel centers in [x1 - 0.5, x2 - 0.5]
    p1 = A @ np.array([x1 - 0.5, y1 - 0.5, 1.0], dtype=np.float64)
    p2 = A @ np.array([x2 - 0.5, y2 - 0.5, 1.0], dtype=np.float64)
    mx1, mx2 = min(p1[0] / p1[2], p2[0] / p2[2]), max(p1[0] / p1[2], p2[0] / p2[2])
    my1, my2 = min(p1[1] / p1[2], p2[1] / p2[2]), max(p1[1] / p1[2], p2[1] / p2[2])

    # Reconstruct the sample positions used by downsample_hw on the 518x518 grid.
    xs_518 = np.linspace(0.0, 517.0, W).round()
    ys_518 = np.linspace(0.0, 517.0, H).round()

    ix_all = np.flatnonzero((xs_518 >= mx1) & (xs_518 <= mx2))
    iy_all = np.flatnonzero((ys_518 >= my1) & (ys_518 <= my2))
    if len(ix_all) == 0 or len(iy_all) == 0:
        return {"status": "NO_SAMPLES_IN_BOX"}

    # Inner ~65% core if box covers >=5 grid cells in both axes
    if len(ix_all) >= 5 and len(iy_all) >= 5:
        mx = max(1, int(round(0.175 * len(ix_all))))
        my = max(1, int(round(0.175 * len(iy_all))))
        ix_core = ix_all[mx:-mx] if len(ix_all) > 2 * mx else ix_all
        iy_core = iy_all[my:-my] if len(iy_all) > 2 * my else iy_all
    else:
        ix_core, iy_core = ix_all, iy_all

    def _extract_patch(iy_idx: np.ndarray, ix_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        sub_lp = lp[np.ix_(iy_idx, ix_idx)]
        sub_cf = cf[np.ix_(iy_idx, ix_idx)]
        z = sub_lp[..., 2]
        m = np.all(np.isfinite(sub_lp), axis=-1) & (z > 0.05) & np.isfinite(sub_cf)
        if int(m.sum()) < 4:
            return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)
        pts_c = sub_lp[m]
        cfs = sub_cf[m]
        q25 = float(np.percentile(cfs, 25))
        keep = cfs >= max(1e-6, q25)
        if int(keep.sum()) >= 4:
            pts_c = pts_c[keep]
            cfs = cfs[keep]
        return pts_c, cfs

    pts_c, _ = _extract_patch(iy_core, ix_core)
    if len(pts_c) < 4:
        pts_c, _ = _extract_patch(iy_all, ix_all)
    if len(pts_c) < 4:
        return {"status": "MISSING_3D_POINTS"}

    # Compute the componentwise median before transforming to the world frame.
    p_med_cam = np.median(pts_c, axis=0)
    p_med = Q @ p_med_cam + C
    pts_w = (Q @ pts_c.T).T + C.reshape(1, 3)

    dists_cam = np.linalg.norm(pts_c, axis=-1)
    d_q25, d_q50, d_q75 = [float(x) for x in np.percentile(dists_cam, [25, 50, 75])]
    d_q15, d_q85 = [float(x) for x in np.percentile(dists_cam, [15, 85])]
    bimodal = ((d_q75 - d_q25) / max(d_q50, 0.1) > 0.60) and (d_q85 / max(d_q15, 0.05) > 2.2)

    alts = pts_w @ u_w
    alt_q15, alt_q50, alt_q85 = [float(x) for x in np.percentile(alts, [15, 50, 85])]

    rel = pts_w - p_med.reshape(1, 3)
    rel_perp = rel - np.outer(rel @ u_w, u_w)
    horiz_r85 = float(np.percentile(np.linalg.norm(rel_perp, axis=-1), 85))
    rad_3d = float(np.percentile(np.linalg.norm(rel, axis=-1), 85))

    step = max(1, len(pts_w) // 64)
    pts_sub = pts_w[::step][:64]

    return {
        "status": "OK",
        "p_med": p_med,
        "alt_q15": alt_q15,
        "alt_q50": alt_q50,
        "alt_q85": alt_q85,
        "cam_dist_q25": d_q25,
        "cam_dist_q50": d_q50,
        "cam_dist_q75": d_q75,
        "bimodal": bimodal,
        "horiz_r85": horiz_r85,
        "rad_3d": rad_3d,
        "pts_sub": pts_sub,
    }


def _proj_horiz(v: np.ndarray, u_w: np.ndarray) -> Optional[np.ndarray]:
    vp = np.asarray(v, dtype=np.float64) - float(np.dot(v, u_w)) * np.asarray(u_w, dtype=np.float64)
    return _normalize(vp)


def heading_code_to_world_vec(
    code: str,
    Q_c2w: np.ndarray,
    u_w: np.ndarray,
    p_obj: Optional[np.ndarray] = None,
    C_w: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Decode single-crop 8-way viewer-centric heading in the object's viewing-ray horizontal basis
    (falling back to optical axis Q_c2w @ [0, 0, 1] only when near-nadir).

    This ensures 'TOWARD_CAMERA' aligns strictly with (C_w - p_obj) for ORIENT_TO_CAM even at
    large horizontal FOV offsets, while preserving right-handedness (fwd x up = right).
    """
    c = (code or "").strip().upper()
    if c not in HEADING_CODES or c == "INDETERMINATE":
        return None
    fwd_ray = None
    if p_obj is not None and C_w is not None:
        fwd_ray = _proj_horiz(np.asarray(p_obj, dtype=np.float64) - np.asarray(C_w, dtype=np.float64), u_w)
    if fwd_ray is None:
        Q = np.asarray(Q_c2w, dtype=np.float64)
        fwd_ray = _proj_horiz(Q @ np.array([0.0, 0.0, 1.0], dtype=np.float64), u_w)
    if fwd_ray is None:
        return None
    right_ray = _normalize(np.cross(fwd_ray, u_w))
    if right_ray is None:
        return None

    table = {
        "TOWARD_CAMERA": -fwd_ray,
        "AWAY_FROM_CAMERA": fwd_ray,
        "IMAGE_LEFT": -right_ray,
        "IMAGE_RIGHT": right_ray,
        "FRONT_LEFT": -fwd_ray - right_ray,
        "FRONT_RIGHT": -fwd_ray + right_ray,
        "BACK_LEFT": fwd_ray - right_ray,
        "BACK_RIGHT": fwd_ray + right_ray,
    }
    return _normalize(table[c])


def _match_option_index(opts: Sequence[str], keywords: Sequence[str]) -> Optional[int]:
    for idx, o in enumerate(opts):
        ol = o.strip().lower()
        for kw in keywords:
            if ol == kw or kw in ol:
                return idx
    return None


def _match_entity_option_idx(opts: Sequence[str], ent_a: str, ent_b: str, winner_is_a: bool) -> Optional[int]:
    target_key = canonical_entity_key(ent_a if winner_is_a else ent_b)
    other_key = canonical_entity_key(ent_b if winner_is_a else ent_a)
    if canonical_entity_key(opts[0]) == target_key and canonical_entity_key(opts[1]) != target_key:
        return 0
    if canonical_entity_key(opts[1]) == target_key and canonical_entity_key(opts[0]) != target_key:
        return 1
    if canonical_entity_key(opts[0]) == target_key:
        return 0
    if canonical_entity_key(opts[1]) == target_key:
        return 1
    if target_key in canonical_entity_key(opts[0]) and target_key not in canonical_entity_key(opts[1]):
        return 0
    if target_key in canonical_entity_key(opts[1]) and target_key not in canonical_entity_key(opts[0]):
        return 1
    if other_key == canonical_entity_key(opts[1]):
        return 0
    if other_key == canonical_entity_key(opts[0]):
        return 1
    return None


def _pairwise_surface_q10(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    diff = pts_a[:, None, :] - pts_b[None, :, :]
    dmat = np.linalg.norm(diff, axis=-1).reshape(-1)
    return float(np.percentile(dmat, 10))


def _quadrant_from_dir(v_dir: np.ndarray, n_front: np.ndarray, u_w: np.ndarray, opts: Sequence[str]) -> Tuple[Optional[int], str]:
    right_obj = _normalize(np.cross(n_front, u_w))
    if right_obj is None:
        return None, "DEGENERATE_FRAME"
    fwd_dot = float(np.dot(v_dir, n_front))
    right_dot = float(np.dot(v_dir, right_obj))
    if abs(abs(fwd_dot) - abs(right_dot)) < 0.14:
        return None, "BORDERLINE_45DEG"
    if abs(fwd_dot) >= abs(right_dot):
        side = "front" if fwd_dot > 0.0 else "back"
    else:
        side = "right" if right_dot > 0.0 else "left"
    idx = _match_option_index(opts, [side])
    if idx is None:
        return None, "UNMAPPED_OPTION"
    return idx, f"OK_SIDE_{side.upper()}"


def solve_3dsr_question(
    pub: Dict[str, Any],
    prog: Dict[str, Any],
    geom: Dict[str, Any],
    boxes_by_phrase: Dict[str, List[List[float]]],
    headings_by_phrase: Optional[Dict[str, str]] = None,
    allow_crop_heading: bool = False,
    use_gravity_norm: bool = True,
) -> Dict[str, Any]:
    """Deterministic L3 solver for one 3DSRBench circular question row."""
    if not validate_l1_3dsr_program(prog):
        return {"adopted": False, "pred_idx": None, "status": "INVALID_PROGRAM", "op": "UNK", "gravity_status": "NONE", "gravity_angle_deg": 0.0, "evidence_summary": {}}

    op = str(prog.get("op", "UNK"))
    opts = list(pub.get("options_shuffled", []))
    scene_scale = max(0.05, float(geom.get("scene_scale", 1.0)))
    Q = np.asarray(geom["Q_c2w"][0], dtype=np.float64)
    C = np.asarray(geom["C_w"][0], dtype=np.float64)
    lp = np.asarray(geom["local_pts_128"][0], dtype=np.float64)
    cf = np.asarray(geom["conf_128"][0], dtype=np.float64)

    if use_gravity_norm:
        grav = estimate_monocular_gravity_up(lp, cf, Q, C)
        u_w = grav["u_w"]
        grav_status = grav["status"]
        grav_ang = grav["angle_deg"]
    else:
        u_w = _normalize(Q @ np.array([0.0, -1.0, 0.0], dtype=np.float64))
        if u_w is None:
            u_w = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        grav_status = "DISABLED_CAM_UP"
        grav_ang = 0.0

    def _get_lifted(phrase: str) -> Tuple[Optional[Dict[str, Any]], str]:
        k = canonical_entity_key(phrase)
        bxs = boxes_by_phrase.get(k, [])
        if not bxs:
            return None, "MISSING_BOX"
        if len(bxs) > 1:
            return None, "MULTI_INSTANCE_BOX"
        lf = lift_single_view_box(geom, bxs[0], u_w)
        if lf.get("status") != "OK":
            return None, str(lf.get("status", "LIFT_FAIL"))
        return lf, "OK"

    base_res = {
        "adopted": False,
        "pred_idx": None,
        "op": op,
        "gravity_status": grav_status,
        "gravity_angle_deg": round(float(grav_ang), 2),
        "evidence_summary": {},
    }

    if op == "UNK":
        return {**base_res, "status": "OP_UNK"}

    # Regime I. Heading-free geometric operators.
    if op == "ALTITUDE_CMP":
        ea, eb = prog["entities"][0], prog["entities"][1]
        la, sa = _get_lifted(ea)
        lb, sb = _get_lifted(eb)
        if la is None or lb is None:
            return {**base_res, "status": f"GROUND_FAIL_{sa}_{sb}"}
        d_q50 = la["alt_q50"] - lb["alt_q50"]
        d_q85 = la["alt_q85"] - lb["alt_q85"]
        eps = 0.018 * scene_scale
        if abs(d_q50) < eps or (d_q50 * d_q85 <= 0.0 and abs(d_q50) < 0.06 * scene_scale):
            return {**base_res, "status": "AMBIGUOUS_ALTITUDE"}
        a_higher = d_q50 > 0.0
        a_wins = a_higher if prog["polarity"] == "HIGHER" else (not a_higher)
        idx = _match_entity_option_idx(opts, ea, eb, a_wins)
        if idx is None:
            return {**base_res, "status": "UNMAPPED_OPTION"}
        return {
            **base_res,
            "adopted": True,
            "pred_idx": idx,
            "status": "ADOPTED_OK",
            "evidence_summary": {
                "up_axis": [round(float(x), 5) for x in u_w],
                "gravity_mode": grav_status,
                ea: {"3d_center_world": [round(float(x), 5) for x in la["p_med"]], "alt_along_up": round(float(la["alt_q50"]), 5)},
                eb: {"3d_center_world": [round(float(x), 5) for x in lb["p_med"]], "alt_along_up": round(float(lb["alt_q50"]), 5)},
            },
        }

    if op == "CAM_DIST":
        ea, eb = prog["entities"][0], prog["entities"][1]
        la, sa = _get_lifted(ea)
        lb, sb = _get_lifted(eb)
        if la is None or lb is None:
            return {**base_res, "status": f"GROUND_FAIL_{sa}_{sb}"}
        da, db = la["cam_dist_q50"], lb["cam_dist_q50"]
        if (la["bimodal"] or lb["bimodal"]) and ((la["cam_dist_q25"] - lb["cam_dist_q75"]) * (la["cam_dist_q75"] - lb["cam_dist_q25"]) <= 0):
            if abs(da - db) < 0.12 * max(da, db, scene_scale):
                return {**base_res, "status": "BIMODAL_DEPTH_OVERLAP"}
        if abs(da - db) < 0.025 * max(da, db, scene_scale):
            return {**base_res, "status": "AMBIGUOUS_CAM_DIST"}
        a_closer = da < db
        a_wins = a_closer if prog["polarity"] == "CLOSER" else (not a_closer)
        idx = _match_entity_option_idx(opts, ea, eb, a_wins)
        if idx is None:
            return {**base_res, "status": "UNMAPPED_OPTION"}
        return {
            **base_res,
            "adopted": True,
            "pred_idx": idx,
            "status": "ADOPTED_OK",
            "evidence_summary": {
                "camera_center_world": [round(float(x), 5) for x in C],
                ea: {"3d_center_world": [round(float(x), 5) for x in la["p_med"]], "dist_to_camera": round(float(da), 5)},
                eb: {"3d_center_world": [round(float(x), 5) for x in lb["p_med"]], "dist_to_camera": round(float(db), 5)},
            },
        }

    if op == "OBJ_DIST":
        ref, ca, cb = prog["anchor"], prog["target"][0], prog["target"][1]
        lr, sr = _get_lifted(ref)
        la, sa = _get_lifted(ca)
        lb, sb = _get_lifted(cb)
        if lr is None or la is None or lb is None:
            return {**base_res, "status": f"GROUND_FAIL_{sr}_{sa}_{sb}"}
        da_c = float(np.linalg.norm(la["p_med"] - lr["p_med"]))
        db_c = float(np.linalg.norm(lb["p_med"] - lr["p_med"]))
        da_s = _pairwise_surface_q10(la["pts_sub"], lr["pts_sub"])
        db_s = _pairwise_surface_q10(lb["pts_sub"], lr["pts_sub"])
        diff_c = da_c - db_c
        diff_s = da_s - db_s
        if abs(diff_c) < 0.035 * max(da_c, db_c, scene_scale):
            return {**base_res, "status": "AMBIGUOUS_OBJ_DIST"}
        if diff_c * diff_s < 0.0 and abs(diff_c) < 0.14 * scene_scale:
            return {**base_res, "status": "SURFACE_CENTROID_DISAGREE"}
        a_closer = da_c < db_c
        a_wins = a_closer if prog["polarity"] == "CLOSER" else (not a_closer)
        idx = _match_entity_option_idx(opts, ca, cb, a_wins)
        if idx is None:
            return {**base_res, "status": "UNMAPPED_OPTION"}
        return {
            **base_res,
            "adopted": True,
            "pred_idx": idx,
            "status": "ADOPTED_OK",
            "evidence_summary": {
                "anchor": {"name": ref, "3d_center_world": [round(float(x), 5) for x in lr["p_med"]]},
                ca: {"3d_center_world": [round(float(x), 5) for x in la["p_med"]], "dist_to_anchor": round(float(da_c), 5)},
                cb: {"3d_center_world": [round(float(x), 5) for x in lb["p_med"]], "dist_to_anchor": round(float(db_c), 5)},
            },
        }

    if op == "VERTICAL_ABOVE":
        ea, eb = prog["anchor"], prog["target"]
        la, sa = _get_lifted(ea)
        lb, sb = _get_lifted(eb)
        if la is None or lb is None:
            return {**base_res, "status": f"GROUND_FAIL_{sa}_{sb}"}
        top_l, bot_l = (la, lb) if prog["polarity"] == "ABOVE" else (lb, la)
        dh = top_l["alt_q50"] - bot_l["alt_q50"]
        dp = top_l["p_med"] - bot_l["p_med"]
        dp_perp = dp - float(np.dot(dp, u_w)) * u_w
        d_horiz = float(np.linalg.norm(dp_perp))
        r_comb = max(top_l["horiz_r85"] + bot_l["horiz_r85"], 0.06 * scene_scale)
        ratio = d_horiz / r_comb

        yes_idx = _match_option_index(opts, ["yes"])
        no_idx = _match_option_index(opts, ["no"])
        if yes_idx is None or no_idx is None:
            return {**base_res, "status": "UNMAPPED_OPTION"}

        if dh < -0.025 * scene_scale:
            ans_yes = False
        elif dh > 0.025 * scene_scale and ratio <= 0.70:
            ans_yes = True
        elif ratio >= 1.35:
            ans_yes = False
        else:
            return {**base_res, "status": "BORDERLINE_VERTICAL_ABOVE"}

        return {
            **base_res,
            "adopted": True,
            "pred_idx": yes_idx if ans_yes else no_idx,
            "status": "ADOPTED_OK",
            "evidence_summary": {
                "up_axis": [round(float(x), 5) for x in u_w],
                ea: {"3d_center_world": [round(float(x), 5) for x in la["p_med"]], "alt": round(float(la["alt_q50"]), 5)},
                eb: {"3d_center_world": [round(float(x), 5) for x in lb["p_med"]], "alt": round(float(lb["alt_q50"]), 5)},
                "horiz_offset_vs_radii": round(ratio, 4),
            },
        }

    if op == "NEXT_TO":
        ea, eb = prog["anchor"], prog["target"]
        la, sa = _get_lifted(ea)
        lb, sb = _get_lifted(eb)
        if la is None or lb is None:
            return {**base_res, "status": f"GROUND_FAIL_{sa}_{sb}"}
        gap_surf = _pairwise_surface_q10(la["pts_sub"], lb["pts_sub"])
        size_sum = max(la["rad_3d"] + lb["rad_3d"], 0.12 * scene_scale)
        avg_depth = max(0.5 * (la["cam_dist_q50"] + lb["cam_dist_q50"]), 0.1 * scene_scale)
        rel_gap = gap_surf / size_sum
        depth_gap = gap_surf / avg_depth

        near_idx = _match_option_index(opts, ["next to each other"])
        far_idx = _match_option_index(opts, ["far away from each other"])
        if near_idx is None or far_idx is None:
            return {**base_res, "status": "UNMAPPED_OPTION"}

        if rel_gap <= 0.55 or depth_gap <= 0.12:
            is_near = True
        elif rel_gap >= 1.75 and depth_gap >= 0.45:
            is_near = False
        else:
            return {**base_res, "status": "AMBIGUOUS_PROXIMITY"}

        return {
            **base_res,
            "adopted": True,
            "pred_idx": near_idx if is_near else far_idx,
            "status": "ADOPTED_OK",
            "evidence_summary": {
                ea: {"3d_center_world": [round(float(x), 5) for x in la["p_med"]], "radius_3d": round(float(la["rad_3d"]), 5)},
                eb: {"3d_center_world": [round(float(x), 5) for x in lb["p_med"]], "radius_3d": round(float(lb["rad_3d"]), 5)},
                "surface_gap_3d": round(float(gap_surf), 5),
            },
        }

    # Regime II. Object-centric heading operators.
    if op in REGIME2_OPS:
        if not allow_crop_heading:
            return {**base_res, "status": "MISSING_HEADING"}
        if prog.get("polarity", "").endswith("_PLURAL"):
            return {**base_res, "status": "PLURAL_MULTI_INSTANCE"}
        h_map = headings_by_phrase or {}

        def _get_heading_vec(phrase: str, p_obj: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[str], str]:
            code = h_map.get(canonical_entity_key(phrase))
            if not code:
                return None, None, "MISSING_CROP_HEADING"
            vec = heading_code_to_world_vec(code, Q, u_w, p_obj=p_obj, C_w=C)
            if vec is None:
                return None, code, "INDETERMINATE_HEADING"
            return vec, code, "OK"

        if op == "ORIENT_TO_CAM":
            anc = prog["anchor"]
            la, sa = _get_lifted(anc)
            if la is None:
                return {**base_res, "status": f"GROUND_FAIL_{sa}"}
            nf, code, sh = _get_heading_vec(anc, la["p_med"])
            if nf is None:
                return {**base_res, "status": sh}
            v_to_cam = _proj_horiz(C - la["p_med"], u_w)
            if v_to_cam is None:
                return {**base_res, "status": "DEGENERATE_RAY"}
            idx, st = _quadrant_from_dir(v_to_cam, nf, u_w, opts)
            if idx is None:
                return {**base_res, "status": st}
            right_anc = _normalize(np.cross(nf, u_w))
            return {
                **base_res,
                "adopted": True,
                "pred_idx": idx,
                "status": "ADOPTED_OK",
                "evidence_summary": {
                    "up_axis": [round(float(x), 5) for x in u_w],
                    "camera_center_world": [round(float(x), 5) for x in C],
                    anc: {
                        "crop_heading": code,
                        "front_vec_world": [round(float(x), 5) for x in nf],
                        "right_vec_world": [round(float(x), 5) for x in right_anc],
                        "3d_center_world": [round(float(x), 5) for x in la["p_med"]],
                    },
                },
            }

        if op == "ORIENT_TO_OBJ":
            anc, tgt = prog["anchor"], prog["target"]
            la, sa = _get_lifted(anc)
            lt, st_g = _get_lifted(tgt)
            if la is None or lt is None:
                return {**base_res, "status": f"GROUND_FAIL_{sa}_{st_g}"}
            nf, code, sh = _get_heading_vec(anc, la["p_med"])
            if nf is None:
                return {**base_res, "status": sh}
            v_dir = _proj_horiz(lt["p_med"] - la["p_med"], u_w)
            if v_dir is None:
                return {**base_res, "status": "COINCIDENT_CENTERS"}
            idx, st = _quadrant_from_dir(v_dir, nf, u_w, opts)
            if idx is None:
                return {**base_res, "status": st}
            right_anc = _normalize(np.cross(nf, u_w))
            return {
                **base_res,
                "adopted": True,
                "pred_idx": idx,
                "status": "ADOPTED_OK",
                "evidence_summary": {
                    "up_axis": [round(float(x), 5) for x in u_w],
                    anc: {
                        "crop_heading": code,
                        "front_vec_world": [round(float(x), 5) for x in nf],
                        "right_vec_world": [round(float(x), 5) for x in right_anc],
                        "3d_center_world": [round(float(x), 5) for x in la["p_med"]],
                    },
                    tgt: {"3d_center_world": [round(float(x), 5) for x in lt["p_med"]]},
                },
            }

        if op in ("OBJ_CENTRIC_FB", "OBJ_CENTRIC_LR"):
            anc, tgt = prog["anchor"], prog["target"]
            la, sa = _get_lifted(anc)
            lt, st_g = _get_lifted(tgt)
            if la is None or lt is None:
                return {**base_res, "status": f"GROUND_FAIL_{sa}_{st_g}"}
            nf, code, sh = _get_heading_vec(anc, la["p_med"])
            if nf is None:
                return {**base_res, "status": sh}
            d_hor = _proj_horiz(lt["p_med"] - la["p_med"], u_w)
            if d_hor is None:
                return {**base_res, "status": "COINCIDENT_CENTERS"}
            right_anc = _normalize(np.cross(nf, u_w))
            if right_anc is None:
                return {**base_res, "status": "DEGENERATE_FRAME"}
            sin12 = math.sin(math.radians(12.0))
            if op == "OBJ_CENTRIC_FB":
                val = float(np.dot(nf, d_hor))
                if abs(val) < sin12:
                    return {**base_res, "status": "BORDERLINE_FB"}
                idx = _match_option_index(opts, ["in front of"] if val > 0.0 else ["behind"])
            else:
                val = float(np.dot(right_anc, d_hor))
                if abs(val) < sin12:
                    return {**base_res, "status": "BORDERLINE_LR"}
                idx = _match_option_index(opts, ["on the right"] if val > 0.0 else ["on the left"])
            if idx is None:
                return {**base_res, "status": "UNMAPPED_OPTION"}
            return {
                **base_res,
                "adopted": True,
                "pred_idx": idx,
                "status": "ADOPTED_OK",
                "evidence_summary": {
                    "up_axis": [round(float(x), 5) for x in u_w],
                    anc: {
                        "crop_heading": code,
                        "front_vec_world": [round(float(x), 5) for x in nf],
                        "right_vec_world": [round(float(x), 5) for x in right_anc],
                        "3d_center_world": [round(float(x), 5) for x in la["p_med"]],
                    },
                    tgt: {"3d_center_world": [round(float(x), 5) for x in lt["p_med"]]},
                },
            }

        if op == "MULTI_ORIENT_FACING":
            anc, ca, cb = prog["anchor"], prog["target"][0], prog["target"][1]
            lr, sr = _get_lifted(anc)
            la, sa = _get_lifted(ca)
            lb, sb = _get_lifted(cb)
            if lr is None or la is None or lb is None:
                return {**base_res, "status": f"GROUND_FAIL_{sr}_{sa}_{sb}"}
            nf, code, sh = _get_heading_vec(anc, lr["p_med"])
            if nf is None:
                return {**base_res, "status": sh}
            da = _proj_horiz(la["p_med"] - lr["p_med"], u_w)
            db = _proj_horiz(lb["p_med"] - lr["p_med"], u_w)
            if da is None or db is None:
                return {**base_res, "status": "COINCIDENT_CENTERS"}
            ca_score = float(np.dot(nf, da))
            cb_score = float(np.dot(nf, db))
            if abs(ca_score - cb_score) < 0.14:
                return {**base_res, "status": "BORDERLINE_FACING_TARGET"}
            idx = _match_entity_option_idx(opts, ca, cb, ca_score > cb_score)
            if idx is None:
                return {**base_res, "status": "UNMAPPED_OPTION"}
            return {
                **base_res,
                "adopted": True,
                "pred_idx": idx,
                "status": "ADOPTED_OK",
                "evidence_summary": {
                    "up_axis": [round(float(x), 5) for x in u_w],
                    anc: {
                        "crop_heading": code,
                        "front_vec_world": [round(float(x), 5) for x in nf],
                        "3d_center_world": [round(float(x), 5) for x in lr["p_med"]],
                    },
                    ca: {"3d_center_world": [round(float(x), 5) for x in la["p_med"]]},
                    cb: {"3d_center_world": [round(float(x), 5) for x in lb["p_med"]]},
                },
            }

        if op in ("PAIR_PARALLEL_PERP", "PAIR_SAME_DIR"):
            ea, eb = prog["anchor"], prog["target"]
            la, sa = _get_lifted(ea)
            lb, sb = _get_lifted(eb)
            if la is None or lb is None:
                return {**base_res, "status": f"GROUND_FAIL_{sa}_{sb}"}
            va, ca, sha = _get_heading_vec(ea, la["p_med"])
            vb, cb, shb = _get_heading_vec(eb, lb["p_med"])
            if va is None or vb is None:
                return {**base_res, "status": f"{sha}_{shb}"}
            cval = float(np.dot(va, vb))
            if op == "PAIR_PARALLEL_PERP":
                ac = abs(cval)
                if ac >= math.cos(math.radians(25.0)):
                    idx = _match_option_index(opts, ["parallel"])
                elif ac <= math.cos(math.radians(60.0)):
                    idx = _match_option_index(opts, ["perpendicular"])
                else:
                    return {**base_res, "status": "BORDERLINE_ANGLE"}
            else:
                if cval >= math.cos(math.radians(45.0)):
                    idx = _match_option_index(opts, ["same or similar"])
                elif cval <= math.cos(math.radians(110.0)):
                    idx = _match_option_index(opts, ["very different"])
                else:
                    return {**base_res, "status": "BORDERLINE_DIR_ANGLE"}
            if idx is None:
                return {**base_res, "status": "UNMAPPED_OPTION"}
            return {
                **base_res,
                "adopted": True,
                "pred_idx": idx,
                "status": "ADOPTED_OK",
                "evidence_summary": {
                    "up_axis": [round(float(x), 5) for x in u_w],
                    ea: {"crop_heading": ca, "front_vec_world": [round(float(x), 5) for x in va]},
                    eb: {"crop_heading": cb, "front_vec_world": [round(float(x), 5) for x in vb]},
                },
            }

    return {**base_res, "status": "UNHANDLED_OP"}


def cluster_sign_flip_exact_weighted(
    arm_correct: Dict[str, int],
    base_correct: Dict[str, int],
    cluster_of_qid: Dict[str, str],
) -> Dict[str, Any]:
    """Exact paired cluster sign-flip p-value preserving cluster difference magnitudes via DP."""
    cl_diff: Dict[str, int] = defaultdict(int)
    for qid, ca in arm_correct.items():
        if qid not in base_correct:
            continue
        cl_diff[cluster_of_qid[qid]] += int(ca) - int(base_correct[qid])

    vals = [v for v in cl_diff.values() if v != 0]
    m = len(vals)
    t_obs = sum(vals)
    pos = sum(1 for v in vals if v > 0)
    neg = sum(1 for v in vals if v < 0)

    if m == 0:
        p1 = 1.0
    elif m <= 20:
        # Exact enumeration for tiny cluster counts
        total = 1 << m
        hits = 0
        abs_v = [abs(v) for v in vals]
        for mask in range(total):
            s = sum(abs_v[i] if ((mask >> i) & 1) else -abs_v[i] for i in range(m))
            if s >= t_obs:
                hits += 1
        p1 = hits / float(total)
    else:
        # Exact integer subset-sum DP over positive magnitudes (sum S = sum(|v|))
        abs_v = [abs(v) for v in vals]
        total_abs = sum(abs_v)
        # Want P(sum (+/- |v_i|) >= t_obs) = P(2 * P_sum - total_abs >= t_obs) = P(P_sum >= ceil((total_abs + t_obs)/2))
        target = math.ceil(0.5 * (total_abs + t_obs))
        if target <= 0:
            p1 = 1.0
        elif target > total_abs:
            p1 = 0.0
        else:
            # Propagate float64 probabilities with a factor of 1/2 per sign choice.
            dp = np.zeros(total_abs + 1, dtype=np.float64)
            dp[0] = 1.0
            cur_max = 0
            for w in abs_v:
                nxt = np.zeros(total_abs + 1, dtype=np.float64)
                nxt[: cur_max + 1] += 0.5 * dp[: cur_max + 1]
                nxt[w : cur_max + w + 1] += 0.5 * dp[: cur_max + 1]
                dp = nxt
                cur_max += w
            p1 = float(np.clip(dp[target:].sum(), 0.0, 1.0))

    return {
        "n_clusters": len(cl_diff),
        "pos_clusters": pos,
        "neg_clusters": neg,
        "sum_diff": int(t_obs),
        "p_csf_1": round(float(p1), 10),
    }


def cluster_bootstrap_ci_pp(
    arm_correct: Dict[str, int],
    base_correct: Dict[str, int],
    cluster_of_qid: Dict[str, str],
    n_boot: int = 1000,
    seed: int = 20261126,
) -> Tuple[float, float]:
    """95% confidence interval for accuracy difference (pp) via cluster bootstrap over source images."""
    by_cl: Dict[str, Tuple[int, int]] = defaultdict(lambda: (0, 0))
    # Accumulate (sum_diff, count) per cluster
    sums: Dict[str, int] = defaultdict(int)
    cnts: Dict[str, int] = defaultdict(int)
    for qid, ca in arm_correct.items():
        if qid not in base_correct:
            continue
        cid = cluster_of_qid[qid]
        sums[cid] += int(ca) - int(base_correct[qid])
        cnts[cid] += 1
    cids = sorted(sums.keys())
    if not cids:
        return (0.0, 0.0)
    s_arr = np.array([sums[c] for c in cids], dtype=np.float64)
    n_arr = np.array([cnts[c] for c in cids], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cids), size=(n_boot, len(cids)))
    num = s_arr[idx].sum(axis=1)
    den = np.maximum(1.0, n_arr[idx].sum(axis=1))
    deltas = 100.0 * (num / den)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return round(float(lo), 2), round(float(hi), 2)


def _rotation_suffix_id(qid: str) -> int:
    if len(qid) >= 3 and qid[-2] == "-" and qid[-1].isdigit():
        return int(qid[-1])
    return 0


def compute_3dsr_circular_report(
    arms_by_name: Dict[str, Dict[str, int]],
    gold_map: Dict[str, Dict[str, Any]],
    adopted_map_by_arm: Optional[Dict[str, Dict[str, bool]]] = None,
    baseline_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    validate_group_completeness: bool = True,
) -> Dict[str, Any]:
    """Compute exact 3DSRBench CircularEval (flip-augmented + original-only) + exact cluster DP tests."""
    base_groups: Dict[str, List[str]] = defaultdict(list)
    for qid, gm in gold_map.items():
        base_groups[str(gm["base_qid"])].append(qid)

    if validate_group_completeness:
        for bqid, qids in base_groups.items():
            cat = str(gold_map[qids[0]]["category"])
            expected_n = 4 if cat in ("orientation_viewpoint", "multi_object_viewpoint_towards_object") else 2
            rots = {_rotation_suffix_id(q) for q in qids}
            if len(qids) != expected_n or rots != set(range(expected_n)):
                raise ValueError(
                    f"Incomplete CircularEval group {bqid} ({cat}): expected {expected_n} rotations 0..{expected_n-1}, got {sorted(qids)}"
                )

    def _summarize_subset(arm_name: str, preds: Dict[str, int], subset_bqids: Sequence[str]) -> Dict[str, Any]:
        row_corr: Dict[str, int] = {}
        circ_corr: Dict[str, int] = {}
        circ_cat: Dict[str, str] = {}
        circ_cluster: Dict[str, str] = {}
        circ_orig_qid: Dict[str, str] = {}
        circ_adopted: Dict[str, bool] = {}
        ad_map = (adopted_map_by_arm or {}).get(arm_name, {})

        for bqid in subset_bqids:
            qids = base_groups[bqid]
            gm0 = gold_map[qids[0]]
            for q in qids:
                row_corr[q] = 1 if preds.get(q, -1) == int(gold_map[q]["gold_idx"]) else 0
            circ_corr[bqid] = 1 if all(row_corr[q] == 1 for q in qids) else 0
            circ_cat[bqid] = str(gm0["category"])
            circ_cluster[bqid] = str(gm0["cluster_id"])
            circ_orig_qid[bqid] = str(gm0["orig_qid"])
            circ_adopted[bqid] = any(bool(ad_map.get(q, False)) for q in qids)

        n_base = len(circ_corr)
        n_hit = sum(circ_corr.values())
        by_type = {}
        for t in THREEDSR_TYPES:
            sub_qs = [b for b, cat in circ_cat.items() if cat in THREEDSR_MACRO_MAPPING[t]]
            by_type[t] = {"n": len(sub_qs), "acc": round(sum(circ_corr[b] for b in sub_qs) / max(1, len(sub_qs)), 4)}
        by_subtype = {}
        for st in THREEDSR_SUBTYPES:
            sub_qs = [b for b, cat in circ_cat.items() if cat == st]
            ad_qs = [b for b in sub_qs if circ_adopted[b]]
            by_subtype[st] = {
                "n": len(sub_qs),
                "acc": round(sum(circ_corr[b] for b in sub_qs) / max(1, len(sub_qs)), 4),
                "ad_n": len(ad_qs),
                "ad_acc": round(sum(circ_corr[b] for b in ad_qs) / max(1, len(ad_qs)), 4) if ad_qs else None,
            }
        ad_all = [b for b, f in circ_adopted.items() if f]
        return {
            "n_base_circular": n_base,
            "n_rows": len(row_corr),
            "circular_acc": round(n_hit / max(1, n_base), 4),
            "circular_correct": n_hit,
            "row_acc": round(sum(row_corr.values()) / max(1, len(row_corr)), 4),
            "adopted_base_n": len(ad_all),
            "adopted_base_rate": round(len(ad_all) / max(1, n_base), 4),
            "adopted_circular_acc": round(sum(circ_corr[b] for b in ad_all) / max(1, len(ad_all)), 4) if ad_all else None,
            "by_type": by_type,
            "by_subtype": by_subtype,
            "_circ_corr": circ_corr,
            "_circ_cat": circ_cat,
            "_circ_cluster": circ_cluster,
            "_circ_orig_qid": circ_orig_qid,
            "_circ_adopted": circ_adopted,
        }

    all_bqids = sorted(base_groups.keys())
    orig_only_bqids = [b for b in all_bqids if not bool(gold_map[base_groups[b][0]].get("is_flip", False))]

    arm_summaries = {name: _summarize_subset(name, preds, all_bqids) for name, preds in arms_by_name.items()}
    arm_orig = {name: _summarize_subset(name, preds, orig_only_bqids) for name, preds in arms_by_name.items()}

    paired = {}
    for arm_a, arm_b in (baseline_pairs or []):
        if arm_a not in arm_summaries or arm_b not in arm_summaries:
            continue
        sa, sb = arm_summaries[arm_a], arm_summaries[arm_b]
        ca, cb = sa["_circ_corr"], sb["_circ_corr"]
        b = sum(1 for k in ca if ca[k] == 1 and cb[k] == 0)
        c = sum(1 for k in ca if ca[k] == 0 and cb[k] == 1)
        n_b = len(ca)
        mc = exact_mcnemar(b, c)
        csf_img = cluster_sign_flip_exact_weighted(ca, cb, sa["_circ_cluster"])
        csf_qid = cluster_sign_flip_exact_weighted(ca, cb, sa["_circ_orig_qid"])
        ci_lo, ci_hi = cluster_bootstrap_ci_pp(ca, cb, sa["_circ_cluster"])

        r1_qs = [k for k, cat in sa["_circ_cat"].items() if cat in THREEDSR_MACRO_MAPPING["height"] + THREEDSR_MACRO_MAPPING["location"]]
        r1_b = sum(1 for k in r1_qs if ca[k] == 1 and cb[k] == 0)
        r1_c = sum(1 for k in r1_qs if ca[k] == 0 and cb[k] == 1)
        r1_csf = cluster_sign_flip_exact_weighted({k: ca[k] for k in r1_qs}, {k: cb[k] for k in r1_qs}, sa["_circ_cluster"])

        ad_qs = [k for k, flg in sa["_circ_adopted"].items() if flg]
        ad_b = sum(1 for k in ad_qs if ca[k] == 1 and cb[k] == 0)
        ad_c = sum(1 for k in ad_qs if ca[k] == 0 and cb[k] == 1)
        ad_mc = exact_mcnemar(ad_b, ad_c)

        so_a, so_b = arm_orig[arm_a], arm_orig[arm_b]
        paired[f"{arm_a}__vs__{arm_b}"] = {
            "delta_pp": round(100.0 * (sa["circular_acc"] - sb["circular_acc"]), 2),
            "orig_only_delta_pp": round(100.0 * (so_a["circular_acc"] - so_b["circular_acc"]), 2),
            "cluster_bootstrap_95ci_pp": [ci_lo, ci_hi],
            "b": b,
            "c": c,
            "p_mcnemar_1": mc["p_one_sided_gt"],
            "e_stop_06": round(fixed_quota_e_stop(n_b, b, c, 0.06), 4),
            "cluster_coco_csf": csf_img,
            "cluster_orig_qid_csf": csf_qid,
            "regime1_height_location": {
                "n_base": len(r1_qs),
                "acc_a": round(sum(ca[k] for k in r1_qs) / max(1, len(r1_qs)), 4),
                "acc_b": round(sum(cb[k] for k in r1_qs) / max(1, len(r1_qs)), 4),
                "delta_pp": round(100.0 * (sum(ca[k] - cb[k] for k in r1_qs) / max(1, len(r1_qs))), 2),
                "b": r1_b,
                "c": r1_c,
                "cluster_coco_csf": r1_csf,
            },
            "adopted_subset": {
                "n_base": len(ad_qs),
                "acc_a": round(sum(ca[k] for k in ad_qs) / max(1, len(ad_qs)), 4) if ad_qs else None,
                "acc_b": round(sum(cb[k] for k in ad_qs) / max(1, len(ad_qs)), 4) if ad_qs else None,
                "delta_pp": round(100.0 * (sum(ca[k] - cb[k] for k in ad_qs) / max(1, len(ad_qs))), 2) if ad_qs else None,
                "b": ad_b,
                "c": ad_c,
                "p_mcnemar_1": ad_mc["p_one_sided_gt"],
            },
        }

    clean_arms = {
        name: {
            **{k: v for k, v in s.items() if not k.startswith("_")},
            "orig_only": {k: v for k, v in arm_orig[name].items() if not k.startswith("_")},
        }
        for name, s in arm_summaries.items()
    }
    return {"arms": clean_arms, "paired_comparisons": paired}
