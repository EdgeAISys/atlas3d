"""Typed query validation, 2D grounding, and unanimous 3D evaluation.

Resolve named roles against public text, parse frame-specific boxes, and
evaluate candidate bindings with SO(3) and Sim(3) geometry. Includes
same-evidence serialization and paired cluster statistics.
"""

import hashlib
import json
import math
import os
import re
from collections import defaultdict
from itertools import product
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from atlas3d.geometry import HeadingSource
from atlas3d_v2.so3_operators import (
    op_anchor_sector,
    op_cam_motion,
    op_dist_order,
    op_dynamic_obj_traj,
    op_rel_pose_frame,
    rotation_geodesic_rad,
)
from atlas3d_v2.stats_v2 import exact_mcnemar, strip_private_fields_whitelist

VALID_OPS = {"CAM", "POSE", "SECTOR", "DIST", "DYN", "UNK"}
VALID_FACING_MODES = {"NONE", "CAMERA_AXES", "AT_CAMERA", "TOWARD_ENTITY", "EXPLICIT_TURN", "INTRINSIC_FRONT"}
VALID_TESTS = {
    "NONE",
    "CAM_TRANSLATION",
    "CAM_ROTATION",
    "CAM_EULER",
    "CAM_POSITION",
    "CAM_HEADING",
    "AZIMUTH",
    "LEFT",
    "RIGHT",
    "FRONT",
    "BACK",
    "NEAREST",
    "FARTHEST",
    "OBJECT_MOTION",
}
VALID_REF_KINDS = {"ENTITY", "MARKER", "ROOM_CENTER"}


def _reject_dup_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k}")
        out[k] = v
    return out


def strip_single_fence(raw_text: str) -> str:
    s = (raw_text or "").strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            s = "\n".join(lines[1:-1]).strip()
    return s


def strict_json_loads(raw_text: str) -> Any:
    s = strip_single_fence(raw_text)
    if not s:
        raise ValueError("Empty JSON string")

    def bad_const(c: str):
        raise ValueError(f"Invalid JSON constant: {c}")

    return json.loads(s, object_pairs_hook=_reject_dup_keys, parse_constant=bad_const)


# =====================================================================
# L1: Public Span Dereferencing, Schema & Semantic Validation
# =====================================================================
def get_public_text_sources(pub: Dict[str, Any]) -> List[str]:
    return [str(pub["question"])] + [str(o) for o in pub["options_shuffled"]]


def deref_span(pub: Dict[str, Any], span: Any) -> Optional[str]:
    if not isinstance(span, dict) or set(span.keys()) != {"src", "start", "end"}:
        return None
    src, st, en = span["src"], span["start"], span["end"]
    if any(isinstance(x, bool) or not isinstance(x, int) for x in (src, st, en)):
        return None
    sources = get_public_text_sources(pub)
    if src < 0 or src >= len(sources):
        return None
    txt = sources[src]
    if st < 0 or en <= st or en > len(txt):
        return None
    return txt[st:en]


def find_span_exact(pub: Dict[str, Any], phrase: str, preferred_src: Optional[int] = None) -> Optional[Dict[str, int]]:
    """Find exact case-insensitive substring span in public question (src=0) or options (src>=1)."""
    ph = (phrase or "").strip()
    if not ph:
        return None
    sources = get_public_text_sources(pub)
    order = ([preferred_src] if preferred_src is not None and 0 <= preferred_src < len(sources) else []) + [
        i for i in range(len(sources)) if i != preferred_src
    ]
    for s_idx in order:
        hay = sources[s_idx]
        pos = hay.find(ph)
        if pos < 0:
            pos = hay.lower().find(ph.lower())
        if pos >= 0:
            return {"src": s_idx, "start": pos, "end": pos + len(ph)}
    return None


def _parse_dir_word_from_text(s: str) -> Optional[str]:
    sl = (s or "").lower()
    if re.search(r"\bleft\b", sl) and not re.search(r"\bright\b", sl):
        return "LEFT"
    if re.search(r"\bright\b", sl) and not re.search(r"\bleft\b", sl):
        return "RIGHT"
    if re.search(r"\b(front|north|ahead|forward)\b", sl) and not re.search(r"\b(back|south|behind|rear)\b", sl):
        return "FRONT"
    if re.search(r"\b(back|south|behind|rear)\b", sl) and not re.search(r"\b(front|north|ahead|forward)\b", sl):
        return "BACK"
    if re.search(r"\beast\b", sl):
        return "RIGHT"
    if re.search(r"\bwest\b", sl):
        return "LEFT"
    return None


def _validate_ref(ref: Any, pub: Dict[str, Any], views_set: set) -> Tuple[bool, str]:
    if not isinstance(ref, dict):
        return False, "ref_not_dict"
    if set(ref.keys()) == {"camera"}:
        cam = ref["camera"]
        if isinstance(cam, bool) or not isinstance(cam, int) or cam < 1 or cam > int(pub["n_frames"]):
            return False, "invalid_camera_view"
        if cam not in views_set:
            return False, "camera_not_in_views"
        return True, "OK"
    if set(ref.keys()) == {"kind", "span"}:
        if ref["kind"] not in VALID_REF_KINDS:
            return False, "invalid_ref_kind"
        txt = deref_span(pub, ref["span"])
        if not txt or not txt.strip():
            return False, "invalid_ref_span"
        return True, "OK"
    return False, "invalid_ref_keys"


def _is_cam_ref(ref: Any) -> bool:
    return isinstance(ref, dict) and set(ref.keys()) == {"camera"}


def _is_ent_ref(ref: Any) -> bool:
    return isinstance(ref, dict) and ref.get("kind") in {"ENTITY", "MARKER"}


def validate_l1_program(prog: Any, pub: Dict[str, Any]) -> Tuple[bool, str]:
    """Validate L1 program structure and semantic role constraints.
    Apply the same checks to template-based and language-model outputs.
    """
    if not isinstance(prog, dict):
        return False, "root_not_object"
    req_top = {"op", "views", "origin", "facing", "target", "test"}
    if set(prog.keys()) != req_top:
        return False, f"top_keys_mismatch:{sorted(prog.keys())}"

    op = prog["op"]
    if not isinstance(op, str) or op not in VALID_OPS:
        return False, "invalid_op"

    nf = int(pub["n_frames"])
    views = prog["views"]
    if not isinstance(views, list):
        return False, "views_not_list"
    for v in views:
        if isinstance(v, bool) or not isinstance(v, int) or v < 1 or v > nf:
            return False, f"view_out_of_bounds:{v}"
    if len(set(views)) != len(views):
        return False, "duplicate_views"
    views_set = set(views)

    test = prog["test"]
    if not isinstance(test, str) or test not in VALID_TESTS:
        return False, "invalid_test"

    facing = prog["facing"]
    if not isinstance(facing, dict) or set(facing.keys()) != {"mode", "ref", "cue"}:
        return False, "invalid_facing_keys"
    fmode = facing["mode"]
    if fmode not in VALID_FACING_MODES:
        return False, "invalid_facing_mode"
    if facing["ref"] is not None:
        ok, why = _validate_ref(facing["ref"], pub, views_set)
        if not ok:
            return False, f"facing_ref:{why}"
    if facing["cue"] is not None:
        if deref_span(pub, facing["cue"]) is None:
            return False, "invalid_facing_cue_span"

    origin = prog["origin"]
    if origin is not None:
        ok, why = _validate_ref(origin, pub, views_set)
        if not ok:
            return False, f"origin:{why}"

    target = prog["target"]
    if target is not None and target != "OPTIONS":
        ok, why = _validate_ref(target, pub, views_set)
        if not ok:
            return False, f"target:{why}"

    if op == "UNK":
        return True, "OK_UNK"

    if op == "CAM":
        if len(views) < 2 or not _is_cam_ref(origin) or not _is_cam_ref(target):
            return False, "CAM_requires_two_cameras"
        if origin["camera"] == target["camera"]:
            return False, "CAM_same_frame"
        if test not in {"CAM_TRANSLATION", "CAM_ROTATION", "CAM_EULER"}:
            return False, "CAM_invalid_test"
        return True, "OK"

    if op == "POSE":
        if len(views) < 2 or not _is_cam_ref(origin) or not _is_cam_ref(target):
            return False, "POSE_requires_two_cameras"
        if origin["camera"] == target["camera"]:
            return False, "POSE_same_frame"
        if test not in {"CAM_POSITION", "CAM_HEADING"}:
            return False, "POSE_invalid_test"
        return True, "OK"

    if op == "DYN":
        if len(views) != 2 or views[0] >= views[1]:
            return False, "DYN_requires_ordered_pair"
        if target is None or test != "OBJECT_MOTION":
            return False, "DYN_requires_target_and_OBJECT_MOTION"
        if target != "OPTIONS" and not _is_ent_ref(target):
            return False, "DYN_target_must_be_entity_or_options"
        # Every option in DYN must cleanly parse into (entity, predicates) without ambiguity
        opts_parsed = parse_dyn_options(pub["options_shuffled"])
        if opts_parsed is None:
            return False, "DYN_unparseable_options"
        return True, "OK"

    if op == "DIST":
        if origin is None or test not in {"NEAREST", "FARTHEST"}:
            return False, "DIST_requires_origin_and_order_test"
        if target != "OPTIONS":
            return False, "DIST_requires_OPTIONS_target"
        return True, "OK"

    if op == "SECTOR":
        if origin is None or target is None:
            return False, "SECTOR_requires_origin_and_target"
        # Facing validation
        if fmode == "NONE" or fmode == "INTRINSIC_FRONT":
            return False, f"SECTOR_unobservable_facing_{fmode}"
        if fmode == "CAMERA_AXES":
            if not (_is_cam_ref(origin) or _is_cam_ref(facing["ref"])):
                return False, "CAMERA_AXES_missing_camera"
        elif fmode == "AT_CAMERA":
            if not _is_cam_ref(facing["ref"]):
                return False, "AT_CAMERA_missing_camera_ref"
            if isinstance(origin, dict) and origin.get("kind") == "ROOM_CENTER":
                if not all(o.lower().strip() in {"left", "right"} for o in pub["options_shuffled"]):
                    return False, "ROOM_CENTER_non_lr_options"
        elif fmode == "TOWARD_ENTITY":
            if not _is_ent_ref(facing["ref"]) or facing["cue"] is None:
                return False, "TOWARD_ENTITY_missing_ref_or_cue"
            if _parse_dir_word_from_text(deref_span(pub, facing["cue"]) or "") is None:
                return False, "TOWARD_ENTITY_invalid_cue_dir"
            if origin == facing["ref"]:
                return False, "TOWARD_ENTITY_self_ref"
        elif fmode == "EXPLICIT_TURN":
            if not _is_cam_ref(facing["ref"]) or facing["cue"] is None:
                return False, "EXPLICIT_TURN_missing_cam_or_cue"
            turn_dir = _parse_dir_word_from_text(deref_span(pub, facing["cue"]) or "")
            if turn_dir not in {"LEFT", "RIGHT"}:
                return False, "EXPLICIT_TURN_non_lr_cue"
            if set(o.lower().strip() for o in pub["options_shuffled"]) != {"yes", "no"}:
                return False, "EXPLICIT_TURN_non_yes_no"
        if target == "OPTIONS" and test not in {"LEFT", "RIGHT", "FRONT", "BACK"}:
            return False, "SECTOR_OPTIONS_requires_direction_test"
        return True, "OK"

    return False, "unhandled_op"


def parse_dyn_options(options: Sequence[str]) -> Optional[List[Dict[str, Any]]]:
    """Deterministically parse every option of a DYN question into {opt_idx, entity, stationary, preds}.
    Return None if any option cannot be parsed.
    """
    parsed = []
    for i, opt in enumerate(options):
        ol = opt.strip()
        low = ol.lower()
        # Stationary / none option
        if any(w in low for w in ("did not move", "did not change", "neither", "none of the objects", "no object moved", "stationary")):
            parsed.append({"opt_idx": i, "entity": None, "stationary": True, "preds": set()})
            continue
        m = re.match(r"^(?:the\s+)?(.+?)\s+(?:was|were|has|moved|shifted)\s+(.+)$", ol, flags=re.IGNORECASE)
        if not m:
            return None
        ent = m.group(1).strip()
        tail = m.group(2).lower()
        preds = set()
        if re.search(r"\bleft\b", tail):
            preds.add("LEFT")
        if re.search(r"\bright\b", tail):
            preds.add("RIGHT")
        if re.search(r"\b(towards|toward|closer)\b", tail):
            preds.add("TOWARD_CAM")
        if re.search(r"\b(away|further|farther)\b", tail):
            preds.add("AWAY_CAM")
        if re.search(r"\b(up|upward|higher)\b", tail):
            preds.add("UP")
        if re.search(r"\b(down|downward|lower)\b", tail):
            preds.add("DOWN")
        if not ent or not preds:
            return None
        parsed.append({"opt_idx": i, "entity": ent, "stationary": False, "preds": preds})
    if len(parsed) < 2:
        return None
    return parsed


def fast_compile_l1(pub: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Strict public-text fast compiler outputting validated L1 programs for unambiguous templates."""
    q = pub["question"].strip()
    ql = q.lower()
    opts = [o.strip() for o in pub["options_shuffled"]]
    opts_l = [o.lower() for o in opts]
    nf = int(pub["n_frames"])

    # 1. OpenGL Euler camera rotation
    if nf >= 2 and any(f"around the {ax} axis" in " ".join(opts_l) for ax in ("x", "y", "z")):
        prog = {
            "op": "CAM",
            "views": [1, nf],
            "origin": {"camera": 1},
            "target": {"camera": nf},
            "facing": {"mode": "CAMERA_AXES", "ref": {"camera": 1}, "cue": None},
            "test": "CAM_EULER",
        }
        ok, _ = validate_l1_program(prog, pub)
        if ok:
            return prog

    # 2. Pure ego camera motion / rotation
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
        is_rot = any(w in ql for w in ("rotat", "turn", "tilt")) or any(w in " ".join(opts_l) for w in ("rotat", "clockwise", "up", "down"))
        prog = {
            "op": "CAM",
            "views": [1, nf],
            "origin": {"camera": 1},
            "target": {"camera": nf},
            "facing": {"mode": "CAMERA_AXES", "ref": {"camera": 1}, "cue": None},
            "test": "CAM_ROTATION" if is_rot else "CAM_TRANSLATION",
        }
        ok, _ = validate_l1_program(prog, pub)
        if ok:
            return prog

    # 3. Camera-camera relative pose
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
        obs_c, tgt_c = (2, 1) if (re.search(r"relative to the (second|last|2nd) (photo|image)", ql) or re.search(r"relative to (photo|image) 2", ql)) else (1, nf)
        prog = {
            "op": "POSE",
            "views": sorted([obs_c, tgt_c]),
            "origin": {"camera": obs_c},
            "target": {"camera": tgt_c},
            "facing": {"mode": "CAMERA_AXES", "ref": {"camera": obs_c}, "cue": None},
            "test": "CAM_POSITION",
        }
        ok, _ = validate_l1_program(prog, pub)
        if ok:
            return prog

    # 4. SAT Dynamic object trajectory
    if nf >= 2 and "moved from their original" in ql:
        parsed_opts = parse_dyn_options(opts)
        if parsed_opts:
            first_ent = next((p for p in parsed_opts if not p["stationary"]), None)
            if first_ent:
                # Find option span cleanly
                src_idx = 1 + first_ent["opt_idx"]
                sp = find_span_exact(pub, first_ent["entity"], preferred_src=src_idx)
                if sp is not None:
                    prog = {
                        "op": "DYN",
                        "views": [1, nf],
                        "origin": {"camera": 1},
                        "target": {"kind": "ENTITY", "span": sp},
                        "facing": {"mode": "CAMERA_AXES", "ref": {"camera": 1}, "cue": None},
                        "test": "OBJECT_MOTION",
                    }
                    ok, _ = validate_l1_program(prog, pub)
                    if ok:
                        return prog

    # 5. SAT Single-view room_center facing camera ("standing in the centre of the room, facing the camera. is the X to my left or right?")
    m_rc = re.search(r"(centre|center) of the room.*facing (?:the )?camera[.,?\s]+is (?:the )?(.+?)\s+to (?:my|your) (?:left or right|right or left)", ql)
    if m_rc and set(opts_l) <= {"left", "right"}:
        sp_rc = find_span_exact(pub, m_rc.group(1), preferred_src=0)
        sp_tgt = find_span_exact(pub, m_rc.group(2).strip(), preferred_src=0)
        if sp_rc and sp_tgt:
            prog = {
                "op": "SECTOR",
                "views": [1],
                "origin": {"kind": "ROOM_CENTER", "span": sp_rc},
                "target": {"kind": "ENTITY", "span": sp_tgt},
                "facing": {"mode": "AT_CAMERA", "ref": {"camera": 1}, "cue": None},
                "test": "AZIMUTH",
            }
            ok, _ = validate_l1_program(prog, pub)
            if ok:
                return prog

    # 6. SAT goal_aim ("i need to go to the X. which direction should i rotate to face it?")
    m_ga = re.search(r"need to go to (?:the )?([^.?!]+)[.?!\s]+which direction should i (?:rotate|turn) to face", ql)
    if m_ga and set(opts_l) <= {"left", "right"}:
        sp_tgt = find_span_exact(pub, m_ga.group(1).strip(), preferred_src=0)
        if sp_tgt:
            prog = {
                "op": "SECTOR",
                "views": [1],
                "origin": {"camera": 1},
                "target": {"kind": "ENTITY", "span": sp_tgt},
                "facing": {"mode": "CAMERA_AXES", "ref": {"camera": 1}, "cue": None},
                "test": "AZIMUTH",
            }
            ok, _ = validate_l1_program(prog, pub)
            if ok:
                return prog

    # 7. SAT action_conseq ("i need to go to the X. if i turn left/right, will i be facing away from it?")
    m_ac = re.search(r"need to go to (?:the )?([^.?!]+)[.?!\s]+if i turn (left|right),?\s+will i be facing away", ql)
    if m_ac and set(opts_l) == {"yes", "no"}:
        sp_tgt = find_span_exact(pub, m_ac.group(1).strip(), preferred_src=0)
        sp_cue = find_span_exact(pub, m_ac.group(2).strip(), preferred_src=0)
        if sp_tgt and sp_cue:
            prog = {
                "op": "SECTOR",
                "views": [1],
                "origin": {"camera": 1},
                "target": {"kind": "ENTITY", "span": sp_tgt},
                "facing": {"mode": "EXPLICIT_TURN", "ref": {"camera": 1}, "cue": sp_cue},
                "test": "FRONT",
            }
            ok, _ = validate_l1_program(prog, pub)
            if ok:
                return prog

    return None


def parse_llm_l1_to_program(raw_text: str, pub: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], str]:
    """Compile LLM JSON output (with verbatim text phrases) into exact span-backed L1 schema
    and validate strictly through validate_l1_program.
    """
    try:
        obj = strict_json_loads(raw_text)
    except Exception as e:
        return None, f"L1_JSON_PARSE_ERROR:{e}"
    if not isinstance(obj, dict):
        return None, "L1_NOT_OBJECT"

    op = obj.get("op")
    if op == "UNK":
        prog = {
            "op": "UNK",
            "views": [],
            "origin": None,
            "target": None,
            "facing": {"mode": "NONE", "ref": None, "cue": None},
            "test": "NONE",
        }
        ok, why = validate_l1_program(prog, pub)
        return (prog if ok else None), why

    def _conv_ref(r: Any) -> Optional[Dict[str, Any]]:
        if r is None:
            return None
        if isinstance(r, dict) and set(r.keys()) == {"camera"}:
            return {"camera": r["camera"]}
        if isinstance(r, dict) and set(r.keys()) == {"kind", "span"}:
            return r
        if isinstance(r, dict) and "text" in r:
            kind = r.get("kind", "ENTITY")
            if kind not in VALID_REF_KINDS:
                return None
            sp = find_span_exact(pub, str(r["text"]), preferred_src=r.get("src"))
            if sp is None:
                return None
            return {"kind": kind, "span": sp}
        return None

    # Allow canonical views list
    views = obj.get("views", [])
    origin = _conv_ref(obj.get("origin")) if obj.get("origin") is not None else None
    raw_tgt = obj.get("target")
    target = "OPTIONS" if raw_tgt == "OPTIONS" else (_conv_ref(raw_tgt) if raw_tgt is not None else None)
    f_in = obj.get("facing")
    if not isinstance(f_in, dict):
        return None, "L1_MISSING_FACING"
    f_ref = _conv_ref(f_in.get("ref")) if f_in.get("ref") is not None else None
    cue_in = f_in.get("cue")
    f_cue = cue_in if isinstance(cue_in, dict) and set(cue_in.keys()) == {"src", "start", "end"} else (
        find_span_exact(pub, str(cue_in), preferred_src=0) if isinstance(cue_in, str) and cue_in.strip() else None
    )
    prog = {
        "op": op,
        "views": views,
        "origin": origin,
        "target": target,
        "facing": {"mode": f_in.get("mode", "NONE"), "ref": f_ref, "cue": f_cue},
        "test": obj.get("test", "NONE"),
    }
    ok, why = validate_l1_program(prog, pub)
    if not ok:
        return None, f"L1_SEMANTIC_REJECT:{why}"
    return prog, "OK"


# =====================================================================
# L2: Atomic Single-Frame Single-Phrase BBox_2d Grounder + Cache Keys
# =====================================================================
def canonical_phrase(s: str) -> str:
    return " ".join((s or "").strip().lower().split())


def atomic_request_key(frame_hash: str, phrase: str, adapter_family: str, preproc_ver: str = "p1", prompt_ver: str = "bbox2d_v1") -> str:
    payload = f"{frame_hash}|{canonical_phrase(phrase)}|{adapter_family}|{preproc_ver}|{prompt_ver}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def bbox_1000_to_orig_px(box1000: Sequence[float], orig_w: int, orig_h: int) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in box1000]
    return [x1 * orig_w / 1000.0, y1 * orig_h / 1000.0, x2 * orig_w / 1000.0, y2 * orig_h / 1000.0]


def parse_atomic_bbox_response(raw_text: str, adapter_family: str = "qwen") -> Dict[str, Any]:
    """Parse the atomic bbox_2d response for a single phrase and frame.
    - Strip at most one enclosing code fence and parse the full remaining string with strict_json_loads.
    - Accepts JSON array of {"bbox_2d": [x1,y1,x2,y2], "label": str} in [0, 1000], x1 < x2, y1 < y2.
    - Returns status in {"FOUND", "MULTIPLE_CANDIDATES", "REPORTED_ABSENT", "REJECTED"}.
    """
    try:
        data = strict_json_loads(raw_text)
    except Exception as e:
        return {"status": "REJECTED", "boxes_1000": [], "labels": [], "reason": f"json_error:{e}"}

    if not isinstance(data, list):
        return {"status": "REJECTED", "boxes_1000": [], "labels": [], "reason": "not_json_array"}
    if len(data) == 0:
        return {"status": "REPORTED_ABSENT", "boxes_1000": [], "labels": [], "reason": "empty_array"}

    boxes = []
    labels = []
    for item in data:
        if not isinstance(item, dict) or set(item.keys()) != {"bbox_2d", "label"}:
            return {"status": "REJECTED", "boxes_1000": [], "labels": [], "reason": "invalid_item_keys"}
        lbl = item["label"]
        if not isinstance(lbl, str) or not lbl.strip():
            return {"status": "REJECTED", "boxes_1000": [], "labels": [], "reason": "invalid_label"}
        bb = item["bbox_2d"]
        if not isinstance(bb, list) or len(bb) != 4:
            return {"status": "REJECTED", "boxes_1000": [], "labels": [], "reason": "invalid_bbox_len"}
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in bb):
            return {"status": "REJECTED", "boxes_1000": [], "labels": [], "reason": "non_finite_or_bool_coord"}
        x1, y1, x2, y2 = [float(v) for v in bb]
        if not (0.0 <= x1 < x2 <= 1000.0 and 0.0 <= y1 < y2 <= 1000.0):
            return {"status": "REJECTED", "boxes_1000": [], "labels": [], "reason": "out_of_bounds_or_non_pos_area"}
        boxes.append([x1, y1, x2, y2])
        labels.append(lbl.strip())

    st = "FOUND" if len(boxes) == 1 else "MULTIPLE_CANDIDATES"
    return {"status": st, "boxes_1000": boxes, "labels": labels, "reason": "OK"}


def verify_scene_fusion_contract(
    pub_frame_hashes: Sequence[str],
    obs_frames: Sequence[Dict[str, Any]],
    geom: Dict[str, Any],
) -> None:
    """Validate frame indices, raw image hashes, original sizes, and crop affine consistency."""
    M = len(pub_frame_hashes)
    if len(geom["frame_hashes"]) != M or len(obs_frames) != M:
        raise ValueError(f"Frame count mismatch: pub={M}, obs={len(obs_frames)}, geom={len(geom['frame_hashes'])}")
    for f in range(M):
        gh = str(geom["frame_hashes"][f])
        oh = str(obs_frames[f]["frame_hash"])
        if gh != pub_frame_hashes[f] or oh != pub_frame_hashes[f]:
            raise ValueError(f"Hash mismatch at frame {f}: pub={pub_frame_hashes[f]} obs={oh} geom={gh}")
        if tuple(obs_frames[f]["orig_wh"]) != tuple(int(x) for x in geom["orig_wh"][f]):
            raise ValueError(f"orig_wh mismatch at frame {f}: {obs_frames[f]['orig_wh']} vs {tuple(geom['orig_wh'][f])}")
        if "crop_box" in obs_frames[f] and "crop_box" in geom:
            if tuple(obs_frames[f]["crop_box"]) != tuple(geom["crop_box"][f]):
                raise ValueError(f"crop_box mismatch at frame {f}")
        if "A_preproc" in obs_frames[f]:
            if not np.allclose(np.asarray(obs_frames[f]["A_preproc"], dtype=np.float64), np.asarray(geom["A_preproc"][f], dtype=np.float64), atol=1e-6):
                raise ValueError(f"A_preproc mismatch at frame {f}")


# =====================================================================
# L3: Candidate 3D Lifting, Multi-Binding Unanimous Evaluator & Guards
# =====================================================================
def lift_box_candidates(
    px_box: Sequence[float],
    frame_idx: int,
    orig_wh: Tuple[int, int],
    A_preproc: np.ndarray,
    local_pts_128: np.ndarray,
    conf_128: np.ndarray,
    Q_c2w: np.ndarray,
    C_w: np.ndarray,
    instance_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Lift inner 60% of px_box into 3D world coordinates. If strongly bimodal depth clusters exist
    without cross-view disambiguation, return both depth-layer hypotheses.
    """
    x1, y1, x2, y2 = [float(v) for v in px_box]
    ow, oh = float(orig_wh[0]), float(orig_wh[1])
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    hw, hh = 0.30 * (x2 - x1), 0.30 * (y2 - y1)
    u1_o, u2_o = max(0.0, cx - hw), min(ow - 1.0, cx + hw)
    v1_o, v2_o = max(0.0, cy - hh), min(oh - 1.0, cy + hh)

    scale_128 = 127.0 / 517.0
    p1 = A_preproc @ np.array([u1_o, v1_o, 1.0], dtype=np.float64)
    p2 = A_preproc @ np.array([u2_o, v2_o, 1.0], dtype=np.float64)
    gx1 = max(0, min(127, int(math.floor(min(p1[0], p2[0]) * scale_128))))
    gx2 = max(gx1 + 1, min(128, int(math.ceil(max(p1[0], p2[0]) * scale_128)) + 1))
    gy1 = max(0, min(127, int(math.floor(min(p1[1], p2[1]) * scale_128))))
    gy2 = max(gy1 + 1, min(128, int(math.ceil(max(p1[1], p2[1]) * scale_128)) + 1))

    patch_lp = local_pts_128[gy1:gy2, gx1:gx2].reshape(-1, 3).astype(np.float64)
    patch_cf = conf_128[gy1:gy2, gx1:gx2].reshape(-1).astype(np.float64)
    valid = np.all(np.isfinite(patch_lp), axis=-1) & (patch_lp[:, 2] > 1e-4)
    if valid.sum() < 2:
        return []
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
    eps_base = max(0.02, 0.5 * iqr)

    # Keep both depth layers so the evaluator can detect conflicting predictions.
    if len(zs) >= 10 and (q85 - q15) > 0.65 * max(0.1, z_med):
        lo_m = zs <= z_med
        hi_m = zs > z_med
        if lo_m.sum() >= 3 and hi_m.sum() >= 3:
            out = []
            for layer_idx, m in enumerate((lo_m, hi_m)):
                Xc = np.median(pts_c[m], axis=0)
                Xw = np.asarray(Q_c2w, dtype=np.float64) @ Xc + np.asarray(C_w, dtype=np.float64)
                out.append({
                    "frame_idx": frame_idx,
                    "layer": layer_idx,
                    "Xc": Xc,
                    "Xw": Xw,
                    "eps": eps_base,
                    "instance_id": instance_id,
                    "px_box": list(px_box),
                })
            return out

    Xc = np.median(pts_c, axis=0)
    Xw = np.asarray(Q_c2w, dtype=np.float64) @ Xc + np.asarray(C_w, dtype=np.float64)
    return [{
        "frame_idx": frame_idx,
        "layer": 0,
        "Xc": Xc,
        "Xw": Xw,
        "eps": eps_base,
        "instance_id": instance_id,
        "px_box": list(px_box),
    }]


def _option_target_az_and_check_complete(options: Sequence[str]) -> Tuple[List[Tuple[int, Optional[float]]], bool]:
    """Parse all option azimuths and reject the set if any option cannot be mapped."""
    parsed = []
    from atlas3d_v2.step1b_factorized_eval import _option_target_azimuth_deg
    for i, o in enumerate(options):
        parsed.append((i, _option_target_azimuth_deg(o)))
    all_ok = all(az is not None for _, az in parsed)
    return parsed, all_ok


def eval_l1_program_on_scene(
    pub: Dict[str, Any],
    prog: Optional[Dict[str, Any]],
    geom: Dict[str, Any],
    cand_boxes_by_key: Dict[Tuple[int, str], List[Dict[str, Any]]],
    native_pred: Optional[int],
    Q_override: Optional[Sequence[np.ndarray]] = None,
    C_override: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, Any]:
    """Evaluate a typed query with grounded 3D candidates and a required native fallback.
    Raise ValueError for a missing native prediction and abstain on ambiguous or missing bindings.
    """
    if native_pred is None:
        raise ValueError("Missing native_pred baseline (refusing silent default A)")

    fallback = {
        "pred": int(native_pred),
        "adopted": False,
        "op": prog.get("op", "UNK") if isinstance(prog, dict) else "UNK",
        "status": "FALLBACK_NATIVE",
        "raw_geom_state": None,
    }
    if not isinstance(prog, dict) or prog.get("op") == "UNK":
        return fallback
    ok, why = validate_l1_program(prog, pub)
    if not ok:
        return dict(fallback, status=f"REJECT_L1:{why}")

    Q_list = [np.asarray(q, dtype=np.float64) for q in (Q_override if Q_override is not None else geom["Q_c2w"])]
    C_list = [np.asarray(c, dtype=np.float64) for c in (C_override if C_override is not None else geom["C_w"])]
    M = len(Q_list)
    sc = max(1e-4, float(geom["scene_scale"][0]) if np.ndim(geom["scene_scale"]) > 0 else float(geom["scene_scale"]))
    opts = pub["options_shuffled"]
    op = prog["op"]

    from atlas3d_v2.step1b_factorized_eval import (
        _ang_diff_deg,
        _heading_from_ref_rel,
        score_cam_motion_options,
        score_euler_gl_options,
    )

    # ---- OP 1: CAM ----
    if op == "CAM":
        i1 = int(prog["origin"]["camera"]) - 1
        i2 = int(prog["target"]["camera"]) - 1
        cm = op_cam_motion(Q_list[i1], C_list[i1], Q_list[i2], C_list[i2], scene_scale=sc)
        raw_state = {
            "op": "CAM",
            "frame_pair": [i1 + 1, i2 + 1],
            "d_right": float(cm["d_right"]),
            "d_up": float(cm["d_up"]),
            "d_fwd": float(cm["d_fwd"]),
            "yaw_deg": None if cm["yaw_deg"] is None else float(cm["yaw_deg"]),
            "pitch_deg": float(cm["pitch_deg"]),
            "roll_deg": float(cm["roll_deg"]),
            "rot_geodesic_deg": float(cm["rot_geodesic_deg"]),
        }
        if prog["test"] == "CAM_EULER":
            sc_eu = score_euler_gl_options(np.array(cm["R_rel_in_c1"]), opts)
            if sc_eu is not None:
                return {"pred": sc_eu[0], "adopted": True, "op": "CAM", "status": "OK_CAM_EULER", "raw_geom_state": raw_state}
            return dict(fallback, status="FALLBACK_EULER_AMBIG")
        # Use eight-way translation directions if every option maps to an azimuth.
        parsed_az, all_az = _option_target_az_and_check_complete(opts)
        if prog["test"] == "CAM_TRANSLATION" and all_az and math.hypot(cm["d_right"], cm["d_fwd"]) > 0.03:
            az_move = math.degrees(math.atan2(cm["d_right"], cm["d_fwd"]))
            diffs = sorted((_ang_diff_deg(az_move, t_az), oi) for oi, t_az in parsed_az)
            if diffs[1][0] - diffs[0][0] >= 8.0:
                return {"pred": diffs[0][1], "adopted": True, "op": "CAM", "status": "OK_CAM_TRANS_AZ", "raw_geom_state": raw_state}
        res = score_cam_motion_options(cm, opts)
        if res is not None:
            return {"pred": res[0], "adopted": True, "op": "CAM", "status": "OK_CAM", "raw_geom_state": raw_state}
        return dict(fallback, status="FALLBACK_CAM_UNSCORED")

    # ---- OP 2: POSE ----
    if op == "POSE":
        i1 = int(prog["origin"]["camera"]) - 1
        i2 = int(prog["target"]["camera"]) - 1
        rp = op_rel_pose_frame(Q_list[i1], C_list[i1], Q_list[i2], C_list[i2])
        az = rp["pos_c2_in_c1_az_deg"] if prog["test"] == "CAM_POSITION" else rp["heading_c2_in_c1_az_deg"]
        if az is None:
            return dict(fallback, status="FALLBACK_POSE_UNDEFINED_AZ")
        parsed_az, all_az = _option_target_az_and_check_complete(opts)
        if not all_az:
            return dict(fallback, status="REJECT_INCOMPLETE_AZ_OPTIONS")
        diffs = sorted((_ang_diff_deg(az, t_az), oi) for oi, t_az in parsed_az)
        if diffs[1][0] - diffs[0][0] >= 6.0:
            raw_state = {
                "op": "POSE",
                "observer_cam": i1 + 1,
                "target_cam": i2 + 1,
                "target_az_deg_in_observer": float(az),
                "heading_az_deg_in_observer": None if rp["heading_c2_in_c1_az_deg"] is None else float(rp["heading_c2_in_c1_az_deg"]),
                "dist_scene_units": float(rp["dist"] / sc),
            }
            return {"pred": diffs[0][1], "adopted": True, "op": "POSE", "status": "OK_POSE", "raw_geom_state": raw_state}
        return dict(fallback, status="FALLBACK_POSE_TIE")

    def _lift_ref_candidates(ref: Dict[str, Any], frames_prefer: Optional[Sequence[int]] = None) -> List[List[Dict[str, Any]]]:
        """Return list of per-frame candidate point hypotheses for a grounded entity span."""
        phrase = deref_span(pub, ref["span"])
        key_ph = canonical_phrase(phrase or "")
        fr_list = list(frames_prefer) if frames_prefer is not None else list(range(M))
        all_hyps = []
        for f in fr_list:
            for c_item in cand_boxes_by_key.get((f, key_ph), []):
                hyps = lift_box_candidates(
                    c_item["px_box"],
                    f,
                    tuple(int(x) for x in geom["orig_wh"][f]),
                    geom["A_preproc"][f],
                    geom["local_pts_128"][f],
                    geom["conf_128"][f],
                    Q_list[f],
                    C_list[f],
                    instance_id=c_item.get("instance_id"),
                )
                all_hyps.extend(hyps)
        return all_hyps

    # ---- OP 5: DYN ----
    if op == "DYN":
        f1, f2 = int(prog["views"][0]) - 1, int(prog["views"][1]) - 1
        d_opts = parse_dyn_options(opts)
        if not d_opts:
            return dict(fallback, status="FALLBACK_DYN_UNPARSEABLE_OPTS")
        ent_phrases = sorted({canonical_phrase(p["entity"]) for p in d_opts if not p["stationary"]})
        if len(ent_phrases) != 1:
            return dict(fallback, status="FALLBACK_DYN_MULTI_ENTITY_UNSUPPORTED")
        ph = ent_phrases[0]
        h1_list = [h for c in cand_boxes_by_key.get((f1, ph), []) for h in lift_box_candidates(c["px_box"], f1, tuple(int(x) for x in geom["orig_wh"][f1]), geom["A_preproc"][f1], geom["local_pts_128"][f1], geom["conf_128"][f1], Q_list[f1], C_list[f1], instance_id=c.get("instance_id"))]
        h2_list = [h for c in cand_boxes_by_key.get((f2, ph), []) for h in lift_box_candidates(c["px_box"], f2, tuple(int(x) for x in geom["orig_wh"][f2]), geom["A_preproc"][f2], geom["local_pts_128"][f2], geom["conf_128"][f2], Q_list[f2], C_list[f2], instance_id=c.get("instance_id"))]
        if not h1_list or not h2_list:
            return dict(fallback, status="FALLBACK_DYN_MISSING_ENDPOINT_BOX")

        # Evaluate feasible pairs with matching known instance IDs and adopt only if the winners agree.
        winners = set()
        rep_state = None
        feasible_pairs = 0
        for h1 in h1_list:
            for h2 in h2_list:
                if h1["instance_id"] is not None and h2["instance_id"] is not None and h1["instance_id"] != h2["instance_id"]:
                    continue
                feasible_pairs += 1
                dyn = op_dynamic_obj_traj(h1["Xc"], h2["Xc"], Q_list[f1], C_list[f1], Q_list[f2], C_list[f2], scene_scale=sc)
                if dyn["status"] != "OK":
                    return dict(fallback, status="FALLBACK_DYN_OP_ERR")
                # Radial distance change relative to camera 1 is ||P2 - C1|| - ||P1 - C1||.
                d_radial = (float(np.linalg.norm(h2["Xw"] - C_list[f1])) - float(np.linalg.norm(h1["Xw"] - C_list[f1]))) / sc
                dr, du, df = float(dyn["d_right_in_c1"]), float(dyn["d_up_in_c1"]), float(dyn["d_fwd_in_c1"])
                dnorm = float(dyn["d_obj_norm"])
                scores = []
                for do in d_opts:
                    if do["stationary"]:
                        scores.append(0.18 - dnorm * 3.0)
                        continue
                    s_val = 0.0
                    for p_tok in do["preds"]:
                        if p_tok == "RIGHT": s_val += dr * 4.0
                        elif p_tok == "LEFT": s_val += -dr * 4.0
                        elif p_tok == "TOWARD_CAM": s_val += -d_radial * 4.0
                        elif p_tok == "AWAY_CAM": s_val += d_radial * 4.0
                        elif p_tok == "UP": s_val += du * 3.0
                        elif p_tok == "DOWN": s_val += -du * 3.0
                    scores.append(s_val)
                order = np.argsort(scores)[::-1]
                if float(scores[order[0]] - scores[order[1]]) < 0.06:
                    return dict(fallback, status="FALLBACK_DYN_LOW_MARGIN")
                winners.add(int(order[0]))
                if rep_state is None:
                    rep_state = {
                        "op": "DYN",
                        "entity": ph,
                        "frames": [f1 + 1, f2 + 1],
                        "d_right_in_c1": dr,
                        "d_up_in_c1": du,
                        "d_fwd_in_c1": df,
                        "d_radial_to_c1": d_radial,
                        "d_obj_norm": dnorm,
                    }
        if feasible_pairs == 0 or len(winners) != 1:
            return dict(fallback, status="AMBIGUOUS_DYN_CANDIDATES")
        return {"pred": next(iter(winners)), "adopted": True, "op": "DYN", "status": "OK_DYN", "raw_geom_state": rep_state}

    # ---- OP 3: SECTOR ----
    if op == "SECTOR":
        up_world = -Q_list[0] @ np.array([0.0, 1.0, 0.0])
        fmode = prog["facing"]["mode"]
        origin = prog["origin"]
        target = prog["target"]

        # 3A: EXPLICIT_TURN ("need to go to X. if i turn left/right, will i be facing away?")
        if fmode == "EXPLICIT_TURN" and _is_cam_ref(facing_ref := prog["facing"]["ref"]) and isinstance(target, dict):
            ci = int(facing_ref["camera"]) - 1
            turn_dir = _parse_dir_word_from_text(deref_span(pub, prog["facing"]["cue"]) or "")
            t_hyps = _lift_ref_candidates(target)
            if not t_hyps:
                return dict(fallback, status="FALLBACK_TURN_MISSING_TARGET")
            u_cam = -Q_list[ci] @ np.array([0.0, 1.0, 0.0])
            g_cam = Q_list[ci] @ np.array([0.0, 0.0, 1.0])
            b = np.cross(g_cam, u_cam)
            r_cam = b / max(1e-9, float(np.linalg.norm(b)))
            f_after_turn = -r_cam if turn_dir == "LEFT" else r_cam
            winners = set()
            rep_state = None
            for th in t_hyps:
                sec = op_anchor_sector(C_list[ci], th["Xw"], f_after_turn, u_cam, HeadingSource.EXPLICIT_PROMPT_TURN)
                if sec["az_deg"] is None:
                    return dict(fallback, status="FALLBACK_TURN_ORIGIN_DISK")
                # Facing away iff |az_deg| > 90 + margin (strictly backward half-space)
                if abs(abs(sec["az_deg"]) - 90.0) < 6.0:
                    return dict(fallback, status="FALLBACK_TURN_NEAR_BOUNDARY")
                is_away = abs(sec["az_deg"]) > 90.0
                yes_idx = next(i for i, o in enumerate(opts) if o.lower().strip() == "yes")
                no_idx = next(i for i, o in enumerate(opts) if o.lower().strip() == "no")
                winners.add(yes_idx if is_away else no_idx)
                if rep_state is None:
                    rep_state = {"op": "SECTOR_EXPLICIT_TURN", "turn": turn_dir, "az_deg_after_turn": float(sec["az_deg"])}
            if len(winners) != 1:
                return dict(fallback, status="AMBIGUOUS_TURN_CANDIDATES")
            return {"pred": next(iter(winners)), "adopted": True, "op": "SECTOR", "status": "OK_EXPLICIT_TURN", "raw_geom_state": rep_state}

        # 3B. Depth-independent left/right test for an observer at room center facing the camera.
        if isinstance(origin, dict) and origin.get("kind") == "ROOM_CENTER" and fmode == "AT_CAMERA":
            ci = int(prog["facing"]["ref"]["camera"]) - 1
            t_hyps = _lift_ref_candidates(target)
            if not t_hyps:
                return dict(fallback, status="FALLBACK_RC_MISSING_TARGET")
            f_cam = Q_list[ci] @ np.array([0.0, 0.0, 1.0])
            u_cam = -Q_list[ci] @ np.array([0.0, 1.0, 0.0])
            # The observer faces -f_cam, so r_obs = normalize((-f_cam) x u_cam), independent of ray depth.
            r_obs_raw = np.cross(-f_cam, u_cam)
            rn = float(np.linalg.norm(r_obs_raw))
            if rn < 1e-6:
                return dict(fallback, status="HEADING_DEGENERATE")
            r_obs = r_obs_raw / rn
            winners = set()
            rep_state = None
            for th in t_hyps:
                pr = float(r_obs @ (th["Xw"] - C_list[ci])) / sc
                if abs(pr) < 0.04:
                    return dict(fallback, status="FALLBACK_RC_NEAR_AXIS")
                side = "right" if pr > 0 else "left"
                win = next((i for i, o in enumerate(opts) if o.lower().strip() == side), None)
                if win is None:
                    return dict(fallback, status="FALLBACK_RC_OPT_MISMATCH")
                winners.add(win)
                if rep_state is None:
                    rep_state = {"op": "SECTOR_ROOM_CENTER_FACING_CAM", "observer_right_proj": pr}
            if len(winners) != 1:
                return dict(fallback, status="AMBIGUOUS_RC_CANDIDATES")
            return {"pred": next(iter(winners)), "adopted": True, "op": "SECTOR", "status": "OK_ROOM_CENTER_RAY", "raw_geom_state": rep_state}

        # 3C: Camera Observer -> Options ("which object is on your right/left?")
        if _is_cam_ref(origin) and target == "OPTIONS":
            ci = int(origin["camera"]) - 1
            from atlas3d_v2.step1b_factorized_eval import _option_target_azimuth_deg
            q_az = _option_target_azimuth_deg(prog["test"])
            if q_az is None:
                return dict(fallback, status="FALLBACK_CAM_OPTS_DIR")
            f_cam = Q_list[ci] @ np.array([0.0, 0.0, 1.0])
            u_cam = -Q_list[ci] @ np.array([0.0, 1.0, 0.0])
            opt_hyps: List[List[Dict[str, Any]]] = []
            for oi, o_txt in enumerate(opts):
                sp_o = find_span_exact(pub, o_txt, preferred_src=1 + oi)
                if sp_o is None:
                    return dict(fallback, status="FALLBACK_CAM_OPTS_SPAN")
                hyps = _lift_ref_candidates({"kind": "ENTITY", "span": sp_o})
                if not hyps:
                    # Require localization for every option before comparing candidate bindings.
                    return dict(fallback, status="FALLBACK_CAM_OPTS_MISSING_CAND")
                opt_hyps.append(hyps)
            # Enumerate at most 32 combinations of feasible candidate bindings.
            combos = list(product(*opt_hyps))[:32]
            winners = set()
            rep_state = None
            for comb in combos:
                # L3 mutual-exclusion collapse check if instance_ids exist
                insts = [h["instance_id"] for h in comb if h["instance_id"] is not None]
                if len(set(insts)) != len(insts):
                    return dict(fallback, status="ROLE_COLLAPSE")
                errs = []
                r_map = {}
                for oi, h in enumerate(comb):
                    sec = op_anchor_sector(C_list[ci], h["Xw"], f_cam, u_cam, HeadingSource.CAMERA_AXIS)
                    if sec["az_deg"] is None:
                        return dict(fallback, status="FALLBACK_CAM_OPTS_ORIGIN")
                    errs.append((_ang_diff_deg(sec["az_deg"], q_az), oi))
                    r_map[opts[oi]] = float(sec["az_deg"])
                errs.sort()
                if errs[1][0] - errs[0][0] < 8.0:
                    return dict(fallback, status="FALLBACK_CAM_OPTS_LOW_MARGIN")
                winners.add(errs[0][1])
                if rep_state is None:
                    rep_state = {"op": "SECTOR_CAM_OPTIONS", "observer_cam": ci + 1, "query_test": prog["test"], "candidate_az_deg": r_map}
            if len(winners) != 1:
                return dict(fallback, status="AMBIGUOUS_CAM_OPTS")
            return {"pred": next(iter(winners)), "adopted": True, "op": "SECTOR", "status": "OK_CAM_OPTS", "raw_geom_state": rep_state}

        # 3D: Camera Observer -> Single Target Entity
        if _is_cam_ref(origin) and _is_ent_ref(target):
            ci = int(origin["camera"]) - 1
            t_hyps = _lift_ref_candidates(target)
            if not t_hyps:
                return dict(fallback, status="FALLBACK_CAM_OBJ_MISSING_TGT")
            parsed_az, all_az = _option_target_az_and_check_complete(opts)
            if not all_az:
                return dict(fallback, status="REJECT_INCOMPLETE_AZ_OPTIONS")
            f_cam = Q_list[ci] @ np.array([0.0, 0.0, 1.0])
            u_cam = -Q_list[ci] @ np.array([0.0, 1.0, 0.0])
            winners = set()
            rep_state = None
            for th in t_hyps:
                sec = op_anchor_sector(C_list[ci], th["Xw"], f_cam, u_cam, HeadingSource.CAMERA_AXIS)
                if sec["az_deg"] is None:
                    return dict(fallback, status="FALLBACK_CAM_OBJ_ORIGIN")
                diffs = sorted((_ang_diff_deg(sec["az_deg"], t_az), oi) for oi, t_az in parsed_az)
                if diffs[1][0] - diffs[0][0] < 6.0:
                    return dict(fallback, status="FALLBACK_CAM_OBJ_TIE")
                winners.add(diffs[0][1])
                if rep_state is None:
                    rep_state = {"op": "SECTOR_CAM_OBJ", "observer_cam": ci + 1, "az_deg": float(sec["az_deg"]), "pr": float(sec["pr"]) / sc, "pf": float(sec["pf"]) / sc}
            if len(winners) != 1:
                return dict(fallback, status="AMBIGUOUS_CAM_OBJ")
            return {"pred": next(iter(winners)), "adopted": True, "op": "SECTOR", "status": "OK_CAM_OBJ", "raw_geom_state": rep_state}

        # 3E: Entity Observer -> Entity Target with TOWARD_ENTITY Reference Anchor
        if _is_ent_ref(origin) and _is_ent_ref(target) and fmode == "TOWARD_ENTITY":
            ref_ent = prog["facing"]["ref"]
            rel_word = _parse_dir_word_from_text(deref_span(pub, prog["facing"]["cue"]) or "")
            o_hyps = _lift_ref_candidates(origin)
            t_hyps = _lift_ref_candidates(target)
            r_hyps = _lift_ref_candidates(ref_ent)
            if not (o_hyps and t_hyps and r_hyps):
                return dict(fallback, status="FALLBACK_OBJ_OBJ_MISSING_SLOT")
            parsed_az, all_az = _option_target_az_and_check_complete(opts)
            if not all_az:
                return dict(fallback, status="REJECT_INCOMPLETE_AZ_OPTIONS")
            combos = list(product(o_hyps, t_hyps, r_hyps))[:32]
            winners = set()
            rep_state = None
            for oh, th, rh in combos:
                insts = [h["instance_id"] for h in (oh, th, rh) if h["instance_id"] is not None]
                if len(set(insts)) != len(insts):
                    return dict(fallback, status="ROLE_COLLAPSE")
                h_vec = _heading_from_ref_rel(oh["Xw"], rh["Xw"], up_world, str(rel_word))
                if h_vec is None:
                    return dict(fallback, status="HEADING_DEGENERATE")
                sec = op_anchor_sector(oh["Xw"], th["Xw"], h_vec, up_world, HeadingSource.DIRECTED_PART_ENDPOINTS)
                if sec["az_deg"] is None:
                    return dict(fallback, status="FALLBACK_OBJ_OBJ_ORIGIN")
                diffs = sorted((_ang_diff_deg(sec["az_deg"], t_az), oi) for oi, t_az in parsed_az)
                if diffs[1][0] - diffs[0][0] < 8.0:
                    return dict(fallback, status="FALLBACK_OBJ_OBJ_TIE")
                winners.add(diffs[0][1])
                if rep_state is None:
                    rep_state = {"op": "SECTOR_OBJ_OBJ", "az_deg": float(sec["az_deg"]), "pr": float(sec["pr"]) / sc, "pf": float(sec["pf"]) / sc}
            if len(winners) != 1:
                return dict(fallback, status="AMBIGUOUS_OBJ_OBJ")
            return {"pred": next(iter(winners)), "adopted": True, "op": "SECTOR", "status": "OK_OBJ_OBJ", "raw_geom_state": rep_state}

    # ---- OP 4: DIST ----
    if op == "DIST" and prog["target"] == "OPTIONS":
        origin = prog["origin"]
        want_farther = (prog["test"] == "FARTHEST")
        if _is_cam_ref(origin):
            ci = int(origin["camera"]) - 1
            o_hyps = [{"Xw": C_list[ci], "instance_id": f"cam:{ci+1}"}]
        elif _is_ent_ref(origin):
            o_hyps = _lift_ref_candidates(origin)
        else:
            o_hyps = []
        if not o_hyps:
            return dict(fallback, status="FALLBACK_DIST_MISSING_ORIGIN")
        cand_lists = []
        for oi, o_txt in enumerate(opts):
            sp_o = find_span_exact(pub, o_txt, preferred_src=1 + oi)
            if sp_o is None:
                return dict(fallback, status="FALLBACK_DIST_OPT_SPAN")
            hyps = _lift_ref_candidates({"kind": "ENTITY", "span": sp_o})
            if not hyps:
                return dict(fallback, status="FALLBACK_DIST_MISSING_CAND")
            cand_lists.append(hyps)
        combos = list(product(o_hyps, *cand_lists))[:32]
        winners = set()
        rep_state = None
        for comb in combos:
            oh = comb[0]
            c_pts = comb[1:]
            insts = [h["instance_id"] for h in comb if h["instance_id"] is not None]
            if len(set(insts)) != len(insts):
                return dict(fallback, status="ROLE_COLLAPSE")
            ds = [float(np.linalg.norm(h["Xw"] - oh["Xw"])) / sc for h in c_pts]
            order = np.argsort(ds)
            best_i = int(order[-1] if want_farther else order[0])
            second_i = int(order[-2] if want_farther else order[1])
            if abs(ds[best_i] - ds[second_i]) < 0.05:
                return dict(fallback, status="FALLBACK_DIST_TIE")
            winners.add(best_i)
            if rep_state is None:
                rep_state = {"op": "DIST", "test": prog["test"], "dists_scene_units": {opts[i]: ds[i] for i in range(len(opts))}}
        if len(winners) != 1:
            return dict(fallback, status="AMBIGUOUS_DIST")
        return {"pred": next(iter(winners)), "adopted": True, "op": "DIST", "status": "OK_DIST", "raw_geom_state": rep_state}

    return fallback


# =====================================================================
# Strict Paired & Cluster-Level Statistics + Pre-Gold Seal Verification
# =====================================================================
def canonical_same_evidence_payload(geom_state: Dict[str, Any]) -> str:
    """Exact high-precision canonical serialization shared by both consumers."""
    return json.dumps(geom_state, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def same_evidence_payload_sha256(geom_state: Optional[Dict[str, Any]]) -> Optional[str]:
    if geom_state is None:
        return None
    return hashlib.sha256(canonical_same_evidence_payload(geom_state).encode("utf-8")).hexdigest()


def verify_seal_and_completeness(
    expected_qids: Sequence[str],
    arm_paths: Sequence[str],
    arm_names_required: Sequence[str],
    seal_sha_map: Dict[str, str],
) -> None:
    """Verify SHA-256 digests and unique, complete question ID coverage before loading gold labels."""
    for p, expected_sha in seal_sha_map.items():
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing sealed file: {p}")
        got = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if got != expected_sha:
            raise RuntimeError(f"Seal SHA-256 mismatch for {p}: expected {expected_sha}, got {got}")

    by_arm: Dict[str, List[str]] = defaultdict(list)
    for p in arm_paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    by_arm[r["arm"]].append(str(r.get("question_id", r["scene_id"])))

    exp_set = set(str(q) for q in expected_qids)
    for arm in arm_names_required:
        got_list = by_arm.get(arm, [])
        if len(got_list) != len(set(got_list)):
            raise RuntimeError(f"Duplicate question_id detected in arm {arm}")
        if set(got_list) != exp_set:
            missing = sorted(exp_set - set(got_list))[:5]
            raise RuntimeError(f"Incomplete arm {arm}: missing {len(exp_set - set(got_list))} UIDs (sample {missing})")


def cluster_sign_flip_exact(cluster_diffs: Sequence[float]) -> Dict[str, Any]:
    """Compute a one-sided paired sign-flip test over independent clusters.

    Drop zero differences. Enumerate small sets exactly, use exact McNemar for
    unit differences, and use Monte Carlo sign flips for larger nonbinary sets.
    """
    nz = [float(d) for d in cluster_diffs if abs(float(d)) > 1e-12]
    m = len(nz)
    if m == 0:
        return {"n_nonzero_clusters": 0, "obs_sum": 0.0, "p_one_sided_gt": 1.0}
    obs = sum(nz)
    if m <= 20:
        # Exact enumeration over 2^m sign flips
        ge = 0
        total = 1 << m
        for mask in range(total):
            s = sum(nz[i] if ((mask >> i) & 1) == 0 else -nz[i] for i in range(m))
            if s >= obs - 1e-12:
                ge += 1
        return {"n_nonzero_clusters": m, "obs_sum": obs, "p_one_sided_gt": float(ge / total)}
    # Use exact McNemar for unit differences and Monte Carlo for other magnitudes.
    if all(abs(abs(x) - 1.0) < 1e-9 for x in nz):
        b = sum(1 for x in nz if x > 0)
        c = sum(1 for x in nz if x < 0)
        return {"n_nonzero_clusters": m, "obs_sum": obs, "p_one_sided_gt": exact_mcnemar(b, c)["p_one_sided_gt"]}
    rng = np.random.default_rng(20261125)
    arr = np.asarray(nz, dtype=np.float64)
    flips = rng.choice([-1.0, 1.0], size=(20000, m))
    ge = int(np.sum((flips @ arr) >= obs - 1e-12))
    return {"n_nonzero_clusters": m, "obs_sum": obs, "p_one_sided_gt": float((ge + 1) / 20001)}
