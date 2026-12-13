"""Typed query compilation and geometric evaluation for MMSI-Bench and SAT.

Supports relative camera pose, world-frame compass directions, extent and
altitude comparisons, and observer-relative side and depth ordering.
Includes option-aware observability checks and cross-backbone abstention.
"""

import hashlib
import json
import math
import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from atlas3d.geometry import HeadingSource, build_right_handed_basis
from atlas3d_v2.so3_operators import (
    c2w_to_w2c,
    op_anchor_sector,
    op_cam_motion,
    op_dynamic_obj_traj,
    op_rel_pose_frame,
    rotation_geodesic_rad,
)
from atlas3d_v2.step1b_factorized_eval import (
    _ang_diff_deg,
    _option_target_azimuth_deg,
)
from atlas3d_v2.step2_core import (
    VALID_FACING_MODES,
    VALID_REF_KINDS,
    VALID_TESTS,
    atomic_request_key,
    bbox_1000_to_orig_px,
    canonical_phrase,
    canonical_same_evidence_payload,
    cluster_sign_flip_exact,
    deref_span,
    fast_compile_l1,
    find_span_exact,
    parse_atomic_bbox_response,
    parse_dyn_options,
    same_evidence_payload_sha256,
    strict_json_loads,
    verify_scene_fusion_contract,
    verify_seal_and_completeness,
)
from atlas3d_v2.stats_v2 import strip_private_fields_whitelist

STEP3_COMPILER_VERSION = "step3_l1_v3.3"
_POSE_CAM_WORD_RE = re.compile(
    r"(?i)\b(?:photo|image|figure|frame|view|pic|picture|camera|you|i|observer|"
    r"first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|last|final)\b"
)
_DIR_ONLY_OPTION_RE = re.compile(
    r"(?i)^\s*(?:slightly\s+|directly\s+|turn\s+|go\s+)?(?:left|right|straight(?:\s+ahead)?|ahead|forward|front|back|backward|behind|"
    r"north|south|east|west|northeast|southeast|southwest|northwest|front\s+left|front\s+right|back\s+left|back\s+right|rear\s+left|rear\s+right)\s*[.!]?\s*$"
)
_FACING_CAM_RE = re.compile(
    r"(?i)(?:\b(?:camera|photo|figure|image|picture|you|i)\b[^.?!]{0,35}?\b(?:facing|face|faces|pointing)\b|"
    r"\bfacing\s+(?:north|south|east|west|northeast|southeast|southwest|northwest)\b[^.?!]{0,25}?\b(?:camera|when\s+taking|in\s+(?:photo|figure|picture))\b)"
)

VALID_OPS_STEP3 = {
    "CAM",
    "POSE",
    "SECTOR",
    "DIST",
    "DYN",
    "COMPASS_WORLD_FRAME",
    "EXTENT_CMP",
    "ALTITUDE_CMP",
    "VIEW_SIDE",
    "SINGLE_VIEW_3D_ORDER",
    "UNK",
}

CBD_OPTION_RE = re.compile(
    r"(?i)\b(cannot\s+be\s+determined|unable\s+to\s+determine|not\s+enough\s+information|"
    r"insufficient\s+information|indeterminate|i\s+don'?t\s+know)\b"
)

SAME_TIE_OPTION_RE = re.compile(
    r"(?i)\b(same\s+(?:height|width|length|size|distance)|equal\s+(?:height|width|length)|sometimes\b)"
)

ORDINAL_VIEW_WORDS = {
    "first": 1, "1st": 1, "one": 1, "1": 1,
    "second": 2, "2nd": 2, "two": 2, "2": 2,
    "third": 3, "3rd": 3, "three": 3, "3": 3,
    "fourth": 4, "4th": 4, "four": 4, "4": 4,
    "fifth": 5, "5th": 5, "five": 5, "5": 5,
    "sixth": 6, "6th": 6, "six": 6, "6": 6,
}


def find_cbd_option_idx(options: Sequence[str]) -> Optional[int]:
    """Return index of explicit unobservable / cannot-be-determined option if present."""
    for i, opt in enumerate(options):
        if CBD_OPTION_RE.search(str(opt or "")):
            return i
    return None


def _extract_single_cam_idx(clause: str, n_frames: int) -> Optional[int]:
    hits = set()
    for m in re.finditer(r"(?i)\b(?:photo|image|figure|frame|view|pic|picture|camera)\s*#?\s*([1-6])\b", clause):
        idx = int(m.group(1))
        if 1 <= idx <= n_frames:
            hits.add(idx)
    for m in re.finditer(r"(?i)\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th)\s+(?:photo|image|figure|frame|view|pic|picture|camera)\b", clause):
        idx = ORDINAL_VIEW_WORDS[m.group(1).lower()]
        if 1 <= idx <= n_frames:
            hits.add(idx)
    if re.search(r"(?i)\b(last|final)\s+(?:photo|image|figure|frame|view)\b", clause) and n_frames >= 2:
        hits.add(n_frames)
    return next(iter(hits)) if len(hits) == 1 else None


def canonicalize_pose_slots(question: str, prog: Dict[str, Any], n_frames: int) -> Tuple[Dict[str, Any], bool]:
    """Canonicalize ordered camera roles and test types for POSE queries."""
    if not isinstance(prog, dict) or prog.get("op") != "POSE":
        return prog, False
    q = str(question or "")
    out = json.loads(json.dumps(prog))

    # Use the orientation test when turn or facing cues refer to camera orientation.
    is_turn_q = bool(re.search(r"(?i)\b(turn|turned|rotate|rotated|facing|heading|orient|oriented|pointing|looking)\b", q))
    if is_turn_q and out.get("test") == "CAM_POSITION" and not re.search(r"(?i)\b(position|located|shooting\s+location|where\s+was\s+the\s+(?:first|second|\d+))\b", q):
        out["test"] = "CAM_HEADING"
        out["pose_subtype"] = "REL_VIEW_TURN"

    if isinstance(out.get("anchor_observer"), dict) and isinstance(out.get("queried_target"), dict):
        ao_ref = out["anchor_observer"].get("ref")
        qt_ref = out["queried_target"].get("ref")
        if (
            isinstance(ao_ref, dict) and isinstance(qt_ref, dict)
            and set(ao_ref.keys()) == {"camera"} and set(qt_ref.keys()) == {"camera"}
            and not isinstance(ao_ref["camera"], bool) and isinstance(ao_ref["camera"], int)
            and not isinstance(qt_ref["camera"], bool) and isinstance(qt_ref["camera"], int)
            and 1 <= ao_ref["camera"] <= n_frames and 1 <= qt_ref["camera"] <= n_frames
        ):
            out["origin"] = ao_ref
            out["target"] = qt_ref
            ov = out.get("explicit_facing_override")
            f_ref = ov if (isinstance(ov, dict) and set(ov.keys()) == {"camera"}) else ao_ref
            out["facing"] = {"mode": "CAMERA_AXES", "ref": f_ref, "cue": None}
            out["views"] = sorted({ao_ref["camera"], qt_ref["camera"], f_ref["camera"]})

    changed = False
    p1 = re.search(
        r"(?i)(?:position|direction|location|where)\s+(?:of|is|was)\s+(?P<TGT>[^?.]+?)\s+"
        r"(?:relative\s+to|with\s+respect\s+to|from\s+the\s+(?:view|viewpoint|perspective)\s+of)\s+(?P<ORG>[^?.]+)",
        q,
    )
    p2 = re.search(
        r"(?i)(?:from\s+which\s+direction|where)\s+relative\s+to\s+(?P<ORG>[^,?.]+?)\s+(?:was|is)\s+(?P<TGT>[^?.]+)",
        q,
    )
    p3 = re.search(
        r"(?i)\b(?:from\s+the\s+(?:view|viewpoint|perspective)\s+of|relative\s+to|with\s+respect\s+to)\s+(?P<ORG>[^,?.]+?)[, ]+\s*"
        r"(?:where|from\s+which\s+direction|in\s+which\s+direction)\s+(?:is|was)\s+(?P<TGT>[^?.]+)",
        q,
    )
    p_turn = re.search(
        r"(?i)(?:turn|turned|rotate|rotated|facing|heading|orient|oriented|pointing|looking).*?"
        r"(?:\bin\s+(?P<TGT>[^?.]+?)\s+(?:relative\s+to|with\s+respect\s+to|compared\s+to|from)\s+(?P<ORG>[^?.]+)|"
        r"\bfrom\s+(?P<ORG2>[^?.]+?)\s+to\s+(?P<TGT2>[^?.]+))",
        q,
    )
    m = p1 or p2 or p3 or p_turn
    if m:
        gd = m.groupdict()
        raw_org = gd.get("ORG") or gd.get("ORG2") or ""
        raw_tgt = gd.get("TGT") or gd.get("TGT2") or ""
        org_c = _extract_single_cam_idx(raw_org, n_frames)
        tgt_c = _extract_single_cam_idx(raw_tgt, n_frames)
        if org_c is not None and tgt_c is not None and org_c != tgt_c:
            cur_o = out.get("origin", {}).get("camera") if isinstance(out.get("origin"), dict) else None
            cur_t = out.get("target", {}).get("camera") if isinstance(out.get("target"), dict) else None
            ov = out.get("explicit_facing_override")
            f_ref = ov if (isinstance(ov, dict) and set(ov.keys()) == {"camera"}) else {"camera": org_c}
            exp_views = sorted({org_c, tgt_c, f_ref["camera"]})
            if (cur_o, cur_t) != (org_c, tgt_c) or out.get("views") != exp_views:
                out["origin"] = {"camera": org_c}
                out["target"] = {"camera": tgt_c}
                out["facing"] = {"mode": "CAMERA_AXES", "ref": f_ref, "cue": None}
                out["views"] = exp_views
                changed = True
    return out, changed


def parse_cardinal_deg(text: str) -> Optional[float]:
    """Parse exact cardinal / intercardinal direction in clockwise deg from North=0 (handles N/E/S/W tokens)."""
    s = re.sub(r"[^a-z]+", " ", (text or "").lower()).strip()
    if not s:
        return None
    if re.search(r"\b(?:north\s*east|northeast|ne)\b", s):
        return 45.0
    if re.search(r"\b(?:south\s*east|southeast|se)\b", s):
        return 135.0
    if re.search(r"\b(?:south\s*west|southwest|sw)\b", s):
        return 225.0
    if re.search(r"\b(?:north\s*west|northwest|nw)\b", s):
        return 315.0
    has_n = bool(re.search(r"\b(?:north|n)\b", s))
    has_e = bool(re.search(r"\b(?:east|e)\b", s))
    has_s = bool(re.search(r"\b(?:south|s)\b", s))
    has_w = bool(re.search(r"\b(?:west|w)\b", s))
    if sum([has_n, has_e, has_s, has_w]) != 1:
        return None
    if has_n: return 0.0
    if has_e: return 90.0
    if has_s: return 180.0
    if has_w: return 270.0
    return None


def parse_intrinsic_side_deg(text: str) -> Optional[float]:
    """Parse intrinsic side label clockwise from Front=0, Right=90, Back=180, Left=270."""
    s = re.sub(r"[^a-z]+", " ", (text or "").lower()).strip()
    if not s or CBD_OPTION_RE.search(s):
        return None
    s = re.sub(r"\b(side|view|approx(?:imately)?|slightly|directly|nearly|almost|area)\b", " ", s)
    s = " ".join(s.split())
    has_f = bool(re.search(r"\b(front|ahead|forward)\b", s))
    has_b = bool(re.search(r"\b(back|rear|behind)\b", s))
    has_r = bool(re.search(r"\bright\b", s))
    has_l = bool(re.search(r"\bleft\b", s))
    if (has_f and has_b) or (has_r and has_l) or not any([has_f, has_b, has_r, has_l]):
        return None
    if has_f and has_r: return 45.0
    if has_b and has_r: return 135.0
    if has_b and has_l: return 225.0
    if has_f and has_l: return 315.0
    if has_f: return 0.0
    if has_r: return 90.0
    if has_b: return 180.0
    return 270.0


def find_span_case_sensitive_question_only(pub: Dict[str, Any], text: str) -> Optional[Dict[str, int]]:
    """Resolve a case-sensitive verbatim span from the public question (src=0)."""
    if not isinstance(text, str) or not text or text != text.strip():
        return None
    q = str(pub["question"])
    pos = q.find(text)
    if pos >= 0:
        return {"src": 0, "start": pos, "end": pos + len(text)}
    return None


def _convert_llm_ref_strict(raw_ref: Any, pub: Dict[str, Any]) -> Any:
    if raw_ref is None:
        return None
    if not isinstance(raw_ref, dict):
        return "__INVALID__"
    if set(raw_ref.keys()) == {"camera"}:
        cam = raw_ref["camera"]
        if isinstance(cam, bool) or not isinstance(cam, int):
            return "__INVALID__"
        return {"camera": cam}
    if "kind" in raw_ref:
        kind = raw_ref["kind"]
        if not isinstance(kind, str) or kind not in VALID_REF_KINDS:
            return "__INVALID__"
        if "span" in raw_ref:
            sp = raw_ref["span"]
            if not isinstance(sp, dict) or isinstance(sp.get("src"), bool) or sp.get("src") != 0:
                return "__INVALID__"
            if deref_span(pub, sp) is None:
                return "__INVALID__"
            return {"kind": kind, "span": sp}
        txt = raw_ref.get("text")
        src = raw_ref.get("src", 0)
        if not isinstance(txt, str) or isinstance(src, bool) or src != 0:
            return "__INVALID__"
        if canonical_phrase(txt) in {"you", "i", "me", "us", "we"}:
            return "__INVALID__"
        sp = find_span_case_sensitive_question_only(pub, txt)
        if sp is None:
            return "__INVALID__"
        return {"kind": kind, "span": sp}
    return "__INVALID__"


def _safe_float(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        fv = float(v)
    except (OverflowError, TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _yes_no_option_indices(options: Sequence[str]) -> Optional[Tuple[int, int]]:
    yes_i = [i for i, o in enumerate(options) if re.fullmatch(r"\s*yes\s*[.!]?\s*", str(o or ""), re.I)]
    no_i = [i for i, o in enumerate(options) if re.fullmatch(r"\s*no\s*[.!]?\s*", str(o or ""), re.I)]
    cbd_i = find_cbd_option_idx(options)
    non_cbd = {i for i in range(len(options)) if i != cbd_i}
    if len(yes_i) == 1 and len(no_i) == 1 and non_cbd == {yes_i[0], no_i[0]}:
        return yes_i[0], no_i[0]
    return None


def _convert_entity_spec_strict(raw_ent: Any, pub: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Resolve a question entity span and validate its camera reference and multiplicity."""
    if not isinstance(raw_ent, dict):
        return None
    if isinstance(raw_ent.get("span"), dict):
        sp = raw_ent["span"]
        if isinstance(sp.get("src"), bool) or sp.get("src") != 0 or deref_span(pub, sp) is None:
            return None
        out: Dict[str, Any] = {"span": sp}
    else:
        txt = raw_ent.get("text")
        src = raw_ent.get("src", 0)
        if not isinstance(txt, str) or isinstance(src, bool) or src != 0:
            return None
        sp = find_span_case_sensitive_question_only(pub, txt)
        if sp is None:
            return None
        out = {"span": sp}

    if "camera" in raw_ent and raw_ent["camera"] is not None:
        c = raw_ent["camera"]
        if isinstance(c, bool) or not isinstance(c, int) or c < 1 or c > int(pub["n_frames"]):
            return None
        out["camera"] = c
    if "mult" in raw_ent and raw_ent["mult"] is not None:
        mv = _safe_float(raw_ent["mult"])
        if mv is None or mv <= 0.0:
            return None
        out["mult"] = mv
    return out


def _validate_views_list(views: Any, nf: int) -> Tuple[bool, str]:
    if not isinstance(views, list):
        return False, "views_not_list"
    for v in views:
        if isinstance(v, bool) or not isinstance(v, int) or v < 1 or v > nf:
            return False, f"view_out_of_bounds:{v}"
    if len(set(views)) != len(views):
        return False, "duplicate_views"
    return True, "OK"


def validate_l1_step3(prog: Any, pub: Dict[str, Any]) -> Tuple[bool, str]:
    """Validate L1 operator types, roles, and question references."""
    if not isinstance(prog, dict):
        return False, "root_not_object"
    op = prog.get("op")
    if not isinstance(op, str) or op not in VALID_OPS_STEP3:
        return False, f"invalid_op:{op!r}"
    nf = int(pub["n_frames"])

    if op == "UNK":
        return True, "OK"

    if op in {"CAM", "POSE", "SECTOR", "DIST", "DYN"}:
        from atlas3d_v2.step2_core import validate_l1_program
        if op == "SECTOR":
            if prog.get("target") == "OPTIONS":
                dir_opt_hits = sum(1 for o in pub.get("options_shuffled", []) if _DIR_ONLY_OPTION_RE.match(str(o or "")))
                if dir_opt_hits >= 2:
                    return False, "SECTOR_OPTIONS_requires_object_options"
            if isinstance(prog.get("facing"), dict) and prog["facing"].get("mode") == "EXPLICIT_TURN":
                if re.search(r"(?i)\b(?:closer|farther|further|nearer)\b", str(pub.get("question") or "")):
                    return False, "EXPLICIT_TURN_incompatible_with_distance_closer"
        if op == "POSE":
            base = {k: prog[k] for k in ("op", "views", "origin", "facing", "target", "test") if k in prog}
            ok, why = validate_l1_program(base, pub)
            if not ok:
                return False, why
            st = prog.get("pose_subtype", "REL_CAM_POSITION")
            if not isinstance(st, str) or st not in {"REL_CAM_POSITION", "REL_VIEW_TURN"}:
                return False, f"invalid_pose_subtype:{st!r}"
            return True, "OK"
        return validate_l1_program(prog, pub)

    views = prog.get("views")
    ok_v, why_v = _validate_views_list(views, nf)
    if not ok_v:
        return False, why_v

    if op == "COMPASS_WORLD_FRAME":
        if not views:
            return False, "compass_requires_views"
        cm = prog.get("calib_mode")
        qm = prog.get("query_mode")
        if not isinstance(cm, str) or cm not in {"ON_CARDINAL_WALL", "FACING_CARDINAL", "VECTOR_A_TO_B_CARDINAL", "WALL_AWAY_EGO"}:
            return False, f"invalid_calib_mode:{cm!r}"
        if not isinstance(qm, str) or qm not in {"ON_WHICH_WALL", "REL_CARDINAL_SECTOR", "REL_EGO_SECTOR"}:
            return False, f"invalid_query_mode:{qm!r}"
        if cm == "WALL_AWAY_EGO" and qm != "REL_EGO_SECTOR":
            return False, "wall_away_ego_requires_rel_ego_sector"
        if cm != "WALL_AWAY_EGO" and qm == "REL_EGO_SECTOR":
            return False, "cardinal_calib_incompatible_with_ego_query"
        ca = prog.get("calib_anchor")
        if not isinstance(ca, dict) or deref_span(pub, ca.get("span")) is None:
            return False, "compass_missing_calib_anchor"
        if cm != "WALL_AWAY_EGO":
            ang = prog.get("calib_azimuth_deg")
            if isinstance(ang, bool) or not isinstance(ang, (int, float)) or not math.isfinite(float(ang)):
                return False, "compass_missing_calib_az"
        if cm == "VECTOR_A_TO_B_CARDINAL":
            cr = prog.get("calib_ref")
            if not isinstance(cr, dict) or deref_span(pub, cr.get("span")) is None:
                return False, "compass_missing_calib_ref"
        qt = prog.get("query_target")
        if not isinstance(qt, dict) or deref_span(pub, qt.get("span")) is None:
            return False, "compass_missing_query_target"
        qo = prog.get("query_origin")
        if qo not in (None, "ROOM_INTERIOR"):
            if not isinstance(qo, dict):
                return False, "compass_invalid_query_origin"
            if "camera" in qo:
                qc = qo["camera"]
                if isinstance(qc, bool) or not isinstance(qc, int) or qc < 1 or qc > nf or qc not in set(views):
                    return False, "compass_invalid_query_origin_camera"
            elif deref_span(pub, qo.get("span")) is None:
                return False, "compass_invalid_query_origin_span"
        return True, "OK"

    if op in {"EXTENT_CMP", "ALTITUDE_CMP"}:
        if not views:
            return False, "extent_requires_views"
        dim = prog.get("dimension")
        pol = prog.get("polarity")
        valid_dims = {"HEIGHT", "HORIZ_LENGTH", "HORIZ_WIDTH", "VOLUME_3D"} if op == "EXTENT_CMP" else {"ALTITUDE"}
        if not isinstance(dim, str) or dim not in valid_dims:
            return False, f"invalid_dimension:{dim!r}"
        if not isinstance(pol, str) or pol not in {"LARGER", "SMALLER"}:
            return False, f"invalid_polarity:{pol!r}"
        amode = prog.get("answer_mode", "ENTITY_OPTION")
        if amode not in {"ENTITY_OPTION", "YES_NO"}:
            return False, f"invalid_answer_mode:{amode!r}"
        if amode == "YES_NO" and _yes_no_option_indices(pub["options_shuffled"]) is None:
            return False, "yes_no_mode_without_yes_no_options"
        if op == "ALTITUDE_CMP":
            astat = prog.get("alt_stat", "MEDIAN")
            if not isinstance(astat, str) or astat not in {"MEDIAN", "TOP"}:
                return False, f"invalid_alt_stat:{astat!r}"
        cands = prog.get("candidates")
        if not isinstance(cands, list) or len(cands) != 2:
            return False, "extent_requires_two_candidates"
        for cd in cands:
            if not isinstance(cd, dict) or deref_span(pub, cd.get("span")) is None:
                return False, "extent_invalid_candidate_span"
            if "camera" in cd:
                cc = cd["camera"]
                if cc is None or isinstance(cc, bool) or not isinstance(cc, int) or cc < 1 or cc > nf:
                    return False, "extent_invalid_candidate_camera"
            if "mult" in cd:
                mv = _safe_float(cd["mult"])
                if mv is None or mv <= 0.0:
                    return False, "extent_invalid_mult"
            if amode == "ENTITY_OPTION":
                opt_idx = cd.get("option_idx")
                if isinstance(opt_idx, bool) or not isinstance(opt_idx, int) or opt_idx < 0 or opt_idx >= len(pub["options_shuffled"]):
                    return False, "extent_invalid_option_idx"
        if amode == "ENTITY_OPTION" and cands[0]["option_idx"] == cands[1]["option_idx"]:
            return False, "extent_duplicate_option_idx"
        return True, "OK"

    if op == "VIEW_SIDE":
        if len(views) < 2:
            return False, "view_side_requires_two_views"
        te = prog.get("target_entity")
        if not isinstance(te, dict) or deref_span(pub, te.get("span")) is None:
            return False, "view_side_missing_entity"
        rv, qv = prog.get("ref_view"), prog.get("query_view")
        if not isinstance(rv, dict) or not isinstance(qv, dict):
            return False, "view_side_missing_views"
        rc, qc = rv.get("camera"), qv.get("camera")
        if any(isinstance(x, bool) or not isinstance(x, int) or x not in set(views) for x in (rc, qc)) or rc == qc:
            return False, "view_side_invalid_camera_pair"
        gs_raw = rv.get("given_side")
        if not isinstance(gs_raw, str):
            return False, "view_side_non_str_given_side"
        gs = gs_raw.upper()
        vocab = prog.get("side_vocabulary")
        if not isinstance(vocab, str) or vocab not in {"CARDINAL_8", "INTRINSIC_8"}:
            return False, f"view_side_bad_vocab:{vocab!r}"
        if vocab == "CARDINAL_8" and parse_cardinal_deg(gs) is None:
            return False, f"view_side_bad_cardinal:{gs}"
        if vocab == "INTRINSIC_8" and parse_intrinsic_side_deg(gs) is None:
            return False, f"view_side_bad_intrinsic:{gs}"
        return True, "OK"

    if op == "SINGLE_VIEW_3D_ORDER":
        if len(views) != 1:
            return False, "single_view_requires_1_view"
        tk = prog.get("test")
        if not isinstance(tk, str) or tk not in {"NEAREST", "FARTHEST", "HIGHER", "LOWER"}:
            return False, f"single_view_bad_test:{tk!r}"
        cands = prog.get("candidates")
        if not isinstance(cands, list) or len(cands) != 2:
            return False, "single_view_requires_two_candidates"
        for cd in cands:
            if not isinstance(cd, dict) or deref_span(pub, cd.get("span")) is None:
                return False, "single_view_invalid_span"
            opt_idx = cd.get("option_idx")
            if isinstance(opt_idx, bool) or not isinstance(opt_idx, int) or opt_idx < 0 or opt_idx >= len(pub["options_shuffled"]):
                return False, "single_view_invalid_opt"
        if cands[0]["option_idx"] == cands[1]["option_idx"]:
            return False, "single_view_duplicate_opt"
        return True, "OK"

    return False, f"unhandled_op:{op}"


def parse_llm_l1_to_program_strict(raw_text: str, pub: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], str]:
    """Parse one raw JSON object and resolve verbatim spans in the public question."""
    s_raw = str(raw_text or "").strip()
    if "```" in s_raw or not (s_raw.startswith("{") and s_raw.endswith("}")):
        return None, "RAW_JSON_OBJECT_REQUIRED"
    try:
        obj = strict_json_loads(s_raw)
    except Exception as e:
        return None, f"JSON_PARSE_ERR:{e}"
    if not isinstance(obj, dict):
        return None, "JSON_NOT_DICT"
    op = obj.get("op")
    if not isinstance(op, str) or op not in VALID_OPS_STEP3:
        return None, f"BAD_OP:{op!r}"
    nf = int(pub["n_frames"])

    if op == "UNK":
        return {"op": "UNK", "views": [], "origin": None, "target": None, "facing": {"mode": "NONE", "ref": None, "cue": None}, "test": "NONE"}, "OK"

    views = obj.get("views")
    if not isinstance(views, list):
        return None, "BAD_VIEWS_TYPE"

    if op in {"CAM", "POSE", "SECTOR", "DIST", "DYN"}:
        facing_raw = obj.get("facing")
        if not isinstance(facing_raw, dict):
            return None, "BAD_FACING_DICT"
        f_mode = facing_raw.get("mode")
        if not isinstance(f_mode, str) or f_mode not in VALID_FACING_MODES:
            return None, "BAD_FACING_MODE"

        orig = _convert_llm_ref_strict(obj.get("origin"), pub)
        if orig == "__INVALID__":
            return None, "BAD_ORIGIN_REF"
        raw_tgt = obj.get("target")
        tgt = "OPTIONS" if raw_tgt == "OPTIONS" else _convert_llm_ref_strict(raw_tgt, pub)
        if tgt == "__INVALID__":
            return None, "BAD_TARGET_REF"
        f_ref = _convert_llm_ref_strict(facing_raw.get("ref"), pub)
        if f_ref == "__INVALID__":
            return None, "BAD_FACING_REF"

        cue_raw = facing_raw.get("cue")
        cue_span = None
        if cue_raw is not None:
            if isinstance(cue_raw, str):
                cue_span = find_span_case_sensitive_question_only(pub, cue_raw)
            elif isinstance(cue_raw, dict) and not isinstance(cue_raw.get("src"), bool) and cue_raw.get("src") == 0 and deref_span(pub, cue_raw) is not None:
                cue_span = cue_raw
            if cue_span is None:
                return None, "BAD_FACING_CUE_SPAN"

        test_val = obj.get("test")
        if not isinstance(test_val, str) or test_val not in VALID_TESTS:
            return None, f"BAD_TEST:{test_val!r}"

        prog: Dict[str, Any] = {
            "op": op,
            "views": views,
            "origin": orig,
            "target": tgt,
            "facing": {"mode": f_mode, "ref": f_ref, "cue": cue_span},
            "test": test_val,
        }
        if op == "POSE":
            st = obj.get("pose_subtype", "REL_CAM_POSITION")
            if not isinstance(st, str) or st not in {"REL_CAM_POSITION", "REL_VIEW_TURN"}:
                return None, f"BAD_POSE_SUBTYPE:{st!r}"
            prog["pose_subtype"] = st
            # Require anchor_observer and queried_target to quote camera, photo, or view references in the question.
            for slot_k in ("anchor_observer", "queried_target"):
                if slot_k not in obj:
                    return None, f"POSE_MISSING_{slot_k}"
                sl = obj[slot_k]
                if not isinstance(sl, dict):
                    return None, f"POSE_BAD_{slot_k}"
                sref = _convert_llm_ref_strict(sl.get("ref"), pub)
                if sref == "__INVALID__" or not isinstance(sref, dict) or "camera" not in sref:
                    return None, f"POSE_BAD_{slot_k}_REF"
                eq = sl.get("exact_quote")
                if not isinstance(eq, str) or find_span_case_sensitive_question_only(pub, eq) is None:
                    return None, f"POSE_BAD_{slot_k}_QUOTE"
                if not _POSE_CAM_WORD_RE.search(eq):
                    return None, f"POSE_NON_CAMERA_QUOTE:{slot_k}"
                prog[slot_k] = {"ref": sref, "exact_quote": eq}
            prog, _ = canonicalize_pose_slots(pub["question"], prog, nf)

        ok, why = validate_l1_step3(prog, pub)
        return (prog, "OK") if ok else (None, f"L1_SEMANTIC_REJECT:{why}")

    if op == "COMPASS_WORLD_FRAME":
        ca = _convert_entity_spec_strict(obj.get("calib_anchor"), pub)
        qt = _convert_entity_spec_strict(obj.get("query_target"), pub)
        if ca is None or qt is None:
            return None, "COMPASS_BAD_ANCHOR_OR_TARGET"
        cm = obj.get("calib_mode")
        qm = obj.get("query_mode")
        if not isinstance(cm, str) or not isinstance(qm, str):
            return None, "COMPASS_NON_STR_MODE"
        cr = None
        if cm == "VECTOR_A_TO_B_CARDINAL":
            cr = _convert_entity_spec_strict(obj.get("calib_ref"), pub)
            if cr is None:
                return None, "COMPASS_BAD_CALIB_REF"
        qo_raw = obj.get("query_origin")
        if qo_raw in (None, "ROOM_INTERIOR"):
            qo = qo_raw
        elif isinstance(qo_raw, dict) and set(qo_raw.keys()) == {"camera"}:
            qo = qo_raw
        else:
            qo = _convert_entity_spec_strict(qo_raw, pub)
            if qo is None:
                return None, "COMPASS_BAD_QUERY_ORIGIN"
        prog = {
            "op": "COMPASS_WORLD_FRAME",
            "views": views,
            "calib_mode": cm,
            "calib_anchor": ca,
            "calib_ref": cr,
            "calib_azimuth_deg": obj.get("calib_azimuth_deg"),
            "query_mode": qm,
            "query_origin": qo,
            "query_target": qt,
        }
        ok, why = validate_l1_step3(prog, pub)
        return (prog, "OK") if ok else (None, f"L1_SEMANTIC_REJECT:{why}")

    if op in {"EXTENT_CMP", "ALTITUDE_CMP", "SINGLE_VIEW_3D_ORDER"}:
        cands_raw = obj.get("candidates")
        if not isinstance(cands_raw, list) or len(cands_raw) != 2:
            return None, "CMP_BAD_CANDIDATES"
        opts = pub["options_shuffled"]
        yn_pair = _yes_no_option_indices(opts) if op in {"EXTENT_CMP", "ALTITUDE_CMP"} else None
        amode = "YES_NO" if yn_pair is not None else "ENTITY_OPTION"
        cands_out = []
        used_opts = set()
        for ci, cd in enumerate(cands_raw):
            if not isinstance(cd, dict):
                return None, "CMP_CAND_NOT_DICT"
            ec = _convert_entity_spec_strict(cd, pub)
            if ec is None:
                return None, "CMP_CAND_SPAN_ERR"
            if amode == "YES_NO":
                ec["option_idx"] = yn_pair[ci]
            else:
                # Bind candidate entities through the public option phrase matcher.
                oi = _match_entity_to_option_idx(deref_span(pub, ec["span"]) or "", opts, used_opts, cam_hint=ec.get("camera"))
                if oi is None or oi in used_opts:
                    return None, "CMP_CANNOT_BIND_OPTION"
                used_opts.add(oi)
                ec["option_idx"] = oi
            cands_out.append(ec)
        _pol_alias = {
            "HIGHER": "LARGER", "TALLER": "LARGER", "LONGER": "LARGER", "WIDER": "LARGER", "BIGGER": "LARGER", "MORE": "LARGER",
            "LOWER": "SMALLER", "SHORTER": "SMALLER", "NARROWER": "SMALLER", "LESS": "SMALLER",
        }
        raw_pol = obj.get("polarity")
        norm_pol = _pol_alias.get(str(raw_pol).strip().upper(), raw_pol) if isinstance(raw_pol, str) else raw_pol
        if op == "SINGLE_VIEW_3D_ORDER":
            prog = {"op": op, "views": views, "test": obj.get("test"), "candidates": cands_out}
        elif op == "ALTITUDE_CMP":
            astat = "TOP" if re.search(r"(?i)\btop\s+of\b", str(pub["question"])) else "MEDIAN"
            prog = {"op": op, "views": views, "dimension": obj.get("dimension"), "polarity": norm_pol, "alt_stat": astat, "answer_mode": amode, "candidates": cands_out}
        else:
            prog = {"op": op, "views": views, "dimension": obj.get("dimension"), "polarity": norm_pol, "answer_mode": amode, "candidates": cands_out}
        ok, why = validate_l1_step3(prog, pub)
        return (prog, "OK") if ok else (None, f"L1_SEMANTIC_REJECT:{why}")

    if op == "VIEW_SIDE":
        te = _convert_entity_spec_strict(obj.get("target_entity"), pub)
        rv, qv = obj.get("ref_view"), obj.get("query_view")
        if te is None or not isinstance(rv, dict) or not isinstance(qv, dict):
            return None, "VIEW_SIDE_BAD_ARGS"
        gs_raw = rv.get("given_side")
        if not isinstance(gs_raw, str):
            return None, "VIEW_SIDE_NON_STR_SIDE"
        prog = {
            "op": "VIEW_SIDE",
            "views": views,
            "target_entity": te,
            "ref_view": {"camera": rv.get("camera"), "given_side": gs_raw.upper()},
            "query_view": {"camera": qv.get("camera")},
            "side_vocabulary": obj.get("side_vocabulary"),
        }
        ok, why = validate_l1_step3(prog, pub)
        return (prog, "OK") if ok else (None, f"L1_SEMANTIC_REJECT:{why}")

    return None, "UNHANDLED_OP"


def _match_entity_to_option_idx(ent_phrase: str, options: Sequence[str], used: set, cam_hint: Optional[int] = None) -> Optional[int]:
    """Bind a question entity phrase deterministically to one unique option index."""
    ep = canonical_phrase(ent_phrase)
    ep_clean = re.sub(r"^(?:the|a|an)\s+", "", ep).strip()
    scores = []
    for i, o in enumerate(options):
        if i in used or CBD_OPTION_RE.search(o) or SAME_TIE_OPTION_RE.search(o):
            continue
        op = canonical_phrase(o)
        op_clean = re.sub(r"^(?:the|a|an)\s+", "", op).strip()
        cam_m = re.search(r"\b(?:figure|photo|image)\s*([1-6])\b", op_clean)
        if cam_hint is not None and cam_m and int(cam_m.group(1)) != cam_hint:
            continue
        if ep_clean == op_clean:
            scores.append((4, i))
        elif ep_clean in op_clean or op_clean in ep_clean:
            scores.append((3, i))
        else:
            stop = {"in", "on", "at", "of", "the", "figure", "photo", "image", "picture", "one", "item", "object", "1", "2", "3", "4", "5", "6", "is", "taller", "longer", "wider", "narrower", "larger", "higher", "lower"}
            ew = set(ep_clean.split()) - stop
            ow = set(op_clean.split()) - stop
            if ew and ow and len(ew & ow) / len(ew | ow) >= 0.45:
                scores.append((1 + (1 if cam_hint and cam_m and int(cam_m.group(1)) == cam_hint else 0), i))
            elif cam_hint is not None and cam_m and int(cam_m.group(1)) == cam_hint and re.match(r"^(?:the\s+)?(?:one|object|item|door|thing)\s+in\s+(?:the\s+)?(?:figure|photo|image|picture)\s*[1-6]\b", op_clean):
                scores.append((2, i))
    if not scores:
        return None
    scores.sort(reverse=True)
    if len(scores) > 1 and scores[0][0] == scores[1][0]:
        return None
    return scores[0][1]


def _strip_cam_tail(phrase: str) -> str:
    s = re.sub(r"\s*,?\s*\bin\s+(?:the\s+)?(?:(?:first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|last)\s+)?(?:figure|photo|image|view|picture)\s*#?\s*[1-6]?\s*$", "", phrase.strip(), flags=re.I)
    s = re.sub(r"^(?:the|a|an)\s+", "", s.strip(), flags=re.I)
    return s.strip()


def fast_compile_l1_step3(pub: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    f2 = fast_compile_l1(pub)
    if f2 is not None:
        if f2.get("op") == "POSE":
            f2, _ = canonicalize_pose_slots(pub["question"], f2, int(pub["n_frames"]))
        return f2

    q = str(pub["question"])
    ql = q.lower()
    nf = int(pub["n_frames"])
    opts = pub["options_shuffled"]

    m_wall = re.search(
        r"(?i)(?:assuming|suppose|given)(?:\s+that)?\s+(?:the\s+)?(?P<ANCHOR>[a-z0-9 ,'-]+?)\s+is\s+(?:located\s+)?(?:on|in)\s+the\s+"
        r"(?P<DIR>northeast|southeast|southwest|northwest|north|south|east|west)\s+(?:wall|side|corner)(?:[^.?]*)[,.]?\s*"
        r"(?:then\s+)?(?:may\s+i\s+ask\s+)?(?:where|in\s+which\s+(?:direction|corner)|approx\w*).*?\bis\s+(?:the\s+)?(?P<TGT>[a-z0-9 ,'-]+?)\s+"
        r"(?:approximately\s+)?(?:located|positioned|situated|in\s+this)",
        q,
    ) or re.search(
        r"(?i)^(?:the\s+)?(?P<ANCHOR>[a-z0-9 ,'-]+?)\s+is\s+(?:located\s+)?(?:on|in)\s+the\s+"
        r"(?P<DIR>northeast|southeast|southwest|northwest|north|south|east|west)\s+(?:wall|side|corner)[,.]?\s*"
        r"(?:may\s+i\s+ask\s+)?(?:where|in\s+which\s+(?:direction|corner))\s+(?:is\s+)?(?:the\s+)?(?P<TGT>[a-z0-9 ,'-]+?)\s+"
        r"(?:is\s+)?(?:located|positioned|situated)",
        q.strip(),
    )
    if m_wall and nf >= 1:
        a_sp = find_span_case_sensitive_question_only(pub, _strip_cam_tail(m_wall.group("ANCHOR"))) or find_span_case_sensitive_question_only(pub, m_wall.group("ANCHOR").strip())
        t_sp = find_span_case_sensitive_question_only(pub, _strip_cam_tail(m_wall.group("TGT"))) or find_span_case_sensitive_question_only(pub, m_wall.group("TGT").strip())
        c_deg = parse_cardinal_deg(m_wall.group("DIR"))
        if a_sp and t_sp and c_deg is not None and sum(1 for o in opts if parse_cardinal_deg(o) is not None) >= 2 and all(parse_cardinal_deg(o) is not None or CBD_OPTION_RE.search(o) for o in opts):
            prog = {
                "op": "COMPASS_WORLD_FRAME", "views": list(range(1, nf + 1)),
                "calib_mode": "ON_CARDINAL_WALL", "calib_anchor": {"span": a_sp}, "calib_ref": None,
                "calib_azimuth_deg": c_deg, "query_mode": "REL_CARDINAL_SECTOR",
                "query_origin": "ROOM_INTERIOR", "query_target": {"span": t_sp},
            }
            if validate_l1_step3(prog, pub)[0]:
                return prog

    m_vec = re.search(
        r"(?i)(?:in\s+relation\s+to|relative\s+to)\s+(?:the\s+)?(?P<REF>[^,.]+?),\s*(?:the\s+)?(?P<ANC>[^,.]+?)\s+is\s+(?:directly\s+)?(?:to\s+the\s+)?(?P<DIR>northeast|southeast|southwest|northwest|north|south|east|west)\b"
        r"[,.]?\s*(?:in\s+which\s+direction|where)\s+is\s+(?:the\s+)?(?P<TGT>[^?]+?)\s+(?:located\s+)?(?:from|relative\s+to)\s+(?:the\s+)?(?P<QO>[^?]+)\?",
        q,
    ) or re.search(
        r"(?i)(?:the\s+)?(?P<ANC>[^,.]+?)\s+is\s+(?:directly\s+)?(?:to\s+the\s+)?(?P<DIR>northeast|southeast|southwest|northwest|north|south|east|west)\s+(?:of|relative\s+to)\s+(?:the\s+)?(?P<REF>[^,.]+?)"
        r"[,.]\s*(?:in\s+which\s+direction|where)\s+is\s+(?:the\s+)?(?P<TGT>[^?]+?)\s+(?:located\s+)?(?:from|relative\s+to)\s+(?:the\s+)?(?P<QO>[^?]+)\?",
        q,
    ) or re.search(
        r"(?i)what\s+is\s+the\s+(?:position|direction)\s+of\s+(?:the\s+)?(?P<TGT>[^?(]+?)\s+relative\s+to\s+(?:the\s+)?(?P<QO>[^?(]+?)\s*"
        r"\(\s*(?:given\s+that\s+)?(?:the\s+)?(?P<ANC>[^,)]+?)\s+is\s+(?:directly\s+)?(?:to\s+the\s+)?(?P<DIR>northeast|southeast|southwest|northwest|north|south|east|west)\s+of\s+(?:the\s+)?(?P<REF>[^,)]+?)\)",
        q,
    )
    if m_vec and nf >= 1:
        a_sp = find_span_case_sensitive_question_only(pub, _strip_cam_tail(m_vec.group("ANC")))
        r_sp = find_span_case_sensitive_question_only(pub, _strip_cam_tail(m_vec.group("REF")))
        t_sp = find_span_case_sensitive_question_only(pub, _strip_cam_tail(m_vec.group("TGT")))
        o_sp = find_span_case_sensitive_question_only(pub, _strip_cam_tail(m_vec.group("QO")))
        c_deg = parse_cardinal_deg(m_vec.group("DIR"))
        if a_sp and r_sp and t_sp and o_sp and c_deg is not None and sum(1 for o in opts if parse_cardinal_deg(o) is not None) >= 2 and all(parse_cardinal_deg(o) is not None or CBD_OPTION_RE.search(o) for o in opts):
            prog = {
                "op": "COMPASS_WORLD_FRAME", "views": list(range(1, nf + 1)),
                "calib_mode": "VECTOR_A_TO_B_CARDINAL", "calib_anchor": {"span": a_sp}, "calib_ref": {"span": r_sp},
                "calib_azimuth_deg": c_deg, "query_mode": "REL_CARDINAL_SECTOR",
                "query_origin": {"span": o_sp}, "query_target": {"span": t_sp},
            }
            if validate_l1_step3(prog, pub)[0]:
                return prog

    m_away = re.search(
        r"(?i)facing\s+away\s+from\s+the\s+wall\s+(?:in|at|of)\s+(?:the\s+)?(?P<ANCHOR>[a-z0-9 ,'-]+?)\s+is\s+(?:considered|taken\s+as)\s+(?:the\s+)?front[,.]?\s*"
        r"in\s+which\s+direction\s+is\s+(?:the\s+)?(?P<TGT>[a-z0-9 ,'-]+?)\s+(?:located|positioned)",
        q,
    )
    if m_away and nf >= 1:
        a_sp = find_span_case_sensitive_question_only(pub, m_away.group("ANCHOR").strip())
        t_sp = find_span_case_sensitive_question_only(pub, m_away.group("TGT").strip())
        if a_sp and t_sp and sum(1 for o in opts if parse_intrinsic_side_deg(o) is not None) >= 2 and all(parse_intrinsic_side_deg(o) is not None or CBD_OPTION_RE.search(o) for o in opts):
            prog = {
                "op": "COMPASS_WORLD_FRAME", "views": list(range(1, nf + 1)),
                "calib_mode": "WALL_AWAY_EGO", "calib_anchor": {"span": a_sp}, "calib_ref": None,
                "calib_azimuth_deg": None, "query_mode": "REL_EGO_SECTOR",
                "query_origin": "ROOM_INTERIOR", "query_target": {"span": t_sp},
            }
            if validate_l1_step3(prog, pub)[0]:
                return prog

    # VIEW_SIDE requires the reference and query clauses to name the same target.
    m_vs = re.search(
        r"(?i)(?:figure|photo|image|view)\s*(?P<C1>[1-6])\s+shows\s+the\s+(?P<SIDE>northeast|southeast|southwest|northwest|north|south|east|west|front[-\s]+left|front[-\s]+right|rear[-\s]+left|rear[-\s]+right|front|back|rear|left|right)(?:\s+side|\s+view)?\s+of\s+(?:the\s+)?(?P<ENT1>[^,.]+)"
        r".*?which\s+side\s+of\s+(?:the\s+)?(?P<ENT2>[^?]+?)\s+(?:is|does)\s+.*?(?:figure|photo|image|view)\s*(?P<C2>[1-6])",
        q,
    )
    if m_vs and nf >= 2:
        c1, c2 = int(m_vs.group("C1")), int(m_vs.group("C2"))
        ent1 = re.sub(r"^(?:the|a|an)\s+", "", canonical_phrase(m_vs.group("ENT1"))).strip()
        ent2 = re.sub(r"^(?:the|a|an)\s+", "", canonical_phrase(m_vs.group("ENT2"))).strip()
        if ent1 and ent1 == ent2:
            side_s = re.sub(r"[-\s]+", "_", m_vs.group("SIDE").strip().upper())
            vocab = "CARDINAL_8" if parse_cardinal_deg(side_s) is not None else "INTRINSIC_8"
            e_sp = find_span_case_sensitive_question_only(pub, m_vs.group("ENT1").strip())
            if e_sp and 1 <= c1 <= nf and 1 <= c2 <= nf and c1 != c2:
                prog = {
                    "op": "VIEW_SIDE", "views": list(range(1, nf + 1)),
                    "target_entity": {"span": e_sp},
                    "ref_view": {"camera": c1, "given_side": side_s},
                    "query_view": {"camera": c2},
                    "side_vocabulary": vocab,
                }
                if validate_l1_step3(prog, pub)[0]:
                    return prog

    if "times " not in ql and not re.search(r"\b(twice|half|double|triple)\b", ql):
        _cam_pat = r"(?i)(?:\b(?:photo|image|figure|frame|view|pic|picture|camera)\s*#?\s*[0-9]+\b|\b(?:first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|last|final)\s+(?:photo|image|figure|frame|view|pic|picture|camera)\b)"
        yn_pair = _yes_no_option_indices(opts)
        if yn_pair is not None:
            m_yn = re.search(
                r"(?i)^is\s+(?P<TOP>the\s+top\s+of\s+)?(?:the\s+)?(?P<E1>[^?]+?)\s+(?P<ADJ>higher|lower|taller|shorter|longer|wider|larger|bigger|smaller)\s+than\s+(?:the\s+top\s+of\s+)?(?:the\s+)?(?P<E2>[^?]+)\?$",
                q.strip(),
            )
            if m_yn:
                adj = m_yn.group("ADJ").lower()
                is_top = bool(m_yn.group("TOP")) or bool(re.search(r"(?i)\btop\s+of\b", q))
                s1 = find_span_case_sensitive_question_only(pub, m_yn.group("E1").strip())
                s2 = find_span_case_sensitive_question_only(pub, m_yn.group("E2").strip())
                if s1 and s2:
                    c1_val = _extract_single_cam_idx(m_yn.group("E1"), nf)
                    c2_val = _extract_single_cam_idx(m_yn.group("E2"), nf)
                    bad_c1 = bool(re.search(_cam_pat, m_yn.group("E1"))) and c1_val is None
                    bad_c2 = bool(re.search(_cam_pat, m_yn.group("E2"))) and c2_val is None
                    if not (bad_c1 or bad_c2):
                        cd1 = {"span": s1, "option_idx": yn_pair[0]}
                        cd2 = {"span": s2, "option_idx": yn_pair[1]}
                        if c1_val is not None: cd1["camera"] = c1_val
                        if c2_val is not None: cd2["camera"] = c2_val
                        if adj in {"higher", "lower"}:
                            prog = {
                                "op": "ALTITUDE_CMP", "views": list(range(1, nf + 1)), "dimension": "ALTITUDE",
                                "polarity": "LARGER" if adj == "higher" else "SMALLER",
                                "alt_stat": "TOP" if is_top else "MEDIAN", "answer_mode": "YES_NO", "candidates": [cd1, cd2],
                            }
                        else:
                            dim_map_yn = {
                                "taller": ("HEIGHT", "LARGER"), "shorter": ("HEIGHT", "SMALLER"),
                                "longer": ("HORIZ_LENGTH", "LARGER"), "wider": ("HORIZ_WIDTH", "LARGER"),
                                "larger": ("VOLUME_3D", "LARGER"), "bigger": ("VOLUME_3D", "LARGER"), "smaller": ("VOLUME_3D", "SMALLER"),
                            }
                            dim, pol = dim_map_yn[adj]
                            prog = {"op": "EXTENT_CMP", "views": list(range(1, nf + 1)), "dimension": dim, "polarity": pol, "answer_mode": "YES_NO", "candidates": [cd1, cd2]}
                        if validate_l1_step3(prog, pub)[0]:
                            return prog

        m_alt_ch = re.search(
            r"(?i)^is\s+the\s+top\s+of\s+(?:the\s+)?(?P<E1>[^?,]+?)\s+(?P<ADJ>higher|lower),\s*or\s+is\s+the\s+top\s+of\s+(?:the\s+)?(?P<E2>[^?]+?)\s+(?P=ADJ)\?$",
            q.strip(),
        )
        if m_alt_ch:
            adj_a = m_alt_ch.group("ADJ").lower()
            s1 = find_span_case_sensitive_question_only(pub, _strip_cam_tail(m_alt_ch.group("E1")))
            s2 = find_span_case_sensitive_question_only(pub, _strip_cam_tail(m_alt_ch.group("E2")))
            if s1 and s2:
                o1 = _match_entity_to_option_idx(deref_span(pub, s1) or "", opts, set())
                o2 = _match_entity_to_option_idx(deref_span(pub, s2) or "", opts, {o1} if o1 is not None else set())
                if o1 is not None and o2 is not None:
                    prog = {
                        "op": "ALTITUDE_CMP", "views": list(range(1, nf + 1)), "dimension": "ALTITUDE",
                        "polarity": "LARGER" if adj_a == "higher" else "SMALLER", "alt_stat": "TOP",
                        "answer_mode": "ENTITY_OPTION", "candidates": [{"span": s1, "option_idx": o1}, {"span": s2, "option_idx": o2}],
                    }
                    if validate_l1_step3(prog, pub)[0]:
                        return prog

        m_when_rel = re.search(
            r"(?i)^(?:the\s+two\s+photos[^.]*\.\s*|these\s+two\s+photos[^.]*\.\s*|in\s+the\s+(?:first|second|\d+)\s+photos[^.]*\.\s*)?"
            r"when\s+you\s+(?:took|were\s+taking)\s+(?:the\s+)?(?P<CAM>(?:first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|last|final)\s+(?:photo|image|figure|picture)|(?:photo|image|figure|picture)\s*#?\s*[1-6])[,.]?\s*"
            r"where\s+(?:is|was)\s+(?:the\s+)?(?P<TGT>[^?]+?)\s+(?:located\s+)?in\s+relation\s+to\s+you\??$",
            q.strip(),
        )
        if m_when_rel and nf >= 1:
            c_idx = _extract_single_cam_idx(m_when_rel.group("CAM"), nf)
            t_sp = find_span_case_sensitive_question_only(pub, _strip_cam_tail(m_when_rel.group("TGT"))) or find_span_case_sensitive_question_only(pub, m_when_rel.group("TGT").strip())
            if c_idx is not None and t_sp is not None:
                prog_s = {
                    "op": "SECTOR", "views": [c_idx], "origin": {"camera": c_idx},
                    "target": {"kind": "ENTITY", "span": t_sp},
                    "facing": {"mode": "CAMERA_AXES", "ref": {"camera": c_idx}, "cue": None}, "test": "AZIMUTH",
                }
                if validate_l1_step3(prog_s, pub)[0]:
                    return prog_s

        m_ext = re.search(
            r"(?i)which\s+(?:one|door|object|item)?\s*is\s+(?P<ADJ>taller|shorter|longer|wider|narrower|larger|bigger|smaller)(?:\s+in\s+(?:width|height|length|size))?,\s+(?:the\s+)?(?P<E1>[^?,]+?)\s+or\s+(?:the\s+)?(?P<E2>[^?]+)\?",
            q,
        ) or re.search(
            r"(?i)comparing\s+(?:the\s+)?(?P<E1>[^,]+?)\s+with\s+(?:the\s+)?(?P<E2>[^,]+?),\s*which\s+(?:[^?,]+\s+)?is\s+(?P<ADJ>taller|shorter|longer|wider|narrower|larger|bigger|smaller)\?",
            q,
        ) or re.search(
            r"(?i)between\s+(?:the\s+)?(?P<E1>[^,]+?)\s+and\s+(?:the\s+)?(?P<E2>[^,?]+?),\s*which\s+(?:one|object|item)?\s*is\s+(?P<ADJ>taller|shorter|longer|wider|narrower|larger|bigger|smaller|higher|lower)\?",
            q,
        )
        if m_ext:
            adj = m_ext.group("ADJ").lower()
            dim_map = {
                "taller": ("HEIGHT", "LARGER"), "shorter": ("HEIGHT", "SMALLER"),
                "longer": ("HORIZ_LENGTH", "LARGER"), "wider": ("HORIZ_WIDTH", "LARGER"), "narrower": ("HORIZ_WIDTH", "SMALLER"),
                "larger": ("VOLUME_3D", "LARGER"), "bigger": ("VOLUME_3D", "LARGER"), "smaller": ("VOLUME_3D", "SMALLER"),
                "higher": ("ALTITUDE", "LARGER"), "lower": ("ALTITUDE", "SMALLER"),
            }
            dim, pol = dim_map[adj]
            op_cmp = "ALTITUDE_CMP" if dim == "ALTITUDE" else "EXTENT_CMP"
            raw_e1, raw_e2 = m_ext.group("E1").strip(), m_ext.group("E2").strip()
            c1_val = _extract_single_cam_idx(raw_e1, nf) or (_extract_single_cam_idx(q[:m_ext.start()], nf) if "comparing" in ql else None)
            c2_val = _extract_single_cam_idx(raw_e2, nf)
            s1 = find_span_case_sensitive_question_only(pub, _strip_cam_tail(raw_e1)) or find_span_case_sensitive_question_only(pub, raw_e1)
            s2 = find_span_case_sensitive_question_only(pub, _strip_cam_tail(raw_e2)) or find_span_case_sensitive_question_only(pub, raw_e2)
            if s1 and s2:
                # Reject explicit camera references outside the available frame range.
                bad_c1 = bool(re.search(_cam_pat, raw_e1)) and c1_val is None
                bad_c2 = bool(re.search(_cam_pat, raw_e2)) and c2_val is None
                if not (bad_c1 or bad_c2):
                    o1 = _match_entity_to_option_idx(deref_span(pub, s1) or "", opts, set(), cam_hint=c1_val)
                    o2 = _match_entity_to_option_idx(deref_span(pub, s2) or "", opts, {o1} if o1 is not None else set(), cam_hint=c2_val)
                    if o1 is not None and o2 is not None:
                        cd1: Dict[str, Any] = {"span": s1, "option_idx": o1}
                        cd2: Dict[str, Any] = {"span": s2, "option_idx": o2}
                        if c1_val is not None: cd1["camera"] = c1_val
                        if c2_val is not None: cd2["camera"] = c2_val
                        prog = {"op": op_cmp, "views": list(range(1, nf + 1)), "dimension": dim, "polarity": pol, "answer_mode": "ENTITY_OPTION", "candidates": [cd1, cd2]}
                        if op_cmp == "ALTITUDE_CMP":
                            prog["alt_stat"] = "TOP" if re.search(r"(?i)\btop\s+of\b", ql) else "MEDIAN"
                        if validate_l1_step3(prog, pub)[0]:
                            return prog

    return None


def parse_atomic_bbox_response_v3(raw_text: str, adapter_family: str = "qwen") -> Dict[str, Any]:
    """Gemma-3 native [ymin,xmin,ymax,xmax] box_2d parser + strict coordinate validator."""
    r2 = parse_atomic_bbox_response(raw_text, adapter_family=adapter_family)
    if r2["status"] != "REJECTED" or adapter_family != "gemma3":
        return r2

    try:
        data = strict_json_loads(raw_text)
    except Exception:
        return r2
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        return r2
    if len(data) == 0:
        return {"status": "REPORTED_ABSENT", "boxes_1000": [], "labels": [], "reason": "empty_array"}

    boxes, labels = [], []
    for item in data:
        if not isinstance(item, dict):
            return r2
        lbl = item.get("label", "entity")
        if not isinstance(lbl, str) or not lbl.strip():
            lbl = "entity"
        if "box_2d" in item and isinstance(item["box_2d"], list) and len(item["box_2d"]) == 4:
            vals = [_safe_float(v) for v in item["box_2d"]]
            if any(v is None for v in vals):
                return r2
            ymin, xmin, ymax, xmax = vals  # type: ignore[misc]
            x1, y1, x2, y2 = xmin, ymin, xmax, ymax
        elif "bbox_2d" in item and isinstance(item["bbox_2d"], list) and len(item["bbox_2d"]) == 4:
            vals = [_safe_float(v) for v in item["bbox_2d"]]
            if any(v is None for v in vals):
                return r2
            x1, y1, x2, y2 = vals  # type: ignore[misc]
        else:
            return r2
        if not (0.0 <= x1 < x2 <= 1000.0 and 0.0 <= y1 < y2 <= 1000.0):
            return r2
        boxes.append([x1, y1, x2, y2])
        labels.append(lbl.strip())

    st = "FOUND" if len(boxes) == 1 else "MULTIPLE_CANDIDATES"
    return {"status": st, "boxes_1000": boxes, "labels": labels, "reason": "OK_GEMMA_DIALECT"}


# =====================================================================
# SO(3)-equivariant geometry helpers
# =====================================================================
def _so3_equivariant_center(pts_w: np.ndarray, iters: int = 12) -> np.ndarray:
    """Compute the geometric median with Weiszfeld iteration, equivariant under Sim(3)."""
    p = np.asarray(pts_w, dtype=np.float64)
    if len(p) == 1:
        return p[0]
    y = np.mean(p, axis=0)
    for _ in range(iters):
        d = np.linalg.norm(p - y, axis=1)
        zero = d < 1e-9
        if zero.any():
            return p[zero][0]
        w = 1.0 / d
        y_new = np.sum(p * w[:, None], axis=0) / np.sum(w)
        if float(np.linalg.norm(y_new - y)) < 1e-8:
            return y_new
        y = y_new
    return y


def extract_core_gated_foreground_cloud(
    px_box: Sequence[float],
    orig_wh: Tuple[int, int],
    A_preproc: np.ndarray,
    local_pts_128: np.ndarray,
    conf_128: np.ndarray,
    Q_c2w: np.ndarray,
    C_w: np.ndarray,
    scene_scale: float,
    tile_clipped: bool = False,
) -> Optional[Dict[str, Any]]:
    """Extract full-box foreground points using core depth and positive confidence."""
    x1, y1, x2, y2 = [float(v) for v in px_box]
    ow, oh = float(orig_wh[0]), float(orig_wh[1])
    if x2 <= x1 or y2 <= y1 or ow <= 1 or oh <= 1:
        return None

    scale_128 = 127.0 / 517.0
    lp = np.asarray(local_pts_128, dtype=np.float64)
    cf = np.asarray(conf_128, dtype=np.float64)
    H128, W128 = lp.shape[:2]

    def _box_grid_bounds(bx1, by1, bx2, by2):
        p1 = A_preproc @ np.array([bx1, by1, 1.0], dtype=np.float64)
        p2 = A_preproc @ np.array([bx2, by2, 1.0], dtype=np.float64)
        gx1 = max(0, min(W128 - 1, int(math.floor(min(p1[0], p2[0]) * scale_128))))
        gx2 = max(gx1 + 1, min(W128, int(math.ceil(max(p1[0], p2[0]) * scale_128)) + 1))
        gy1 = max(0, min(H128 - 1, int(math.floor(min(p1[1], p2[1]) * scale_128))))
        gy2 = max(gy1 + 1, min(H128, int(math.ceil(max(p1[1], p2[1]) * scale_128)) + 1))
        return gx1, gy1, gx2, gy2

    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    qx, qy = 0.25 * (x2 - x1), 0.25 * (y2 - y1)
    cx1, cy1, cx2, cy2 = _box_grid_bounds(max(0.0, cx - qx), max(0.0, cy - qy), min(ow - 1.0, cx + qx), min(oh - 1.0, cy + qy))
    core_lp = lp[cy1:cy2, cx1:cx2].reshape(-1, 3)
    core_cf = cf[cy1:cy2, cx1:cx2].reshape(-1)
    core_v = np.all(np.isfinite(core_lp), axis=-1) & (core_lp[:, 2] > 1e-4) & np.isfinite(core_cf) & (core_cf > 1e-6)
    if core_v.sum() < 2:
        return None
    core_pts = core_lp[core_v]
    core_cfs = core_cf[core_v]
    if len(core_pts) >= 6:
        k_c = core_cfs >= np.percentile(core_cfs, 35)
        if k_c.sum() >= 3:
            core_pts = core_pts[k_c]
    d_core = float(np.median(core_pts[:, 2]))
    iqr_d = float(np.percentile(core_pts[:, 2], 75) - np.percentile(core_pts[:, 2], 25))

    mx, my = 0.03 * (x2 - x1), 0.03 * (y2 - y1)
    fx1, fy1, fx2, fy2 = _box_grid_bounds(max(0.0, x1 - mx), max(0.0, y1 - my), min(ow - 1.0, x2 + mx), min(oh - 1.0, y2 + my))
    full_lp = lp[fy1:fy2, fx1:fx2].reshape(-1, 3)
    full_cf = cf[fy1:fy2, fx1:fx2].reshape(-1)
    tol_z = max(2.5 * iqr_d, 0.55 * max(1e-4, d_core), 1.05 * max(1e-4, scene_scale))
    fg_mask = (
        np.all(np.isfinite(full_lp), axis=-1)
        & (full_lp[:, 2] > 1e-4)
        & np.isfinite(full_cf)
        & (full_cf > 1e-6)
        & (np.abs(full_lp[:, 2] - d_core) <= tol_z)
    )
    conf_thr = float(np.percentile(core_cfs, 20))
    fg_mask_c = fg_mask & (full_cf >= conf_thr)
    if fg_mask_c.sum() >= 6:
        fg_mask = fg_mask_c
    if fg_mask.sum() < 4:
        return None

    pts_c = full_lp[fg_mask]
    pts_w = (np.asarray(Q_c2w, dtype=np.float64) @ pts_c.T).T + np.asarray(C_w, dtype=np.float64)
    trunc_h = tile_clipped or (x1 <= 0.01 * ow) or (x2 >= 0.99 * ow)
    trunc_v = tile_clipped or (y1 <= 0.01 * oh) or (y2 >= 0.99 * oh)
    return {
        "pts_w": pts_w,
        "pts_c": pts_c,
        "centroid_w": _so3_equivariant_center(pts_w),
        "d_core": d_core,
        "trunc_horiz": trunc_h,
        "trunc_vert": trunc_v,
        "trunc_any": trunc_h or trunc_v,
    }


def _min_area_obb_extents_2d(pts_2d: np.ndarray) -> Tuple[float, float]:
    """Find the minimum-area 2D oriented box by edge projection, with PCA spans for collinear sets."""
    p = np.asarray(pts_2d, dtype=np.float64)
    if len(p) < 2:
        return 0.0, 0.0
    mu = np.mean(p, axis=0)
    pc = p - mu
    _, _, vt = np.linalg.svd(pc, full_matrices=False)
    proj = pc @ vt.T
    if len(p) >= 8:
        lo = np.percentile(proj, 3, axis=0)
        hi = np.percentile(proj, 97, axis=0)
        keep = np.all((proj >= lo) & (proj <= hi), axis=1)
        q = p[keep] if keep.sum() >= 4 else p
    else:
        q = p

    from scipy.spatial import ConvexHull
    try:
        hull = q[ConvexHull(q).vertices]
    except Exception:
        # For collinear points, compute spans along the PCA axes.
        q_pc = (q - np.mean(q, axis=0)) @ vt.T
        spans = np.max(q_pc, axis=0) - np.min(q_pc, axis=0)
        return float(max(spans)), float(min(spans))

    best_area = float("inf")
    best_sides = (0.0, 0.0)
    m = len(hull)
    for i in range(m):
        edge = hull[(i + 1) % m] - hull[i]
        en = float(np.linalg.norm(edge))
        if en < 1e-12:
            continue
        u = edge / en
        v = np.array([-u[1], u[0]], dtype=np.float64)
        s_u = float(np.max(hull @ u) - np.min(hull @ u))
        s_v = float(np.max(hull @ v) - np.min(hull @ v))
        area = s_u * s_v
        if area < best_area:
            best_area = area
            best_sides = (max(s_u, s_v), min(s_u, s_v))
    return best_sides


def measure_world_extents(pts_w: np.ndarray, up_world: np.ndarray) -> Dict[str, float]:
    u = np.asarray(up_world, dtype=np.float64)
    u = u / max(1e-9, float(np.linalg.norm(u)))
    ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.8 else np.array([0.0, 0.0, 1.0])
    e1 = ref - (ref @ u) * u
    e1 /= max(1e-9, float(np.linalg.norm(e1)))
    e2 = np.cross(u, e1)
    z = pts_w @ u
    h_span = float(np.percentile(z, 97) - np.percentile(z, 3))
    alt_med = float(np.median(z))
    alt_top = float(np.percentile(z, 97))
    pts_2d = np.column_stack([pts_w @ e1, pts_w @ e2])
    l_max, l_min = _min_area_obb_extents_2d(pts_2d)
    eps = 1e-6
    log_vol = (math.log(max(eps, h_span)) + math.log(max(eps, l_max)) + math.log(max(eps, l_min))) / 3.0
    return {
        "HEIGHT": h_span,
        "HORIZ_LENGTH": l_max,
        "HORIZ_WIDTH": l_min,
        "VOLUME_3D": math.exp(log_vol),
        "ALTITUDE": alt_med,
        "ALTITUDE_TOP": alt_top,
    }


# =====================================================================
# Bidirectional 3D covisibility on the 128x128 sample grid
# =====================================================================
def _fit_grid_pinhole_128(lp_128: np.ndarray, cf_128: Optional[np.ndarray] = None) -> Optional[Tuple[float, float, float, float]]:
    """Fit exact 128-grid intrinsics gx = fx*(X/Z)+cx, gy = fy*(Y/Z)+cy directly from valid local_pts_128."""
    lp = np.asarray(lp_128, dtype=np.float64)
    H, W, _ = lp.shape
    ys, xs = np.mgrid[0:H, 0:W]
    Z = lp[..., 2]
    v = np.all(np.isfinite(lp), axis=-1) & (Z > 1e-4)
    if cf_128 is not None:
        cf = np.asarray(cf_128, dtype=np.float64)
        v &= np.isfinite(cf) & (cf > 1e-6)
    if int(v.sum()) < 16:
        return None
    rx = lp[..., 0][v] / Z[v]
    ry = lp[..., 1][v] / Z[v]
    gx = xs[v].astype(np.float64)
    gy = ys[v].astype(np.float64)
    fx, cx = np.linalg.lstsq(np.column_stack([rx, np.ones_like(rx)]), gx, rcond=None)[0]
    fy, cy = np.linalg.lstsq(np.column_stack([ry, np.ones_like(ry)]), gy, rcond=None)[0]
    if not (math.isfinite(fx) and math.isfinite(fy) and fx > 0.5 and fy > 0.5):
        return None
    return float(fx), float(fy), float(cx), float(cy)


def compute_bidirectional_covis_and_rot_div(
    geom: Dict[str, Any],
    v1_idx: int,
    v2_idx: int,
    aux_geoms: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """Return the minimum of the two directional depth-consistent reprojection inlier fractions.
    Fit the reprojection model directly on the cached 128x128 grids.
    """
    Q_p = [np.asarray(q, dtype=np.float64) for q in geom["Q_c2w"]]
    C_p = [np.asarray(c, dtype=np.float64) for c in geom["C_w"]]
    lp_all = geom["local_pts_128"]
    cf_all = geom["conf_128"]
    k128_cache: Dict[int, Optional[Tuple[float, float, float, float]]] = {}

    def _covis_one_way(src: int, dst: int) -> Tuple[float, bool]:
        lp_s = np.asarray(lp_all[src], dtype=np.float64)
        cf_s = np.asarray(cf_all[src], dtype=np.float64)
        lp_d = np.asarray(lp_all[dst], dtype=np.float64)
        cf_d = np.asarray(cf_all[dst], dtype=np.float64)
        z_d = lp_d[..., 2]
        valid_s = np.all(np.isfinite(lp_s), axis=-1) & (lp_s[..., 2] > 1e-4) & np.isfinite(cf_s) & (cf_s > 1e-6)
        valid_d = np.all(np.isfinite(lp_d), axis=-1) & (z_d > 1e-4) & np.isfinite(cf_d) & (cf_d > 1e-6)
        if int(valid_s.sum()) < 16 or int(valid_d.sum()) < 16:
            return 0.0, False
        if dst not in k128_cache:
            k128_cache[dst] = _fit_grid_pinhole_128(lp_d, cf_d)
        k128 = k128_cache[dst]
        if k128 is None:
            return 0.0, False
        fx, fy, cx, cy = k128

        pts_w = (Q_p[src] @ lp_s[valid_s].T).T + C_p[src]
        R_d, t_d = c2w_to_w2c(Q_p[dst], C_p[dst])
        pts_d = (R_d @ pts_w.T).T + t_d
        z_proj = pts_d[:, 2]
        pos = z_proj > 1e-4
        if int(pos.sum()) == 0:
            return 0.0, True
        gx = np.rint(fx * (pts_d[pos, 0] / z_proj[pos]) + cx).astype(np.int32)
        gy = np.rint(fy * (pts_d[pos, 1] / z_proj[pos]) + cy).astype(np.int32)
        H128, W128 = z_d.shape
        inb = (gx >= 0) & (gx < W128) & (gy >= 0) & (gy < H128)
        if int(inb.sum()) == 0:
            return 0.0, True
        z_ref = z_d[gy[inb], gx[inb]]
        c_ref = cf_d[gy[inb], gx[inb]]
        z_p_in = z_proj[pos][inb]
        ok_d = (
            np.isfinite(z_ref)
            & (z_ref > 1e-4)
            & np.isfinite(c_ref)
            & (c_ref > 1e-6)
            & (np.abs(z_p_in - z_ref) / np.maximum(1e-4, z_ref) < 0.25)
        )
        return float(ok_d.sum()) / float(valid_s.sum()), True

    cov12, gok12 = _covis_one_way(v1_idx, v2_idx)
    cov21, gok21 = _covis_one_way(v2_idx, v1_idx)
    geom_invalid = not (gok12 and gok21)
    c_covis = min(cov12, cov21)

    all_geoms = [geom] + list(aux_geoms)
    rel_rots = []
    for g in all_geoms:
        Qg = g["Q_c2w"]
        if v1_idx < len(Qg) and v2_idx < len(Qg):
            rel_rots.append(np.asarray(Qg[v1_idx], dtype=np.float64).T @ np.asarray(Qg[v2_idx], dtype=np.float64))
    delta_rot_max = 0.0
    for i in range(len(rel_rots)):
        for j in range(i + 1, len(rel_rots)):
            d_deg = math.degrees(rotation_geodesic_rad(rel_rots[i], rel_rots[j]))
            if d_deg > delta_rot_max:
                delta_rot_max = d_deg

    # Invalid or zero-confidence geometry cannot certify unobservability.
    unobs = (not geom_invalid) and (
        (c_covis < 0.03 and delta_rot_max > 45.0)
        or (c_covis < 0.15 and delta_rot_max > 80.0)
        or (c_covis < 0.005)
    )
    return {
        "c_covis": float(c_covis),
        "delta_rot_max_deg": float(delta_rot_max),
        "geom_invalid": bool(geom_invalid),
        "unobservable_cert": bool(unobs),
    }


def _norm_horiz(v: np.ndarray, u: np.ndarray) -> Optional[np.ndarray]:
    vp = np.asarray(v, dtype=np.float64) - float(np.dot(v, u)) * np.asarray(u, dtype=np.float64)
    n = float(np.linalg.norm(vp))
    return None if n < 1e-6 else (vp / n)


def eval_l1_step3_on_scene(
    pub: Dict[str, Any],
    prog: Optional[Dict[str, Any]],
    geom: Dict[str, Any],
    cand_boxes_by_key: Dict[Tuple[int, str], List[Dict[str, Any]]],
    native_pred: Optional[int],
    aux_geoms: Sequence[Dict[str, Any]] = (),
    ground_status_by_key: Optional[Dict[Tuple[int, str], str]] = None,
) -> Dict[str, Any]:
    if native_pred is None:
        raise ValueError("Missing native_pred baseline")

    fallback = {
        "pred": int(native_pred),
        "adopted": False,
        "op": prog.get("op", "UNK") if isinstance(prog, dict) else "UNK",
        "status": "FALLBACK_NATIVE",
        "raw_geom_state": None,
    }
    if not isinstance(prog, dict) or prog.get("op") == "UNK":
        return fallback

    ok, why = validate_l1_step3(prog, pub)
    if not ok:
        return dict(fallback, status=f"REJECT_L1:{why}")

    op = prog["op"]
    opts = pub["options_shuffled"]
    cbd_idx = find_cbd_option_idx(opts)
    gstats = ground_status_by_key or {}

    Q_list = [np.asarray(q, dtype=np.float64) for q in geom["Q_c2w"]]
    C_list = [np.asarray(c, dtype=np.float64) for c in geom["C_w"]]
    M = len(Q_list)
    prog_views = [int(v) - 1 for v in prog.get("views", []) if isinstance(v, int) and 1 <= int(v) <= M] or list(range(M))
    sc = max(1e-4, float(geom["scene_scale"][0]) if np.ndim(geom["scene_scale"]) > 0 else float(geom["scene_scale"]))
    up_world = -Q_list[0] @ np.array([0.0, 1.0, 0.0])
    up_world = up_world / max(1e-9, float(np.linalg.norm(up_world)))

    if op in {"CAM", "SECTOR", "DIST", "DYN"}:
        from atlas3d_v2.step2_core import eval_l1_program_on_scene
        # Check whether grounding explicitly reported the SECTOR target absent.
        if op == "SECTOR" and cbd_idx is not None and isinstance(prog.get("target"), dict) and prog["target"].get("kind") in {"ENTITY", "MARKER"}:
            t_ph = canonical_phrase(deref_span(pub, prog["target"].get("span")) or "")
            if t_ph and all(gstats.get((f, t_ph)) == "REPORTED_ABSENT" and not cand_boxes_by_key.get((f, t_ph)) for f in prog_views):
                return {"pred": cbd_idx, "adopted": True, "op": op, "status": "OK_OBS_GATE_SECTOR_ABSENT", "raw_geom_state": {"op": op, "absent": t_ph}}
        if op == "SECTOR" and cbd_idx is not None and prog.get("target") != "OPTIONS":
            non_cbd_opts = [o for i, o in enumerate(opts) if i != cbd_idx]
            idx_map = [i for i in range(len(opts)) if i != cbd_idx]
            if len(non_cbd_opts) < 2:
                return dict(fallback, status="REJECT_SECTOR_TOO_FEW_NON_CBD_OPTS")
            pub_sub = dict(pub, options_shuffled=non_cbd_opts)
            res = eval_l1_program_on_scene(pub_sub, prog, geom, cand_boxes_by_key, native_pred=0)
            if res["adopted"]:
                res["pred"] = idx_map[int(res["pred"])]
                return res
            res["pred"] = int(native_pred)
        else:
            res = eval_l1_program_on_scene(pub, prog, geom, cand_boxes_by_key, native_pred=native_pred)
        if not res["adopted"] and cbd_idx is not None:
            if res["status"] == "HEADING_DEGENERATE":
                return {"pred": cbd_idx, "adopted": True, "op": op, "status": "OK_OBS_GATE_MISSING_HEADING", "raw_geom_state": {"op": op, "cbd_cert": res["status"]}}
        return res

    def _lift_fg_clouds(span_dict: Dict[str, int], frames_prefer: Optional[Sequence[int]] = None) -> Tuple[List[Dict[str, Any]], bool]:
        """Return canonically sorted clouds and whether all detections were explicitly reported absent."""
        phrase = deref_span(pub, span_dict)
        kph = canonical_phrase(phrase or "")
        fr_list = list(frames_prefer) if frames_prefer is not None else list(prog_views)
        out = []
        all_reported_absent = bool(fr_list)
        for f in fr_list:
            st = gstats.get((f, kph))
            if st != "REPORTED_ABSENT":
                all_reported_absent = False
            raw_items = list(cand_boxes_by_key.get((f, kph), []))
            raw_items.sort(key=lambda c: tuple(round(float(x), 4) for x in c["px_box"]) + (1 if c.get("tile_clipped") else 0,))
            for c_item in raw_items:
                fg = extract_core_gated_foreground_cloud(
                    c_item["px_box"],
                    tuple(int(x) for x in geom["orig_wh"][f]),
                    geom["A_preproc"][f],
                    geom["local_pts_128"][f],
                    geom["conf_128"][f],
                    Q_list[f],
                    C_list[f],
                    sc,
                    tile_clipped=bool(c_item.get("tile_clipped", False)),
                )
                if fg is not None:
                    fg["frame_idx"] = f
                    fg["px_box"] = list(c_item["px_box"])
                    out.append(fg)
        return out, (all_reported_absent and len(out) == 0)

    # ---- POSE ----
    if op == "POSE":
        prog_c, canon_flag = canonicalize_pose_slots(pub["question"], prog, M)
        i1 = int(prog_c["origin"]["camera"]) - 1
        i2 = int(prog_c["target"]["camera"]) - 1
        if cbd_idx is not None:
            cert = compute_bidirectional_covis_and_rot_div(geom, i1, i2, aux_geoms=aux_geoms)
            if cert["unobservable_cert"]:
                return {"pred": cbd_idx, "adopted": True, "op": "POSE", "status": "OK_OBS_GATE_UNOBSERVABLE_POSE", "raw_geom_state": {"op": "POSE", "origin": i1 + 1, "target": i2 + 1, **cert}}

        rp = op_rel_pose_frame(Q_list[i1], C_list[i1], Q_list[i2], C_list[i2])
        sub_t = prog_c.get("pose_subtype", "REL_CAM_POSITION")
        az = rp["heading_c2_in_c1_az_deg"] if (sub_t == "REL_VIEW_TURN" or prog_c["test"] == "CAM_HEADING") else rp["pos_c2_in_c1_az_deg"]
        if az is None:
            if cbd_idx is not None:
                return {"pred": cbd_idx, "adopted": True, "op": "POSE", "status": "OK_OBS_GATE_COINCIDENT", "raw_geom_state": {"op": "POSE", "origin": i1 + 1, "target": i2 + 1}}
            return dict(fallback, status="FALLBACK_POSE_UNDEFINED_AZ")
        non_cbd = [(oi, _option_target_azimuth_deg(o)) for oi, o in enumerate(opts) if oi != cbd_idx]
        if len(non_cbd) < 2 or any(oaz is None for _, oaz in non_cbd):
            return dict(fallback, status="REJECT_INCOMPLETE_AZ_OPTIONS")
        diffs = sorted((_ang_diff_deg(az, t_az), oi) for oi, t_az in non_cbd if t_az is not None)
        if diffs[1][0] - diffs[0][0] >= 6.0:
            return {
                "pred": diffs[0][1], "adopted": True, "op": "POSE", "status": "OK_POSE_V3",
                "raw_geom_state": {"op": "POSE", "origin": i1 + 1, "target": i2 + 1, "canonicalized": canon_flag, "az_deg": float(az), "dist_scene_units": float(rp["dist"] / sc)},
            }
        return dict(fallback, status="FALLBACK_POSE_TIE")

    # ---- COMPASS_WORLD_FRAME ----
    if op == "COMPASS_WORLD_FRAME":
        ca_clouds, _ = _lift_fg_clouds(prog["calib_anchor"]["span"], frames_prefer=prog_views)
        qt_clouds, qt_abs = _lift_fg_clouds(prog["query_target"]["span"], frames_prefer=prog_views)
        if not ca_clouds or not qt_clouds:
            if cbd_idx is not None and qt_abs:
                return {"pred": cbd_idx, "adopted": True, "op": op, "status": "OK_OBS_GATE_COMPASS_ABSENT", "raw_geom_state": {"op": op}}
            return dict(fallback, status="FALLBACK_COMPASS_MISSING_ENTITY")

        # Check covisibility across anchor and query target frame pairs.
        ca_frames = sorted({c["frame_idx"] for c in ca_clouds})
        qt_frames = sorted({c["frame_idx"] for c in qt_clouds})
        obs_pairs = set()
        all_unobs_certs = []
        any_invalid_geom = False
        for fa in ca_frames:
            for fq in qt_frames:
                if fa == fq:
                    obs_pairs.add((fa, fq))
                else:
                    cert = compute_bidirectional_covis_and_rot_div(geom, fa, fq, aux_geoms=aux_geoms)
                    if cert.get("geom_invalid"):
                        any_invalid_geom = True
                    elif cert["unobservable_cert"]:
                        all_unobs_certs.append(cert)
                    else:
                        obs_pairs.add((fa, fq))
        if not obs_pairs:
            if cbd_idx is not None and all_unobs_certs and not any_invalid_geom:
                return {"pred": cbd_idx, "adopted": True, "op": op, "status": "OK_OBS_GATE_COMPASS_UNOBS", "raw_geom_state": {"op": op, **all_unobs_certs[0]}}
            return dict(fallback, status="FALLBACK_COMPASS_NO_OBS_PAIR")
        keep_ca_f = {fa for fa, _ in obs_pairs}
        keep_qt_f = {fq for _, fq in obs_pairs}
        ca_clouds = [c for c in ca_clouds if c["frame_idx"] in keep_ca_f]
        qt_clouds = [c for c in qt_clouds if c["frame_idx"] in keep_qt_f]

        ca_pts = np.vstack([c["pts_w"] for c in ca_clouds])
        ca_cent = _so3_equivariant_center(ca_pts)
        qt_pts = np.vstack([c["pts_w"] for c in qt_clouds])
        qt_cent = _so3_equivariant_center(qt_pts)

        all_gpts = np.asarray(geom["grid_pts"], dtype=np.float64).reshape(-1, 3)
        all_gpts = all_gpts[np.all(np.isfinite(all_gpts), axis=-1)]
        box_mid = 0.5 * (np.percentile(all_gpts, 5, axis=0) + np.percentile(all_gpts, 95, axis=0)) if len(all_gpts) >= 16 else np.mean(np.vstack(C_list), axis=0)
        c_int = 0.5 * (box_mid + np.mean(np.vstack(C_list), axis=0))

        def _outward_wall_vec(pts_w: np.ndarray, cent_w: np.ndarray, obs_cam: np.ndarray) -> Optional[np.ndarray]:
            u_ray = _norm_horiz(cent_w - c_int, up_world)
            if len(pts_w) >= 12:
                pc = pts_w - np.mean(pts_w, axis=0)
                cov = (pc.T @ pc) / max(1, len(pc))
                evals, evecs = np.linalg.eigh(cov)
                # Require a second significant eigenvalue to fit a plane.
                v_min = evecs[:, 0]
                v_hor = _norm_horiz(v_min, up_world)
                horiz_ratio = float(np.linalg.norm(v_min - np.dot(v_min, up_world) * up_world))
                if (
                    evals[1] > 1e-6 * (sc ** 2)
                    and evals[1] / max(evals[2], 1e-12) > 0.05
                    and evals[0] / evals[1] < 0.12
                    and horiz_ratio > 0.75
                    and v_hor is not None
                ):
                    if float(np.dot(v_hor, obs_cam - cent_w)) < 0.0:
                        v_hor = -v_hor
                    u_norm = -v_hor
                    if u_ray is not None:
                        if float(np.dot(u_norm, u_ray)) > 0.0:
                            return u_norm
                        if float(np.dot(u_norm, u_ray)) <= -0.2:
                            return None
                    return u_norm
            return u_ray

        cm = prog["calib_mode"]
        if cm in {"ON_CARDINAL_WALL", "WALL_AWAY_EGO"}:
            u1 = _outward_wall_vec(ca_pts, ca_cent, C_list[ca_clouds[0]["frame_idx"]])
            if u1 is None:
                return dict(fallback, status="FALLBACK_COMPASS_WALL_AMBIG")
        elif cm == "FACING_CARDINAL":
            if not _FACING_CAM_RE.search(str(pub.get("question") or "")):
                return dict(fallback, status="FALLBACK_COMPASS_NON_CAM_FACING")
            ci_cal = int(prog["views"][0]) - 1
            u1 = _norm_horiz(Q_list[ci_cal] @ np.array([0.0, 0.0, 1.0]), up_world)
        else:
            cr_clouds, _ = _lift_fg_clouds(prog["calib_ref"]["span"], frames_prefer=prog_views)
            if not cr_clouds:
                return dict(fallback, status="FALLBACK_COMPASS_MISSING_REF")
            cr_cent = _so3_equivariant_center(np.vstack([c["pts_w"] for c in cr_clouds]))
            u1 = _norm_horiz(ca_cent - cr_cent, up_world)
        if u1 is None:
            return dict(fallback, status="FALLBACK_COMPASS_DEGEN_U1")

        # Require directional agreement across detections of the same entity.
        if cm == "VECTOR_A_TO_B_CARDINAL":
            qo = prog.get("query_origin")
            qo_list = [None]
            if isinstance(qo, dict) and "span" in qo:
                qo_list, _ = _lift_fg_clouds(qo["span"], frames_prefer=prog_views)
                if not qo_list:
                    return dict(fallback, status="FALLBACK_COMPASS_MISSING_QORIG")
            if max(len(ca_clouds), len(cr_clouds), len(qt_clouds), len(qo_list)) > 1:
                from itertools import product
                det_winners = set()
                parsed_c_chk = [(oi, parse_cardinal_deg(o)) for oi, o in enumerate(opts) if oi != cbd_idx]
                if len(parsed_c_chk) >= 2 and all(v is not None for _, v in parsed_c_chk):
                    cal_rad_c = math.radians(float(prog["calib_azimuth_deg"]))
                    combos = list(product(ca_clouds, cr_clouds, qt_clouds, qo_list))[:32]
                    for ca_c, cr_c, qt_c, qo_c in combos:
                        u1_d = _norm_horiz(ca_c["centroid_w"] - cr_c["centroid_w"], up_world)
                        if u1_d is None:
                            return dict(fallback, status="FALLBACK_COMPASS_MULTI_DET_AMBIG")
                        u2_d = _norm_horiz(np.cross(u1_d, up_world), up_world)
                        if u2_d is None:
                            return dict(fallback, status="FALLBACK_COMPASS_MULTI_DET_AMBIG")
                        eN_d = math.cos(cal_rad_c) * u1_d - math.sin(cal_rad_c) * u2_d
                        eE_d = math.sin(cal_rad_c) * u1_d + math.cos(cal_rad_c) * u2_d
                        if qo in (None, "ROOM_INTERIOR"):
                            op_d = c_int
                        elif isinstance(qo, dict) and "camera" in qo:
                            op_d = C_list[int(qo["camera"]) - 1]
                        else:
                            op_d = qo_c["centroid_w"]
                        qv_d = _norm_horiz(qt_c["centroid_w"] - op_d, up_world)
                        if qv_d is None:
                            return dict(fallback, status="FALLBACK_COMPASS_MULTI_DET_AMBIG")
                        az_d = math.degrees(math.atan2(float(eE_d @ qv_d), float(eN_d @ qv_d))) % 360.0
                        df_d = sorted((_ang_diff_deg(az_d, v), oi) for oi, v in parsed_c_chk if v is not None)
                        det_winners.add(df_d[0][1])
                    if len(det_winners) != 1:
                        return dict(fallback, status="FALLBACK_COMPASS_MULTI_DET_AMBIG")

        u2_raw = np.cross(u1, up_world)
        u2 = u2_raw / max(1e-9, float(np.linalg.norm(u2_raw)))

        if cm == "WALL_AWAY_EGO" and prog["query_mode"] == "REL_EGO_SECTOR":
            f_ego = -u1
            q_vec = _norm_horiz(qt_cent - ca_cent, up_world)
            if q_vec is None or float(np.linalg.norm(qt_cent - ca_cent)) / sc < 0.08:
                return dict(fallback, status="FALLBACK_COMPASS_EGO_DISK")
            b_ego = build_right_handed_basis(f_ego, up_world, HeadingSource.DIRECTED_PART_ENDPOINTS)
            az = math.degrees(math.atan2(float(b_ego["right"] @ q_vec), float(b_ego["forward"] @ q_vec))) % 360.0
            parsed = [(oi, parse_intrinsic_side_deg(o)) for oi, o in enumerate(opts) if oi != cbd_idx]
            if len(parsed) < 2 or any(v is None for _, v in parsed):
                return dict(fallback, status="REJECT_COMPASS_EGO_OPTS")
            diffs = sorted((_ang_diff_deg(az, v), oi) for oi, v in parsed if v is not None)
            if diffs[1][0] - diffs[0][0] >= 8.0:
                return {"pred": diffs[0][1], "adopted": True, "op": op, "status": "OK_COMPASS_WALL_AWAY_EGO", "raw_geom_state": {"op": op, "az_deg": float(az)}}
            return dict(fallback, status="FALLBACK_COMPASS_TIE")

        cal_rad = math.radians(float(prog["calib_azimuth_deg"]))
        e_N = math.cos(cal_rad) * u1 - math.sin(cal_rad) * u2
        e_E = math.sin(cal_rad) * u1 + math.cos(cal_rad) * u2
        if prog["query_mode"] == "ON_WHICH_WALL":
            q_vec = _outward_wall_vec(qt_pts, qt_cent, C_list[qt_clouds[0]["frame_idx"]])
        else:
            qo = prog.get("query_origin")
            if qo in (None, "ROOM_INTERIOR"):
                orig_p = c_int
            elif isinstance(qo, dict) and "camera" in qo:
                orig_p = C_list[int(qo["camera"]) - 1]
            else:
                qo_c, _ = _lift_fg_clouds(qo["span"])
                if not qo_c:
                    return dict(fallback, status="FALLBACK_COMPASS_MISSING_QORIG")
                orig_p = _so3_equivariant_center(np.vstack([c["pts_w"] for c in qo_c]))
            if float(np.linalg.norm(qt_cent - orig_p)) / sc < 0.08:
                return dict(fallback, status="FALLBACK_COMPASS_DISK")
            q_vec = _norm_horiz(qt_cent - orig_p, up_world)
        if q_vec is None:
            return dict(fallback, status="FALLBACK_COMPASS_DEGEN_QVEC")
        alpha_q = math.degrees(math.atan2(float(e_E @ q_vec), float(e_N @ q_vec))) % 360.0
        parsed_c = [(oi, parse_cardinal_deg(o)) for oi, o in enumerate(opts) if oi != cbd_idx]
        if len(parsed_c) < 2 or any(v is None for _, v in parsed_c):
            return dict(fallback, status="REJECT_COMPASS_CARDINAL_OPTS")
        diffs = sorted((_ang_diff_deg(alpha_q, v), oi) for oi, v in parsed_c if v is not None)
        if diffs[1][0] - diffs[0][0] >= 8.0:
            return {"pred": diffs[0][1], "adopted": True, "op": op, "status": "OK_COMPASS_WORLD", "raw_geom_state": {"op": op, "cardinal_deg": float(alpha_q)}}
        return dict(fallback, status="FALLBACK_COMPASS_TIE")

    # ---- EXTENT_CMP & ALTITUDE_CMP ----
    if op in {"EXTENT_CMP", "ALTITUDE_CMP"}:
        dim = prog["dimension"]
        pol = prog["polarity"]
        amode = prog.get("answer_mode", "ENTITY_OPTION")
        cand_vals = []
        trunc_flags = []
        for cd in prog["candidates"]:
            fr_pref = [int(cd["camera"]) - 1] if cd.get("camera") is not None else list(prog_views)
            clouds, _ = _lift_fg_clouds(cd["span"], frames_prefer=fr_pref)
            if not clouds:
                return dict(fallback, status="FALLBACK_EXTENT_MISSING_CAND")
            dim_key_trunc = "trunc_vert" if dim in {"HEIGHT", "ALTITUDE"} else ("trunc_horiz" if "HORIZ" in dim else "trunc_any")
            uncropped = [c for c in clouds if not c[dim_key_trunc]]
            use_clouds = uncropped if uncropped else clouds
            all_trunc = (len(uncropped) == 0)
            pts_w = np.vstack([c["pts_w"] for c in use_clouds])
            ext = measure_world_extents(pts_w, up_world)
            stat_key = ("ALTITUDE_TOP" if prog.get("alt_stat") == "TOP" else "ALTITUDE") if dim == "ALTITUDE" else dim
            val = float(ext[stat_key]) * float(cd.get("mult", 1.0))
            cand_vals.append((val, int(cd["option_idx"]), all_trunc))
            trunc_flags.append(all_trunc)

        (v0, o0, t0), (v1, o1, t1) = cand_vals
        if dim != "ALTITUDE":
            rel_diff = abs(v0 - v1) / max(abs(v0), abs(v1), 1e-6)
            if rel_diff < 0.12:
                return dict(fallback, status="FALLBACK_EXTENT_LOW_MARGIN")
            win_idx = 0 if ((pol == "LARGER" and v0 > v1) or (pol == "SMALLER" and v0 < v1)) else 1
            # Reject if both extents are cropped or a cropped extent could exceed the other.
            if t0 and t1:
                return dict(fallback, status="EXTENT_CROPPED_AMBIGUOUS")
            if pol == "LARGER" and cand_vals[1 - win_idx][2]:
                return dict(fallback, status="EXTENT_CROPPED_AMBIGUOUS")
            if pol == "SMALLER" and cand_vals[win_idx][2]:
                return dict(fallback, status="EXTENT_CROPPED_AMBIGUOUS")
        else:
            if abs(v0 - v1) / sc < 0.05:
                return dict(fallback, status="FALLBACK_ALTITUDE_LOW_MARGIN")
            win_idx = 0 if ((pol == "LARGER" and v0 > v1) or (pol == "SMALLER" and v0 < v1)) else 1

        if amode == "YES_NO":
            yn_pair = _yes_no_option_indices(opts)
            if yn_pair is None:
                return dict(fallback, status="REJECT_YES_NO_OPTS")
            win_opt = yn_pair[0] if win_idx == 0 else yn_pair[1]
        else:
            win_opt = cand_vals[win_idx][1]
        return {
            "pred": win_opt, "adopted": True, "op": op, "status": f"OK_{op}",
            "raw_geom_state": {"op": op, "dim": dim, "pol": pol, "vals": {deref_span(pub, prog["candidates"][0]["span"]): v0, deref_span(pub, prog["candidates"][1]["span"]): v1}, "trunc": trunc_flags},
        }

    # ---- VIEW_SIDE ----
    if op == "VIEW_SIDE":
        k1 = int(prog["ref_view"]["camera"]) - 1
        k2 = int(prog["query_view"]["camera"]) - 1
        t_clouds, t_abs = _lift_fg_clouds(prog["target_entity"]["span"], frames_prefer=prog_views)
        if not t_clouds:
            if cbd_idx is not None and t_abs:
                return {"pred": cbd_idx, "adopted": True, "op": op, "status": "OK_OBS_GATE_VIEW_SIDE_ABSENT", "raw_geom_state": {"op": op}}
            return dict(fallback, status="FALLBACK_VIEW_SIDE_MISSING_ENTITY")
        p_X = _so3_equivariant_center(np.vstack([c["pts_w"] for c in t_clouds]))
        d1_h, d2_h = C_list[k1] - p_X, C_list[k2] - p_X
        v1, v2 = _norm_horiz(d1_h, up_world), _norm_horiz(d2_h, up_world)
        if v1 is None or v2 is None or float(np.linalg.norm(d1_h - np.dot(d1_h, up_world) * up_world)) < 0.08 * sc or float(np.linalg.norm(d2_h - np.dot(d2_h, up_world) * up_world)) < 0.08 * sc:
            return dict(fallback, status="FALLBACK_VIEW_SIDE_ZENITH_DEGEN")

        if cbd_idx is not None:
            cert = compute_bidirectional_covis_and_rot_div(geom, k1, k2, aux_geoms=aux_geoms)
            if cert["unobservable_cert"]:
                return {"pred": cbd_idx, "adopted": True, "op": op, "status": "OK_OBS_GATE_VIEW_SIDE_UNOBS", "raw_geom_state": {"op": op, **cert}}

        cw_axis = np.cross(v1, up_world)
        d_theta = math.degrees(math.atan2(float(np.dot(cw_axis, v2)), float(np.dot(v1, v2))))
        vocab = prog["side_vocabulary"]
        s1_deg = parse_cardinal_deg(prog["ref_view"]["given_side"]) if vocab == "CARDINAL_8" else parse_intrinsic_side_deg(prog["ref_view"]["given_side"])
        if s1_deg is None:
            return dict(fallback, status="FALLBACK_VIEW_SIDE_BAD_REF")
        beta_2 = (s1_deg + d_theta) % 360.0
        parser_fn = parse_cardinal_deg if vocab == "CARDINAL_8" else parse_intrinsic_side_deg
        parsed_s = [(oi, parser_fn(o)) for oi, o in enumerate(opts) if oi != cbd_idx]
        if len(parsed_s) < 2 or any(v is None for _, v in parsed_s):
            return dict(fallback, status="REJECT_VIEW_SIDE_INCOMPLETE_OPTS")
        diffs = sorted((_ang_diff_deg(beta_2, v), oi) for oi, v in parsed_s if v is not None)
        if diffs[1][0] - diffs[0][0] >= 8.0:
            return {
                "pred": diffs[0][1], "adopted": True, "op": op, "status": "OK_VIEW_SIDE",
                "raw_geom_state": {"op": op, "s1_deg": s1_deg, "d_theta_cw": d_theta, "beta2_deg": beta_2},
            }
        return dict(fallback, status="FALLBACK_VIEW_SIDE_TIE")

    # ---- SINGLE_VIEW_3D_ORDER (Candidate consensus) ----
    if op == "SINGLE_VIEW_3D_ORDER":
        f_idx = int(prog["views"][0]) - 1
        t_kind = prog["test"]
        cand_lists = []
        for cd in prog["candidates"]:
            clouds, _ = _lift_fg_clouds(cd["span"], frames_prefer=[f_idx])
            if not clouds:
                return dict(fallback, status="FALLBACK_SV_MISSING_CAND")
            cand_lists.append((int(cd["option_idx"]), clouds))

        (o0, cl0), (o1, cl1) = cand_lists
        if len(cl0) * len(cl1) > 256:
            return dict(fallback, status="AMBIGUOUS_SV_TOO_MANY_CANDS")
        winners = set()
        rep_vals = None
        from itertools import product
        for c0, c1 in product(cl0, cl1):
            if t_kind in {"NEAREST", "FARTHEST"}:
                v0, v1 = float(c0["d_core"]), float(c1["d_core"])
                margin = abs(v0 - v1) / max(abs(v0), abs(v1), sc, 1e-4)
                win = (o0 if v0 < v1 else o1) if t_kind == "NEAREST" else (o0 if v0 > v1 else o1)
            else:
                v0 = float(np.median(c0["pts_w"] @ up_world))
                v1 = float(np.median(c1["pts_w"] @ up_world))
                # Normalize the translation-invariant height difference by scene scale.
                margin = abs(v0 - v1) / max(sc, 1e-4)
                win = (o0 if v0 > v1 else o1) if t_kind == "HIGHER" else (o0 if v0 < v1 else o1)
            if margin < 0.08:
                return dict(fallback, status="FALLBACK_SV_LOW_MARGIN")
            winners.add(win)
            if rep_vals is None:
                rep_vals = {opts[o0]: v0, opts[o1]: v1}
        if len(winners) != 1:
            return dict(fallback, status="AMBIGUOUS_SV_CANDIDATES")
        return {"pred": next(iter(winners)), "adopted": True, "op": op, "status": f"OK_SV_{t_kind}", "raw_geom_state": {"op": op, "test": t_kind, "vals": rep_vals}}

    return fallback
