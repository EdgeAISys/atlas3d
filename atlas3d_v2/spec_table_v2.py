"""Serialize typed 3D geometry for deterministic replay of spatial answers.

Validate fields and types by benchmark suite, operator, and mode. Reject
duplicate keys and recompute observability decisions from stored geometric
measurements. Round floating-point values to ten decimal places and include
full relative rotation matrices for camera motion and pose operators.
"""

import json
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from atlas3d_v2.so3_operators import op_cam_motion, op_rel_pose_frame
from atlas3d_v2.step1b_factorized_eval import (
    _ang_diff_deg,
    _option_target_azimuth_deg,
    score_cam_motion_options,
    score_euler_gl_options,
)
from atlas3d_v2.step2_core import canonical_phrase, deref_span, parse_dyn_options
from atlas3d_v2.step3_3dsr_adapter import (
    _match_entity_option_idx,
    _match_option_index,
    _proj_horiz,
    _quadrant_from_dir,
    canonical_entity_key,
    estimate_monocular_gravity_up,
    lift_single_view_box,
)
from atlas3d_v2.step3_core import (
    canonicalize_pose_slots,
    compute_bidirectional_covis_and_rot_div,
    find_cbd_option_idx,
    parse_cardinal_deg,
    parse_intrinsic_side_deg,
    validate_l1_step3,
)

SPEC_TABLE_V2_VERSION = "spec_table_v2.1"

_FORBIDDEN_KEY_RE = re.compile(
    r"(?i)(?:^|_)(?:gold|gt|label|answer|correct|target|pred|winner|chosen|choice|crop_heading|gate_code|status_kind|cannot_be_determined|absent_phrase|opt_text)(?:$|_)"
)
_FORBIDDEN_STR_VAL_RE = re.compile(
    r"(?i)(?:\b(?:correct\s+answer|chosen_index|gold_idx|cannot\s+be\s+determined|unable\s+to\s+determine)\b)"
)

ALLOWED_TOP_KEYS_BY_SUITE_OP: Dict[Tuple[str, str], Set[str]] = {
    ("STEP3", "CAM"): {"schema_ver", "suite", "op", "scene_scale", "test", "frame_pair", "d_right", "d_up", "d_fwd", "yaw_deg", "pitch_deg", "roll_deg", "rot_geodesic_deg", "R_rel_c1_c2"},
    ("STEP3", "POSE"): {"schema_ver", "suite", "op", "scene_scale", "obs_cam", "query_cam", "pose_subtype", "canonicalized", "baseline_dist_sc", "pos_az_deg", "heading_az_deg", "R_rel_c1_c2", "c_covis", "delta_rot_max_deg", "geom_invalid"},
    ("STEP3", "SECTOR"): {"schema_ver", "suite", "op", "scene_scale", "submode", "turn", "az_deg_after_turn", "observer_right_proj", "observer_cam", "query_test", "candidates_az", "subject_phrase", "views_checked", "detections_found", "heading_vec_norm", "az_deg", "pr_sc", "pf_sc"},
    ("STEP3", "DIST"): {"schema_ver", "suite", "op", "scene_scale", "test", "dists_sc"},
    ("STEP3", "DYN"): {"schema_ver", "suite", "op", "scene_scale", "entity", "frames", "d_right_in_c1", "d_up_in_c1", "d_fwd_in_c1", "d_radial_to_c1", "d_obj_norm"},
    ("STEP3", "COMPASS_WORLD_FRAME"): {"schema_ver", "suite", "op", "scene_scale", "submode", "az_deg", "cardinal_deg", "c_covis", "delta_rot_max_deg", "geom_invalid", "views_checked", "detections_found"},
    ("STEP3", "EXTENT_CMP"): {"schema_ver", "suite", "op", "scene_scale", "dim", "pol", "opt_schema", "cands"},
    ("STEP3", "ALTITUDE_CMP"): {"schema_ver", "suite", "op", "scene_scale", "dim", "pol", "opt_schema", "cands"},
    ("STEP3", "VIEW_SIDE"): {"schema_ver", "suite", "op", "scene_scale", "vocab", "subject_phrase", "s1_deg", "d_theta_cw", "beta2_deg", "c_covis", "delta_rot_max_deg", "geom_invalid", "views_checked", "detections_found"},
    ("STEP3", "SINGLE_VIEW_3D_ORDER"): {"schema_ver", "suite", "op", "scene_scale", "test", "cands"},
    ("3DSR", "ALTITUDE_CMP"): {"schema_ver", "suite", "op", "scene_scale", "up_axis", "gravity_mode", "polarity", "ent_a", "ent_b"},
    ("3DSR", "CAM_DIST"): {"schema_ver", "suite", "op", "scene_scale", "up_axis", "gravity_mode", "polarity", "camera_center_w", "ent_a", "ent_b"},
    ("3DSR", "OBJ_DIST"): {"schema_ver", "suite", "op", "scene_scale", "up_axis", "gravity_mode", "polarity", "ref_anchor", "cand_a", "cand_b"},
    ("3DSR", "VERTICAL_ABOVE"): {"schema_ver", "suite", "op", "scene_scale", "up_axis", "gravity_mode", "polarity", "ent_a", "ent_b"},
    ("3DSR", "NEXT_TO"): {"schema_ver", "suite", "op", "scene_scale", "up_axis", "gravity_mode", "ent_a", "ent_b", "surface_gap_3d"},
    ("3DSR", "ORIENT_TO_CAM"): {"schema_ver", "suite", "op", "scene_scale", "up_axis", "gravity_mode", "camera_center_w", "anchor_obj"},
    ("3DSR", "ORIENT_TO_OBJ"): {"schema_ver", "suite", "op", "scene_scale", "up_axis", "gravity_mode", "anchor_obj", "query_obj"},
    ("3DSR", "OBJ_CENTRIC_FB"): {"schema_ver", "suite", "op", "scene_scale", "up_axis", "gravity_mode", "anchor_obj", "query_obj"},
    ("3DSR", "OBJ_CENTRIC_LR"): {"schema_ver", "suite", "op", "scene_scale", "up_axis", "gravity_mode", "anchor_obj", "query_obj"},
    ("3DSR", "MULTI_ORIENT_FACING"): {"schema_ver", "suite", "op", "scene_scale", "up_axis", "gravity_mode", "anchor_obj", "cand_a", "cand_b"},
    ("3DSR", "PAIR_PARALLEL_PERP"): {"schema_ver", "suite", "op", "scene_scale", "up_axis", "gravity_mode", "ent_a", "ent_b"},
    ("3DSR", "PAIR_SAME_DIR"): {"schema_ver", "suite", "op", "scene_scale", "up_axis", "gravity_mode", "ent_a", "ent_b"},
    ("VSI", "OP_DIST_ORDER"): {
        "schema_ver", "suite", "op", "scene_scale", "anchor_obj", "cands",
    },
    ("VSI", "OP_ANCHOR_SECTOR"): {
        "schema_ver", "suite", "op", "scene_scale", "up_axis",
        "stand_obj", "face_obj", "query_obj",
        "pr_sc", "pf_sc", "az_deg", "sector_cutoffs_deg",
    },
    ("VSI", "OP_METRIC_SURF_DIST"): {
        "schema_ver", "suite", "op", "scene_scale",
        "anchor_obj", "query_obj", "p_lo_a", "p_lo_b", "p_hi_a", "p_hi_b", "alpha_q05",
    },
    ("VSI", "OP_METRIC_OBB_EXTENT"): {
        "schema_ver", "suite", "op", "scene_scale", "up_axis",
        "query_obj", "height_q03_q97_m", "horiz_u_m", "horiz_v_m",
    },
    ("VSI", "OP_METRIC_ALPHA_AREA"): {
        "schema_ver", "suite", "op", "scene_scale", "up_axis",
        "obs_span_deg", "hull_vertices_xy_m",
    },
}

ALLOWED_NESTED_LIST_KEYS: Dict[Tuple[str, str], Set[str]] = {
    ("STEP3", "dists_sc"): {"opt_idx", "opt_letter", "dist_sc"},
    ("STEP3", "candidates_az"): {"opt_idx", "opt_letter", "az_deg"},
    ("STEP3", "EXTENT_CMP_cands"): {"slot", "opt_idx", "phrase", "val", "trunc"},
    ("STEP3", "ALTITUDE_CMP_cands"): {"slot", "opt_idx", "phrase", "val", "trunc"},
    ("STEP3", "SINGLE_VIEW_3D_ORDER_cands"): {"slot", "opt_idx", "opt_letter", "val"},
    ("VSI", "OP_DIST_ORDER_cands"): {"cand_idx", "phrase", "centroid_w", "surf_q05_sc"},
}

VSI_ENTITY_OBJ_KEYS = {"phrase", "centroid_w"}


def _is_finite_num(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))


def _validate_vsi_nested(obj: Dict[str, Any], op: str) -> None:
    def _chk_vec(v: Any, dim: int, label: str) -> None:
        if not isinstance(v, list) or len(v) != dim or not all(_is_finite_num(x) for x in v):
            raise ValueError(f"VSI SPEC_TABLE_v2 {label} must be finite len-{dim} list, got {v!r}")

    def _chk_ent(d: Any, label: str) -> None:
        if not isinstance(d, dict) or set(d.keys()) != VSI_ENTITY_OBJ_KEYS:
            raise ValueError(f"VSI SPEC_TABLE_v2 {label} exact keys mismatch: {d!r}")
        if not isinstance(d["phrase"], str) or not d["phrase"].strip():
            raise ValueError(f"VSI SPEC_TABLE_v2 {label}.phrase invalid: {d['phrase']!r}")
        _chk_vec(d["centroid_w"], 3, f"{label}.centroid_w")

    if not _is_finite_num(obj["scene_scale"]) or float(obj["scene_scale"]) <= 0.0:
        raise ValueError(f"VSI scene_scale invalid: {obj['scene_scale']!r}")
    if op == "OP_DIST_ORDER":
        _chk_ent(obj["anchor_obj"], "anchor_obj")
        cands = obj["cands"]
        if not isinstance(cands, list) or len(cands) < 2:
            raise ValueError("VSI OP_DIST_ORDER cands must have len >= 2")
        for idx, c in enumerate(cands):
            if not isinstance(c, dict) or set(c.keys()) != {"cand_idx", "phrase", "centroid_w", "surf_q05_sc"}:
                raise ValueError(f"VSI cands[{idx}] exact keys mismatch")
            if isinstance(c["cand_idx"], bool) or int(c["cand_idx"]) != idx:
                raise ValueError(f"VSI cands[{idx}] cand_idx={c['cand_idx']} violates question candidate order")
            if not isinstance(c["phrase"], str) or not c["phrase"].strip():
                raise ValueError(f"VSI cands[{idx}].phrase invalid")
            _chk_vec(c["centroid_w"], 3, f"cands[{idx}].centroid_w")
            if not _is_finite_num(c["surf_q05_sc"]) or float(c["surf_q05_sc"]) < 0.0:
                raise ValueError(f"VSI cands[{idx}].surf_q05_sc invalid")
    elif op == "OP_ANCHOR_SECTOR":
        _chk_vec(obj["up_axis"], 3, "up_axis")
        _chk_ent(obj["stand_obj"], "stand_obj")
        _chk_ent(obj["face_obj"], "face_obj")
        _chk_ent(obj["query_obj"], "query_obj")
        for k in ("pr_sc", "pf_sc", "az_deg"):
            if not _is_finite_num(obj[k]):
                raise ValueError(f"VSI OP_ANCHOR_SECTOR {k} non-finite")
        cuts = obj["sector_cutoffs_deg"]
        if not isinstance(cuts, list) or not all(_is_finite_num(x) for x in cuts) or cuts not in ([0.0, 180.0], [0.0, 135.0], [0.0, 90.0, 180.0]):
            raise ValueError(f"VSI sector_cutoffs_deg invalid: {cuts!r}")
    elif op == "OP_METRIC_SURF_DIST":
        _chk_ent(obj["anchor_obj"], "anchor_obj")
        _chk_ent(obj["query_obj"], "query_obj")
        for k in ("p_lo_a", "p_lo_b", "p_hi_a", "p_hi_b"):
            _chk_vec(obj[k], 3, k)
        if not _is_finite_num(obj["alpha_q05"]) or not (0.0 <= float(obj["alpha_q05"]) <= 1.0):
            raise ValueError(f"VSI alpha_q05 invalid: {obj['alpha_q05']!r}")
    elif op == "OP_METRIC_OBB_EXTENT":
        _chk_vec(obj["up_axis"], 3, "up_axis")
        _chk_ent(obj["query_obj"], "query_obj")
        for k in ("height_q03_q97_m", "horiz_u_m", "horiz_v_m"):
            _chk_vec(obj[k], 2, k)
            if float(obj[k][1]) < float(obj[k][0]):
                raise ValueError(f"VSI {k} interval inverted: {obj[k]!r}")
    elif op == "OP_METRIC_ALPHA_AREA":
        _chk_vec(obj["up_axis"], 3, "up_axis")
        if not _is_finite_num(obj["obs_span_deg"]):
            raise ValueError("VSI obs_span_deg invalid")
        verts = obj["hull_vertices_xy_m"]
        if not isinstance(verts, list) or len(verts) < 3:
            raise ValueError("VSI hull_vertices_xy_m must have >= 3 vertices")
        for vi, pt in enumerate(verts):
            _chk_vec(pt, 2, f"hull_vertices_xy_m[{vi}]")


def _validate_spec_dict_strict(obj: Any) -> None:
    if not isinstance(obj, dict):
        raise ValueError("SPEC_TABLE_v2 root must be dict")
    if obj.get("schema_ver") != SPEC_TABLE_V2_VERSION:
        raise ValueError(f"Unexpected schema_ver: {obj.get('schema_ver')}")
    suite = str(obj.get("suite", ""))
    op = str(obj.get("op", ""))
    allowed = ALLOWED_TOP_KEYS_BY_SUITE_OP.get((suite, op))
    if allowed is None:
        raise ValueError(f"Unsupported (suite, op) in SPEC_TABLE_v2: {(suite, op)}")
    extra_keys = set(obj.keys()) - allowed
    if extra_keys:
        raise ValueError(f"Non-whitelisted keys for {(suite, op)}: {sorted(extra_keys)}")
    if suite == "VSI":
        missing_keys = allowed - set(obj.keys())
        if missing_keys:
            raise ValueError(f"Missing required keys for {(suite, op)}: {sorted(missing_keys)}")
        _validate_vsi_nested(obj, op)

    for lk in ("dists_sc", "candidates_az", "cands"):
        if lk in obj:
            if not isinstance(obj[lk], list):
                raise ValueError(f"{lk} must be a list")
            nk = (suite, lk if lk != "cands" else f"{op}_cands")
            allowed_child = ALLOWED_NESTED_LIST_KEYS.get(nk)
            if allowed_child is not None:
                for idx, item in enumerate(obj[lk]):
                    if not isinstance(item, dict):
                        raise ValueError(f"{lk}[{idx}] must be dict")
                    bad_ck = set(item.keys()) - allowed_child
                    if bad_ck:
                        raise ValueError(f"Non-whitelisted keys in {lk}[{idx}]: {sorted(bad_ck)}")

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                ks = str(k)
                if _FORBIDDEN_KEY_RE.search(ks) or _FORBIDDEN_STR_VAL_RE.search(ks):
                    raise ValueError(f"Forbidden key in SPEC_TABLE_v2 at {path}.{ks}")
                _walk(v, f"{path}.{ks}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                _walk(v, f"{path}[{i}]")
        elif isinstance(node, str):
            if _FORBIDDEN_STR_VAL_RE.search(node):
                raise ValueError(f"Forbidden string value at {path}: {node!r}")
        elif isinstance(node, float):
            if not math.isfinite(node):
                raise ValueError(f"Non-finite float at {path}")

    _walk(obj, "")


def validate_vsi_zero_string_leak(state: Dict[str, Any], allowed_entities: Sequence[str]) -> None:
    _validate_spec_dict_strict(state)
    ent_set = {str(e) for e in allowed_entities}

    def _check_leaf(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                _check_leaf(v, f"{path}.{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                _check_leaf(v, f"{path}[{i}]")
        elif isinstance(node, str):
            if path in (".schema_ver", ".suite", ".op"):
                return
            if path.endswith(".phrase") and node in ent_set:
                return
            raise ValueError(f"Illegal free string in VSI SPEC_TABLE_v2 at {path}: {node!r}")
        elif isinstance(node, bool) or not isinstance(node, (int, float)):
            raise ValueError(f"Non-numeric leaf in VSI SPEC_TABLE_v2 at {path}: {node!r}")

    _check_leaf(state, "")


def _rfloat(x: float, nd: int = 10) -> float:
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"Non-finite float in SPEC_TABLE_v2: {x}")
    return round(v, nd)


def _rvec(v: Sequence[float], nd: int = 10) -> List[float]:
    return [_rfloat(float(x), nd) for x in v]


def _rmat3(M: np.ndarray, nd: int = 10) -> List[List[float]]:
    arr = np.asarray(M, dtype=np.float64)
    if arr.shape != (3, 3):
        raise ValueError(f"Expected 3x3 matrix, got {arr.shape}")
    return [[_rfloat(arr[i, j], nd) for j in range(3)] for i in range(3)]


def canonical_spec_v2_json(state: Dict[str, Any]) -> str:
    return json.dumps(state, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def format_spec_table_v2(state: Dict[str, Any]) -> str:
    """Serialize a SpecTable as deterministic line-keyed JSON."""
    _validate_spec_dict_strict(state)
    lines = ["SPEC_TABLE_V2_BEGIN"]
    for k in sorted(state.keys()):
        lines.append(json.dumps([k, state[k]], ensure_ascii=False, separators=(",", ":")))
    lines.append("SPEC_TABLE_V2_END")
    return "\n".join(lines)


def _strict_no_dup_pairs(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    d: Dict[str, Any] = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"Duplicate JSON object key in SPEC_TABLE_v2: {k!r}")
        d[k] = v
    return d


def parse_spec_table_v2_text(table_str: str) -> Dict[str, Any]:
    """Parse a serialized SpecTable and reject top-level and nested duplicate keys."""
    out: Dict[str, Any] = {}
    inside = False
    found_end = False
    for line in table_str.splitlines():
        s = line.strip()
        if found_end:
            if s:
                raise ValueError(f"Trailing content after SPEC_TABLE_V2_END: {s!r}")
            continue
        if s == "SPEC_TABLE_V2_BEGIN":
            if inside or found_end:
                raise ValueError("Duplicate SPEC_TABLE_V2_BEGIN")
            inside = True
            continue
        if s == "SPEC_TABLE_V2_END":
            if not inside:
                raise ValueError("Unexpected SPEC_TABLE_V2_END")
            found_end = True
            inside = False
            continue
        if inside and s:
            pair = json.loads(s, object_pairs_hook=_strict_no_dup_pairs)
            if not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str):
                raise ValueError(f"Malformed SPEC_TABLE_V2 row: {s}")
            k = pair[0]
            if k in out:
                raise ValueError(f"Duplicate key in SPEC_TABLE_V2: {k}")
            out[k] = pair[1]
    if not found_end or inside:
        raise ValueError("Missing or unclosed SPEC_TABLE_V2 block")
    _validate_spec_dict_strict(out)
    return out


def assert_spec_table_v2_roundtrip(state: Dict[str, Any]) -> str:
    txt = format_spec_table_v2(state)
    rec = parse_spec_table_v2_text(txt)
    if canonical_spec_v2_json(rec) != canonical_spec_v2_json(state):
        raise AssertionError("SPEC_TABLE_v2 round-trip mismatch")
    return txt


def _covis_unobservable(st: Dict[str, Any]) -> bool:
    if "c_covis" not in st:
        return False
    if bool(st.get("geom_invalid", False)):
        return False
    c_covis = float(st["c_covis"])
    d_rot = float(st.get("delta_rot_max_deg", 0.0))
    return (c_covis < 0.03 and d_rot > 45.0) or (c_covis < 0.15 and d_rot > 80.0) or (c_covis < 0.005)


# =====================================================================
# SpecTable builders for MMSI-SAT and 3DSRBench
# =====================================================================
def build_step3_spec_table_state(
    pub: Dict[str, Any],
    prog: Dict[str, Any],
    geom: Dict[str, Any],
    cpu_res: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Build a SpecTable for an adopted MMSI-SAT result, or return None on abstention."""
    if not cpu_res.get("adopted"):
        return None
    ok, why = validate_l1_step3(prog, pub)
    if not ok:
        raise ValueError(f"Cannot build SPEC_TABLE_v2 on invalid L1: {why}")

    rg = dict(cpu_res.get("raw_geom_state") or {})
    op = str(cpu_res.get("op", prog.get("op", "UNK")))
    st = str(cpu_res.get("status", ""))
    Q_list = [np.asarray(q, dtype=np.float64) for q in geom["Q_c2w"]]
    C_list = [np.asarray(c, dtype=np.float64) for c in geom["C_w"]]
    M = len(Q_list)
    prog_views = [int(v) - 1 for v in prog.get("views", []) if isinstance(v, int) and 1 <= int(v) <= M] or list(range(M))
    sc = max(1e-4, float(geom["scene_scale"][0]) if np.ndim(geom["scene_scale"]) > 0 else float(geom["scene_scale"]))

    base: Dict[str, Any] = {
        "schema_ver": SPEC_TABLE_V2_VERSION,
        "suite": "STEP3",
        "op": op,
        "scene_scale": _rfloat(sc),
    }

    has_dense = ("local_pts_128" in geom and "conf_128" in geom)

    if op == "CAM":
        fp = rg.get("frame_pair") or [int(prog["origin"]["camera"]), int(prog["target"]["camera"])]
        i1, i2 = int(fp[0]) - 1, int(fp[1]) - 1
        cm = op_cam_motion(Q_list[i1], C_list[i1], Q_list[i2], C_list[i2], scene_scale=sc)
        out = {
            **base,
            "test": str(prog["test"]),
            "frame_pair": [i1 + 1, i2 + 1],
            "d_right": _rfloat(cm["d_right"]),
            "d_up": _rfloat(cm["d_up"]),
            "d_fwd": _rfloat(cm["d_fwd"]),
            "yaw_deg": None if cm["yaw_deg"] is None else _rfloat(cm["yaw_deg"]),
            "pitch_deg": _rfloat(cm["pitch_deg"]),
            "roll_deg": _rfloat(cm["roll_deg"]),
            "rot_geodesic_deg": _rfloat(cm["rot_geodesic_deg"]),
            "R_rel_c1_c2": _rmat3(np.asarray(cm["R_rel_in_c1"], dtype=np.float64)),
        }
        _validate_spec_dict_strict(out)
        return out

    if op == "POSE":
        prog_c, canon_flag = canonicalize_pose_slots(pub["question"], prog, M)
        o_cam = int(rg.get("origin", prog_c["origin"]["camera"]))
        q_cam = int(rg.get("target", prog_c["target"]["camera"]))
        i1, i2 = o_cam - 1, q_cam - 1
        sub_t = str(prog_c.get("pose_subtype", "REL_CAM_POSITION"))
        pose_mode = "REL_VIEW_TURN" if (sub_t == "REL_VIEW_TURN" or prog_c.get("test") == "CAM_HEADING") else "REL_CAM_POSITION"
        rp = op_rel_pose_frame(Q_list[i1], C_list[i1], Q_list[i2], C_list[i2])
        R_rel = Q_list[i1].T @ Q_list[i2]
        dist_sc = float(np.linalg.norm(C_list[i2] - C_list[i1])) / sc
        if "c_covis" in rg:
            c_cov = _rfloat(rg["c_covis"])
            d_rot = _rfloat(rg.get("delta_rot_max_deg", 0.0))
            ginv = bool(rg.get("geom_invalid", False))
        elif has_dense and not st.startswith("OK_OBS_GATE"):
            cert = compute_bidirectional_covis_and_rot_div(geom, i1, i2)
            c_cov = _rfloat(cert["c_covis"])
            d_rot = _rfloat(cert["delta_rot_max_deg"])
            ginv = bool(cert.get("geom_invalid", False))
        elif has_dense:
            cert = compute_bidirectional_covis_and_rot_div(geom, i1, i2)
            c_cov = _rfloat(cert["c_covis"])
            d_rot = _rfloat(cert["delta_rot_max_deg"])
            ginv = bool(cert.get("geom_invalid", False))
        else:
            c_cov = 0.0
            d_rot = 0.0
            ginv = True
        out = {
            **base,
            "obs_cam": o_cam,
            "query_cam": q_cam,
            "pose_subtype": pose_mode,
            "canonicalized": bool(rg.get("canonicalized", canon_flag)),
            "baseline_dist_sc": _rfloat(dist_sc),
            "pos_az_deg": None if rp["pos_c2_in_c1_az_deg"] is None else _rfloat(rp["pos_c2_in_c1_az_deg"]),
            "heading_az_deg": None if rp["heading_c2_in_c1_az_deg"] is None else _rfloat(rp["heading_c2_in_c1_az_deg"]),
            "R_rel_c1_c2": _rmat3(R_rel),
            "c_covis": c_cov,
            "delta_rot_max_deg": d_rot,
            "geom_invalid": ginv,
        }
        _validate_spec_dict_strict(out)
        return out

    if op == "SECTOR":
        sub = str(rg.get("op", ""))
        if sub == "SECTOR_EXPLICIT_TURN":
            out = {
                **base,
                "submode": "EXPLICIT_TURN",
                "turn": str(rg["turn"]),
                "az_deg_after_turn": _rfloat(rg["az_deg_after_turn"]),
            }
        elif sub == "SECTOR_ROOM_CENTER_FACING_CAM":
            out = {
                **base,
                "submode": "ROOM_CENTER_FACING_CAM",
                "observer_right_proj": _rfloat(rg["observer_right_proj"]),
            }
        elif sub == "SECTOR_CAM_OPTIONS":
            c_map = rg["candidate_az_deg"]
            cand_list = [
                {"opt_idx": oi, "opt_letter": chr(65 + oi), "az_deg": _rfloat(c_map[o])}
                for oi, o in enumerate(pub["options_shuffled"])
            ]
            out = {
                **base,
                "submode": "CAM_OPTIONS",
                "observer_cam": int(rg["observer_cam"]),
                "query_test": str(rg["query_test"]),
                "candidates_az": cand_list,
            }
        else:
            subj_ph = (
                canonical_phrase(deref_span(pub, prog["target"]["span"]) or "")
                if isinstance(prog.get("target"), dict) and "span" in prog["target"]
                else str(rg.get("entity", rg.get("absent", "")))
            )
            if st == "OK_OBS_GATE_SECTOR_ABSENT":
                out = {
                    **base,
                    "submode": "ENTITY_SECTOR",
                    "subject_phrase": subj_ph,
                    "views_checked": int(len(prog_views)),
                    "detections_found": 0,
                    "heading_vec_norm": 0.0,
                    "az_deg": None,
                    "pr_sc": None,
                    "pf_sc": None,
                }
            elif st == "OK_OBS_GATE_MISSING_HEADING":
                out = {
                    **base,
                    "submode": "ENTITY_SECTOR",
                    "subject_phrase": subj_ph,
                    "views_checked": int(len(prog_views)),
                    "detections_found": 1,
                    "heading_vec_norm": 0.0,
                    "az_deg": None,
                    "pr_sc": None,
                    "pf_sc": None,
                }
            else:
                out = {
                    **base,
                    "submode": "ENTITY_SECTOR",
                    "subject_phrase": subj_ph,
                    "views_checked": int(len(prog_views)),
                    "detections_found": int(rg.get("detections_found", 1)),
                    "heading_vec_norm": _rfloat(rg.get("heading_vec_norm", 1.0)),
                    "az_deg": _rfloat(rg["az_deg"]),
                    "pr_sc": _rfloat(rg["pr"]),
                    "pf_sc": _rfloat(rg["pf"]),
                }
        _validate_spec_dict_strict(out)
        return out

    if op == "DIST":
        d_map = rg["dists_scene_units"]
        cand_list = [
            {"opt_idx": oi, "opt_letter": chr(65 + oi), "dist_sc": _rfloat(d_map[o])}
            for oi, o in enumerate(pub["options_shuffled"])
        ]
        out = {
            **base,
            "test": str(rg["test"]),
            "dists_sc": cand_list,
        }
        _validate_spec_dict_strict(out)
        return out

    if op == "DYN":
        out = {
            **base,
            "entity": str(rg["entity"]),
            "frames": list(rg["frames"]),
            "d_right_in_c1": _rfloat(rg["d_right_in_c1"]),
            "d_up_in_c1": _rfloat(rg["d_up_in_c1"]),
            "d_fwd_in_c1": _rfloat(rg["d_fwd_in_c1"]),
            "d_radial_to_c1": _rfloat(rg["d_radial_to_c1"]),
            "d_obj_norm": _rfloat(rg["d_obj_norm"]),
        }
        _validate_spec_dict_strict(out)
        return out

    if op == "COMPASS_WORLD_FRAME":
        sub_c = (
            "WALL_AWAY_EGO"
            if (prog.get("calib_mode") == "WALL_AWAY_EGO" and prog.get("query_mode") == "REL_EGO_SECTOR")
            else "WORLD_CARDINAL"
        )
        if st == "OK_OBS_GATE_COMPASS_ABSENT":
            out = {
                **base,
                "submode": sub_c,
                "az_deg": None,
                "cardinal_deg": None,
                "c_covis": 0.0,
                "delta_rot_max_deg": 0.0,
                "geom_invalid": True,
                "views_checked": int(len(prog_views)),
                "detections_found": 0,
            }
        elif st.startswith("OK_OBS_GATE"):
            out = {
                **base,
                "submode": sub_c,
                "az_deg": None,
                "cardinal_deg": None,
                "c_covis": _rfloat(rg.get("c_covis", 0.0)),
                "delta_rot_max_deg": _rfloat(rg.get("delta_rot_max_deg", 0.0)),
                "geom_invalid": bool(rg.get("geom_invalid", False)),
                "views_checked": int(len(prog_views)),
                "detections_found": int(rg.get("detections_found", 2)),
            }
        else:
            out = {
                **base,
                "submode": sub_c,
                "az_deg": _rfloat(rg["az_deg"]) if "az_deg" in rg else None,
                "cardinal_deg": _rfloat(rg["cardinal_deg"]) if "cardinal_deg" in rg else None,
                "c_covis": 1.0,
                "delta_rot_max_deg": 0.0,
                "geom_invalid": False,
                "views_checked": int(len(prog_views)),
                "detections_found": 2,
            }
        _validate_spec_dict_strict(out)
        return out

    if op in {"EXTENT_CMP", "ALTITUDE_CMP"}:
        vals_dict = rg["vals"]
        cands = []
        for idx_c, cd in enumerate(prog["candidates"]):
            ph = deref_span(pub, cd["span"]) or f"cand_{idx_c}"
            cands.append({
                "slot": idx_c,
                "opt_idx": int(cd["option_idx"]),
                "phrase": ph,
                "val": _rfloat(vals_dict[ph]),
                "trunc": bool(rg["trunc"][idx_c]),
            })
        out = {
            **base,
            "dim": str(rg["dim"]),
            "pol": str(rg["pol"]),
            "opt_schema": str(prog.get("answer_mode", "ENTITY_OPTION")),
            "cands": cands,
        }
        _validate_spec_dict_strict(out)
        return out

    if op == "VIEW_SIDE":
        subj_vs = canonical_phrase(deref_span(pub, (prog.get("target_entity") or {}).get("span")) or "")
        k1 = int(prog["ref_view"]["camera"]) - 1
        k2 = int(prog["query_view"]["camera"]) - 1
        if st == "OK_OBS_GATE_VIEW_SIDE_ABSENT":
            out = {
                **base,
                "vocab": str(prog["side_vocabulary"]),
                "subject_phrase": subj_vs,
                "s1_deg": None,
                "d_theta_cw": None,
                "beta2_deg": None,
                "c_covis": 0.0,
                "delta_rot_max_deg": 0.0,
                "geom_invalid": True,
                "views_checked": int(len(prog_views)),
                "detections_found": 0,
            }
        elif st.startswith("OK_OBS_GATE"):
            out = {
                **base,
                "vocab": str(prog["side_vocabulary"]),
                "subject_phrase": subj_vs,
                "s1_deg": None,
                "d_theta_cw": None,
                "beta2_deg": None,
                "c_covis": _rfloat(rg.get("c_covis", 0.0)),
                "delta_rot_max_deg": _rfloat(rg.get("delta_rot_max_deg", 0.0)),
                "geom_invalid": bool(rg.get("geom_invalid", False)),
                "views_checked": int(len(prog_views)),
                "detections_found": 1,
            }
        else:
            if has_dense:
                cert_vs = compute_bidirectional_covis_and_rot_div(geom, k1, k2)
                c_cov_vs = _rfloat(cert_vs["c_covis"])
                d_rot_vs = _rfloat(cert_vs["delta_rot_max_deg"])
                ginv_vs = bool(cert_vs.get("geom_invalid", False))
            else:
                c_cov_vs, d_rot_vs, ginv_vs = 0.0, 0.0, True
            out = {
                **base,
                "vocab": str(prog["side_vocabulary"]),
                "subject_phrase": subj_vs,
                "s1_deg": _rfloat(rg["s1_deg"]),
                "d_theta_cw": _rfloat(rg["d_theta_cw"]),
                "beta2_deg": _rfloat(rg["beta2_deg"]),
                "c_covis": c_cov_vs,
                "delta_rot_max_deg": d_rot_vs,
                "geom_invalid": ginv_vs,
                "views_checked": int(len(prog_views)),
                "detections_found": 1,
            }
        _validate_spec_dict_strict(out)
        return out

    if op == "SINGLE_VIEW_3D_ORDER":
        vals_dict = rg["vals"]
        cands = []
        for idx_c, cd in enumerate(prog["candidates"]):
            oi = int(cd["option_idx"])
            otext = pub["options_shuffled"][oi]
            cands.append({
                "slot": idx_c,
                "opt_idx": oi,
                "opt_letter": chr(65 + oi),
                "val": _rfloat(vals_dict[otext]),
            })
        out = {
            **base,
            "test": str(rg["test"]),
            "cands": cands,
        }
        _validate_spec_dict_strict(out)
        return out

    raise ValueError(f"Unhandled Step-3 op for SPEC_TABLE_v2: {op}")


def build_3dsr_spec_table_state(
    pub: Dict[str, Any],
    prog: Dict[str, Any],
    geom: Dict[str, Any],
    boxes_by_phrase: Dict[str, List[List[float]]],
    headings_by_phrase: Optional[Dict[str, str]] = None,
    allow_crop_heading: bool = False,
    use_gravity_norm: bool = True,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Build a numerical SpecTable for an adopted 3DSRBench result."""
    from atlas3d_v2.step3_3dsr_adapter import solve_3dsr_question

    res = solve_3dsr_question(
        pub, prog, geom, boxes_by_phrase,
        headings_by_phrase=headings_by_phrase,
        allow_crop_heading=allow_crop_heading,
        use_gravity_norm=use_gravity_norm,
    )
    if not res.get("adopted"):
        return None, res

    sc = max(0.05, float(geom.get("scene_scale", 1.0)))
    Q = np.asarray(geom["Q_c2w"][0], dtype=np.float64)
    C = np.asarray(geom["C_w"][0], dtype=np.float64)
    lp = np.asarray(geom["local_pts_128"][0], dtype=np.float64)
    cf = np.asarray(geom["conf_128"][0], dtype=np.float64)
    if use_gravity_norm:
        grav = estimate_monocular_gravity_up(lp, cf, Q, C)
        u_w = grav["u_w"]
        grav_mode = grav["status"]
    else:
        u_w = Q @ np.array([0.0, -1.0, 0.0], dtype=np.float64)
        u_w = u_w / max(1e-9, float(np.linalg.norm(u_w)))
        grav_mode = "DISABLED_CAM_UP"

    op = str(prog["op"])
    ev = res["evidence_summary"]

    def _lift(ph: str) -> Dict[str, Any]:
        bxs = boxes_by_phrase[canonical_entity_key(ph)]
        return lift_single_view_box(geom, bxs[0], u_w)

    base: Dict[str, Any] = {
        "schema_ver": SPEC_TABLE_V2_VERSION,
        "suite": "3DSR",
        "op": op,
        "scene_scale": _rfloat(sc),
        "up_axis": _rvec(u_w),
        "gravity_mode": str(grav_mode),
    }

    if op == "ALTITUDE_CMP":
        ea, eb = prog["entities"][0], prog["entities"][1]
        la, lb = _lift(ea), _lift(eb)
        st = {
            **base,
            "polarity": str(prog["polarity"]),
            "ent_a": {"phrase": ea, "center_w": _rvec(la["p_med"]), "alt_q50": _rfloat(la["alt_q50"]), "alt_q85": _rfloat(la["alt_q85"])},
            "ent_b": {"phrase": eb, "center_w": _rvec(lb["p_med"]), "alt_q50": _rfloat(lb["alt_q50"]), "alt_q85": _rfloat(lb["alt_q85"])},
        }
    elif op == "CAM_DIST":
        ea, eb = prog["entities"][0], prog["entities"][1]
        la, lb = _lift(ea), _lift(eb)
        st = {
            **base,
            "polarity": str(prog["polarity"]),
            "camera_center_w": _rvec(C),
            "ent_a": {"phrase": ea, "center_w": _rvec(la["p_med"]), "cam_dist_q50": _rfloat(la["cam_dist_q50"])},
            "ent_b": {"phrase": eb, "center_w": _rvec(lb["p_med"]), "cam_dist_q50": _rfloat(lb["cam_dist_q50"])},
        }
    elif op == "OBJ_DIST":
        ref, ca, cb = prog["anchor"], prog["target"][0], prog["target"][1]
        lr, la, lb = _lift(ref), _lift(ca), _lift(cb)
        st = {
            **base,
            "polarity": str(prog["polarity"]),
            "ref_anchor": {"phrase": ref, "center_w": _rvec(lr["p_med"])},
            "cand_a": {"phrase": ca, "center_w": _rvec(la["p_med"]), "dist_to_anchor": _rfloat(ev[ca]["dist_to_anchor"])},
            "cand_b": {"phrase": cb, "center_w": _rvec(lb["p_med"]), "dist_to_anchor": _rfloat(ev[cb]["dist_to_anchor"])},
        }
    elif op == "VERTICAL_ABOVE":
        ea, eb = prog["anchor"], prog["target"]
        la, lb = _lift(ea), _lift(eb)
        st = {
            **base,
            "polarity": str(prog["polarity"]),
            "ent_a": {"phrase": ea, "center_w": _rvec(la["p_med"]), "alt_q50": _rfloat(la["alt_q50"]), "horiz_r85": _rfloat(la["horiz_r85"])},
            "ent_b": {"phrase": eb, "center_w": _rvec(lb["p_med"]), "alt_q50": _rfloat(lb["alt_q50"]), "horiz_r85": _rfloat(lb["horiz_r85"])},
        }
    elif op == "NEXT_TO":
        ea, eb = prog["anchor"], prog["target"]
        la, lb = _lift(ea), _lift(eb)
        st = {
            **base,
            "ent_a": {"phrase": ea, "center_w": _rvec(la["p_med"]), "radius_3d": _rfloat(la["rad_3d"]), "cam_dist_q50": _rfloat(la["cam_dist_q50"])},
            "ent_b": {"phrase": eb, "center_w": _rvec(lb["p_med"]), "radius_3d": _rfloat(lb["rad_3d"]), "cam_dist_q50": _rfloat(lb["cam_dist_q50"])},
            "surface_gap_3d": _rfloat(ev["surface_gap_3d"]),
        }
    elif op == "ORIENT_TO_CAM":
        anc = prog["anchor"]
        a_ev = ev[anc]
        st = {
            **base,
            "camera_center_w": _rvec(C),
            "anchor_obj": {
                "phrase": anc,
                "center_w": [_rfloat(x) for x in a_ev["3d_center_world"]],
                "front_vec_world": [_rfloat(x) for x in a_ev["front_vec_world"]],
                "right_vec_world": [_rfloat(x) for x in a_ev["right_vec_world"]],
            },
        }
    elif op in {"ORIENT_TO_OBJ", "OBJ_CENTRIC_FB", "OBJ_CENTRIC_LR"}:
        anc, tgt = prog["anchor"], prog["target"]
        a_ev, t_ev = ev[anc], ev[tgt]
        st = {
            **base,
            "anchor_obj": {
                "phrase": anc,
                "center_w": [_rfloat(x) for x in a_ev["3d_center_world"]],
                "front_vec_world": [_rfloat(x) for x in a_ev["front_vec_world"]],
                "right_vec_world": [_rfloat(x) for x in a_ev["right_vec_world"]],
            },
            "query_obj": {
                "phrase": tgt,
                "center_w": [_rfloat(x) for x in t_ev["3d_center_world"]],
            },
        }
    elif op == "MULTI_ORIENT_FACING":
        anc, ca, cb = prog["anchor"], prog["target"][0], prog["target"][1]
        st = {
            **base,
            "anchor_obj": {
                "phrase": anc,
                "center_w": [_rfloat(x) for x in ev[anc]["3d_center_world"]],
                "front_vec_world": [_rfloat(x) for x in ev[anc]["front_vec_world"]],
            },
            "cand_a": {"phrase": ca, "center_w": [_rfloat(x) for x in ev[ca]["3d_center_world"]]},
            "cand_b": {"phrase": cb, "center_w": [_rfloat(x) for x in ev[cb]["3d_center_world"]]},
        }
    elif op in {"PAIR_PARALLEL_PERP", "PAIR_SAME_DIR"}:
        ea, eb = prog["anchor"], prog["target"]
        st = {
            **base,
            "ent_a": {"phrase": ea, "front_vec_world": [_rfloat(x) for x in ev[ea]["front_vec_world"]]},
            "ent_b": {"phrase": eb, "front_vec_world": [_rfloat(x) for x in ev[eb]["front_vec_world"]]},
        }
    else:
        raise ValueError(f"Unhandled 3DSR op for SPEC_TABLE_v2: {op}")

    _validate_spec_dict_strict(st)
    return st, res


# =====================================================================
# Deterministic replay from a parsed table and the public question
# =====================================================================
def solve_from_spec_table_v2(table_str: str, pub: Dict[str, Any]) -> int:
    """Recover the answer index from the SpecTable and public question."""
    st = parse_spec_table_v2_text(table_str)
    suite = st["suite"]
    op = st["op"]
    opts = list(pub["options_shuffled"])

    if suite == "STEP3":
        # Recompute observability from geometry when an explicit unobservable option is present.
        cbd_idx = find_cbd_option_idx(opts)
        if cbd_idx is not None:
            if _covis_unobservable(st):
                return int(cbd_idx)
            if "detections_found" in st and int(st["detections_found"]) == 0 and int(st.get("views_checked", 0)) > 0:
                return int(cbd_idx)
            if "heading_vec_norm" in st and float(st["heading_vec_norm"]) < 1e-6:
                return int(cbd_idx)

        if op == "CAM":
            t = st["test"]
            if t == "CAM_EULER":
                res = score_euler_gl_options(np.asarray(st["R_rel_c1_c2"], dtype=np.float64), opts)
                if res is None:
                    raise RuntimeError("CAM_EULER replay returned None")
                return int(res[0])
            if t == "CAM_TRANSLATION":
                azs = [_option_target_azimuth_deg(o) for o in opts]
                if all(a is not None for a in azs) and math.hypot(st["d_right"], st["d_fwd"]) > 0.03:
                    az_m = math.degrees(math.atan2(st["d_right"], st["d_fwd"]))
                    diffs = sorted((_ang_diff_deg(az_m, float(a)), oi) for oi, a in enumerate(azs))
                    if diffs[1][0] - diffs[0][0] >= 8.0:
                        return int(diffs[0][1])
            cm = {
                "d_right": st["d_right"],
                "d_up": st["d_up"],
                "d_fwd": st["d_fwd"],
                "yaw_deg": st["yaw_deg"],
                "pitch_deg": st["pitch_deg"],
            }
            res = score_cam_motion_options(cm, opts)
            if res is None:
                raise RuntimeError(f"CAM replay failed for {opts}")
            return int(res[0])

        if op == "POSE":
            sel_az = st["heading_az_deg"] if st["pose_subtype"] == "REL_VIEW_TURN" else st["pos_az_deg"]
            if sel_az is None:
                assert cbd_idx is not None
                return int(cbd_idx)
            non_cbd = [(oi, _option_target_azimuth_deg(o)) for oi, o in enumerate(opts) if oi != cbd_idx]
            az = float(sel_az)
            diffs = sorted((_ang_diff_deg(az, float(t_az)), oi) for oi, t_az in non_cbd if t_az is not None)
            return int(diffs[0][1])

        if op == "SECTOR":
            non_cbd_indices = [i for i in range(len(opts)) if i != cbd_idx]
            non_cbd_opts = [opts[i] for i in non_cbd_indices]
            sub = st["submode"]
            if sub == "EXPLICIT_TURN":
                is_away = abs(float(st["az_deg_after_turn"])) > 90.0
                return next(i for i, o in enumerate(opts) if o.lower().strip() == ("yes" if is_away else "no"))
            if sub == "ROOM_CENTER_FACING_CAM":
                side = "right" if float(st["observer_right_proj"]) > 0 else "left"
                return next(i for i, o in enumerate(opts) if o.lower().strip() == side)
            if sub == "CAM_OPTIONS":
                q_az = _option_target_azimuth_deg(st["query_test"])
                errs = sorted((_ang_diff_deg(float(c["az_deg"]), float(q_az)), int(c["opt_idx"])) for c in st["candidates_az"])
                return int(errs[0][1])
            az = float(st["az_deg"])
            parsed = [(non_cbd_indices[k], _option_target_azimuth_deg(o)) for k, o in enumerate(non_cbd_opts)]
            diffs = sorted((_ang_diff_deg(az, float(t_az)), oi) for oi, t_az in parsed if t_az is not None)
            return int(diffs[0][1])

        if op == "DIST":
            want_far = (st["test"] == "FARTHEST")
            ds = [(float(d["dist_sc"]), int(d["opt_idx"])) for d in st["dists_sc"]]
            ds.sort()
            return int(ds[-1][1] if want_far else ds[0][1])

        if op == "DYN":
            d_opts = parse_dyn_options(opts)
            dr, du, d_rad, dnorm = st["d_right_in_c1"], st["d_up_in_c1"], st["d_radial_to_c1"], st["d_obj_norm"]
            scores = []
            for do in d_opts:
                if do["stationary"]:
                    scores.append(0.18 - dnorm * 3.0)
                    continue
                s_val = 0.0
                for tok in do["preds"]:
                    if tok == "RIGHT": s_val += dr * 4.0
                    elif tok == "LEFT": s_val += -dr * 4.0
                    elif tok == "TOWARD_CAM": s_val += -d_rad * 4.0
                    elif tok == "AWAY_CAM": s_val += d_rad * 4.0
                    elif tok == "UP": s_val += du * 3.0
                    elif tok == "DOWN": s_val += -du * 3.0
                scores.append(s_val)
            return int(np.argmax(scores))

        if op == "COMPASS_WORLD_FRAME":
            if st["submode"] == "WALL_AWAY_EGO":
                if st.get("az_deg") is None:
                    assert cbd_idx is not None
                    return int(cbd_idx)
                az = float(st["az_deg"])
                parsed = [(oi, parse_intrinsic_side_deg(o)) for oi, o in enumerate(opts) if oi != cbd_idx]
            else:
                if st.get("cardinal_deg") is None:
                    assert cbd_idx is not None
                    return int(cbd_idx)
                az = float(st["cardinal_deg"])
                parsed = [(oi, parse_cardinal_deg(o)) for oi, o in enumerate(opts) if oi != cbd_idx]
            diffs = sorted((_ang_diff_deg(az, float(v)), oi) for oi, v in parsed if v is not None)
            return int(diffs[0][1])

        if op in {"EXTENT_CMP", "ALTITUDE_CMP"}:
            c0, c1 = st["cands"][0], st["cands"][1]
            v0, v1 = float(c0["val"]), float(c1["val"])
            pol = st["pol"]
            win_idx = 0 if ((pol == "LARGER" and v0 > v1) or (pol == "SMALLER" and v0 < v1)) else 1
            if st["opt_schema"] == "YES_NO":
                yes_i = next(i for i, o in enumerate(opts) if re.fullmatch(r"\s*yes\s*[.!]?\s*", str(o or ""), re.I))
                no_i = next(i for i, o in enumerate(opts) if re.fullmatch(r"\s*no\s*[.!]?\s*", str(o or ""), re.I))
                return int(yes_i if win_idx == 0 else no_i)
            return int(st["cands"][win_idx]["opt_idx"])

        if op == "VIEW_SIDE":
            if st.get("beta2_deg") is None:
                assert cbd_idx is not None
                return int(cbd_idx)
            beta2 = float(st["beta2_deg"])
            parser_fn = parse_cardinal_deg if st["vocab"] == "CARDINAL_8" else parse_intrinsic_side_deg
            parsed = [(oi, parser_fn(o)) for oi, o in enumerate(opts) if oi != cbd_idx]
            diffs = sorted((_ang_diff_deg(beta2, float(v)), oi) for oi, v in parsed if v is not None)
            return int(diffs[0][1])

        if op == "SINGLE_VIEW_3D_ORDER":
            c0, c1 = st["cands"][0], st["cands"][1]
            v0, v1 = float(c0["val"]), float(c1["val"])
            tk = st["test"]
            if tk in {"NEAREST", "LOWER"}:
                return int(c0["opt_idx"] if v0 < v1 else c1["opt_idx"])
            return int(c0["opt_idx"] if v0 > v1 else c1["opt_idx"])

        raise ValueError(f"Unknown STEP3 op: {op}")

    if suite == "3DSR":
        sc = float(st["scene_scale"])
        u_w = np.asarray(st["up_axis"], dtype=np.float64)

        if op == "ALTITUDE_CMP":
            ea, eb = st["ent_a"], st["ent_b"]
            a_higher = float(ea["alt_q50"]) > float(eb["alt_q50"])
            a_wins = a_higher if st["polarity"] == "HIGHER" else (not a_higher)
            idx = _match_entity_option_idx(opts, ea["phrase"], eb["phrase"], a_wins)
            assert idx is not None
            return int(idx)

        if op == "CAM_DIST":
            ea, eb = st["ent_a"], st["ent_b"]
            a_closer = float(ea["cam_dist_q50"]) < float(eb["cam_dist_q50"])
            a_wins = a_closer if st["polarity"] == "CLOSER" else (not a_closer)
            idx = _match_entity_option_idx(opts, ea["phrase"], eb["phrase"], a_wins)
            assert idx is not None
            return int(idx)

        if op == "OBJ_DIST":
            ca, cb = st["cand_a"], st["cand_b"]
            da = float(np.linalg.norm(np.asarray(ca["center_w"]) - np.asarray(st["ref_anchor"]["center_w"])))
            db = float(np.linalg.norm(np.asarray(cb["center_w"]) - np.asarray(st["ref_anchor"]["center_w"])))
            a_closer = da < db
            a_wins = a_closer if st["polarity"] == "CLOSER" else (not a_closer)
            idx = _match_entity_option_idx(opts, ca["phrase"], cb["phrase"], a_wins)
            assert idx is not None
            return int(idx)

        if op == "VERTICAL_ABOVE":
            ea, eb = st["ent_a"], st["ent_b"]
            top_l, bot_l = (ea, eb) if st["polarity"] == "ABOVE" else (eb, ea)
            dh = float(top_l["alt_q50"]) - float(bot_l["alt_q50"])
            dp = np.asarray(top_l["center_w"]) - np.asarray(bot_l["center_w"])
            dp_perp = dp - float(np.dot(dp, u_w)) * u_w
            d_horiz = float(np.linalg.norm(dp_perp))
            r_comb = max(float(top_l["horiz_r85"]) + float(bot_l["horiz_r85"]), 0.06 * sc)
            ratio = d_horiz / r_comb
            yes_idx = _match_option_index(opts, ["yes"])
            no_idx = _match_option_index(opts, ["no"])
            assert yes_idx is not None and no_idx is not None
            if dh < -0.025 * sc:
                return int(no_idx)
            if dh > 0.025 * sc and ratio <= 0.70:
                return int(yes_idx)
            if ratio >= 1.35:
                return int(no_idx)
            raise RuntimeError("Ambiguous VERTICAL_ABOVE in SPEC_TABLE_v2")

        if op == "NEXT_TO":
            ea, eb = st["ent_a"], st["ent_b"]
            gap = float(st["surface_gap_3d"])
            size_sum = max(float(ea["radius_3d"]) + float(eb["radius_3d"]), 0.12 * sc)
            avg_depth = max(0.5 * (float(ea["cam_dist_q50"]) + float(eb["cam_dist_q50"])), 0.1 * sc)
            rel_gap = gap / size_sum
            depth_gap = gap / avg_depth
            near_idx = _match_option_index(opts, ["next to each other"])
            far_idx = _match_option_index(opts, ["far away from each other"])
            assert near_idx is not None and far_idx is not None
            if rel_gap <= 0.55 or depth_gap <= 0.12:
                return int(near_idx)
            return int(far_idx)

        if op == "ORIENT_TO_CAM":
            anc = st["anchor_obj"]
            v_to_cam = _proj_horiz(np.asarray(st["camera_center_w"]) - np.asarray(anc["center_w"]), u_w)
            idx, why = _quadrant_from_dir(v_to_cam, np.asarray(anc["front_vec_world"]), u_w, opts)
            assert idx is not None, why
            return int(idx)

        if op == "ORIENT_TO_OBJ":
            anc, q = st["anchor_obj"], st["query_obj"]
            v_dir = _proj_horiz(np.asarray(q["center_w"]) - np.asarray(anc["center_w"]), u_w)
            idx, why = _quadrant_from_dir(v_dir, np.asarray(anc["front_vec_world"]), u_w, opts)
            assert idx is not None, why
            return int(idx)

        if op in {"OBJ_CENTRIC_FB", "OBJ_CENTRIC_LR"}:
            anc, q = st["anchor_obj"], st["query_obj"]
            d_hor = _proj_horiz(np.asarray(q["center_w"]) - np.asarray(anc["center_w"]), u_w)
            nf = np.asarray(anc["front_vec_world"])
            ra = np.asarray(anc["right_vec_world"])
            if op == "OBJ_CENTRIC_FB":
                val = float(np.dot(nf, d_hor))
                idx = _match_option_index(opts, ["in front of"] if val > 0.0 else ["behind"])
            else:
                val = float(np.dot(ra, d_hor))
                idx = _match_option_index(opts, ["on the right"] if val > 0.0 else ["on the left"])
            assert idx is not None
            return int(idx)

        if op == "MULTI_ORIENT_FACING":
            anc, ca, cb = st["anchor_obj"], st["cand_a"], st["cand_b"]
            nf = np.asarray(anc["front_vec_world"])
            da = _proj_horiz(np.asarray(ca["center_w"]) - np.asarray(anc["center_w"]), u_w)
            db = _proj_horiz(np.asarray(cb["center_w"]) - np.asarray(anc["center_w"]), u_w)
            idx = _match_entity_option_idx(opts, ca["phrase"], cb["phrase"], float(np.dot(nf, da)) > float(np.dot(nf, db)))
            assert idx is not None
            return int(idx)

        if op in {"PAIR_PARALLEL_PERP", "PAIR_SAME_DIR"}:
            va = np.asarray(st["ent_a"]["front_vec_world"])
            vb = np.asarray(st["ent_b"]["front_vec_world"])
            cval = float(np.dot(va, vb))
            if op == "PAIR_PARALLEL_PERP":
                idx = _match_option_index(opts, ["parallel"] if abs(cval) >= math.cos(math.radians(25.0)) else ["perpendicular"])
            else:
                idx = _match_option_index(opts, ["same or similar"] if cval >= math.cos(math.radians(45.0)) else ["very different"])
            assert idx is not None
            return int(idx)

        raise ValueError(f"Unknown 3DSR op: {op}")

    raise ValueError(f"Unknown suite: {suite}")


_VSI_OPT_LETTERS = "ABCDEFGHI"


def match_vsi_option_exact_first(options: Sequence[str], target_text: str) -> Optional[str]:
    """Two-pass exact-first VSI option matcher preventing substring collisions (e.g. 'dining chair' vs 'chair')."""
    from atlas3d_v2.step3_3dsr_adapter import canonical_entity_key

    tk = canonical_entity_key(target_text)
    if not tk:
        return None
    parsed: List[Tuple[str, str]] = []
    for i, opt in enumerate(options):
        s = str(opt).strip()
        m = re.match(r"^\s*\(?([A-I])\)?[.)\s:]+\s*(.+?)\s*$", s, re.I)
        if m:
            letter, body = m.group(1).upper(), canonical_entity_key(m.group(2))
        else:
            if i >= len(_VSI_OPT_LETTERS):
                return None
            letter, body = _VSI_OPT_LETTERS[i], canonical_entity_key(s)
        parsed.append((letter, body))

    exact_hits = [letter for letter, body in parsed if body == tk]
    if len(exact_hits) == 1:
        return exact_hits[0]
    if len(exact_hits) > 1:
        return None

    sub_hits = [letter for letter, body in parsed if tk in body.split()]
    return sub_hits[0] if len(sub_hits) == 1 else None


def _shoelace_area_2d(pts: Sequence[Sequence[float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = float(pts[i][0]), float(pts[i][1])
        x2, y2 = float(pts[(i + 1) % n][0]), float(pts[(i + 1) % n][1])
        s += x1 * y2 - x2 * y1
    return 0.5 * abs(s)


def solve_vsi_from_spec_table_v2(
    table_str: str,
    pub_rec: Dict[str, Any],
    match_option_fn: Any = None,
    allowed_entities: Optional[Sequence[str]] = None,
) -> Any:
    """Replay a VSI-Bench answer from the numerical SpecTable and public question."""
    st = parse_spec_table_v2_text(table_str)
    if st.get("suite") != "VSI":
        raise ValueError(f"Expected suite='VSI', got {st.get('suite')!r}")
    if allowed_entities is None:
        # Derive allowed entities purely from public question text
        from atlas3d_v2.vsi_eval import compile_vsi_question
        allowed_entities = compile_vsi_question(pub_rec).get("entities", [])
    validate_vsi_zero_string_leak(st, allowed_entities)

    matcher = match_option_fn or match_vsi_option_exact_first
    op = st["op"]
    q_line = str(pub_rec["question"]).splitlines()[0].strip()
    opts = pub_rec.get("options") or []

    if op == "OP_DIST_ORDER":
        want_far = bool(re.search(r"\bfurthest\b", q_line, re.I))
        ds = [(float(c["surf_q05_sc"]), int(c["cand_idx"]), str(c["phrase"])) for c in st["cands"]]
        ds.sort(key=lambda x: x[0], reverse=want_far)
        if len(ds) < 2 or abs(ds[1][0] - ds[0][0]) < 0.03 - 1e-8:
            raise RuntimeError("Ambiguous margin in OP_DIST_ORDER replay")
        letter = matcher(opts, ds[0][2])
        if letter is None:
            raise RuntimeError(f"Option match failed in OP_DIST_ORDER replay: {ds[0][2]!r}")
        return letter

    if op == "OP_ANCHOR_SECTOR":
        pr_sc = float(st["pr_sc"])
        pf_sc = float(st["pf_sc"])
        if math.hypot(pr_sc, pf_sc) < 0.04 - 1e-8:
            raise RuntimeError("Origin coincident in OP_ANCHOR_SECTOR replay")
        az_from_proj = math.degrees(math.atan2(pr_sc, pf_sc))
        az = float(st["az_deg"])
        ang_diff = abs(((az_from_proj - az + 180.0) % 360.0) - 180.0)
        if ang_diff > 0.02:
            raise RuntimeError(f"Inconsistent az_deg={az} vs atan2(pr_sc, pf_sc)={az_from_proj}")

        cuts = [float(x) for x in st["sector_cutoffs_deg"]]
        qt = str(pub_rec["question_type"]).strip()
        if qt.endswith("_easy"):
            if cuts != [0.0, 180.0]:
                raise ValueError(f"Expected [0.0, 180.0] for easy, got {cuts}")
            clr = min(abs(az), 180.0 - abs(az))
            lbl = "right" if az > 0.0 else "left"
        elif qt.endswith("_medium"):
            if cuts != [0.0, 135.0]:
                raise ValueError(f"Expected [0.0, 135.0] for medium, got {cuts}")
            clr = min(abs(az), abs(abs(az) - cuts[1]))
            lbl = "back" if abs(az) >= cuts[1] else ("right" if az > 0.0 else "left")
        elif qt.endswith("_hard"):
            if cuts != [0.0, 90.0, 180.0]:
                raise ValueError(f"Expected [0.0, 90.0, 180.0] for hard, got {cuts}")
            clr = min(abs(az), cuts[2] - abs(az), abs(abs(az) - cuts[1]))
            if 0.0 <= az < cuts[1]:
                lbl = "front-right"
            elif -cuts[1] <= az < 0.0:
                lbl = "front-left"
            elif az >= cuts[1]:
                lbl = "back-right"
            else:
                lbl = "back-left"
        else:
            raise ValueError(f"Unexpected direction subtype: {qt}")
        if clr < 4.5 - 1e-7:
            raise RuntimeError(f"Boundary ambiguous clr={clr} in OP_ANCHOR_SECTOR replay")
        letter = matcher(opts, lbl)
        if letter is None:
            raise RuntimeError(f"Option match failed in OP_ANCHOR_SECTOR replay: {lbl!r}")
        return letter

    if op == "OP_METRIC_SURF_DIST":
        p_lo_a = np.asarray(st["p_lo_a"], dtype=np.float64)
        p_lo_b = np.asarray(st["p_lo_b"], dtype=np.float64)
        p_hi_a = np.asarray(st["p_hi_a"], dtype=np.float64)
        p_hi_b = np.asarray(st["p_hi_b"], dtype=np.float64)
        alpha = float(st["alpha_q05"])
        d0 = float(np.linalg.norm(p_lo_a - p_lo_b))
        d1 = float(np.linalg.norm(p_hi_a - p_hi_b))
        return round((1.0 - alpha) * d0 + alpha * d1, 3)

    if op == "OP_METRIC_OBB_EXTENT":
        h_span = float(st["height_q03_q97_m"][1]) - float(st["height_q03_q97_m"][0])
        u_span = float(st["horiz_u_m"][1]) - float(st["horiz_u_m"][0])
        v_span = float(st["horiz_v_m"][1]) - float(st["horiz_v_m"][0])
        val_m = max(h_span, u_span, v_span)
        in_cm = bool(re.search(r"measured in centimeters\?\s*$", q_line, re.I))
        return round(val_m * (100.0 if in_cm else 1.0), 2)

    if op == "OP_METRIC_ALPHA_AREA":
        area = _shoelace_area_2d(st["hull_vertices_xy_m"])
        if area <= 0.5 - 1e-6:
            raise RuntimeError(f"Degenerate area in OP_METRIC_ALPHA_AREA replay: {area}")
        return round(area, 2)

    raise ValueError(f"Unsupported VSI op: {op}")
