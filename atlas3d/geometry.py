"""3D geometry utilities for projection, right-handed frames, Sim(3) alignment, and submodular view selection."""

from enum import Enum
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple
import numpy as np


class HeadingSource(str, Enum):
    MISSING = "MISSING"
    CAMERA_AXIS = "CAMERA_AXIS"
    EXPLICIT_PROMPT_TURN = "EXPLICIT_PROMPT_TURN"
    DIRECTED_PART_ENDPOINTS = "DIRECTED_PART_ENDPOINTS"


class BoundKind(str, Enum):
    EMPIRICAL_AGREEMENT = "EMPIRICAL_AGREEMENT"
    CERTIFIED_METRIC_BOUND = "CERTIFIED_METRIC_BOUND"
    VISIBLE_SURFACE_ONLY = "VISIBLE_SURFACE_ONLY"


def apply_pixel_affine(uv: Sequence[float], A: np.ndarray) -> np.ndarray:
    """Apply 3x3 homogeneous preprocessing affine (crop/scale/pad) to pixel (u, v)."""
    p = np.array([float(uv[0]), float(uv[1]), 1.0], dtype=np.float64)
    out = np.asarray(A, dtype=np.float64) @ p
    if abs(out[2]) < 1e-12:
        raise ValueError("Degenerate homogeneous pixel coordinate")
    return out / out[2]


def invert_pixel_affine(uv_proc: Sequence[float], A: np.ndarray) -> Tuple[float, float]:
    A_inv = np.linalg.inv(np.asarray(A, dtype=np.float64))
    p = apply_pixel_affine(uv_proc, A_inv)
    return float(p[0]), float(p[1])


def camera_center(R_cw: np.ndarray, t_cw: np.ndarray) -> np.ndarray:
    """OpenCV world->camera extrinsics (X_c = R_cw X_w + t_cw) => C_w = -R_cw^T t_cw."""
    R = np.asarray(R_cw, dtype=np.float64)
    t = np.asarray(t_cw, dtype=np.float64)
    return -R.T @ t


def pixel_to_world(
    uv_orig: Sequence[float],
    z_depth: float,
    K_proc: np.ndarray,
    R_cw: np.ndarray,
    t_cw: np.ndarray,
    A_preproc: Optional[np.ndarray] = None,
    depth_is_ray_length: bool = False,
) -> np.ndarray:
    """Lift original pixel (u, v) through preprocessing affine A_preproc, intrinsics K_proc,
    and OpenCV world->camera extrinsics (R_cw, t_cw) into shared world coordinates X_w.
    """
    if z_depth <= 0.0:
        raise ValueError("Depth must be strictly positive")
    A = np.eye(3, dtype=np.float64) if A_preproc is None else np.asarray(A_preproc, dtype=np.float64)
    p_proc = apply_pixel_affine(uv_orig, A)
    K_inv = np.linalg.inv(np.asarray(K_proc, dtype=np.float64))
    ray = K_inv @ p_proc
    if depth_is_ray_length:
        ray = ray / max(1e-12, float(np.linalg.norm(ray)))
    X_c = float(z_depth) * ray
    R = np.asarray(R_cw, dtype=np.float64)
    t = np.asarray(t_cw, dtype=np.float64)
    return R.T @ (X_c - t)


def world_to_pixel(
    X_w: np.ndarray,
    K_proc: np.ndarray,
    R_cw: np.ndarray,
    t_cw: np.ndarray,
    A_preproc: Optional[np.ndarray] = None,
) -> Tuple[float, float, float]:
    """Project world point X_w back to original pixel (u, v) and camera depth z."""
    R = np.asarray(R_cw, dtype=np.float64)
    t = np.asarray(t_cw, dtype=np.float64)
    X_c = R @ np.asarray(X_w, dtype=np.float64) + t
    if X_c[2] <= 0.0:
        raise ValueError("Point behind camera (z <= 0)")
    p_proc = np.asarray(K_proc, dtype=np.float64) @ X_c
    uv_proc = (float(p_proc[0] / p_proc[2]), float(p_proc[1] / p_proc[2]))
    if A_preproc is None:
        return uv_proc[0], uv_proc[1], float(X_c[2])
    u_orig, v_orig = invert_pixel_affine(uv_proc, A_preproc)
    return u_orig, v_orig, float(X_c[2])


def build_right_handed_basis(
    heading_vec: Optional[Sequence[float]],
    up_vec: Sequence[float],
    heading_source: HeadingSource,
    min_proj_norm: float = 1e-6,
) -> Dict:
    """Construct a right-handed SO(3) basis.
       P_u = I - u u^T,  f = P_u h / ||P_u h||,  r = f x u,  B = [r, u, -f] in SO(3) (det=+1).
    """
    if heading_source == HeadingSource.MISSING or heading_vec is None:
        return {"status": "MISSING_HEADING", "basis": None, "det": None}

    u = np.asarray(up_vec, dtype=np.float64)
    u_norm = float(np.linalg.norm(u))
    if u_norm < 1e-9:
        return {"status": "UP_DEGENERATE", "basis": None, "det": None}
    u = u / u_norm

    h = np.asarray(heading_vec, dtype=np.float64)
    P_u = np.eye(3, dtype=np.float64) - np.outer(u, u)
    h_proj = P_u @ h
    h_norm = float(np.linalg.norm(h_proj))
    if h_norm <= min_proj_norm:
        return {"status": "HEADING_DEGENERATE", "basis": None, "det": None}

    f = h_proj / h_norm
    r = np.cross(f, u)
    r = r / max(1e-12, float(np.linalg.norm(r)))
    B = np.column_stack([r, u, -f])
    det_B = float(np.linalg.det(B))
    assert abs(det_B - 1.0) < 1e-9, f"Basis must be right-handed SO(3), got det={det_B}"
    return {
        "status": "OK",
        "basis": B,
        "right": r,
        "up": u,
        "forward": f,
        "det": det_B,
        "heading_source": heading_source.value,
    }


def strict_interval_sign(lo: float, hi: float) -> str:
    """Strictly separates positive/negative from boundary-touching intervals (e.g. [0, 2] -> UNCERTAIN)."""
    if lo > 0.0:
        return "STRICT_POS"
    if hi < 0.0:
        return "STRICT_NEG"
    return "UNCERTAIN"


def evaluate_directional_relation(
    anchor_origin: Sequence[float],
    target_pos: Sequence[float],
    heading_vec: Optional[Sequence[float]],
    up_vec: Sequence[float],
    heading_source: HeadingSource,
    e_origin: float = 0.0,
    e_target: float = 0.0,
    theta_axis_rad: float = 0.0,
) -> Dict:
    """Compute front/back & left/right intervals in anchor's right-handed SO(3) ego-frame
    using the propagated error bound E_l = e_x + e_o + 2 sin(theta_a / 2) ||d_hat||.
    """
    basis_res = build_right_handed_basis(heading_vec, up_vec, heading_source)
    if basis_res["status"] != "OK":
        return {"status": basis_res["status"], "relation": None, "det": basis_res["det"]}

    d = np.asarray(target_pos, dtype=np.float64) - np.asarray(anchor_origin, dtype=np.float64)
    d_norm = float(np.linalg.norm(d))
    f = basis_res["forward"]
    r = basis_res["right"]

    l_fwd = float(f @ d)
    l_right = float(r @ d)
    err_l = float(e_target + e_origin + 2.0 * math.sin(0.5 * max(0.0, float(theta_axis_rad))) * d_norm)

    i_fwd = (l_fwd - err_l, l_fwd + err_l)
    i_right = (l_right - err_l, l_right + err_l)
    s_fwd = strict_interval_sign(*i_fwd)
    s_right = strict_interval_sign(*i_right)

    fb = "FRONT" if s_fwd == "STRICT_POS" else ("BACK" if s_fwd == "STRICT_NEG" else "UNCERTAIN")
    lr = "RIGHT" if s_right == "STRICT_POS" else ("LEFT" if s_right == "STRICT_NEG" else "UNCERTAIN")
    az_deg = float(math.degrees(math.atan2(l_right, l_fwd)))
    margin_fwd = abs(l_fwd) / err_l if err_l > 0.0 else float("inf")
    margin_right = abs(l_right) / err_l if err_l > 0.0 else float("inf")

    if fb != "UNCERTAIN" and lr != "UNCERTAIN":
        relation = f"{fb}-{lr}"
        status = "CERTIFIED_STRICT"
    else:
        relation = f"{fb}-{lr}"
        status = "UNCERTAIN_BAND"

    return {
        "status": status,
        "relation": relation,
        "fb": fb,
        "lr": lr,
        "l_fwd": l_fwd,
        "l_right": l_right,
        "interval_fwd": i_fwd,
        "interval_right": i_right,
        "err_l": err_l,
        "margin_min": float(min(margin_fwd, margin_right)),
        "azimuth_deg": az_deg,
        "det": basis_res["det"],
        "heading_source": heading_source.value,
    }


def evaluate_metric_motion_predicate(
    X_a: Sequence[float],
    X_b: Sequence[float],
    delta_metric: Sequence[float],
    scale_interval: Optional[Tuple[float, float]] = None,
) -> Dict:
    """Comparing scaled scene distance against metric displacement
    is unidentifiable unless an external metric scale interval [s_lo, s_hi] is supplied.
    """
    if scale_interval is None:
        return {"status": "UNIDENTIFIABLE_METRIC_SCALE", "diff_lo": None, "diff_hi": None, "closer_after": None}
    s_lo, s_hi = float(scale_interval[0]), float(scale_interval[1])
    if s_lo <= 0.0 or s_hi < s_lo:
        raise ValueError("Invalid scale_interval")
    u = np.asarray(X_a, dtype=np.float64) - np.asarray(X_b, dtype=np.float64)
    v = np.asarray(delta_metric, dtype=np.float64)

    def dist_diff(s: float) -> float:
        # d_after(s) - d_before(s) = ||s*u + v|| - ||s*u||
        return float(np.linalg.norm(s * u + v) - np.linalg.norm(s * u))

    # Sample endpoints & dense interior grid over [s_lo, s_hi] to safely bound non-monotonic sign flips
    grid = np.linspace(s_lo, s_hi, 65)
    vals = [dist_diff(float(s)) for s in grid]
    d_lo, d_hi = min(vals), max(vals)
    sign = strict_interval_sign(d_lo, d_hi)
    if sign == "STRICT_NEG":
        return {"status": "OK", "diff_lo": d_lo, "diff_hi": d_hi, "closer_after": True}
    if sign == "STRICT_POS":
        return {"status": "OK", "diff_lo": d_lo, "diff_hi": d_hi, "closer_after": False}
    return {"status": "SCALE_INTERVAL_AMBIGUOUS", "diff_lo": d_lo, "diff_hi": d_hi, "closer_after": None}


def umeyama_sim3(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    weights: Optional[np.ndarray] = None,
    rank_tol: float = 1e-7,
) -> Dict:
    """Weighted Sim(3) Umeyama alignment: find s>0, R in SO(3), t minimizing sum w_i ||s R x_i + t - y_i||^2.
    Explicitly guards against collinear / rank-deficient point sets (returns ALIGN_DEGENERATE).
    """
    X = np.asarray(src_pts, dtype=np.float64)
    Y = np.asarray(dst_pts, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 3 or X.shape != Y.shape or X.shape[0] < 3:
        return {"status": "ALIGN_DEGENERATE", "s": None, "R": None, "t": None, "rms": None}

    n = X.shape[0]
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if np.any(w < 0.0) or float(w.sum()) <= 1e-12:
        return {"status": "ALIGN_DEGENERATE", "s": None, "R": None, "t": None, "rms": None}
    w = w / float(w.sum())

    mu_x = np.sum(w[:, None] * X, axis=0)
    mu_y = np.sum(w[:, None] * Y, axis=0)
    Xc = X - mu_x
    Yc = Y - mu_y

    # Check collinearity / degeneracy via singular values of weighted centered coordinates
    sw_x = np.linalg.svd(Xc * np.sqrt(w)[:, None], compute_uv=False)
    sw_y = np.linalg.svd(Yc * np.sqrt(w)[:, None], compute_uv=False)
    if sw_x[0] < rank_tol or sw_x[1] < rank_tol * max(1.0, sw_x[0]) or sw_y[0] < rank_tol or sw_y[1] < rank_tol * max(1.0, sw_y[0]):
        return {"status": "ALIGN_DEGENERATE", "s": None, "R": None, "t": None, "rms": None}

    var_x = float(np.sum(w * np.sum(Xc * Xc, axis=1)))
    if var_x <= 1e-12:
        return {"status": "ALIGN_DEGENERATE", "s": None, "R": None, "t": None, "rms": None}

    Sigma = (Yc * w[:, None]).T @ Xc
    U, D_vals, Vt = np.linalg.svd(Sigma)
    S_diag = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0.0:
        S_diag[2, 2] = -1.0
    R = U @ S_diag @ Vt
    s = float(np.sum(D_vals * np.diag(S_diag)) / var_x)
    if s <= 1e-9:
        return {"status": "ALIGN_DEGENERATE", "s": None, "R": None, "t": None, "rms": None}
    t = mu_y - s * (R @ mu_x)

    aligned = (s * (X @ R.T)) + t
    rms = float(math.sqrt(np.sum(w * np.sum((aligned - Y) ** 2, axis=1))))
    return {"status": "OK", "s": s, "R": R, "t": t, "rms": rms, "aligned": aligned}


def fuse_multi_anchor_runs(
    anchor_ids: Sequence[int],
    world_points_by_anchor: Sequence[np.ndarray],
    n_views: int,
    has_ground_truth_bound: bool = False,
) -> Dict:
    """Fuse multi-anchor Sim(3) reconstructions into canonical frame 0.
    Strictly enforces distinct anchor count <= n_views and labels empirical agreement vs certified GT bound.
    """
    uniq_anchors = list(dict.fromkeys(int(a) for a in anchor_ids))
    if len(uniq_anchors) > n_views:
        raise ValueError(f"Cannot have {len(uniq_anchors)} distinct anchor IDs for {n_views} views")
    if len(world_points_by_anchor) != len(uniq_anchors) or len(uniq_anchors) == 0:
        raise ValueError("world_points_by_anchor must match unique anchor_ids")

    ref = np.asarray(world_points_by_anchor[0], dtype=np.float64)
    aligned_runs = [ref]
    align_rms: List[float] = [0.0]

    for k in range(1, len(uniq_anchors)):
        res = umeyama_sim3(world_points_by_anchor[k], ref)
        if res["status"] != "OK":
            return {
                "status": "ALIGN_DEGENERATE",
                "anchor_ids": uniq_anchors,
                "bound_kind": BoundKind.EMPIRICAL_AGREEMENT.value,
            }
        aligned_runs.append(res["aligned"])
        align_rms.append(res["rms"])

    stack = np.stack(aligned_runs, axis=0)  # (A, N, 3)
    fused_pts = np.median(stack, axis=0)
    # Per-point empirical spread across anchor permutations
    spreads = np.max(np.linalg.norm(stack - fused_pts[None, :, :], axis=-1), axis=0)
    max_spread = float(np.max(spreads)) if spreads.size > 0 else 0.0
    q90_spread = float(np.quantile(spreads, 0.90)) if spreads.size > 0 else 0.0

    # Zero spread between runs can coexist with a shared systematic bias.
    bound_kind = BoundKind.CERTIFIED_METRIC_BOUND if has_ground_truth_bound else BoundKind.EMPIRICAL_AGREEMENT
    return {
        "status": "OK",
        "anchor_ids": uniq_anchors,
        "fused_points": fused_pts,
        "point_spreads": spreads,
        "max_spread": max_spread,
        "q90_spread": q90_spread,
        "align_rms": align_rms,
        "bound_kind": bound_kind.value,
    }


def evaluate_distance_diff_with_margin(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    pts_c: np.ndarray,
    eps_a: float,
    eps_b: float,
    eps_c: float,
    full_surface_observed: bool = True,
) -> Dict:
    """Bound the error in a distance difference using the triangle inequality.
       Moving A by eps_a can change d(A,B) - d(A,C) by up to 2*eps_a.
       Total error band = 2*eps_a + eps_b + eps_c.
       Certifying full-surface separation requires full_surface_observed=True.
    """
    A = np.asarray(pts_a, dtype=np.float64)
    B = np.asarray(pts_b, dtype=np.float64)
    C = np.asarray(pts_c, dtype=np.float64)
    d_ab = float(np.min(np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)))
    d_ac = float(np.min(np.linalg.norm(A[:, None, :] - C[None, :, :], axis=-1)))
    diff = d_ab - d_ac
    band = float(2.0 * eps_a + eps_b + eps_c)
    sign = strict_interval_sign(diff - band, diff + band)
    if not full_surface_observed:
        return {
            "status": "VISIBLE_SURFACE_ONLY",
            "bound_kind": BoundKind.VISIBLE_SURFACE_ONLY.value,
            "d_ab": d_ab,
            "d_ac": d_ac,
            "diff": diff,
            "band": band,
            "a_closer_to_b_certified": None,
        }
    return {
        "status": "CERTIFIED_STRICT" if sign != "UNCERTAIN" else "UNCERTAIN_BAND",
        "bound_kind": BoundKind.CERTIFIED_METRIC_BOUND.value,
        "d_ab": d_ab,
        "d_ac": d_ac,
        "diff": diff,
        "band": band,
        "a_closer_to_b_certified": (True if sign == "STRICT_NEG" else (False if sign == "STRICT_POS" else None)),
    }


def decompose_camera_object_motion(
    X_w_t0: Sequence[float],
    X_w_t1: Sequence[float],
    R_cw_t0: np.ndarray,
    t_cw_t0: np.ndarray,
    R_cw_t1: np.ndarray,
    t_cw_t1: np.ndarray,
) -> Dict:
    """Separates camera-frame apparent shift from true world-frame object displacement d_obj."""
    Xw0 = np.asarray(X_w_t0, dtype=np.float64)
    Xw1 = np.asarray(X_w_t1, dtype=np.float64)
    Xc0 = np.asarray(R_cw_t0, dtype=np.float64) @ Xw0 + np.asarray(t_cw_t0, dtype=np.float64)
    Xc1 = np.asarray(R_cw_t1, dtype=np.float64) @ Xw1 + np.asarray(t_cw_t1, dtype=np.float64)
    C0 = camera_center(R_cw_t0, t_cw_t0)
    C1 = camera_center(R_cw_t1, t_cw_t1)
    return {
        "d_cam_apparent": float(np.linalg.norm(Xc1 - Xc0)),
        "d_obj_world": float(np.linalg.norm(Xw1 - Xw0)),
        "d_ego_cam": float(np.linalg.norm(C1 - C0)),
        "cam_delta_world": (C1 - C0).tolist(),
        "obj_delta_world": (Xw1 - Xw0).tolist(),
    }


def ray_parallax_min_eig(unit_rays: np.ndarray, weights: Optional[np.ndarray] = None) -> float:
    """Return the smallest eigenvalue of H_p(S) = sum w_v (I - r_v r_v^T)."""
    R = np.asarray(unit_rays, dtype=np.float64)
    if R.ndim != 2 or R.shape[1] != 3 or R.shape[0] < 2:
        return 0.0
    norms = np.linalg.norm(R, axis=1, keepdims=True)
    R = R / np.maximum(1e-12, norms)
    w = np.ones(R.shape[0], dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    H = np.zeros((3, 3), dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)
    for wi, r in zip(w, R):
        H += float(wi) * (I3 - np.outer(r, r))
    eigs = np.linalg.eigvalsh(0.5 * (H + H.T))
    return float(max(0.0, eigs[0]))


def submodular_ray_selection(
    coverage_matrix: np.ndarray,
    budget_k: int,
    required_views: Optional[Sequence[int]] = None,
) -> Dict:
    """Monotone submodular facility-location / max-cover view selection:
       F(S) = sum_u max_{v in S} M[u, v].
       Mandatory views are fixed first; if n_views <= budget_k or required_views fill budget, pass through verbatim.
    """
    M = np.asarray(coverage_matrix, dtype=np.float64)
    if M.ndim != 2:
        raise ValueError("coverage_matrix must be 2D (n_sectors, n_views)")
    n_sectors, n_views = M.shape
    req = list(dict.fromkeys(int(v) for v in (required_views or [])))
    if n_views <= budget_k:
        selected = list(range(n_views))
        val = float(np.sum(np.max(M[:, selected], axis=1))) if selected else 0.0
        return {"selected_views": selected, "objective": val, "passthrough": True}
    if len(req) >= budget_k:
        selected = req[:budget_k]
        val = float(np.sum(np.max(M[:, selected], axis=1))) if selected else 0.0
        return {"selected_views": selected, "objective": val, "passthrough": True}

    selected = list(req)
    cur_max = np.max(M[:, selected], axis=1) if selected else np.zeros(n_sectors, dtype=np.float64)
    avail = [v for v in range(n_views) if v not in set(selected)]

    while len(selected) < budget_k and avail:
        best_v = avail[0]
        best_gain = -1.0
        for v in avail:
            gain = float(np.sum(np.maximum(cur_max, M[:, v]) - cur_max))
            if gain > best_gain + 1e-15:
                best_gain = gain
                best_v = v
        selected.append(best_v)
        avail.remove(best_v)
        cur_max = np.maximum(cur_max, M[:, best_v])

    return {
        "selected_views": selected,
        "objective": float(np.sum(cur_max)),
        "passthrough": False,
    }
