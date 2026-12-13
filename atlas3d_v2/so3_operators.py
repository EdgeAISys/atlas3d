"""SO(3) and Sim(3) spatial operators and cross-backbone alignment.

Convert VGGT world-to-camera poses and Pi3 camera-to-world poses to a shared
convention, quantify disagreement, and evaluate six geometric operators.
"""

from enum import Enum
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from atlas3d.geometry import (
    BoundKind,
    HeadingSource,
    build_right_handed_basis,
    strict_interval_sign,
    umeyama_sim3,
)


def c2w_to_w2c(Q_c2w: np.ndarray, C_w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert Pi3 camera->world (X_w = Q X_c + C) to OpenCV world->camera (X_c = R X_w + t)."""
    Q = np.asarray(Q_c2w, dtype=np.float64)
    C = np.asarray(C_w, dtype=np.float64)
    R = Q.T
    t = -R @ C
    return R, t


def w2c_to_c2w(R_w2c: np.ndarray, t_w2c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert OpenCV world->camera (X_c = R X_w + t) to camera->world (X_w = Q X_c + C)."""
    R = np.asarray(R_w2c, dtype=np.float64)
    t = np.asarray(t_w2c, dtype=np.float64)
    Q = R.T
    C = -Q @ t
    return Q, C


def homogeneous_4x4(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64)
    T[:3, 3] = np.asarray(t, dtype=np.float64)
    return T


def rotation_geodesic_rad(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Exact geodesic angle in [0, pi] on SO(3): arccos((tr(R_a^T R_b) - 1) / 2)."""
    D = np.asarray(R_a, dtype=np.float64).T @ np.asarray(R_b, dtype=np.float64)
    val = 0.5 * (float(np.trace(D)) - 1.0)
    return float(math.acos(max(-1.0, min(1.0, val))))


def rotation_geodesic_mean(R_a: np.ndarray, R_b: np.ndarray) -> np.ndarray:
    """Exact SO(3) geodesic midpoint of two rotations via SVD projection of (R_a + R_b)."""
    M = np.asarray(R_a, dtype=np.float64) + np.asarray(R_b, dtype=np.float64)
    U, _, Vt = np.linalg.svd(M)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U @ Vt) < 0.0:
        S[2, 2] = -1.0
    return U @ S @ Vt


def fit_pinhole_from_local_points(local_points_hw3: np.ndarray, conf_hw: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Recover approximate pinhole intrinsics (fx, fy, cx, cy) from Pi3 local_points (u = fx*(X/Z)+cx, v = fy*(Y/Z)+cy)
    and check held-out ray consistency. Always keeps local_points liftable even if pinhole fit fails.
    """
    pts = np.asarray(local_points_hw3, dtype=np.float64)
    H, W, _ = pts.shape
    ys, xs = np.mgrid[0:H, 0:W]
    Z = pts[..., 2]
    valid = np.isfinite(Z) & (Z > 1e-4)
    if conf_hw is not None:
        valid &= np.asarray(conf_hw) > float(np.percentile(conf_hw, 25))
    idx = np.flatnonzero(valid)
    if idx.size < 16:
        return {"status": "PINHOLE_INSUFFICIENT", "K": None, "holdout_px_err": None}

    # Subsample deterministically into fit (75%) and held-out (25%)
    step = max(1, idx.size // 400)
    sub = idx[::step]
    fit_i = sub[0::4]
    if fit_i.size < 8:
        fit_i = sub[: max(8, len(sub) // 2)]
        ho_i = sub[len(sub) // 2 :]
    else:
        mask_ho = np.zeros(len(sub), dtype=bool)
        mask_ho[3::4] = True
        fit_i = sub[~mask_ho]
        ho_i = sub[mask_ho]

    X_f = pts.reshape(-1, 3)[fit_i]
    u_f = xs.reshape(-1)[fit_i].astype(np.float64)
    v_f = ys.reshape(-1)[fit_i].astype(np.float64)
    rx = X_f[:, 0] / X_f[:, 2]
    ry = X_f[:, 1] / X_f[:, 2]

    Ax = np.column_stack([rx, np.ones_like(rx)])
    Ay = np.column_stack([ry, np.ones_like(ry)])
    fx, cx = np.linalg.lstsq(Ax, u_f, rcond=None)[0]
    fy, cy = np.linalg.lstsq(Ay, v_f, rcond=None)[0]
    if fx <= 1.0 or fy <= 1.0:
        return {"status": "PINHOLE_DEGENERATE", "K": None, "holdout_px_err": None}

    K = np.array([[float(fx), 0.0, float(cx)], [0.0, float(fy), float(cy)], [0.0, 0.0, 1.0]], dtype=np.float64)
    if ho_i.size > 0:
        X_h = pts.reshape(-1, 3)[ho_i]
        u_h = xs.reshape(-1)[ho_i].astype(np.float64)
        v_h = ys.reshape(-1)[ho_i].astype(np.float64)
        u_hat = fx * (X_h[:, 0] / X_h[:, 2]) + cx
        v_hat = fy * (X_h[:, 1] / X_h[:, 2]) + cy
        err_px = float(np.median(np.hypot(u_hat - u_h, v_hat - v_h)))
        p95_px = float(np.percentile(np.hypot(u_hat - u_h, v_hat - v_h), 95))
    else:
        err_px, p95_px = 0.0, 0.0

    ok = err_px < 4.0 and p95_px < 12.0
    return {
        "status": "OK" if ok else "PINHOLE_HOLDOUT_FAIL",
        "K": K,
        "holdout_px_err": err_px,
        "holdout_p95_err": p95_px,
    }


def cross_backbone_disagreement(
    Q_a_list: Sequence[np.ndarray],
    C_a_list: Sequence[np.ndarray],
    pts_a_fit: np.ndarray,
    pts_a_holdout: np.ndarray,
    Q_b_list: Sequence[np.ndarray],
    C_b_list: Sequence[np.ndarray],
    pts_b_fit: np.ndarray,
    pts_b_holdout: np.ndarray,
    scene_scale_a: float,
    short_baseline_tol: float = 0.03,
) -> Dict[str, Any]:
    """Measure cross-backbone disagreement between VGGT and Pi3.
    All camera poses are in unified camera->world (Q_i, C_i) representation.
    Computes:
      - delta_rot_deg: max geodesic angle between relative rotations Q_{a,1}^T Q_{a,v} and Q_{b,1}^T Q_{b,v}
        - delta_trans_dir_deg: angular disagreement of camera-1-frame displacement directions (None near zero baseline)
      - delta_trans_mag: difference in scale-normalized displacement magnitudes
      - delta_pts: Sim(3)-aligned held-out point disagreement normalized by scene_scale_a
    """
    M = len(Q_a_list)
    assert len(Q_b_list) == M and len(C_a_list) == M and len(C_b_list) == M
    sc_a = max(1e-4, float(scene_scale_a))

    al = umeyama_sim3(pts_b_fit, pts_a_fit)
    if al["status"] != "OK":
        return {
            "status": "ALIGN_DEGENERATE",
            "bound_kind": BoundKind.EMPIRICAL_AGREEMENT.value,
            "delta_rot_deg": None,
            "delta_trans_dir_deg": None,
            "delta_trans_mag": None,
            "delta_pts": None,
            "sim3_scale": None,
        }

    s_ba, R_ba, t_ba = al["s"], al["R"], al["t"]
    # Evaluate disagreement on the held-out points.
    ho_b_aligned = s_ba * (np.asarray(pts_b_holdout, dtype=np.float64) @ R_ba.T) + t_ba
    ho_diffs = np.linalg.norm(ho_b_aligned - np.asarray(pts_a_holdout, dtype=np.float64), axis=-1)
    delta_pts = float(np.mean(ho_diffs) / sc_a) if ho_diffs.size > 0 else 0.0

    # Relative rotations & translations in Frame 0's ego coordinates
    Qa0 = np.asarray(Q_a_list[0], dtype=np.float64)
    Qb0 = np.asarray(Q_b_list[0], dtype=np.float64)
    Ca0 = np.asarray(C_a_list[0], dtype=np.float64)
    Cb0 = np.asarray(C_b_list[0], dtype=np.float64)

    rot_degs: List[float] = []
    trans_dir_degs: List[float] = []
    trans_mag_diffs: List[float] = []

    for v in range(1, M):
        Qav = np.asarray(Q_a_list[v], dtype=np.float64)
        Qbv = np.asarray(Q_b_list[v], dtype=np.float64)
        R_rel_a = Qa0.T @ Qav
        R_rel_b = Qb0.T @ Qbv
        rot_degs.append(math.degrees(rotation_geodesic_rad(R_rel_a, R_rel_b)))

        # Displacements expressed in each backbone's own Frame-0 camera coordinates, normalized by Sim(3) matched scale
        da = Qa0.T @ (np.asarray(C_a_list[v], dtype=np.float64) - Ca0) / sc_a
        db = Qb0.T @ (np.asarray(C_b_list[v], dtype=np.float64) - Cb0) * (s_ba / sc_a)
        na, nb = float(np.linalg.norm(da)), float(np.linalg.norm(db))
        trans_mag_diffs.append(abs(na - nb))
        if na >= short_baseline_tol and nb >= short_baseline_tol:
            cosv = float(np.dot(da, db) / (na * nb))
            trans_dir_degs.append(math.degrees(math.acos(max(-1.0, min(1.0, cosv)))))

    return {
        "status": "OK",
        "bound_kind": BoundKind.EMPIRICAL_AGREEMENT.value,
        "delta_rot_deg": float(max(rot_degs)) if rot_degs else 0.0,
        "delta_trans_dir_deg": float(max(trans_dir_degs)) if trans_dir_degs else None,
        "delta_trans_mag": float(max(trans_mag_diffs)) if trans_mag_diffs else 0.0,
        "delta_pts": delta_pts,
        "sim3_scale": float(s_ba),
        "sim3_R": R_ba.tolist(),
        "sim3_t": t_ba.tolist(),
    }


def _cam_ego_axes(Q_c2w: np.ndarray) -> Dict[str, np.ndarray]:
    """OpenCV c2w: +X=right, -Y=up, +Z=forward => right-handed basis B = [r, u, -f] with det=+1."""
    Q = np.asarray(Q_c2w, dtype=np.float64)
    g = Q @ np.array([0.0, 0.0, 1.0])
    u_img = -Q @ np.array([0.0, 1.0, 0.0])
    b = build_right_handed_basis(g, u_img, HeadingSource.CAMERA_AXIS)
    return {"r": b["right"], "u": b["up"], "f": b["forward"], "g": g, "B": b["basis"]}


def op_cam_motion(
    Q1: np.ndarray,
    C1: np.ndarray,
    Q2: np.ndarray,
    C2: np.ndarray,
    scene_scale: float = 1.0,
    min_horiz_norm: float = 1e-4,
) -> Dict[str, Any]:
    """Operator 1. Camera ego-motion from frame 1 to frame 2.
    - Active world rotation: R_active_world = Q2 @ Q1.T
    - Camera 2 expressed in Camera 1 frame: R_rel_in_c1 = Q1.T @ Q2
    - Use the unleveled optical axis g2 for yaw and pitch = atan2(u1·g2, sqrt((r1·g2)^2 + (f1·g2)^2)).
    - Report the full SO(3) geodesic angle, which captures pure roll.
    """
    Q1 = np.asarray(Q1, dtype=np.float64)
    Q2 = np.asarray(Q2, dtype=np.float64)
    C1 = np.asarray(C1, dtype=np.float64)
    C2 = np.asarray(C2, dtype=np.float64)
    sc = max(1e-6, float(scene_scale))

    ax1 = _cam_ego_axes(Q1)
    r1, u1, f1 = ax1["r"], ax1["u"], ax1["f"]
    g2 = Q2 @ np.array([0.0, 0.0, 1.0])

    dc = (C2 - C1) / sc
    d_right = float(r1 @ dc)
    d_up = float(u1 @ dc)
    d_fwd = float(f1 @ dc)
    trans_norm = float(math.sqrt(d_right ** 2 + d_up ** 2 + d_fwd ** 2))

    proj_r = float(r1 @ g2)
    proj_f = float(f1 @ g2)
    proj_u = float(u1 @ g2)
    horiz_norm = float(math.hypot(proj_r, proj_f))

    yaw_deg = None if horiz_norm < min_horiz_norm else float(math.degrees(math.atan2(proj_r, proj_f)))
    pitch_deg = float(math.degrees(math.atan2(proj_u, horiz_norm)))

    R_rel = Q1.T @ Q2
    rot_geodesic_deg = float(math.degrees(rotation_geodesic_rad(Q1, Q2)))

    # Roll around optical axis: angle of Camera 2's up axis in Camera 1's (r1, u1) plane
    u2 = -Q2 @ np.array([0.0, 1.0, 0.0])
    roll_deg = float(math.degrees(math.atan2(float(r1 @ u2), float(u1 @ u2))))

    return {
        "status": "OK" if yaw_deg is not None else "YAW_UNDEFINED_VERTICAL_GAZE",
        "d_right": d_right,
        "d_up": d_up,
        "d_fwd": d_fwd,
        "trans_norm": trans_norm,
        "yaw_deg": yaw_deg,
        "pitch_deg": pitch_deg,
        "roll_deg": roll_deg,
        "rot_geodesic_deg": rot_geodesic_deg,
        "R_active_world": (Q2 @ Q1.T).tolist(),
        "R_rel_in_c1": R_rel.tolist(),
    }


def _az_from_vec_in_basis(vec: np.ndarray, r: np.ndarray, f: np.ndarray, min_norm: float = 1e-6) -> Optional[float]:
    pr = float(r @ vec)
    pf = float(f @ vec)
    if math.hypot(pr, pf) < min_norm:
        return None
    return float(math.degrees(math.atan2(pr, pf)))


def _sector_label_4way(az_deg: Optional[float]) -> Optional[str]:
    if az_deg is None:
        return None
    if -45.0 <= az_deg < 45.0:
        return "FRONT"
    if 45.0 <= az_deg < 135.0:
        return "RIGHT"
    if -135.0 <= az_deg < -45.0:
        return "LEFT"
    return "BACK"


def _quadrant_label(az_deg: Optional[float]) -> Optional[str]:
    if az_deg is None:
        return None
    fb = "FRONT" if abs(az_deg) <= 90.0 else "REAR"
    lr = "RIGHT" if az_deg >= 0.0 else "LEFT"
    return f"{fb}_{lr}"


def op_rel_pose_frame(
    Q1: np.ndarray,
    C1: np.ndarray,
    Q2: np.ndarray,
    C2: np.ndarray,
    min_pos_norm: float = 1e-5,
) -> Dict[str, Any]:
    """Operator 2. Compute relative camera positions and headings.
      - pos_c2_in_c1 (where Cam 2 is from Cam 1's ego frame)
        - pos_c1_in_c2 (position of camera 1 recomputed in camera 2's ego frame)
      - heading_c2_in_c1 (where Cam 2's optical axis points in Cam 1's ego frame)
      - c2_looks_at_c1_deg (angle between Cam 2's optical axis and vector C1 - C2)
    """
    Q1, Q2 = np.asarray(Q1, dtype=np.float64), np.asarray(Q2, dtype=np.float64)
    C1, C2 = np.asarray(C1, dtype=np.float64), np.asarray(C2, dtype=np.float64)
    ax1, ax2 = _cam_ego_axes(Q1), _cam_ego_axes(Q2)

    d12 = C2 - C1
    d21 = C1 - C2
    dist = float(np.linalg.norm(d12))
    pos_c2_in_c1_az = None if dist < min_pos_norm else _az_from_vec_in_basis(d12, ax1["r"], ax1["f"], min_pos_norm)
    pos_c1_in_c2_az = None if dist < min_pos_norm else _az_from_vec_in_basis(d21, ax2["r"], ax2["f"], min_pos_norm)
    heading_c2_in_c1_az = _az_from_vec_in_basis(ax2["g"], ax1["r"], ax1["f"], 1e-5)

    if dist >= min_pos_norm:
        v21_u = d21 / dist
        c2_looks_at_c1_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, float(ax2["g"] @ v21_u))))))
    else:
        c2_looks_at_c1_deg = None

    return {
        "status": "OK" if pos_c2_in_c1_az is not None else "COINCIDENT_CENTERS_HEADING_ONLY",
        "dist": dist,
        "pos_c2_in_c1_az_deg": pos_c2_in_c1_az,
        "pos_c2_in_c1_sector": _sector_label_4way(pos_c2_in_c1_az),
        "pos_c2_in_c1_quadrant": _quadrant_label(pos_c2_in_c1_az),
        "pos_c1_in_c2_az_deg": pos_c1_in_c2_az,
        "pos_c1_in_c2_sector": _sector_label_4way(pos_c1_in_c2_az),
        "pos_c1_in_c2_quadrant": _quadrant_label(pos_c1_in_c2_az),
        "heading_c2_in_c1_az_deg": heading_c2_in_c1_az,
        "heading_c2_in_c1_sector": _sector_label_4way(heading_c2_in_c1_az),
        "c2_looks_at_c1_deg": c2_looks_at_c1_deg,
    }


def _wrap_pi(ang: float) -> float:
    return (ang + math.pi) % (2.0 * math.pi) - math.pi


def op_anchor_sector(
    anchor_origin: Sequence[float],
    target_pos: Sequence[float],
    heading_vec: Optional[Sequence[float]],
    up_vec: Sequence[float],
    heading_source: HeadingSource,
    e_origin: float = 0.0,
    e_target: float = 0.0,
    theta_axis_rad: float = 0.0,
) -> Dict[str, Any]:
    """Operator 3. Right-handed SO(3) anchor sector with an exact circular-arc interval
    handling +-pi wraparound, origin-containment guard, and strict zero-crossing check.
    """
    b = build_right_handed_basis(heading_vec, up_vec, heading_source)
    if b["status"] != "OK":
        return {"status": b["status"], "det": b["det"], "az_deg": None, "arc_half_deg": None, "locked": False}

    d = np.asarray(target_pos, dtype=np.float64) - np.asarray(anchor_origin, dtype=np.float64)
    d_norm = float(np.linalg.norm(d))
    r, f = b["right"], b["forward"]
    pr = float(r @ d)
    pf = float(f @ d)
    horiz_r = float(math.hypot(pr, pf))
    E = float(e_target + e_origin + 2.0 * math.sin(0.5 * max(0.0, float(theta_axis_rad))) * d_norm)

    # Azimuth is undefined if the joint horizontal feasible disk contains the origin.
    if horiz_r <= E or horiz_r < 1e-9:
        return {
            "status": "ORIGIN_IN_FEASIBLE_DISK",
            "det": b["det"],
            "pr": pr,
            "pf": pf,
            "err_radius": E,
            "az_deg": None,
            "arc_half_deg": None,
            "locked": False,
        }

    az_rad = math.atan2(pr, pf)
    arc_half_rad = math.asin(min(1.0, E / horiz_r))
    # Exact circular arc endpoints wrapped to (-pi, pi]
    lo_rad = _wrap_pi(az_rad - arc_half_rad)
    hi_rad = _wrap_pi(az_rad + arc_half_rad)

    s_fwd = strict_interval_sign(pf - E, pf + E)
    s_right = strict_interval_sign(pr - E, pr + E)
    fb = "FRONT" if s_fwd == "STRICT_POS" else ("BACK" if s_fwd == "STRICT_NEG" else "UNCERTAIN")
    lr = "RIGHT" if s_right == "STRICT_POS" else ("LEFT" if s_right == "STRICT_NEG" else "UNCERTAIN")
    locked = (fb != "UNCERTAIN") and (lr != "UNCERTAIN")

    return {
        "status": "CERTIFIED_STRICT" if locked else "UNCERTAIN_BAND",
        "det": b["det"],
        "pr": pr,
        "pf": pf,
        "err_radius": E,
        "az_deg": float(math.degrees(az_rad)),
        "arc_half_deg": float(math.degrees(arc_half_rad)),
        "arc_lo_deg": float(math.degrees(lo_rad)),
        "arc_hi_deg": float(math.degrees(hi_rad)),
        "fb": fb,
        "lr": lr,
        "relation": f"{fb}_{lr}",
        "locked": locked,
    }


def check_snr_strict_lock(margin_best: float, margin_second: float, err_bound: float, interval_crosses_zero: bool) -> Dict[str, Any]:
    """Lock only when the interval excludes zero, the best margin exceeds the error bound, and SNR > 1."""
    snr = (margin_best - margin_second) / max(1e-6, float(err_bound))
    locked = (not interval_crosses_zero) and (margin_best > float(err_bound)) and (snr > 1.0)
    return {"snr": float(snr), "locked": bool(locked)}


def op_dist_order(
    A: Sequence[float],
    B: Sequence[float],
    C: Sequence[float],
    eps_a: float = 0.0,
    eps_b: float = 0.0,
    eps_c: float = 0.0,
    exogenous_metric_step: Optional[Sequence[float]] = None,
    scale_interval: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Operator 4. Delta = d(A,C) - d(A,B) > 0 means B is closer to A than C.
    Error band = 2*eps_a + eps_b + eps_c. Guards exogenous metric steps when scale is unidentifiable.
    """
    pa, pb, pc = np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64), np.asarray(C, dtype=np.float64)
    if exogenous_metric_step is not None:
        if scale_interval is None:
            return {"status": "UNIDENTIFIABLE_METRIC_SCALE", "closer": None, "delta": None}
        u = np.asarray(exogenous_metric_step, dtype=np.float64)
        s_lo, s_hi = float(scale_interval[0]), float(scale_interval[1])
        vals = [
            float(np.linalg.norm(s * (pc - pa) - u) - np.linalg.norm(s * (pb - pa) - u))
            for s in np.linspace(s_lo, s_hi, 65)
        ]
        sgn = strict_interval_sign(min(vals), max(vals))
        if sgn == "UNCERTAIN":
            return {"status": "UNIDENTIFIABLE_METRIC_SCALE", "closer": None, "delta_lo": min(vals), "delta_hi": max(vals)}
        return {"status": "OK", "closer": "B" if sgn == "STRICT_POS" else "C", "delta_lo": min(vals), "delta_hi": max(vals)}

    dab = float(np.linalg.norm(pa - pb))
    dac = float(np.linalg.norm(pa - pc))
    delta = dac - dab  # > 0 => B closer to A
    band = float(2.0 * eps_a + eps_b + eps_c)
    sgn = strict_interval_sign(delta - band, delta + band)
    return {
        "status": "CERTIFIED_STRICT" if sgn != "UNCERTAIN" else "UNCERTAIN_BAND",
        "d_ab": dab,
        "d_ac": dac,
        "delta": delta,
        "band": band,
        "closer": "B" if sgn == "STRICT_POS" else ("C" if sgn == "STRICT_NEG" else None),
    }


def op_dynamic_obj_traj(
    X_obj_t1_cam1: Sequence[float],
    X_obj_t2_cam2: Sequence[float],
    Q1: np.ndarray,
    C1: np.ndarray,
    Q2: np.ndarray,
    C2: np.ndarray,
    static_bg_pts_t1: Optional[np.ndarray] = None,
    static_bg_pts_t2: Optional[np.ndarray] = None,
    scene_scale: float = 1.0,
) -> Dict[str, Any]:
    """Operator 5. World-frame object displacement separated from camera motion.
    When cross-frame alignment is supplied, it requires a static background reference. If static_bg_pts
    are empty/insufficient when explicitly passed, returns MISSING_STATIC_REFERENCE.
    """
    if static_bg_pts_t1 is not None or static_bg_pts_t2 is not None:
        if static_bg_pts_t1 is None or static_bg_pts_t2 is None or len(static_bg_pts_t1) < 4:
            return {"status": "MISSING_STATIC_REFERENCE", "d_obj_world": None}
        al = umeyama_sim3(static_bg_pts_t2, static_bg_pts_t1)
        if al["status"] != "OK":
            return {"status": "MISSING_STATIC_REFERENCE", "d_obj_world": None}

    Q1, C1 = np.asarray(Q1, dtype=np.float64), np.asarray(C1, dtype=np.float64)
    Q2, C2 = np.asarray(Q2, dtype=np.float64), np.asarray(C2, dtype=np.float64)
    Xw1 = Q1 @ np.asarray(X_obj_t1_cam1, dtype=np.float64) + C1
    Xw2 = Q2 @ np.asarray(X_obj_t2_cam2, dtype=np.float64) + C2
    dw = Xw2 - Xw1
    sc = max(1e-6, float(scene_scale))
    ax1 = _cam_ego_axes(Q1)
    return {
        "status": "OK",
        "X_w1": Xw1.tolist(),
        "X_w2": Xw2.tolist(),
        "d_obj_world": dw.tolist(),
        "d_obj_norm": float(np.linalg.norm(dw) / sc),
        "d_right_in_c1": float((ax1["r"] @ dw) / sc),
        "d_up_in_c1": float((ax1["u"] @ dw) / sc),
        "d_fwd_in_c1": float((ax1["f"] @ dw) / sc),  # A negative radial change indicates motion toward camera 1.
    }


def resolve_bimodal_depth_clusters(
    cluster_depths: Sequence[float],
    target_ref_depth: float,
    cross_view_supported_idx: Optional[int] = None,
) -> Dict[str, Any]:
    """Resolve an occluded bimodal box only if the clusters agree on ordering
    or cross-view instance support selects a cluster.
    """
    ds = [float(x) for x in cluster_depths]
    if not ds:
        return {"status": "NO_DEPTH", "selected_depth": None}
    if cross_view_supported_idx is not None and 0 <= cross_view_supported_idx < len(ds):
        return {"status": "BOUND_BY_CROSS_VIEW", "selected_depth": ds[cross_view_supported_idx]}
    signs = {1 if d > target_ref_depth else (-1 if d < target_ref_depth else 0) for d in ds}
    if len(signs) > 1:
        return {"status": "AMBIGUOUS_DEPTH_CLUSTER", "selected_depth": None, "candidates": ds}
    return {"status": "UNANIMOUS_CLUSTERS", "selected_depth": float(np.median(ds))}


def op_chain_compose_rigid(
    transforms: Sequence[Tuple[np.ndarray, np.ndarray]],
    point: Sequence[float],
    angle_err_rad: float = 0.0,
    trans_err: float = 0.0,
) -> Dict[str, Any]:
    """Operator 6. Noncommutative rigid transform composition T_m o ... o T_1(p)
    with lever-arm error bound 2*sin(theta/2)*||p|| at each step.
    """
    if len(transforms) > 3:
        raise ValueError("Bounded DAG supports at most 3 steps")
    p = np.asarray(point, dtype=np.float64)
    total_err = 0.0
    for R, t in transforms:
        Rm = np.asarray(R, dtype=np.float64)
        tv = np.asarray(t, dtype=np.float64)
        lever = float(np.linalg.norm(p))
        total_err += 2.0 * math.sin(0.5 * max(0.0, float(angle_err_rad))) * lever + float(trans_err)
        p = Rm @ p + tv
    return {"point": p.tolist(), "pos_err_envelope": float(total_err)}


def build_pixel_center_affine(
    orig_w: int,
    orig_h: int,
    model_w: int,
    model_h: int,
    crop_left: float = 0.0,
    crop_top: float = 0.0,
    crop_w: Optional[float] = None,
    crop_h: Optional[float] = None,
    pad_left: float = 0.0,
    pad_top: float = 0.0,
    scaled_w: Optional[float] = None,
    scaled_h: Optional[float] = None,
) -> np.ndarray:
    """Exact 3x3 pixel-center (+0.5) affine from original pixel (u, v) to model grid (u', v'):
    u_m + 0.5 = pad_left + (u_o + 0.5 - crop_left) * (sw / cw).
    Supports non-square resize, center/arbitrary crop, and asymmetric padding.
    """
    cw = float(orig_w) if crop_w is None else float(crop_w)
    ch = float(orig_h) if crop_h is None else float(crop_h)
    sw = float(model_w) - 2.0 * float(pad_left) if scaled_w is None else float(scaled_w)
    sh = float(model_h) - 2.0 * float(pad_top) if scaled_h is None else float(scaled_h)
    sx = sw / max(1e-9, cw)
    sy = sh / max(1e-9, ch)
    tx = float(pad_left) + (0.5 - float(crop_left)) * sx - 0.5
    ty = float(pad_top) + (0.5 - float(crop_top)) * sy - 0.5
    return np.array([[sx, 0.0, tx], [0.0, sy, ty], [0.0, 0.0, 1.0]], dtype=np.float64)


def lift_pixel_from_local_points(
    local_points_hw3: np.ndarray,
    uv_orig: Sequence[float],
    Q_c2w: np.ndarray,
    C_w: np.ndarray,
    A_preproc: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Directly lift original pixel (u, v) using Pi3 dense local_points without needing pinhole K."""
    pts = np.asarray(local_points_hw3, dtype=np.float64)
    H, W, _ = pts.shape
    p = np.array([float(uv_orig[0]), float(uv_orig[1]), 1.0], dtype=np.float64)
    if A_preproc is not None:
        p = np.asarray(A_preproc, dtype=np.float64) @ p
        p = p / p[2]
    ui = int(round(float(p[0])))
    vi = int(round(float(p[1])))
    if ui < 0 or ui >= W or vi < 0 or vi >= H:
        return None
    X_c = pts[vi, ui]
    if not np.all(np.isfinite(X_c)) or X_c[2] <= 1e-5:
        return None
    return np.asarray(Q_c2w, dtype=np.float64) @ X_c + np.asarray(C_w, dtype=np.float64)


def fuse_dual_poses(
    Q_vggt: Sequence[np.ndarray],
    C_vggt: Sequence[np.ndarray],
    Q_pi3: Sequence[np.ndarray],
    C_pi3: Sequence[np.ndarray],
    sim3_s: Optional[float],
    sim3_R: Optional[np.ndarray],
    sim3_t: Optional[np.ndarray],
    max_rot_deg: float = 150.0,
) -> Dict[str, Any]:
    """Align Pi3 poses into the VGGT gauge with a single scene-level Sim(3) and compute the SO(3) geodesic
    midpoint + Euclidean center midpoint. Falls back deterministically to VGGT if degenerate or near-pi.
    """
    M = len(Q_vggt)
    if sim3_s is None or sim3_R is None or sim3_t is None or len(Q_pi3) != M:
        return {
            "status": "FALLBACK_VGGT",
            "fused": False,
            "Q_list": [np.asarray(q, dtype=np.float64) for q in Q_vggt],
            "C_list": [np.asarray(c, dtype=np.float64) for c in C_vggt],
        }
    R_ba = np.asarray(sim3_R, dtype=np.float64)
    t_ba = np.asarray(sim3_t, dtype=np.float64)
    s_ba = float(sim3_s)
    Q_out, C_out = [], []
    for v in range(M):
        Qa = np.asarray(Q_vggt[v], dtype=np.float64)
        Ca = np.asarray(C_vggt[v], dtype=np.float64)
        Qb_al = R_ba @ np.asarray(Q_pi3[v], dtype=np.float64)
        Cb_al = s_ba * (R_ba @ np.asarray(C_pi3[v], dtype=np.float64)) + t_ba
        ang_deg = math.degrees(rotation_geodesic_rad(Qa, Qb_al))
        if not math.isfinite(ang_deg) or ang_deg >= max_rot_deg:
            return {
                "status": "FALLBACK_VGGT_NEAR_PI",
                "fused": False,
                "Q_list": [np.asarray(q, dtype=np.float64) for q in Q_vggt],
                "C_list": [np.asarray(c, dtype=np.float64) for c in C_vggt],
            }
        Q_out.append(rotation_geodesic_mean(Qa, Qb_al))
        C_out.append(0.5 * (Ca + Cb_al))
    return {"status": "OK", "fused": True, "Q_list": Q_out, "C_list": C_out}
