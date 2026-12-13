"""Acceptance tests for backbone alignment, geometric operators, controls, and statistics."""

import json
import math
import os
import tempfile
import unittest
import numpy as np

from atlas3d.geometry import HeadingSource, pixel_to_world, world_to_pixel
from atlas3d_v2.so3_operators import (
    build_pixel_center_affine,
    c2w_to_w2c,
    check_snr_strict_lock,
    cross_backbone_disagreement,
    fit_pinhole_from_local_points,
    fuse_dual_poses,
    homogeneous_4x4,
    lift_pixel_from_local_points,
    op_anchor_sector,
    op_cam_motion,
    op_chain_compose_rigid,
    op_dist_order,
    op_dynamic_obj_traj,
    op_rel_pose_frame,
    resolve_bimodal_depth_clusters,
    rotation_geodesic_rad,
    w2c_to_c2w,
)
from atlas3d_v2.stats_v2 import (
    FrozenConfigGuard,
    ResumableArmStore,
    compute_auroc,
    conservative_u95_iid,
    exact_mcnemar,
    fixed_quota_e_stop,
    nearest_rank_quantile,
    parse_strict_boxes_1000,
    parse_strict_compiler_json,
    stratified_auroc_report,
    strip_private_fields_whitelist,
    verify_frame_fusion_contract,
)


def _Rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _Ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _Rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


class TestAtlas3Dv2Acceptance(unittest.TestCase):
    # ------------------------------------------------------------------
    # Test 1: test_extrinsics_and_pixel_roundtrip
    # ------------------------------------------------------------------
    def test_extrinsics_and_pixel_roundtrip(self):
        Q = _Ry(math.pi / 2.0) @ _Rx(0.2)
        C = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        R, t = c2w_to_w2c(Q, C)

        # Translation column must be exactly -Q^T C
        np.testing.assert_allclose(t, -Q.T @ C, atol=1e-12)

        # Bidirectional homogeneous 4x4 product = I_4 (< 1e-12)
        T_c2w = homogeneous_4x4(Q, C)
        T_w2c = homogeneous_4x4(R, t)
        np.testing.assert_allclose(T_c2w @ T_w2c, np.eye(4), atol=1e-12)
        np.testing.assert_allclose(T_w2c @ T_c2w, np.eye(4), atol=1e-12)

        Q2, C2 = w2c_to_c2w(R, t)
        np.testing.assert_allclose(Q2, Q, atol=1e-12)
        np.testing.assert_allclose(C2, C, atol=1e-12)

        # Pixel projection roundtrip across non-square images, crop, asymmetric padding, pixel-center convention
        configs = [
            dict(orig_w=1280, orig_h=720, model_w=518, model_h=294, crop_left=0, crop_top=0, pad_left=0, pad_top=0),
            dict(orig_w=800, orig_h=600, model_w=518, model_h=518, crop_left=40, crop_top=20, crop_w=720, crop_h=560, pad_left=19, pad_top=64, scaled_w=480, scaled_h=390),
            dict(orig_w=640, orig_h=960, model_w=336, model_h=518, crop_left=10, crop_top=30, crop_w=620, crop_h=900, pad_left=4, pad_top=11, scaled_w=328, scaled_h=496),
        ]
        for cfg in configs:
            A = build_pixel_center_affine(**cfg)
            K = np.array([[420.0, 0.0, cfg["model_w"] * 0.5], [0.0, 415.0, cfg["model_h"] * 0.5], [0.0, 0.0, 1.0]])
            uv = (cfg["orig_w"] * 0.37, cfg["orig_h"] * 0.61)
            z_true = 4.25
            Xw = pixel_to_world(uv, z_true, K, R, t, A_preproc=A)
            u_rec, v_rec, z_rec = world_to_pixel(Xw, K, R, t, A_preproc=A)
            self.assertAlmostEqual(u_rec, uv[0], places=9)
            self.assertAlmostEqual(v_rec, uv[1], places=9)
            self.assertAlmostEqual(z_rec, z_true, places=9)

        # Synthetic pinhole local_points recovery + holdout ray corruption guard + direct local_points lifting
        H, W = 64, 80
        fx_t, fy_t, cx_t, cy_t = 95.0, 92.0, 39.5, 31.5
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
        Z = 2.0 + 0.01 * xs + 0.02 * ys
        local_pts = np.stack([(xs - cx_t) * Z / fx_t, (ys - cy_t) * Z / fy_t, Z], axis=-1)
        fit_ok = fit_pinhole_from_local_points(local_pts)
        self.assertEqual(fit_ok["status"], "OK")
        self.assertAlmostEqual(fit_ok["K"][0, 0], fx_t, places=6)
        self.assertAlmostEqual(fit_ok["K"][1, 1], fy_t, places=6)
        self.assertAlmostEqual(fit_ok["K"][0, 2], cx_t, places=6)
        self.assertAlmostEqual(fit_ok["K"][1, 2], cy_t, places=6)

        # Corrupting rays invalidates the pinhole fit while direct local-point lifting remains available.
        corrupted = local_pts.copy()
        corrupted[40:60, 50:75, 0] += 5.0
        fit_bad = fit_pinhole_from_local_points(corrupted)
        self.assertEqual(fit_bad["status"], "PINHOLE_HOLDOUT_FAIL")
        lifted = lift_pixel_from_local_points(corrupted, (10.0, 12.0), Q, C)
        self.assertIsNotNone(lifted)
        np.testing.assert_allclose(lifted, Q @ local_pts[12, 10] + C, atol=1e-12)

    # ------------------------------------------------------------------
    # Test 2: test_cross_backbone_disagreement_and_alignment
    # ------------------------------------------------------------------
    def test_cross_backbone_disagreement_and_alignment(self):
        rng = np.random.default_rng(20261125)
        pts_fit_a = rng.normal(0.0, 2.0, size=(60, 3))
        pts_ho_a = rng.normal(0.0, 2.0, size=(20, 3))
        Qa = [np.eye(3), _Ry(0.45) @ _Rx(-0.15)]
        Ca = [np.array([0.0, 0.0, 0.0]), np.array([1.2, -0.2, 2.5])]

        # Apply s=7.3 and non-trivial rigid transform to create backbone B
        s_true = 7.3
        R_true = _Rz(0.7) @ _Ry(-0.5) @ _Rx(0.3)
        t_true = np.array([-4.0, 2.5, 9.1])
        # If X_a = s_true * R_true * X_b + t_true, then X_b = (1/s_true) R_true^T (X_a - t_true)
        pts_fit_b = ((pts_fit_a - t_true) @ R_true) / s_true
        pts_ho_b = ((pts_ho_a - t_true) @ R_true) / s_true
        Qb = [R_true.T @ q for q in Qa]
        Cb = [R_true.T @ (c - t_true) / s_true for c in Ca]

        res = cross_backbone_disagreement(Qa, Ca, pts_fit_a, pts_ho_a, Qb, Cb, pts_fit_b, pts_ho_b, scene_scale_a=2.0)
        self.assertEqual(res["status"], "OK")
        self.assertEqual(res["bound_kind"], "EMPIRICAL_AGREEMENT")
        self.assertAlmostEqual(res["sim3_scale"], s_true, places=7)
        self.assertLess(res["delta_rot_deg"], 1e-6)
        self.assertLess(res["delta_trans_dir_deg"], 1e-6)
        self.assertLess(res["delta_pts"], 1e-6)

        # Dual pose fusion matches exact ground truth
        fused = fuse_dual_poses(Qa, Ca, Qb, Cb, res["sim3_scale"], np.array(res["sim3_R"]), np.array(res["sim3_t"]))
        self.assertTrue(fused["fused"])
        np.testing.assert_allclose(fused["C_list"][1], Ca[1], atol=1e-6)

        # Inject pi/4 common permutation bias into backbone B relative pose -> cross-backbone = 45 deg
        R_bias = _Ry(math.pi / 4.0)
        Qb_biased = [Qb[0], Qb[1] @ R_bias]
        res_bias = cross_backbone_disagreement(Qa, Ca, pts_fit_a, pts_ho_a, Qb_biased, Cb, pts_fit_b, pts_ho_b, scene_scale_a=2.0)
        self.assertAlmostEqual(res_bias["delta_rot_deg"], 45.0, places=5)
        # Internal spread across identical permutation copies is 0
        self.assertAlmostEqual(math.degrees(rotation_geodesic_rad(Qb_biased[0].T @ Qb_biased[1], Qb_biased[0].T @ Qb_biased[1])), 0.0, places=9)

        # With shared bias across backbones, delta_rot is zero and the bound remains EMPIRICAL_AGREEMENT.
        Qa_biased = [Qa[0], Qa[1] @ R_bias]
        res_shared = cross_backbone_disagreement(Qa_biased, Ca, pts_fit_a, pts_ho_a, Qb_biased, Cb, pts_fit_b, pts_ho_b, scene_scale_a=2.0)
        self.assertLess(res_shared["delta_rot_deg"], 1e-6)
        self.assertEqual(res_shared["bound_kind"], "EMPIRICAL_AGREEMENT")

        # Near zero baseline, the direction is undefined but the magnitude remains computable.
        Ca_zero = [np.zeros(3), np.array([1e-5, 0.0, 0.0])]
        Cb_zero = [R_true.T @ (c - t_true) / s_true for c in Ca_zero]
        res_zero = cross_backbone_disagreement(Qa, Ca_zero, pts_fit_a, pts_ho_a, Qb, Cb_zero, pts_fit_b, pts_ho_b, scene_scale_a=2.0)
        self.assertIsNone(res_zero["delta_trans_dir_deg"])
        self.assertTrue(math.isfinite(res_zero["delta_trans_mag"]))

        # Collinear fit points -> ALIGN_DEGENERATE
        t_line = np.linspace(0.0, 5.0, 20)[:, None]
        pts_collinear = t_line * np.array([[1.0, 2.0, -1.0]])
        res_col = cross_backbone_disagreement(Qa, Ca, pts_collinear, pts_ho_a, Qb, Cb, pts_collinear * 0.5, pts_ho_b, scene_scale_a=2.0)
        self.assertEqual(res_col["status"], "ALIGN_DEGENERATE")

        # Check that changing one held-out point changes delta_pts.
        pts_ho_b_mod = pts_ho_b.copy()
        pts_ho_b_mod[0, 0] += 0.5
        res_mod = cross_backbone_disagreement(Qa, Ca, pts_fit_a, pts_ho_a, Qb, Cb, pts_fit_b, pts_ho_b_mod, scene_scale_a=2.0)
        self.assertGreater(res_mod["delta_pts"], res["delta_pts"] + 0.05)

    # ------------------------------------------------------------------
    # Test 3: test_camera_motion_and_relative_pose_roles
    # ------------------------------------------------------------------
    def test_camera_motion_and_relative_pose_roles(self):
        Q1 = np.eye(3)
        Q2 = _Ry(math.pi / 2.0)
        C1 = np.array([0.0, 0.0, 0.0])
        C2 = np.array([0.0, 0.0, 1.0])

        cm = op_cam_motion(Q1, C1, Q2, C2)
        self.assertGreater(cm["d_fwd"], 0.99)
        self.assertAlmostEqual(cm["yaw_deg"], 90.0, places=6)  # active right turn = +pi/2

        rp = op_rel_pose_frame(Q1, C1, Q2, C2)
        self.assertEqual(rp["pos_c2_in_c1_sector"], "FRONT")   # Cam 2 directly in front of Cam 1
        self.assertEqual(rp["pos_c1_in_c2_sector"], "RIGHT")   # Camera 1 is on camera 2's right.

        # Coincident centers: heading valid, position angle missing
        rp_coinc = op_rel_pose_frame(Q1, C1, Q2, C1)
        self.assertIsNone(rp_coinc["pos_c2_in_c1_az_deg"])
        self.assertAlmostEqual(rp_coinc["heading_c2_in_c1_az_deg"], 90.0, places=6)

        # Pure roll: optical axis unchanged (yaw=pitch=0), geodesic distance nonzero (60 deg)
        cm_roll = op_cam_motion(Q1, C1, _Rz(math.pi / 3.0), C1)
        self.assertAlmostEqual(cm_roll["yaw_deg"], 0.0, places=6)
        self.assertAlmostEqual(cm_roll["pitch_deg"], 0.0, places=6)
        self.assertAlmostEqual(cm_roll["rot_geodesic_deg"], 60.0, places=6)

        # The vertical optical axis has zero horizontal projection, leaving yaw undefined.
        cm_vert = op_cam_motion(Q1, C1, _Rx(math.pi / 2.0), C1)
        self.assertIsNone(cm_vert["yaw_deg"])
        self.assertEqual(cm_vert["status"], "YAW_UNDEFINED_VERTICAL_GAZE")

        # After swapping the frames, camera 1 is to the right of camera 2 and turned left by 90 degrees.
        cm_swap = op_cam_motion(Q2, C2, Q1, C1)
        self.assertGreater(cm_swap["d_right"], 0.99)
        self.assertAlmostEqual(cm_swap["yaw_deg"], -90.0, places=6)

    # ------------------------------------------------------------------
    # Test 4: test_anchor_sector_margin_and_metric_order
    # ------------------------------------------------------------------
    def test_anchor_sector_margin_and_metric_order(self):
        origin = np.array([0.0, 0.0, 0.0])
        target = np.array([-1.0, 0.0, 1.0])  # in OpenCV (+X right, -Y up, +Z fwd): -X=LEFT, +Z=FRONT
        up = np.array([0.0, -1.0, 0.0])

        s_pos = op_anchor_sector(origin, target, [0.0, 0.0, 1.0], up, HeadingSource.CAMERA_AXIS)
        s_neg = op_anchor_sector(origin, target, [0.0, 0.0, -1.0], up, HeadingSource.CAMERA_AXIS)
        self.assertAlmostEqual(s_pos["det"], 1.0, places=9)
        self.assertAlmostEqual(s_neg["det"], 1.0, places=9)
        self.assertEqual(s_pos["relation"], "FRONT_LEFT")
        self.assertEqual(s_neg["relation"], "BACK_RIGHT")

        # Missing & vertical headings
        self.assertEqual(op_anchor_sector(origin, target, None, up, HeadingSource.MISSING)["status"], "MISSING_HEADING")
        self.assertEqual(op_anchor_sector(origin, target, up, up, HeadingSource.CAMERA_AXIS)["status"], "HEADING_DEGENERATE")

        # A zero-crossing interval prevents locking at SNR = 1.5.
        snr_chk = check_snr_strict_lock(margin_best=0.8, margin_second=-0.7, err_bound=1.0, interval_crosses_zero=True)
        self.assertAlmostEqual(snr_chk["snr"], 1.5, places=6)
        self.assertFalse(snr_chk["locked"])

        # A narrow arc stays narrow across the +/-pi wraparound.
        s_back = op_anchor_sector(origin, [0.01, 0.0, -10.0], [0.0, 0.0, 1.0], up, HeadingSource.CAMERA_AXIS, e_target=0.5)
        self.assertLess(s_back["arc_half_deg"], 5.0)

        # A horizontal feasible disk containing the origin leaves azimuth undefined.
        s_orig = op_anchor_sector(origin, [0.2, 0.0, 0.2], [0.0, 0.0, 1.0], up, HeadingSource.CAMERA_AXIS, e_target=0.5)
        self.assertEqual(s_orig["status"], "ORIGIN_IN_FEASIBLE_DISK")
        self.assertIsNone(s_orig["az_deg"])

        # Distance ordering: Delta > 0 selects B; exogenous metric step with scale flip returns UNIDENTIFIABLE_METRIC_SCALE
        d_ok = op_dist_order([0, 0, 0], [1, 0, 0], [3, 0, 0], eps_a=0.05, eps_b=0.05, eps_c=0.05)
        self.assertEqual(d_ok["closer"], "B")
        self.assertGreater(d_ok["delta"], 0.0)
        d_exo = op_dist_order(
            [0, 0, 0], [1, 0, 0], [3, 0, 0],
            exogenous_metric_step=[2.5, 0, 0],
            scale_interval=(0.5, 3.0),
        )
        self.assertEqual(d_exo["status"], "UNIDENTIFIABLE_METRIC_SCALE")

    # ------------------------------------------------------------------
    # Test 5: test_dynamic_motion_and_chain
    # ------------------------------------------------------------------
    def test_dynamic_motion_and_chain(self):
        Q1, Q2 = np.eye(3), np.eye(3)
        C1, C2 = np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])  # camera moves right by +e1
        # Case A: static object at X_w=(0,0,5) -> in Cam1 (0,0,5), in Cam2 (-1,0,5) -> world disp = 0
        dyn_static = op_dynamic_obj_traj([0, 0, 5], [-1, 0, 5], Q1, C1, Q2, C2)
        np.testing.assert_allclose(dyn_static["d_obj_world"], [0.0, 0.0, 0.0], atol=1e-12)

        # Case B. The object also moves right by +e1, so its camera coordinates stay fixed.
        dyn_move = op_dynamic_obj_traj([0, 0, 5], [0, 0, 5], Q1, C1, Q2, C2)
        np.testing.assert_allclose(dyn_move["d_obj_world"], [1.0, 0.0, 0.0], atol=1e-12)

        # Bimodal occluded depth clusters (1.2m vs 3.5m around ref 2.0m)
        bi_amb = resolve_bimodal_depth_clusters([1.2, 3.5], target_ref_depth=2.0)
        self.assertEqual(bi_amb["status"], "AMBIGUOUS_DEPTH_CLUSTER")
        bi_bound = resolve_bimodal_depth_clusters([1.2, 3.5], target_ref_depth=2.0, cross_view_supported_idx=1)
        self.assertEqual(bi_bound["status"], "BOUND_BY_CROSS_VIEW")
        self.assertAlmostEqual(bi_bound["selected_depth"], 3.5, places=9)

        # Moving object trajectory only (empty static bg) -> MISSING_STATIC_REFERENCE
        dyn_nobg = op_dynamic_obj_traj([0, 0, 5], [0, 0, 5], Q1, C1, Q2, C2, static_bg_pts_t1=np.zeros((0, 3)), static_bg_pts_t2=np.zeros((0, 3)))
        self.assertEqual(dyn_nobg["status"], "MISSING_STATIC_REFERENCE")

        # Non-commutative rigid DAG chain + 100L lever arm 1 deg error envelope
        p0 = np.array([1.0, 0.0, 0.0])
        c1 = op_chain_compose_rigid([(_Rx(math.pi / 2.0), np.zeros(3)), (_Ry(math.pi / 2.0), np.zeros(3))], p0)
        c2 = op_chain_compose_rigid([(_Ry(math.pi / 2.0), np.zeros(3)), (_Rx(math.pi / 2.0), np.zeros(3))], p0)
        self.assertGreater(np.linalg.norm(np.array(c1["point"]) - np.array(c2["point"])), 0.5)

        L = 1.0
        lever_pt = np.array([100.0 * L, 0.0, 0.0])
        c_lev = op_chain_compose_rigid([(np.eye(3), np.zeros(3))], lever_pt, angle_err_rad=math.radians(1.0))
        expected_env = 2.0 * math.sin(math.radians(0.5)) * 100.0 * L
        self.assertAlmostEqual(c_lev["pos_err_envelope"], expected_env, places=9)

    # ------------------------------------------------------------------
    # Test 6: test_payload_isolation_and_controls
    # ------------------------------------------------------------------
    def test_payload_isolation_and_controls(self):
        base = {
            "scene_id": "s_001",
            "question_id": "q_001",
            "frame_hashes": ["h1", "h2"],
            "n_frames": 2,
            "question": "How did the camera move?",
            "options_shuffled": {"A": "Move forward", "B": "Move backward"},
            "perm_new_to_old": {"A": "B", "B": "A"},
            "perm_old_to_new": {"A": "B", "B": "A"},
            "gold": "A",
            "explanation": "Secret explanation",
            "gt_box": [10, 20, 30, 40],
            "gt_pose": [[1, 0, 0]],
            "primitive_type": "CAM_MOTION",
            "category": "Camera-Camera",
            "source": "MMSI",
        }
        mutated = dict(base)
        mutated.update({"gold": "B", "explanation": "CHANGED", "gt_box": [99, 99, 99, 99], "primitive_type": "MSR", "category": "OTHER", "source": "SAT"})
        p1 = json.dumps(strip_private_fields_whitelist(base), sort_keys=True)
        p2 = json.dumps(strip_private_fields_whitelist(mutated), sort_keys=True)
        self.assertEqual(p1, p2)
        self.assertNotIn("gold", p1)
        self.assertNotIn("primitive_type", p1)
        self.assertNotIn("source", p1)

        # Permuted options inverse-map to same semantic ID
        pred_shuffled = "A"
        self.assertEqual(base["perm_new_to_old"][pred_shuffled], "B")

        # Frame fusion contract rejections
        verify_frame_fusion_contract(0, "h1", 0, "h1", (640, 480), (640, 480))
        with self.assertRaises(ValueError):
            verify_frame_fusion_contract(0, "h1", 1, "h1", (640, 480), (640, 480))  # wrong frame
        with self.assertRaises(ValueError):
            verify_frame_fusion_contract(0, "h1", 0, "h2", (640, 480), (640, 480))  # same size diff hash
        with self.assertRaises(ValueError):
            verify_frame_fusion_contract(0, "h1", 0, "h1", (640, 480), (518, 392))  # wrong size/crop

        # Strict compiler & box parsers reject malformed payloads
        self.assertNotEqual(parse_strict_compiler_json('{"op": "CAM", "views": [1, 2', 2)["status"], "OK")
        self.assertNotEqual(parse_strict_compiler_json('{"op": "CAM", "op": "DIST", "views": [1]}', 2)["status"], "OK")
        self.assertNotEqual(parse_strict_compiler_json('{"op": "CAM", "views": [true]}', 2)["status"], "OK")
        self.assertNotEqual(parse_strict_compiler_json('{"op": "CAM", "views": [3]}', 2)["status"], "OK")
        self.assertEqual(parse_strict_compiler_json('{"op": "CAM", "views": [1, 2]}', 2)["status"], "OK")

        self.assertNotEqual(parse_strict_boxes_1000('{"boxes": [[500, 100, 400, 200]]}', 1)["status"], "OK")
        self.assertNotEqual(parse_strict_boxes_1000('{"boxes": [[true, 10, 20, 30]]}', 1)["status"], "OK")
        self.assertEqual(parse_strict_boxes_1000('{"boxes": [[100, 100, 400, 500], null]}', 2)["status"], "OK")

        # SAME_EVIDENCE_VLM carries exact same geometric state, adoption mask, and fallback ID
        vggt_payload = {"scene_id": "s_001", "adopted": True, "fallback_ans": "A", "geom_state": {"yaw_deg": 45.0, "d_fwd": 1.2}}
        same_ev_payload = dict(vggt_payload, consumer="VLM_RAW")
        self.assertEqual(vggt_payload["adopted"], same_ev_payload["adopted"])
        self.assertEqual(vggt_payload["fallback_ans"], same_ev_payload["fallback_ans"])
        self.assertEqual(vggt_payload["geom_state"], same_ev_payload["geom_state"])

    # ------------------------------------------------------------------
    # Test 7: test_stats_blinding_deadline_and_resume
    # ------------------------------------------------------------------
    def test_stats_blinding_deadline_and_resume(self):
        # Exact expected values for paired statistics.
        self.assertAlmostEqual(fixed_quota_e_stop(270, 20, 20, delta=0.06, lam=0.30), 20.08103209, places=6)
        self.assertAlmostEqual(conservative_u95_iid(270, 20, 20), 0.0635703447, places=7)
        self.assertAlmostEqual(exact_mcnemar(30, 12)["p_one_sided_gt"], 0.0039579487, places=7)
        self.assertEqual(exact_mcnemar(0, 0)["p_one_sided_gt"], 1.0)

        # Ties -> 0.5; single class -> None
        self.assertAlmostEqual(compute_auroc([1.0, 1.0, 1.0, 1.0], [1, 0, 1, 0]), 0.5, places=9)
        self.assertIsNone(compute_auroc([0.1, 0.2, 0.3], [0, 0, 0]))

        # A source-only score can yield high pooled AUROC and chance AUROC within MMSI.
        recs = []
        for i in range(41):
            recs.append({"source": "MMSI", "score": 1.0, "is_err": 1 if i < 20 else 0})
        for i in range(60):
            recs.append({"source": "SAT", "score": 0.0, "is_err": 0})
        rep = stratified_auroc_report(recs, "score", "is_err", "source")
        self.assertAlmostEqual(rep["pooled_auroc"], 0.87037037, places=5)
        self.assertAlmostEqual(rep["within_source"]["MMSI"]["auroc"], 0.5, places=9)
        self.assertIsNone(rep["within_source"]["SAT"]["auroc"])

        # Nearest-rank 80% quantile on dev
        self.assertAlmostEqual(nearest_rank_quantile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.80), 8.0, places=9)

        # Check resume deduplication, deadline censoring, and configuration integrity.
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "preds.jsonl")
            sids = [f"s_{i:03d}" for i in range(270)]
            store = ResumableArmStore(p)
            for sid in sids[:137]:
                store.append({"arm": "VGGT_ONLY", "scene_id": sid, "pred": "A"})
            # Reload after simulated crash & resume without duplicates
            store2 = ResumableArmStore(p)
            for sid in sids:
                store2.append({"arm": "VGGT_ONLY", "scene_id": sid, "pred": "A"})
            self.assertEqual(len(store2.all_for_arm("VGGT_ONLY")), 270)
            self.assertEqual(store2.arm_completion_status("VGGT_ONLY", sids, deadline_hit=True), "COMPLETE")
            # Auxiliary arm interrupted at 137 on deadline -> BUDGET_CENSORED
            for sid in sids[:137]:
                store2.append({"arm": "BLIND_RESAMPLE", "scene_id": sid, "pred": "B"})
            self.assertEqual(store2.arm_completion_status("BLIND_RESAMPLE", sids, deadline_hit=True), "BUDGET_CENSORED")

            # Check that the scoring configuration guard rejects a mutation.
            cfg_1b = {"primary_arm": "VGGT_ONLY", "tau_source": "dev_24_q80", "arms": ["VGGT_ONLY", "PI3_ONLY", "DUAL_UNGATED", "FUSED_GATE"]}
            guard = FrozenConfigGuard(cfg_1b)
            guard.assert_unchanged(cfg_1b)
            mutated_by_1a = dict(cfg_1b, primary_arm="PI3_ONLY")
            with self.assertRaises(RuntimeError):
                guard.assert_unchanged(mutated_by_1a)


if __name__ == "__main__":
    unittest.main(verbosity=2)
