"""Acceptance tests for ATLAS-3D geometry, controls, and statistics."""

import copy
import math
import os
import tempfile
import unittest
import numpy as np

from atlas3d.geometry import (
    BoundKind,
    HeadingSource,
    build_right_handed_basis,
    decompose_camera_object_motion,
    evaluate_directional_relation,
    evaluate_distance_diff_with_margin,
    evaluate_metric_motion_predicate,
    fuse_multi_anchor_runs,
    pixel_to_world,
    ray_parallax_min_eig,
    strict_interval_sign,
    submodular_ray_selection,
    umeyama_sim3,
    world_to_pixel,
)
from atlas3d.manifest_and_placebo import (
    build_public_inference_input,
    match_donor_payload,
    render_bev_diagram,
    reusable_prefix_length,
    visual_prefix_cache_key,
)
from atlas3d.stats_protocol import (
    ResumableKeyedLogger,
    conservative_u95_iid,
    exact_mcnemar,
    fixed_quota_e_stop,
    paired_decision_summary,
)


class TestAtlas3DAcceptance(unittest.TestCase):
    def test_1_coord_roundtrip_preproc_and_scale(self):
        # R=I, t=-e1, z=2, K^-1 p = (0.5, 0, 1) gives X_w = (2, 0, 2).
        K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
        R = np.eye(3)
        t = np.array([-1.0, 0.0, 0.0])
        uv = (570.0, 240.0)  # K^-1 [570, 240, 1]^T = [0.5, 0, 1]^T
        Xw = pixel_to_world(uv, z_depth=2.0, K_proc=K, R_cw=R, t_cw=t)
        np.testing.assert_allclose(Xw, np.array([2.0, 0.0, 2.0]), atol=1e-12)
        u2, v2, z2 = world_to_pixel(Xw, K_proc=K, R_cw=R, t_cw=t)
        self.assertLess(math.hypot(u2 - uv[0], v2 - uv[1]), 1e-9)
        self.assertAlmostEqual(z2, 2.0, places=12)

        # Repeat through crop + scale + padding affine A_preproc
        A = np.array([[0.5, 0.0, 16.0], [0.0, 0.5, 24.0], [0.0, 0.0, 1.0]])
        uv_orig = (1108.0, 432.0)  # A @ [1108, 432, 1] = [570, 240, 1]
        Xw_aff = pixel_to_world(uv_orig, z_depth=2.0, K_proc=K, R_cw=R, t_cw=t, A_preproc=A)
        np.testing.assert_allclose(Xw_aff, np.array([2.0, 0.0, 2.0]), atol=1e-12)
        u3, v3, _ = world_to_pixel(Xw_aff, K_proc=K, R_cw=R, t_cw=t, A_preproc=A)
        self.assertLess(math.hypot(u3 - uv_orig[0], v3 - uv_orig[1]), 1e-9)

        # Scale & rotation invariance of normalized directional predicate
        theta = 0.7
        Rz = np.array([[math.cos(theta), -math.sin(theta), 0], [math.sin(theta), math.cos(theta), 0], [0, 0, 1]])
        o, x, h, up = np.zeros(3), np.array([1.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])
        r1 = evaluate_directional_relation(o, x, h, up, HeadingSource.CAMERA_AXIS)
        r2 = evaluate_directional_relation(3.7 * (Rz @ o), 3.7 * (Rz @ x), Rz @ h, Rz @ up, HeadingSource.CAMERA_AXIS)
        self.assertEqual(r1["relation"], r2["relation"])
        self.assertAlmostEqual(r1["azimuth_deg"], r2["azimuth_deg"], places=9)

        # With u=0.3 e1 and v=-0.1 e1, ||s*u + v|| - ||s*u|| is +0.04 at s=0.10
        # and -0.02 at s=0.20. Without a scale interval, the sign is unidentifiable.
        res_unid = evaluate_metric_motion_predicate([0.3, 0, 0], [0, 0, 0], [-0.1, 0, 0], scale_interval=None)
        self.assertEqual(res_unid["status"], "UNIDENTIFIABLE_METRIC_SCALE")
        r_s1 = evaluate_metric_motion_predicate([0.3, 0, 0], [0, 0, 0], [-0.1, 0, 0], scale_interval=(0.10, 0.10))
        r_s2 = evaluate_metric_motion_predicate([0.3, 0, 0], [0, 0, 0], [-0.1, 0, 0], scale_interval=(0.20, 0.20))
        self.assertGreater(r_s1["diff_lo"], 0.0)
        self.assertLess(r_s2["diff_hi"], 0.0)
        r_amb = evaluate_metric_motion_predicate([0.3, 0, 0], [0, 0, 0], [-0.1, 0, 0], scale_interval=(0.10, 0.20))
        self.assertEqual(r_amb["status"], "SCALE_INTERVAL_AMBIGUOUS")

    def test_2_heading_handedness_and_strict_boundary(self):
        # Symmetric case with anchor at 0, up=e2, and target=e1+e3.
        o, up, x = [0, 0, 0], [0, 1, 0], [1, 0, 1]
        r_miss = evaluate_directional_relation(o, x, None, up, HeadingSource.MISSING)
        self.assertEqual(r_miss["status"], "MISSING_HEADING")

        r_pos = evaluate_directional_relation(o, x, [0, 0, 1], up, HeadingSource.DIRECTED_PART_ENDPOINTS)
        r_neg = evaluate_directional_relation(o, x, [0, 0, -1], up, HeadingSource.DIRECTED_PART_ENDPOINTS)
        self.assertEqual(r_pos["relation"], "FRONT-LEFT")
        self.assertEqual(r_neg["relation"], "BACK-RIGHT")
        self.assertAlmostEqual(r_pos["det"], 1.0, places=9)
        self.assertAlmostEqual(r_neg["det"], 1.0, places=9)

        # Projected heading zero => HEADING_DEGENERATE
        r_deg = build_right_handed_basis([0, 5.0, 0], up, HeadingSource.CAMERA_AXIS)
        self.assertEqual(r_deg["status"], "HEADING_DEGENERATE")

        # The interval [0, 2] touches zero, so the sign is uncertain.
        self.assertEqual(strict_interval_sign(0.0, 2.0), "UNCERTAIN")
        self.assertEqual(strict_interval_sign(1e-6, 2.0), "STRICT_POS")

    def test_3_alignment_degeneracy_and_shared_bias(self):
        # Three collinear points yield ALIGN_DEGENERATE.
        col = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float64)
        self.assertEqual(umeyama_sim3(col, col * 2.0)["status"], "ALIGN_DEGENERATE")

        # >=4 non-coplanar points recover (s, R, t) to < 1e-9
        X = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3], [1, 1, 1]], dtype=np.float64)
        s_gt = 2.35
        ang = 0.6
        R_gt = np.array([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0], [0, 0, 1]])
        t_gt = np.array([1.2, -0.7, 3.4])
        Y = s_gt * (X @ R_gt.T) + t_gt
        res = umeyama_sim3(X, Y)
        self.assertEqual(res["status"], "OK")
        self.assertLess(abs(res["s"] - s_gt), 1e-9)
        self.assertLess(float(np.max(np.abs(res["R"] - R_gt))), 1e-9)
        self.assertLess(float(np.max(np.abs(res["t"] - t_gt))), 1e-9)

        # A shared bias yields zero spread and retains the EMPIRICAL_AGREEMENT label.
        biased = X + np.array([5.0, 0.0, 0.0])
        fused = fuse_multi_anchor_runs([0, 1], [biased, biased], n_views=2, has_ground_truth_bound=False)
        self.assertAlmostEqual(fused["max_spread"], 0.0, places=12)
        self.assertEqual(fused["bound_kind"], BoundKind.EMPIRICAL_AGREEMENT.value)
        with self.assertRaises(ValueError):
            fuse_multi_anchor_runs([0, 1, 2], [X, X, X], n_views=2)

    def test_4_hausdorff_2eps_and_motion_decomposition(self):
        # With A=0, B=-2, and C=2, shifting A by eps_a changes d(A,B) - d(A,C) by 2*eps_a.
        A = np.array([[0.0, 0.0, 0.0]])
        B = np.array([[-2.0, 0.0, 0.0]])
        C = np.array([[2.0, 0.0, 0.0]])
        res = evaluate_distance_diff_with_margin(A, B, C, eps_a=0.5, eps_b=0.0, eps_c=0.0, full_surface_observed=True)
        self.assertAlmostEqual(res["band"], 1.0, places=12)  # 2 * eps_a = 1.0
        # Verify moving A by +0.5 indeed changes diff by 2*0.5 = 1.0
        A_shift = np.array([[0.5, 0.0, 0.0]])
        res_s = evaluate_distance_diff_with_margin(A_shift, B, C, eps_a=0.0, eps_b=0.0, eps_c=0.0, full_surface_observed=True)
        self.assertAlmostEqual(res_s["diff"] - res["diff"], 1.0, places=12)

        # Visible-only surface cannot certify full-surface separation (hidden contact caveat)
        res_vis = evaluate_distance_diff_with_margin(A, B, C, eps_a=0.01, eps_b=0.01, eps_c=0.01, full_surface_observed=False)
        self.assertEqual(res_vis["status"], "VISIBLE_SURFACE_ONLY")
        self.assertIsNone(res_vis["a_closer_to_b_certified"])

        # Fixed world target, translating camera => camera coord changes, d_obj_world == 0
        mot = decompose_camera_object_motion(
            [1.0, 0.0, 4.0], [1.0, 0.0, 4.0],
            np.eye(3), np.array([0.0, 0.0, 0.0]),
            np.eye(3), np.array([-1.5, 0.0, 0.0]),
        )
        self.assertAlmostEqual(mot["d_obj_world"], 0.0, places=12)
        self.assertAlmostEqual(mot["d_cam_apparent"], 1.5, places=12)
        self.assertAlmostEqual(mot["d_ego_cam"], 1.5, places=12)

    def test_5_submodular_mandatory_and_ill_conditioned_parallax(self):
        # Check diminishing returns and the greedy approximation bound 1 - (1 - 1/k)^k.
        M = np.array([
            [1.0, 0.6, 0.0, 0.2],
            [0.4, 1.0, 0.5, 0.0],
            [0.0, 0.2, 0.9, 0.8],
            [0.5, 0.0, 0.3, 1.0],
        ])
        # Exhaustively verify submodularity F(A u {v}) - F(A) >= F(B u {v}) - F(B) for A subset B
        def F(S):
            return 0.0 if not S else float(np.sum(np.max(M[:, list(S)], axis=1)))
        for mask_a in range(16):
            A = {i for i in range(4) if mask_a & (1 << i)}
            for mask_b in range(16):
                B = {i for i in range(4) if mask_b & (1 << i)}
                if not A.issubset(B):
                    continue
                for v in range(4):
                    if v in B:
                        continue
                    self.assertGreaterEqual((F(A | {v}) - F(A)) + 1e-12, F(B | {v}) - F(B))

        g2 = submodular_ray_selection(M, budget_k=2)
        opt2 = max(F({i, j}) for i in range(4) for j in range(i + 1, 4))
        self.assertGreaterEqual(g2["objective"] + 1e-12, (1.0 - (1.0 - 0.5) ** 2) * opt2)

        # Two rays separated by 1e-6 rad across sector boundary => lambda_min < 1e-10
        r1 = np.array([0.0, 0.0, 1.0])
        r2 = np.array([math.sin(1e-6), 0.0, math.cos(1e-6)])
        self.assertLess(ray_parallax_min_eig(np.vstack([r1, r2])), 1e-10)

        # Passthrough when M=1 or required frames fill budget
        self.assertTrue(submodular_ray_selection(M[:, :1], budget_k=2)["passthrough"])
        pt = submodular_ray_selection(M, budget_k=2, required_views=[2, 0])
        self.assertTrue(pt["passthrough"])
        self.assertEqual(pt["selected_views"], [2, 0])

    def test_6_input_placebo_and_prefix_cache_contract(self):
        # Mutating gold, explanation, and gt_box preserves inference inputs and donor choice.
        item_a = {
            "scene_id": "s1", "question_id": "q1", "frame_hashes": ["h1", "h2"],
            "question": "Where is B relative to camera 1?", "options": ["Left", "Right", "Front", "Back"],
            "gold_idx": 0, "explanation": "orig", "gt_box": [1, 2, 3, 4],
            "primitive_type": "CAM_OBJ", "n_frames": 2, "n_entities": 2,
        }
        item_b = copy.deepcopy(item_a)
        item_b["gold_idx"] = 3
        item_b["explanation"] = "mutated_completely"
        item_b["gt_box"] = [99, 99, 199, 199]

        in_a = build_public_inference_input(item_a, seed=20261125)
        in_b = build_public_inference_input(item_b, seed=20261125)
        self.assertEqual(in_a, in_b)

        donors = [
            {"scene_id": "d1", "question_id": "dq1", "primitive_type": "CAM_OBJ", "n_frames": 2, "n_entities": 2,
             "missing_template": "NONE", "canvas_size": [336, 336], "payload": {"slot": "FRONT-LEFT"}},
            {"scene_id": "d2", "question_id": "dq2", "primitive_type": "CAM_OBJ", "n_frames": 2, "n_entities": 2,
             "missing_template": "NONE", "canvas_size": [336, 336], "payload": {"slot": "BACK-RIGHT"}},
        ]
        da = match_donor_payload(in_a, donors, seed=20261125)
        db = match_donor_payload(in_b, donors, seed=20261125)
        self.assertEqual(da, db)
        self.assertEqual(da["status"], "OK")

        # No eligible donor => explicit reason code
        no_d = match_donor_payload({**in_a, "primitive_type": "RARE_TYPE"}, donors, seed=20261125)
        self.assertEqual(no_d["status"], "NO_ELIGIBLE_DONOR")

        # Changing first visual token changes cache key and reduces reusable prefix to 0
        k1, _ = visual_prefix_cache_key(["v0", "v1", "v2"], "prompt")
        k2, _ = visual_prefix_cache_key(["v0_mod", "v1", "v2"], "prompt")
        self.assertNotEqual(k1, k2)
        self.assertEqual(reusable_prefix_length(["v0", "v1", "v2"], ["v0_mod", "v1", "v2"]), 0)
        self.assertEqual(reusable_prefix_length(["v0", "v1", "v2"], ["v0", "v1", "v2_mod"]), 2)

        # BEV diagram renders at exact 336x336
        im = render_bev_diagram([(0.0, 0.0, 0.0, "C1"), (1.0, 2.0, 0.5, "C2")], [(0.5, 3.0, "Obj")])
        self.assertEqual(im.size, (336, 336))

    def test_7_exact_stats_anchors_resume_and_censor(self):
        # Exact expected values for the paired statistics.
        mc240 = exact_mcnemar(7, 5)
        self.assertAlmostEqual(mc240["p_one_sided_gt"], 0.38720703125, places=10)
        self.assertAlmostEqual(conservative_u95_iid(240, 7, 5), 0.0597141349, places=7)

        self.assertAlmostEqual(conservative_u95_iid(300, 22, 22), 0.0592385663, places=7)
        self.assertAlmostEqual(fixed_quota_e_stop(300, 22, 22), 28.59618, places=3)
        self.assertEqual(exact_mcnemar(0, 0)["p_one_sided_gt"], 1.0)

        # Budget censored verdict
        vc = paired_decision_summary(300, 10, 5, budget_censored=True)
        self.assertEqual(vc["verdict"], "BUDGET_CENSORED")

        # Resumable keyed logger: interrupt at item 137, resume => no duplicate arms, exact count 200
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "log.jsonl")
            lg1 = ResumableKeyedLogger(p)
            for i in range(137):
                self.assertTrue(lg1.record({"scene_id": f"s{i}", "question_id": f"q{i}", "arm": "ATLAS", "ok": 1}))
            # Simulate crash & reload
            lg2 = ResumableKeyedLogger(p)
            for i in range(200):
                if not lg2.has(f"s{i}", f"q{i}", "ATLAS"):
                    self.assertTrue(lg2.record({"scene_id": f"s{i}", "question_id": f"q{i}", "arm": "ATLAS", "ok": 1}))
                else:
                    self.assertFalse(lg2.record({"scene_id": f"s{i}", "question_id": f"q{i}", "arm": "ATLAS", "ok": 1}))
            with open(p, "r", encoding="utf-8") as f:
                lines = [l for l in f if l.strip()]
            self.assertEqual(len(lines), 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
