"""Unit tests for single-view 3DSRBench geometry, equivariance, scoring, and seals."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image

from atlas3d_v2.step1a_extract_backbones import preprocess_square_518
from atlas3d_v2.step3_3dsr_adapter import (
    cluster_sign_flip_exact_weighted,
    compile_3dsr_l1,
    compute_3dsr_circular_report,
    estimate_monocular_gravity_up,
    heading_code_to_world_vec,
    lift_single_view_box,
    solve_3dsr_question,
    strip_3dsr_public_whitelist,
)
from atlas3d_v2.step3_3dsr_pipeline import cmd_score


def _synthetic_tilted_room_geom(roll_deg: float = 0.0, pitch_deg: float = 0.0) -> tuple:
    H, W = 128, 128
    th_r = math.radians(roll_deg)
    th_p = math.radians(pitch_deg)
    Rz = np.array([[math.cos(th_r), -math.sin(th_r), 0.0], [math.sin(th_r), math.cos(th_r), 0.0], [0.0, 0.0, 1.0]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(th_p), -math.sin(th_p)], [0.0, math.sin(th_p), math.cos(th_p)]])
    R_tilt = Rz @ Rx
    true_up_in_cam = R_tilt.T @ np.array([0.0, -1.0, 0.0])

    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    fx, fy, cx, cy = 120.0, 120.0, 64.0, 64.0
    ray_cam = np.stack([(xs - cx) / fx, (ys - cy) / fy, np.ones_like(xs)], axis=-1)
    denom_floor = np.einsum("hwj,j->hw", ray_cam, true_up_in_cam)
    t_floor = np.where(denom_floor < -0.05, -1.5 / np.minimum(denom_floor, -0.05), 10.0)
    wall_n_cam = R_tilt.T @ np.array([0.0, 0.0, -1.0])
    denom_wall = np.einsum("hwj,j->hw", ray_cam, wall_n_cam)
    t_wall = np.where(denom_wall < -0.1, -5.0 / np.minimum(denom_wall, -0.1), 10.0)
    t_final = np.minimum(np.minimum(t_floor, t_wall), 8.0)
    local_pts = ray_cam * t_final[..., None]
    conf = np.ones((H, W), dtype=np.float64) * 0.9
    return local_pts, conf, np.eye(3), np.zeros(3), true_up_in_cam, R_tilt


class Test3DSRBenchAdapter(unittest.TestCase):
    def test_01_gravity_recovery_tilted_floor_ceiling_and_single_wall_rejection(self):
        # 1a. Tilted floor+wall recovery
        lp, cf, Q, C, true_up, _ = _synthetic_tilted_room_geom(roll_deg=32.0, pitch_deg=-18.0)
        res = estimate_monocular_gravity_up(lp, cf, Q, C)
        self.assertEqual(res["status"], "PLANE_CALIBRATED")
        ang_err_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(res["u_w"], true_up))))))
        self.assertLess(ang_err_deg, 2.5)

        # An isolated vertical wall cannot calibrate gravity at a 30-degree pitch.
        ys, xs = np.mgrid[0:128, 0:128].astype(np.float64)
        ray = np.stack([(xs - 63.5) / 120.0, (ys - 63.5) / 120.0, np.ones_like(xs)], axis=-1)
        wall_n = np.array([0.0, 0.5, -math.sqrt(3) / 2.0])  # pitched 30 deg
        wall_lp = ray * (-3.0 / np.minimum(ray @ wall_n, -0.1))[..., None]
        res_wall = estimate_monocular_gravity_up(wall_lp, np.ones((128, 128)), np.eye(3), np.zeros(3))
        self.assertTrue(res_wall["status"].startswith("FALLBACK_"), f"Isolated wall must fall back, got {res_wall}")

        # 1c. Unstructured noise falls back
        rng = np.random.default_rng(7)
        noise_lp = rng.normal(0.0, 2.0, size=(64, 64, 3))
        noise_lp[..., 2] = rng.uniform(1.0, 5.0, size=(64, 64))
        res_n = estimate_monocular_gravity_up(noise_lp, np.ones((64, 64)), np.eye(3), np.zeros(3))
        self.assertTrue(res_n["status"].startswith("FALLBACK_"))

    def test_02_compile_all_12_plus_published_forms_quote_aware_and_whitelist(self):
        cases = [
            ("height_higher", "Consider the real-world 3D locations of the objects. Which object has a lower location?", ["glove", "hat"], "ALTITUDE_CMP", "LOWER"),
            ("location_above_under", "Consider the real-world 3D locations of the objects. Is the lady in black sweater directly underneath the umbrella?", ["yes", "no"], "VERTICAL_ABOVE", "UNDERNEATH"),
            ("location_cam_far", "Consider the real-world 3D location of the objects. Which object is further away from the camera?", ["car", "bus"], "CAM_DIST", "FARTHER"),
            ("location_next_to_adj", "Consider the real-world 3D locations of the objects. Are the black and white dog and the bag next to each other or far away from each other?", ["next to each other", "far away from each other"], "NEXT_TO", "NEXT_TO"),
            ("multi_closer_comma", 'Consider the real-world 3D locations of the objects. Which is closer to the street sign that says "STOP, SLOW", the hydrant or the bench?', ["hydrant", "bench"], "OBJ_DIST", "CLOSER"),
            ("multi_facing_is", "Consider the real-world 3D locations and orientations of the objects. Is the woman facing towards the screen or the flower?", ["screen", "flower"], "MULTI_ORIENT_FACING", "FACING"),
            ("multi_parallel_typo", 'Consider the real-world 3D orientations of the objects. What is the relationship between the orientations of the red car and the street sign that says "Lakeside AV", parallel of perpendicular to each other?', ["parallel", "perpendicular"], "PAIR_PARALLEL_PERP", "PARALLEL_PERP"),
            ("multi_parallel_plural", "Consider the real-world 3D orientations of the objects. What is the relationship between the orientations of the couches, parallel of perpendicular to each other?", ["parallel", "perpendicular"], "PAIR_PARALLEL_PERP", "PARALLEL_PERP_PLURAL"),
            ("multi_same_dir", "Consider the real-world 3D orientations of the objects. Are the yellow sign and the brown menu board facing same or similar directions, or very different directions?", ["same or similar directions", "very different directions"], "PAIR_SAME_DIR", "SAME_DIR"),
            ("orient_viewpoint", "Consider the real-world 3D locations and orientations of the objects. Which side of the dog is facing the camera?", ["front", "left", "back", "right"], "ORIENT_TO_CAM", "SIDE_TO_CAM"),
            ("multi_view_towards_double_the", 'Consider the real-world 3D locations and orientations of the objects. Which side of the black SUV is facing the the "NORTH PARK" sign?', ["front", "left", "back", "right"], "ORIENT_TO_OBJ", "SIDE_TO_OBJ"),
            ("orient_fb_loc", "Consider the real-world 3D locations and orientations of the objects. If I stand at the location of the dog facing where it is facing, is the white board in front of me or behind me?", ["in front of", "behind"], "OBJ_CENTRIC_FB", "FB"),
            ("orient_lr_pub", "Consider the real-world 3D locations and orientations of the objects. If I stand at the location of the woman’s position facing where it is facing, is the bag on the left or right side of me?", ["on the left", "on the right"], "OBJ_CENTRIC_LR", "LR"),
        ]
        for tag, q, opts, exp_op, exp_pol in cases:
            raw = {"question_id": tag, "question": q, "options_shuffled": opts, "answer": "A", "category": "secret", "cluster_id": "secret_c"}
            pub = strip_3dsr_public_whitelist(raw)
            self.assertNotIn("answer", pub)
            self.assertNotIn("category", pub)
            self.assertNotIn("cluster_id", pub)
            prog = compile_3dsr_l1(pub)
            self.assertEqual(prog["op"], exp_op, f"Failed {tag}: {prog}")
            self.assertEqual(prog["polarity"], exp_pol, f"Failed pol {tag}: {prog}")
            if tag == "location_next_to_adj":
                self.assertEqual(prog["anchor"], "black and white dog")
                self.assertEqual(prog["target"], "bag")
        # Reject non-string option dict in whitelist
        with self.assertRaises(ValueError):
            strip_3dsr_public_whitelist({"question": "x", "options_shuffled": [{"gold_idx": 1}, "b"]})

    def test_03_world_frame_equivariance_and_exact_box_samples(self):
        im = Image.new("RGB", (518, 518))
        _, affs, _ = preprocess_square_518([im])
        lp = np.zeros((128, 128, 3), dtype=np.float64)
        lp[..., 2] = 4.0
        lp[40:60, 40:60] = np.array([0.4, -0.2, 3.0])
        cf = np.ones((128, 128))
        g1 = {"Q_c2w": np.eye(3)[None], "C_w": np.zeros((1, 3)), "A_preproc": np.stack(affs), "local_pts_128": lp[None], "conf_128": cf[None], "scene_scale": np.float64(2.0)}
        R = np.array([[math.cos(0.7), 0.0, math.sin(0.7)], [0.0, 1.0, 0.0], [-math.sin(0.7), 0.0, math.cos(0.7)]])
        g2 = {"Q_c2w": R[None], "C_w": np.zeros((1, 3)), "A_preproc": np.stack(affs), "local_pts_128": lp[None], "conf_128": cf[None], "scene_scale": np.float64(2.0)}
        box = [170.0, 170.0, 230.0, 230.0]
        r1 = lift_single_view_box(g1, box, np.array([0.0, -1.0, 0.0]))
        r2 = lift_single_view_box(g2, box, R @ np.array([0.0, -1.0, 0.0]))
        np.testing.assert_allclose(r2["p_med"], R @ r1["p_med"], atol=1e-6)
        # A box between grid samples yields NO_SAMPLES_IN_BOX.
        r_tiny = lift_single_view_box(g1, [1.0, 1.0, 2.0, 2.0], np.array([0.0, -1.0, 0.0]))
        self.assertEqual(r_tiny["status"], "NO_SAMPLES_IN_BOX")

    def test_04_off_axis_crop_heading_and_true_mirror_flipeval(self):
        im = Image.new("RGB", (640, 640))
        _, affs, _ = preprocess_square_518([im])
        ys, xs = np.mgrid[0:128, 0:128].astype(np.float64)
        ray = np.stack([(xs - 64.0) / 120.0, (ys - 64.0) / 120.0, np.ones_like(xs)], axis=-1)
        lp = ray * 3.0
        geom = {"Q_c2w": np.eye(3)[None], "C_w": np.zeros((1, 3)), "A_preproc": np.stack(affs), "local_pts_128": lp[None], "conf_128": np.ones((1, 128, 128)), "scene_scale": np.float64(2.0)}

        # TOWARD_CAMERA gives FRONT for an object at (4, 0, 2).
        lp_off = ray * 2.0
        lp_off[50:78, 95:122] = np.array([4.0, 0.0, 2.0])
        g_off = dict(geom, local_pts_128=lp_off[None])
        sc = 517.0 / 127.0
        p_vp = {"question_id": "vp_off", "question": "Which side of the sign is facing the camera?", "options_shuffled": ["front", "left", "back", "right"]}
        r_vp = solve_3dsr_question(p_vp, compile_3dsr_l1(p_vp), g_off, {"sign": [[96 * sc, 51 * sc, 120 * sc, 76 * sc]]}, {"sign": "TOWARD_CAMERA"}, allow_crop_heading=True, use_gravity_norm=False)
        self.assertTrue(r_vp["adopted"])
        self.assertEqual(r_vp["pred_idx"], 0, "Off-axis TOWARD_CAMERA object must face FRONT to camera")

        # Mirror point-map x coordinates and boxes, and swap IMAGE_LEFT with IMAGE_RIGHT.
        lp_mir = lp.copy()
        lp_mir[..., 0] = -lp_mir[:, ::-1, 0]
        lp_mir[..., 1] = lp[:, ::-1, 1]
        lp_mir[..., 2] = lp[:, ::-1, 2]
        geom_mir = dict(geom, local_pts_128=lp_mir[None])

        # A bag in front of the woman stays in front after mirroring both positions and heading.
        # With the woman facing the camera, mirroring moves the bag from her left to her right.
        pub_lr = {"question_id": "lr", "question": "If I stand at the woman's position facing where it is facing, is the bag on the left or right of me?", "options_shuffled": ["on the left", "on the right"]}
        prog_lr = compile_3dsr_l1(pub_lr)
        r_orig = solve_3dsr_question(pub_lr, prog_lr, geom, {"woman": [[290, 290, 350, 350]], "bag": [[530, 290, 590, 350]]}, {"woman": "TOWARD_CAMERA"}, allow_crop_heading=True, use_gravity_norm=False)
        r_mir = solve_3dsr_question(pub_lr, prog_lr, geom_mir, {"woman": [[290, 290, 350, 350]], "bag": [[50, 290, 110, 350]]}, {"woman": "TOWARD_CAMERA"}, allow_crop_heading=True, use_gravity_norm=False)
        self.assertEqual(r_orig["pred_idx"], 0)  # on the left
        self.assertEqual(r_mir["pred_idx"], 1)   # mirrored -> on the right

    def test_05_tilted_altitude_gravity_causality(self):
        lp2, cf2, Q2, C2, true_up2, R_tilt2 = _synthetic_tilted_room_geom(roll_deg=55.0, pitch_deg=0.0)
        im = Image.new("RGB", (518, 518))
        _, affs, _ = preprocess_square_518([im])
        pts_a_c = R_tilt2.T @ np.array([-1.5, -0.9, 4.0])
        pts_b_c = R_tilt2.T @ np.array([+1.5, -0.1, 4.0])
        geom = {"Q_c2w": Q2[None], "C_w": C2[None], "A_preproc": np.stack(affs), "local_pts_128": lp2[None], "conf_128": cf2[None], "scene_scale": np.float64(2.5)}
        geom["local_pts_128"][0, 40:55, 20:35, :] = pts_a_c
        geom["local_pts_128"][0, 40:55, 90:105, :] = pts_b_c
        pub = {"question_id": "tilt", "question": "Which object has a higher location?", "options_shuffled": ["lamp", "chair"]}
        bmap = {"lamp": [[85, 165, 138, 220]], "chair": [[370, 165, 425, 220]]}
        self.assertEqual(solve_3dsr_question(pub, compile_3dsr_l1(pub), geom, bmap, use_gravity_norm=True)["pred_idx"], 0)
        self.assertEqual(solve_3dsr_question(pub, compile_3dsr_l1(pub), geom, bmap, use_gravity_norm=False)["pred_idx"], 1)

    def test_06_circulareval_completeness_and_dp_cluster_sign_flip(self):
        # For cluster differences (10, -1, -1), the exact one-sided p-value is P(S >= 8) = 4/8.
        arm_c = {f"a{i}": 1 for i in range(10)}
        base_c = {f"a{i}": 0 for i in range(10)}
        cl = {f"a{i}": "C0" for i in range(10)}
        arm_c.update({"b0": 0, "c0": 0})
        base_c.update({"b0": 1, "c0": 1})
        cl.update({"b0": "C1", "c0": "C2"})
        dp_res = cluster_sign_flip_exact_weighted(arm_c, base_c, cl)
        self.assertAlmostEqual(dp_res["p_csf_1"], 0.5, places=6)

        # A CircularEval group with one of four rotations raises ValueError.
        gold_bad = {"q1": {"base_qid": "q1", "orig_qid": "q1", "cluster_id": "img1", "category": "orientation_viewpoint", "gold_idx": 0}}
        with self.assertRaises(ValueError):
            compute_3dsr_circular_report({"A": {"q1": 0}}, gold_bad, validate_group_completeness=True)

    def test_07_sealed_scoring_positive_and_tampered_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            man = os.path.join(td, "man.jsonl")
            gold = os.path.join(td, "gold.json")
            arms = os.path.join(td, "arms.jsonl")
            nat = os.path.join(td, "nat.jsonl")
            seal = os.path.join(td, "SEAL.sha256")
            out_r = os.path.join(td, "rep.json")
            with open(man, "w") as f:
                f.write('{"question_id":"q1","base_qid":"q1"}\n{"question_id":"q1-1","base_qid":"q1"}\n')
            with open(gold, "w") as f:
                json.dump({
                    "q1": {"base_qid": "q1", "orig_qid": "q1", "cluster_id": "c1", "is_flip": False, "category": "height_higher", "gold_idx": 0},
                    "q1-1": {"base_qid": "q1", "orig_qid": "q1", "cluster_id": "c1", "is_flip": False, "category": "height_higher", "gold_idx": 1},
                }, f)
            with open(arms, "w") as f:
                f.write('{"arm":"VGGT_QWEN_STRICT","question_id":"q1","pred_idx":0,"adopted":true}\n')
                f.write('{"arm":"VGGT_QWEN_STRICT","question_id":"q1-1","pred_idx":1,"adopted":true}\n')
            with open(nat, "w") as f:
                f.write('{"arm":"NATIVE_QWEN","question_id":"q1","pred_idx":0}\n')
                f.write('{"arm":"NATIVE_QWEN","question_id":"q1-1","pred_idx":0}\n')
            with open(seal, "w") as sf:
                for p in (arms, nat):
                    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
                    sf.write(f"{h}  {p}\n")

            ns = argparse.Namespace(
                manifest=man, gold_file=gold, cpu_arms=arms,
                native_qwen=[nat], native_gemma=[], same_ev_vggt_strict_qwen=[], same_ev_vggt_heading_qwen=[],
                same_ev_vggt_strict_gemma=[], same_ev_vggt_heading_gemma=[], out_report=out_r,
                seal_file=seal, required_sealed_files=[arms, nat], allow_unsealed_mock=False, max_scenes=0,
            )
            cmd_score(ns)
            with open(out_r) as rf:
                rep = json.load(rf)
            self.assertTrue(rep["sealed"])
            self.assertAlmostEqual(rep["arms"]["VGGT_QWEN_STRICT"]["circular_acc"], 1.0)
            self.assertAlmostEqual(rep["arms"]["NATIVE_QWEN"]["circular_acc"], 0.0)

            # Changing a sealed prediction file raises RuntimeError.
            with open(nat, "a") as f:
                f.write('{"arm":"NATIVE_QWEN","question_id":"q1","pred_idx":1}\n')
            with self.assertRaises(RuntimeError):
                cmd_score(ns)

    def test_08_end_to_end_mock_cli_pipeline(self):
        with tempfile.TemporaryDirectory() as td:
            img_dir = os.path.join(td, "images")
            os.makedirs(img_dir, exist_ok=True)
            Image.new("RGB", (640, 480), (120, 140, 160)).save(os.path.join(img_dir, "h1.jpg"))
            man = os.path.join(td, "man.jsonl")
            gold = os.path.join(td, "gold.json")
            rows = [
                {"question_id": "Q1", "base_qid": "Q1", "scene_id": "sr3d_h1", "n_frames": 1, "frame_hashes": ["h1"], "image_paths": ["images/h1.jpg"], "orig_wh": [[640, 480]], "question": "Which object has a higher location?", "options_shuffled": ["obj", "box"]},
                {"question_id": "Q1-1", "base_qid": "Q1", "scene_id": "sr3d_h1", "n_frames": 1, "frame_hashes": ["h1"], "image_paths": ["images/h1.jpg"], "orig_wh": [[640, 480]], "question": "Which object has a higher location?", "options_shuffled": ["box", "obj"]},
                {"question_id": "Q2", "base_qid": "Q2", "scene_id": "sr3d_h1", "n_frames": 1, "frame_hashes": ["h1"], "image_paths": ["images/h1.jpg"], "orig_wh": [[640, 480]], "question": "Which side of the obj is facing the camera?", "options_shuffled": ["front", "left", "back", "right"]},
                {"question_id": "Q2-1", "base_qid": "Q2", "scene_id": "sr3d_h1", "n_frames": 1, "frame_hashes": ["h1"], "image_paths": ["images/h1.jpg"], "orig_wh": [[640, 480]], "question": "Which side of the obj is facing the camera?", "options_shuffled": ["left", "back", "right", "front"]},
                {"question_id": "Q2-2", "base_qid": "Q2", "scene_id": "sr3d_h1", "n_frames": 1, "frame_hashes": ["h1"], "image_paths": ["images/h1.jpg"], "orig_wh": [[640, 480]], "question": "Which side of the obj is facing the camera?", "options_shuffled": ["back", "right", "front", "left"]},
                {"question_id": "Q2-3", "base_qid": "Q2", "scene_id": "sr3d_h1", "n_frames": 1, "frame_hashes": ["h1"], "image_paths": ["images/h1.jpg"], "orig_wh": [[640, 480]], "question": "Which side of the obj is facing the camera?", "options_shuffled": ["right", "front", "left", "back"]},
            ]
            with open(man, "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            gmap = {
                "Q1": {"base_qid": "Q1", "orig_qid": "Q1", "cluster_id": "C1", "is_flip": False, "category": "height_higher", "gold_idx": 0},
                "Q1-1": {"base_qid": "Q1", "orig_qid": "Q1", "cluster_id": "C1", "is_flip": False, "category": "height_higher", "gold_idx": 1},
                "Q2": {"base_qid": "Q2", "orig_qid": "Q2", "cluster_id": "C1", "is_flip": False, "category": "orientation_viewpoint", "gold_idx": 0},
                "Q2-1": {"base_qid": "Q2", "orig_qid": "Q2", "cluster_id": "C1", "is_flip": False, "category": "orientation_viewpoint", "gold_idx": 3},
                "Q2-2": {"base_qid": "Q2", "orig_qid": "Q2", "cluster_id": "C1", "is_flip": False, "category": "orientation_viewpoint", "gold_idx": 2},
                "Q2-3": {"base_qid": "Q2", "orig_qid": "Q2", "cluster_id": "C1", "is_flip": False, "category": "orientation_viewpoint", "gold_idx": 1},
            }
            with open(gold, "w") as f:
                json.dump(gmap, f)
            out = os.path.join(td, "out")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
            def run_sub(cmd):
                subprocess.run([sys.executable, "atlas3d_v2/step3_3dsr_pipeline.py", *cmd], check=True, env=env)
            run_sub(["compile-l1", "--manifest", man, "--out-dir", out])
            for bb in ("vggt", "pi3", "mapanything"):
                run_sub(["extract-backbones", "--backbone", bb, "--backend", "mock", "--manifest", man, "--image-root", td, "--model-dir", td, "--repo-dir", td, "--out-dir", os.path.join(out, bb)])
            run_sub(["ground-atomic", "--family", "qwen", "--backend", "mock", "--manifest", man, "--compile-file", os.path.join(out, "compile_l1_3dsr.jsonl"), "--image-root", td, "--model-dir", td, "--out-dir", out])
            run_sub(["crop-heading", "--family", "qwen", "--backend", "mock", "--manifest", man, "--compile-file", os.path.join(out, "compile_l1_3dsr.jsonl"), "--ground-caches", os.path.join(out, "atomic_ground_qwen.jsonl"), "--image-root", td, "--model-dir", td, "--out-dir", out])
            run_sub(["vlm-controls", "--mode", "native", "--family", "qwen", "--backend", "mock", "--manifest", man, "--image-root", td, "--model-dir", td, "--out-dir", out])
            run_sub(["solve-cpu", "--manifest", man, "--compile-file", os.path.join(out, "compile_l1_3dsr.jsonl"), "--out-dir", out, "--vggt-dir", os.path.join(out, "vggt"), "--pi3-dir", os.path.join(out, "pi3"), "--mapanything-dir", os.path.join(out, "mapanything"), "--ground-qwen", os.path.join(out, "atomic_ground_qwen.jsonl"), "--heading-qwen", os.path.join(out, "crop_heading_qwen.jsonl"), "--native-qwen", os.path.join(out, "native_qwen.jsonl")])
            run_sub(["vlm-controls", "--mode", "same_ev_vggt_strict", "--family", "qwen", "--backend", "mock", "--manifest", man, "--image-root", td, "--model-dir", td, "--out-dir", out, "--reqs-file", os.path.join(out, "same_ev_reqs_vggt_strict_qwen.jsonl"), "--native-files", os.path.join(out, "native_qwen.jsonl")])
            run_sub(["vlm-controls", "--mode", "same_ev_vggt_heading", "--family", "qwen", "--backend", "mock", "--manifest", man, "--image-root", td, "--model-dir", td, "--out-dir", out, "--reqs-file", os.path.join(out, "same_ev_reqs_vggt_heading_qwen.jsonl"), "--native-files", os.path.join(out, "native_qwen.jsonl")])
            run_sub([
                "score", "--manifest", man, "--gold-file", gold,
                "--cpu-arms", os.path.join(out, "step3_3dsr_arms_cpu.jsonl"),
                "--native-qwen", os.path.join(out, "native_qwen.jsonl"),
                "--same-ev-vggt-strict-qwen", os.path.join(out, "same_ev_vggt_strict_qwen.jsonl"),
                "--same-ev-vggt-heading-qwen", os.path.join(out, "same_ev_vggt_heading_qwen.jsonl"),
                "--out-report", os.path.join(out, "rep.json"), "--allow-unsealed-mock",
            ])
            with open(os.path.join(out, "rep.json")) as rf:
                rep = json.load(rf)
            self.assertIn("VGGT_QWEN_STRICT", rep["arms"])
            self.assertIn("SAME_EV_VGGT_HEADING_QWEN", rep["arms"])


if __name__ == "__main__":
    unittest.main()
