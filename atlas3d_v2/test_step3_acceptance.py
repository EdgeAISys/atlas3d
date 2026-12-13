"""Acceptance tests for typed spatial queries and geometric invariants.

Also covers coordinate conversion, cache binding, manifest coverage,
and prediction seals.
"""

import hashlib
import json
import math
import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from atlas3d_v2.step2_core import find_span_exact
from atlas3d_v2.step3_core import (
    _min_area_obb_extents_2d,
    canonicalize_pose_slots,
    compute_bidirectional_covis_and_rot_div,
    eval_l1_step3_on_scene,
    extract_core_gated_foreground_cloud,
    fast_compile_l1_step3,
    parse_atomic_bbox_response_v3,
    parse_cardinal_deg,
    parse_llm_l1_to_program_strict,
    validate_l1_step3,
)
from atlas3d_v2.step3_pipeline import (
    cmd_compile_l1,
    cmd_score,
    cmd_vlm_controls,
    generate_overlapping_tiles_2x2,
    map_tile_box_to_orig_px,
    nms_boxes_xyxy,
)


def _rot_y_deg(deg: float) -> np.ndarray:
    t = math.radians(deg)
    return np.array([
        [math.cos(t), 0.0, math.sin(t)],
        [0.0, 1.0, 0.0],
        [-math.sin(t), 0.0, math.cos(t)],
    ], dtype=np.float64)


def _make_synth_scene(Q_list, C_list, scene_scale=2.0, W=518, H=518, fx=400.0):
    S = len(Q_list)
    scale_x = 518.0 / float(W)
    scale_y = 518.0 / float(H)
    A = np.array([[scale_x, 0.0, 0.0], [0.0, scale_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # K is stored in the preprocessed 518x518 pixel coordinates.
    fx_518 = fx * scale_x
    fy_518 = fx * scale_y
    K = np.array([[fx_518, 0.0, 259.0], [0.0, fy_518, 259.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ys, xs = np.mgrid[0:128, 0:128].astype(np.float64)
    u_518 = xs * (517.0 / 127.0)
    v_518 = ys * (517.0 / 127.0)
    lp = np.zeros((S, 128, 128, 3), dtype=np.float32)
    cf = np.ones((S, 128, 128), dtype=np.float32)
    for s in range(S):
        Z = np.full((128, 128), 4.0, dtype=np.float64)
        lp[s, ..., 0] = ((u_518 - K[0, 2]) * Z / K[0, 0]).astype(np.float32)
        lp[s, ..., 1] = ((v_518 - K[1, 2]) * Z / K[1, 1]).astype(np.float32)
        lp[s, ..., 2] = Z.astype(np.float32)
    g_pts = np.zeros((S, 16, 16, 3), dtype=np.float32)
    gx, gz = np.mgrid[-3:3:16j, -3:3:16j]
    for s in range(S):
        g_pts[s, ..., 0] = gx
        g_pts[s, ..., 2] = gz
    return {
        "Q_c2w": np.stack(Q_list, axis=0),
        "C_w": np.stack(C_list, axis=0),
        "K": np.stack([K] * S, axis=0),
        "A_preproc": np.stack([A] * S, axis=0),
        "orig_wh": np.array([[W, H]] * S, dtype=np.int32),
        "local_pts_128": lp,
        "conf_128": cf,
        "grid_pts": g_pts,
        "scene_scale": np.array([scene_scale], dtype=np.float64),
        "frame_hashes": [f"fh{i}" for i in range(S)],
    }


def _paint_world_box_into_frame(geom, frame_idx: int, world_pts: np.ndarray, px_box_orig: list):
    Q = np.asarray(geom["Q_c2w"][frame_idx], dtype=np.float64)
    C = np.asarray(geom["C_w"][frame_idx], dtype=np.float64)
    A = np.asarray(geom["A_preproc"][frame_idx], dtype=np.float64)
    cam_pts = (Q.T @ (world_pts - C).T).T
    cam_pts[:, 2] = np.maximum(0.5, cam_pts[:, 2])
    x1, y1, x2, y2 = px_box_orig
    p1 = A @ np.array([x1, y1, 1.0])
    p2 = A @ np.array([x2, y2, 1.0])
    gx1 = max(0, int(min(p1[0], p2[0]) * 127.0 / 517.0))
    gx2 = min(128, int(math.ceil(max(p1[0], p2[0]) * 127.0 / 517.0)) + 1)
    gy1 = max(0, int(min(p1[1], p2[1]) * 127.0 / 517.0))
    gy2 = min(128, int(math.ceil(max(p1[1], p2[1]) * 127.0 / 517.0)) + 1)
    hh, ww = max(1, gy2 - gy1), max(1, gx2 - gx1)
    idxs = np.arange(hh * ww) % len(cam_pts)
    geom["local_pts_128"][frame_idx, gy1:gy2, gx1:gx2] = cam_pts[idxs].reshape(hh, ww, 3).astype(np.float32)


class TestStep3Hardened(unittest.TestCase):
    def test_pose_canonicalizer_views_sync_and_turn_separation(self):
        # A query about photo 2 relative to photo 1 uses views [1, 2] in a three-frame scene.
        prog = {
            "op": "POSE", "views": [1, 3],
            "origin": {"camera": 2}, "target": {"camera": 1},
            "facing": {"mode": "CAMERA_AXES", "ref": {"camera": 2}, "cue": None},
            "test": "CAM_POSITION",
        }
        q = "From the viewpoint of photo 1, where is photo 2 located?"
        fixed, changed = canonicalize_pose_slots(q, prog, 3)
        self.assertTrue(changed)
        self.assertEqual(fixed["origin"]["camera"], 1)
        self.assertEqual(fixed["target"]["camera"], 2)
        self.assertEqual(fixed["views"], [1, 2])
        self.assertTrue(validate_l1_step3(fixed, {"n_frames": 3})[0])

        # Camera 2 lies left of camera 1 at (-2, 0, 0) but has turned 90 degrees right.
        geom = _make_synth_scene([_rot_y_deg(0.0), _rot_y_deg(90.0)], [[0.0, 0.0, 0.0], [-2.0, 0.0, 0.0]])
        pub = {"question_id": "pt", "scene_id": "sp", "n_frames": 2, "frame_hashes": ["fh0", "fh1"], "question": "In which direction did the camera turn in photo 2 relative to photo 1?", "options_shuffled": ["Left", "Right", "Front", "Back"]}
        res = eval_l1_step3_on_scene(pub, {
            "op": "POSE", "views": [1, 2], "origin": {"camera": 1}, "target": {"camera": 2},
            "facing": {"mode": "CAMERA_AXES", "ref": {"camera": 1}, "cue": None}, "test": "CAM_POSITION",
        }, geom, {}, native_pred=0)
        self.assertTrue(res["adopted"])
        self.assertEqual(pub["options_shuffled"][res["pred"]], "Right")

    def test_compass_world_frame_line_guard_view2_and_wall_away(self):
        # Check single-letter compass directions.
        for ch, exp in [("N", 0.0), ("E", 90.0), ("S", 180.0), ("W", 270.0), ("NE", 45.0)]:
            self.assertEqual(parse_cardinal_deg(ch), exp)

        # A vertical line cannot define a wall normal, so the solver uses the outward ray.
        # FACING_CARDINAL uses camera 2 when views=[2].
        geom = _make_synth_scene([_rot_y_deg(0.0), _rot_y_deg(180.0)], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        ys = np.linspace(-1.0, 1.0, 20)
        line_pts = np.column_stack([np.zeros(20), ys, np.full(20, 3.0)])
        target_east = np.column_stack([np.full(25, 3.0), np.linspace(-0.5, 0.5, 25), np.zeros(25)])
        _paint_world_box_into_frame(geom, 0, line_pts, [200, 100, 300, 400])
        _paint_world_box_into_frame(geom, 0, target_east, [350, 200, 450, 300])
        q = "Assuming the picture display area is on the north wall, where is the corridor passage area located?"
        pub = {"question_id": "c1", "scene_id": "sc", "n_frames": 2, "frame_hashes": ["fh0", "fh1"], "question": q, "options_shuffled": ["N", "E", "S", "W"]}
        prog = fast_compile_l1_step3(pub)
        res = eval_l1_step3_on_scene(pub, prog, geom, {(0, "picture display area"): [{"px_box": [200, 100, 300, 400]}], (0, "corridor passage area"): [{"px_box": [350, 200, 450, 300]}]}, native_pred=0)
        self.assertTrue(res["adopted"])
        self.assertEqual(pub["options_shuffled"][res["pred"]], "E")

        # Camera 2 faces -Z, placing the target at (0, 0, -3) to the north in this fixture.
        pub_fc = dict(pub, question="Assuming the camera in Figure 2 faces north, where is the corridor passage area located?")
        prog_fc = {
            "op": "COMPASS_WORLD_FRAME", "views": [2], "calib_mode": "FACING_CARDINAL",
            "calib_anchor": {"span": find_span_exact(pub_fc, "camera", 0)}, "calib_ref": None,
            "calib_azimuth_deg": 0.0, "query_mode": "REL_CARDINAL_SECTOR", "query_origin": "ROOM_INTERIOR",
            "query_target": {"span": find_span_exact(pub_fc, "corridor passage area", 0)},
        }
        geom_fc = _make_synth_scene([_rot_y_deg(0.0), _rot_y_deg(180.0)], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        tgt_south_z = np.column_stack([np.zeros(25), np.linspace(-0.5, 0.5, 25), np.full(25, -3.0)])
        _paint_world_box_into_frame(geom_fc, 1, tgt_south_z, [200, 200, 300, 300])
        res_fc = eval_l1_step3_on_scene(pub_fc, prog_fc, geom_fc, {(1, "camera"): [{"px_box": [200, 200, 300, 300]}], (1, "corridor passage area"): [{"px_box": [200, 200, 300, 300]}]}, native_pred=2)
        self.assertTrue(res_fc["adopted"])
        self.assertEqual(pub_fc["options_shuffled"][res_fc["pred"]], "N")

    def test_extent_collinear_obb_both_cropped_guard_and_altitude_top(self):
        # Collinear points from (0, 0) to (3, 3) have PCA spans (3*sqrt(2), 0).
        lmax, lmin = _min_area_obb_extents_2d(np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=np.float64))
        self.assertAlmostEqual(lmax, 3.0 * math.sqrt(2.0), places=5)
        self.assertAlmostEqual(lmin, 0.0, places=5)

        # Cropping both extents along height makes their ordering ambiguous.
        rng = np.random.default_rng(11)
        geom = _make_synth_scene([_rot_y_deg(0.0)], [[0.0, 0.0, 0.0]], scene_scale=2.0)
        p1 = np.column_stack([rng.uniform(-0.1, 0.1, 150), rng.uniform(-2.0, 0.0, 150), rng.uniform(3.0, 3.2, 150)])
        p2 = np.column_stack([rng.uniform(0.5, 0.7, 150), rng.uniform(-1.0, 0.0, 150), rng.uniform(3.0, 3.2, 150)])
        _paint_world_box_into_frame(geom, 0, p1, [50, 0, 150, 400])
        _paint_world_box_into_frame(geom, 0, p2, [250, 0, 350, 400])
        q = "Which is taller, the flag or the chair?"
        pub = {"question_id": "ec", "scene_id": "sec", "n_frames": 1, "frame_hashes": ["fh0"], "question": q, "options_shuffled": ["The flag", "The chair", "Same height"]}
        res = eval_l1_step3_on_scene(pub, fast_compile_l1_step3(pub), geom, {(0, "flag"): [{"px_box": [50, 0, 150, 400]}], (0, "chair"): [{"px_box": [250, 0, 350, 400]}]}, native_pred=0)
        self.assertFalse(res["adopted"])
        self.assertEqual(res["status"], "EXTENT_CROPPED_AMBIGUOUS")

        # ALTITUDE_CMP compares the tops (3 and 2.5) for this question.
        q_alt = "Is the top of the flag higher than the chair?"
        pub_alt = {"question_id": "ea", "scene_id": "sea", "n_frames": 1, "frame_hashes": ["fh0"], "question": q_alt, "options_shuffled": ["The flag", "The chair"]}
        # With OpenCV up_world=(0, -1, 0), y=-3 gives height +3.
        pts_a = np.column_stack([np.zeros(40), np.concatenate([np.full(36, -1.0), np.full(4, -3.0)]), np.full(40, 3.0)])
        pts_b = np.column_stack([np.ones(40), np.concatenate([np.full(36, -2.0), np.full(4, -2.5)]), np.full(40, 3.0)])
        _paint_world_box_into_frame(geom, 0, pts_a, [100, 100, 180, 200])
        _paint_world_box_into_frame(geom, 0, pts_b, [280, 100, 360, 200])
        prog_alt = {
            "op": "ALTITUDE_CMP", "views": [1], "dimension": "ALTITUDE", "polarity": "LARGER", "alt_stat": "TOP",
            "candidates": [{"span": find_span_exact(pub_alt, "flag", 0), "option_idx": 0}, {"span": find_span_exact(pub_alt, "chair", 0), "option_idx": 1}],
        }
        res_alt = eval_l1_step3_on_scene(pub_alt, prog_alt, geom, {(0, "flag"): [{"px_box": [100, 100, 180, 200]}], (0, "chair"): [{"px_box": [280, 100, 360, 200]}]}, native_pred=1)
        self.assertTrue(res_alt["adopted"])
        self.assertEqual(res_alt["pred"], 0)

    def test_view_side_so3_rotation_equivariance(self):
        # Rotating all points and cameras by 45 degrees preserves the VIEW_SIDE answer.
        pts_base = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 2.0]], dtype=np.float64)
        c1_b = np.array([0.0, 0.0, 2.0])
        c2_b = np.array([2.0, 0.0, 0.0])
        q = "Figure 1 shows the north side of the statue. Which side of the statue is shown in Figure 2?"
        pub = {"question_id": "vs", "scene_id": "svs", "n_frames": 2, "frame_hashes": ["fh0", "fh1"], "question": q, "options_shuffled": ["North", "Northeast", "East", "Southeast", "South", "Southwest", "West", "Northwest"]}
        prog = fast_compile_l1_step3(pub)
        # Ensure mismatched entities reject fast path
        self.assertIsNone(fast_compile_l1_step3(dict(pub, question="Figure 1 shows the north side of the statue. Which side of the fountain is shown in Figure 2?")))

        preds = []
        for rot_deg in (0.0, 45.0, 127.0):
            R = _rot_y_deg(rot_deg)
            geom = _make_synth_scene([R @ _rot_y_deg(180.0), R @ _rot_y_deg(270.0)], [(R @ c1_b), (R @ c2_b)])
            _paint_world_box_into_frame(geom, 0, (R @ pts_base.T).T, [200, 200, 300, 300])
            res = eval_l1_step3_on_scene(pub, prog, geom, {(0, "statue"): [{"px_box": [200, 200, 300, 300]}]}, native_pred=0)
            self.assertTrue(res["adopted"])
            preds.append(pub["options_shuffled"][res["pred"]])
        self.assertEqual(len(set(preds)), 1, preds)

    def test_obs_gate_non_identity_preproc_2590_covis_and_missing_vs_absent(self):
        # Use a preprocessing scale of 0.2 for the 2590x2590 input.
        # Shared geometry and camera poses keep covisibility above 0.7 despite 60 degrees of auxiliary rotation disagreement.
        geom_2590 = _make_synth_scene([_rot_y_deg(0.0), _rot_y_deg(0.0)], [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], W=2590, H=2590, fx=2000.0)
        rng = np.random.default_rng(9)
        cube = np.column_stack([rng.uniform(-0.5, 2.5, 600), rng.uniform(-0.8, 0.8, 600), rng.uniform(3.5, 4.5, 600)])
        _paint_world_box_into_frame(geom_2590, 0, cube, [200, 200, 2300, 2300])
        _paint_world_box_into_frame(geom_2590, 1, cube, [200, 200, 2300, 2300])
        g_aux = _make_synth_scene([_rot_y_deg(0.0), _rot_y_deg(60.0)], [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], W=2590, H=2590, fx=2000.0)
        cert = compute_bidirectional_covis_and_rot_div(geom_2590, 0, 1, aux_geoms=[g_aux])
        self.assertGreater(cert["c_covis"], 0.4, f"2590x2590 scaling must preserve co-vis, got {cert}")
        self.assertFalse(cert["unobservable_cert"])

        # A missing grounding cache row causes native fallback.
        pub_vs = {"question_id": "vs2", "scene_id": "svs2", "n_frames": 2, "frame_hashes": ["fh0", "fh1"], "question": "Figure 1 shows the north side of the statue. Which side of the statue is shown in Figure 2?", "options_shuffled": ["North", "East", "Cannot be determined"]}
        r_miss = eval_l1_step3_on_scene(pub_vs, fast_compile_l1_step3(pub_vs), geom_2590, {}, native_pred=0, ground_status_by_key={})
        self.assertFalse(r_miss["adopted"])
        r_abs = eval_l1_step3_on_scene(pub_vs, fast_compile_l1_step3(pub_vs), geom_2590, {}, native_pred=0, ground_status_by_key={(0, "statue"): "REPORTED_ABSENT", (1, "statue"): "REPORTED_ABSENT"})
        self.assertTrue(r_abs["adopted"])
        self.assertEqual(r_abs["pred"], 2)

    def test_single_view_translation_invariance_and_tiled_coords(self):
        # Raising the scene by 100 preserves the height margin and decision.
        geom = _make_synth_scene([_rot_y_deg(0.0)], [[0.0, 0.0, 0.0]], scene_scale=2.0)
        geom_shifted = _make_synth_scene([_rot_y_deg(0.0)], [[0.0, -100.0, 0.0]], scene_scale=2.0)
        high_pts = np.column_stack([np.zeros(25), np.full(25, -2.0), np.full(25, 3.0)])
        low_pts = np.column_stack([np.ones(25), np.full(25, -1.0), np.full(25, 3.0)])
        _paint_world_box_into_frame(geom, 0, high_pts, [80, 100, 180, 200])
        _paint_world_box_into_frame(geom, 0, low_pts, [280, 100, 380, 200])
        _paint_world_box_into_frame(geom_shifted, 0, high_pts + np.array([0.0, -100.0, 0.0]), [80, 100, 180, 200])
        _paint_world_box_into_frame(geom_shifted, 0, low_pts + np.array([0.0, -100.0, 0.0]), [280, 100, 380, 200])
        pub = {"question_id": "svt", "scene_id": "ssvt", "n_frames": 1, "frame_hashes": ["fh0"], "question": "Which is higher, the flag or the tree?", "options_shuffled": ["The flag", "The tree"]}
        prog = {"op": "SINGLE_VIEW_3D_ORDER", "views": [1], "test": "HIGHER", "candidates": [{"span": find_span_exact(pub, "flag", 0), "option_idx": 0}, {"span": find_span_exact(pub, "tree", 0), "option_idx": 1}]}
        cbox = {(0, "flag"): [{"px_box": [80, 100, 180, 200]}], (0, "tree"): [{"px_box": [280, 100, 380, 200]}]}
        r1 = eval_l1_step3_on_scene(pub, prog, geom, cbox, native_pred=1)
        r2 = eval_l1_step3_on_scene(pub, prog, geom_shifted, cbox, native_pred=1)
        self.assertTrue(r1["adopted"] and r2["adopted"])
        self.assertEqual(r1["pred"], 0)
        self.assertEqual(r2["pred"], 0)

        # Check coordinate inversion for a tile whose origin is offset.
        tiles = generate_overlapping_tiles_2x2(1000, 800, overlap=0.20)
        # tile[3] = (400, 320, 1000, 800), width=600, height=480
        self.assertEqual(tiles[3], (400, 320, 1000, 800))
        mapped = map_tile_box_to_orig_px([250, 500, 750, 1000], tiles[3])
        self.assertEqual(mapped, [550.0, 560.0, 850.0, 800.0])

    def test_security_parser_and_cache_rebuilds(self):
        # Reject array-wrapped programs, padded spans, and boolean or nonfinite multiplicities.
        pub = {"question_id": "q1", "scene_id": "s1", "n_frames": 2, "frame_hashes": ["fh0", "fh1"], "question": "Where is the cup?", "options_shuffled": ["Table", "Chair"]}
        self.assertIsNone(parse_llm_l1_to_program_strict('[{"op":"UNK"}]', pub)[0])
        self.assertIsNone(parse_llm_l1_to_program_strict('{"op":"SECTOR","views":[1],"origin":{"camera":1},"target":{"kind":"ENTITY","text":" cup ","src":0},"facing":{"mode":"CAMERA_AXES","ref":{"camera":1},"cue":null},"test":"AZIMUTH"}', pub)[0])
        self.assertFalse(validate_l1_step3({"op": "EXTENT_CMP", "views": [1], "dimension": "HEIGHT", "polarity": "LARGER", "candidates": [{"span": {"src": 0, "start": 13, "end": 16}, "option_idx": 0, "mult": float("inf")}, {"span": {"src": 0, "start": 13, "end": 16}, "option_idx": 1}]}, pub)[0])

        # Missing compile metadata invalidates orphan rows.
        with tempfile.TemporaryDirectory() as td:
            man_p = os.path.join(td, "man.jsonl")
            comp_out = os.path.join(td, "compile_l1_dev.jsonl")
            gold_p = os.path.join(td, "gold.json")
            arm_p = os.path.join(td, "arm.jsonl")
            seal_p = os.path.join(td, "PRE_SCORE_SEAL_STEP3.sha256")
            with open(man_p, "w") as f:
                f.write(json.dumps({"question_id": "q1", "scene_id": "s1", "n_frames": 2, "frame_hashes": ["fh0", "fh1"], "question": "Which object is closer, A or B?", "options_shuffled": ["A", "B"]}) + "\n")
            with open(comp_out, "w") as f:
                f.write(json.dumps({"question_id": "orphan", "scene_id": "so", "n_frames": 2, "program": {"op": "UNK"}}) + "\n")
            cmd_compile_l1(SimpleNamespace(splits=["dev"], manifests=[man_p], split=None, manifest=None, backend="mock", model_dir="mock", out_dir=td, max_scenes=0))
            with open(comp_out, "r", encoding="utf-8") as fr:
                rows = [json.loads(l) for l in fr]
            self.assertEqual([r["question_id"] for r in rows], ["q1"], "Orphan row MUST be wiped on missing meta!")

            # EXTENT_CMP accepts ordinal entity phrases such as "first chair".
            pub_ord = {"question_id": "qo", "scene_id": "so", "n_frames": 1, "frame_hashes": ["fh0"], "question": "Which is taller, the first chair or the second chair?", "options_shuffled": ["First chair", "Second chair"]}
            p_ord = fast_compile_l1_step3(pub_ord)
            self.assertIsNotNone(p_ord)
            self.assertEqual(p_ord["op"], "EXTENT_CMP")

            # Changing the option order invalidates the control cache even with the same fallback prediction.
            req_p = os.path.join(td, "reqs.jsonl")
            with open(req_p, "w") as f:
                f.write(json.dumps({"question_id": "q1", "frame_hashes": ["fh0", "fh1"], "adopted": False, "fallback_pred": 0, "raw_geom_state": None}) + "\n")
            from unittest.mock import patch
            with patch(f"{cmd_vlm_controls.__module__}.MultiSourceImageLoader") as mock_loader:
                mock_loader.return_value.load_images.return_value = []
                cmd_vlm_controls(SimpleNamespace(family="qwen", splits=["dev"], manifests=[man_p], same_evidence_reqs_list=[req_p], split=None, manifest=None, same_evidence_reqs=None, backend="mock", model_dir="mock", mmsi_parquet="", sat_test_parquet="", sat_val_parquet="", treebench_tsv="", out_dir=td, max_scenes=0))
                with open(os.path.join(td, "step3_same_ev_qwen_dev.jsonl"), "r", encoding="utf-8") as fr:
                    dig1 = json.loads(fr.readline())["req_digest"]
                with open(man_p, "w") as f:
                    f.write(json.dumps({"question_id": "q1", "scene_id": "s1", "n_frames": 2, "frame_hashes": ["fh0", "fh1"], "question": "Which object is closer, A or B?", "options_shuffled": ["B", "A"]}) + "\n")
                cmd_vlm_controls(SimpleNamespace(family="qwen", splits=["dev"], manifests=[man_p], same_evidence_reqs_list=[req_p], split=None, manifest=None, same_evidence_reqs=None, backend="mock", model_dir="mock", mmsi_parquet="", sat_test_parquet="", sat_val_parquet="", treebench_tsv="", out_dir=td, max_scenes=0))
            with open(os.path.join(td, "step3_same_ev_qwen_dev.jsonl"), "r", encoding="utf-8") as fr:
                vrows = [json.loads(l) for l in fr]
            self.assertEqual(len(vrows), 1)
            self.assertNotEqual(vrows[0]["req_digest"], dig1, "Option flip alone MUST recompute req_digest!")

            # Check duplicate question IDs, an empty disjoint set, and a missing sealed input.
            dup_man = os.path.join(td, "dup_man.jsonl")
            with open(dup_man, "w") as f:
                row_m = json.dumps({"question_id": "q1", "scene_id": "s1", "n_frames": 1, "frame_hashes": ["fh0"], "question": "q?", "options_shuffled": ["A", "B"]}) + "\n"
                f.write(row_m + row_m)
            ok_man = os.path.join(td, "ok_man.jsonl")
            with open(ok_man, "w") as f:
                f.write(row_m)
            with open(gold_p, "w") as f:
                json.dump({"q1": {"gold_idx_shuffled": 0, "source": "MMSI"}}, f)
            with open(arm_p, "w") as f:
                f.write(json.dumps({"arm": "VGGT_QWEN_BOX_V3", "question_id": "q1", "scene_id": "s1", "pred": 0, "adopted": True}) + "\n")
            with open(arm_p, "rb") as fb:
                arm_sha = hashlib.sha256(fb.read()).hexdigest()
            with open(seal_p, "w") as f:
                f.write(f"{arm_sha}  arm.jsonl\n")
            with self.assertRaises(ValueError):
                cmd_score(SimpleNamespace(split="dev", manifest=dup_man, gold_files=[gold_p], arm_files=[arm_p], required_arms=["VGGT_QWEN_BOX_V3"], out_dir=td, seal_file=seal_p, allow_unsealed=False, disjoint_qids_file="", max_scenes=0))

            # Check that an empty disjoint set is handled without division by zero.
            empty_dq = os.path.join(td, "empty_dq.json")
            with open(empty_dq, "w") as f:
                json.dump([], f)
            cmd_score(SimpleNamespace(split="dev", manifest=ok_man, gold_files=[gold_p], arm_files=[arm_p], required_arms=["VGGT_QWEN_BOX_V3"], out_dir=td, seal_file=seal_p, allow_unsealed=False, disjoint_qids_file=empty_dq, max_scenes=0))
            with open(os.path.join(td, "step3_report_dev.json"), "r") as f:
                rep_s = json.load(f)
            self.assertTrue(rep_s["sealed"])
            self.assertEqual(rep_s["strata_counts"]["STRICT_DISJOINT"], 0)

            # A missing sealed intermediate invalidates scoring.
            with open(seal_p, "a") as f:
                f.write(f"{arm_sha}  missing_compile.jsonl\n")
            with self.assertRaises(RuntimeError):
                cmd_score(SimpleNamespace(split="dev", manifest=ok_man, gold_files=[gold_p], arm_files=[arm_p], required_arms=["VGGT_QWEN_BOX_V3"], out_dir=td, seal_file=seal_p, allow_unsealed=False, disjoint_qids_file="", max_scenes=0))

    def test_remaining_geometry_and_parser_cases(self):
        # Check parser rejection cases, yes/no altitude questions, and exact entity binding.
        pub = {"question_id": "p1", "scene_id": "sp1", "n_frames": 3, "frame_hashes": ["fh0", "fh1", "fh2"], "question": "Where is photo 2 relative to photo 1?", "options_shuffled": ["Front", "Left"]}
        self.assertIsNone(parse_llm_l1_to_program_strict('```json\n{"op":"UNK"}\n```', pub)[0])
        self.assertIsNone(parse_llm_l1_to_program_strict('{"op":"POSE","views":[1,2],"origin":{"camera":1},"target":{"camera":2},"facing":{"mode":"CAMERA_AXES","ref":{"camera":1},"cue":null},"test":"CAM_POSITION"}', pub)[0])
        bad_mult = {"op": "EXTENT_CMP", "views": [1], "dimension": "HEIGHT", "polarity": "LARGER", "candidates": [{"span": find_span_exact(pub, "photo 1", 0), "option_idx": 0, "mult": 10**400}, {"span": find_span_exact(pub, "photo 2", 0), "option_idx": 1}]}
        self.assertFalse(validate_l1_step3(bad_mult, pub)[0])
        bad_cam = {"op": "EXTENT_CMP", "views": [1], "dimension": "HEIGHT", "polarity": "LARGER", "candidates": [{"span": find_span_exact(pub, "photo 1", 0), "option_idx": 0, "camera": None}, {"span": find_span_exact(pub, "photo 2", 0), "option_idx": 1}]}
        self.assertFalse(validate_l1_step3(bad_cam, pub)[0])

        pub_vs_sub = {"question_id": "vss", "scene_id": "svss", "n_frames": 2, "frame_hashes": ["fh0", "fh1"], "question": "Figure 1 shows the north side of the statue. Which side of the statue pedestal is shown in Figure 2?", "options_shuffled": ["North", "East"]}
        self.assertIsNone(fast_compile_l1_step3(pub_vs_sub))

        # A turn query about the first two views excludes the third frame.
        p_turn, _ = canonicalize_pose_slots("In which direction did the camera turn in photo 2 relative to photo 1?", {"op": "POSE", "views": [1, 2, 3], "origin": {"camera": 1}, "target": {"camera": 3}, "facing": {"mode": "CAMERA_AXES", "ref": {"camera": 1}, "cue": None}, "test": "CAM_POSITION"}, 3)
        self.assertEqual(p_turn["views"], [1, 2])
        self.assertEqual(p_turn["target"]["camera"], 2)

        # Test yes/no top-height comparisons with a single requested view.
        geom = _make_synth_scene([_rot_y_deg(0.0), _rot_y_deg(0.0)], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], scene_scale=2.0)
        pts_hi = np.column_stack([np.zeros(40), np.concatenate([np.full(36, -1.0), np.full(4, -3.5)]), np.full(40, 3.0)])
        pts_lo = np.column_stack([np.ones(40), np.full(40, -1.5), np.full(40, 3.0)])
        pts_f2 = np.column_stack([np.ones(40), np.full(40, -8.0), np.full(40, 3.0)])
        _paint_world_box_into_frame(geom, 0, pts_hi, [100, 100, 180, 200])
        _paint_world_box_into_frame(geom, 0, pts_lo, [280, 100, 360, 200])
        _paint_world_box_into_frame(geom, 1, pts_f2, [280, 100, 360, 200])
        pub_yn = {"question_id": "yn1", "scene_id": "syn1", "n_frames": 2, "frame_hashes": ["fh0", "fh1"], "question": "Is the top of the flag higher than the chair?", "options_shuffled": ["No", "Yes"]}
        prog_yn = fast_compile_l1_step3(pub_yn)
        self.assertIsNotNone(prog_yn)
        prog_yn["views"] = [1]
        r_yn = eval_l1_step3_on_scene(pub_yn, prog_yn, geom, {(0, "flag"): [{"px_box": [100, 100, 180, 200]}], (0, "chair"): [{"px_box": [280, 100, 360, 200]}], (1, "chair"): [{"px_box": [280, 100, 360, 200]}]}, native_pred=0)
        self.assertTrue(r_yn["adopted"])
        self.assertEqual(pub_yn["options_shuffled"][r_yn["pred"]], "Yes")

        # Check zero-confidence geometry and a SECTOR question with one unobservable option.
        g0 = _make_synth_scene([_rot_y_deg(0.0), _rot_y_deg(0.0)], [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
        g0["conf_128"][:] = 0.0
        c0 = compute_bidirectional_covis_and_rot_div(g0, 0, 1)
        self.assertTrue(c0["geom_invalid"])
        self.assertFalse(c0["unobservable_cert"])

        pub_s1 = {"question_id": "s1c", "scene_id": "ss1c", "n_frames": 1, "frame_hashes": ["fh0"], "question": "Where is the cup relative to the camera?", "options_shuffled": ["Left", "Cannot be determined"]}
        r_s1 = eval_l1_step3_on_scene(pub_s1, {"op": "SECTOR", "views": [1], "origin": {"camera": 1}, "target": {"kind": "ENTITY", "span": find_span_exact(pub_s1, "cup", 0)}, "facing": {"mode": "CAMERA_AXES", "ref": {"camera": 1}, "cue": None}, "test": "AZIMUTH"}, geom, {(0, "cup"): [{"px_box": [200, 200, 300, 300]}]}, native_pred=0)
        self.assertEqual(r_s1["status"], "REJECT_SECTOR_TOO_FEW_NON_CBD_OPTS")

        # Depth-2 tip preservation on d_core=4, scene_scale=2
        gtip = _make_synth_scene([_rot_y_deg(0.0)], [[0.0, 0.0, 0.0]], scene_scale=2.0)
        gtip["local_pts_128"][0, 60:64, 60:64, 2] = 2.0
        fg_tip = extract_core_gated_foreground_cloud([180, 180, 340, 340], (518, 518), gtip["A_preproc"][0], gtip["local_pts_128"][0], gtip["conf_128"][0], gtip["Q_c2w"][0], gtip["C_w"][0], 2.0)
        self.assertIsNotNone(fg_tip)
        self.assertLess(float(np.min(fg_tip["pts_c"][:, 2])), 2.5)

        # Reject non-camera POSE spans and compile public compass and extent templates.
        pub_pose_bad = {"question_id": "pb", "scene_id": "spb", "n_frames": 2, "frame_hashes": ["fh0", "fh1"], "question": "What is the position of the potted plant relative to the longest sofa (given that the statue is to the north of the longest sofa)?", "options_shuffled": ["Northeast", "Due south", "Southwest", "Due east"]}
        raw_bad_pose = '{"op":"POSE","pose_subtype":"REL_CAM_POSITION","views":[1,2],"anchor_observer":{"ref":{"camera":1},"exact_quote":"longest sofa"},"queried_target":{"ref":{"camera":2},"exact_quote":"potted plant"},"origin":{"camera":1},"target":{"camera":2},"facing":{"mode":"CAMERA_AXES","ref":{"camera":1},"cue":null},"test":"CAM_POSITION"}'
        self.assertIsNone(parse_llm_l1_to_program_strict(raw_bad_pose, pub_pose_bad)[0])
        p_vec_fast = fast_compile_l1_step3(pub_pose_bad)
        self.assertIsNotNone(p_vec_fast)
        self.assertEqual(p_vec_fast["op"], "COMPASS_WORLD_FRAME")
        pub_m26 = {"question_id": "m26", "scene_id": "sm26", "n_frames": 2, "frame_hashes": ["fh0", "fh1"], "question": "In relation to the stove, the chandelier is to the north. In which direction is the dining room from the chandelier?", "options_shuffled": ["Southwest", "North", "Northeast", "Northwest"]}
        self.assertEqual(fast_compile_l1_step3(pub_m26)["op"], "COMPASS_WORLD_FRAME")
        pub_m55 = {"question_id": "m55", "scene_id": "sm55", "n_frames": 2, "frame_hashes": ["fh0", "fh1"], "question": "Is the top of the flag higher, or is the top of the chair higher?", "options_shuffled": ["The flag", "The chair", "The same height"]}
        self.assertEqual(fast_compile_l1_step3(pub_m55)["op"], "ALTITUDE_CMP")

        # Conflicting compass directions across an entity's detections cause fallback.
        g_inst = _make_synth_scene([_rot_y_deg(0.0), _rot_y_deg(0.0)], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], scene_scale=2.0)
        _paint_world_box_into_frame(g_inst, 0, np.column_stack([np.full(25, -0.2), np.zeros(25), np.full(25, 0.8)]), [150, 150, 220, 220])
        _paint_world_box_into_frame(g_inst, 0, np.column_stack([np.full(25, 0.0), np.zeros(25), np.full(25, 0.6)]), [220, 280, 320, 420])
        _paint_world_box_into_frame(g_inst, 1, np.column_stack([np.full(25, 0.9), np.zeros(25), np.full(25, 0.7)]), [240, 240, 380, 380])
        _paint_world_box_into_frame(g_inst, 0, np.column_stack([np.full(25, 0.45), np.zeros(25), np.full(25, 1.0)]), [380, 120, 460, 200])
        r_inst = eval_l1_step3_on_scene(
            pub_pose_bad, p_vec_fast, g_inst,
            {
                (0, "statue"): [{"px_box": [150, 150, 220, 220]}],
                (0, "longest sofa"): [{"px_box": [220, 280, 320, 420]}],
                (1, "longest sofa"): [{"px_box": [240, 240, 380, 380]}],
                (0, "potted plant"): [{"px_box": [380, 120, 460, 200]}],
            },
            native_pred=0,
        )
        self.assertFalse(r_inst["adopted"])
        self.assertEqual(r_inst["status"], "FALLBACK_COMPASS_MULTI_DET_AMBIG")

        # Check incompatible SECTOR options, invalid explicit turns, and non-camera facing queries.
        pub_dir_opt = {"question_id": "do1", "scene_id": "sdo1", "n_frames": 1, "frame_hashes": ["fh0"], "question": "Which way should I turn to face the door?", "options_shuffled": ["left", "right", "straight"]}
        self.assertFalse(validate_l1_step3({"op": "SECTOR", "views": [1], "origin": {"camera": 1}, "target": "OPTIONS", "facing": {"mode": "CAMERA_AXES", "ref": {"camera": 1}, "cue": None}, "test": "LEFT"}, pub_dir_opt)[0])
        pub_turn_cl = {"question_id": "tc1", "scene_id": "stc1", "n_frames": 1, "frame_hashes": ["fh0"], "question": "If I turn left by 90 degrees and move forward, will the mirror get closer to me?", "options_shuffled": ["yes", "no"]}
        self.assertFalse(validate_l1_step3({"op": "SECTOR", "views": [1], "origin": {"camera": 1}, "target": {"kind": "ENTITY", "span": find_span_exact(pub_turn_cl, "mirror", 0)}, "facing": {"mode": "EXPLICIT_TURN", "ref": {"camera": 1}, "cue": find_span_exact(pub_turn_cl, "left", 0)}, "test": "FRONT"}, pub_turn_cl)[0])

        # Check MMSI question templates, figure-number options, and the LOWER polarity alias.
        pub_m3 = {"question_id": "m3", "scene_id": "sm3", "n_frames": 2, "frame_hashes": ["fh0", "fh1"], "question": "When you took the second photo, where was the toilet in relation to you?", "options_shuffled": ["front left", "back right", "back left"]}
        self.assertEqual(fast_compile_l1_step3(pub_m3)["op"], "SECTOR")
        pub_m208 = {"question_id": "m208", "scene_id": "sm208", "n_frames": 2, "frame_hashes": ["fh0", "fh1"], "question": "Which is narrower in width, the white appliance in Figure 1 or the white furniture in Figure 2?", "options_shuffled": ["The same width", "The one in Figure 2", "The one in Figure 1"]}
        self.assertEqual(fast_compile_l1_step3(pub_m208)["op"], "EXTENT_CMP")


if __name__ == "__main__":
    unittest.main()
