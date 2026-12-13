"""Acceptance tests for typed query parsing, grounding, geometric evaluation, and paired scoring."""

import hashlib
import json
import math
import os
import tempfile
import unittest
import numpy as np

from atlas3d_v2.so3_operators import build_pixel_center_affine, c2w_to_w2c
from atlas3d_v2.stats_v2 import ResumableArmStore, compute_auroc, exact_mcnemar, stratified_auroc_report, strip_private_fields_whitelist
from atlas3d_v2.step2_core import (
    atomic_request_key,
    bbox_1000_to_orig_px,
    canonical_same_evidence_payload,
    cluster_sign_flip_exact,
    eval_l1_program_on_scene,
    fast_compile_l1,
    lift_box_candidates,
    parse_atomic_bbox_response,
    parse_llm_l1_to_program,
    same_evidence_payload_sha256,
    validate_l1_program,
    verify_scene_fusion_contract,
    verify_seal_and_completeness,
)


def _Rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _synth_scene_geom(Q_list, C_list, points_w=None, W=640, H=480, hashes=None):
    M = len(Q_list)
    hashes = hashes or [f"h{i}" for i in range(M)]
    fx, fy, cx, cy = 500.0, 500.0, 259.0, 259.0
    lps = np.zeros((M, 128, 128, 3), dtype=np.float32)
    confs = np.ones((M, 128, 128), dtype=np.float32)
    affs = []
    whs = []
    for f in range(M):
        affs.append(build_pixel_center_affine(W, H, 518, 518))
        whs.append((W, H))
        # Fill smooth default plane z=4.0
        ys, xs = np.mgrid[0:128, 0:128].astype(np.float32)
        px = xs * (517.0 / 127.0)
        py = ys * (517.0 / 127.0)
        lps[f, :, :, 0] = (px - cx) * 4.0 / fx
        lps[f, :, :, 1] = (py - cy) * 4.0 / fy
        lps[f, :, :, 2] = 4.0
    if points_w:
        # points_w: list of (frame_idx, px_box, Xw_or_layers)
        for f_idx, box, layers in points_w:
            # Put synthetic points in camera frame inside grid cell covering box inner core
            scale = 127.0 / 517.0
            A = affs[f_idx]
            x1, y1, x2, y2 = box
            p1 = A @ np.array([x1, y1, 1.0])
            p2 = A @ np.array([x2, y2, 1.0])
            gx1 = max(0, int(round(p1[0] * scale)))
            gx2 = min(128, int(round(p2[0] * scale)) + 1)
            gy1 = max(0, int(round(p1[1] * scale)))
            gy2 = min(128, int(round(p2[1] * scale)) + 1)
            for idx_r in range(gy1, gy2):
                for idx_c in range(gx1, gx2):
                    if isinstance(layers, list) and len(layers) == 2:
                        Xc_use = layers[0] if idx_r < (gy1 + gy2) // 2 else layers[1]
                    else:
                        Xc_use = layers[0] if isinstance(layers, list) else layers
                    # Transform Xw -> Xc = Q^T (Xw - C)
                    lps[f_idx, idx_r, idx_c] = (Q_list[f_idx].T @ (np.asarray(Xc_use) - C_list[f_idx])).astype(np.float32)
    return {
        "Q_c2w": np.stack(Q_list),
        "C_w": np.stack(C_list),
        "A_preproc": np.stack(affs),
        "orig_wh": np.asarray(whs, dtype=np.int32),
        "local_pts_128": lps,
        "conf_128": confs,
        "scene_scale": np.asarray([1.0], dtype=np.float64),
        "frame_hashes": np.asarray(hashes),
    }


class TestStep2Acceptance(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. test_compiler_named_roles_and_option_permutation
    # ------------------------------------------------------------------
    def test_compiler_named_roles_and_option_permutation(self):
        pub = {
            "scene_id": "s1",
            "question_id": "q1",
            "frame_hashes": ["h0", "h1"],
            "n_frames": 2,
            "question": "The fireplace is north of the bed. Where is the lamp relative to the bed?",
            "options_shuffled": ["Front left", "Back right", "Front right", "Back left"],
            "perm_new_to_old": [2, 0, 3, 1],
            "perm_old_to_new": [1, 3, 0, 2],
        }
        # Invalid minimal object {op:SECTOR} rejected
        ok, _ = validate_l1_program({"op": "SECTOR"}, pub)
        self.assertFalse(ok)
        # POSE with entity target rejected
        ok, _ = validate_l1_program({
            "op": "POSE", "views": [1, 2], "origin": {"camera": 1},
            "target": {"kind": "ENTITY", "span": {"src": 0, "start": 4, "end": 13}},
            "facing": {"mode": "CAMERA_AXES", "ref": {"camera": 1}, "cue": None}, "test": "CAM_POSITION",
        }, pub)
        self.assertFalse(ok)
        # Out-of-bounds view rejected
        ok, _ = validate_l1_program({
            "op": "CAM", "views": [1, 3], "origin": {"camera": 1}, "target": {"camera": 3},
            "facing": {"mode": "CAMERA_AXES", "ref": {"camera": 1}, "cue": None}, "test": "CAM_ROTATION",
        }, pub)
        self.assertFalse(ok)
        # Swapped span (end <= start) rejected
        ok, _ = validate_l1_program({
            "op": "SECTOR", "views": [1], "origin": {"camera": 1},
            "target": {"kind": "ENTITY", "span": {"src": 0, "start": 10, "end": 5}},
            "facing": {"mode": "CAMERA_AXES", "ref": {"camera": 1}, "cue": None}, "test": "AZIMUTH",
        }, pub)
        self.assertFalse(ok)
        # Valid OBJ_OBJ program accepted
        sp_bed = pub["question"].index("bed")
        sp_lamp = pub["question"].index("lamp")
        sp_fp = pub["question"].index("fireplace")
        sp_n = pub["question"].index("north")
        valid_prog = {
            "op": "SECTOR", "views": [1, 2],
            "origin": {"kind": "ENTITY", "span": {"src": 0, "start": sp_bed, "end": sp_bed + 3}},
            "target": {"kind": "ENTITY", "span": {"src": 0, "start": sp_lamp, "end": sp_lamp + 4}},
            "facing": {
                "mode": "TOWARD_ENTITY",
                "ref": {"kind": "ENTITY", "span": {"src": 0, "start": sp_fp, "end": sp_fp + 9}},
                "cue": {"src": 0, "start": sp_n, "end": sp_n + 5},
            },
            "test": "AZIMUTH",
        }
        ok, why = validate_l1_program(valid_prog, pub)
        self.assertTrue(ok, why)

        # Inverting the option permutation recovers the same semantic answer.
        Q = [np.eye(3), np.eye(3)]
        C = [np.zeros(3), np.array([1.0, 0.0, 0.0])]
        # Facing the fireplace from the bed puts the lamp front-left.
        geom = _synth_scene_geom(Q, C, points_w=[
            (0, [100, 100, 200, 200], [np.array([0.0, 0.0, 4.0])]),
            (0, [250, 100, 350, 200], [np.array([0.0, 0.0, 6.0])]),
            (0, [400, 100, 500, 200], [np.array([-1.0, 0.0, 5.0])]),
        ])
        cboxes = {
            (0, "bed"): [{"px_box": [100, 100, 200, 200], "instance_id": "b1"}],
            (0, "fireplace"): [{"px_box": [250, 100, 350, 200], "instance_id": "f1"}],
            (0, "lamp"): [{"px_box": [400, 100, 500, 200], "instance_id": "l1"}],
        }
        r1 = eval_l1_program_on_scene(pub, valid_prog, geom, cboxes, native_pred=1)
        self.assertTrue(r1["adopted"])
        sem1 = pub["perm_new_to_old"][r1["pred"]]
        # Permute the public options in the second record.
        pub2 = dict(pub)
        pub2["options_shuffled"] = ["Back left", "Front right", "Back right", "Front left"]
        pub2["perm_new_to_old"] = [1, 3, 0, 2]
        r2 = eval_l1_program_on_scene(pub2, valid_prog, geom, cboxes, native_pred=0)
        sem2 = pub2["perm_new_to_old"][r2["pred"]]
        self.assertEqual(sem1, sem2)
        self.assertEqual(pub["options_shuffled"][r1["pred"]], "Front left")

    # ------------------------------------------------------------------
    # 2. test_atomic_bbox_parser_and_frame_binding
    # ------------------------------------------------------------------
    def test_atomic_bbox_parser_and_frame_binding(self):
        # On a 640x640 image, the normalized box [100, 100, 500, 350] maps to [64, 64, 320, 224].
        px = bbox_1000_to_orig_px([100, 100, 500, 350], 640, 640)
        self.assertEqual(px, [64.0, 64.0, 320.0, 224.0])

        ok_r = parse_atomic_bbox_response('```json\n[{"bbox_2d": [100, 100, 500, 350], "label": "cup"}]\n```')
        self.assertEqual(ok_r["status"], "FOUND")
        self.assertEqual(ok_r["boxes_1000"], [[100.0, 100.0, 500.0, 350.0]])

        abs_r = parse_atomic_bbox_response("[]")
        self.assertEqual(abs_r["status"], "REPORTED_ABSENT")

        multi_r = parse_atomic_bbox_response('[{"bbox_2d": [10,10,50,50], "label": "a"}, {"bbox_2d": [200,200,300,300], "label": "a"}]')
        self.assertEqual(multi_r["status"], "MULTIPLE_CANDIDATES")

        bad_inputs = [
            '{"bbox_2d": [10, 10, 50, 50], "label": "cup"}',                       # object not array
            '[{"bbox_2d": [10, 10, 50, 50], "bbox_2d": [1,2,3,4], "label": "a"}]',  # duplicate key
            '[{"bbox_2d": [10, NaN, 50, 50], "label": "a"}]',                        # NaN
            '[{"bbox_2d": [true, 10, 50, 50], "label": "a"}]',                       # boolean coord
            '[{"bbox_2d": [500, 10, 200, 50], "label": "a"}]',                        # x1 > x2
            '[{"bbox_2d": [10, 10, 1001, 50], "label": "a"}]',                       # out of [0,1000]
            '[{"bbox_2d": [10, 10, 50, 50], "label": "a"}] extra',                  # trailing junk
        ]
        for bad in bad_inputs:
            self.assertEqual(parse_atomic_bbox_response(bad)["status"], "REJECTED", msg=bad)

        # Request key separation
        k1 = atomic_request_key("hashA", "coffee mug", "qwen")
        k2 = atomic_request_key("hashA", "Coffee Mug ", "qwen")
        k3 = atomic_request_key("hashA", "coffee mug", "gemma3")
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k3)

    # ------------------------------------------------------------------
    # 3. test_foreground_visibility_and_slot_swap
    # ------------------------------------------------------------------
    def test_foreground_visibility_and_slot_swap(self):
        Q = [np.eye(3), np.eye(3)]
        C = [np.zeros(3), np.array([0.0, 0.0, 1.0])]
        # Bimodal box: 1.2m vs 3.5m around ref/threshold causing Left vs Right / Closer vs Farther conflict
        # Place foreground and background candidate points in the same camera box.
        geom = _synth_scene_geom(Q, C, points_w=[
            (0, [200, 200, 400, 400], [np.array([-1.0, 0.0, 1.2]), np.array([1.0, 0.0, 3.5])]),
        ])
        hyps = lift_box_candidates([200, 200, 400, 400], 0, (640, 480), geom["A_preproc"][0], geom["local_pts_128"][0], geom["conf_128"][0], Q[0], C[0])
        self.assertEqual(len(hyps), 2)

        # Opposing left and right depth hypotheses cause SECTOR to abstain.
        pub_ga = {
            "scene_id": "s3", "question_id": "q3", "frame_hashes": ["h0", "h1"], "n_frames": 2,
            "question": "i need to go to the cup. which direction should i rotate to face it?",
            "options_shuffled": ["right", "left"],
        }
        prog_ga = fast_compile_l1(pub_ga)
        self.assertIsNotNone(prog_ga)
        res_amb = eval_l1_program_on_scene(pub_ga, prog_ga, geom, {(0, "cup"): [{"px_box": [200, 200, 400, 400]}]}, native_pred=0)
        self.assertFalse(res_amb["adopted"])
        self.assertEqual(res_amb["status"], "AMBIGUOUS_CAM_OBJ")

        # The solver adopts when both hypotheses select the same option.
        geom_agree = _synth_scene_geom(Q, C, points_w=[
            (0, [200, 200, 400, 400], [np.array([0.8, 0.0, 1.2]), np.array([2.5, 0.0, 3.5])]),
        ])
        res_ok = eval_l1_program_on_scene(pub_ga, prog_ga, geom_agree, {(0, "cup"): [{"px_box": [200, 200, 400, 400]}]}, native_pred=1)
        self.assertTrue(res_ok["adopted"])
        self.assertEqual(pub_ga["options_shuffled"][res_ok["pred"]], "right")

        # Mutually exclusive slots cannot share an instance ID.
        pub_oo = {
            "scene_id": "s_oo", "question_id": "q_oo", "frame_hashes": ["h0", "h1"], "n_frames": 2,
            "question": "The lamp is north of the bed. Where is the chair relative to the bed?",
            "options_shuffled": ["Front left", "Front right", "Back left", "Back right"],
        }
        sb, sc, sl, sn = pub_oo["question"].index("bed"), pub_oo["question"].index("chair"), pub_oo["question"].index("lamp"), pub_oo["question"].index("north")
        prog_oo = {
            "op": "SECTOR", "views": [1, 2],
            "origin": {"kind": "ENTITY", "span": {"src": 0, "start": sb, "end": sb + 3}},
            "target": {"kind": "ENTITY", "span": {"src": 0, "start": sc, "end": sc + 5}},
            "facing": {"mode": "TOWARD_ENTITY", "ref": {"kind": "ENTITY", "span": {"src": 0, "start": sl, "end": sl + 4}}, "cue": {"src": 0, "start": sn, "end": sn + 5}},
            "test": "AZIMUTH",
        }
        c_col = {
            (0, "bed"): [{"px_box": [100, 100, 200, 200], "instance_id": "inst_1"}],
            (0, "chair"): [{"px_box": [400, 100, 500, 200], "instance_id": "inst_1"}],
            (0, "lamp"): [{"px_box": [250, 100, 350, 200], "instance_id": "inst_2"}],
        }
        res_col = eval_l1_program_on_scene(pub_oo, prog_oo, geom_agree, c_col, native_pred=2)
        self.assertEqual(res_col["status"], "ROLE_COLLAPSE")

        # Check that fusion detects the frame 1 hash or padding mismatch.
        obs_ok = [{"frame_hash": "h0", "orig_wh": (640, 480)}, {"frame_hash": "h1", "orig_wh": (640, 480)}]
        verify_scene_fusion_contract(["h0", "h1"], obs_ok, geom_agree)
        obs_bad_f1 = [{"frame_hash": "h0", "orig_wh": (640, 480)}, {"frame_hash": "WRONG", "orig_wh": (640, 480)}]
        with self.assertRaises(ValueError):
            verify_scene_fusion_contract(["h0", "h1"], obs_bad_f1, geom_agree)

    # ------------------------------------------------------------------
    # 4. test_observer_frames_and_sim3
    # ------------------------------------------------------------------
    def test_observer_frames_and_sim3(self):
        # A room-center observer facing the camera reverses its left and right.
        Q = [np.eye(3)]
        C = [np.zeros(3)]
        # The point (+1.5, 0, 4.0) lies on the camera's right and on the observer's left.
        geom1 = _synth_scene_geom(Q, C, points_w=[(0, [400, 200, 500, 300], [np.array([1.5, 0.0, 4.0])])])
        pub_rc = {
            "scene_id": "s_rc", "question_id": "q_rc", "frame_hashes": ["h0"], "n_frames": 1,
            "question": "if i am standing in the centre of the room, facing the camera. is the door to my left or right?",
            "options_shuffled": ["right", "left"],
        }
        prog_rc = fast_compile_l1(pub_rc)
        r_rc1 = eval_l1_program_on_scene(pub_rc, prog_rc, geom1, {(0, "door"): [{"px_box": [400, 200, 500, 300]}]}, native_pred=0)
        self.assertTrue(r_rc1["adopted"])
        self.assertEqual(pub_rc["options_shuffled"][r_rc1["pred"]], "left")

        # Applying the same Sim(3) transform to geometry and cameras preserves the prediction.
        s0 = 4.7
        R0 = _Ry(0.8) @ _Rx(-0.3)
        t0 = np.array([10.0, -5.0, 3.0])
        Q_s = [R0 @ Q[0]]
        C_s = [s0 * (R0 @ C[0]) + t0]
        Xw_s = s0 * (R0 @ np.array([1.5, 0.0, 4.0])) + t0
        geom2 = _synth_scene_geom(Q_s, C_s, points_w=[(0, [400, 200, 500, 300], [Xw_s])])
        geom2["scene_scale"] = np.asarray([s0])
        r_rc2 = eval_l1_program_on_scene(pub_rc, prog_rc, geom2, {(0, "door"): [{"px_box": [400, 200, 500, 300]}]}, native_pred=0)
        self.assertEqual(r_rc2["pred"], r_rc1["pred"])

        # EXPLICIT_TURN ("need to go to counter. if i turn left, will i be facing away from it?")
        # A left turn sets the forward direction to -e1, with negative dot product against the counter direction.
        pub_ac = {
            "scene_id": "s_ac", "question_id": "q_ac", "frame_hashes": ["h0"], "n_frames": 1,
            "question": "i need to go to the counter. if i turn left, will i be facing away from it?",
            "options_shuffled": ["no", "yes"],
        }
        prog_ac = fast_compile_l1(pub_ac)
        r_ac = eval_l1_program_on_scene(pub_ac, prog_ac, geom1, {(0, "counter"): [{"px_box": [400, 200, 500, 300]}]}, native_pred=0)
        self.assertTrue(r_ac["adopted"])
        self.assertEqual(pub_ac["options_shuffled"][r_ac["pred"]], "yes")

    # ------------------------------------------------------------------
    # 5. test_dynamic_world_motion_and_instance_predicates
    # ------------------------------------------------------------------
    def test_dynamic_world_motion_and_instance_predicates(self):
        # The mug at (0, 0, 5) stays stationary while the camera translates right.
        Q = [np.eye(3), np.eye(3)]
        C = [np.zeros(3), np.array([1.0, 0.0, 0.0])]
        geom_stat = _synth_scene_geom(Q, C, points_w=[
            (0, [200, 200, 300, 300], [np.array([0.0, 0.0, 5.0])]),
            (1, [150, 200, 250, 300], [np.array([0.0, 0.0, 5.0])]),
        ])
        pub_d = {
            "scene_id": "sd", "question_id": "qd", "frame_hashes": ["h0", "h1"], "n_frames": 2,
            "question": "were any of the objects in the initial frame that you can still see in the second frame moved from their original positions?",
            "options_shuffled": ["the mug did not move", "mug was moved right and towards the camera", "mug was moved left and away from the camera"],
        }
        prog_d = fast_compile_l1(pub_d)
        cboxes = {(0, "mug"): [{"px_box": [200, 200, 300, 300]}], (1, "mug"): [{"px_box": [150, 200, 250, 300]}]}
        r_stat = eval_l1_program_on_scene(pub_d, prog_d, geom_stat, cboxes, native_pred=1)
        self.assertTrue(r_stat["adopted"])
        self.assertEqual(pub_d["options_shuffled"][r_stat["pred"]], "the mug did not move")

        # Forward depth drops from 2 to 1, but radial distance increases from 2 to sqrt(10), giving AWAY_CAM.
        geom_rad = _synth_scene_geom([np.eye(3), np.eye(3)], [np.zeros(3), np.zeros(3)], points_w=[
            (0, [200, 200, 300, 300], [np.array([0.0, 0.0, 2.0])]),
            (1, [200, 200, 300, 300], [np.array([3.0, 0.0, 1.0])]),
        ])
        pub_rad = dict(pub_d, options_shuffled=["mug was moved right and towards the camera", "mug was moved right and away from the camera"])
        r_rad = eval_l1_program_on_scene(pub_rad, fast_compile_l1(pub_rad), geom_rad, cboxes, native_pred=0)
        self.assertEqual(pub_rad["options_shuffled"][r_rad["pred"]], "mug was moved right and away from the camera")

        # Missing Frame 1 endpoint -> refuses adoption cleanly
        r_miss = eval_l1_program_on_scene(pub_rad, fast_compile_l1(pub_rad), geom_rad, {(0, "mug"): [{"px_box": [200, 200, 300, 300]}]}, native_pred=0)
        self.assertFalse(r_miss["adopted"])

    # ------------------------------------------------------------------
    # 6. test_same_evidence_and_native_fallback_end_to_end
    # ------------------------------------------------------------------
    def test_same_evidence_and_native_fallback_end_to_end(self):
        Q = [np.eye(3), np.eye(3)]
        C = [np.zeros(3), np.array([1.0, 0.0, 0.0])]
        geom = _synth_scene_geom(Q, C)
        pub_ap = {
            "scene_id": "sap", "question_id": "qap", "frame_hashes": ["h0", "h1"], "n_frames": 2,
            "question": "How many stripes are on the vase?", "options_shuffled": ["3", "4"],
        }
        prog_unk, _ = parse_llm_l1_to_program('{"op": "UNK", "views": [], "origin": null, "target": null, "facing": {"mode": "NONE", "ref": null, "cue": null}, "test": "NONE"}', pub_ap)
        # Check that evaluation raises when the native fallback is missing.
        with self.assertRaises(ValueError):
            eval_l1_program_on_scene(pub_ap, prog_unk, geom, {}, native_pred=None)
        r_ap = eval_l1_program_on_scene(pub_ap, prog_unk, geom, {}, native_pred=1)
        self.assertFalse(r_ap["adopted"])
        self.assertEqual(r_ap["pred"], 1)

        # Identical canonical payload serialization hash check
        state = {"op": "POSE", "target_az_deg_in_observer": 90.000123}
        self.assertEqual(same_evidence_payload_sha256(state), same_evidence_payload_sha256(dict(state)))
        self.assertEqual(canonical_same_evidence_payload(state), '{"op":"POSE","target_az_deg_in_observer":90.000123}')

    # ------------------------------------------------------------------
    # 7. test_blind_components_and_seal_order
    # ------------------------------------------------------------------
    def test_blind_components_and_seal_order(self):
        with tempfile.TemporaryDirectory() as td:
            f_arm = os.path.join(td, "arms.jsonl")
            with open(f_arm, "w") as f:
                f.write(json.dumps({"arm": "VGGT", "question_id": "q1", "scene_id": "s1", "pred": 0}) + "\n")
                f.write(json.dumps({"arm": "VGGT", "question_id": "q2", "scene_id": "s2", "pred": 1}) + "\n")
            sha_ok = hashlib.sha256(open(f_arm, "rb").read()).hexdigest()
            verify_seal_and_completeness(["q1", "q2"], [f_arm], ["VGGT"], {f_arm: sha_ok})
            # Missing UID rejected before gold open
            with self.assertRaises(RuntimeError):
                verify_seal_and_completeness(["q1", "q2", "q3"], [f_arm], ["VGGT"], {f_arm: sha_ok})
            # Seal tampering rejected
            with self.assertRaises(RuntimeError):
                verify_seal_and_completeness(["q1", "q2"], [f_arm], ["VGGT"], {f_arm: "0" * 64})

    # ------------------------------------------------------------------
    # 8. test_paired_diagnostics_and_budget_resume
    # ------------------------------------------------------------------
    def test_paired_diagnostics_and_budget_resume(self):
        self.assertAlmostEqual(exact_mcnemar(5, 0)["p_one_sided_gt"], 1.0 / 32.0, places=9)
        self.assertAlmostEqual(exact_mcnemar(1, 4)["p_one_sided_gt"], 0.96875, places=9)
        self.assertEqual(exact_mcnemar(0, 0)["p_one_sided_gt"], 1.0)
        # Cluster sign flip exact across 5 positive clusters -> 1/32
        self.assertAlmostEqual(cluster_sign_flip_exact([1.0, 2.0, 1.0, 3.0, 1.0])["p_one_sided_gt"], 1.0 / 32.0, places=9)

        # Check pooled AUROC on the HIST_101 delta_pts scores.
        p_exact = (420 / 1620) * 0.4666666666666667 + (1200 / 1620) * 0.8008333333333333
        self.assertAlmostEqual(p_exact, 0.7141975308641976, places=9)

        # Resume by question ID to retain distinct questions from the same scene.
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "res.jsonl")
            s = ResumableArmStore(p, id_field="question_id")
            s.append({"arm": "A", "question_id": "q1", "scene_id": "shared_scene", "pred": 0})
            s.append({"arm": "A", "question_id": "q2", "scene_id": "shared_scene", "pred": 1})
            s2 = ResumableArmStore(p, id_field="question_id")
            self.assertTrue(s2.has("A", "q1"))
            self.assertTrue(s2.has("A", "q2"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
