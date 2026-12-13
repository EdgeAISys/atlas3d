#!/usr/bin/env python3
"""Extract per-frame 3D caches for VGGT-1B and Pi3 on shared 518x518
square-padded RGB inputs, and measure cross-backbone Sim(3) disagreement.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from atlas3d.image_loader import MultiSourceImageLoader
from atlas3d_v2.so3_operators import (
    build_pixel_center_affine,
    c2w_to_w2c,
    cross_backbone_disagreement,
    fit_pinhole_from_local_points,
    fuse_dual_poses,
    w2c_to_c2w,
)
from atlas3d_v2.stats_v2 import nearest_rank_quantile


def preprocess_square_518(imgs: Sequence[Image.Image], target_size: int = 518) -> Tuple[np.ndarray, List[np.ndarray], List[Tuple[int, int]]]:
    """Square-pad and resize images to the 518x518 input grid shared by VGGT-1B and Pi3.
    Returns:
      imgs_chw: float32 [S, 3, 518, 518] in [0, 1]
      affines: exact pixel-center 3x3 affines orig -> 518 grid
      orig_whs: list of (orig_w, orig_h)
    """
    arrs, affines, whs = [], [], []
    for im in imgs:
        im_rgb = im.convert("RGB")
        w, h = im_rgb.size
        whs.append((w, h))
        max_dim = max(w, h)
        left = (max_dim - w) // 2
        top = (max_dim - h) // 2
        scale = target_size / float(max_dim)
        sq = Image.new("RGB", (max_dim, max_dim), (0, 0, 0))
        sq.paste(im_rgb, (left, top))
        sq = sq.resize((target_size, target_size), Image.Resampling.BICUBIC)
        a = np.asarray(sq, dtype=np.float32) / 255.0
        arrs.append(np.transpose(a, (2, 0, 1)))
        A = build_pixel_center_affine(
            orig_w=w,
            orig_h=h,
            model_w=target_size,
            model_h=target_size,
            pad_left=left * scale,
            pad_top=top * scale,
            scaled_w=w * scale,
            scaled_h=h * scale,
        )
        affines.append(A)
    return np.stack(arrs, axis=0), affines, whs


def downsample_hw(arr: np.ndarray, out_hw: int = 128) -> np.ndarray:
    """Nearest/strided deterministic downsample of [S, H, W, ...] to [S, out_hw, out_hw, ...]."""
    H, W = arr.shape[1], arr.shape[2]
    ys = np.linspace(0, H - 1, out_hw).round().astype(np.int64)
    xs = np.linspace(0, W - 1, out_hw).round().astype(np.int64)
    return arr[:, ys][:, :, xs]


def sample_grid_from_vggt(
    depth_shw: np.ndarray,
    conf_shw: np.ndarray,
    K_s33: np.ndarray,
    Q_s33: np.ndarray,
    C_s3: np.ndarray,
    grid_n: int = 16,
    margin: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray]:
    """Lift uniform 16x16 pixel grid in 518x518 space into VGGT world coords [S, grid_n, grid_n, 3]."""
    S, H, W = depth_shw.shape
    ys = np.linspace(H * margin, H * (1.0 - margin), grid_n)
    xs = np.linspace(W * margin, W * (1.0 - margin), grid_n)
    pts_out = np.zeros((S, grid_n, grid_n, 3), dtype=np.float32)
    conf_out = np.zeros((S, grid_n, grid_n), dtype=np.float32)
    for s in range(S):
        K_inv = np.linalg.inv(K_s33[s].astype(np.float64))
        Qs = Q_s33[s].astype(np.float64)
        Cs = C_s3[s].astype(np.float64)
        for iy, y in enumerate(ys):
            py = int(round(y))
            for ix, x in enumerate(xs):
                px = int(round(x))
                z = float(depth_shw[s, py, px])
                c = float(conf_shw[s, py, px])
                if not math.isfinite(z) or z <= 1e-4:
                    z, c = 1.0, 0.0
                ray = K_inv @ np.array([x, y, 1.0], dtype=np.float64)
                Xc = z * ray
                Xw = Qs @ Xc + Cs
                pts_out[s, iy, ix] = Xw.astype(np.float32)
                conf_out[s, iy, ix] = max(0.0, c)
    return pts_out, conf_out


def sample_grid_from_pi3(
    world_pts_shw3: np.ndarray,
    conf_shw: np.ndarray,
    grid_n: int = 16,
    margin: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample exact same 16x16 pixel coordinates in 518x518 space from Pi3 world points."""
    S, H, W, _ = world_pts_shw3.shape
    ys = np.linspace(H * margin, H * (1.0 - margin), grid_n).round().astype(np.int64)
    xs = np.linspace(W * margin, W * (1.0 - margin), grid_n).round().astype(np.int64)
    pts = world_pts_shw3[:, ys][:, :, xs].astype(np.float32)
    cfs = conf_shw[:, ys][:, :, xs].astype(np.float32)
    return pts, cfs


def estimate_scene_scale(grid_pts: np.ndarray, grid_conf: np.ndarray) -> float:
    pts = grid_pts.reshape(-1, 3).astype(np.float64)
    cfs = grid_conf.reshape(-1).astype(np.float64)
    valid = np.all(np.isfinite(pts), axis=-1) & (cfs > 0.05)
    if valid.sum() < 12:
        valid = np.all(np.isfinite(pts), axis=-1)
    if valid.sum() < 4:
        return 1.0
    p = pts[valid]
    med = np.median(p, axis=0)
    rad = float(np.median(np.linalg.norm(p - med, axis=-1)))
    return max(0.05, rad)


class BackboneRunner:
    def __init__(self, backbone: str, backend: str, model_dir: str, repo_dir: str):
        self.backbone = backbone
        self.backend = backend
        self.device = "cpu"
        self.torch = None
        self.load_sec = 0.0
        t0 = time.time()
        if backend == "mock":
            self.load_sec = time.time() - t0
            return

        import torch
        from safetensors.torch import load_file

        if torch.cuda.is_available():
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            torch.empty((1,), device="cuda")
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        sys.path.insert(0, repo_dir)

        if backbone == "vggt":
            from vggt.models.vggt import VGGT
            from vggt.utils.pose_enc import pose_encoding_to_extri_intri

            self.pose_fn = pose_encoding_to_extri_intri
            self.model = VGGT(enable_camera=True, enable_point=False, enable_depth=True, enable_track=False)
            sd = load_file(os.path.join(model_dir, "model.safetensors"))
            missing, unexpected = self.model.load_state_dict(sd, strict=False)
            print(f"[VGGT-1B loaded] missing={len(missing)} unexpected={len(unexpected)}", flush=True)
            self.model.to(self.device).eval()
        elif backbone == "pi3":
            from pi3.models.pi3 import Pi3

            self.model = Pi3()
            sd = load_file(os.path.join(model_dir, "model.safetensors"))
            missing, unexpected = self.model.load_state_dict(sd, strict=True)
            print(f"[Pi3 loaded] missing={len(missing)} unexpected={len(unexpected)}", flush=True)
            self.model.to(self.device).eval()
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        if self.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.load_sec = time.time() - t0

    def vram_stats_mib(self) -> Dict[str, float]:
        if self.torch is None or self.device != "cuda":
            return {"peak_alloc_mib": 0.0, "peak_reserved_mib": 0.0}
        return {
            "peak_alloc_mib": round(float(self.torch.cuda.max_memory_allocated()) / (1024 ** 2), 2),
            "peak_reserved_mib": round(float(self.torch.cuda.max_memory_reserved()) / (1024 ** 2), 2),
        }

    def infer(self, imgs_chw: np.ndarray) -> Dict[str, Any]:
        S, _, H, W = imgs_chw.shape
        if self.backend == "mock":
            Qs, Cs, Ks = [], [], []
            local_pts = np.zeros((S, H, W, 3), dtype=np.float32)
            world_pts = np.zeros((S, H, W, 3), dtype=np.float32)
            depths = np.zeros((S, H, W), dtype=np.float32)
            confs = np.ones((S, H, W), dtype=np.float32) * 0.9
            ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
            fx, fy, cx, cy = 480.0, 480.0, W * 0.5, H * 0.5
            bias = 0.03 if self.backbone == "pi3" else 0.0
            for s in range(S):
                ang = 0.35 * s + bias * s
                Q = np.array([[math.cos(ang), 0.0, math.sin(ang)], [0.0, 1.0, 0.0], [-math.sin(ang), 0.0, math.cos(ang)]], dtype=np.float64)
                C = np.array([0.2 * s, 0.0, 0.4 * s], dtype=np.float64)
                K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
                Z = 2.5 + 0.001 * xs + 0.001 * ys + 0.1 * s
                Xc = np.stack([(xs - cx) * Z / fx, (ys - cy) * Z / fy, Z], axis=-1)
                Xw = np.einsum("ij,hwj->hwi", Q.astype(np.float32), Xc) + C.astype(np.float32)
                Qs.append(Q); Cs.append(C); Ks.append(K)
                depths[s] = Z
                local_pts[s] = Xc
                world_pts[s] = Xw
            Q_arr, C_arr, K_arr = np.stack(Qs), np.stack(Cs), np.stack(Ks)
            g_pts, g_conf = sample_grid_from_pi3(world_pts, confs)
            return {
                "Q_c2w": Q_arr,
                "C_w": C_arr,
                "K": K_arr,
                "pinhole_status": "OK",
                "depth_128": downsample_hw(depths, 128).astype(np.float16),
                "local_pts_128": downsample_hw(local_pts, 128).astype(np.float16),
                "conf_128": downsample_hw(confs, 128).astype(np.float16),
                "grid_pts": g_pts,
                "grid_conf": g_conf,
                "scene_scale": estimate_scene_scale(g_pts, g_conf),
            }

        torch = self.torch
        if self.backbone == "vggt":
            x = torch.from_numpy(imgs_chw).to(self.device)
            with torch.inference_mode():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device == "cuda")):
                    pred = self.model(x)
                extri, intri = self.pose_fn(pred["pose_enc"], (H, W))
            extri_np = extri[0].float().cpu().numpy()  # [S, 3, 4] w2c
            intri_np = intri[0].float().cpu().numpy()  # [S, 3, 3]
            depth_np = pred["depth"][0, ..., 0].float().cpu().numpy()  # [S, H, W]
            conf_np = pred["depth_conf"][0].float().cpu().numpy()  # [S, H, W]

            Qs, Cs = [], []
            for s in range(S):
                Q, C = w2c_to_c2w(extri_np[s, :3, :3], extri_np[s, :3, 3])
                Qs.append(Q); Cs.append(C)
            Q_arr, C_arr = np.stack(Qs), np.stack(Cs)
            g_pts, g_conf = sample_grid_from_vggt(depth_np, conf_np, intri_np, Q_arr, C_arr)
            # Build a 128x128 grid of local points for the common 3D lifting interface.
            d128 = downsample_hw(depth_np, 128)
            c128 = downsample_hw(conf_np, 128)
            ys_128 = np.linspace(0, H - 1, 128)
            xs_128 = np.linspace(0, W - 1, 128)
            yy, xx = np.meshgrid(ys_128, xs_128, indexing="ij")
            lp128 = np.zeros((S, 128, 128, 3), dtype=np.float32)
            for s in range(S):
                K_inv = np.linalg.inv(intri_np[s].astype(np.float64))
                rays = np.stack([xx, yy, np.ones_like(xx)], axis=-1)  # [128, 128, 3]
                rays_c = np.einsum("ij,hwj->hwi", K_inv, rays)
                lp128[s] = (rays_c * d128[s, ..., None]).astype(np.float32)
            return {
                "Q_c2w": Q_arr,
                "C_w": C_arr,
                "K": intri_np.astype(np.float64),
                "pinhole_status": "EXPLICIT_K",
                "depth_128": d128.astype(np.float16),
                "local_pts_128": lp128.astype(np.float16),
                "conf_128": c128.astype(np.float16),
                "grid_pts": g_pts,
                "grid_conf": g_conf,
                "scene_scale": estimate_scene_scale(g_pts, g_conf),
            }

        # Pi3: expects [1, S, 3, H, W] in [0, 1]
        x = torch.from_numpy(imgs_chw[None]).to(self.device)
        with torch.inference_mode():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device == "cuda")):
                res = self.model(x)
        poses_np = res["camera_poses"][0].float().cpu().numpy()  # [S, 4, 4] camera-to-world transforms
        local_np = res["local_points"][0].float().cpu().numpy()  # [S, H, W, 3]
        world_np = res["points"][0].float().cpu().numpy()        # [S, H, W, 3]
        conf_np = torch.sigmoid(res["conf"][0, ..., 0]).float().cpu().numpy()  # [S, H, W] in (0,1)

        Q_arr = poses_np[:, :3, :3].astype(np.float64)
        C_arr = poses_np[:, :3, 3].astype(np.float64)
        # Fit a pinhole model on frame 0 for diagnostics and lift directly from local_pts_128.
        fit0 = fit_pinhole_from_local_points(local_np[0], conf_np[0])
        K_arr = np.repeat(
            (fit0["K"] if fit0["K"] is not None else np.eye(3))[None, ...], S, axis=0
        ).astype(np.float64)
        g_pts, g_conf = sample_grid_from_pi3(world_np, conf_np)
        return {
            "Q_c2w": Q_arr,
            "C_w": C_arr,
            "K": K_arr,
            "pinhole_status": fit0["status"],
            "depth_128": downsample_hw(local_np[..., 2], 128).astype(np.float16),
            "local_pts_128": downsample_hw(local_np, 128).astype(np.float16),
            "conf_128": downsample_hw(conf_np, 128).astype(np.float16),
            "grid_pts": g_pts,
            "grid_conf": g_conf,
            "scene_scale": estimate_scene_scale(g_pts, g_conf),
        }


def run_extract(args):
    os.makedirs(args.out_dir, exist_ok=True)
    npz_dir = os.path.join(args.out_dir, "scenes")
    os.makedirs(npz_dir, exist_ok=True)

    loader = MultiSourceImageLoader(
        mmsi_path=args.mmsi_parquet,
        sat_test_path=args.sat_test_parquet,
        sat_val_path=args.sat_val_parquet,
        treebench_path=args.treebench_tsv,
    )
    records = []
    for p in args.manifests:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    if args.max_scenes > 0:
        records = records[: args.max_scenes]

    runner = BackboneRunner(args.backbone, args.backend, args.model_dir, args.repo_dir)
    lat_pre, lat_gpu, lat_io, lat_e2e = [], [], [], []
    summary = {}
    t_wall0 = time.time()

    for idx, rec in enumerate(records):
        sid = rec["scene_id"]
        out_npz = os.path.join(npz_dir, f"{sid}.npz")
        if os.path.exists(out_npz) and not args.overwrite:
            continue
        t0 = time.time()
        imgs = loader.load_images(rec)
        imgs_chw, affines, orig_whs = preprocess_square_518(imgs, target_size=518)
        t1 = time.time()

        if runner.torch is not None and runner.device == "cuda":
            runner.torch.cuda.synchronize()
        out = runner.infer(imgs_chw)
        if runner.torch is not None and runner.device == "cuda":
            runner.torch.cuda.synchronize()
        t2 = time.time()

        tmp_npz = out_npz + ".tmp.npz"
        np.savez_compressed(
            tmp_npz,
            Q_c2w=out["Q_c2w"].astype(np.float64),
            C_w=out["C_w"].astype(np.float64),
            K=out["K"].astype(np.float64),
            A_preproc=np.stack(affines, axis=0).astype(np.float64),
            orig_wh=np.asarray(orig_whs, dtype=np.int32),
            depth_128=out["depth_128"],
            local_pts_128=out["local_pts_128"],
            conf_128=out["conf_128"],
            grid_pts=out["grid_pts"],
            grid_conf=out["grid_conf"],
            scene_scale=np.asarray([out["scene_scale"]], dtype=np.float64),
            frame_hashes=np.asarray(rec["frame_hashes"]),
        )
        os.replace(tmp_npz, out_npz)
        t3 = time.time()

        lat_pre.append(t1 - t0)
        lat_gpu.append(t2 - t1)
        lat_io.append(t3 - t2)
        lat_e2e.append(t3 - t0)
        summary[sid] = {
            "n_frames": rec["n_frames"],
            "scene_scale": round(float(out["scene_scale"]), 6),
            "pinhole_status": out["pinhole_status"],
            "gpu_sec": round(t2 - t1, 4),
            "e2e_sec": round(t3 - t0, 4),
        }
        if (idx + 1) % 50 == 0 or (idx + 1) == len(records):
            print(
                f"[{args.backbone}] {idx+1}/{len(records)} scenes | mean_gpu={np.mean(lat_gpu):.3f}s | vram={runner.vram_stats_mib()}",
                flush=True,
            )

    def _stats(xs):
        if not xs:
            return {"n": 0}
        a = np.asarray(xs, dtype=np.float64)
        return {
            "n": int(len(a)),
            "mean": round(float(np.mean(a)), 4),
            "p50": round(float(np.percentile(a, 50)), 4),
            "p95": round(float(np.percentile(a, 95)), 4),
            "max": round(float(np.max(a)), 4),
        }

    meta = {
        "backbone": args.backbone,
        "backend": args.backend,
        "pid": os.getpid(),
        "n_scenes": len(records),
        "load_sec": round(runner.load_sec, 3),
        "wall_sec": round(time.time() - t_wall0, 3),
        "vram": runner.vram_stats_mib(),
        "latency_pre_sec": _stats(lat_pre),
        "latency_gpu_sec": _stats(lat_gpu),
        "latency_io_sec": _stats(lat_io),
        "latency_e2e_sec": _stats(lat_e2e),
    }
    with open(os.path.join(args.out_dir, "extract_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    with open(os.path.join(args.out_dir, "extract_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[{args.backbone} DONE] {json.dumps(meta)}", flush=True)


def run_cross_audit(args):
    """Align Pi3 to VGGT per scene and compute cross-backbone disagreement and paired poses.
    Estimate tau_dev_q80 from the 24 multiview development scenes.
    """
    os.makedirs(args.out_dir, exist_ok=True)
    dev_ids = set()
    with open(args.dev_manifest, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                dev_ids.add(json.loads(line)["scene_id"])

    all_recs = []
    for p in args.manifests:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    all_recs.append(json.loads(line))
    if args.max_scenes > 0:
        all_recs = all_recs[: args.max_scenes]

    audit_out = {}
    dev_delta_rots = []
    for rec in all_recs:
        sid = rec["scene_id"]
        vp = os.path.join(args.vggt_dir, "scenes", f"{sid}.npz")
        pp = os.path.join(args.pi3_dir, "scenes", f"{sid}.npz")
        if not (os.path.exists(vp) and os.path.exists(pp)):
            continue
        vz = np.load(vp, allow_pickle=False)
        pz = np.load(pp, allow_pickle=False)

        # Check that cached frames match the manifest hashes.
        if list(vz["frame_hashes"]) != list(pz["frame_hashes"]):
            raise ValueError(f"Frame hash mismatch between VGGT and Pi3 for {sid}")

        Qv, Cv = vz["Q_c2w"], vz["C_w"]
        Qp, Cp = pz["Q_c2w"], pz["C_w"]
        M = len(Qv)
        sc_v = float(vz["scene_scale"][0])

        if M < 2:
            audit_out[sid] = {
                "n_frames": M,
                "status": "SINGLE_VIEW",
                "delta_rot_deg": None,
                "delta_trans_dir_deg": None,
                "delta_trans_mag": None,
                "delta_pts": None,
                "fused": False,
                "dual_Q": Qv.tolist(),
                "dual_C": Cv.tolist(),
            }
            continue

        pts_v = vz["grid_pts"].reshape(-1, 3).astype(np.float64)
        pts_p = pz["grid_pts"].reshape(-1, 3).astype(np.float64)
        cf_v = vz["grid_conf"].reshape(-1).astype(np.float64)
        cf_p = pz["grid_conf"].reshape(-1).astype(np.float64)
        valid = np.all(np.isfinite(pts_v), axis=-1) & np.all(np.isfinite(pts_p), axis=-1)
        idx = np.flatnonzero(valid)
        # Keep the top 70% by joint confidence when enough samples are available.
        if idx.size >= 40:
            joint_c = np.minimum(cf_v[idx] / (np.median(cf_v[idx]) + 1e-6), cf_p[idx] / (np.median(cf_p[idx]) + 1e-6))
            keep = joint_c >= np.percentile(joint_c, 30)
            idx = idx[keep]
        # Deterministic 75% fit / 25% held-out split
        ho_mask = np.zeros(len(idx), dtype=bool)
        ho_mask[3::4] = True
        fit_idx = idx[~ho_mask]
        ho_idx = idx[ho_mask]

        dis = cross_backbone_disagreement(
            [Qv[i] for i in range(M)],
            [Cv[i] for i in range(M)],
            pts_v[fit_idx],
            pts_v[ho_idx],
            [Qp[i] for i in range(M)],
            [Cp[i] for i in range(M)],
            pts_p[fit_idx],
            pts_p[ho_idx],
            scene_scale_a=sc_v,
        )
        fused = fuse_dual_poses(
            [Qv[i] for i in range(M)],
            [Cv[i] for i in range(M)],
            [Qp[i] for i in range(M)],
            [Cp[i] for i in range(M)],
            dis.get("sim3_scale"),
            dis.get("sim3_R"),
            dis.get("sim3_t"),
        )
        audit_out[sid] = {
            "n_frames": M,
            "status": dis["status"],
            "bound_kind": dis["bound_kind"],
            "delta_rot_deg": dis["delta_rot_deg"],
            "delta_trans_dir_deg": dis["delta_trans_dir_deg"],
            "delta_trans_mag": dis["delta_trans_mag"],
            "delta_pts": dis["delta_pts"],
            "sim3_scale": dis.get("sim3_scale"),
            "sim3_R": dis.get("sim3_R"),
            "sim3_t": dis.get("sim3_t"),
            "fused": fused["fused"],
            "fusion_status": fused["status"],
            "dual_Q": [q.tolist() for q in fused["Q_list"]],
            "dual_C": [c.tolist() for c in fused["C_list"]],
        }
        if sid in dev_ids and dis["delta_rot_deg"] is not None:
            dev_delta_rots.append(float(dis["delta_rot_deg"]))

    tau_dev_q80 = nearest_rank_quantile(dev_delta_rots, q=0.80)
    frozen_cfg = {
        "primary_arm": "VGGT_ONLY",
        "all_arms": [
            "VGGT_ONLY",
            "PI3_ONLY",
            "DUAL_UNGATED",
            "FUSED_GATE",
            "SAME_EVIDENCE_VLM",
            "DONOR_PLACEBO_FACTOR",
            "BLIND_RESAMPLE",
            "TEXT_ONLY_BLIND",
        ],
        "tau_source": "dev_24_multiview_nearest_rank_q80",
        "n_dev_multiview_valid": len(dev_delta_rots),
        "tau_dev_q80_deg": tau_dev_q80,
        "gate_rule": "strict_gt_tau_fallback_native",
    }
    cfg_sha = hashlib.sha256(json.dumps(frozen_cfg, sort_keys=True).encode("utf-8")).hexdigest()
    frozen_cfg["config_sha256"] = cfg_sha

    with open(os.path.join(args.out_dir, "cross_audit_cache.json"), "w", encoding="utf-8") as f:
        json.dump(audit_out, f)
    with open(os.path.join(args.out_dir, "frozen_step1b_config.json"), "w", encoding="utf-8") as f:
        json.dump(frozen_cfg, f, indent=2)
    print(f"[CROSS-AUDIT DONE] scenes={len(audit_out)} dev_mv={len(dev_delta_rots)} tau_dev_q80_deg={tau_dev_q80} sha={cfg_sha[:12]}", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("extract")
    pe.add_argument("--backbone", choices=["vggt", "pi3"], required=True)
    pe.add_argument("--backend", choices=["real", "mock"], default="real")
    pe.add_argument("--model-dir", required=True)
    pe.add_argument("--repo-dir", required=True)
    pe.add_argument("--manifests", nargs="+", required=True)
    pe.add_argument("--mmsi-parquet", required=True)
    pe.add_argument("--sat-test-parquet", required=True)
    pe.add_argument("--sat-val-parquet", required=True)
    pe.add_argument("--treebench-tsv", required=True)
    pe.add_argument("--out-dir", required=True)
    pe.add_argument("--max-scenes", type=int, default=0)
    pe.add_argument("--overwrite", action="store_true")

    pa = sub.add_parser("cross-audit")
    pa.add_argument("--vggt-dir", required=True)
    pa.add_argument("--pi3-dir", required=True)
    pa.add_argument("--dev-manifest", required=True)
    pa.add_argument("--manifests", nargs="+", required=True)
    pa.add_argument("--out-dir", required=True)
    pa.add_argument("--max-scenes", type=int, default=0)

    args = p.parse_args()
    if args.cmd == "extract":
        run_extract(args)
    else:
        run_cross_audit(args)


if __name__ == "__main__":
    main()
