#!/usr/bin/env python3
"""Extract and evaluate per-frame MapAnything 3D caches (arXiv:2509.13414, Apache-2.0).

Uses the same 518x518 square-padded inputs and pixel-center preprocessing
affines as VGGT-1B and Pi3.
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
from atlas3d_v2.step1a_extract_backbones import (
    downsample_hw,
    estimate_scene_scale,
    preprocess_square_518,
    sample_grid_from_pi3,
)
from atlas3d_v2.stats_v2 import ResumableArmStore, strip_private_fields_whitelist
from atlas3d_v2.step2_core import (
    atomic_request_key,
    canonical_phrase,
    eval_l1_program_on_scene,
    validate_l1_program,
    verify_scene_fusion_contract,
)

DINOV2_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
DINOV2_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def to_mapanything_views(imgs_chw: np.ndarray, torch_mod: Any = None) -> List[Dict[str, Any]]:
    """Convert [S, 3, H, W] float32 in [0, 1] into DINOv2-normalized MapAnything view dicts."""
    if imgs_chw.ndim != 4 or imgs_chw.shape[1] != 3:
        raise ValueError(f"Expected [S, 3, H, W], got {imgs_chw.shape}")
    S, _, H, W = imgs_chw.shape
    normed = (imgs_chw.astype(np.float32) - DINOV2_MEAN) / DINOV2_STD
    views: List[Dict[str, Any]] = []
    for s in range(S):
        arr = normed[s : s + 1]
        img_t = torch_mod.from_numpy(arr.copy()) if torch_mod is not None else arr.copy()
        views.append(
            {
                "img": img_t,
                "true_shape": np.int32([[H, W]]),
                "idx": s,
                "instance": str(s),
                "data_norm_type": ["dinov2"],
            }
        )
    return views


def pack_mapanything_outputs(
    outputs: Sequence[Dict[str, Any]],
    H: int = 518,
    W: int = 518,
    affines: Optional[Sequence[np.ndarray]] = None,
    orig_whs: Optional[Sequence[Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    """Convert MapAnything outputs to the shared .npz cache format.
    Record masked or padded grid points as NaN so scene-scale estimation excludes them.
    """
    if not outputs:
        raise ValueError("Empty MapAnything outputs")

    def _to_np(x: Any) -> np.ndarray:
        if hasattr(x, "detach"):
            return x.detach().float().cpu().numpy()
        return np.asarray(x)

    Qs, Cs, Ks = [], [], []
    pts_w_list, pts_c_list, depth_list, conf_list = [], [], [], []
    yy_full, xx_full = np.mgrid[0:H, 0:W]

    for s, pred in enumerate(outputs):
        pose = _to_np(pred["camera_poses"])[0].astype(np.float64)
        if pose.shape != (4, 4):
            raise ValueError(f"Unexpected camera_poses shape {pose.shape}")
        Qs.append(pose[:3, :3])
        Cs.append(pose[:3, 3])
        K = _to_np(pred["intrinsics"])[0].astype(np.float64)
        Ks.append(K)

        pw = _to_np(pred["pts3d"])[0].astype(np.float32)
        pc = _to_np(pred["pts3d_cam"])[0].astype(np.float32)
        dz = _to_np(pred["depth_z"])[0]
        if dz.ndim == 3 and dz.shape[-1] == 1:
            dz = dz[..., 0]
        dz = dz.astype(np.float32)

        cf = _to_np(pred["conf"])[0].astype(np.float32)
        if "mask" in pred and pred["mask"] is not None:
            mk = _to_np(pred["mask"])[0]
            if mk.ndim == 3 and mk.shape[-1] == 1:
                mk = mk[..., 0]
            mk_b = mk.astype(bool)
        else:
            mk_b = np.ones_like(cf, dtype=bool)

        in_orig = np.ones((H, W), dtype=bool)
        if affines is not None and orig_whs is not None:
            A = np.asarray(affines[s], dtype=np.float64)
            ow, oh = int(orig_whs[s][0]), int(orig_whs[s][1])
            p0 = A @ np.array([-0.5, -0.5, 1.0], dtype=np.float64)
            p1 = A @ np.array([ow - 0.5, oh - 0.5, 1.0], dtype=np.float64)
            xmin, xmax = min(p0[0], p1[0]), max(p0[0], p1[0])
            ymin, ymax = min(p0[1], p1[1]), max(p0[1], p1[1])
            in_orig = (xx_full >= xmin) & (xx_full <= xmax) & (yy_full >= ymin) & (yy_full <= ymax)

        valid = (
            mk_b
            & in_orig
            & np.isfinite(cf)
            & np.all(np.isfinite(pc), axis=-1)
            & np.all(np.isfinite(pw), axis=-1)
            & np.isfinite(dz)
            & (dz > 1e-4)
        )
        cf_eff = np.where(valid, np.maximum(cf, 0.0), 0.0).astype(np.float32)

        # Mark masked world points as NaN to exclude them from scene-scale estimation.
        pts_w_list.append(np.where(valid[..., None], pw, np.nan).astype(np.float32))
        pts_c_list.append(np.where(valid[..., None], pc, 0.0).astype(np.float32))
        depth_list.append(np.where(valid, dz, 0.0).astype(np.float32))
        conf_list.append(cf_eff)

    Q_arr = np.stack(Qs, axis=0)
    C_arr = np.stack(Cs, axis=0)
    K_arr = np.stack(Ks, axis=0)
    world_np = np.stack(pts_w_list, axis=0)
    local_np = np.stack(pts_c_list, axis=0)
    depth_np = np.stack(depth_list, axis=0)
    conf_np = np.stack(conf_list, axis=0)

    g_pts, g_conf = sample_grid_from_pi3(world_np, conf_np)
    return {
        "Q_c2w": Q_arr,
        "C_w": C_arr,
        "K": K_arr,
        "pinhole_status": "EXPLICIT_K",
        "depth_128": downsample_hw(depth_np, 128).astype(np.float16),
        "local_pts_128": downsample_hw(local_np, 128).astype(np.float16),
        "conf_128": downsample_hw(conf_np, 128).astype(np.float16),
        "grid_pts": g_pts,
        "grid_conf": g_conf,
        "scene_scale": estimate_scene_scale(g_pts, g_conf),
    }


class MapAnythingRunner:
    def __init__(self, backend: str, model_dir: str, repo_dir: str):
        self.backend = backend
        self.device = "cpu"
        self.torch = None
        self.model = None
        self.load_sec = 0.0
        t0 = time.time()
        if backend == "mock":
            self.load_sec = time.time() - t0
            return

        import torch

        if torch.cuda.is_available():
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            torch.empty((1,), device="cuda")  # Initialize the CUDA context before loading model weights.
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        sys.path.insert(0, repo_dir)
        from mapanything.models import MapAnything

        self.model = MapAnything.from_pretrained(model_dir, local_files_only=True).to(self.device).eval()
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

    def infer(
        self,
        imgs_chw: np.ndarray,
        affines: Optional[Sequence[np.ndarray]] = None,
        orig_whs: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> Dict[str, Any]:
        S, _, H, W = imgs_chw.shape
        if self.backend == "mock":
            ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
            fx, fy, cx, cy = 480.0, 480.0, W * 0.5, H * 0.5
            outputs = []
            for s in range(S):
                ang = 0.35 * s - 0.02 * s
                Q = np.array([[math.cos(ang), 0.0, math.sin(ang)], [0.0, 1.0, 0.0], [-math.sin(ang), 0.0, math.cos(ang)]], dtype=np.float64)
                C = np.array([0.22 * s, 0.0, 0.38 * s], dtype=np.float64)
                pose = np.eye(4, dtype=np.float64)
                pose[:3, :3] = Q
                pose[:3, 3] = C
                K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
                Z = 2.6 + 0.001 * xs + 0.001 * ys + 0.1 * s
                Xc = np.stack([(xs - cx) * Z / fx, (ys - cy) * Z / fy, Z], axis=-1)
                Xw = np.einsum("ij,hwj->hwi", Q.astype(np.float32), Xc) + C.astype(np.float32)
                outputs.append(
                    {
                        "camera_poses": pose[None],
                        "intrinsics": K[None],
                        "pts3d": Xw[None],
                        "pts3d_cam": Xc[None],
                        "depth_z": Z[None, ..., None],
                        "conf": np.ones((1, H, W), dtype=np.float32) * 1.5,
                        "mask": np.ones((1, H, W, 1), dtype=bool),
                    }
                )
            return pack_mapanything_outputs(outputs, H=H, W=W, affines=affines, orig_whs=orig_whs)

        views = to_mapanything_views(imgs_chw, torch_mod=self.torch)
        with self.torch.inference_mode():
            outputs = self.model.infer(
                views,
                memory_efficient_inference=False,
                use_amp=True,
                amp_dtype="bf16",
                apply_mask=True,
                mask_edges=False,
                apply_confidence_mask=False,
            )
        return pack_mapanything_outputs(outputs, H=H, W=W, affines=affines, orig_whs=orig_whs)


def cmd_extract(args):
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
    seen_meta: Dict[str, Tuple[List[str], int, str]] = {}
    for p in args.manifests:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    sid = rec["scene_id"]
                    fhs = list(rec["frame_hashes"])
                    nf = int(rec["n_frames"])
                    if sid in seen_meta:
                        prev_fhs, prev_nf, prev_p = seen_meta[sid]
                        if prev_fhs != fhs or prev_nf != nf:
                            raise ValueError(
                                f"Conflicting scene_id={sid} between {prev_p} ({prev_nf}, {prev_fhs}) and {p} ({nf}, {fhs})"
                            )
                        continue
                    seen_meta[sid] = (fhs, nf, p)
                    records.append(rec)
    if args.max_scenes > 0:
        records = records[: args.max_scenes]

    runner = MapAnythingRunner(args.backend, args.model_dir, args.repo_dir)
    lat_pre, lat_gpu, lat_io, lat_e2e = [], [], [], []
    summary = {}
    t_wall0 = time.time()

    for idx, rec in enumerate(records):
        sid = rec["scene_id"]
        out_npz = os.path.join(npz_dir, f"{sid}.npz")
        if os.path.exists(out_npz) and not args.overwrite:
            try:
                with np.load(out_npz, allow_pickle=False) as z:
                    if list(z["frame_hashes"]) == list(rec["frame_hashes"]) and int(z["orig_wh"].shape[0]) == int(rec["n_frames"]):
                        continue
            except Exception:
                pass
        t0 = time.time()
        imgs = loader.load_images(rec)
        imgs_chw, affines, orig_whs = preprocess_square_518(imgs, target_size=518)
        t1 = time.time()

        if runner.torch is not None and runner.device == "cuda":
            runner.torch.cuda.synchronize()
        out = runner.infer(imgs_chw, affines=affines, orig_whs=orig_whs)
        if runner.torch is not None and runner.device == "cuda":
            runner.torch.cuda.synchronize()
        t2 = time.time()

        tmp_npz = f"{out_npz}.tmp.{os.getpid()}.npz"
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
            print(f"[mapanything] {idx+1}/{len(records)} scenes | mean_gpu={np.mean(lat_gpu):.3f}s | vram={runner.vram_stats_mib()}", flush=True)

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
        "backbone": "mapanything",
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
    print(f"[mapanything DONE] {json.dumps(meta)}", flush=True)


def cmd_eval_cpu(args):
    """Evaluate MapAnything geometry with cached query programs and 2D grounding boxes."""
    from collections import defaultdict

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.manifest, "r", encoding="utf-8") as f:
        recs = [json.loads(l) for l in f if l.strip()]
    if args.max_scenes > 0:
        recs = recs[: args.max_scenes]
    with open(args.compile_file, "r", encoding="utf-8") as f:
        comps = {r["question_id"]: r for r in map(json.loads, f)}
    with open(args.native_qwen, "r", encoding="utf-8") as f:
        fq = json.load(f)
        fq_map = fq.get("by_qid", fq)
    fg_map = {}
    if args.native_gemma:
        if not os.path.exists(args.native_gemma):
            raise FileNotFoundError(f"Missing native_gemma file: {args.native_gemma}")
        with open(args.native_gemma, "r", encoding="utf-8") as f:
            fg = json.load(f)
            fg_map = fg.get("by_qid", fg)

    if not args.atomic_caches:
        raise ValueError("At least one --atomic-caches file is required")
    box_cache: Dict[str, Dict[str, Any]] = {}
    for p in args.atomic_caches:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing atomic cache file: {p}")
        with open(p, "r", encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    r = json.loads(l)
                    box_cache[r["req_key"]] = r

    from atlas3d_v2.step2_pipeline import required_grounding_requests

    out_path = os.path.join(args.out_dir, f"mapanything_arms_cpu_{args.split}.jsonl")
    tmp_path = f"{out_path}.tmp.{os.getpid()}"
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    store = ResumableArmStore(tmp_path, id_field="question_id")

    for rec in recs:
        pub = strip_private_fields_whitelist(rec)
        qid = pub["question_id"]
        sid = pub["scene_id"]
        if qid not in comps:
            raise KeyError(f"Missing compile_file record for {qid}")
        comp_rec = comps[qid]
        if comp_rec.get("scene_id") != sid or int(comp_rec.get("n_frames", -1)) != int(pub["n_frames"]):
            raise ValueError(f"Compile record metadata mismatch for {qid}")
        prog = comp_rec["program"]
        ok_prog, why_prog = validate_l1_program(prog, pub)
        if not ok_prog:
            raise ValueError(f"Invalid compiled L1 program for {qid}: {why_prog}")

        npz_p = os.path.join(args.mapanything_dir, "scenes", f"{sid}.npz")
        if not os.path.exists(npz_p):
            raise FileNotFoundError(f"Missing MapAnything scene cache: {npz_p}")
        with np.load(npz_p, allow_pickle=False) as z:
            gm = {k: z[k] for k in z.files}
        gm["scene_scale"] = float(gm["scene_scale"][0])
        gm["frame_hashes"] = [str(x) for x in gm["frame_hashes"]]
        if gm["frame_hashes"] != list(pub["frame_hashes"]):
            raise ValueError(f"Frame hash mismatch between manifest and MapAnything cache for {sid}")

        def _cmap(family: str):
            cmap = defaultdict(list)
            obs = [{"frame_hash": gm["frame_hashes"][f], "orig_wh": tuple(int(x) for x in gm["orig_wh"][f])} for f in range(int(pub["n_frames"]))]
            if prog.get("op") in ("SECTOR", "DIST", "DYN"):
                for f_idx, ph in required_grounding_requests(pub, prog):
                    fh = pub["frame_hashes"][f_idx]
                    rk = atomic_request_key(fh, ph, family)
                    if rk not in box_cache:
                        raise KeyError(f"Missing required atomic grounding key {rk} ({family}, frame={f_idx}, phrase={ph!r}) for {qid}")
                    gr = box_cache[rk]
                    expected_wh = tuple(int(x) for x in gm["orig_wh"][f_idx])
                    gr_family = gr.get("adapter_family") or gr.get("family")
                    if gr_family != family or gr.get("frame_hash") != fh or tuple(int(x) for x in gr["orig_wh"]) != expected_wh:
                        raise ValueError(f"Atomic grounding cache integrity mismatch on {rk} for {qid}")
                    obs[f_idx] = {"frame_hash": gr["frame_hash"], "orig_wh": tuple(int(x) for x in gr["orig_wh"])}
                    if gr["status"] in ("FOUND", "MULTIPLE_CANDIDATES"):
                        for pb in gr["px_boxes"]:
                            cmap[(f_idx, canonical_phrase(ph))].append({"px_box": pb})
            return cmap, obs

        if qid not in fq_map:
            raise KeyError(f"Missing native_qwen prediction for {qid}")
        nat_q = int(fq_map[qid])
        c_q, obs_q = _cmap("qwen")
        verify_scene_fusion_contract(pub["frame_hashes"], obs_q, gm)
        r_mq = eval_l1_program_on_scene(pub, prog, gm, c_q, native_pred=nat_q)
        store.append({"arm": "MAPANYTHING_QWEN_BOX", "question_id": qid, "scene_id": sid, **r_mq})

        if fg_map:
            if qid not in fg_map:
                raise KeyError(f"Missing native_gemma prediction for {qid}")
            nat_g = int(fg_map[qid])
            r_mgs = eval_l1_program_on_scene(pub, prog, gm, c_q, native_pred=nat_g)
            store.append({"arm": "MAPANYTHING_GEMMA_SHARED_BOX", "question_id": qid, "scene_id": sid, **r_mgs})
            c_g, obs_g = _cmap("gemma3")
            verify_scene_fusion_contract(pub["frame_hashes"], obs_g, gm)
            r_mgo = eval_l1_program_on_scene(pub, prog, gm, c_g, native_pred=nat_g)
            store.append({"arm": "MAPANYTHING_GEMMA_OWN_BOX", "question_id": qid, "scene_id": sid, **r_mgo})

    os.replace(tmp_path, out_path)
    print(f"[mapanything eval-cpu {args.split}] wrote {out_path}", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("extract")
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

    pv = sub.add_parser("eval-cpu")
    pv.add_argument("--split", required=True)
    pv.add_argument("--manifest", required=True)
    pv.add_argument("--compile-file", required=True)
    pv.add_argument("--atomic-caches", nargs="+", required=True)
    pv.add_argument("--mapanything-dir", required=True)
    pv.add_argument("--native-qwen", required=True)
    pv.add_argument("--native-gemma", default="")
    pv.add_argument("--out-dir", required=True)
    pv.add_argument("--max-scenes", type=int, default=0)

    args = p.parse_args()
    if args.cmd == "extract":
        cmd_extract(args)
    else:
        cmd_eval_cpu(args)


if __name__ == "__main__":
    main()
