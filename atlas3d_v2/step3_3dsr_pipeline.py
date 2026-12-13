#!/usr/bin/env python3
"""Run and score the single-view 3DSRBench evaluation.

Validate cache identities when resuming or merging shards. Match
same-evidence controls by backbone and verify the prediction seal and
question coverage before opening gold labels.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from atlas3d_v2.step1a_extract_backbones import BackboneRunner, preprocess_square_518
from atlas3d_v2.step1a_mapanything import MapAnythingRunner
from atlas3d_v2.step1b_factorized_eval import ResumableArmStore, load_jsonl, resize_max_pixels
from atlas3d_v2.step2_core import bbox_1000_to_orig_px
from atlas3d_v2.step3_3dsr_adapter import (
    HEADING_CHOICES,
    HEADING_CODES,
    OPTION_LETTERS_9,
    REGIME2_OPS,
    atomic_3dsr_req_key,
    canonical_entity_key,
    compile_3dsr_l1,
    compute_3dsr_circular_report,
    solve_3dsr_question,
    strip_3dsr_public_whitelist,
    validate_l1_3dsr_program,
)
from atlas3d_v2.step3_pipeline import (
    _grounding_prompt,
    _prompt_ver_for_family,
    generate_overlapping_tiles_2x2,
    map_tile_box_to_orig_px,
    nms_boxes_xyxy,
    parse_atomic_bbox_response_v3,
)

CROP_HEADING_PROMPT_VER = "crop_heading_v1"
VLM_CONTROL_PROMPT_VER = "vlm_mc_v1"


def _model_tag(model_dir: str, backend: str) -> str:
    if backend == "mock":
        return "mock"
    cfg = os.path.join(model_dir, "config.json")
    cfg_h = "nocfg"
    if os.path.isfile(cfg):
        with open(cfg, "rb") as f:
            cfg_h = hashlib.sha256(f.read()).hexdigest()[:10]
    base = os.path.basename(os.path.abspath(model_dir))
    return f"{backend}:{base}:{cfg_h}"


def _read_jsonl_bytes(raw: bytes) -> List[Dict[str, Any]]:
    rows = []
    for line in raw.decode("utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def _merge_shard_jsonl(
    paths: Sequence[str],
    expected_prompt_ver: Optional[str] = None,
    expected_model_tag: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    merged: Dict[str, Dict[str, Any]] = {}
    for p in paths:
        if not p or not os.path.exists(p):
            continue
        for r in load_jsonl(p):
            if expected_prompt_ver is not None and r.get("prompt_ver") != expected_prompt_ver:
                continue
            if expected_model_tag is not None and r.get("model_tag") != expected_model_tag:
                continue
            merged[str(r.get("req_key", r.get("question_id")))] = r
    return merged


def _shard_keep(key: str, shard_idx: int, num_shards: int) -> bool:
    if num_shards <= 1:
        return True
    h = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
    return (h % num_shards) == shard_idx


def _atomic_append_jsonl(path: str, rec: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _box_signature(px_box: Sequence[float]) -> str:
    return ",".join(f"{float(v):.4f}" for v in px_box)


def _prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def _parse_sha256_seal(seal_path: str) -> Dict[str, str]:
    """Parse standard sha256sum file into {basename_or_normpath: hex_digest}."""
    if not seal_path or not os.path.isfile(seal_path):
        raise RuntimeError(f"Missing seal file: {seal_path}")
    seal_dir = os.path.dirname(os.path.abspath(seal_path))
    mapping: Dict[str, str] = {}
    with open(seal_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            parts = s.split(None, 1)
            if len(parts) != 2 or len(parts[0]) != 64:
                raise RuntimeError(f"Malformed seal entry in {seal_path}: {s}")
            digest, rel = parts[0].lower(), parts[1].strip()
            if rel.startswith("*"):
                rel = rel[1:].strip()
            abs_p = os.path.normpath(os.path.join(seal_dir, rel) if not os.path.isabs(rel) else rel)
            mapping[abs_p] = digest
    return mapping


def _read_and_verify_sealed_file(path: str, seal_map: Optional[Dict[str, str]]) -> bytes:
    """Read a sealed file once and return those bytes if its digest matches seal_map."""
    abs_p = os.path.normpath(os.path.abspath(path))
    with open(abs_p, "rb") as f:
        raw = f.read()
    if seal_map is not None:
        if abs_p not in seal_map:
            raise RuntimeError(f"Unsealed input file rejected by scorer: {abs_p}")
        got = hashlib.sha256(raw).hexdigest().lower()
        if got != seal_map[abs_p]:
            raise RuntimeError(f"Seal checksum mismatch for {abs_p}: expected={seal_map[abs_p]} got={got}")
    return raw


class Worker3DSR:
    """Supports Qwen3-VL-4B and Gemma-3-4B-IT with A..I single-token MC logits + JSON generation."""

    def __init__(self, family: str, backend: str, model_dir: str):
        self.family = family
        self.backend = backend
        self.torch = None
        self.model = None
        self.processor = None
        self.load_sec = 0.0
        t0 = time.time()
        if backend == "mock":
            self.load_sec = time.time() - t0
            return

        import torch
        from transformers import AutoProcessor

        if torch.cuda.is_available():
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            torch.empty((1,), device="cuda")
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_dir)
        if family == "qwen":
            from transformers import Qwen3VLForConditionalGeneration

            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_dir, torch_dtype=torch.bfloat16, device_map="cuda"
            ).eval()
        elif family == "gemma3":
            from transformers import Gemma3ForConditionalGeneration

            if hasattr(self.processor, "image_processor") and hasattr(self.processor.image_processor, "do_pan_and_scan"):
                self.processor.image_processor.do_pan_and_scan = False
            self.model = Gemma3ForConditionalGeneration.from_pretrained(
                model_dir, torch_dtype=torch.bfloat16, device_map="cuda"
            ).eval()
        else:
            raise ValueError(f"Unknown family: {family}")

        tok = self.processor.tokenizer
        self.letter_token_ids = {}
        for L in OPTION_LETTERS_9:
            ids = tok.encode(L, add_special_tokens=False)
            assert len(ids) == 1, f"Option letter {L} is not single-token: {ids}"
            self.letter_token_ids[L] = ids[0]
        assert len(set(self.letter_token_ids.values())) == len(OPTION_LETTERS_9)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.load_sec = time.time() - t0

    def vram_stats_mib(self) -> Dict[str, float]:
        if self.torch is None or not self.torch.cuda.is_available():
            return {"peak_alloc_mib": 0.0, "peak_reserved_mib": 0.0}
        return {
            "peak_alloc_mib": round(float(self.torch.cuda.max_memory_allocated()) / (1024 ** 2), 2),
            "peak_reserved_mib": round(float(self.torch.cuda.max_memory_reserved()) / (1024 ** 2), 2),
        }

    def _prepare_inputs(self, imgs: Sequence[Image.Image], prompt: str, max_px: int):
        content = []
        pil_imgs = []
        for im in imgs:
            im_s = resize_max_pixels(im.convert("RGB"), max_pixels=max_px)
            pil_imgs.append(im_s)
            content.append({"type": "image", "image": im_s})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        if self.family == "gemma3":
            return self.processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
            ).to(self.model.device)
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.processor(
            text=[text], images=pil_imgs if pil_imgs else None, return_tensors="pt", padding=True
        ).to(self.model.device)

    def generate(self, imgs: Sequence[Image.Image], prompt: str, max_new_tokens: int = 96, max_px: int = 360000) -> str:
        if self.backend == "mock":
            m = re.search(r'(?:Locate|Detect)\s+"([^"]+)"', prompt)
            lbl = m.group(1) if m else "object"
            if '"box_2d"' in prompt:
                return json.dumps([{"box_2d": [200, 200, 700, 700], "label": lbl}])
            return json.dumps([{"bbox_2d": [200, 200, 700, 700], "label": lbl}])
        inputs = self._prepare_inputs(imgs, prompt, max_px=max_px)
        with self.torch.inference_mode():
            out_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen = out_ids[0, inputs["input_ids"].shape[1] :]
        return self.processor.decode(gen, skip_special_tokens=True).strip()

    def score_mc(self, imgs: Sequence[Image.Image], prompt: str, n_opts: int, max_px: int = 240000) -> Tuple[int, List[float]]:
        if self.backend == "mock":
            return 0, [1.0] + [0.0] * (n_opts - 1)
        inputs = self._prepare_inputs(imgs, prompt, max_px=max_px)
        with self.torch.inference_mode():
            logits = self.model(**inputs).logits[0, -1]
        vals = [float(logits[self.letter_token_ids[L]].item()) for L in OPTION_LETTERS_9[:n_opts]]
        return int(np.argmax(vals)), vals


def cmd_compile_l1(args):
    os.makedirs(args.out_dir, exist_ok=True)
    recs = load_jsonl(args.manifest)
    if args.max_scenes > 0:
        recs = recs[: args.max_scenes]
    out_path = os.path.join(args.out_dir, "compile_l1_3dsr.jsonl")
    tmp_path = f"{out_path}.tmp.{os.getpid()}"
    op_counts = Counter()
    with open(tmp_path, "w", encoding="utf-8") as f:
        for rec in recs:
            pub = strip_3dsr_public_whitelist(rec)
            prog = compile_3dsr_l1(pub)
            if not validate_l1_3dsr_program(prog):
                raise RuntimeError(f"Invalid compiled AST for {pub['question_id']}: {prog}")
            op_counts[prog["op"]] += 1
            f.write(
                json.dumps(
                    {
                        "question_id": pub["question_id"],
                        "base_qid": pub["base_qid"],
                        "scene_id": pub["scene_id"],
                        "program": prog,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    os.replace(tmp_path, out_path)
    print(f"[3dsr compile-l1] total={len(recs)} ops={dict(op_counts)}", flush=True)


def cmd_extract_backbones(args):
    os.makedirs(args.out_dir, exist_ok=True)
    npz_dir = os.path.join(args.out_dir, "scenes")
    os.makedirs(npz_dir, exist_ok=True)

    recs = load_jsonl(args.manifest)
    scenes: Dict[str, Dict[str, Any]] = {}
    for r in recs:
        pub = strip_3dsr_public_whitelist(r)
        sid = pub["scene_id"]
        if sid not in scenes:
            scenes[sid] = pub
    todo = [
        (sid, pub)
        for sid, pub in sorted(scenes.items())
        if _shard_keep(sid, args.shard_idx, args.num_shards)
        and not os.path.exists(os.path.join(npz_dir, f"{sid}.npz"))
    ]
    print(
        f"[3dsr extract {args.backbone}] total_scenes={len(scenes)} shard={args.shard_idx}/{args.num_shards} pending={len(todo)}",
        flush=True,
    )
    if not todo:
        return

    if args.backbone in ("vggt", "pi3"):
        runner = BackboneRunner(args.backbone, args.backend, args.model_dir, args.repo_dir)
    elif args.backbone == "mapanything":
        runner = MapAnythingRunner(args.backend, args.model_dir, args.repo_dir)
    else:
        raise ValueError(f"Unsupported backbone: {args.backbone}")

    t0 = time.time()
    for idx, (sid, pub) in enumerate(todo):
        img_path = os.path.join(args.image_root, pub["image_paths"][0])
        with Image.open(img_path) as im:
            im_rgb = im.convert("RGB")
            imgs_chw, affines, whs = preprocess_square_518([im_rgb])
        if args.backbone == "mapanything":
            out = runner.infer(imgs_chw, affines=affines, orig_whs=whs)
        else:
            out = runner.infer(imgs_chw)
        out["A_preproc"] = np.stack(affines, axis=0)
        out["orig_wh"] = np.asarray(whs, dtype=np.int32)
        out["frame_hashes"] = np.asarray(pub["frame_hashes"])
        dst = os.path.join(npz_dir, f"{sid}.npz")
        tmp = os.path.join(npz_dir, f".tmp_{os.getpid()}_{sid}.npz")
        np.savez_compressed(tmp, **out)
        os.replace(tmp, dst)
        if (idx + 1) % 200 == 0 or (idx + 1) == len(todo):
            print(
                f"[3dsr extract {args.backbone} s{args.shard_idx}] {idx+1}/{len(todo)} elapsed={time.time()-t0:.1f}s vram={runner.vram_stats_mib()}",
                flush=True,
            )


def cmd_ground_atomic(args):
    os.makedirs(args.out_dir, exist_ok=True)
    pver = _prompt_ver_for_family(args.family)
    mtag = _model_tag(args.model_dir, args.backend)
    tiled_policy = "tiled2x2" if args.enable_tiled_retry else "single"
    suffix = f"_s{args.shard_idx}" if args.num_shards > 1 else ""
    cache_path = os.path.join(args.out_dir, f"atomic_ground_{args.family}{suffix}.jsonl")

    done_keys = set()
    for p in list(args.existing_caches or []) + [cache_path]:
        if p and os.path.exists(p):
            for r in load_jsonl(p):
                if (
                    r.get("prompt_ver") == pver
                    and r.get("model_tag") == mtag
                    and r.get("tiled_policy") == tiled_policy
                ):
                    done_keys.add(r["req_key"])

    recs = load_jsonl(args.manifest)
    comps = {r["question_id"]: r["program"] for r in load_jsonl(args.compile_file)}
    jobs_by_fh: Dict[str, Tuple[str, List[Tuple[str, str]]]] = {}
    seen_req = set()
    for r in recs:
        pub = strip_3dsr_public_whitelist(r)
        prog = comps.get(pub["question_id"], {"op": "UNK", "entities": []})
        if prog.get("op") == "UNK" or not validate_l1_3dsr_program(prog):
            continue
        fh = pub["frame_hashes"][0]
        if not _shard_keep(fh, args.shard_idx, args.num_shards):
            continue
        rel_img = pub["image_paths"][0]
        for ph in prog.get("entities", []):
            rk = atomic_3dsr_req_key(fh, ph, args.family, kind="box", prompt_ver=pver, model_tag=mtag, extra_tag=tiled_policy)
            if rk in done_keys or rk in seen_req:
                continue
            seen_req.add(rk)
            if fh not in jobs_by_fh:
                jobs_by_fh[fh] = (rel_img, [])
            jobs_by_fh[fh][1].append((rk, ph))

    total_calls = sum(len(v[1]) for v in jobs_by_fh.values())
    print(f"[3dsr ground-atomic {args.family} s{args.shard_idx}] pending_calls={total_calls} images={len(jobs_by_fh)}", flush=True)
    if total_calls == 0:
        return

    worker = Worker3DSR(args.family, args.backend, args.model_dir)
    t0 = time.time()
    done_n = 0
    counts = Counter()
    for fh, (rel_img, items) in sorted(jobs_by_fh.items()):
        img_path = os.path.join(args.image_root, rel_img)
        with Image.open(img_path) as raw_im:
            im = raw_im.convert("RGB")
            ow, oh = im.size
            for rk, ph in items:
                prompt = _grounding_prompt(args.family, ph)
                raw = worker.generate([im], prompt, max_new_tokens=96, max_px=360000)
                parsed = parse_atomic_bbox_response_v3(raw, adapter_family=args.family)
                px_boxes = [bbox_1000_to_orig_px(b, ow, oh) for b in parsed["boxes_1000"]]
                used_tile = False
                if args.enable_tiled_retry and not px_boxes and parsed["status"] in {"REPORTED_ABSENT", "EMPTY", "REJECTED_NOT_FOUND"}:
                    tile_boxes = []
                    for tile in generate_overlapping_tiles_2x2(ow, oh, overlap=0.20):
                        crop = im.crop(tile)
                        t_raw = worker.generate([crop], prompt, max_new_tokens=96, max_px=260000)
                        t_parsed = parse_atomic_bbox_response_v3(t_raw, adapter_family=args.family)
                        for b in t_parsed["boxes_1000"]:
                            tile_boxes.append(map_tile_box_to_orig_px(b, tile))
                    if tile_boxes:
                        px_boxes = nms_boxes_xyxy(tile_boxes, iou_thr=0.55)
                        parsed["status"] = "FOUND_TILED" if len(px_boxes) == 1 else "MULTIPLE_TILED"
                        used_tile = True
                entry = {
                    "req_key": rk,
                    "frame_hash": fh,
                    "phrase": canonical_entity_key(ph),
                    "adapter_family": args.family,
                    "prompt_ver": pver,
                    "model_tag": mtag,
                    "tiled_policy": tiled_policy,
                    "orig_wh": [ow, oh],
                    "status": parsed["status"],
                    "px_boxes": px_boxes,
                    "used_tiled_retry": used_tile,
                }
                _atomic_append_jsonl(cache_path, entry)
                counts[parsed["status"]] += 1
                done_n += 1
                if done_n % 250 == 0 or done_n == total_calls:
                    print(
                        f"[3dsr ground-atomic {args.family} s{args.shard_idx}] {done_n}/{total_calls} elapsed={time.time()-t0:.1f}s counts={dict(counts)} vram={worker.vram_stats_mib()}",
                        flush=True,
                    )


def _crop_box_with_pad(im: Image.Image, px_box: Sequence[float], pad_frac: float = 0.15) -> Image.Image:
    ow, oh = im.size
    x1, y1, x2, y2 = [float(v) for v in px_box]
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    pad = max(8.0, pad_frac * max(bw, bh))
    cx1 = max(0, int(math.floor(x1 - pad)))
    cy1 = max(0, int(math.floor(y1 - pad)))
    cx2 = min(ow, int(math.ceil(x2 + pad)))
    cy2 = min(oh, int(math.ceil(y2 + pad)))
    if cx2 <= cx1 + 1 or cy2 <= cy1 + 1:
        return im
    return im.crop((cx1, cy1, cx2, cy2))


def cmd_crop_heading(args):
    os.makedirs(args.out_dir, exist_ok=True)
    mtag = _model_tag(args.model_dir, args.backend)
    box_fam = args.box_family or args.family
    box_pver = _prompt_ver_for_family(box_fam)
    suffix = f"_s{args.shard_idx}" if args.num_shards > 1 else ""
    out_path = os.path.join(args.out_dir, f"crop_heading_{args.family}{suffix}.jsonl")

    done_keys = set()
    for p in list(args.existing_caches or []) + [out_path]:
        if p and os.path.exists(p):
            for r in load_jsonl(p):
                if r.get("prompt_ver") == CROP_HEADING_PROMPT_VER and r.get("model_tag") == mtag:
                    done_keys.add(r["req_key"])

    # Index boxes by frame hash and canonical phrase for the selected model and prompt version.
    boxes_by_fp: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for p in args.ground_caches:
        if not p or not os.path.exists(p):
            continue
        for r in load_jsonl(p):
            if r.get("adapter_family") == box_fam and r.get("prompt_ver") == box_pver:
                boxes_by_fp[(str(r["frame_hash"]), str(r["phrase"]))] = r

    recs = load_jsonl(args.manifest)
    comps = {r["question_id"]: r["program"] for r in load_jsonl(args.compile_file)}

    jobs_by_fh: Dict[str, Tuple[str, List[Tuple[str, str, List[float], str]]]] = {}
    seen = set()
    for r in recs:
        pub = strip_3dsr_public_whitelist(r)
        prog = comps.get(pub["question_id"], {"op": "UNK"})
        if prog.get("op") not in REGIME2_OPS:
            continue
        fh = pub["frame_hashes"][0]
        if not _shard_keep(fh, args.shard_idx, args.num_shards):
            continue
        rel_img = pub["image_paths"][0]
        for ph in prog.get("heading_entities", []):
            gr = boxes_by_fp.get((fh, canonical_entity_key(ph)))
            if not gr or len(gr.get("px_boxes", [])) != 1:
                continue
            px_b = gr["px_boxes"][0]
            bsig = _box_signature(px_b)
            head_rk = atomic_3dsr_req_key(fh, ph, args.family, kind="heading", prompt_ver=CROP_HEADING_PROMPT_VER, model_tag=mtag, extra_tag=bsig)
            if head_rk in done_keys or head_rk in seen:
                continue
            seen.add(head_rk)
            if fh not in jobs_by_fh:
                jobs_by_fh[fh] = (rel_img, [])
            jobs_by_fh[fh][1].append((head_rk, ph, px_b, bsig))

    total_calls = sum(len(v[1]) for v in jobs_by_fh.values())
    print(f"[3dsr crop-heading {args.family} s{args.shard_idx}] pending_calls={total_calls}", flush=True)
    if total_calls == 0:
        return

    worker = Worker3DSR(args.family, args.backend, args.model_dir)
    opt_block = "\n".join(f"{OPTION_LETTERS_9[i]}. {desc}" for i, (_, desc) in enumerate(HEADING_CHOICES))
    t0 = time.time()
    done_n = 0
    counts = Counter()

    for fh, (rel_img, items) in sorted(jobs_by_fh.items()):
        img_path = os.path.join(args.image_root, rel_img)
        with Image.open(img_path) as raw_im:
            im = raw_im.convert("RGB")
            for head_rk, ph, px_box, bsig in items:
                crop = _crop_box_with_pad(im, px_box, pad_frac=0.15)
                prompt = (
                    f'This cropped image shows ONLY "{ph}".\n'
                    f'In viewer coordinates (relative to the camera looking at this cropped view), '
                    f'which direction is "{ph}" facing (its front/face/headlight/nose)?\n'
                    f'Options:\n{opt_block}\n'
                    f'Answer with ONE option letter (A-I) ONLY.'
                )
                pred_idx, logits = worker.score_mc([crop], prompt, n_opts=len(HEADING_CHOICES), max_px=180000)
                code = HEADING_CODES[pred_idx]
                counts[code] += 1
                _atomic_append_jsonl(
                    out_path,
                    {
                        "req_key": head_rk,
                        "frame_hash": fh,
                        "phrase": canonical_entity_key(ph),
                        "family": args.family,
                        "box_family": box_fam,
                        "box_sig": bsig,
                        "prompt_ver": CROP_HEADING_PROMPT_VER,
                        "model_tag": mtag,
                        "heading_code": code,
                        "logits": [round(float(x), 4) for x in logits],
                    },
                )
                done_n += 1
                if done_n % 250 == 0 or done_n == total_calls:
                    print(
                        f"[3dsr crop-heading {args.family} s{args.shard_idx}] {done_n}/{total_calls} elapsed={time.time()-t0:.1f}s top={dict(counts.most_common(5))}",
                        flush=True,
                    )


def _format_mc_prompt(pub: Dict[str, Any], evidence_obj: Optional[Dict[str, Any]] = None) -> str:
    opts = pub["options_shuffled"]
    opt_block = "\n".join(f"{OPTION_LETTERS_9[i]}. {opts[i]}" for i in range(len(opts)))
    if evidence_obj is not None:
        if not isinstance(evidence_obj, dict):
            raise ValueError("evidence_summary must be a validated dict")
        ev_json = json.dumps(evidence_obj, sort_keys=True, ensure_ascii=False)
        ev_block = f"\nComputed 3D Geometric Evidence:\n{ev_json}\n"
    else:
        ev_block = ""
    return (
        f"{pub['question']}\n"
        f"{ev_block}"
        f"Options:\n{opt_block}\n"
        f"Answer with ONE option letter ONLY."
    )


def cmd_vlm_controls(args):
    os.makedirs(args.out_dir, exist_ok=True)
    mtag = _model_tag(args.model_dir, args.backend)
    suffix = f"_s{args.shard_idx}" if args.num_shards > 1 else ""
    out_path = os.path.join(args.out_dir, f"{args.mode}_{args.family}{suffix}.jsonl")

    recs = load_jsonl(args.manifest)
    if args.max_scenes > 0:
        recs = recs[: args.max_scenes]

    reqs: Dict[str, Dict[str, Any]] = {}
    native_map: Dict[str, Dict[str, Any]] = {}
    if args.mode != "native":
        if not args.reqs_file or not os.path.isfile(args.reqs_file):
            raise RuntimeError(f"Missing required --reqs-file for {args.mode}: {args.reqs_file}")
        for r in load_jsonl(args.reqs_file):
            reqs[str(r["question_id"])] = r
        for p in args.native_files:
            if p and os.path.exists(p):
                for r in load_jsonl(p):
                    native_map[str(r["question_id"])] = r
        if not native_map:
            raise RuntimeError(f"Missing native baseline predictions for non-adopted mirroring in {args.mode}")

    # Build expected prompt hash map for resume identity checking
    expected_prompts: Dict[str, Tuple[Dict[str, Any], str, Optional[Dict[str, Any]], bool, Optional[str]]] = {}
    for r in recs:
        pub = strip_3dsr_public_whitelist(r)
        qid = pub["question_id"]
        if not _shard_keep(qid, args.shard_idx, args.num_shards):
            continue
        if args.mode == "native":
            pr = _format_mc_prompt(pub, None)
            expected_prompts[qid] = (pub, pr, None, False, None)
        elif qid in reqs:
            ev = reqs[qid].get("evidence_summary")
            if not isinstance(ev, dict):
                raise ValueError(f"Invalid evidence_summary for {qid}")
            pr = _format_mc_prompt(pub, ev)
            expected_prompts[qid] = (pub, pr, ev, False, None)
        else:
            if qid not in native_map:
                raise RuntimeError(f"Native prediction missing for non-adopted {qid}")
            nat_id = f"native:{native_map[qid].get('prompt_sha256', '')}:{native_map[qid]['pred_idx']}"
            expected_prompts[qid] = (pub, "", None, True, nat_id)

    done = {}
    for p in list(args.existing_files or []) + [out_path]:
        if p and os.path.exists(p):
            for r in load_jsonl(p):
                qid = str(r.get("question_id", ""))
                if qid not in expected_prompts:
                    continue
                _, pr, _, is_mir, nat_id = expected_prompts[qid]
                if r.get("prompt_ver") != VLM_CONTROL_PROMPT_VER or r.get("model_tag") != mtag:
                    continue
                if is_mir:
                    if r.get("mirrored_native") is True and r.get("native_ref_id") == nat_id:
                        done[qid] = r
                else:
                    if r.get("mirrored_native") is False and r.get("prompt_sha256") == _prompt_sha256(pr):
                        done[qid] = r

    pending = []
    for qid, (pub, pr, ev, is_mir, nat_id) in expected_prompts.items():
        if qid in done:
            continue
        if is_mir:
            _atomic_append_jsonl(
                out_path,
                {
                    "question_id": qid,
                    "arm": f"{args.mode}_{args.family}".upper(),
                    "prompt_ver": VLM_CONTROL_PROMPT_VER,
                    "model_tag": mtag,
                    "pred_idx": int(native_map[qid]["pred_idx"]),
                    "mirrored_native": True,
                    "native_ref_id": nat_id,
                },
            )
        else:
            pending.append((pub, pr))

    print(f"[3dsr vlm-controls {args.mode}/{args.family} s{args.shard_idx}] pending_gpu={len(pending)}", flush=True)
    if not pending:
        return

    worker = Worker3DSR(args.family, args.backend, args.model_dir)
    by_img: Dict[str, List[Tuple[Dict[str, Any], str]]] = defaultdict(list)
    for pub, pr in pending:
        by_img[pub["image_paths"][0]].append((pub, pr))

    t0 = time.time()
    done_n = 0
    for rel_img, items in sorted(by_img.items()):
        img_path = os.path.join(args.image_root, rel_img)
        with Image.open(img_path) as raw_im:
            im = raw_im.convert("RGB")
            for pub, pr in items:
                qid = pub["question_id"]
                pred_idx, logits = worker.score_mc([im], pr, n_opts=len(pub["options_shuffled"]), max_px=240000)
                _atomic_append_jsonl(
                    out_path,
                    {
                        "question_id": qid,
                        "arm": f"{args.mode}_{args.family}".upper(),
                        "prompt_ver": VLM_CONTROL_PROMPT_VER,
                        "model_tag": mtag,
                        "prompt_sha256": _prompt_sha256(pr),
                        "pred_idx": int(pred_idx),
                        "mirrored_native": False,
                        "logits": [round(float(x), 4) for x in logits],
                    },
                )
                done_n += 1
                if done_n % 500 == 0 or done_n == len(pending):
                    print(
                        f"[3dsr vlm-controls {args.mode}/{args.family} s{args.shard_idx}] {done_n}/{len(pending)} elapsed={time.time()-t0:.1f}s vram={worker.vram_stats_mib()}",
                        flush=True,
                    )


def cmd_solve_cpu(args):
    os.makedirs(args.out_dir, exist_ok=True)
    recs = load_jsonl(args.manifest)
    if args.max_scenes > 0:
        recs = recs[: args.max_scenes]
    comps = {r["question_id"]: r["program"] for r in load_jsonl(args.compile_file)}

    nat_qwen = {str(r["question_id"]): int(r["pred_idx"]) for r in _merge_shard_jsonl(args.native_qwen).values()}
    nat_gemma = {str(r["question_id"]): int(r["pred_idx"]) for r in _merge_shard_jsonl(args.native_gemma).values()}

    def _index_boxes(paths: Sequence[str], family: str) -> Dict[Tuple[str, str], Tuple[List[List[float]], str]]:
        pver = _prompt_ver_for_family(family)
        out: Dict[Tuple[str, str], Tuple[List[List[float]], str]] = {}
        for p in paths:
            if not p or not os.path.exists(p):
                continue
            for r in load_jsonl(p):
                if r.get("adapter_family") == family and r.get("prompt_ver") == pver:
                    pxs = list(r.get("px_boxes", []))
                    bsig = _box_signature(pxs[0]) if len(pxs) == 1 else ""
                    out[(str(r["frame_hash"]), str(r["phrase"]))] = (pxs, bsig)
        return out

    def _index_heads(paths: Sequence[str], family: str, box_family: str) -> Dict[Tuple[str, str, str], str]:
        out: Dict[Tuple[str, str, str], str] = {}
        for p in paths:
            if not p or not os.path.exists(p):
                continue
            for r in load_jsonl(p):
                if (
                    r.get("family") == family
                    and r.get("box_family", family) == box_family
                    and r.get("prompt_ver") == CROP_HEADING_PROMPT_VER
                ):
                    out[(str(r["frame_hash"]), str(r["phrase"]), str(r.get("box_sig", "")))] = str(r["heading_code"])
        return out

    bx_q = _index_boxes(args.ground_qwen, "qwen")
    bx_g = _index_boxes(args.ground_gemma, "gemma3")
    hd_q = _index_heads(args.heading_qwen, "qwen", "qwen")
    hd_g_own = _index_heads(args.heading_gemma, "gemma3", "gemma3")
    hd_g_shared = _index_heads(args.heading_gemma_shared or [], "gemma3", "qwen")

    backbone_dirs = {}
    if args.vggt_dir:
        backbone_dirs["VGGT"] = args.vggt_dir
    if args.pi3_dir:
        backbone_dirs["PI3"] = args.pi3_dir
    if args.mapanything_dir:
        backbone_dirs["MAPANYTHING"] = args.mapanything_dir

    geom_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def _get_geom(bname: str, sid: str) -> Dict[str, Any]:
        k = (bname, sid)
        if k not in geom_cache:
            if len(geom_cache) > 64:
                geom_cache.clear()
            p = os.path.join(backbone_dirs[bname], "scenes", f"{sid}.npz")
            with np.load(p, allow_pickle=False) as z:
                geom_cache[k] = {kf: z[kf] for kf in z.files}
        return geom_cache[k]

    arms_path = os.path.join(args.out_dir, "step3_3dsr_arms_cpu.jsonl")
    if os.path.exists(arms_path):
        os.remove(arms_path)
    store = ResumableArmStore(arms_path, id_field="question_id")

    se_buckets: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    arm_specs: List[Tuple[str, str, Dict, Dict, Dict, bool, bool, Optional[str]]] = []
    for bname in backbone_dirs:
        btag = bname.lower()
        if nat_qwen:
            arm_specs.append((f"{bname}_QWEN_STRICT", bname, bx_q, {}, nat_qwen, False, True, f"same_ev_reqs_{btag}_strict_qwen.jsonl"))
            arm_specs.append((f"{bname}_QWEN_CROP_HEADING", bname, bx_q, hd_q, nat_qwen, True, True, f"same_ev_reqs_{btag}_heading_qwen.jsonl"))
            if bname == "VGGT":
                arm_specs.append(("VGGT_QWEN_NO_GRAVITY_NORM", bname, bx_q, {}, nat_qwen, False, False, None))
        if nat_gemma:
            arm_specs.append((f"{bname}_GEMMA_OWN_STRICT", bname, bx_g, {}, nat_gemma, False, True, f"same_ev_reqs_{btag}_strict_gemma3.jsonl"))
            arm_specs.append((f"{bname}_GEMMA_OWN_CROP_HEADING", bname, bx_g, hd_g_own, nat_gemma, True, True, f"same_ev_reqs_{btag}_heading_gemma3.jsonl"))
            arm_specs.append((f"{bname}_GEMMA_SHARED_STRICT", bname, bx_q, {}, nat_gemma, False, True, None))
            if hd_g_shared or hd_q:
                # GEMMA_SHARED uses Qwen's boxes and prefers Gemma's heading for those boxes when available.
                hd_shared_map = hd_g_shared if hd_g_shared else hd_q
                arm_specs.append((f"{bname}_GEMMA_SHARED_CROP_HEADING", bname, bx_q, hd_shared_map, nat_gemma, True, True, None))

    t0 = time.time()
    for idx, rec in enumerate(recs):
        pub = strip_3dsr_public_whitelist(rec)
        qid = pub["question_id"]
        sid = pub["scene_id"]
        fh = pub["frame_hashes"][0]
        prog = comps[qid]

        for arm_name, bname, bx_idx, hd_idx, nat_map, allow_h, use_grav, se_fname in arm_specs:
            geom = _get_geom(bname, sid)
            local_bx: Dict[str, List[List[float]]] = {}
            local_hd: Dict[str, str] = {}
            for ph in prog.get("entities", []):
                ck = canonical_entity_key(ph)
                pxs, bsig = bx_idx.get((fh, ck), ([], ""))
                local_bx[ck] = pxs
                if ck in {canonical_entity_key(h) for h in prog.get("heading_entities", [])} and bsig:
                    code = hd_idx.get((fh, ck, bsig), "")
                    if code:
                        local_hd[ck] = code
            res = solve_3dsr_question(
                pub,
                prog,
                geom,
                local_bx,
                local_hd,
                allow_crop_heading=allow_h,
                use_gravity_norm=use_grav,
            )
            adopted = bool(res["adopted"]) and res["pred_idx"] is not None
            pred_idx = int(res["pred_idx"]) if adopted else int(nat_map[qid])
            store.append(
                {
                    "arm": arm_name,
                    "question_id": qid,
                    "base_qid": pub["base_qid"],
                    "pred_idx": pred_idx,
                    "adopted": adopted,
                    "status": res["status"],
                    "op": res["op"],
                    "gravity_status": res["gravity_status"],
                    "gravity_angle_deg": res["gravity_angle_deg"],
                }
            )
            if adopted and se_fname is not None and qid not in se_buckets[se_fname]:
                se_buckets[se_fname][qid] = {
                    "question_id": qid,
                    "scene_id": sid,
                    "evidence_summary": res["evidence_summary"],
                }

        if (idx + 1) % 2000 == 0 or (idx + 1) == len(recs):
            print(f"[3dsr solve-cpu] {idx+1}/{len(recs)} elapsed={time.time()-t0:.1f}s", flush=True)

    for _, _, _, _, _, _, _, se_fname in arm_specs:
        if se_fname is None:
            continue
        p = os.path.join(args.out_dir, se_fname)
        with open(p, "w", encoding="utf-8") as f:
            for r in se_buckets[se_fname].values():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        "[3dsr solve-cpu DONE] buckets=" + json.dumps({k: len(v) for k, v in sorted(se_buckets.items())}),
        flush=True,
    )


def cmd_score(args):
    # 1. Read and verify the sealed scoring inputs before opening gold labels.
    seal_map: Optional[Dict[str, str]] = None
    if not args.allow_unsealed_mock:
        seal_map = _parse_sha256_seal(args.seal_file)
        for req_f in args.required_sealed_files:
            abs_req = os.path.normpath(os.path.abspath(req_f))
            if abs_req not in seal_map:
                raise RuntimeError(f"Required file missing from --seal-file: {abs_req}")

    vlm_groups = [
        ("NATIVE_QWEN", args.native_qwen, None),
        ("NATIVE_GEMMA3", args.native_gemma, None),
        ("SAME_EV_VGGT_STRICT_QWEN", args.same_ev_vggt_strict_qwen, "VGGT_QWEN_STRICT"),
        ("SAME_EV_VGGT_HEADING_QWEN", args.same_ev_vggt_heading_qwen, "VGGT_QWEN_CROP_HEADING"),
        ("SAME_EV_VGGT_STRICT_GEMMA3", args.same_ev_vggt_strict_gemma, "VGGT_GEMMA_OWN_STRICT"),
        ("SAME_EV_VGGT_HEADING_GEMMA3", args.same_ev_vggt_heading_gemma, "VGGT_GEMMA_OWN_CROP_HEADING"),
    ]

    arms: Dict[str, Dict[str, int]] = defaultdict(dict)
    adopted: Dict[str, Dict[str, bool]] = defaultdict(dict)

    if args.cpu_arms and os.path.exists(args.cpu_arms):
        raw_cpu = _read_and_verify_sealed_file(args.cpu_arms, seal_map)
        for r in _read_jsonl_bytes(raw_cpu):
            arm_k, qid = str(r["arm"]), str(r["question_id"])
            if qid in arms[arm_k]:
                raise RuntimeError(f"Duplicate question_id {qid} in cpu arm {arm_k}")
            arms[arm_k][qid] = int(r["pred_idx"])
            adopted[arm_k][qid] = bool(r.get("adopted", False))

    for arm_name, paths, ref_arm in vlm_groups:
        if not paths:
            continue
        for p in paths:
            raw_v = _read_and_verify_sealed_file(p, seal_map)
            for r in _read_jsonl_bytes(raw_v):
                qid = str(r["question_id"])
                if qid in arms[arm_name]:
                    raise RuntimeError(f"Duplicate question_id {qid} in arm {arm_name}")
                arms[arm_name][qid] = int(r["pred_idx"])
        if ref_arm and ref_arm in adopted:
            adopted[arm_name] = dict(adopted[ref_arm])

    # 2. Load private gold labels after verifying the prediction seal.
    with open(args.gold_file, "r", encoding="utf-8") as gf:
        gold_map = json.load(gf)
    if args.max_scenes > 0:
        # Apply --max-scenes to whole CircularEval groups keyed by base_qid.
        keep_base = []
        seen_b = set()
        for r in load_jsonl(args.manifest):
            if len(seen_b) >= args.max_scenes and r["base_qid"] not in seen_b:
                break
            seen_b.add(r["base_qid"])
            keep_base.append(r["question_id"])
        gold_map = {q: gold_map[q] for q in keep_base if q in gold_map}

    expected_qids = set(gold_map.keys())
    for arm_name, preds in arms.items():
        missing = expected_qids - set(preds.keys())
        if missing:
            raise RuntimeError(f"Arm {arm_name} incomplete: missing {len(missing)} / {len(expected_qids)} predictions")

    pairs = []
    for b in ("VGGT", "PI3", "MAPANYTHING"):
        if f"{b}_QWEN_STRICT" in arms and "NATIVE_QWEN" in arms:
            pairs.append((f"{b}_QWEN_STRICT", "NATIVE_QWEN"))
        if f"{b}_QWEN_CROP_HEADING" in arms and "NATIVE_QWEN" in arms:
            pairs.append((f"{b}_QWEN_CROP_HEADING", "NATIVE_QWEN"))
        if f"{b}_GEMMA_OWN_STRICT" in arms and "NATIVE_GEMMA3" in arms:
            pairs.append((f"{b}_GEMMA_OWN_STRICT", "NATIVE_GEMMA3"))
        if f"{b}_GEMMA_OWN_CROP_HEADING" in arms and "NATIVE_GEMMA3" in arms:
            pairs.append((f"{b}_GEMMA_OWN_CROP_HEADING", "NATIVE_GEMMA3"))
        if f"{b}_GEMMA_SHARED_CROP_HEADING" in arms and "NATIVE_GEMMA3" in arms:
            pairs.append((f"{b}_GEMMA_SHARED_CROP_HEADING", "NATIVE_GEMMA3"))

    # Strict same-backbone pairing for SAME_EV controls
    for fam_u, arm_prefix in (("QWEN", "QWEN"), ("GEMMA3", "GEMMA_OWN")):
        if "VGGT_{}_STRICT".format(arm_prefix) in arms and f"SAME_EV_VGGT_STRICT_{fam_u}" in arms:
            pairs.append((f"VGGT_{arm_prefix}_STRICT", f"SAME_EV_VGGT_STRICT_{fam_u}"))
        if "VGGT_{}_CROP_HEADING".format(arm_prefix) in arms and f"SAME_EV_VGGT_HEADING_{fam_u}" in arms:
            pairs.append((f"VGGT_{arm_prefix}_CROP_HEADING", f"SAME_EV_VGGT_HEADING_{fam_u}"))

    if "VGGT_QWEN_STRICT" in arms and "VGGT_QWEN_NO_GRAVITY_NORM" in arms:
        pairs.append(("VGGT_QWEN_STRICT", "VGGT_QWEN_NO_GRAVITY_NORM"))

    report = compute_3dsr_circular_report(
        arms,
        gold_map,
        adopted_map_by_arm=adopted,
        baseline_pairs=pairs,
        validate_group_completeness=True,
    )
    report["sealed"] = not bool(args.allow_unsealed_mock)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_report)), exist_ok=True)
    with open(args.out_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: {"circular_acc": v["circular_acc"], "adopted_base_rate": v["adopted_base_rate"]} for k, v in report["arms"].items()}, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("compile-l1")
    p0.add_argument("--manifest", required=True)
    p0.add_argument("--out-dir", required=True)
    p0.add_argument("--max-scenes", type=int, default=0)

    p1 = sub.add_parser("extract-backbones")
    p1.add_argument("--backbone", choices=["vggt", "pi3", "mapanything"], required=True)
    p1.add_argument("--backend", choices=["real", "mock"], default="real")
    p1.add_argument("--manifest", required=True)
    p1.add_argument("--image-root", required=True)
    p1.add_argument("--model-dir", required=True)
    p1.add_argument("--repo-dir", required=True)
    p1.add_argument("--out-dir", required=True)
    p1.add_argument("--shard-idx", type=int, default=0)
    p1.add_argument("--num-shards", type=int, default=1)

    p2 = sub.add_parser("ground-atomic")
    p2.add_argument("--family", choices=["qwen", "gemma3"], required=True)
    p2.add_argument("--backend", choices=["real", "mock"], default="real")
    p2.add_argument("--manifest", required=True)
    p2.add_argument("--compile-file", required=True)
    p2.add_argument("--image-root", required=True)
    p2.add_argument("--model-dir", required=True)
    p2.add_argument("--out-dir", required=True)
    p2.add_argument("--existing-caches", nargs="*", default=[])
    p2.add_argument("--enable-tiled-retry", action="store_true")
    p2.add_argument("--shard-idx", type=int, default=0)
    p2.add_argument("--num-shards", type=int, default=1)

    p3 = sub.add_parser("crop-heading")
    p3.add_argument("--family", choices=["qwen", "gemma3"], required=True)
    p3.add_argument("--box-family", choices=["qwen", "gemma3"], default="")
    p3.add_argument("--backend", choices=["real", "mock"], default="real")
    p3.add_argument("--manifest", required=True)
    p3.add_argument("--compile-file", required=True)
    p3.add_argument("--ground-caches", nargs="+", required=True)
    p3.add_argument("--existing-caches", nargs="*", default=[])
    p3.add_argument("--image-root", required=True)
    p3.add_argument("--model-dir", required=True)
    p3.add_argument("--out-dir", required=True)
    p3.add_argument("--shard-idx", type=int, default=0)
    p3.add_argument("--num-shards", type=int, default=1)

    p4 = sub.add_parser("vlm-controls")
    p4.add_argument("--mode", choices=["native", "same_ev_vggt_strict", "same_ev_vggt_heading"], required=True)
    p4.add_argument("--family", choices=["qwen", "gemma3"], required=True)
    p4.add_argument("--backend", choices=["real", "mock"], default="real")
    p4.add_argument("--manifest", required=True)
    p4.add_argument("--image-root", required=True)
    p4.add_argument("--model-dir", required=True)
    p4.add_argument("--out-dir", required=True)
    p4.add_argument("--reqs-file", default="")
    p4.add_argument("--native-files", nargs="*", default=[])
    p4.add_argument("--existing-files", nargs="*", default=[])
    p4.add_argument("--shard-idx", type=int, default=0)
    p4.add_argument("--num-shards", type=int, default=1)
    p4.add_argument("--max-scenes", type=int, default=0)

    p5 = sub.add_parser("solve-cpu")
    p5.add_argument("--manifest", required=True)
    p5.add_argument("--compile-file", required=True)
    p5.add_argument("--out-dir", required=True)
    p5.add_argument("--vggt-dir", default="")
    p5.add_argument("--pi3-dir", default="")
    p5.add_argument("--mapanything-dir", default="")
    p5.add_argument("--ground-qwen", nargs="*", default=[])
    p5.add_argument("--ground-gemma", nargs="*", default=[])
    p5.add_argument("--heading-qwen", nargs="*", default=[])
    p5.add_argument("--heading-gemma", nargs="*", default=[])
    p5.add_argument("--heading-gemma-shared", nargs="*", default=[])
    p5.add_argument("--native-qwen", nargs="*", default=[])
    p5.add_argument("--native-gemma", nargs="*", default=[])
    p5.add_argument("--max-scenes", type=int, default=0)

    p6 = sub.add_parser("score")
    p6.add_argument("--manifest", required=True)
    p6.add_argument("--gold-file", required=True)
    p6.add_argument("--cpu-arms", required=True)
    p6.add_argument("--native-qwen", nargs="*", default=[])
    p6.add_argument("--native-gemma", nargs="*", default=[])
    p6.add_argument("--same-ev-vggt-strict-qwen", nargs="*", default=[])
    p6.add_argument("--same-ev-vggt-heading-qwen", nargs="*", default=[])
    p6.add_argument("--same-ev-vggt-strict-gemma", nargs="*", default=[])
    p6.add_argument("--same-ev-vggt-heading-gemma", nargs="*", default=[])
    p6.add_argument("--out-report", required=True)
    p6.add_argument("--seal-file", default="")
    p6.add_argument("--required-sealed-files", nargs="*", default=[])
    p6.add_argument("--allow-unsealed-mock", action="store_true")
    p6.add_argument("--max-scenes", type=int, default=0)

    args = ap.parse_args()
    if args.cmd == "compile-l1":
        cmd_compile_l1(args)
    elif args.cmd == "extract-backbones":
        cmd_extract_backbones(args)
    elif args.cmd == "ground-atomic":
        cmd_ground_atomic(args)
    elif args.cmd == "crop-heading":
        cmd_crop_heading(args)
    elif args.cmd == "vlm-controls":
        cmd_vlm_controls(args)
    elif args.cmd == "solve-cpu":
        cmd_solve_cpu(args)
    elif args.cmd == "score":
        cmd_score(args)


if __name__ == "__main__":
    main()
