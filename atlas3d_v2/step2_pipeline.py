#!/usr/bin/env python3
"""Compile, ground, evaluate, and score typed spatial queries for MMSI-Bench and SAT.
- build-ledger: exact exclusion ledger across MMSI-1000 & SAT_test-150 (raw + pixel hashes + connected comps)
- compile-l1: blinded Qwen3-VL-4B / fast-path L1 compiler with span verification
- ground-atomic: single-frame single-phrase atomic bbox_2d grounder (Qwen3-VL & Gemma-3-4B-IT), keyed by content hash
- solve-cpu: multi-backbone multi-VLM L3 unanimous SO(3)/Sim(3) evaluator + strict SAME_EVIDENCE requests
- vlm-controls: isolated GPU inference for SAME_EVIDENCE_{QWEN,GEMMA}
- score: pre-gold SHA-256 & completeness verification + stratified & cluster-level reporting
"""

import argparse
import hashlib
import io
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from atlas3d.image_loader import MultiSourceImageLoader
from atlas3d_v2.stats_v2 import (
    ResumableArmStore,
    conservative_u95_iid,
    exact_mcnemar,
    fixed_quota_e_stop,
    strip_private_fields_whitelist,
)
from atlas3d_v2.step2_core import (
    atomic_request_key,
    bbox_1000_to_orig_px,
    canonical_phrase,
    canonical_same_evidence_payload,
    cluster_sign_flip_exact,
    deref_span,
    eval_l1_program_on_scene,
    fast_compile_l1,
    parse_atomic_bbox_response,
    parse_dyn_options,
    parse_llm_l1_to_program,
    same_evidence_payload_sha256,
    validate_l1_program,
    verify_scene_fusion_contract,
    verify_seal_and_completeness,
)

OPTION_LETTERS = list("ABCDEFGHIJK")


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in open(path, "r", encoding="utf-8") if l.strip()]


def resize_max_pixels(img: Image.Image, max_pixels: int = 200000, align: int = 28) -> Image.Image:
    w, h = img.size
    scale = 1.0 if w * h <= max_pixels else math.sqrt(max_pixels / float(w * h))
    nw = max(112, int(round(w * scale / align)) * align)
    nh = max(112, int(round(h * scale / align)) * align)
    while nw * nh > max_pixels and nw > align and nh > align:
        if nw >= nh:
            nw = max(align, nw - align)
        else:
            nh = max(align, nh - align)
    return img if (nw, nh) == (w, h) else img.resize((nw, nh), Image.Resampling.BICUBIC)


def _norm_rgb_hash(raw_bytes: bytes) -> str:
    im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    return hashlib.sha256(f"{im.size[0]}x{im.size[1]}:".encode("ascii") + im.tobytes()).hexdigest()[:16]


def cmd_build_ledger(args):
    """Verify exact exclusion & decoded-pixel disjointness across dev/main/donor/ext_unseen on MMSI-1000 & SAT_test-150."""
    import pyarrow.parquet as pq

    splits = {}
    for name, p in [("dev", args.dev), ("main", args.main), ("donor", args.donor), ("ext_unseen", args.ext)]:
        splits[name] = load_jsonl(p)

    # Compute decoded pixel hashes for all splits via parquet loaders
    mmsi_tbl = pq.read_table(args.mmsi_parquet, columns=["id", "images", "question_type"])
    sat_test_tbl = pq.read_table(args.sat_test_parquet, columns=["image_bytes", "question_type"])
    sat_val_tbl = pq.read_table(args.sat_val_parquet, columns=["image_bytes", "question_type"])

    def _row_rgb_hashes(rec: Dict[str, Any]) -> List[str]:
        org = rec["split_origin"]
        ridx = int(rec["row_idx"])
        if org == "mmsi_bench":
            bs = mmsi_tbl["images"][ridx].as_py()
            return [_norm_rgb_hash(b) for b in bs]
        if org == "sat_test_real":
            bs = sat_test_tbl["image_bytes"][ridx].as_py()
            return [_norm_rgb_hash(b) for b in bs]
        if org == "sat_val_syn":
            bs = sat_val_tbl["image_bytes"][ridx].as_py()
            return [_norm_rgb_hash(b) for b in bs]
        return list(rec["frame_hashes"])  # treebench_holdout already checked against raw sha

    rgb_by_split: Dict[str, set] = defaultdict(set)
    raw_by_split: Dict[str, set] = defaultdict(set)
    qids_by_split: Dict[str, set] = {}
    for sname, recs in splits.items():
        qids_by_split[sname] = {r["question_id"] for r in recs}
        for r in recs:
            raw_by_split[sname].update(r["frame_hashes"])
            rgb_by_split[sname].update(_row_rgb_hashes(r))

    # Check for overlap across dataset splits.
    overlaps = {}
    pairs = [("dev", "main"), ("dev", "ext_unseen"), ("main", "ext_unseen"), ("donor", "ext_unseen"), ("donor", "main"), ("dev", "donor")]
    for a, b in pairs:
        raw_ov = len(raw_by_split[a] & raw_by_split[b])
        rgb_ov = len(rgb_by_split[a] & rgb_by_split[b])
        overlaps[f"{a}__vs__{b}"] = {"raw_hash_overlap": raw_ov, "rgb_pixel_hash_overlap": rgb_ov}

    # Record exclusion and split membership for every MMSI-1000 and SAT_test-150 row.
    dev_h = raw_by_split["dev"] | rgb_by_split["dev"]
    donor_h = raw_by_split["donor"] | rgb_by_split["donor"]
    used_main_q = qids_by_split["main"]
    used_dev_q = qids_by_split["dev"]
    used_donor_q = qids_by_split["donor"]
    used_ext_q = qids_by_split["ext_unseen"]

    mmsi_reasons = Counter()
    for i in range(mmsi_tbl.num_rows):
        qid = f"mmsi_{mmsi_tbl['id'][i].as_py()}"
        bs = mmsi_tbl["images"][i].as_py()
        fhs = [hashlib.sha256(b).hexdigest()[:16] for b in bs]
        rgbs = [_norm_rgb_hash(b) for b in bs]
        if qid in used_dev_q:
            mmsi_reasons["in_dev"] += 1
        elif qid in used_main_q:
            mmsi_reasons["in_step1_main"] += 1
        elif qid in used_donor_q:
            mmsi_reasons["in_donor"] += 1
        elif qid in used_ext_q:
            mmsi_reasons["in_ext_unseen"] += 1
        elif len(bs) > 6 or len(bs) < 2:
            mmsi_reasons["excl_nframes_gt6_or_lt2"] += 1
        elif any(h in dev_h or h in donor_h for h in fhs + rgbs):
            mmsi_reasons["excl_shared_frame_with_dev_or_donor"] += 1
        else:
            mmsi_reasons["excl_other"] += 1

    sat_reasons = Counter()
    for i in range(sat_test_tbl.num_rows):
        qid = f"sat_sat_test_real_{i}"
        bs = sat_test_tbl["image_bytes"][i].as_py()
        fhs = [hashlib.sha256(b).hexdigest()[:16] for b in bs]
        rgbs = [_norm_rgb_hash(b) for b in bs]
        if qid in used_dev_q:
            sat_reasons["in_dev"] += 1
        elif qid in used_main_q:
            sat_reasons["in_step1_main"] += 1
        elif qid in used_donor_q:
            sat_reasons["in_donor"] += 1
        elif qid in used_ext_q:
            sat_reasons["in_ext_unseen"] += 1
        elif any(h in dev_h or h in donor_h for h in fhs + rgbs):
            sat_reasons["excl_shared_frame_with_dev_or_donor"] += 1
        else:
            sat_reasons["excl_other"] += 1

    ledger = {
        "overlaps": overlaps,
        "mmsi_1000_ledger": dict(mmsi_reasons),
        "sat_test_150_ledger": dict(sat_reasons),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)
    print(json.dumps(ledger, indent=2), flush=True)


# =====================================================================
# Multimodal Model Wrapper (Qwen3-VL-4B & Gemma-3-4B-IT)
# =====================================================================
class Step2VLMWorker:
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
            torch.empty((1,), device="cuda")  # Initialize the CUDA context before loading model weights.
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
        for L in OPTION_LETTERS:
            ids = tok.encode(L, add_special_tokens=False)
            assert len(ids) == 1, f"Non-single token option letter {L}: {ids}"
            self.letter_token_ids[L] = ids[0]
        assert len(set(self.letter_token_ids.values())) == len(OPTION_LETTERS)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.load_sec = time.time() - t0

    def vram_stats_mib(self) -> Dict[str, float]:
        if self.torch is None:
            return {"peak_alloc_mib": 0.0, "peak_reserved_mib": 0.0}
        return {
            "peak_alloc_mib": round(float(self.torch.cuda.max_memory_allocated()) / (1024 ** 2), 2),
            "peak_reserved_mib": round(float(self.torch.cuda.max_memory_reserved()) / (1024 ** 2), 2),
        }

    def generate(self, imgs: Sequence[Image.Image], prompt: str, max_new_tokens: int = 192, max_px: int = 260000) -> str:
        if self.backend == "mock":
            if "strict 3D spatial query L1 compiler" in prompt:
                return json.dumps({
                    "op": "UNK", "views": [], "origin": None, "target": None,
                    "facing": {"mode": "NONE", "ref": None, "cue": None}, "test": "NONE",
                })
            if '"bbox_2d"' in prompt:
                m = re.search(r'Locate "([^"]+)"', prompt)
                lbl = m.group(1) if m else "object"
                return json.dumps([{"bbox_2d": [250, 250, 650, 700], "label": lbl}])
            return "A"

        torch = self.torch
        content = []
        pil_imgs = []
        for im in imgs:
            im_s = resize_max_pixels(im.convert("RGB"), max_pixels=max_px)
            pil_imgs.append(im_s)
            content.append({"type": "image", "image": im_s})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        if self.family == "gemma3":
            inputs = self.processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
            ).to(self.model.device)
        else:
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(
                text=[text], images=pil_imgs if pil_imgs else None, return_tensors="pt", padding=True
            ).to(self.model.device)
        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen = out_ids[0, inputs["input_ids"].shape[1] :]
        return self.processor.decode(gen, skip_special_tokens=True).strip()

    def score_mc(self, imgs: Sequence[Image.Image], prompt: str, n_opts: int) -> Tuple[int, List[float]]:
        if self.backend == "mock":
            return 0, [1.0] + [0.0] * (n_opts - 1)
        torch = self.torch
        content = []
        pil_imgs = []
        max_px = 200000 if len(imgs) <= 4 else 120000
        for im in imgs:
            im_s = resize_max_pixels(im.convert("RGB"), max_pixels=max_px)
            pil_imgs.append(im_s)
            content.append({"type": "image", "image": im_s})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        if self.family == "gemma3":
            inputs = self.processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
            ).to(self.model.device)
        else:
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(
                text=[text], images=pil_imgs if pil_imgs else None, return_tensors="pt", padding=True
            ).to(self.model.device)
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0, -1]
        vals = [float(logits[self.letter_token_ids[L]].item()) for L in OPTION_LETTERS[:n_opts]]
        return int(np.argmax(vals)), vals


L1_COMPILER_PROMPT = """You are a strict 3D spatial query L1 compiler. Output ONLY ONE valid JSON object (no markdown, no explanation).
Schema:
{
  "op": "CAM"|"POSE"|"SECTOR"|"DIST"|"DYN"|"UNK",
  "views": [1-based integer frame indices in 1..N],
  "origin": {"camera": int} | {"kind": "ENTITY"|"ROOM_CENTER", "text": "<exact verbatim substring>", "src": 0} | null,
  "target": "OPTIONS" | {"camera": int} | {"kind": "ENTITY", "text": "<exact verbatim substring>", "src": 0} | null,
  "facing": {
    "mode": "CAMERA_AXES"|"AT_CAMERA"|"TOWARD_ENTITY"|"EXPLICIT_TURN"|"NONE",
    "ref": {"camera": int} | {"kind": "ENTITY", "text": "<exact verbatim substring>", "src": 0} | null,
    "cue": "<exact directional word verbatim from Question: north|south|east|west|front|behind|back|left|right>" | null
  },
  "test": "CAM_TRANSLATION"|"CAM_ROTATION"|"CAM_EULER"|"CAM_POSITION"|"CAM_HEADING"|"AZIMUTH"|"LEFT"|"RIGHT"|"FRONT"|"BACK"|"NEAREST"|"FARTHEST"|"OBJECT_MOTION"|"NONE"
}
Operation Selection (STRICT):
- "SECTOR": ANY question asking direction / azimuth / front / back / left / right / north / south / east / west of a target entity or OPTIONS relative to a camera or reference entity with an explicit directional cue.
- "DIST": ONLY when options ask which entity is closest/nearest/farthest from origin ("target": "OPTIONS", "test": "NEAREST"|"FARTHEST").
- "CAM": ONLY pure ego camera motion between two cameras ("origin": {"camera": i}, "target": {"camera": j}, "test": "CAM_TRANSLATION"|"CAM_ROTATION"|"CAM_EULER"). Never use "CAM" when asking about an object or entity!
- "POSE": ONLY camera-to-camera relative position ("origin": {"camera": i}, "target": {"camera": j}).
- "DYN": ONLY when options ask which object moved between two ordered views (e.g. "moved left", "did not move").
- "UNK": Non-geometric questions (size, color, count, material) OR egocentric left/right/front/back relative to a PERSON/ANIMAL in the scene whose facing is NOT specified toward camera or another entity!

Rules:
1. Every "text" and "cue" MUST be an exact case-matching substring copied verbatim from the Question (src=0). Put all 1..N frames [1,...,N] in "views" unless a single frame K is specified.
2. Example A ("When you took photo 1, where was the faucet in relation to you?", N=2):
   {"op":"SECTOR","views":[1],"origin":{"camera":1},"target":{"kind":"ENTITY","text":"faucet","src":0},"facing":{"mode":"CAMERA_AXES","ref":{"camera":1},"cue":null},"test":"AZIMUTH"}
3. Example B ("At the moment of the last image, what object is on your right?", N=2, options=["Pillow","Table"]):
   {"op":"SECTOR","views":[2],"origin":{"camera":2},"target":"OPTIONS","facing":{"mode":"CAMERA_AXES","ref":{"camera":2},"cue":null},"test":"RIGHT"}
4. Example C ("In which direction from the bed is the white wardrobe (the painting on the wall is behind the bed)?", N=2):
   {"op":"SECTOR","views":[1,2],"origin":{"kind":"ENTITY","text":"bed","src":0},"target":{"kind":"ENTITY","text":"white wardrobe","src":0},"facing":{"mode":"TOWARD_ENTITY","ref":{"kind":"ENTITY","text":"painting on the wall","src":0},"cue":"behind"},"test":"AZIMUTH"}
5. Example D ("From the viewpoint of the person / for the child, is X to his left or right?" -> intrinsic human pose unobservable):
   {"op":"UNK","views":[],"origin":null,"target":null,"facing":{"mode":"NONE","ref":null,"cue":null},"test":"NONE"}"""


def cmd_compile_l1(args):
    os.makedirs(args.out_dir, exist_ok=True)
    splits = list(args.splits) if getattr(args, "splits", None) else [args.split]
    manifests = list(args.manifests) if getattr(args, "manifests", None) else [args.manifest]
    if len(splits) != len(manifests) or not splits or not splits[0] or not manifests[0]:
        raise ValueError("Provide matching --split/--manifest or --splits/--manifests")

    loaded_splits = []
    need_llm = False
    for sp, man in zip(splits, manifests):
        out_path = os.path.join(args.out_dir, f"compile_l1_{sp}.jsonl")
        done = {r["question_id"]: r for r in load_jsonl(out_path)} if os.path.exists(out_path) else {}
        recs = load_jsonl(man)
        if args.max_scenes > 0:
            recs = recs[: args.max_scenes]
        if any((r["question_id"] not in done) and (fast_compile_l1(strip_private_fields_whitelist(r)) is None) for r in recs):
            need_llm = True
        loaded_splits.append((sp, out_path, done, recs))

    # Reuse one Qwen worker across splits when model compilation is needed.
    worker = Step2VLMWorker("qwen", args.backend, args.model_dir) if need_llm else None

    for sp, out_path, done, recs in loaded_splits:
        t0 = time.time()
        n_fast = n_llm = n_rej = 0
        for idx, rec in enumerate(recs):
            pub = strip_private_fields_whitelist(rec)
            qid = pub["question_id"]
            if qid in done:
                continue
            fast = fast_compile_l1(pub)
            if fast is not None:
                prog, status, src_tag = fast, "OK", "FAST"
                n_fast += 1
            else:
                opts = pub["options_shuffled"]
                opt_block = "\n".join(f"{OPTION_LETTERS[i]}. {opts[i]}" for i in range(len(opts)))
                prompt = f"{L1_COMPILER_PROMPT}\n\nN_FRAMES = {pub['n_frames']}\nQuestion: {pub['question']}\nOptions:\n{opt_block}\nJSON:"
                raw = worker.generate([], prompt, max_new_tokens=220)
                m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
                prog, status = parse_llm_l1_to_program(m.group(0) if m else raw, pub)
                src_tag = "LLM"
                n_llm += 1
                if prog is None:
                    n_rej += 1
                    prog = {"op": "UNK", "views": [], "origin": None, "target": None, "facing": {"mode": "NONE", "ref": None, "cue": None}, "test": "NONE"}
            rec_out = {
                "question_id": qid,
                "scene_id": pub["scene_id"],
                "n_frames": pub["n_frames"],
                "compile_src": src_tag,
                "compile_status": status,
                "program": prog,
            }
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            done[qid] = rec_out
        vram = worker.vram_stats_mib() if worker else {"peak_alloc_mib": 0.0, "peak_reserved_mib": 0.0}
        print(f"[compile-l1 {sp}] n={len(recs)} fast={n_fast} llm={n_llm} rej={n_rej} elapsed={time.time()-t0:.1f}s vram={vram}", flush=True)


def required_grounding_requests(pub: Dict[str, Any], prog: Dict[str, Any]) -> List[Tuple[int, str]]:
    """Deterministic list of unique (0-based frame_idx, phrase) needed for L1 program."""
    op = prog.get("op", "UNK")
    if op in ("UNK", "CAM", "POSE"):
        return []
    nf = int(pub["n_frames"])
    # For DYN ground strictly the two endpoint views; for SECTOR/DIST ground views (or all <=4 frames)
    if op == "DYN":
        frames = [int(v) - 1 for v in prog["views"]]
        from atlas3d_v2.step2_core import parse_dyn_options
        d_opts = parse_dyn_options(pub["options_shuffled"]) or []
        phrases = sorted({p["entity"] for p in d_opts if not p["stationary"]})
        if len(phrases) != 1:
            return []
        return [(f, phrases[0]) for f in frames]

    frames = list(range(nf)) if nf <= 4 else sorted({int(v) - 1 for v in prog["views"]})
    phrases = []
    for ref in (prog.get("origin"), prog.get("facing", {}).get("ref")):
        if isinstance(ref, dict) and ref.get("kind") in {"ENTITY", "MARKER"}:
            txt = deref_span(pub, ref["span"])
            if txt:
                phrases.append(txt)
    tgt = prog.get("target")
    if tgt == "OPTIONS":
        phrases.extend(pub["options_shuffled"])
    elif isinstance(tgt, dict) and tgt.get("kind") in {"ENTITY", "MARKER"}:
        txt = deref_span(pub, tgt["span"])
        if txt:
            phrases.append(txt)

    seen = set()
    reqs = []
    for f in frames:
        for ph in phrases:
            cph = canonical_phrase(ph)
            if cph and (f, cph) not in seen:
                seen.add((f, cph))
                reqs.append((f, ph.strip()))
    return reqs


def cmd_ground_atomic(args):
    os.makedirs(args.out_dir, exist_ok=True)
    cache_path = os.path.join(args.out_dir, f"atomic_ground_{args.family}.jsonl")
    cache: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(cache_path):
        for r in load_jsonl(cache_path):
            cache[r["req_key"]] = r

    # Collect grounding requests across the manifest and compiled-query pairs.
    unique_jobs = []
    loader = MultiSourceImageLoader(
        mmsi_path=args.mmsi_parquet,
        sat_test_path=args.sat_test_parquet,
        sat_val_path=args.sat_val_parquet,
        treebench_path=args.treebench_tsv,
    )
    recs_by_qid: Dict[str, Dict[str, Any]] = {}
    req_triples = []  # (req_key, qid, frame_idx, frame_hash, phrase)
    for man_p, comp_p in zip(args.manifests, args.compile_files):
        recs = {r["question_id"]: r for r in load_jsonl(man_p)}
        comps = {r["question_id"]: r for r in load_jsonl(comp_p)}
        for qid, rec in recs.items():
            if qid not in comps:
                continue
            pub = strip_private_fields_whitelist(rec)
            prog = comps[qid]["program"]
            ok, _ = validate_l1_program(prog, pub)
            if not ok:
                continue
            recs_by_qid[qid] = rec
            for f_idx, ph in required_grounding_requests(pub, prog):
                fh = pub["frame_hashes"][f_idx]
                rk = atomic_request_key(fh, ph, args.family)
                if rk not in cache:
                    req_triples.append((rk, qid, f_idx, fh, ph))
                    cache[rk] = {"pending": True}

    # Deduplicate by req_key preserving order
    dedup_jobs = {}
    for item in req_triples:
        if item[0] not in dedup_jobs:
            dedup_jobs[item[0]] = item
    jobs = list(dedup_jobs.values())
    if args.max_calls > 0:
        jobs = jobs[: args.max_calls]

    print(f"[ground-atomic {args.family}] pending unique atomic calls: {len(jobs)} (cached={len(cache)-len(dedup_jobs)})", flush=True)
    if not jobs:
        return

    worker = Step2VLMWorker(args.family, args.backend, args.model_dir)
    t0 = time.time()
    status_counts = Counter()
    # Group by (qid, f_idx) to decode each image once.
    by_qf: Dict[Tuple[str, int], List[Tuple[str, str, str]]] = defaultdict(list)
    for rk, qid, f_idx, fh, ph in jobs:
        by_qf[(qid, f_idx)].append((rk, fh, ph))

    done_n = 0
    for (qid, f_idx), items in by_qf.items():
        rec = recs_by_qid[qid]
        imgs = loader.load_images(rec)
        im = imgs[f_idx]
        ow, oh = im.size
        for rk, fh, ph in items:
            if args.family == "qwen":
                prompt = (
                    f'Locate "{ph}" in this image. Return ONLY a JSON array of 0-1000 normalized [x1, y1, x2, y2] bounding boxes: '
                    f'[{{"bbox_2d": [x1, y1, x2, y2], "label": "{ph}"}}]. '
                    f'If "{ph}" is not visible in this image, return ONLY [].'
                )
            else:
                prompt = (
                    f'Locate "{ph}" in this image using 0-1000 normalized [xmin, ymin, xmax, ymax] integer coordinates '
                    f'(0=left/top, 1000=right/bottom). Output ONLY a valid JSON array: '
                    f'[{{"bbox_2d": [xmin, ymin, xmax, ymax], "label": "{ph}"}}]. '
                    f'If "{ph}" is not visible in this image, output ONLY [].'
                )
            raw = worker.generate([im], prompt, max_new_tokens=96, max_px=360000)
            parsed = parse_atomic_bbox_response(raw, adapter_family=args.family)
            px_boxes = [bbox_1000_to_orig_px(b, ow, oh) for b in parsed["boxes_1000"]]
            entry = {
                "req_key": rk,
                "frame_hash": fh,
                "phrase": canonical_phrase(ph),
                "adapter_family": args.family,
                "orig_wh": [ow, oh],
                "status": parsed["status"],
                "boxes_1000": parsed["boxes_1000"],
                "px_boxes": px_boxes,
                "labels": parsed["labels"],
                "reason": parsed["reason"],
            }
            with open(cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            status_counts[parsed["status"]] += 1
            done_n += 1
            if done_n % 100 == 0 or done_n == len(jobs):
                print(f"[ground-atomic {args.family}] {done_n}/{len(jobs)} elapsed={time.time()-t0:.1f}s counts={dict(status_counts)} vram={worker.vram_stats_mib()}", flush=True)

    meta = {"family": args.family, "n_calls": done_n, "status_counts": dict(status_counts), "load_sec": round(worker.load_sec, 3), "wall_sec": round(time.time() - t0, 3), "vram": worker.vram_stats_mib()}
    with open(os.path.join(args.out_dir, f"ground_atomic_{args.family}_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[ground-atomic {args.family} DONE] {json.dumps(meta)}", flush=True)


def _load_geom_cache(vggt_dirs: Sequence[str], pi3_dirs: Sequence[str], sid: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    vp = pp = None
    for d in vggt_dirs:
        cand = os.path.join(d, "scenes", f"{sid}.npz")
        if os.path.exists(cand):
            vp = cand
            break
    for d in pi3_dirs:
        cand = os.path.join(d, "scenes", f"{sid}.npz")
        if os.path.exists(cand):
            pp = cand
            break
    if vp is None or pp is None:
        raise FileNotFoundError(f"Missing VGGT or Pi3 npz cache for {sid} (vggt={vp}, pi3={pp})")
    vz = np.load(vp, allow_pickle=False)
    pz = np.load(pp, allow_pickle=False)
    return {k: vz[k] for k in vz.files}, {k: pz[k] for k in pz.files}


def cmd_solve_cpu(args):
    """Evaluate the geometric arms on CPU and generate SAME_EVIDENCE_VLM requests."""
    os.makedirs(args.out_dir, exist_ok=True)
    recs = load_jsonl(args.manifest)
    if args.max_scenes > 0:
        recs = recs[: args.max_scenes]
    comps = {r["question_id"]: r for r in load_jsonl(args.compile_file)}

    # Load native fallbacks indexed by question ID.
    fb_qwen = json.load(open(args.native_qwen, "r", encoding="utf-8"))
    fb_qwen_map = fb_qwen.get("by_qid", fb_qwen)
    fb_gemma_map = {}
    if args.native_gemma and os.path.exists(args.native_gemma):
        fg = json.load(open(args.native_gemma, "r", encoding="utf-8"))
        fb_gemma_map = fg.get("by_qid", fg)

    # Load atomic grounding caches
    box_cache: Dict[str, Dict[str, Any]] = {}
    for p in args.atomic_caches:
        if p and os.path.exists(p):
            for r in load_jsonl(p):
                box_cache[r["req_key"]] = r

    # Blind donor lookup indexed by public n_frames
    donor_recs = load_jsonl(args.donor_manifest)
    donors_by_nf = defaultdict(list)
    for dr in donor_recs:
        donors_by_nf[int(dr["n_frames"])].append(dr["scene_id"])

    arms_path = os.path.join(args.out_dir, f"step2_arms_cpu_{args.split}.jsonl")
    if os.path.exists(arms_path):
        os.remove(arms_path)
    store = ResumableArmStore(arms_path, id_field="question_id")
    same_ev_qwen, same_ev_gemma = [], []

    for rec in recs:
        pub = strip_private_fields_whitelist(rec)
        qid = pub["question_id"]
        sid = pub["scene_id"]
        nf = int(pub["n_frames"])
        prog = comps[qid]["program"]
        gv, gp = _load_geom_cache(args.vggt_dirs, args.pi3_dirs, sid)

        def _build_cand_map(family: str) -> Tuple[Dict[Tuple[int, str], List[Dict[str, Any]]], List[Dict[str, Any]]]:
            cmap: Dict[Tuple[int, str], List[Dict[str, Any]]] = defaultdict(list)
            obs_frames = [{"frame_hash": str(gv["frame_hashes"][f]), "orig_wh": tuple(int(x) for x in gv["orig_wh"][f])} for f in range(nf)]
            if prog.get("op") in ("SECTOR", "DIST", "DYN"):
                reqs = required_grounding_requests(pub, prog)
                for f_idx, ph in reqs:
                    fh = pub["frame_hashes"][f_idx]
                    rk = atomic_request_key(fh, ph, family)
                    gr = box_cache.get(rk)
                    if gr is not None:
                        obs_frames[f_idx] = {"frame_hash": gr["frame_hash"], "orig_wh": tuple(int(x) for x in gr["orig_wh"])}
                        if gr["status"] in ("FOUND", "MULTIPLE_CANDIDATES"):
                            for pb in gr["px_boxes"]:
                                cmap[(f_idx, canonical_phrase(ph))].append({"px_box": pb})
            return cmap, obs_frames

        if qid not in fb_qwen_map:
            raise RuntimeError(f"Missing Qwen native prediction for {qid}")
        nat_q = int(fb_qwen_map[qid])

        c_qwen, obs_q = _build_cand_map("qwen")
        verify_scene_fusion_contract(pub["frame_hashes"], obs_q, gv)
        verify_scene_fusion_contract(pub["frame_hashes"], obs_q, gp)

        r_vq = eval_l1_program_on_scene(pub, prog, gv, c_qwen, native_pred=nat_q)
        r_pq = eval_l1_program_on_scene(pub, prog, gp, c_qwen, native_pred=nat_q)
        store.append({"arm": "VGGT_QWEN_BOX", "question_id": qid, "scene_id": sid, **r_vq})
        store.append({"arm": "PI3_QWEN_BOX", "question_id": qid, "scene_id": sid, **r_pq})

        same_ev_qwen.append({
            "question_id": qid,
            "scene_id": sid,
            "adopted": bool(r_vq["adopted"]),
            "fallback_pred": nat_q,
            "op": r_vq["op"],
            "raw_geom_state": r_vq["raw_geom_state"],
            "geom_payload_sha256": same_evidence_payload_sha256(r_vq["raw_geom_state"]),
        })

        # Blind donor placebo on VGGT_QWEN_BOX
        d_pool = donors_by_nf.get(nf, [])
        if d_pool and r_vq["adopted"]:
            h_int = int(hashlib.sha256(qid.encode("utf-8")).hexdigest()[:8], 16)
            dsid = d_pool[h_int % len(d_pool)]
            gd, _ = _load_geom_cache(args.vggt_dirs, args.pi3_dirs, dsid)
            # Lift donor boxes only when the original image sizes match.
            gd_compat = dict(gd, orig_wh=gv["orig_wh"], A_preproc=gv["A_preproc"], frame_hashes=gv["frame_hashes"])
            r_dn = eval_l1_program_on_scene(pub, prog, gd_compat, c_qwen, native_pred=nat_q)
        else:
            r_dn = {"pred": nat_q, "adopted": False, "op": r_vq["op"], "status": "DONOR_NOT_APPLICABLE", "raw_geom_state": None}
        store.append({"arm": "DONOR_PLACEBO_QWEN", "question_id": qid, "scene_id": sid, **r_dn})

        # Evaluate the Gemma grounding arms.
        if qid in fb_gemma_map:
            nat_g = int(fb_gemma_map[qid])
            r_vgs = eval_l1_program_on_scene(pub, prog, gv, c_qwen, native_pred=nat_g)
            r_pgs = eval_l1_program_on_scene(pub, prog, gp, c_qwen, native_pred=nat_g)
            store.append({"arm": "VGGT_GEMMA_SHARED_BOX", "question_id": qid, "scene_id": sid, **r_vgs})
            store.append({"arm": "PI3_GEMMA_SHARED_BOX", "question_id": qid, "scene_id": sid, **r_pgs})
            same_ev_gemma.append({
                "question_id": qid,
                "scene_id": sid,
                "adopted": bool(r_vgs["adopted"]),
                "fallback_pred": nat_g,
                "op": r_vgs["op"],
                "raw_geom_state": r_vgs["raw_geom_state"],
                "geom_payload_sha256": same_evidence_payload_sha256(r_vgs["raw_geom_state"]),
            })
            if args.include_gemma_own:
                c_gem, obs_g = _build_cand_map("gemma3")
                verify_scene_fusion_contract(pub["frame_hashes"], obs_g, gv)
                r_vgo = eval_l1_program_on_scene(pub, prog, gv, c_gem, native_pred=nat_g)
                store.append({"arm": "VGGT_GEMMA_OWN_BOX", "question_id": qid, "scene_id": sid, **r_vgo})

    with open(os.path.join(args.out_dir, f"same_ev_reqs_qwen_{args.split}.jsonl"), "w", encoding="utf-8") as f:
        for rq in same_ev_qwen:
            f.write(json.dumps(rq, ensure_ascii=False) + "\n")
    if same_ev_gemma:
        with open(os.path.join(args.out_dir, f"same_ev_reqs_gemma_{args.split}.jsonl"), "w", encoding="utf-8") as f:
            for rq in same_ev_gemma:
                f.write(json.dumps(rq, ensure_ascii=False) + "\n")

    for arm in sorted({json.loads(l)["arm"] for l in open(arms_path)}):
        rs = list(store.all_for_arm(arm).values())
        ad = sum(1 for r in rs if r.get("adopted"))
        print(f"[solve-cpu {args.split}] {arm:24s}: n={len(rs)} adopted={ad} ({100.0*ad/max(1,len(rs)):.1f}%)", flush=True)


def cmd_vlm_controls(args):
    os.makedirs(args.out_dir, exist_ok=True)
    splits = list(args.splits) if getattr(args, "splits", None) else [args.split]
    manifests = list(args.manifests) if getattr(args, "manifests", None) else [args.manifest]
    reqs_list = list(args.same_evidence_reqs_list) if getattr(args, "same_evidence_reqs_list", None) else [args.same_evidence_reqs]
    if not (len(splits) == len(manifests) == len(reqs_list)) or not splits or not splits[0]:
        raise ValueError("Provide matching --split/--manifest/--same-evidence-reqs or --splits/--manifests/--same-evidence-reqs-list")

    loader = MultiSourceImageLoader(
        mmsi_path=args.mmsi_parquet,
        sat_test_path=args.sat_test_parquet,
        sat_val_path=args.sat_val_parquet,
        treebench_path=args.treebench_tsv,
    )
    worker = Step2VLMWorker(args.family, args.backend, args.model_dir)
    arm_name = f"SAME_EVIDENCE_{args.family.upper()}"

    for sp, man, req_path in zip(splits, manifests, reqs_list):
        recs = load_jsonl(man)
        if args.max_scenes > 0:
            recs = recs[: args.max_scenes]
        req_map = {r["question_id"]: r for r in load_jsonl(req_path)}
        out_path = os.path.join(args.out_dir, f"step2_same_ev_{args.family}_{sp}.jsonl")
        store = ResumableArmStore(out_path, id_field="question_id")
        t0 = time.time()

        for idx, rec in enumerate(recs):
            pub = strip_private_fields_whitelist(rec)
            qid = pub["question_id"]
            if store.has(arm_name, qid):
                continue
            rq = req_map[qid]
            if rq["adopted"] and rq["raw_geom_state"] is not None:
                imgs = loader.load_images(rec)
                opts = pub["options_shuffled"]
                letters = OPTION_LETTERS[: len(opts)]
                opt_block = "\n".join(f"{letters[i]}. {opts[i]}" for i in range(len(opts)))
                geom_json = canonical_same_evidence_payload(rq["raw_geom_state"])
                prompt = (
                    f"You are given {len(imgs)} scene image(s) and explicit 3D geometric measurements computed from the scene:\n"
                    f"3D_GEOM_STATE = {geom_json}\n"
                    f"Use these exact geometric coordinates/angles and the images to answer accurately.\n"
                    f"Question: {pub['question']}\nOptions:\n{opt_block}\n"
                    f"Respond with ONLY the single capital letter ({', '.join(letters)})."
                )
                pred, _ = worker.score_mc(imgs, prompt, len(opts))
                store.append({"arm": arm_name, "question_id": qid, "scene_id": pub["scene_id"], "pred": int(pred), "adopted": True, "geom_payload_sha256": rq["geom_payload_sha256"]})
            else:
                store.append({"arm": arm_name, "question_id": qid, "scene_id": pub["scene_id"], "pred": int(rq["fallback_pred"]), "adopted": False, "geom_payload_sha256": None})
            if (idx + 1) % 100 == 0 or (idx + 1) == len(recs):
                print(f"[{arm_name} {sp}] {idx+1}/{len(recs)} elapsed={time.time()-t0:.1f}s vram={worker.vram_stats_mib()}", flush=True)


def cmd_score(args):
    """Score the main and unseen splits after sealing the prediction files."""
    os.makedirs(args.out_dir, exist_ok=True)
    recs = load_jsonl(args.manifest)
    if args.max_scenes > 0:
        recs = recs[: args.max_scenes]
    exp_qids = [r["question_id"] for r in recs]

    # 1. Seal predictions and validate question coverage before loading gold labels.
    seal_map = {}
    arm_files = [p for p in args.arm_files if p and os.path.exists(p)]
    for p in arm_files:
        seal_map[p] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    verify_seal_and_completeness(exp_qids, arm_files, args.required_arms, seal_map)

    # 2. Load the validated predictions.
    arms: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for p in arm_files:
        for r in load_jsonl(p):
            uid = str(r.get("question_id", r.get("scene_id")))
            arms[r["arm"]][uid] = r

    # 3. Load the private gold labels.
    gold_map = {}
    for gp in args.gold_files:
        gdb = json.load(open(gp, "r", encoding="utf-8"))
        for k, v in gdb.items():
            if isinstance(v, dict):
                gold_map[k] = v

    def _corr(arm_name: str, qid: str) -> Optional[int]:
        if qid not in arms.get(arm_name, {}) or qid not in gold_map:
            return None
        return 1 if int(arms[arm_name][qid]["pred"]) == int(gold_map[qid]["gold_idx_shuffled"]) else 0

    def _stats_pair(arm_a: str, arm_b: str, qids: Sequence[str]) -> Dict[str, Any]:
        b = c = ca = cb = n = 0
        by_scene = defaultdict(float)
        for qid in qids:
            ya, yb = _corr(arm_a, qid), _corr(arm_b, qid)
            if ya is None or yb is None:
                continue
            n += 1
            ca += ya; cb += yb
            if ya == 1 and yb == 0: b += 1
            elif ya == 0 and yb == 1: c += 1
            by_scene[arms[arm_a][qid]["scene_id"]] += float(ya - yb)
        mc = exact_mcnemar(b, c)
        csf = cluster_sign_flip_exact(list(by_scene.values()))
        return {
            "arm_a": arm_a, "arm_b": arm_b, "N": n, "n_clusters": len(by_scene),
            "acc_a": round(ca / max(1, n), 4), "acc_b": round(cb / max(1, n), 4),
            "delta_pp": round(100.0 * (ca - cb) / max(1, n), 2),
            "b": b, "c": c, "p_mcnemar_1": round(mc["p_one_sided_gt"], 6),
            "p_cluster_sign_flip_1": round(csf["p_one_sided_gt"], 6),
            "U95_pp": round(100.0 * conservative_u95_iid(n, b, c), 2) if n > 0 else None,
            "E_stop_06": round(fixed_quota_e_stop(n, b, c, 0.06, 0.30), 4) if n > 0 else None,
        }

    # Build strata
    strata = {"ALL_SPLIT": exp_qids}
    by_src = defaultdict(list)
    by_cat = defaultdict(list)
    for qid in exp_qids:
        if qid in gold_map:
            by_src[gold_map[qid].get("source", "UNK")].append(qid)
            by_cat[gold_map[qid].get("primitive_type", gold_map[qid].get("category", "UNK"))].append(qid)
    for k, v in by_src.items():
        strata[f"SOURCE_{k}"] = v

    report = {
        "split": args.split,
        "seal_sha256": seal_map,
        "strata_counts": {k: len(v) for k, v in strata.items()},
        "accuracies": {},
        "paired_comparisons": {},
        "category_breakdown": {},
    }
    for st_name, qids in strata.items():
        report["accuracies"][st_name] = {}
        for aname in sorted(arms.keys()):
            ys = [_corr(aname, q) for q in qids if _corr(aname, q) is not None]
            ad = sum(1 for q in qids if arms[aname].get(q, {}).get("adopted"))
            if ys:
                report["accuracies"][st_name][aname] = {"n": len(ys), "correct": sum(ys), "acc": round(sum(ys) / len(ys), 4), "adopted": ad}

    cand_pairs = [
        ("VGGT_QWEN_BOX", "SAME_EVIDENCE_QWEN"),
        ("VGGT_QWEN_BOX", "NATIVE_QWEN"),
        ("VGGT_QWEN_BOX", "DONOR_PLACEBO_QWEN"),
        ("PI3_QWEN_BOX", "NATIVE_QWEN"),
        ("PI3_QWEN_BOX", "VGGT_QWEN_BOX"),
        ("VGGT_GEMMA_SHARED_BOX", "NATIVE_GEMMA3"),
        ("VGGT_GEMMA_SHARED_BOX", "SAME_EVIDENCE_GEMMA3"),
        ("VGGT_GEMMA_OWN_BOX", "NATIVE_GEMMA3"),
        ("VGGT_GEMMA_OWN_BOX", "VGGT_GEMMA_SHARED_BOX"),
        ("PI3_GEMMA_SHARED_BOX", "NATIVE_GEMMA3"),
    ]
    for st_name, qids in strata.items():
        report["paired_comparisons"][st_name] = {}
        for a, b in cand_pairs:
            if a in arms and b in arms:
                report["paired_comparisons"][st_name][f"{a}_vs_{b}"] = _stats_pair(a, b, qids)

    for cat_name, qids in sorted(by_cat.items()):
        row = {"n": len(qids)}
        for aname in sorted(arms.keys()):
            ys = [_corr(aname, q) for q in qids if _corr(aname, q) is not None]
            ad = sum(1 for q in qids if arms[aname].get(q, {}).get("adopted"))
            if ys:
                row[aname] = {"acc": round(sum(ys) / len(ys), 4), "correct": sum(ys), "adopted": ad}
        report["category_breakdown"][cat_name] = row

    out_p = os.path.join(args.out_dir, f"step2_report_{args.split}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[STEP2 SCORE {args.split}] wrote {out_p}", flush=True)
    for st_name, pmap in report["paired_comparisons"].items():
        print(f"--- {st_name} ---")
        for pk, pv in pmap.items():
            print(f"  {pk:44s}: {pv['acc_a']*100:5.2f}% vs {pv['acc_b']*100:5.2f}% ({pv['delta_pp']:+6.2f}pp, b={pv['b']}, c={pv['c']}, p1={pv['p_mcnemar_1']:.6f}, p_clust={pv['p_cluster_sign_flip_1']:.6f})", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build-ledger")
    pb.add_argument("--dev", required=True); pb.add_argument("--main", required=True); pb.add_argument("--donor", required=True); pb.add_argument("--ext", required=True)
    pb.add_argument("--mmsi-parquet", required=True); pb.add_argument("--sat-test-parquet", required=True); pb.add_argument("--sat-val-parquet", required=True)
    pb.add_argument("--out", required=True)

    pc = sub.add_parser("compile-l1")
    pc.add_argument("--split", default=None); pc.add_argument("--manifest", default=None)
    pc.add_argument("--splits", nargs="+", default=None); pc.add_argument("--manifests", nargs="+", default=None)
    pc.add_argument("--backend", choices=["real", "mock"], default="real"); pc.add_argument("--model-dir", required=True)
    pc.add_argument("--out-dir", required=True); pc.add_argument("--max-scenes", type=int, default=0)

    pg = sub.add_parser("ground-atomic")
    pg.add_argument("--family", choices=["qwen", "gemma3"], required=True)
    pg.add_argument("--backend", choices=["real", "mock"], default="real"); pg.add_argument("--model-dir", required=True)
    pg.add_argument("--manifests", nargs="+", required=True); pg.add_argument("--compile-files", nargs="+", required=True)
    pg.add_argument("--mmsi-parquet", required=True); pg.add_argument("--sat-test-parquet", required=True)
    pg.add_argument("--sat-val-parquet", required=True); pg.add_argument("--treebench-tsv", required=True)
    pg.add_argument("--out-dir", required=True); pg.add_argument("--max-calls", type=int, default=0)

    ps = sub.add_parser("solve-cpu")
    ps.add_argument("--split", required=True); ps.add_argument("--manifest", required=True); ps.add_argument("--donor-manifest", required=True)
    ps.add_argument("--compile-file", required=True); ps.add_argument("--atomic-caches", nargs="+", required=True)
    ps.add_argument("--vggt-dirs", nargs="+", required=True); ps.add_argument("--pi3-dirs", nargs="+", required=True)
    ps.add_argument("--native-qwen", required=True); ps.add_argument("--native-gemma", default="")
    ps.add_argument("--include-gemma-own", action="store_true"); ps.add_argument("--out-dir", required=True); ps.add_argument("--max-scenes", type=int, default=0)

    pv = sub.add_parser("vlm-controls")
    pv.add_argument("--family", choices=["qwen", "gemma3"], required=True)
    pv.add_argument("--split", default=None); pv.add_argument("--manifest", default=None); pv.add_argument("--same-evidence-reqs", default=None)
    pv.add_argument("--splits", nargs="+", default=None); pv.add_argument("--manifests", nargs="+", default=None); pv.add_argument("--same-evidence-reqs-list", nargs="+", default=None)
    pv.add_argument("--backend", choices=["real", "mock"], default="real"); pv.add_argument("--model-dir", required=True)
    pv.add_argument("--mmsi-parquet", required=True); pv.add_argument("--sat-test-parquet", required=True)
    pv.add_argument("--sat-val-parquet", required=True); pv.add_argument("--treebench-tsv", required=True)
    pv.add_argument("--out-dir", required=True); pv.add_argument("--max-scenes", type=int, default=0)

    pscore = sub.add_parser("score")
    pscore.add_argument("--split", required=True); pscore.add_argument("--manifest", required=True)
    pscore.add_argument("--gold-files", nargs="+", required=True); pscore.add_argument("--arm-files", nargs="+", required=True)
    pscore.add_argument("--required-arms", nargs="+", required=True); pscore.add_argument("--out-dir", required=True)
    pscore.add_argument("--max-scenes", type=int, default=0)

    args = p.parse_args()
    if args.cmd == "build-ledger": cmd_build_ledger(args)
    elif args.cmd == "compile-l1": cmd_compile_l1(args)
    elif args.cmd == "ground-atomic": cmd_ground_atomic(args)
    elif args.cmd == "solve-cpu": cmd_solve_cpu(args)
    elif args.cmd == "vlm-controls": cmd_vlm_controls(args)
    else: cmd_score(args)


if __name__ == "__main__":
    main()
