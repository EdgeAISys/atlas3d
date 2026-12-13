#!/usr/bin/env python3
"""Generate native multiview multiple-choice fallback predictions for the unseen split.

Uses the NATIVE_MULTIVIEW prompt with Qwen3-VL-4B or Gemma-3-4B-IT and saves
predictions in resumable JSONL files using public inputs.
"""
import argparse
import json
import math
import os
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image

from atlas3d.image_loader import MultiSourceImageLoader
from atlas3d_v2.stats_v2 import ResumableArmStore, strip_private_fields_whitelist

OPTION_LETTERS = list("ABCDEFGHIJK")


def resize_max_pixels(img: Image.Image, max_pixels: int = 160000, align: int = 28) -> Image.Image:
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


def format_native_prompt(question: str, options: Sequence[str], n_orig_imgs: int) -> str:
    letters = OPTION_LETTERS[: len(options)]
    opt_block = "\n".join(f"{letters[i]}. {options[i]}" for i in range(len(options)))
    return (
        f"Look carefully at the {n_orig_imgs} scene view(s) and answer the multiple-choice question.\n"
        f"Question: {question}\n"
        f"Options:\n{opt_block}\n"
        f"Respond with ONLY the single capital letter ({', '.join(letters)})."
    )


class NativeMCWorker:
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

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_dir)
        if family == "qwen":
            from transformers import Qwen3VLForConditionalGeneration

            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_dir, torch_dtype=torch.bfloat16, device_map="cuda"
            ).eval()
        elif family == "gemma3":
            from transformers import Gemma3ForConditionalGeneration

            # Disable pan-and-scan to keep the image budget fixed.
            if hasattr(self.processor, "image_processor") and hasattr(self.processor.image_processor, "do_pan_and_scan"):
                self.processor.image_processor.do_pan_and_scan = False
            self.model = Gemma3ForConditionalGeneration.from_pretrained(
                model_dir, torch_dtype=torch.bfloat16, device_map="cuda"
            ).eval()
        else:
            raise ValueError(f"Unknown family: {family}")

        # Check that option letters A through K have distinct single-token encodings.
        tok = self.processor.tokenizer
        self.letter_token_ids: Dict[str, int] = {}
        seen_ids = set()
        for L in OPTION_LETTERS:
            ids = tok.encode(L, add_special_tokens=False)
            assert len(ids) >= 1, f"Empty token encoding for {L}"
            tid = ids[-1]
            self.letter_token_ids[L] = tid
            seen_ids.add(tid)
        assert len(seen_ids) == len(OPTION_LETTERS), "Duplicate option token IDs!"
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
            if self.family == "gemma3":
                content.append({"type": "image", "image": im_s})
            else:
                content.append({"type": "image", "image": im_s})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        if self.family == "gemma3":
            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.model.device)
        else:
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(
                text=[text],
                images=pil_imgs if pil_imgs else None,
                return_tensors="pt",
                padding=True,
            ).to(self.model.device)

        with torch.inference_mode():
            out = self.model(**inputs)
            logits = out.logits[0, -1]
        vals = [float(logits[self.letter_token_ids[L]].item()) for L in OPTION_LETTERS[:n_opts]]
        return int(np.argmax(vals)), vals


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--family", choices=["qwen", "gemma3"], required=True)
    p.add_argument("--backend", choices=["real", "mock"], default="real")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--mmsi-parquet", required=True)
    p.add_argument("--sat-test-parquet", required=True)
    p.add_argument("--sat-val-parquet", required=True)
    p.add_argument("--treebench-tsv", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-scenes", type=int, default=0)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    recs = [json.loads(l) for l in open(args.manifest, encoding="utf-8") if l.strip()]
    if args.max_scenes > 0:
        recs = recs[: args.max_scenes]

    loader = MultiSourceImageLoader(
        mmsi_path=args.mmsi_parquet,
        sat_test_path=args.sat_test_parquet,
        sat_val_path=args.sat_val_parquet,
        treebench_path=args.treebench_tsv,
    )
    worker = NativeMCWorker(args.family, args.backend, args.model_dir)
    arm_name = f"NATIVE_{args.family.upper()}"
    store_path = os.path.join(args.out_dir, f"native_{args.family}_{args.split}.jsonl")
    store = ResumableArmStore(store_path, id_field="question_id")

    t0 = time.time()
    for idx, rec in enumerate(recs):
        pub = strip_private_fields_whitelist(rec)
        sid = pub["scene_id"]
        qid = pub["question_id"]
        if store.has(arm_name, qid):
            continue
        imgs = loader.load_images(rec)
        prompt = format_native_prompt(pub["question"], pub["options_shuffled"], len(imgs))
        pred, logits = worker.score_mc(imgs, prompt, len(pub["options_shuffled"]))
        store.append({
            "arm": arm_name,
            "scene_id": sid,
            "question_id": qid,
            "pred": int(pred),
            "logits": [round(x, 4) for x in logits],
            "adopted": True,
        })
        if (idx + 1) % 50 == 0 or (idx + 1) == len(recs):
            print(f"[{arm_name} {args.split}] {idx+1}/{len(recs)} elapsed={time.time()-t0:.1f}s vram={worker.vram_stats_mib()}", flush=True)

    # Index native fallback predictions by question ID and scene ID.
    all_rows = list(store.all_for_arm(arm_name).values())
    fb_by_qid = {r["question_id"]: int(r["pred"]) for r in all_rows}
    fb_by_sid = {r["scene_id"]: int(r["pred"]) for r in all_rows}
    with open(os.path.join(args.out_dir, f"native_fallback_{args.family}_{args.split}.json"), "w", encoding="utf-8") as f:
        json.dump({"by_qid": fb_by_qid, "by_sid": fb_by_sid}, f)

    meta = {
        "arm": arm_name,
        "split": args.split,
        "n_done": len(all_rows),
        "load_sec": round(worker.load_sec, 3),
        "wall_sec": round(time.time() - t0, 3),
        "vram": worker.vram_stats_mib(),
    }
    with open(os.path.join(args.out_dir, f"native_{args.family}_{args.split}_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[{arm_name} {args.split} DONE] {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
