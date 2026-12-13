"""Score multiple-choice options with vision-language models.

Supports single-device and balanced dual-device placement with CUDA visibility
and UUID checks. Requires last-token logits with shape [1, 1, V] and validates
option tokens both in isolation and after the chat generation prefix.
Disables pan-and-scan for Gemma 3 and records processor and CUDA settings.
"""

import hashlib
import inspect
import json
import os
import re
import subprocess
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from atlas3d_v2.contract_guard_v1 import verify_single_token_options
from atlas3d_v2.step3_3dsr_adapter import OPTION_LETTERS_9


def query_nvidia_smi_visible() -> List[Dict[str, Any]]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        rows = []
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        vis_idx = [x.strip() for x in vis.split(",") if x.strip()] if vis else None
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                idx_s = parts[0]
                if vis_idx and (idx_s not in vis_idx and parts[1] not in vis_idx):
                    continue
                rows.append({
                    "gpu_idx": idx_s,
                    "uuid": parts[1],
                    "name": parts[2],
                    "mem_used_mib": int(parts[3]),
                    "mem_total_mib": int(parts[4]),
                })
        return rows
    except Exception:
        return []


def resize_max_pixels(im: Image.Image, max_pixels: int) -> Image.Image:
    w, h = im.size
    if w * h <= max_pixels:
        return im
    scale = (float(max_pixels) / float(w * h)) ** 0.5
    nw = max(32, int(round(w * scale)))
    nh = max(32, int(round(h * scale)))
    return im.resize((nw, nh), Image.BILINEAR)


class Batch4VLMWorker:
    def __init__(
        self,
        family: str,
        backend: str,
        model_dir: str,
        device_mode: str = "single",
        max_memory_gib_per_gpu: Optional[int] = None,
        use_logits_to_keep: bool = True,
        require_exact_n_gpus: Optional[int] = None,
    ):
        self.family = family
        self.backend = backend
        self.model_dir = model_dir
        self.device_mode = device_mode
        self.use_logits_to_keep = bool(use_logits_to_keep)
        self.supports_logits_to_keep = False
        self.torch = None
        self.model = None
        self.processor = None
        self.letter_token_ids: Dict[str, int] = {}
        self.processor_snapshot: Dict[str, Any] = {}
        t0 = time.time()

        if backend == "mock":
            self.load_sec = time.time() - t0
            self.processor_snapshot = {
                "backend": "mock",
                "family": family,
                "device_mode": device_mode,
                "use_logits_to_keep": self.use_logits_to_keep,
            }
            return

        import torch
        from transformers import AutoProcessor

        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        self.torch = torch
        n_vis = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if require_exact_n_gpus is not None and n_vis != int(require_exact_n_gpus):
            raise RuntimeError(f"Expected {require_exact_n_gpus} visible CUDA devices, got {n_vis}")

        if device_mode == "balanced_2gpu":
            if n_vis != 2:
                raise RuntimeError(f"balanced_2gpu requires exactly 2 visible CUDA devices (set CUDA_VISIBLE_DEVICES to 2 UUIDs), got {n_vis}")
            dmap: Any = "balanced"
            mm_arg = {i: f"{int(max_memory_gib_per_gpu)}GiB" for i in range(n_vis)} if max_memory_gib_per_gpu else None
            use_devs = [0, 1]
        else:
            if n_vis < 1:
                raise RuntimeError("No visible CUDA device")
            dmap = "cuda:0"
            mm_arg = None
            use_devs = [0]

        for d_i in use_devs:
            torch.empty((1,), device=f"cuda:{d_i}")

        self.processor = AutoProcessor.from_pretrained(model_dir)
        if family == "gemma3" and hasattr(self.processor, "image_processor") and hasattr(self.processor.image_processor, "do_pan_and_scan"):
            self.processor.image_processor.do_pan_and_scan = False

        load_kwargs: Dict[str, Any] = {"torch_dtype": torch.bfloat16, "device_map": dmap}
        if mm_arg is not None:
            load_kwargs["max_memory"] = mm_arg

        if family == "qwen":
            from transformers import Qwen3VLForConditionalGeneration
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(model_dir, **load_kwargs).eval()
        elif family == "gemma3":
            from transformers import Gemma3ForConditionalGeneration
            self.model = Gemma3ForConditionalGeneration.from_pretrained(model_dir, **load_kwargs).eval()
        else:
            raise ValueError(f"Unknown family: {family}")

        try:
            sig = inspect.signature(self.model.forward)
            self.supports_logits_to_keep = "logits_to_keep" in sig.parameters
        except Exception:
            self.supports_logits_to_keep = False

        if self.use_logits_to_keep and not self.supports_logits_to_keep:
            raise RuntimeError(f"use_logits_to_keep=True requested on {family}/{model_dir} but model.forward lacks 'logits_to_keep'")

        tok = self.processor.tokenizer
        self.letter_token_ids = verify_single_token_options(tok, OPTION_LETTERS_9, processor=self.processor)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            for d_i in use_devs:
                torch.cuda.reset_peak_memory_stats(d_i)
        self.load_sec = time.time() - t0

        ip = getattr(self.processor, "image_processor", None)
        dev_map_dict = getattr(self.model, "hf_device_map", {}) or {}
        dev_placement_counts: Dict[str, int] = {}
        for dv in dev_map_dict.values():
            ks = str(dv)
            dev_placement_counts[ks] = dev_placement_counts.get(ks, 0) + 1

        from collections.abc import Mapping
        raw_size = getattr(ip, "size", None)
        if isinstance(raw_size, Mapping):
            raw_size = {str(k): v for k, v in raw_size.items()}
        elif raw_size is not None and hasattr(raw_size, "to_dict"):
            raw_size = raw_size.to_dict()
        elif raw_size is not None and not isinstance(raw_size, (dict, list, str, int, float, bool)):
            raw_size = dict(getattr(raw_size, "__dict__", {})) or str(raw_size)

        self.processor_snapshot = {
            "family": family,
            "device_mode": device_mode,
            "n_cuda_devices": n_vis,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "hf_device_placement_counts": dev_placement_counts,
            "supports_logits_to_keep": self.supports_logits_to_keep,
            "use_logits_to_keep": self.use_logits_to_keep,
            "vocab_size": len(tok),
            "letter_token_ids": dict(self.letter_token_ids),
            "do_pan_and_scan": getattr(ip, "do_pan_and_scan", None),
            "min_pixels": getattr(ip, "min_pixels", None),
            "max_pixels": getattr(ip, "max_pixels", None),
            "size": raw_size,
            "visible_gpus": query_nvidia_smi_visible(),
        }

    def close(self) -> None:
        self.model = None
        self.processor = None
        if self.torch is not None and self.torch.cuda.is_available():
            import gc
            gc.collect()
            self.torch.cuda.empty_cache()

    def vram_stats_mib(self) -> Dict[str, Any]:
        if self.torch is None or not self.torch.cuda.is_available():
            return {"peak_alloc_mib": 0.0, "peak_reserved_mib": 0.0, "per_gpu": []}
        n_vis = 2 if self.device_mode == "balanced_2gpu" else 1
        per = []
        tot_alloc = 0.0
        tot_res = 0.0
        for d_i in range(min(n_vis, self.torch.cuda.device_count())):
            a = float(self.torch.cuda.max_memory_allocated(d_i)) / (1024 ** 2)
            r = float(self.torch.cuda.max_memory_reserved(d_i)) / (1024 ** 2)
            per.append({"cuda_idx": d_i, "peak_alloc_mib": round(a, 2), "peak_reserved_mib": round(r, 2)})
            tot_alloc = max(tot_alloc, a)
            tot_res = max(tot_res, r)
        return {
            "peak_alloc_mib": round(tot_alloc, 2),
            "peak_reserved_mib": round(tot_res, 2),
            "per_gpu": per,
            "nvidia_smi": query_nvidia_smi_visible(),
        }

    def _prepare_inputs(self, imgs: Sequence[Image.Image], prompt: str, max_px: int) -> Tuple[Dict[str, Any], int]:
        scaled = [resize_max_pixels(im.convert("RGB"), max_px) for im in imgs]
        content = [{"type": "image", "image": im} for im in scaled]
        content.append({"type": "text", "text": prompt})
        msgs = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=scaled, return_tensors="pt")
        first_dev = next(self.model.parameters()).device
        inputs = {k: (v.to(first_dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
        seq_len = int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else 0
        return inputs, seq_len

    def score_mc(
        self,
        imgs: Sequence[Image.Image],
        prompt: str,
        n_opts: int = 4,
        max_px: int = 240000,
    ) -> Tuple[int, Dict[str, Any]]:
        letters = OPTION_LETTERS_9[:n_opts]
        if self.backend == "mock":
            h = int(hashlib.sha256(f"{len(imgs)}|{prompt}".encode("utf-8")).hexdigest()[:8], 16)
            return h % n_opts, {
                "mock": True,
                "seq_len": len(prompt) // 4,
                "logits_to_keep_used": self.use_logits_to_keep,
                "logits_shape": [1, 1 if self.use_logits_to_keep else 8, 128],
            }

        inputs, seq_len = self._prepare_inputs(imgs, prompt, max_px=max_px)
        fwd_kwargs = dict(inputs)
        fwd_kwargs["use_cache"] = False
        if self.use_logits_to_keep:
            fwd_kwargs["logits_to_keep"] = 1

        with self.torch.inference_mode():
            out = self.model(**fwd_kwargs)
            lshape = list(out.logits.shape)
            if self.use_logits_to_keep and (len(lshape) != 3 or int(lshape[1]) != 1):
                raise RuntimeError(f"Expected logits_to_keep=1 shape [B,1,V], got {lshape}")
            last_logits = out.logits[0, -1, :].float()
            scores = {L: float(last_logits[self.letter_token_ids[L]].item()) for L in letters}
        pred_L = max(letters, key=lambda x: scores[x])
        meta = {
            "seq_len": seq_len,
            "logits_to_keep_used": self.use_logits_to_keep,
            "logits_shape": lshape,
            "letter_scores": {k: round(v, 5) for k, v in scores.items()},
        }
        return letters.index(pred_L), meta

    def generate(
        self,
        imgs: Sequence[Image.Image],
        prompt: str,
        max_new_tokens: int = 96,
        max_px: int = 360000,
    ) -> str:
        if self.backend == "mock":
            if '"bbox_2d"' in prompt:
                m = re.search(r'Locate "([^"]+)"', prompt)
                lbl = m.group(1) if m else "object"
                return json.dumps([{"bbox_2d": [250, 250, 650, 700], "label": lbl}])
            return "A"
        inputs, _ = self._prepare_inputs(imgs, prompt, max_px=max_px)
        in_len = int(inputs["input_ids"].shape[1])
        with self.torch.inference_mode():
            gen = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        out_ids = gen[0, in_len:]
        return self.processor.tokenizer.decode(out_ids, skip_special_tokens=True).strip()
