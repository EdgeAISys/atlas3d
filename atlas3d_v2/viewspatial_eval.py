#!/usr/bin/env python3
"""Evaluate the ATLAS-3D direction operators on deduplicated ViewSpatial-Bench.

Compile public queries, ground entities, and write sealed predictions for
the geometric solver, native VLMs, and SpecTable controls.

Direction predictions require a runner-up angular gap >= 4.5 deg.
The horizontal baseline must be >= 0.04*sigma_sc for azimuth operators.
The camera-relative 3D operator applies that threshold to the full displacement.

Use a multiview Sim(3) operator for scene-relative direction, a 3D direction
operator for camera-relative queries, and crop heading for person-relative
queries. Single-object orientation falls back to the native VLM.
"""
import argparse
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

WORK = "./data"
if WORK not in sys.path:
    sys.path.insert(0, WORK)

from atlas3d_v2.batch4_worker import resize_max_pixels
from atlas3d_v2.vsi_eval import (
    _fuse_entity_clouds,
    extract_core_gated_foreground_cloud,
)
from atlas3d_v2.step3_3dsr_adapter import OPTION_LETTERS_9

PUB_MANIFEST = f"{WORK}/v22_work/exp51_viewspatial/manifest_viewspatial_dedup_public.jsonl"
IMG_ROOT = f"{WORK}/v22_work/data/ViewSpatial_unpacked"
GEOM_DIR = f"{WORK}/v22_work/out/exp51_viewspatial/vggt_scenes"
OUT_DIR = f"{WORK}/v22_work/out/exp51_viewspatial"
MAX_FRAMES = 16


def _subsample_indices(n: int, k: int = MAX_FRAMES) -> List[int]:
    if n <= k:
        return list(range(n))
    return sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})


def _resolve_paths(rec: Dict[str, Any]) -> List[str]:
    rels = rec["image_paths_rel"]
    idxs = _subsample_indices(len(rels), MAX_FRAMES)
    return [os.path.join(IMG_ROOT, rels[i].replace("ViewSpatial-Bench/", "", 1)) for i in idxs]


def _clean_ent(s: str) -> str:
    s = s.strip().rstrip("?.!,;:")
    s = re.sub(r"^(?:the|a|an)\s+", "", s, flags=re.I)
    return s.strip()


def compile_viewspatial_query(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Compile public ViewSpatial-Bench queries with deterministic Protocol II rules."""
    qtype = rec["question_type"]
    q = rec["question"].strip()

    if qtype == "Person perspective - Scene Simulation Relative Direction":
        # Patterns: "If you stand at A facing B, where is C?" / "Imagine standing at A looking towards B, where is C?"
        # / "When positioned at A facing B, where can you find C?" / "Standing at A, gazing at B, where should C be?"
        pats = [
            r"(?:stand(?:ing)?|positioned)\s+at\s+(?:the\s+)?(.+?)(?:,)?\s+(?:facing|looking\s+towards?|gazing\s+at|turned\s+towards?)\s+(?:the\s+)?(.+?),\s+where\s+(?:is|are|can\s+you\s+find|should|would\s+you\s+find)\s+(?:the\s+)?(.+?)(?:\s+be|\s+located)?\??$",
            r"from\s+(?:the\s+)?(.+?)\s+(?:facing|looking\s+towards?)\s+(?:the\s+)?(.+?),\s+where\s+(?:is|are)\s+(?:the\s+)?(.+?)\??$",
        ]
        for pat in pats:
            m = re.search(pat, q, re.I)
            if m:
                a, b, c = _clean_ent(m.group(1)), _clean_ent(m.group(2)), _clean_ent(m.group(3))
                if a and b and c:
                    return {"op": "OP_VSI_DIR_8WAY", "stand": a, "face": b, "target": c, "entities": [a, b, c]}
        return {"op": "OUT_OF_SCOPE_PARSE", "entities": []}

    if qtype == "Camera perspective - Relative Direction":
        # Patterns: "location of A in comparison to B?" / "How is A positioned with respect to B?"
        # / "If you're looking at B, where would you find A?" / "where is A relative to B?"
        m = re.search(r"(?:location|position)\s+of\s+(?:the\s+)?(.+?)\s+(?:in\s+comparison\s+to|relative\s+to|with\s+respect\s+to|compared\s+to)\s+(?:the\s+)?(.+?)\??$", q, re.I)
        if m:
            tgt, ref = _clean_ent(m.group(1)), _clean_ent(m.group(2))
            return {"op": "OP_CAM_REL_DIR", "target": tgt, "ref": ref, "entities": [ref, tgt]}
        m = re.search(r"how\s+is\s+(?:the\s+)?(.+?)\s+(?:positioned|located|situated)\s+(?:with\s+respect\s+to|relative\s+to|compared\s+to|in\s+relation\s+to)\s+(?:the\s+)?(.+?)\??$", q, re.I)
        if m:
            tgt, ref = _clean_ent(m.group(1)), _clean_ent(m.group(2))
            return {"op": "OP_CAM_REL_DIR", "target": tgt, "ref": ref, "entities": [ref, tgt]}
        m = re.search(r"looking\s+at\s+(?:the\s+)?(.+?),\s+where\s+(?:would\s+you\s+find|is|can\s+you\s+find)\s+(?:the\s+)?(.+?)\??$", q, re.I)
        if m:
            ref, tgt = _clean_ent(m.group(1)), _clean_ent(m.group(2))
            return {"op": "OP_CAM_REL_DIR", "target": tgt, "ref": ref, "entities": [ref, tgt]}
        m = re.search(r"where\s+is\s+(?:the\s+)?(.+?)\s+(?:located\s+)?(?:relative\s+to|compared\s+to|with\s+respect\s+to|in\s+relation\s+to)\s+(?:the\s+)?(.+?)\??$", q, re.I)
        if m:
            tgt, ref = _clean_ent(m.group(1)), _clean_ent(m.group(2))
            return {"op": "OP_CAM_REL_DIR", "target": tgt, "ref": ref, "entities": [ref, tgt]}
        return {"op": "OUT_OF_SCOPE_PARSE", "entities": []}

    if qtype == "Person perspective - Relative Direction":
        if re.match(r"^which\s+hand\b", q, re.I):
            return {"op": "OUT_OF_SCOPE_OP", "entities": []}
        # Patterns:
        # 1) "From the perspective of A, (where is / in which direction is) B..."
        # 2) "From A's perspective, (where is / in which direction is) B..."
        m = re.search(r"(?:from\s+the\s+perspective\s+of|in\s+the\s+view\s+of|from\s+the\s+viewpoint\s+of)\s+(?:the\s+)?(.+?),\s+(?:where\s+is\s+(?:the\s+position\s+of\s+)?|in\s+which\s+direction\s+is\s+)?(?:the\s+)?(.+?)(?:\s+(?:was\s+in\s+what\s+position|is\s+in\s+what\s+position|are\s+in\s+which\s+direction|is\s+in\s+which\s+direction|located|positioned|in\s+relation|relative\s+to).*)?\??$", q, re.I)
        if m:
            ego, tgt = _clean_ent(m.group(1)), _clean_ent(m.group(2))
            if ego and tgt:
                return {"op": "OP_H_EGO_DIR", "ego": ego, "target": tgt, "entities": [ego, tgt]}
        m = re.search(r"from\s+(?:this\s+|the\s+)?(.+?)['’]s\s+perspective,\s+(?:in\s+which\s+direction\s+is\s+|where\s+(?:is|are)\s+(?:the\s+position\s+of\s+)?)?(?:the\s+)?(.+?)(?:\s+(?:located|positioned|standing|sitting|placed|relative\s+to|in\s+relation).*)?\??$", q, re.I)
        if m:
            ego, tgt = _clean_ent(m.group(1)), _clean_ent(m.group(2))
            if ego and tgt:
                return {"op": "OP_H_EGO_DIR", "ego": ego, "target": tgt, "entities": [ego, tgt]}
        m = re.search(r"(?:as|if\s+you\s+were|standing\s+in\s+the\s+position\s+of)\s+(?:the\s+)?(.+?),\s+where\s+(?:is|would)\s+(?:the\s+)?(.+?)(?:\s+be|\s+located)?\??$", q, re.I)
        if m:
            ego, tgt = _clean_ent(m.group(1)), _clean_ent(m.group(2))
            if ego and tgt:
                return {"op": "OP_H_EGO_DIR", "ego": ego, "target": tgt, "entities": [ego, tgt]}
        return {"op": "OUT_OF_SCOPE_PARSE", "entities": []}

    # Single-object appearance orientation is outside the supported geometric operators.
    return {"op": "OUT_OF_SCOPE_OP", "entities": []}


# Express direction options as unit vectors with +x right, +y up, and +z forward.
def _option_to_vec3(opt_str: str) -> Optional[np.ndarray]:
    s = opt_str.strip().lower().replace("_", "-").replace(" ", "-")
    toks = [t for t in s.split("-") if t]
    v = np.zeros(3, dtype=np.float64)
    known = False
    for t in toks:
        if t in ("right",):
            v[0] += 1.0; known = True
        elif t in ("left",):
            v[0] -= 1.0; known = True
        elif t in ("up", "above", "top"):
            v[1] += 1.0; known = True
        elif t in ("down", "below", "bottom"):
            v[1] -= 1.0; known = True
        elif t in ("front", "forward", "ahead"):
            v[2] += 1.0; known = True
        elif t in ("back", "behind", "backward"):
            v[2] -= 1.0; known = True
    n = float(np.linalg.norm(v))
    if not known or n < 1e-9:
        return None
    return v / n


def _option_to_az_deg(opt_str: str) -> Optional[float]:
    """Map 8-way planar direction to azimuth deg (0=front, +90=right, -90=left, 180=back)."""
    s = opt_str.strip().lower().replace("_", "-").replace(" ", "-")
    table = {
        "front": 0.0, "front-right": 45.0, "right-front": 45.0,
        "right": 90.0, "back-right": 135.0, "right-back": 135.0,
        "back": 180.0, "back-left": -135.0, "left-back": -135.0,
        "left": -90.0, "front-left": -45.0, "left-front": -45.0,
    }
    return table.get(s)


def _ang_diff_deg(a: float, b: float) -> float:
    d = (a - b + 180.0) % 360.0 - 180.0
    return abs(d)


def _solve_azimuth_options(az_deg: float, options: List[str], min_clr_deg: float = 4.5) -> Tuple[Optional[int], float, str]:
    cands = []
    for i, o in enumerate(options):
        oa = _option_to_az_deg(o)
        if oa is None:
            return None, 0.0, "UNMAPPED_OPTION"
        cands.append((_ang_diff_deg(az_deg, oa), i))
    cands.sort()
    clr = cands[1][0] - cands[0][0] if len(cands) >= 2 else 90.0
    if clr < min_clr_deg:
        return None, float(clr), "ABSTAIN_MARGIN"
    return cands[0][1], float(clr), "ADOPTED"


def _solve_vec3_options(vec3: np.ndarray, options: List[str], min_clr_deg: float = 4.5) -> Tuple[Optional[int], float, str]:
    n = float(np.linalg.norm(vec3))
    if n < 1e-8:
        return None, 0.0, "ABSTAIN_DEGEN"
    u = vec3 / n
    cands = []
    for i, o in enumerate(options):
        ov = _option_to_vec3(o)
        if ov is None:
            return None, 0.0, "UNMAPPED_OPTION"
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u, ov))))))
        cands.append((ang, i))
    cands.sort()
    clr = cands[1][0] - cands[0][0] if len(cands) >= 2 else 90.0
    if clr < min_clr_deg:
        return None, float(clr), "ABSTAIN_MARGIN"
    return cands[0][1], float(clr), "ADOPTED"


class Qwen3VLWorker:
    def __init__(self, model_dir: str):
        from transformers import AutoTokenizer, Qwen2VLImageProcessorPil, Qwen3VLForConditionalGeneration
        t0 = time.time()
        print(f"[Qwen3VL] Loading {model_dir}...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.image_processor = Qwen2VLImageProcessorPil.from_pretrained(model_dir, local_files_only=True)
        self.merge_len = int(self.image_processor.merge_size) ** 2
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
        ).eval()
        self.letter_ids = {L: self.tokenizer.encode(L, add_special_tokens=False)[0] for L in OPTION_LETTERS_9}
        torch.cuda.synchronize()
        print(f"[Qwen3VL] Loaded in {time.time()-t0:.1f}s", flush=True)

    def _prepare(self, imgs: Sequence[Image.Image], prompt: str, max_px: int):
        scaled = [resize_max_pixels(im.convert("RGB"), max_px) for im in imgs]
        content = [{"type": "image"} for _ in scaled]
        content.append({"type": "text", "text": prompt})
        msgs = [{"role": "user", "content": content}]
        text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        img_inputs = self.image_processor(images=scaled, return_tensors="pt")
        for grid in img_inputs["image_grid_thw"]:
            n_toks = int(grid.prod().item()) // self.merge_len
            text = text.replace("<|image_pad|>", "<|__IMG_PH__|>" * n_toks, 1)
        text = text.replace("<|__IMG_PH__|>", "<|image_pad|>")
        text_inputs = self.tokenizer([text], return_tensors="pt")
        inputs = {**text_inputs, **img_inputs}
        if "image_grid_thw" in inputs:
            inputs["mm_token_type_ids"] = (inputs["input_ids"] == int(self.model.config.image_token_id)).to(torch.int64)
        dev = next(self.model.parameters()).device
        inputs = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
        return inputs, int(inputs["input_ids"].shape[1])

    def ground_entities(self, im: Image.Image, entities: List[str], max_px: int = 240000) -> Dict[str, Optional[List[float]]]:
        ent_list = ", ".join(f'"{e}"' for e in entities)
        prompt = (
            f"Locate these objects in the image: [{ent_list}].\n"
            f"Return ONLY a JSON object mapping each exact object name to [x1, y1, x2, y2] in 0..1000 coordinates, or null if not clearly visible."
        )
        inputs, seq_len = self._prepare([im], prompt, max_px=max_px)
        with torch.inference_mode():
            gen = self.model.generate(**inputs, max_new_tokens=192, do_sample=False, use_cache=True)
        raw = self.tokenizer.decode(gen[0, seq_len:], skip_special_tokens=True)
        out = {e: None for e in entities}
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    low = {str(k).strip().lower(): v for k, v in obj.items()}
                    for e in entities:
                        v = obj.get(e, low.get(e.lower()))
                        if isinstance(v, list) and len(v) == 4 and all(isinstance(x, (int, float)) for x in v):
                            out[e] = [float(x) for x in v]
            except Exception:
                pass
        return out

    def estimate_crop_heading_deg(self, im: Image.Image, box_1000: List[float], ent_name: str) -> Optional[float]:
        """Infer an eight-way heading from the entity crop using the 3DSRBench protocol."""
        ow, oh = im.size
        x1 = max(0, int(box_1000[0] * ow / 1000.0) - int(0.08 * ow))
        y1 = max(0, int(box_1000[1] * oh / 1000.0) - int(0.08 * oh))
        x2 = min(ow, int(box_1000[2] * ow / 1000.0) + int(0.08 * ow))
        y2 = min(oh, int(box_1000[3] * oh / 1000.0) + int(0.08 * oh))
        if (x2 - x1) < 12 or (y2 - y1) < 12:
            return None
        crop = im.crop((x1, y1, x2, y2))
        prompt = (
            f'Inspect this cropped view of "{ent_name}" from the camera perspective.\n'
            f'Which horizontal direction is "{ent_name}" facing relative to the camera?\n'
            f"A. toward the camera (back)\n"
            f"B. away from the camera (front)\n"
            f"C. to the image left\n"
            f"D. to the image right\n"
            f"E. front-left (away and left)\n"
            f"F. front-right (away and right)\n"
            f"G. back-left (toward camera and left)\n"
            f"H. back-right (toward camera and right)\n"
            f"Answer with ONLY the single option letter (A-H)."
        )
        idx, _, _ = self.score_mc([crop], prompt, n_opts=8, max_px=200000)
        # Map A..H to heading unit vector in camera XZ plane (0=+z away/front, +90=+x right, 180=-z toward camera)
        az_map = [180.0, 0.0, -90.0, 90.0, -45.0, 45.0, -135.0, 135.0]
        return az_map[idx]

    def score_mc(self, imgs: Sequence[Image.Image], prompt: str, n_opts: int, max_px: int = 160000):
        inputs, _ = self._prepare(imgs, prompt, max_px=max_px)
        with torch.inference_mode():
            out = self.model(**inputs, logits_to_keep=1, use_cache=False)
            logits = out.logits[0, -1, :].float()
        letters = OPTION_LETTERS_9[:n_opts]
        scores = {L: float(logits[self.letter_ids[L]].item()) for L in letters}
        best_idx = max(range(n_opts), key=lambda i: scores[letters[i]])
        return best_idx, letters[best_idx], scores

    def close(self):
        self.model = None
        self.tokenizer = None
        self.image_processor = None
        gc.collect()
        torch.cuda.empty_cache()


class Gemma3ScoreWorker:
    def __init__(self, model_dir: str):
        from transformers import AutoProcessor, Gemma3ForConditionalGeneration
        t0 = time.time()
        print(f"[Gemma3] Loading {model_dir}...", flush=True)
        self.processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        self.tokenizer = self.processor.tokenizer
        self.model = Gemma3ForConditionalGeneration.from_pretrained(
            model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
        ).eval()
        self.letter_ids = {L: self.tokenizer.encode(L, add_special_tokens=False)[-1] for L in OPTION_LETTERS_9}
        torch.cuda.synchronize()
        print(f"[Gemma3] Loaded in {time.time()-t0:.1f}s", flush=True)

    def score_mc(self, imgs: Sequence[Image.Image], prompt: str, n_opts: int, max_px: int = 160000):
        scaled = [resize_max_pixels(im.convert("RGB"), max_px) for im in imgs]
        content = [{"type": "image", "image": im} for im in scaled]
        content.append({"type": "text", "text": prompt})
        msgs = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        dev = next(self.model.parameters()).device
        inputs = {k: (v.to(dev, dtype=torch.bfloat16) if (hasattr(v, "to") and torch.is_floating_point(v)) else (v.to(dev) if hasattr(v, "to") else v)) for k, v in inputs.items()}
        with torch.inference_mode():
            out = self.model(**inputs, logits_to_keep=1, use_cache=False)
            logits = out.logits[0, -1, :].float()
        letters = OPTION_LETTERS_9[:n_opts]
        scores = {L: float(logits[self.letter_ids[L]].item()) for L in letters}
        best_idx = max(range(n_opts), key=lambda i: scores[letters[i]])
        return best_idx, letters[best_idx], scores

    def close(self):
        self.model = None
        self.processor = None
        self.tokenizer = None
        gc.collect()
        torch.cuda.empty_cache()


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = [json.loads(l) for l in open(PUB_MANIFEST, encoding="utf-8") if l.strip()]
    qid_to_seq = json.load(open(os.path.join(GEOM_DIR, "qid_to_seq.json")))
    print(f"[Exp 5.1b ViewSpatial] Loaded {len(rows)} deduplicated public queries (ZERO GT!)", flush=True)

    compiled = {r["question_id"]: compile_viewspatial_query(r) for r in rows}
    op_counts = Counter(p["op"] for p in compiled.values())
    print(f"[Exp 5.1b ViewSpatial] Frozen compiler ops: {dict(op_counts)}", flush=True)

    # Cache unique Qwen3-VL-4B box and crop-heading requests.
    gcache_path = os.path.join(OUT_DIR, "grounding_cache_qwen4b.jsonl")
    hcache_path = os.path.join(OUT_DIR, "crop_heading_cache_qwen4b.jsonl")
    gcache = {}
    if os.path.exists(gcache_path):
        for l in open(gcache_path):
            if l.strip():
                r = json.loads(l)
                gcache[(r["img_path"], r["entity"])] = r["box"]
    hcache = {}
    if os.path.exists(hcache_path):
        for l in open(hcache_path):
            if l.strip():
                r = json.loads(l)
                hcache[(r["img_path"], r["entity"])] = r["heading_deg"]

    # Collect unique grounding requests per image path
    img_to_ents = defaultdict(set)
    heading_reqs = set()
    for r in rows:
        prog = compiled[r["question_id"]]
        if not prog["entities"]:
            continue
        paths = _resolve_paths(r)
        for p in paths:
            for e in prog["entities"]:
                if (p, e) not in gcache:
                    img_to_ents[p].add(e)
        if prog["op"] == "OP_H_EGO_DIR" and paths:
            if (paths[0], prog["ego"]) not in hcache:
                heading_reqs.add((paths[0], prog["ego"]))

    print(f"[Exp 5.1b] Missing grounding images={len(img_to_ents)}, missing crop-headings={len(heading_reqs)}", flush=True)
    worker4b = Qwen3VLWorker(f"{WORK}/models/Qwen3-VL-4B-Instruct")

    if img_to_ents:
        t_g = time.time()
        items = sorted(img_to_ents.items())
        for i, (p, ents) in enumerate(items, 1):
            im = Image.open(p).convert("RGB")
            res = worker4b.ground_entities(im, sorted(ents))
            with open(gcache_path, "a", encoding="utf-8") as f:
                for e, b in res.items():
                    gcache[(p, e)] = b
                    f.write(json.dumps({"img_path": p, "entity": e, "box": b}) + "\n")
                f.flush()
            if i % 200 == 0 or i == len(items):
                print(f"[ViewSpatial Grounding] {i}/{len(items)} elapsed={time.time()-t_g:.1f}s", flush=True)

    # Request crop headings for OP_H_EGO_DIR when the observer box is available.
    todo_h = []
    for r in rows:
        prog = compiled[r["question_id"]]
        if prog["op"] == "OP_H_EGO_DIR":
            p0 = _resolve_paths(r)[0]
            ego = prog["ego"]
            if (p0, ego) not in hcache:
                todo_h.append((p0, ego))
    todo_h = sorted(set(todo_h))
    if todo_h:
        t_h = time.time()
        for i, (p0, ego) in enumerate(todo_h, 1):
            b = gcache.get((p0, ego))
            hd = None
            if b is not None:
                im = Image.open(p0).convert("RGB")
                hd = worker4b.estimate_crop_heading_deg(im, b, ego)
            hcache[(p0, ego)] = hd
            with open(hcache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"img_path": p0, "entity": ego, "heading_deg": hd}) + "\n")
                f.flush()
            if i % 200 == 0 or i == len(todo_h):
                print(f"[ViewSpatial CropHeading] {i}/{len(todo_h)} elapsed={time.time()-t_h:.1f}s", flush=True)

    # Evaluate the fixed Sim(3) and H-frame operators on CPU.
    print("[Exp 5.1b] Running frozen deterministic Sim(3)/H CPU solver...", flush=True)
    solver_out = {}
    spec_tables = {}
    status_counts = Counter()
    geom_cache = {}

    def _get_geom(seq_key: str):
        if len(geom_cache) > 64:
            geom_cache.clear()
        if seq_key not in geom_cache:
            with np.load(os.path.join(GEOM_DIR, f"{seq_key}.npz"), allow_pickle=False) as z:
                geom_cache[seq_key] = {
                    "Q_c2w": np.asarray(z["Q_c2w"], dtype=np.float64),
                    "C_w": np.asarray(z["C_w"], dtype=np.float64),
                    "local_pts_128": np.asarray(z["local_pts_128"], dtype=np.float64),
                    "conf_128": np.asarray(z["conf_128"], dtype=np.float64),
                    "affines": np.asarray(z["affines"], dtype=np.float64),
                    "orig_wh": np.asarray(z["orig_wh"], dtype=np.int32),
                    "scene_scale": max(0.05, float(np.asarray(z["scene_scale"]).reshape(-1)[0])),
                }
        return geom_cache[seq_key]

    def _lift_entity_world(paths: List[str], g: Dict[str, Any], ent: str) -> Optional[np.ndarray]:
        clouds = []
        for fi, p in enumerate(paths):
            b = gcache.get((p, ent))
            if b is None or fi >= len(g["Q_c2w"]):
                continue
            ow, oh = int(g["orig_wh"][fi][0]), int(g["orig_wh"][fi][1])
            # Convert normalized [0..1000] box from Qwen3-VL to raw pixel coords [x1, y1, x2, y2]
            x1, x2 = sorted([float(b[0]) * ow / 1000.0, float(b[2]) * ow / 1000.0])
            y1, y2 = sorted([float(b[1]) * oh / 1000.0, float(b[3]) * oh / 1000.0])
            px_box = [max(0.0, x1), max(0.0, y1), min(float(ow - 1), x2), min(float(oh - 1), y2)]
            fg = extract_core_gated_foreground_cloud(
                px_box, (ow, oh),
                g["affines"][fi], g["local_pts_128"][fi], g["conf_128"][fi],
                g["Q_c2w"][fi], g["C_w"][fi], g["scene_scale"],
            )
            if fg is not None and len(fg["pts_w"]) >= 3:
                clouds.append(fg)
        if not clouds:
            return None
        fused = _fuse_entity_clouds(clouds, g["scene_scale"], two_view_mode="legacy")
        if fused is None or "centroid_w" not in fused:
            return None
        return np.asarray(fused["centroid_w"], dtype=np.float64)

    for r in rows:
        qid = r["question_id"]
        prog = compiled[qid]
        op = prog["op"]
        opts = r["options"]
        if op not in ("OP_VSI_DIR_8WAY", "OP_CAM_REL_DIR", "OP_H_EGO_DIR"):
            solver_out[qid] = {"adopted": False, "pred_idx": None, "status": op, "op": op}
            status_counts[op] += 1
            continue

        seq_key = qid_to_seq[qid]
        g = _get_geom(seq_key)
        paths = _resolve_paths(r)
        sc = g["scene_scale"]

        if op == "OP_VSI_DIR_8WAY":
            p_s = _lift_entity_world(paths, g, prog["stand"])
            p_f = _lift_entity_world(paths, g, prog["face"])
            p_t = _lift_entity_world(paths, g, prog["target"])
            if p_s is None or p_f is None or p_t is None:
                st = "ABSTAIN_MISSING_ENTITY"
                solver_out[qid] = {"adopted": False, "pred_idx": None, "status": st, "op": op}
                status_counts[st] += 1
                continue
            # World up from mean camera -Y_c (OpenCV camera Y points down, so world up = -mean(Q[:,1]))
            up_w = -np.mean(g["Q_c2w"][:, :, 1], axis=0)
            up_n = float(np.linalg.norm(up_w))
            up_w = up_w / up_n if up_n > 1e-6 else np.array([0.0, 1.0, 0.0])
            vf = (p_f - p_s) - np.dot(p_f - p_s, up_w) * up_w
            vt = (p_t - p_s) - np.dot(p_t - p_s, up_w) * up_w
            if np.linalg.norm(vf) < 0.04 * sc or np.linalg.norm(vt) < 0.04 * sc:
                st = "ABSTAIN_PROJ"
                solver_out[qid] = {"adopted": False, "pred_idx": None, "status": st, "op": op}
                status_counts[st] += 1
                continue
            f_hat = vf / np.linalg.norm(vf)
            r_hat = np.cross(f_hat, up_w)
            r_hat = r_hat / max(1e-9, float(np.linalg.norm(r_hat)))
            az = math.degrees(math.atan2(float(np.dot(vt, r_hat)), float(np.dot(vt, f_hat))))
            pidx, clr, st = _solve_azimuth_options(az, opts, min_clr_deg=4.5)
            adopted = (st == "ADOPTED")
            solver_out[qid] = {"adopted": adopted, "pred_idx": pidx, "status": st, "op": op, "az_deg": round(az, 2), "clr_deg": round(clr, 2)}
            status_counts[st] += 1
            if adopted:
                spec_tables[qid] = (
                    f"OP=OP_VSI_DIR_8WAY | stand={prog['stand']}, face={prog['face']}, target={prog['target']}\n"
                    f"stand_to_target_azimuth_deg={az:.1f} (0=front, +90=right, -90=left, +-180=back)"
                )

        elif op == "OP_CAM_REL_DIR":
            p_ref = _lift_entity_world(paths[:1], g, prog["ref"])
            p_tgt = _lift_entity_world(paths[:1], g, prog["target"])
            if p_ref is None or p_tgt is None:
                st = "ABSTAIN_MISSING_ENTITY"
                solver_out[qid] = {"adopted": False, "pred_idx": None, "status": st, "op": op}
                status_counts[st] += 1
                continue
            # Express d = p_tgt - p_ref in camera 0 frame (right=+x, up=-y_cv, front=+z_cv)
            Q0 = g["Q_c2w"][0]
            d_cam = Q0.T @ (p_tgt - p_ref)
            if float(np.linalg.norm(d_cam)) < 0.04 * sc:
                st = "ABSTAIN_PROJ"
                solver_out[qid] = {"adopted": False, "pred_idx": None, "status": st, "op": op}
                status_counts[st] += 1
                continue
            v_ruf = np.array([d_cam[0], -d_cam[1], d_cam[2]], dtype=np.float64)
            pidx, clr, st = _solve_vec3_options(v_ruf, opts, min_clr_deg=4.5)
            adopted = (st == "ADOPTED")
            solver_out[qid] = {"adopted": adopted, "pred_idx": pidx, "status": st, "op": op, "clr_deg": round(clr, 2)}
            status_counts[st] += 1
            if adopted:
                vn = v_ruf / np.linalg.norm(v_ruf)
                spec_tables[qid] = (
                    f"OP=OP_CAM_REL_DIR | ref={prog['ref']}, target={prog['target']}\n"
                    f"target_minus_ref_unit_cam(right,up,front)=({vn[0]:.3f},{vn[1]:.3f},{vn[2]:.3f})"
                )

        elif op == "OP_H_EGO_DIR":
            p_ego = _lift_entity_world(paths[:1], g, prog["ego"])
            p_tgt = _lift_entity_world(paths[:1], g, prog["target"])
            hd = hcache.get((paths[0], prog["ego"]))
            if p_ego is None or p_tgt is None or hd is None:
                st = "ABSTAIN_MISSING_ENTITY_OR_H"
                solver_out[qid] = {"adopted": False, "pred_idx": None, "status": st, "op": op}
                status_counts[st] += 1
                continue
            Q0 = g["Q_c2w"][0]
            d_cam = Q0.T @ (p_tgt - p_ego)
            # Horizontal XZ plane in camera frame (right=+x, front=+z)
            dx, dz = float(d_cam[0]), float(d_cam[2])
            if math.hypot(dx, dz) < 0.04 * sc:
                st = "ABSTAIN_PROJ"
                solver_out[qid] = {"adopted": False, "pred_idx": None, "status": st, "op": op}
                status_counts[st] += 1
                continue
            # Heading unit vector in camera XZ plane (0=+z, +90=+x)
            hr = math.radians(float(hd))
            f_xz = np.array([math.sin(hr), math.cos(hr)], dtype=np.float64)
            r_xz = np.array([math.cos(hr), -math.sin(hr)], dtype=np.float64)
            v_xz = np.array([dx, dz], dtype=np.float64)
            az = math.degrees(math.atan2(float(np.dot(v_xz, r_xz)), float(np.dot(v_xz, f_xz))))
            pidx, clr, st = _solve_azimuth_options(az, opts, min_clr_deg=4.5)
            adopted = (st == "ADOPTED")
            solver_out[qid] = {"adopted": adopted, "pred_idx": pidx, "status": st, "op": op, "az_deg": round(az, 2), "clr_deg": round(clr, 2)}
            status_counts[st] += 1
            if adopted:
                spec_tables[qid] = (
                    f"OP=OP_H_EGO_DIR | ego={prog['ego']} (heading_cam_deg={hd:.0f}), target={prog['target']}\n"
                    f"ego_frame_azimuth_deg={az:.1f} (0=front, +90=right, -90=left, +-180=back)"
                )

    with open(os.path.join(OUT_DIR, "solver_viewspatial_frozen.json"), "w") as f:
        json.dump(solver_out, f)
    print(f"[Exp 5.1b] Frozen solver status counts: {dict(sorted(status_counts.items()))}", flush=True)

    # Produce and seal native and SpecTable predictions for each VLM.
    def _eval_model(tag: str, worker_obj):
        preds_path = os.path.join(OUT_DIR, f"preds_viewspatial_{tag}_sealed.jsonl")
        done = {}
        if os.path.exists(preds_path):
            for l in open(preds_path):
                if l.strip():
                    x = json.loads(l)
                    done[x["question_id"]] = x
        t_m = time.time()
        for i, r in enumerate(rows, 1):
            qid = r["question_id"]
            if qid in done:
                continue
            paths = _resolve_paths(r)
            imgs = [Image.open(p).convert("RGB") for p in paths]
            opts = r["options"]
            n_opts = len(opts)
            opt_block = "\n".join(f"{OPTION_LETTERS_9[j]}. {o}" for j, o in enumerate(opts))
            max_px = 200000 if len(imgs) == 1 else 100000
            pr_n = (
                f"Look carefully at the {len(imgs)} scene image(s).\n"
                f"Question: {r['question']}\nOptions:\n{opt_block}\n"
                f"Answer with ONLY the single option letter."
            )
            nat_idx, nat_L, _ = worker_obj.score_mc(imgs, pr_n, n_opts=n_opts, max_px=max_px)
            sol = solver_out[qid]
            if sol["adopted"] and qid in spec_tables:
                pr_s = (
                    f"Look carefully at the {len(imgs)} scene image(s) and the extracted 3D geometry table:\n"
                    f"{spec_tables[qid]}\n\n"
                    f"Question: {r['question']}\nOptions:\n{opt_block}\n"
                    f"Answer with ONLY the single option letter."
                )
                spec_idx, spec_L, _ = worker_obj.score_mc(imgs, pr_s, n_opts=n_opts, max_px=max_px)
                hyb_L = OPTION_LETTERS_9[sol["pred_idx"]]
            else:
                spec_L = nat_L
                hyb_L = nat_L
            rec_out = {
                "question_id": qid, "source": r["source"], "cluster_id": r["cluster_id"],
                "question_type": r["question_type"], "op": sol["op"],
                "adopted": bool(sol["adopted"]), "solver_status": sol["status"],
                "native_pred_letter": nat_L, "spec_pred_letter": spec_L, "hybrid_pred_letter": hyb_L,
            }
            with open(preds_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec_out) + "\n")
                f.flush()
            done[qid] = rec_out
            if i % 300 == 0 or i == len(rows):
                print(f"[ViewSpatial {tag}] {i}/{len(rows)} elapsed={time.time()-t_m:.1f}s", flush=True)

        sha = hashlib.sha256(open(preds_path, "rb").read()).hexdigest()
        with open(os.path.join(OUT_DIR, f"PRE_SCORE_SEAL_VIEWSPATIAL_{tag.upper()}.sha256"), "w") as f:
            f.write(f"{sha}  preds_viewspatial_{tag}_sealed.jsonl\n")
        print(f"[SEALED VIEWSPATIAL {tag.upper()}] sha256={sha}", flush=True)

    try:
        _eval_model("qwen4b", worker4b)
    finally:
        worker4b.close()

    worker8b = Qwen3VLWorker(f"{WORK}/models/Qwen3-VL-8B-Instruct")
    try:
        _eval_model("qwen8b", worker8b)
    finally:
        worker8b.close()

    workerg4 = Gemma3ScoreWorker(f"{WORK}/models/gemma-3-4b-it")
    try:
        _eval_model("gemma4b", workerg4)
    finally:
        workerg4.close()

    print(f"[Exp 5.1b ViewSpatial] ALL 3 MODELS SEALED in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
