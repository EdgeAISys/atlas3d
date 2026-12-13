"""Compile, ground, evaluate, and score typed spatial queries.

Bind cached predictions to public prompt inputs and model fingerprints.
Track full-frame and tiled grounding separately. Validate prediction files
against the seal before loading gold labels for scoring.
"""

import argparse
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from atlas3d_v2.stats_v2 import (
    conservative_u95_iid,
    exact_mcnemar,
    fixed_quota_e_stop,
    strip_private_fields_whitelist,
)
from atlas3d_v2.step1b_factorized_eval import (
    MultiSourceImageLoader,
    OPTION_LETTERS,
    ResumableArmStore,
    load_jsonl,
)
from atlas3d_v2.step2_core import (
    atomic_request_key,
    bbox_1000_to_orig_px,
    canonical_phrase,
    canonical_same_evidence_payload,
    cluster_sign_flip_exact,
    deref_span,
    parse_dyn_options,
    same_evidence_payload_sha256,
    verify_scene_fusion_contract,
    verify_seal_and_completeness,
)
from atlas3d_v2.step2_pipeline import Step2VLMWorker, _load_geom_cache
from atlas3d_v2.step3_core import (
    STEP3_COMPILER_VERSION,
    eval_l1_step3_on_scene,
    fast_compile_l1_step3,
    parse_atomic_bbox_response_v3,
    parse_llm_l1_to_program_strict,
    validate_l1_step3,
)

L1_COMPILER_PROMPT_V3 = """You are a strict 3D spatial query L1 compiler. Output ONLY ONE raw valid JSON object (no markdown, no explanation).

Supported operations & EXACT JSON schemas:
1) "SECTOR" (direction/azimuth/left/right/front/back of target entity or OPTIONS relative to a camera or reference entity):
   {"op":"SECTOR","views":[...],"origin":{"camera":INT}|{"kind":"ENTITY"|"ROOM_CENTER","text":"<Question substring>","src":0},"target":"OPTIONS"|{"kind":"ENTITY","text":"<Question substring>","src":0},"facing":{"mode":"CAMERA_AXES"|"AT_CAMERA"|"TOWARD_ENTITY"|"EXPLICIT_TURN","ref":{"camera":INT}|{"kind":"ENTITY","text":"<Question substring>","src":0},"cue":null|"<exact cue word from Question>"},"test":"AZIMUTH"|"LEFT"|"RIGHT"|"FRONT"|"BACK"}
   RULES for SECTOR: ONLY use "target":"OPTIONS" + "test":"LEFT"|"RIGHT"|"FRONT"|"BACK" when Options are OBJECT NOUNS (e.g. "Pillow", "Table"). NEVER use "target":"OPTIONS" when Options are directions ("Left", "Right", "Front left")! When Options are directions, ALWAYS set "target":{"kind":"ENTITY","text":"<object in Question>","src":0} + "test":"AZIMUTH"!
2) "POSE" (ONLY when BOTH origin AND target are CAMERAS / PHOTOS / VIEWPOINTS — NEVER use POSE for furniture/objects!):
   {"op":"POSE","pose_subtype":"REL_CAM_POSITION"|"REL_VIEW_TURN","views":[i,j],"anchor_observer":{"ref":{"camera":INT},"exact_quote":"<camera/photo substring>"},"queried_target":{"ref":{"camera":INT},"exact_quote":"<camera/photo substring>"},"origin":{"camera":INT},"target":{"camera":INT},"facing":{"mode":"CAMERA_AXES","ref":{"camera":INT},"cue":null},"test":"CAM_POSITION"|"CAM_HEADING"}
3) "COMPASS_WORLD_FRAME" (wall/compass world calibration when Question gives North/South/East/West wall, camera facing N/E/S/W, or A-is-north-of-B):
   {"op":"COMPASS_WORLD_FRAME","views":[1,...,N],"calib_mode":"ON_CARDINAL_WALL"|"FACING_CARDINAL"|"VECTOR_A_TO_B_CARDINAL"|"WALL_AWAY_EGO","calib_anchor":{"text":"<Question substring>","src":0},"calib_ref":null|{"text":"<Question substring>","src":0},"calib_azimuth_deg":0|90|180|270|null,"query_mode":"ON_WHICH_WALL"|"REL_CARDINAL_SECTOR"|"REL_EGO_SECTOR","query_origin":"ROOM_INTERIOR"|{"camera":INT}|{"text":"<Question substring>","src":0},"query_target":{"text":"<Question substring>","src":0}}
4) "EXTENT_CMP" or "ALTITUDE_CMP" (3D object size OR elevation/top comparison; "polarity" MUST ONLY be "LARGER" or "SMALLER"):
   {"op":"EXTENT_CMP","views":[1,...,N],"dimension":"HEIGHT"|"HORIZ_LENGTH"|"HORIZ_WIDTH"|"VOLUME_3D","polarity":"LARGER"|"SMALLER","candidates":[{"text":"<Question entity 1>","src":0,"camera":INT|null,"mult":1.0},{"text":"<Question entity 2>","src":0,"camera":INT|null,"mult":1.0}]}
   (Use "ALTITUDE_CMP" + "dimension":"ALTITUDE" + "polarity":"LARGER"|"SMALLER" ONLY for elevation like "between X and Y which is higher/lower" or "is top of X higher".)
5) "VIEW_SIDE" (ONLY when two Figures show different orbital sides of the SAME object: "Figure 1 shows the north/front side of X. Which side of X is shown in Figure 2?"):
   {"op":"VIEW_SIDE","views":[1,...,N],"target_entity":{"text":"<Question substring>","src":0},"ref_view":{"camera":INT,"given_side":"NORTH"|"NORTHEAST"|"EAST"|"SOUTHEAST"|"SOUTH"|"SOUTHWEST"|"WEST"|"NORTHWEST"|"FRONT"|"FRONT_RIGHT"|"RIGHT"|"REAR_RIGHT"|"BACK"|"REAR_LEFT"|"LEFT"|"FRONT_LEFT"},"query_view":{"camera":INT},"side_vocabulary":"CARDINAL_8"|"INTRINSIC_8"}
6) "CAM" (pure ego camera motion): {"op":"CAM","views":[i,j],"origin":{"camera":i},"target":{"camera":j},"facing":{"mode":"CAMERA_AXES","ref":{"camera":i},"cue":null},"test":"CAM_TRANSLATION"|"CAM_ROTATION"|"CAM_EULER"}
7) "DIST" (nearest/farthest among OPTIONS): {"op":"DIST","views":[...],"origin":{"camera":INT}|{"kind":"ENTITY","text":"<Question substring>","src":0},"target":"OPTIONS","facing":{"mode":"NONE","ref":null,"cue":null},"test":"NEAREST"|"FARTHEST"}
8) "DYN" (which option object moved between views [i,j]): {"op":"DYN","views":[i,j],"origin":{"camera":i},"target":{"kind":"ENTITY","text":"<Question substring>","src":0},"facing":{"mode":"CAMERA_AXES","ref":{"camera":i},"cue":null},"test":"OBJECT_MOTION"}
9) "SINGLE_VIEW_3D_ORDER" (single-image depth/vertical order): {"op":"SINGLE_VIEW_3D_ORDER","views":[1],"test":"NEAREST"|"FARTHEST"|"HIGHER"|"LOWER","candidates":[{"text":"<Question entity 1>","src":0},{"text":"<Question entity 2>","src":0}]}
10) "UNK": Non-geometric (color, count, material, OCR) OR human/animal intrinsic left/right with unspecified facing.

CRITICAL: Every "text", "cue", and "exact_quote" MUST be copied verbatim (case-sensitive) from Question ONLY (src=0), NEVER from Options.

Examples:
A) "When you took the last photo, where was the fruit mural in relation to you?" (N=2):
{"op":"SECTOR","views":[2],"origin":{"camera":2},"target":{"kind":"ENTITY","text":"fruit mural","src":0},"facing":{"mode":"CAMERA_AXES","ref":{"camera":2},"cue":null},"test":"AZIMUTH"}
B) "At the moment of the last image, what object is on your right?" (N=2, options=["Pillow","Table"]):
{"op":"SECTOR","views":[2],"origin":{"camera":2},"target":"OPTIONS","facing":{"mode":"CAMERA_AXES","ref":{"camera":2},"cue":null},"test":"RIGHT"}
C) "In which direction from the bed is the white wardrobe (the painting on the wall is behind the bed)?" (N=2):
{"op":"SECTOR","views":[1,2],"origin":{"kind":"ENTITY","text":"bed","src":0},"target":{"kind":"ENTITY","text":"white wardrobe","src":0},"facing":{"mode":"TOWARD_ENTITY","ref":{"kind":"ENTITY","text":"painting on the wall","src":0},"cue":"behind"},"test":"AZIMUTH"}
D) "For the child in the picture / from the viewpoint of the female figure, is X left or right?" (unspecified human pose):
{"op":"UNK","views":[],"origin":null,"target":null,"facing":{"mode":"NONE","ref":null,"cue":null},"test":"NONE"}
E) "What is the position of the potted plant relative to the longest sofa (given that the statue is to the north of the longest sofa)?" (N=2):
{"op":"COMPASS_WORLD_FRAME","views":[1,2],"calib_mode":"VECTOR_A_TO_B_CARDINAL","calib_anchor":{"text":"statue","src":0},"calib_ref":{"text":"longest sofa","src":0},"calib_azimuth_deg":0,"query_mode":"REL_CARDINAL_SECTOR","query_origin":{"text":"longest sofa","src":0},"query_target":{"text":"potted plant","src":0}}
F) "Assuming the door faces north, in which direction is the vase located in the billiards area?" (N=2):
{"op":"COMPASS_WORLD_FRAME","views":[1,2],"calib_mode":"FACING_CARDINAL","calib_anchor":{"text":"door","src":0},"calib_ref":null,"calib_azimuth_deg":0,"query_mode":"REL_CARDINAL_SECTOR","query_origin":"ROOM_INTERIOR","query_target":{"text":"vase","src":0}}"""

PROMPT_V3_SHA = hashlib.sha256(L1_COMPILER_PROMPT_V3.encode("utf-8")).hexdigest()[:16]
VLM_CTRL_PROMPT_VER = "same_ev_v3.1"


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _model_fingerprint(backend: str, model_dir: str) -> str:
    """Fingerprint model files using metadata and the contents of small configuration files."""
    if backend != "real":
        return "mock"
    ap = os.path.abspath(model_dir)
    h = hashlib.sha256(ap.encode("utf-8"))
    if os.path.isdir(ap):
        for fn in sorted(os.listdir(ap)):
            fp = os.path.join(ap, fn)
            if not os.path.isfile(fp):
                continue
            is_cfg = fn.endswith((".json", ".model", ".txt", ".tiktoken"))
            is_wt = fn.endswith((".safetensors", ".bin", ".pt"))
            if is_cfg or is_wt:
                try:
                    st = os.stat(fp)
                    h.update(f"|{fn}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
                    if is_cfg and st.st_size <= 32 * 1024 * 1024:
                        h.update(_file_sha256(fp).encode("utf-8"))
                except OSError:
                    pass
    return h.hexdigest()[:24]


def _load_unique_jsonl_by_qid(path: str, label: str = "file") -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    rows = load_jsonl(path)
    by_qid: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        qid = str(r["question_id"])
        if qid in by_qid:
            raise ValueError(f"Duplicate question_id {qid!r} in {label} ({path})")
        by_qid[qid] = r
    return rows, by_qid


def _preflight_files(paths: Sequence[str], label: str) -> None:
    for p in paths:
        if not p or not os.path.exists(p):
            raise FileNotFoundError(f"Preflight failed ({label}): missing {p!r}")


def _validate_split_args(splits: Sequence[str], paths: Sequence[str], extra_paths: Optional[Sequence[str]] = None) -> None:
    if not splits or not paths or len(splits) != len(paths):
        raise ValueError("Mismatched splits and manifests lengths")
    if len(set(splits)) != len(splits):
        raise ValueError(f"Duplicate split names not allowed: {list(splits)}")
    if any(not str(s).strip() for s in splits):
        raise ValueError("Empty split name")
    if extra_paths is not None and len(extra_paths) != len(splits):
        raise ValueError("Mismatched length with request/compile file list")


def _load_compile_cache_bound(out_path: str, meta_path: str, expected_bind: Dict[str, Any], expected_qids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """Validate the compile cache and invalidate it on stale metadata or unexpected rows."""
    if os.path.exists(out_path) and os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as fm:
                meta = json.load(fm)
            if meta.get("complete") is True and all(meta.get(k) == v for k, v in expected_bind.items()):
                rows_list = load_jsonl(out_path)
                row_map = {r["question_id"]: r for r in rows_list}
                if len(rows_list) == len(expected_qids) and set(row_map.keys()) == set(expected_qids):
                    return row_map
        except Exception:
            pass
    for p in (meta_path, out_path):
        if os.path.exists(p):
            os.remove(p)
    return {}


def cmd_compile_l1(args):
    os.makedirs(args.out_dir, exist_ok=True)
    splits = list(args.splits) if getattr(args, "splits", None) else [args.split]
    manifests = list(args.manifests) if getattr(args, "manifests", None) else [args.manifest]
    _validate_split_args(splits, manifests)
    _preflight_files(manifests, "compile-l1 manifests")

    model_fp = _model_fingerprint(args.backend, args.model_dir)
    loaded_splits = []
    need_llm = False
    for sp, man in zip(splits, manifests):
        out_path = os.path.join(args.out_dir, f"compile_l1_{sp}.jsonl")
        meta_path = os.path.join(args.out_dir, f"compile_l1_{sp}.meta.json")
        # Parse the manifest from the same bytes used to compute its SHA-256 digest.
        with open(man, "rb") as fb:
            raw_man_bytes = fb.read()
        man_sha = hashlib.sha256(raw_man_bytes).hexdigest()
        recs = [json.loads(line) for line in raw_man_bytes.decode("utf-8").splitlines() if line.strip()]
        if args.max_scenes > 0:
            recs = recs[: args.max_scenes]
        qids = [r["question_id"] for r in recs]
        if len(qids) != len(set(qids)):
            raise ValueError(f"Duplicate question_id in manifest {man}")
        bind = {
            "compiler_version": STEP3_COMPILER_VERSION,
            "prompt_sha256": PROMPT_V3_SHA,
            "model_fingerprint": model_fp,
            "manifest_sha256": man_sha,
            "max_scenes": int(args.max_scenes),
        }
        done = _load_compile_cache_bound(out_path, meta_path, bind, qids)
        if any((r["question_id"] not in done) and (fast_compile_l1_step3(strip_private_fields_whitelist(r)) is None) for r in recs):
            need_llm = True
        loaded_splits.append((sp, out_path, meta_path, bind, done, recs))

    worker = Step2VLMWorker("qwen", args.backend, args.model_dir) if need_llm else None

    for sp, out_path, meta_path, bind, done, recs in loaded_splits:
        t0 = time.time()
        n_fast = n_llm = n_rej = 0
        # Mark the cache incomplete while writing predictions.
        with open(meta_path, "w", encoding="utf-8") as fm:
            json.dump({**bind, "complete": False}, fm, indent=2)
        for rec in recs:
            pub = strip_private_fields_whitelist(rec)
            qid = pub["question_id"]
            if qid in done:
                continue
            fast = fast_compile_l1_step3(pub)
            if fast is not None:
                prog, status, src_tag = fast, "OK", "FAST"
                n_fast += 1
            else:
                opts = pub["options_shuffled"]
                opt_block = "\n".join(f"{OPTION_LETTERS[i]}. {opts[i]}" for i in range(len(opts)))
                prompt = f"{L1_COMPILER_PROMPT_V3}\n\nN_FRAMES = {pub['n_frames']}\nQuestion: {pub['question']}\nOptions:\n{opt_block}\nJSON:"
                raw = worker.generate([], prompt, max_new_tokens=260)
                # Parse the full response as a single JSON object.
                prog, status = parse_llm_l1_to_program_strict(raw, pub)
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

        tmp_m = f"{meta_path}.tmp.{os.getpid()}"
        with open(tmp_m, "w", encoding="utf-8") as fm:
            json.dump({**bind, "complete": True, "n": len(recs), "elapsed_sec": round(time.time() - t0, 2)}, fm, indent=2)
        os.replace(tmp_m, meta_path)
        vram = worker.vram_stats_mib() if worker else {"peak_alloc_mib": 0.0, "peak_reserved_mib": 0.0}
        print(f"[step3 compile-l1 {sp}] n={len(recs)} fast={n_fast} llm={n_llm} rej={n_rej} elapsed={time.time()-t0:.1f}s vram={vram}", flush=True)


def required_grounding_requests_v3(pub: Dict[str, Any], prog: Dict[str, Any]) -> List[Tuple[int, str]]:
    op = prog.get("op", "UNK")
    if op in {"UNK", "CAM", "POSE"}:
        return []
    nf = int(pub["n_frames"])
    if op == "DYN":
        frames = [int(v) - 1 for v in prog["views"]]
        d_opts = parse_dyn_options(pub["options_shuffled"]) or []
        phrases = sorted({p["entity"] for p in d_opts if not p["stationary"]})
        return [(f, phrases[0]) for f in frames] if len(phrases) == 1 else []

    frames = list(range(nf)) if nf <= 4 else sorted({int(v) - 1 for v in prog["views"]})
    req_pairs: List[Tuple[int, str]] = []

    def _add_span(sp: Optional[Dict[str, int]], f_list: Sequence[int]) -> None:
        if sp:
            txt = deref_span(pub, sp)
            if txt and txt.strip():
                for f in f_list:
                    req_pairs.append((f, txt.strip()))

    if op in {"SECTOR", "DIST"}:
        for ref in (prog.get("origin"), prog.get("facing", {}).get("ref")):
            if isinstance(ref, dict) and ref.get("kind") in {"ENTITY", "MARKER"}:
                _add_span(ref.get("span"), frames)
        tgt = prog.get("target")
        if tgt == "OPTIONS":
            for o in pub["options_shuffled"]:
                for f in frames:
                    req_pairs.append((f, o.strip()))
        elif isinstance(tgt, dict) and tgt.get("kind") in {"ENTITY", "MARKER"}:
            _add_span(tgt.get("span"), frames)
    elif op == "COMPASS_WORLD_FRAME":
        _add_span(prog["calib_anchor"]["span"], frames)
        if prog.get("calib_ref"):
            _add_span(prog["calib_ref"]["span"], frames)
        _add_span(prog["query_target"]["span"], frames)
        qo = prog.get("query_origin")
        if isinstance(qo, dict) and "span" in qo:
            _add_span(qo["span"], frames)
    elif op in {"EXTENT_CMP", "ALTITUDE_CMP"}:
        for cd in prog["candidates"]:
            fr_l = [int(cd["camera"]) - 1] if cd.get("camera") is not None else frames
            _add_span(cd["span"], fr_l)
    elif op == "VIEW_SIDE":
        _add_span(prog["target_entity"]["span"], frames)
    elif op == "SINGLE_VIEW_3D_ORDER":
        f_l = [int(prog["views"][0]) - 1]
        for cd in prog["candidates"]:
            _add_span(cd["span"], f_l)

    seen = set()
    out = []
    for f, ph in req_pairs:
        cph = canonical_phrase(ph)
        if cph and (f, cph) not in seen:
            seen.add((f, cph))
            out.append((f, ph))
    return out


# =====================================================================
# Atomic grounding with prompt-specific cache keys
# =====================================================================
def generate_overlapping_tiles_2x2(ow: int, oh: int, overlap: float = 0.20) -> List[Tuple[int, int, int, int]]:
    half = 0.5 + 0.5 * overlap
    xm, xs = int(round(ow * half)), int(round(ow * (1.0 - half)))
    ym, ys = int(round(oh * half)), int(round(oh * (1.0 - half)))
    return [(0, 0, xm, ym), (xs, 0, ow, ym), (0, ys, xm, oh), (xs, ys, ow, oh)]


def map_tile_box_to_orig_px(box1000: Sequence[float], tile_xyxy: Tuple[int, int, int, int]) -> List[float]:
    tx1, ty1, tx2, ty2 = tile_xyxy
    tw, th = float(tx2 - tx1), float(ty2 - ty1)
    x1, y1, x2, y2 = [float(v) for v in box1000]
    return [tx1 + x1 * tw / 1000.0, ty1 + y1 * th / 1000.0, tx1 + x2 * tw / 1000.0, ty1 + y2 * th / 1000.0]


def nms_boxes_xyxy(boxes: Sequence[Sequence[float]], iou_thr: float = 0.55) -> List[List[float]]:
    if len(boxes) <= 1:
        return [list(b) for b in boxes]
    arr = sorted([list(map(float, b)) for b in boxes], key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    kept: List[List[float]] = []
    for b in arr:
        keep = True
        ab = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
        for k in kept:
            ix1, iy1 = max(b[0], k[0]), max(b[1], k[1])
            ix2, iy2 = min(b[2], k[2]), min(b[3], k[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            ak = max(1e-9, (k[2] - k[0]) * (k[3] - k[1]))
            if inter / max(1e-9, ab + ak - inter) > iou_thr:
                keep = False
                break
        if keep:
            kept.append(b)
    return kept


def _grounding_prompt(family: str, phrase: str) -> str:
    if family == "qwen":
        return (
            f'Locate "{phrase}" in this image. Return ONLY a JSON array of 0-1000 normalized [x1, y1, x2, y2] bounding boxes: '
            f'[{{"bbox_2d": [x1, y1, x2, y2], "label": "{phrase}"}}]. '
            f'If "{phrase}" is not visible in this image, return ONLY [].'
        )
    return (
        f'Detect "{phrase}" in this image. Output ONLY a valid JSON array of 0-1000 normalized boxes '
        f'using [ymin, xmin, ymax, xmax] coordinates (0=top/left, 1000=bottom/right): '
        f'[{{"box_2d": [ymin, xmin, ymax, xmax], "label": "{phrase}"}}]. '
        f'If "{phrase}" is not visible, output ONLY [].'
    )


def _prompt_ver_for_family(family: str) -> str:
    return "bbox2d_v1" if family == "qwen" else "bbox2d_v2_box2d"


def cmd_ground_atomic(args):
    os.makedirs(args.out_dir, exist_ok=True)
    _validate_split_args([f"s{i}" for i in range(len(args.manifests))], args.manifests, args.compile_files)
    _preflight_files(list(args.manifests) + list(args.compile_files), "ground-atomic")

    pver = _prompt_ver_for_family(args.family)
    cache_path = os.path.join(args.out_dir, f"atomic_ground_{args.family}_v3.jsonl")
    tiled_path = os.path.join(args.out_dir, f"atomic_ground_{args.family}_v3_tiled.jsonl")
    cache: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(cache_path):
        for r in load_jsonl(cache_path):
            if r.get("prompt_ver", pver) == pver:
                cache[r["req_key"]] = r
    tiled_cache: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(tiled_path):
        for r in load_jsonl(tiled_path):
            tiled_cache[r["req_key"]] = r

    # Seed the cache only from entries with the same grounding prompt version.
    seed_hits: Dict[str, Dict[str, Any]] = {}
    for sp_p in (args.seed_caches or []):
        if sp_p and os.path.exists(sp_p):
            for r in load_jsonl(sp_p):
                if r.get("adapter_family", r.get("family")) == args.family and r.get("prompt_ver", "bbox2d_v1") == pver and r.get("status") in {"FOUND", "MULTIPLE_CANDIDATES"}:
                    seed_hits[r["req_key"]] = r

    loader = MultiSourceImageLoader(
        mmsi_path=args.mmsi_parquet,
        sat_test_path=args.sat_test_parquet,
        sat_val_path=args.sat_val_parquet,
        treebench_path=args.treebench_tsv,
    )
    recs_by_key: Dict[Tuple[str, Tuple[str, ...]], Dict[str, Any]] = {}
    qid_fhash_check: Dict[str, Tuple[str, ...]] = {}
    all_reqs_by_q: Dict[str, List[Tuple[str, Tuple[str, ...], int, str, str]]] = defaultdict(list)
    op_by_q: Dict[str, str] = {}
    dedup_jobs: Dict[str, Tuple[str, Tuple[str, ...], int, str, str]] = {}

    for man_p, comp_p in zip(args.manifests, args.compile_files):
        _, recs = _load_unique_jsonl_by_qid(man_p, "ground-atomic manifest")
        _, comps = _load_unique_jsonl_by_qid(comp_p, "ground-atomic compile")
        for qid, rec in recs.items():
            if qid not in comps:
                continue
            pub = strip_private_fields_whitelist(rec)
            fh_tup = tuple(pub["frame_hashes"])
            if qid in qid_fhash_check and qid_fhash_check[qid] != fh_tup:
                raise ValueError(f"Conflicting frame_hashes across manifests for {qid}")
            qid_fhash_check[qid] = fh_tup
            prog = comps[qid]["program"]
            if not validate_l1_step3(prog, pub)[0]:
                continue
            op_by_q[qid] = str(prog.get("op", ""))
            rkey = (qid, fh_tup)
            recs_by_key[rkey] = rec
            for f_idx, ph in required_grounding_requests_v3(pub, prog):
                fh = pub["frame_hashes"][f_idx]
                rk = atomic_request_key(fh, ph, args.family, prompt_ver=pver)
                all_reqs_by_q[qid].append((rk, rkey, f_idx, fh, ph))
                if rk not in cache:
                    if rk in seed_hits:
                        sh = dict(seed_hits[rk], prompt_ver=pver, cache_kind="full")
                        with open(cache_path, "a", encoding="utf-8") as fw:
                            fw.write(json.dumps(sh, ensure_ascii=False) + "\n")
                        cache[rk] = sh
                    elif rk not in dedup_jobs:
                        dedup_jobs[rk] = (rk, rkey, f_idx, fh, ph)

    jobs = list(dedup_jobs.values())
    if args.max_calls > 0:
        jobs = jobs[: args.max_calls]

    print(f"[step3 ground-atomic {args.family} {pver}] pending={len(jobs)} seeded={len(seed_hits)} cached={len(cache)}", flush=True)
    worker = None
    t0 = time.time()
    status_counts = Counter()

    def _gen_bbox_raw(wkr: Step2VLMWorker, img: Any, prompt_str: str, max_px: int) -> str:
        if args.backend == "mock" and args.family == "gemma3":
            return '[{"box_2d": [200, 200, 600, 600], "label": "entity"}]'
        return wkr.generate([img], prompt_str, max_new_tokens=96, max_px=max_px)

    if jobs:
        worker = Step2VLMWorker(args.family, args.backend, args.model_dir)
        by_rf: Dict[Tuple[Tuple[str, Tuple[str, ...]], int], List[Tuple[str, str, str]]] = defaultdict(list)
        for rk, rkey, f_idx, fh, ph in jobs:
            by_rf[(rkey, f_idx)].append((rk, fh, ph))
        done_n = 0
        for (rkey, f_idx), items in by_rf.items():
            im = loader.load_images(recs_by_key[rkey])[f_idx]
            ow, oh = im.size
            for rk, fh, ph in items:
                raw = _gen_bbox_raw(worker, im, _grounding_prompt(args.family, ph), max_px=360000)
                parsed = parse_atomic_bbox_response_v3(raw, adapter_family=args.family)
                px_boxes = [bbox_1000_to_orig_px(b, ow, oh) for b in parsed["boxes_1000"]]
                entry = {
                    "req_key": rk, "cache_kind": "full", "frame_hash": fh, "phrase": canonical_phrase(ph),
                    "adapter_family": args.family, "prompt_ver": pver, "orig_wh": [ow, oh],
                    "status": parsed["status"], "boxes_1000": parsed["boxes_1000"],
                    "px_boxes": px_boxes, "labels": parsed["labels"], "reason": parsed["reason"],
                }
                with open(cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                cache[rk] = entry
                status_counts[parsed["status"]] += 1
                done_n += 1
                if done_n % 100 == 0 or done_n == len(jobs):
                    print(f"[step3 ground-atomic {args.family}] {done_n}/{len(jobs)} elapsed={time.time()-t0:.1f}s counts={dict(status_counts)}", flush=True)

    # Track per-tile grounding statuses in a separate append-only log.
    if args.enable_tiled_retry:
        retry_targets: List[Tuple[str, Tuple[str, Tuple[str, ...]], int, str, str]] = []
        seen_r = set()
        for qid, reqs in all_reqs_by_q.items():
            by_ph: Dict[str, List[Tuple[str, Tuple[str, Tuple[str, ...]], int, str, str]]] = defaultdict(list)
            for item in reqs:
                by_ph[canonical_phrase(item[4])].append(item)
            q_op = op_by_q.get(qid, "")
            for _, items in by_ph.items():
                need_retry = (any(cache.get(it[0], {}).get("status") == "REPORTED_ABSENT" for it in items) if q_op == "DYN" else all(cache.get(it[0], {}).get("status") == "REPORTED_ABSENT" for it in items))
                if need_retry:
                    for rk, rkey, f_idx, fh, ph in items:
                        if q_op == "DYN" and cache.get(rk, {}).get("status") != "REPORTED_ABSENT":
                            continue
                        prev_t = tiled_cache.get(rk, {})
                        prev_ts = prev_t.get("tile_statuses")
                        is_done = (prev_t.get("status") in {"FOUND", "MULTIPLE_CANDIDATES", "REPORTED_ABSENT"} and (prev_ts is None or all(s != "REJECTED" for s in prev_ts)))
                        if not is_done and rk not in seen_r:
                            seen_r.add(rk)
                            retry_targets.append((rk, rkey, f_idx, fh, ph))
        if retry_targets:
            if worker is None:
                worker = Step2VLMWorker(args.family, args.backend, args.model_dir)
            print(f"[step3 tiled-retry {args.family}] running 2x2 tiled retry on {len(retry_targets)} all-absent requests", flush=True)
            for rk, rkey, f_idx, fh, ph in retry_targets:
                im = loader.load_images(recs_by_key[rkey])[f_idx]
                ow, oh = im.size
                prev_t = tiled_cache.get(rk, {})
                tile_statuses = list(prev_t.get("tile_statuses") or ["PENDING"] * 4)
                tile_hits: List[Tuple[List[float], str, bool]] = list(prev_t.get("raw_tile_hits") or [])
                for t_idx, tile in enumerate(generate_overlapping_tiles_2x2(ow, oh, overlap=0.20)):
                    if tile_statuses[t_idx] not in {"PENDING", "REJECTED"}:
                        continue
                    crop_im = im.crop(tile)
                    raw_t = _gen_bbox_raw(worker, crop_im, _grounding_prompt(args.family, ph), max_px=300000)
                    pt = parse_atomic_bbox_response_v3(raw_t, adapter_family=args.family)
                    tile_statuses[t_idx] = pt["status"]
                    if pt["status"] in {"FOUND", "MULTIPLE_CANDIDATES"}:
                        for b, lbl in zip(pt["boxes_1000"], pt["labels"]):
                            clipped_internal = (
                                (t_idx in {0, 2} and b[2] >= 990.0)
                                or (t_idx in {1, 3} and b[0] <= 10.0)
                                or (t_idx in {0, 1} and b[3] >= 990.0)
                                or (t_idx in {2, 3} and b[1] <= 10.0)
                            )
                            tile_hits.append([map_tile_box_to_orig_px(b, tile), lbl, clipped_internal])
                any_rejected = any(s == "REJECTED" for s in tile_statuses)
                if tile_hits:
                    kept_px = nms_boxes_xyxy([h[0] for h in tile_hits], iou_thr=0.55)
                    kept_clipped, kept_labels = [], []
                    for kb in kept_px:
                        match_h = min(tile_hits, key=lambda h: sum(abs(a - b) for a, b in zip(kb, h[0])))
                        kept_clipped.append(bool(match_h[2]))
                        kept_labels.append(str(match_h[1]))
                    t_status = "FOUND" if len(kept_px) == 1 else "MULTIPLE_CANDIDATES"
                    t_entry = {
                        "req_key": rk, "cache_kind": "tiled", "frame_hash": fh, "phrase": canonical_phrase(ph),
                        "adapter_family": args.family, "prompt_ver": pver, "orig_wh": [ow, oh],
                        "status": t_status, "px_boxes": kept_px, "tile_clipped": kept_clipped, "labels": kept_labels,
                        "tile_statuses": tile_statuses, "raw_tile_hits": tile_hits, "reason": "OK_TILED_RETRY",
                    }
                elif not any_rejected:
                    t_entry = {
                        "req_key": rk, "cache_kind": "tiled", "frame_hash": fh, "phrase": canonical_phrase(ph),
                        "adapter_family": args.family, "prompt_ver": pver, "orig_wh": [ow, oh],
                        "status": "REPORTED_ABSENT", "px_boxes": [], "tile_clipped": [], "labels": [],
                        "tile_statuses": tile_statuses, "raw_tile_hits": [], "reason": "TILED_ABSENT",
                    }
                else:
                    # A rejected tile prevents an absence claim when no tile returns a detection.
                    t_entry = {
                        "req_key": rk, "cache_kind": "tiled", "frame_hash": fh, "phrase": canonical_phrase(ph),
                        "adapter_family": args.family, "prompt_ver": pver, "orig_wh": [ow, oh],
                        "status": "REJECTED", "px_boxes": [], "tile_clipped": [], "labels": [],
                        "tile_statuses": tile_statuses, "raw_tile_hits": [], "reason": "TILED_REJECTED",
                    }
                with open(tiled_path, "a", encoding="utf-8") as ft:
                    ft.write(json.dumps(t_entry, ensure_ascii=False) + "\n")
                    ft.flush()
                tiled_cache[rk] = t_entry


def cmd_solve_cpu(args):
    os.makedirs(args.out_dir, exist_ok=True)
    _preflight_files([args.manifest, args.compile_file, args.native_qwen], "solve-cpu")
    recs = load_jsonl(args.manifest)
    if args.max_scenes > 0:
        recs = recs[: args.max_scenes]
    qids = [r["question_id"] for r in recs]
    if len(qids) != len(set(qids)):
        raise ValueError(f"Duplicate question_id in manifest {args.manifest}")
    comps = {r["question_id"]: r for r in load_jsonl(args.compile_file)}

    fb_qwen = json.load(open(args.native_qwen, "r", encoding="utf-8"))
    fb_qwen_map = fb_qwen.get("by_qid", fb_qwen)
    fb_gemma_map = {}
    if args.native_gemma and os.path.exists(args.native_gemma):
        fg = json.load(open(args.native_gemma, "r", encoding="utf-8"))
        fb_gemma_map = fg.get("by_qid", fg)

    # Separate full-frame and tiled entries and sort ties deterministically.
    full_cands: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    tiled_cands: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in args.atomic_caches:
        if p and os.path.exists(p):
            for r in load_jsonl(p):
                kind = r.get("cache_kind") or ("tiled" if ("_tiled" in os.path.basename(p) or r.get("reason") in {"OK_TILED_RETRY", "TILED_ABSENT", "TILED_REJECTED"}) else "full")
                if kind == "tiled":
                    tiled_cands[r["req_key"]].append(r)
                else:
                    full_cands[r["req_key"]].append(r)

    def _canon_row_pick(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        return sorted(rows, key=lambda r: (
            0 if r.get("status") in {"FOUND", "MULTIPLE_CANDIDATES"} else (1 if r.get("status") == "REPORTED_ABSENT" else 2),
            hashlib.sha256(json.dumps({"px_boxes": r.get("px_boxes", []), "status": r.get("status")}, sort_keys=True).encode("utf-8")).hexdigest(),
        ))[0]

    box_cache: Dict[str, Dict[str, Any]] = {}
    for rk in set(full_cands.keys()) | set(tiled_cands.keys()):
        chosen = _canon_row_pick(full_cands[rk]) if rk in full_cands else None
        if rk in tiled_cands:
            tc = _canon_row_pick(tiled_cands[rk])
            if chosen is None or (chosen.get("status") == "REPORTED_ABSENT" and tc.get("status") in {"FOUND", "MULTIPLE_CANDIDATES", "REJECTED"}):
                chosen = tc
        if chosen is not None:
            box_cache[rk] = chosen

    arms_path = os.path.join(args.out_dir, f"step3_arms_cpu_{args.split}.jsonl")
    tmp_arms = f"{arms_path}.tmp.{os.getpid()}"
    if os.path.exists(tmp_arms):
        os.remove(tmp_arms)
    store = ResumableArmStore(tmp_arms, id_field="question_id")
    same_ev_qwen, same_ev_gemma = [], []
    ma_dirs = list(args.mapanything_dirs or [])

    for rec in recs:
        pub = strip_private_fields_whitelist(rec)
        qid = pub["question_id"]
        sid = pub["scene_id"]
        nf = int(pub["n_frames"])
        prog = comps[qid]["program"]
        gv, gp = _load_geom_cache(args.vggt_dirs, args.pi3_dirs, sid)
        gm = None
        for md in ma_dirs:
            mp = os.path.join(md, "scenes", f"{sid}.npz")
            if os.path.exists(mp):
                mz = np.load(mp, allow_pickle=False)
                gm = {k: mz[k] for k in mz.files}
                break

        aux_for_v = [gp] + ([gm] if gm is not None else [])
        aux_for_p = [gv] + ([gm] if gm is not None else [])
        aux_for_m = [gv, gp]

        def _build_cmap(family: str, ref_geom: Dict[str, Any]) -> Tuple[Dict[Tuple[int, str], List[Dict[str, Any]]], List[Dict[str, Any]], Dict[Tuple[int, str], str]]:
            pver = _prompt_ver_for_family(family)
            cmap: Dict[Tuple[int, str], List[Dict[str, Any]]] = defaultdict(list)
            gstat: Dict[Tuple[int, str], str] = {}
            obs = [{"frame_hash": str(ref_geom["frame_hashes"][f]), "orig_wh": tuple(int(x) for x in ref_geom["orig_wh"][f])} for f in range(nf)]
            for f_idx, ph in required_grounding_requests_v3(pub, prog):
                fh = pub["frame_hashes"][f_idx]
                rk = atomic_request_key(fh, ph, family, prompt_ver=pver)
                gr = box_cache.get(rk)
                if gr is not None:
                    expected_wh = tuple(int(x) for x in ref_geom["orig_wh"][f_idx])
                    gr_fam = gr.get("adapter_family") or gr.get("family")
                    if gr_fam != family or gr.get("frame_hash") != fh or tuple(int(x) for x in gr["orig_wh"]) != expected_wh:
                        raise ValueError(f"Atomic grounding cache integrity mismatch on {rk} for {qid}")
                    obs[f_idx] = {"frame_hash": gr["frame_hash"], "orig_wh": tuple(int(x) for x in gr["orig_wh"])}
                    cph = canonical_phrase(ph)
                    gstat[(f_idx, cph)] = gr["status"]
                    if gr["status"] in {"FOUND", "MULTIPLE_CANDIDATES"}:
                        t_clips = gr.get("tile_clipped") or [False] * len(gr["px_boxes"])
                        for pb, tc in zip(gr["px_boxes"], t_clips):
                            cmap[(f_idx, cph)].append({"px_box": pb, "tile_clipped": bool(tc)})
            return cmap, obs, gstat

        nat_q = int(fb_qwen_map[qid])
        c_q, obs_q, gs_q = _build_cmap("qwen", gv)
        verify_scene_fusion_contract(pub["frame_hashes"], obs_q, gv)
        r_vq = eval_l1_step3_on_scene(pub, prog, gv, c_q, native_pred=nat_q, aux_geoms=aux_for_v, ground_status_by_key=gs_q)
        store.append({"arm": "VGGT_QWEN_BOX_V3", "question_id": qid, "scene_id": sid, **r_vq})
        same_ev_qwen.append({
            "question_id": qid, "scene_id": sid, "frame_hashes": pub["frame_hashes"],
            "adopted": bool(r_vq["adopted"]),
            "raw_geom_state": r_vq["raw_geom_state"],
            "geom_payload_sha256": same_evidence_payload_sha256(r_vq["raw_geom_state"]),
            "fallback_pred": nat_q,
        })

        verify_scene_fusion_contract(pub["frame_hashes"], obs_q, gp)
        r_pq = eval_l1_step3_on_scene(pub, prog, gp, c_q, native_pred=nat_q, aux_geoms=aux_for_p, ground_status_by_key=gs_q)
        store.append({"arm": "PI3_QWEN_BOX_V3", "question_id": qid, "scene_id": sid, **r_pq})

        if gm is not None:
            verify_scene_fusion_contract(pub["frame_hashes"], obs_q, gm)
            r_mq = eval_l1_step3_on_scene(pub, prog, gm, c_q, native_pred=nat_q, aux_geoms=aux_for_m, ground_status_by_key=gs_q)
            store.append({"arm": "MAPANYTHING_QWEN_BOX_V3", "question_id": qid, "scene_id": sid, **r_mq})

        if fb_gemma_map:
            nat_g = int(fb_gemma_map[qid])
            r_vgs = eval_l1_step3_on_scene(pub, prog, gv, c_q, native_pred=nat_g, aux_geoms=aux_for_v, ground_status_by_key=gs_q)
            store.append({"arm": "VGGT_GEMMA_SHARED_BOX_V3", "question_id": qid, "scene_id": sid, **r_vgs})
            same_ev_gemma.append({
                "question_id": qid, "scene_id": sid, "frame_hashes": pub["frame_hashes"],
                "adopted": bool(r_vgs["adopted"]),
                "raw_geom_state": r_vgs["raw_geom_state"],
                "geom_payload_sha256": same_evidence_payload_sha256(r_vgs["raw_geom_state"]),
                "fallback_pred": nat_g,
            })
            c_g, obs_g, gs_g = _build_cmap("gemma3", gv)
            verify_scene_fusion_contract(pub["frame_hashes"], obs_g, gv)
            r_vgo = eval_l1_step3_on_scene(pub, prog, gv, c_g, native_pred=nat_g, aux_geoms=aux_for_v, ground_status_by_key=gs_g)
            store.append({"arm": "VGGT_GEMMA_OWN_BOX_V3", "question_id": qid, "scene_id": sid, **r_vgo})
            r_pgs = eval_l1_step3_on_scene(pub, prog, gp, c_q, native_pred=nat_g, aux_geoms=aux_for_p, ground_status_by_key=gs_q)
            store.append({"arm": "PI3_GEMMA_SHARED_BOX_V3", "question_id": qid, "scene_id": sid, **r_pgs})
            if gm is not None:
                r_mgs = eval_l1_step3_on_scene(pub, prog, gm, c_q, native_pred=nat_g, aux_geoms=aux_for_m, ground_status_by_key=gs_q)
                store.append({"arm": "MAPANYTHING_GEMMA_SHARED_BOX_V3", "question_id": qid, "scene_id": sid, **r_mgs})
                r_mgo = eval_l1_step3_on_scene(pub, prog, gm, c_g, native_pred=nat_g, aux_geoms=aux_for_m, ground_status_by_key=gs_g)
                store.append({"arm": "MAPANYTHING_GEMMA_OWN_BOX_V3", "question_id": qid, "scene_id": sid, **r_mgo})

    os.replace(tmp_arms, arms_path)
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
        print(f"[step3 solve-cpu {args.split}] {arm:30s}: n={len(rs)} adopted={ad} ({100.0*ad/max(1,len(rs)):.1f}%)", flush=True)


def _req_cache_digest(pub: Dict[str, Any], rq: Dict[str, Any], prompt_ver: str, model_fp: str) -> str:
    """Bind the request cache key to the request, public inputs, and model fingerprint."""
    payload = json.dumps({
        "question": pub["question"],
        "options": pub["options_shuffled"],
        "frame_hashes": pub["frame_hashes"],
        "n_frames": int(pub["n_frames"]),
        "adopted": bool(rq.get("adopted")),
        "raw_geom_state": rq.get("raw_geom_state"),
        "fallback_pred": int(rq["fallback_pred"]),
        "prompt_ver": prompt_ver,
        "model_fp": model_fp,
    }, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def cmd_vlm_controls(args):
    os.makedirs(args.out_dir, exist_ok=True)
    splits = list(args.splits) if getattr(args, "splits", None) else [args.split]
    manifests = list(args.manifests) if getattr(args, "manifests", None) else [args.manifest]
    reqs_list = list(args.same_evidence_reqs_list) if getattr(args, "same_evidence_reqs_list", None) else [args.same_evidence_reqs]
    _validate_split_args(splits, manifests, reqs_list)
    _preflight_files(list(manifests) + list(reqs_list), "vlm-controls")

    model_fp = _model_fingerprint(args.backend, args.model_dir)
    arm_name = f"SAME_EVIDENCE_{args.family.upper()}_V3"

    # Validate manifest and request coverage before initializing the model.
    preloaded = []
    for sp, man, req_path in zip(splits, manifests, reqs_list):
        recs, rec_by_qid_raw = _load_unique_jsonl_by_qid(man, "vlm-controls manifest")
        if args.max_scenes > 0:
            recs = recs[: args.max_scenes]
        _, req_map = _load_unique_jsonl_by_qid(req_path, "vlm-controls reqs")
        missing = [r["question_id"] for r in recs if r["question_id"] not in req_map]
        if missing:
            raise KeyError(f"Missing {len(missing)} request(s) in {req_path} before worker init (first: {missing[0]})")
        for r in recs:
            rq = req_map[r["question_id"]]
            if "frame_hashes" in rq and list(rq["frame_hashes"]) != list(r["frame_hashes"]):
                raise ValueError(f"Frame hash mismatch between manifest and same_ev_req for {r['question_id']}")
        preloaded.append((sp, recs, req_map))

    loader = MultiSourceImageLoader(
        mmsi_path=args.mmsi_parquet,
        sat_test_path=args.sat_test_parquet,
        sat_val_path=args.sat_val_parquet,
        treebench_path=args.treebench_tsv,
    )
    worker = Step2VLMWorker(args.family, args.backend, args.model_dir)

    for sp, recs, req_map in preloaded:
        out_path = os.path.join(args.out_dir, f"step3_same_ev_{args.family}_{sp}.jsonl")
        rec_by_qid = {r["question_id"]: strip_private_fields_whitelist(r) for r in recs}
        valid_prev = {}
        if os.path.exists(out_path):
            for r in load_jsonl(out_path):
                qid = r["question_id"]
                if qid in rec_by_qid and r.get("req_digest") == _req_cache_digest(rec_by_qid[qid], req_map[qid], VLM_CTRL_PROMPT_VER, model_fp):
                    valid_prev[qid] = r
        tmp_out = f"{out_path}.tmp.{os.getpid()}"
        with open(tmp_out, "w", encoding="utf-8") as fw:
            for r in valid_prev.values():
                fw.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp_out, out_path)

        store = ResumableArmStore(out_path, id_field="question_id")
        t0 = time.time()
        for idx, rec in enumerate(recs):
            pub = strip_private_fields_whitelist(rec)
            qid = pub["question_id"]
            if store.has(arm_name, qid):
                continue
            rq = req_map[qid]
            rdig = _req_cache_digest(pub, rq, VLM_CTRL_PROMPT_VER, model_fp)
            if rq["adopted"] and rq["raw_geom_state"] is not None:
                imgs = loader.load_images(rec)
                opts = pub["options_shuffled"]
                letters = OPTION_LETTERS[: len(opts)]
                opt_block = "\n".join(f"{letters[i]}. {opts[i]}" for i in range(len(opts)))
                geom_json = canonical_same_evidence_payload(rq["raw_geom_state"])
                g_sha = same_evidence_payload_sha256(rq["raw_geom_state"])
                prompt = (
                    f"You are given {len(imgs)} scene image(s) and explicit 3D geometric measurements computed from the scene:\n"
                    f"3D_GEOM_STATE = {geom_json}\n"
                    f"Use these exact geometric coordinates/angles and the images to answer accurately.\n"
                    f"Question: {pub['question']}\nOptions:\n{opt_block}\n"
                    f"Respond with ONLY the single capital letter ({', '.join(letters)})."
                )
                pred, _ = worker.score_mc(imgs, prompt, len(opts))
                store.append({"arm": arm_name, "question_id": qid, "scene_id": pub["scene_id"], "pred": int(pred), "adopted": True, "geom_payload_sha256": g_sha, "req_digest": rdig})
            else:
                store.append({"arm": arm_name, "question_id": qid, "scene_id": pub["scene_id"], "pred": int(rq["fallback_pred"]), "adopted": False, "geom_payload_sha256": None, "req_digest": rdig})
            if (idx + 1) % 100 == 0 or (idx + 1) == len(recs):
                print(f"[{arm_name} {sp}] {idx+1}/{len(recs)} elapsed={time.time()-t0:.1f}s", flush=True)


def _parse_sha256_seal_file(seal_path: str) -> Dict[str, str]:
    seal_dir = os.path.dirname(os.path.abspath(seal_path))
    out = {}
    with open(seal_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            digest, fname = s.split(None, 1)
            if fname.startswith("*"):
                fname = fname[1:]
            abs_p = os.path.abspath(fname if os.path.isabs(fname) else os.path.join(seal_dir, fname))
            out[abs_p] = digest
    if not out:
        raise ValueError(f"Empty seal file: {seal_path}")
    return out


def cmd_score(args):
    """Score predictions after validating file integrity and question coverage.
    - Requires --seal-file unless --allow-unsealed is explicitly specified
    - Hash and parse each sealed prediction file from the same in-memory bytes.
    - Reject duplicate manifest question IDs and require complete gold label coverage.
    """
    os.makedirs(args.out_dir, exist_ok=True)
    if not args.seal_file and not args.allow_unsealed:
        raise ValueError("--seal-file is required for sealed scoring (pass --allow-unsealed only in synthetic unit tests)")
    _preflight_files([args.manifest] + list(args.arm_files) + ([args.seal_file] if args.seal_file else []), "score")

    recs = load_jsonl(args.manifest)
    if args.max_scenes > 0:
        recs = recs[: args.max_scenes]
    exp_qids = [str(r["question_id"]) for r in recs]
    if len(exp_qids) != len(set(exp_qids)):
        raise ValueError(f"Duplicate question_id detected in manifest {args.manifest}")
    manifest_scene_by_qid = {str(r["question_id"]): str(r["scene_id"]) for r in recs}

    arm_files = [os.path.abspath(p) for p in args.arm_files if p and os.path.exists(p)]
    seal_map = _parse_sha256_seal_file(args.seal_file) if args.seal_file else {}

    # Verify sealed inputs and parse each arm from the same bytes used for hashing.
    verified_shas: Dict[str, str] = {}
    arms: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    by_arm_qids: Dict[str, List[str]] = defaultdict(list)
    for p in arm_files:
        with open(p, "rb") as fb:
            raw_bytes = fb.read()
        got_sha = hashlib.sha256(raw_bytes).hexdigest()
        if args.seal_file:
            if p not in seal_map:
                raise RuntimeError(f"Arm file {p} missing from --seal-file {args.seal_file}")
            if got_sha != seal_map[p]:
                raise RuntimeError(f"Seal SHA-256 mismatch for {p}: expected {seal_map[p]}, got {got_sha}")
        verified_shas[p] = got_sha
        for line in raw_bytes.decode("utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                uid = str(r.get("question_id", r["scene_id"]))
                arms[r["arm"]][uid] = r
                by_arm_qids[r["arm"]].append(uid)

    if args.seal_file:
        for sp_path, exp_sha in seal_map.items():
            if sp_path in verified_shas:
                continue
            if not os.path.exists(sp_path):
                raise RuntimeError(f"Sealed artifact missing from disk: {sp_path}")
            got_other = _file_sha256(sp_path)
            if got_other != exp_sha:
                raise RuntimeError(f"Sealed artifact SHA-256 mismatch for {sp_path}: expected {exp_sha}, got {got_other}")
            verified_shas[sp_path] = got_other

    exp_set = set(exp_qids)
    for req_arm in args.required_arms:
        if req_arm not in arms:
            raise RuntimeError(f"Missing required arm {req_arm}")
    for aname, got_list in by_arm_qids.items():
        if len(got_list) != len(set(got_list)):
            raise RuntimeError(f"Duplicate question_id detected in arm {aname}")
        if set(got_list) != exp_set:
            raise RuntimeError(f"Incomplete arm {aname}: missing {len(exp_set - set(got_list))} UIDs")

    # Load private gold labels and require complete manifest coverage.
    gold_map = {}
    for gp in args.gold_files:
        with open(gp, "r", encoding="utf-8") as fg:
            gdb = json.load(fg)
        for k, v in gdb.items():
            if isinstance(v, dict):
                gold_map[str(k)] = v
    missing_gold = [q for q in exp_qids if q not in gold_map]
    if missing_gold:
        raise RuntimeError(f"Incomplete gold coverage for {args.split}: {len(missing_gold)} missing (first: {missing_gold[0]})")

    def _corr(arm_name: str, qid: str) -> int:
        return 1 if int(arms[arm_name][qid]["pred"]) == int(gold_map[qid]["gold_idx_shuffled"]) else 0

    def _stats_pair(arm_a: str, arm_b: str, qids: Sequence[str]) -> Dict[str, Any]:
        b = c = ca = cb = n = 0
        by_scene = defaultdict(float)
        for qid in qids:
            ya, yb = _corr(arm_a, qid), _corr(arm_b, qid)
            n += 1; ca += ya; cb += yb
            if ya == 1 and yb == 0: b += 1
            elif ya == 0 and yb == 1: c += 1
            by_scene[manifest_scene_by_qid[qid]] += float(ya - yb)
        mc = exact_mcnemar(b, c)
        csf = cluster_sign_flip_exact(list(by_scene.values()))
        return {
            "arm_a": arm_a, "arm_b": arm_b, "N": n, "n_clusters": len(by_scene),
            "acc_a": round(ca / max(1, n), 4) if n > 0 else None,
            "acc_b": round(cb / max(1, n), 4) if n > 0 else None,
            "delta_pp": round(100.0 * (ca - cb) / n, 2) if n > 0 else None,
            "b": b, "c": c, "p_mcnemar_1": round(mc["p_one_sided_gt"], 6),
            "p_cluster_sign_flip_1": round(csf["p_one_sided_gt"], 6),
            "U95_pp": round(100.0 * conservative_u95_iid(n, b, c), 2) if n > 0 else None,
            "E_stop_06": round(fixed_quota_e_stop(n, b, c, 0.06, 0.30), 4) if n > 0 else None,
        }

    strata = {"ALL_SPLIT": exp_qids}
    if args.disjoint_qids_file and os.path.exists(args.disjoint_qids_file):
        with open(args.disjoint_qids_file, "r", encoding="utf-8") as fdq:
            dq = set(json.load(fdq))
        strata["STRICT_DISJOINT"] = [q for q in exp_qids if q in dq]
    by_src = defaultdict(list)
    for qid in exp_qids:
        by_src[gold_map[qid].get("source", "UNK")].append(qid)
    for k, v in by_src.items():
        strata[f"SOURCE_{k}"] = v

    is_sealed = bool(args.seal_file)
    report = {"split": args.split, "sealed": is_sealed, "seal_sha256": verified_shas, "strata_counts": {k: len(v) for k, v in strata.items()}, "accuracies": {}, "paired_comparisons": {}}
    for st_name, qids in strata.items():
        report["accuracies"][st_name] = {}
        for aname in sorted(arms.keys()):
            if set(qids).issubset(set(arms[aname].keys())):
                ys = [_corr(aname, q) for q in qids]
                ad_qids = [q for q in qids if arms[aname][q].get("adopted")]
                ys_ad = [_corr(aname, q) for q in ad_qids]
                report["accuracies"][st_name][aname] = {
                    "n": len(ys), "correct": sum(ys), "acc": round(sum(ys) / len(ys), 4) if ys else None,
                    "adopted": len(ad_qids), "adopted_rate": round(len(ad_qids) / len(ys), 4) if ys else None,
                    "adopted_acc": round(sum(ys_ad) / len(ys_ad), 4) if ys_ad else None,
                }

    pairs = [
        ("VGGT_QWEN_BOX_V3", "SAME_EVIDENCE_QWEN_V3"),
        ("VGGT_QWEN_BOX_V3", "NATIVE_QWEN"),
        ("PI3_QWEN_BOX_V3", "NATIVE_QWEN"),
        ("MAPANYTHING_QWEN_BOX_V3", "NATIVE_QWEN"),
        ("VGGT_GEMMA_SHARED_BOX_V3", "NATIVE_GEMMA3"),
        ("VGGT_GEMMA_SHARED_BOX_V3", "SAME_EVIDENCE_GEMMA3_V3"),
        ("VGGT_GEMMA_OWN_BOX_V3", "NATIVE_GEMMA3"),
        ("MAPANYTHING_GEMMA_OWN_BOX_V3", "NATIVE_GEMMA3"),
        ("PI3_GEMMA_SHARED_BOX_V3", "NATIVE_GEMMA3"),
    ]
    report["adopted_paired_comparisons"] = {}
    for st_name, qids in strata.items():
        report["paired_comparisons"][st_name] = {}
        report["adopted_paired_comparisons"][st_name] = {}
        for a, b in pairs:
            if a in arms and b in arms:
                report["paired_comparisons"][st_name][f"{a}_vs_{b}"] = _stats_pair(a, b, qids)
                ad_qids = [q for q in qids if arms[a][q].get("adopted")]
                if ad_qids:
                    report["adopted_paired_comparisons"][st_name][f"{a}_vs_{b}"] = _stats_pair(a, b, ad_qids)

    rep_name = f"step3_report_{args.split}.json" if is_sealed else f"step3_unsealed_report_{args.split}.json"
    out_p = os.path.join(args.out_dir, rep_name)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[STEP3 SCORE {args.split}] sealed={is_sealed} wrote {out_p}", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("compile-l1")
    pc.add_argument("--split", default=None); pc.add_argument("--manifest", default=None)
    pc.add_argument("--splits", nargs="+", default=None); pc.add_argument("--manifests", nargs="+", default=None)
    pc.add_argument("--backend", choices=["real", "mock"], default="real"); pc.add_argument("--model-dir", required=True)
    pc.add_argument("--out-dir", required=True); pc.add_argument("--max-scenes", type=int, default=0)

    pg = sub.add_parser("ground-atomic")
    pg.add_argument("--family", choices=["qwen", "gemma3"], required=True)
    pg.add_argument("--backend", choices=["real", "mock"], default="real"); pg.add_argument("--model-dir", required=True)
    pg.add_argument("--manifests", nargs="+", required=True); pg.add_argument("--compile-files", nargs="+", required=True)
    pg.add_argument("--seed-caches", nargs="*", default=[])
    pg.add_argument("--enable-tiled-retry", action="store_true")
    pg.add_argument("--mmsi-parquet", required=True); pg.add_argument("--sat-test-parquet", required=True)
    pg.add_argument("--sat-val-parquet", required=True); pg.add_argument("--treebench-tsv", required=True)
    pg.add_argument("--out-dir", required=True); pg.add_argument("--max-calls", type=int, default=0)

    ps = sub.add_parser("solve-cpu")
    ps.add_argument("--split", required=True); ps.add_argument("--manifest", required=True)
    ps.add_argument("--compile-file", required=True); ps.add_argument("--atomic-caches", nargs="+", required=True)
    ps.add_argument("--vggt-dirs", nargs="+", required=True); ps.add_argument("--pi3-dirs", nargs="+", required=True)
    ps.add_argument("--mapanything-dirs", nargs="*", default=[])
    ps.add_argument("--native-qwen", required=True); ps.add_argument("--native-gemma", default="")
    ps.add_argument("--out-dir", required=True); ps.add_argument("--max-scenes", type=int, default=0)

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
    pscore.add_argument("--seal-file", default=""); pscore.add_argument("--allow-unsealed", action="store_true")
    pscore.add_argument("--disjoint-qids-file", default=""); pscore.add_argument("--max-scenes", type=int, default=0)

    args = p.parse_args()
    if args.cmd == "compile-l1": cmd_compile_l1(args)
    elif args.cmd == "ground-atomic": cmd_ground_atomic(args)
    elif args.cmd == "solve-cpu": cmd_solve_cpu(args)
    elif args.cmd == "vlm-controls": cmd_vlm_controls(args)
    else: cmd_score(args)


if __name__ == "__main__":
    main()
