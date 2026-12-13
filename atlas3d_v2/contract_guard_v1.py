"""Dataset disjointness, question coverage, token validation, and artifact integrity.

Includes content-based model fingerprints and an overflow-safe fixed-quota e-value.
"""

import hashlib
import json
import math
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


def exact_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def decoded_pil_rgb_sha256(im: Image.Image) -> str:
    rgb = im.convert("RGB")
    payload = f"{rgb.size[0]}x{rgb.size[1]}:".encode("ascii") + rgb.tobytes()
    return hashlib.sha256(payload).hexdigest()


def decoded_rgb_sha256(path: str) -> str:
    with Image.open(path) as im:
        return decoded_pil_rgb_sha256(im)


def model_artifact_digest(model_dir: str, backend: str = "real") -> str:
    """Hash model configurations, tokenizers, and the full contents of each weight shard."""
    if backend == "mock":
        return "mock_v2"
    abs_dir = os.path.abspath(model_dir)
    parts = [abs_dir]
    key_files = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.json",
        "chat_template.jinja",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "generation_config.json",
        "model.safetensors.index.json",
    )
    for fn in key_files:
        fp = os.path.join(abs_dir, fn)
        if os.path.exists(fp):
            parts.append(f"{fn}:{exact_file_sha256(fp)[:24]}")
    # Hash full contents of every weight shard so same-size replacements invalidate cache
    if os.path.isdir(abs_dir):
        shards = sorted(f for f in os.listdir(abs_dir) if f.endswith(".safetensors") or f.endswith(".bin"))
        for sf in shards:
            sp = os.path.join(abs_dir, sf)
            parts.append(f"shard:{sf}:{os.stat(sp).st_size}:{exact_file_sha256(sp)[:24]}")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:32]


def _require_strict_int(name: str, val: Any) -> int:
    if isinstance(val, bool):
        raise ValueError(f"Count {name} cannot be bool: {val!r}")
    if isinstance(val, (int, np.integer)):
        return int(val)
    raise ValueError(f"Count {name} must be an integer (no fractional truncation), got {val!r}")


def log10_fixed_quota_e_stop(
    N: int,
    b: int,
    c: int,
    delta: float = 0.06,
    lam: float = 0.30,
) -> Dict[str, Any]:
    """Compute the fixed-quota e-value and log10(e) from validated integer counts."""
    N_i = _require_strict_int("N", N)
    b_i = _require_strict_int("b", b)
    c_i = _require_strict_int("c", c)
    if N_i < 0 or b_i < 0 or c_i < 0 or (b_i + c_i) > N_i:
        raise ValueError(f"Illegal counts for e_stop: N={N_i}, b={b_i}, c={c_i}")
    if not (0.0 < delta < 1.0) or not (0.0 < lam <= 1.0):
        raise ValueError(f"Invalid delta/lam: delta={delta}, lam={lam}")

    D = b_i + c_i
    t1 = 1.0 + lam * (delta - 1.0)
    t2 = 1.0 + lam * (delta + 1.0)
    t3 = 1.0 + lam * delta
    if (t1 <= 0.0 and b_i > 0) or (t2 <= 0.0 and c_i > 0) or (t3 <= 0.0 and (N_i - D) > 0):
        return {
            "N": N_i,
            "b": b_i,
            "c": c_i,
            "log_e": None,
            "log10_e": None,
            "e_stop_06": 0.0,
        }
    log_e = 0.0
    if b_i > 0:
        log_e += float(b_i) * math.log(t1)
    if c_i > 0:
        log_e += float(c_i) * math.log(t2)
    if (N_i - D) > 0:
        log_e += float(N_i - D) * math.log(t3)
    log10_e = log_e / math.log(10.0)
    if log_e > 709.0:
        e_val_capped: Any = "OVERFLOW(>1e307)"
    elif log_e < -745.0:
        e_val_capped = 0.0
    else:
        e_val_capped = round(math.exp(log_e), 12) if abs(log_e) < 20.0 else math.exp(log_e)
    return {
        "N": N_i,
        "b": b_i,
        "c": c_i,
        "log_e": round(log_e, 6),
        "log10_e": round(log10_e, 4),
        "e_stop_06": e_val_capped,
    }


def verify_uid_exact_set(
    rows: Iterable[Dict[str, Any]],
    expected_qids: Sequence[str],
    arm_name: str,
    id_field: str = "question_id",
) -> Dict[str, Dict[str, Any]]:
    """Validate raw question IDs before indexing.
    - Require unique expected question IDs.
    - Reject duplicate, missing, or unexpected IDs in the raw rows.
    """
    exp_list = [str(q) for q in expected_qids]
    if len(exp_list) != len(set(exp_list)):
        raise RuntimeError(f"[{arm_name}] Duplicate UIDs inside expected_qids: {len(exp_list)} vs {len(set(exp_list))}")

    row_list = list(rows)
    seen: Dict[str, Dict[str, Any]] = {}
    dups: List[str] = []
    for r in row_list:
        q = str(r.get(id_field, ""))
        if not q:
            raise RuntimeError(f"[{arm_name}] Empty {id_field} in row: {r}")
        if q in seen:
            dups.append(q)
        seen[q] = r
    if dups:
        raise RuntimeError(f"[{arm_name}] Duplicate {id_field}s in raw rows: n_dups={len(dups)} sample={dups[:5]}")

    exp_set = set(exp_list)
    got_set = set(seen.keys())
    if got_set != exp_set:
        missing = sorted(exp_set - got_set)[:5]
        extra = sorted(got_set - exp_set)[:5]
        raise RuntimeError(
            f"[{arm_name}] Exact UID set mismatch: expected={len(exp_set)} got={len(got_set)} "
            f"missing_sample={missing} extra_sample={extra}"
        )
    return seen


def verify_single_token_options(tokenizer: Any, letters: Sequence[str], processor: Any = None) -> Dict[str, int]:
    """Require distinct single-token option letters in isolation and after the multimodal chat prefix."""
    mapping: Dict[str, int] = {}
    for L in letters:
        ids = tokenizer.encode(L, add_special_tokens=False)
        if len(ids) != 1:
            raise RuntimeError(f"Option letter {L!r} tokenized into {len(ids)} tokens: {ids}")
        mapping[L] = int(ids[0])
    if len(set(mapping.values())) != len(letters):
        raise RuntimeError(f"Non-unique option token IDs: {mapping}")

    # Verify token ID stays exact (exact prefix preservation + length +1) immediately after chat generation prompt
    tmpl_owner = processor if (processor is not None and hasattr(processor, "apply_chat_template")) else (
        tokenizer if hasattr(tokenizer, "apply_chat_template") else None
    )
    if tmpl_owner is not None:
        dummy_msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Question: test\nRespond with ONLY the single capital letter."},
                ],
            }
        ]
        try:
            prefix_txt = tmpl_owner.apply_chat_template(dummy_msgs, tokenize=False, add_generation_prompt=True)
        except Exception as e:
            raise RuntimeError(f"apply_chat_template failed during option token verification: {e}") from e
        prefix_ids = [int(x) for x in tokenizer.encode(prefix_txt, add_special_tokens=False)]
        for L in letters:
            full_ids = [int(x) for x in tokenizer.encode(prefix_txt + L, add_special_tokens=False)]
            if len(full_ids) != len(prefix_ids) + 1 or full_ids[:-1] != prefix_ids or full_ids[-1] != mapping[L]:
                raise RuntimeError(
                    f"Chat-suffix token drift for letter {L!r}: "
                    f"prefix_tail={prefix_ids[-4:]} full_tail={full_ids[-5:]} expected={mapping[L]}"
                )
    return mapping


def audit_split_disjointness(
    target_recs: Sequence[Dict[str, Any]],
    reference_recs_by_split: Dict[str, Sequence[Dict[str, Any]]],
    target_image_root: Optional[str] = None,
    ref_image_root_by_split: Optional[Dict[str, str]] = None,
    image_loader: Any = None,
) -> Dict[str, Any]:
    """Check disjointness using raw frame hashes and decoded RGB hashes. Raise on decoding errors."""
    ref_raw: Dict[str, set] = {}
    ref_rgb: Dict[str, set] = {}
    ref_rgb_checked: Dict[str, int] = {}
    for sp, recs in reference_recs_by_split.items():
        r_set = set()
        for rec in recs:
            for fh in rec.get("frame_hashes", []):
                r_set.add(str(fh))
        ref_raw[sp] = r_set
        if image_loader is not None or (ref_image_root_by_split and sp in ref_image_root_by_split):
            g_set = set()
            missing = 0
            checked = 0
            for rec in recs:
                if rec.get("image_paths") and ref_image_root_by_split and sp in ref_image_root_by_split:
                    root = ref_image_root_by_split[sp]
                    for ip in rec.get("image_paths", []):
                        fp = os.path.join(root, str(ip))
                        if not os.path.exists(fp):
                            missing += 1
                        else:
                            g_set.add(decoded_rgb_sha256(fp))
                            checked += 1
                elif image_loader is not None:
                    imgs = image_loader.load_images(rec)
                    if not imgs:
                        missing += 1
                    for im in imgs:
                        g_set.add(decoded_pil_rgb_sha256(im))
                        checked += 1
            if missing > 0 or checked == 0:
                raise RuntimeError(f"Decoded RGB audit failed for ref split {sp}: checked={checked} missing={missing}")
            ref_rgb[sp] = g_set
            ref_rgb_checked[sp] = checked

    tgt_raw = set()
    tgt_rgb = set()
    tgt_qids = set()
    tgt_missing = 0
    tgt_checked = 0
    check_tgt_rgb = bool(target_image_root or image_loader is not None)
    for rec in target_recs:
        tgt_qids.add(str(rec.get("question_id", "")))
        for fh in rec.get("frame_hashes", []):
            tgt_raw.add(str(fh))
        if rec.get("image_paths") and target_image_root:
            for ip in rec.get("image_paths", []):
                fp = os.path.join(target_image_root, str(ip))
                if not os.path.exists(fp):
                    tgt_missing += 1
                else:
                    tgt_rgb.add(decoded_rgb_sha256(fp))
                    tgt_checked += 1
        elif image_loader is not None:
            imgs = image_loader.load_images(rec)
            if not imgs:
                tgt_missing += 1
            for im in imgs:
                tgt_rgb.add(decoded_pil_rgb_sha256(im))
                tgt_checked += 1
    if check_tgt_rgb and (tgt_missing > 0 or tgt_checked == 0):
        raise RuntimeError(f"Decoded RGB audit failed for target split: checked={tgt_checked} missing={tgt_missing}")

    overlap: Dict[str, Any] = {}
    for sp, r_set in ref_raw.items():
        ref_qids = {str(r.get("question_id", "")) for r in reference_recs_by_split[sp]}
        raw_ov = sorted(tgt_raw & r_set)
        qid_ov = sorted(tgt_qids & ref_qids)
        rgb_ov = sorted(tgt_rgb & ref_rgb[sp]) if (check_tgt_rgb and sp in ref_rgb) else None
        overlap[sp] = {
            "qid_overlap": len(qid_ov),
            "raw_frame_hash_overlap": len(raw_ov),
            "decoded_rgb_overlap": len(rgb_ov) if rgb_ov is not None else "NOT_CHECKED",
            "ref_rgb_checked": ref_rgb_checked.get(sp, 0),
        }
    return {
        "n_target_records": len(target_recs),
        "n_target_unique_raw_frames": len(tgt_raw),
        "n_target_rgb_checked": tgt_checked,
        "n_target_unique_decoded_rgb": len(tgt_rgb) if check_tgt_rgb else None,
        "overlaps": overlap,
    }


def write_pre_score_seal(
    seal_path: str,
    file_paths: Sequence[str],
    base_dir: Optional[str] = None,
    allow_overwrite: bool = False,
) -> Dict[str, str]:
    """Write immutable SHA-256 seal manifest across critical artifacts before opening gold.

    If `seal_path` already exists with identical digests, re-scoring is idempotent;
    if `seal_path` exists with different entries/digests and `allow_overwrite=False`, raises RuntimeError.
    """
    entries: Dict[str, str] = {}
    lines: List[str] = []
    for p in sorted(set(file_paths)):
        sha = exact_file_sha256(p)
        rel = os.path.relpath(p, base_dir) if base_dir else p
        entries[rel] = sha
        lines.append(f"{sha}  {rel}\n")
    new_text = "".join(lines)
    if os.path.exists(seal_path) and not allow_overwrite:
        with open(seal_path, "r", encoding="utf-8") as fr:
            old_text = fr.read()
        if old_text == new_text:
            return entries
        raise RuntimeError(
            f"Refusing to overwrite modified pre-score seal {seal_path}; rotate output directory before rescoring changed artifacts."
        )
    os.makedirs(os.path.dirname(os.path.abspath(seal_path)), exist_ok=True)
    tmp = f"{seal_path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fw:
        fw.write(new_text)
    os.replace(tmp, seal_path)
    return entries


def verify_pre_score_seal(seal_path: str, base_dir: Optional[str] = None) -> Dict[str, Any]:
    """Verify every entry in seal_path matches exact disk bytes."""
    checked = 0
    mismatches: List[str] = []
    missing: List[str] = []
    with open(seal_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            exp_sha, rel = s.split(None, 1)
            rel = rel.lstrip("*")
            full = rel if os.path.isabs(rel) or not base_dir else os.path.join(base_dir, rel)
            if not os.path.exists(full):
                missing.append(rel)
                continue
            got = exact_file_sha256(full)
            checked += 1
            if got != exp_sha:
                mismatches.append(f"{rel}: expected {exp_sha}, got {got}")
    return {
        "ok": (len(mismatches) == 0 and len(missing) == 0 and checked > 0),
        "checked": checked,
        "missing": missing,
        "mismatches": mismatches,
    }
