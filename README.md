# ATLAS-3D: Core Solver Source Code, Unit Tests, and Summary Data Archive

This archive accompanies the IEEE TPAMI regular manuscript:
**"ATLAS-3D: Identifiability-Aware Selective Geometric Execution for 3D Spatial Reasoning in Vision-Language Models"**
(Yuxing Peng, Zhiqing Tang, Weijia Jia, Wei Zhao).

## Directory Structure

- `atlas3d/` — Base 3D geometry utilities, camera projection, image loading, and statistical helpers (`geometry.py`, `stats_protocol.py`, `manifest_and_placebo.py`, `image_loader.py`, `test_atlas3d_acceptance.py`).
- `atlas3d_v2/` — Core ATLAS-3D typed geometric execution engine across all five benchmarks:
  - `so3_operators.py`: Scale- and rotation-invariant Sim(3)/H/H0 geometric operators.
  - `step1a_extract_backbones.py`, `step1a_mapanything.py`, `step1b_factorized_eval.py`: Preprocessing, feed-forward backbone interfaces, and factorized geometry helpers.
  - `step2_core.py`, `step2_pipeline.py`: Initial (Pass-1) typed L_geo compiler and deterministic solver for MMSI-SAT.
  - `step3_core.py`, `step3_pipeline.py`: Expanded (Final) typed L_geo compiler for MMSI-SAT (adding `COMPASS_WORLD_FRAME`, `VIEW_SIDE`, `EXTENT_CMP`, `ALTITUDE_CMP`) reusing Pass-1 margin thresholds for existing operators.
  - `step3_3dsr_adapter.py`, `step3_3dsr_pipeline.py`: Single-view 3DSRBench canonical crop-heading and Manhattan vertical alignment adapter.
  - `vsi_eval.py`: Multi-frame VSI-Bench directional and cross-cloud surface-proximity (`q_0.05`) evaluator.
  - `mindcube_eval.py`, `viewspatial_eval.py`: External benchmark adapters for MindCube-Tiny and deduplicated ViewSpatial-Bench.
  - `batch4_worker.py`, `run_native_mc.py`, `cuda_runtime.py`: Option-scoring VLM workers, the native multiple-choice prompt, and CUDA initialization used by the benchmark evaluators.
  - `contract_guard_v1.py`, `vsi_bench_prep.py`: Question-ID and checksum checks, and VSI-Bench task routing, scoring, and video-clustered statistics.
  - `spec_table_v2.py`: Structured `SpecTable` geometric serializer and schema validator.
  - `stats_v2.py`, `stats_twosided.py`: Cluster-level permutation and bootstrap inference, including exact two-sided cluster sign-flip dynamic programming (`exact_cluster_signflip_dp_twosided`) and Monte Carlo two-sided sign-flip tests (`mc_cluster_signflip_twosided`).
  - `v9_vsi_mixed_nl_compiler.py`: Protocol II natural-language AST compiler and semantic verifier (C_sem).
  - `test_*.py`: Automated unit test suites (6 suites, 43 tests total).
- `check_imports.py` — Imports every module in the archive and reports any unresolved dependency.
- `paper_repro/build_tables_and_macros.py` — Standalone script that reads `source_data/` and regenerates main-text Tables IV--IX, Supplemental Tables S2--S15, and all LaTeX metric macros (`metrics_macros.tex` and `metrics_v22_macros.tex`) into `paper_repro/generated/`.
- `source_data/` — 21 checksum-verified JSON summary reports (`SHA256SUMS.txt`) backing Tables IV--IX and Supplemental Tables S2--S15, plus `ground_mindcube_qwen4b.json` (the cached Qwen3-VL-4B 2D entity detections for MindCube-Tiny with paths normalized to benchmark-relative `other_all_image/...` keys; paper MindCube-Tiny numbers use this cache, and placing a copy at `./data/out/exp51_mindcube/ground_mindcube_qwen4b.json` lets `mindcube_eval.py` reproduce all 452 adopted solver predictions, given the question manifest, images, and scene caches). Full raw benchmark images, 3D pointmaps, and per-item logs are omitted to keep the archive compact. The archive contains the solvers and the benchmark evaluation modules; it does not contain the benchmark images, the question manifests, or the VGGT-1B scene caches that the VSI-Bench, MindCube-Tiny, and ViewSpatial-Bench evaluators read (`mindcube_eval.py` and `viewspatial_eval.py` look for them under `./data`). `mindcube_eval.py` covers the Qwen3-VL-4B run.

## Verification Commands

Requires Python 3.10+ with `numpy`, `scipy`, `pillow`, and `pyarrow`. PyTorch and Transformers 5 are needed only to run the VLM evaluators. From the unpacked archive root:

```bash
# 1. Verify source data checksums
(cd source_data && shasum -a 256 -c SHA256SUMS.txt)

# 2. Run all 6 unit test suites (43 tests)
PYTHONPATH=. python3 atlas3d/test_atlas3d_acceptance.py
PYTHONPATH=. python3 atlas3d_v2/test_atlas3d_v2_acceptance.py
PYTHONPATH=. python3 atlas3d_v2/test_step2_acceptance.py
PYTHONPATH=. python3 atlas3d_v2/test_step3_acceptance.py
PYTHONPATH=. python3 atlas3d_v2/test_step3_3dsr_unit.py
PYTHONPATH=. python3 atlas3d_v2/test_stats_twosided.py

# 3. Check that all modules import (the two GPU entry points are skipped without PyTorch)
python3 check_imports.py

# 4. Regenerate main Tables IV-IX, Supplemental Tables S2-S15, and LaTeX macros
python3 paper_repro/build_tables_and_macros.py
```
