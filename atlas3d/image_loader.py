"""Unified RGB image loader for MMSI-Bench, SAT_test, SAT_val, and TreeBench manifests."""

import base64
import csv
import hashlib
import io
import os
import sys
from typing import Dict, List, Optional

import pyarrow.parquet as pq
from PIL import Image

csv.field_size_limit(sys.maxsize)


class MultiSourceImageLoader:
    def __init__(self, mmsi_path: str, sat_test_path: str, sat_val_path: str, treebench_path: str):
        self._mmsi_path = mmsi_path
        self._sat_test_path = sat_test_path
        self._sat_val_path = sat_val_path
        self._tb_path = treebench_path
        self._mmsi_tbl = None
        self._sat_test_tbl = None
        self._sat_val_tbl = None
        self._tb_rows: Optional[List[str]] = None

    def _ensure_mmsi(self):
        if self._mmsi_tbl is None:
            self._mmsi_tbl = pq.read_table(self._mmsi_path, columns=["images"])

    def _ensure_sat_test(self):
        if self._sat_test_tbl is None:
            self._sat_test_tbl = pq.read_table(self._sat_test_path, columns=["image_bytes"])

    def _ensure_sat_val(self):
        if self._sat_val_tbl is None:
            self._sat_val_tbl = pq.read_table(self._sat_val_path, columns=["image_bytes"])

    def _ensure_tb(self):
        if self._tb_rows is None:
            self._tb_rows = []
            with open(self._tb_path, "r", encoding="utf-8") as f:
                for r in csv.DictReader(f, delimiter="\t"):
                    self._tb_rows.append(r.get("image", ""))

    def load_images(self, rec: Dict) -> List[Image.Image]:
        origin = rec["split_origin"]
        row_idx = int(rec["row_idx"])
        expected_hashes = rec["frame_hashes"]

        raw_list: List[bytes] = []
        if origin == "mmsi_bench":
            self._ensure_mmsi()
            raw_list = list(self._mmsi_tbl["images"][row_idx].as_py())
        elif origin == "sat_test_real":
            self._ensure_sat_test()
            raw_list = list(self._sat_test_tbl["image_bytes"][row_idx].as_py())
        elif origin == "sat_val_syn":
            self._ensure_sat_val()
            raw_list = list(self._sat_val_tbl["image_bytes"][row_idx].as_py())
        elif origin == "treebench_holdout":
            self._ensure_tb()
            raw_list = [base64.b64decode(self._tb_rows[row_idx])]
        else:
            raise ValueError(f"Unknown split_origin: {origin}")

        assert len(raw_list) == len(expected_hashes), f"Frame count mismatch for {rec['question_id']}"
        imgs: List[Image.Image] = []
        for raw_b, eh in zip(raw_list, expected_hashes):
            got = hashlib.sha256(raw_b).hexdigest()[:16]
            assert got == eh, f"Hash mismatch for {rec['question_id']}: {got} != {eh}"
            imgs.append(Image.open(io.BytesIO(raw_b)).convert("RGB"))
        return imgs
