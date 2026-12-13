#!/usr/bin/env python3
"""Import check for every module in this archive.

The MindCube and ViewSpatial GPU entry points need PyTorch at import time and
are reported as SKIP when it is not installed. Any other import error is a
failure.
"""
import importlib
import os
import sys

OPTIONAL = {"torch"}
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def main() -> int:
    n_ok = n_skip = n_fail = 0
    for pkg in ("atlas3d", "atlas3d_v2"):
        for fn in sorted(os.listdir(os.path.join(ROOT, pkg))):
            if not fn.endswith(".py") or fn.startswith(("__", "test_")):
                continue
            name = f"{pkg}.{fn[:-3]}"
            try:
                importlib.import_module(name)
            except ModuleNotFoundError as e:
                if (e.name or "").split(".")[0] in OPTIONAL:
                    n_skip += 1
                    print(f"SKIP {name} (requires {e.name.split('.')[0]})")
                else:
                    n_fail += 1
                    print(f"FAIL {name}: {e}")
            except Exception as e:
                n_fail += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
            else:
                n_ok += 1
                print(f"OK   {name}")
    print(f"imports: {n_ok} ok, {n_skip} skipped, {n_fail} failed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
