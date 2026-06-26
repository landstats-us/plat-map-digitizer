"""Orchestrate the full Newfield pipeline (stages 1-9). Stage 0 (download.py)
must have run first (network): it fetches the 65 PDFs + the TIGER cousub.

    python3 download.py          # stage 0 (network)
    python3 run_all.py           # stages 1-9

Each stage is a sibling module run in-process. Re-running is idempotent.
"""
from __future__ import annotations
import importlib, sys, time

STAGES = ["render", "calibrate", "index", "vectorize", "ocr",
          "georeference", "clip", "validate", "build_app", "qa_overlay"]


def main():
    only = sys.argv[1:]
    for name in STAGES:
        if only and name not in only:
            continue
        print(f"\n===== {name} =====")
        t = time.time()
        mod = importlib.import_module(name)
        sys.argv = [name + ".py"]          # stage modules read sys.argv for sheet filters
        mod.main()
        print(f"----- {name} done in {time.time()-t:.1f}s -----")


if __name__ == "__main__":
    main()
