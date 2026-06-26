"""Orchestrate the Farmingdale plat-map digitizer pipeline.

    download -> extract -> index -> georeference -> validate -> build_app

Run stage 0 (download.py) first if the PDFs / cousub are not present.
"""
from __future__ import annotations
import os, sys, subprocess

PKG = os.path.dirname(os.path.abspath(__file__))
STAGES = ["extract", "index", "georeference", "validate", "build_app"]


def main():
    stages = sys.argv[1:] or STAGES
    for s in stages:
        print(f"\n{'='*60}\n# {s}\n{'='*60}")
        r = subprocess.run([sys.executable, f"{s}.py"], cwd=PKG)
        if r.returncode != 0:
            print(f"stage {s} failed ({r.returncode})"); sys.exit(r.returncode)
    print("\nDone. Serve: cd output/farmingdale && python3 -m http.server 8000")


if __name__ == "__main__":
    main()
