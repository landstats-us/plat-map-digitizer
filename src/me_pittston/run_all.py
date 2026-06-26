"""End-to-end pipeline orchestrator for the Pittston, ME plat-map digitizer.

Stages (each module is also runnable standalone):
  0 download   fetch the 2025 tax-map PDFs + extract the Census cousub (59110)
  1 extract    read vector parcels (dark-gray boundaries), town line, water; scale
  2 ocr        OCR the outlined labels -> lot id / acreage (page-point coords)
  3 assemble   stitch sheets into one common ground-feet frame via shared parcels
  4 georef     fit town line -> cousub, dedup cross-sheet copies, -> WGS84 GeoJSONL
  5 validate   area reconciliation, overlaps, containment, coverage (geodesic)
  6 app        Leaflet viewer + thinned GeoJSON + boundary

Usage:  python3 run_all.py [stage ...]   (default: all except download)
"""
from __future__ import annotations
import subprocess, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))

STAGES = ["download", "extract", "ocr", "assemble", "georeference", "validate", "build_app"]
DEFAULT = ["extract", "ocr", "assemble", "georeference", "validate", "build_app"]


def run(mod):
    print(f"\n=== {mod} ===", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, f"{mod}.py")], check=True)


if __name__ == "__main__":
    sel = sys.argv[1:] or DEFAULT
    for s in sel:
        if s not in STAGES:
            print(f"unknown stage {s}; choices: {STAGES}"); sys.exit(1)
        run(s)
    print("\nPipeline complete. Outputs in output/pittston/ ; QA in qa/pittston/")
