"""End-to-end pipeline for the Leeds, ME plat-map digitizer.

Stages (each module also runs standalone from this folder):
  0 download     fetch the 15 Sewall tax-map PDFs + cousub (38565) + TIGER water
  1 render       rasterize each sheet to grayscale + detect the neatline
  2 calibrate    record the nominal plot scale (ft/px); the TRUE scale is fit later
  3 vectorize    road-sealing watershed -> parcels; reject roads/text/zoning-bubbles
  4 labels       OCR lot ids + frontage dimensions (no acreages on these maps)
  5 georeference grid (sheet_layout) + geometry-pinned scale + global cousub fit
  6 clip         per-sheet disjoint + cell clip + gap-fill within LAND (water excluded)
                 + lot-id attach -> WGS84 GeoJSONL
  7 validate     overlaps, containment, coverage (land), dimension reconciliation
  8 build_app    Leaflet viewer + thinned GeoJSON + boundary + water

Usage:  python3 run_all.py [stage ...]   (default: all except download)
"""
from __future__ import annotations
import subprocess, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))

STAGES = ["download", "render", "calibrate", "vectorize", "labels",
          "georeference", "clip", "validate", "build_app"]
DEFAULT = ["render", "calibrate", "vectorize", "labels",
           "georeference", "clip", "validate", "build_app"]


def run(mod):
    print(f"\n=== {mod} ===", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, f"{mod}.py")], check=True)


if __name__ == "__main__":
    sel = sys.argv[1:] or DEFAULT
    for s in sel:
        if s not in STAGES:
            print(f"unknown stage {s}; choices: {STAGES}"); sys.exit(1)
        run(s)
    print("\nPipeline complete. Outputs in output/leeds/ ; QA in qa/leeds/")
