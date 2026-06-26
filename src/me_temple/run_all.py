"""End-to-end pipeline for the Temple, ME plat-map digitizer.

Stages (each module also runs standalone from this folder):
  0 download     fetch the 13 tax-map PDFs + cousub (75980) + Franklin water
  1 render       rasterize each sheet to grayscale (1-bit CCITT page) + face
  2 calibrate    record each sheet's title-block scale (ft/px; varies by sheet)
  3 vectorize    road-sealing watershed -> parcels; reject roads/text/containers
  4 labels       OCR lot ids + ACREAGES + frontage dimensions
  5 georeference oriented (phi) 3x3 true-scale grid assignment + cousub fit
  6 clip         per-sheet disjoint + grid-cell clip + gap-fill within LAND
                 (water excluded) + lot-id/acreage attach -> WGS84 GeoJSONL
  7 validate     overlaps, containment, coverage(land), area + dimension reconciliation
  8 qa_overlay   placed_by_map + coverage QA renders
  9 build_app    Leaflet viewer + thinned GeoJSON + boundary + water

Only the 9 RURAL sheets (R1..R9) form the parcel fabric; the 4 URBAN blow-ups
(U1,U2,U4,U6) are higher-detail insets of R9's village (see README).

Usage:  python3 run_all.py [stage ...]   (default: all except download)
"""
from __future__ import annotations
import subprocess, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))

STAGES = ["download", "render", "calibrate", "vectorize", "labels",
          "georeference", "clip", "validate", "qa_overlay", "build_app"]
DEFAULT = ["render", "calibrate", "vectorize", "labels",
           "georeference", "clip", "validate", "qa_overlay", "build_app"]


def run(mod):
    print(f"\n=== {mod} ===", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, f"{mod}.py")], check=True)


if __name__ == "__main__":
    sel = sys.argv[1:] or DEFAULT
    for s in sel:
        if s not in STAGES:
            print(f"unknown stage {s}; choices: {STAGES}"); sys.exit(1)
        run(s)
    print("\nPipeline complete. Outputs in output/temple/ ; QA in qa/temple/")
