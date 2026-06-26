"""End-to-end pipeline for the Otisfield, ME plat-map digitizer.

Stages (each module also runs standalone from this folder):
  0 download     fetch 37 O'Donnell tax-map PDFs + cousub (55960) + TIGER water (Oxford)
  1 render       rasterize each sheet to grayscale + detect the neatline
  2 calibrate    per-sheet scale from the /Measure dict (rural 500ft, urban 100ft, U21 200)
  3 index        sheet centres (cousub-bbox fractions) + content rotation (~46deg)
  4 vectorize    road-sealing watershed -> parcels; reject roads/text/container basins
  5 labels       lot id + acreage from vector text + OCR -> attached to parcels
  6 georeference place + urban-over-rural territory partition + gap-fill within LAND
                 (water excluded) + cousub clip -> WGS84 GeoJSONL
  7 validate     overlaps, containment, coverage (land), acreage reconciliation
  8 build_app    Leaflet viewer + thinned GeoJSON + boundary + water
  9 qa_overlay   placed-by-sheet / by-kind / coverage QA renders

Usage:  python3 run_all.py [stage ...]   (default: all except download)
"""
from __future__ import annotations
import subprocess, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))

STAGES = ["download", "render", "calibrate", "index", "vectorize", "labels",
          "georeference", "validate", "build_app", "qa_overlay"]
DEFAULT = ["render", "calibrate", "index", "vectorize", "labels",
           "georeference", "validate", "build_app", "qa_overlay"]


def run(mod):
    print(f"\n=== {mod} ===", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, f"{mod}.py")], check=True)


if __name__ == "__main__":
    sel = sys.argv[1:] or DEFAULT
    for s in sel:
        if s not in STAGES:
            print(f"unknown stage {s}; choices: {STAGES}"); sys.exit(1)
        run(s)
    print("\nPipeline complete. Outputs in output/otisfield/ ; QA in qa/otisfield/")
