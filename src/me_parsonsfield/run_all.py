"""End-to-end pipeline orchestrator for the Parsonsfield, ME plat-map digitizer.

Stages (each module is also runnable standalone):
  0 download     fetch the 35 2025 tax-map PDFs (Playwright past Cloudflare) +
                 extract the Census cousub (56870) boundary
  1 render       rasterize each sheet @400dpi; detect the neatline
  2 calibrate    consensus neatline across the shared plot template
  3 vectorize    watershed parcel polygonization (faint-line binarize + gap bridge)
  4 labels       OCR lot id / acreage; attach to polygons (best-effort)
  5 georeference assemble the 3x7 rural grid -> fit to cousub bbox -> WGS84 GeoJSONL
  6 clip         clip the fabric to the cousub boundary (town-bounded deliverable)
  7 validate     coverage / containment / overlaps / area reconciliation (geodesic)
  8 build_app    thinned parcels_view.geojsonl + Leaflet viewer.html

Usage:  python3 run_all.py [stage ...]      (default: all except download)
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
    print("\nPipeline complete. Outputs in output/parsonsfield/ ; QA in qa/parsonsfield/")
