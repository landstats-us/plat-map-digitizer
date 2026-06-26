"""End-to-end pipeline orchestrator for the Windsor, ME plat-map digitizer.

Stages (each is also runnable standalone):
  0 download    fetch the 2026 tax-map PDFs + the Census cousub boundary
  1 render      PDFs -> hi-res binary rasters + neatline detection
  2 calibrate   read authoritative plot scale from each PDF's /Measure dict
  3 vectorize   raster linework -> parcel polygons (region polygonization)
  4 labels+ocr  harvest lot id / acreage / owner from vector text + OCR
  5 attributes  assign labels to polygons (point-in-polygon)
  6 georef      global Overall->cousub fit + grid placement -> world GeoJSON
  7 validate    area reconciliation, overlaps, containment, coverage
  8 app         build the Leaflet viewer + thinned GeoJSON

Usage:  python3 run_all.py [stage ...]   (default: all except download)
"""
from __future__ import annotations
import subprocess, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))


def run(mod, *args):
    print(f"\n=== {mod} {' '.join(args)} ===", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, f"{mod}.py"), *args], check=True)


STAGES = {
    "render": lambda: run("render", "--dpi=400", *ALL),
    "calibrate": lambda: run("calibrate"),
    "vectorize": lambda: run("vectorize"),
    "labels": lambda: (run("extract_labels"), run("ocr")),
    "attributes": lambda: run("attributes"),
    "georef": lambda: run("georeference"),
    "clip": lambda: run("clip"),
    "validate": lambda: run("validate"),
    "app": lambda: run("build_app"),
}
ALL = ["Index", "Overall", "R01", "R02", "R03", "R04", "R05", "R06", "R07", "R08",
       "R09", "R10", "R11", "R12", "U01", "U02", "U03", "U04", "U05"]
ORDER = ["render", "calibrate", "vectorize", "labels", "attributes", "georef", "clip", "validate", "app"]

if __name__ == "__main__":
    sel = sys.argv[1:] or ORDER
    for s in sel:
        if s not in STAGES:
            print(f"unknown stage {s}; choices: {ORDER}"); sys.exit(1)
        STAGES[s]()
    print("\nPipeline complete. Outputs in output/ ; QA in qa/")
