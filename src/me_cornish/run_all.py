"""End-to-end pipeline orchestrator for the Cornish, ME plat-map digitizer.

Stages (each module is also runnable standalone from this folder):
  0 download     fetch the 18 2024 tax-map PDFs + extract the Census cousub (14485)
  1 render       render each parcel sheet to grayscale + detect the neatline frame
  2 calibrate    read the true plot scale from each sheet's /Measure dict
  3 vectorize    road-sealing watershed -> parcel polygons (frame-pixel coords)
  4 labels       lot id / acreage from the vector text layer + Tesseract OCR,
                 attached into each sheet's polys.json by point-in-polygon
  5 assemble     fit the Overall silhouette -> cousub; place each detail sheet at its
                 TRUE plot scale by chamfer-matching its roads to the Overall, seeded
                 by the sheet's Index-label position (2-column layout prior)
  6 georeference apply the placement, planar-partition overlaps, -> WGS84 GeoJSONL
  7 clip         clip the fabric to the cousub + snap bordering parcels to the line
  8 validate     area reconciliation, overlaps, containment, coverage (geodesic)
  9 build_app    Leaflet viewer + thinned GeoJSON + boundary

Usage:  python3 run_all.py [stage ...]   (default: all except download)

Note: the default chamfer placement keeps parcel positions + areas FAITHFUL (honest
gaps where sparsely-drawn open-boundary lots can't be vectorized). A grid-tiling
alternative (sheet_layout.py + an anisotropic bbox fit, the Parsonsfield method) can
push the coverage NUMBER higher but stretches sheets to fill cells and fabricates the
uncaptured centre, so it is not the default. See the README "limitations".
"""
from __future__ import annotations
import subprocess, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))

STAGES = ["download", "render", "calibrate", "vectorize", "labels",
          "assemble", "georeference", "clip", "validate", "build_app"]
DEFAULT = ["render", "calibrate", "vectorize", "labels",
           "assemble", "georeference", "clip", "validate", "build_app"]


def run(mod):
    print(f"\n=== {mod} ===", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, f"{mod}.py")], check=True)


if __name__ == "__main__":
    sel = sys.argv[1:] or DEFAULT
    for s in sel:
        if s not in STAGES:
            print(f"unknown stage {s}; choices: {STAGES}"); sys.exit(1)
        run(s)
    print("\nPipeline complete. Outputs in output/cornish/ ; QA in qa/cornish/")
