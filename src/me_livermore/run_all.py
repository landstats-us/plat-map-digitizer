"""End-to-end pipeline orchestrator for the Livermore, ME plat-map digitizer.

Stages (each module is also runnable standalone from this folder):
  0 download     fetch the 45 2025 tax-map PDFs + extract the Census cousub (40665)
                 + clip the county TIGER AREAWATER to the town
  1 render       render each parcel sheet to grayscale + detect the neatline frame
  2 calibrate    read the true plot scale from each sheet's /Measure dict (R=500,U=100)
  3 vectorize    lots-to-centreline watershed -> parcel polygons (roads/text rejected)
  4 labels       lot id / acreage from the vector text layer + Tesseract OCR
  5 assemble     place the 14 rural sheets: Index-prior layout + global pose fit
                 (rotation+translation maximising settled-lots-inside-cousub)
  5b place_urban place the 28 urban sheets by chamfer-matching to the rural line grid
  6 georeference Voronoi clip + gap-fill + urban overlay + planar partition -> GeoJSONL
  7 validate     area reconciliation, overlaps, containment, coverage (geodesic)
  8 build_app    Leaflet viewer + thinned GeoJSON + boundary

Usage:  python3 run_all.py [stage ...]   (default: all except download)

Note: placement is best-effort (no GCPs on these O'Donnell sheets). The fabric is a
seamless raster tiling -> 0 overlaps, ~100% land coverage, edge lots on the town line,
adjacent parcels share edges. Absolute registration is approximate; areas are geodesic.
"""
from __future__ import annotations
import subprocess, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))

STAGES = ["download", "render", "calibrate", "vectorize", "labels",
          "assemble", "place_urban", "georeference", "validate", "build_app"]
DEFAULT = ["render", "calibrate", "vectorize", "labels",
           "assemble", "place_urban", "georeference", "validate", "build_app"]


def run(mod):
    print(f"\n=== {mod} ===", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, f"{mod}.py")], check=True)


if __name__ == "__main__":
    sel = sys.argv[1:] or DEFAULT
    for s in sel:
        if s not in STAGES:
            print(f"unknown stage {s}; choices: {STAGES}"); sys.exit(1)
        run(s)
    print("\nPipeline complete. Outputs in output/livermore/ ; QA in qa/livermore/")
