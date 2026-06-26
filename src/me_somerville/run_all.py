"""End-to-end pipeline orchestrator for the Somerville, ME plat-map digitizer.

Stages (each module is also runnable standalone):
  0 download   fetch the 2024 Property Map PDFs (Google Drive) + cousub (69645)
  1 extract    polygonize the boundary line network -> parcel faces (kept by lot
               label); town line; water. Also writes lot tokens for attributes.
  2 assemble   place sheets via the Index "Map N" label positions (no shared
               parcels to stitch) -> common feet frame; scale solved vs cousub
  3 georef     fit town line -> cousub, dedup inset<->main copies, -> WGS84 GeoJSONL
  4 validate   overlaps, containment, coverage (geodesic); no acreage to reconcile
  5 app        Leaflet viewer + thinned GeoJSON + boundary

Usage:  python3 run_all.py [stage ...]   (default: all except download)
"""
from __future__ import annotations
import subprocess, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = ["download", "extract", "assemble", "georeference", "validate", "build_app"]
DEFAULT = ["extract", "assemble", "georeference", "validate", "build_app"]

def run(mod):
    print(f"\n=== {mod} ===", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, f"{mod}.py")], check=True)

if __name__ == "__main__":
    sel = sys.argv[1:] or DEFAULT
    for s in sel:
        if s not in STAGES:
            print(f"unknown stage {s}; choices: {STAGES}"); sys.exit(1)
        run(s)
    print("\nPipeline complete. Outputs in output/somerville/ ; QA in qa/somerville/")
