"""End-to-end pipeline orchestrator for the Somerville, ME plat-map digitizer.

Stages (each module is also runnable standalone):
  0 download       fetch the 2024 Property Map PDFs (Google Drive) + cousub (69645)
  1 parse_tax_roll parse & reconcile 2026-2027 RE Tax Commitment Book PDF
  2 extract        OCG-isolated vector extraction into exact GeoPDF EPSG:26919 UTM 19N
  3 build_fabric   per-sheet dash bridging + townline gap closure + global planar
                   polygonization + tax-roll join -> WGS84 GeoJSONL
  4 validate       topology/overlap/geodesic checks + PathPatch QA PNG + JSON report
  5 load_db        load acquire.somerville_me (integer PK, valid MultiPolygon 4326)

Usage:  python3 run_all.py [stage ...]   (default: parse_tax_roll..load_db)
"""
from __future__ import annotations
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = ["download", "parse_tax_roll", "extract", "build_fabric", "validate", "load_db"]
DEFAULT = ["parse_tax_roll", "extract", "build_fabric", "validate", "load_db"]


def run(mod: str):
    print(f"\n=== {mod} ===", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, f"{mod}.py")], check=True)


if __name__ == "__main__":
    sel = sys.argv[1:] or DEFAULT
    for s in sel:
        if s not in STAGES:
            print(f"unknown stage {s}; choices: {STAGES}")
            sys.exit(1)
        run(s)
    print("\nPipeline complete. Outputs in output/somerville/ ; QA in qa/somerville/")
