"""Central configuration for the Windsor, ME plat-map digitizer."""
from __future__ import annotations
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_DIR = os.path.join(ROOT, "data", "pdfs")
RASTER_DIR = os.path.join(ROOT, "data", "raster")
REF_DIR = os.path.join(ROOT, "data", "reference")
GEOREF_DIR = os.path.join(ROOT, "data", "georef")
OUTPUT_DIR = os.path.join(ROOT, "output")
QA_DIR = os.path.join(ROOT, "qa")
WORK_DIR = os.path.join(ROOT, "data", "work")
for _d in (RASTER_DIR, GEOREF_DIR, OUTPUT_DIR, QA_DIR, WORK_DIR):
    os.makedirs(_d, exist_ok=True)

PREFIX = "Windsor-2025-"

# Parcel sheets: rural (R) at 1in=400ft, urban (U) at 1in=100ft.
RURAL_SHEETS = [f"R{n:02d}" for n in range(1, 13)]
URBAN_SHEETS = [f"U{n:02d}" for n in range(1, 6)]
PARCEL_SHEETS = RURAL_SHEETS + URBAN_SHEETS
OVERVIEW_SHEETS = ["Index", "Overall"]
ALL_SHEETS = OVERVIEW_SHEETS + PARCEL_SHEETS

# scale: feet of ground per inch of paper.
# NOTE: the printed legend says rural=1in:400ft, but the authoritative embedded
# PDF /Measure dict says 1in:500ft (cross-validated by area reconciliation).
# These are defaults; calibrate.py overrides each frame.json from the Measure dict.
SHEET_SCALE_FT_PER_IN = {**{s: 500.0 for s in RURAL_SHEETS},
                         **{s: 100.0 for s in URBAN_SHEETS}}

# Census reference
COUSUBFP = "86165"
STATEFP = "23"           # Maine
COUNTYFP = "011"         # Kennebec
GEOID = "2301186165"
TIGER_COUSUB = os.path.join(REF_DIR, "tl_2024_23_cousub.shp")

# CRS
CRS_GEO = "EPSG:4326"        # output GeoJSON
CRS_WORK = "EPSG:26919"      # UTM 19N (meters) — for area/overlap/length math
M_PER_FT = 0.3048

# Rendering
RENDER_DPI = 400             # raster DPI for vectorization (page is 30x24in)

# Text-layer font-size classification (PDF point sizes, observed on sheets)
FONT_LOT_MIN = 13.5          # lot numbers are the largest labels (~15pt)
FONT_ATTR_MAX = 13.0         # acreage / owner labels (~10-12pt)
FONT_ROAD_MAX = 9.0          # road & small annotations (~8pt)

def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, f"{PREFIX}{sheet}.pdf")
