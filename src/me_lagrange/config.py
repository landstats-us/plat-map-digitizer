"""Configuration for the Town of Lagrange, Maine plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://lagrangeme.com/tax-info/"
MAPS_BASE_URL = "https://lagrangeme.com/wp-content/uploads/2023/05"
COMMITMENT_PDF_NAME = "2026-tax_commitment.pdf"
COMMITMENT_URL = "https://lagrangeme.com/download/86/2026/971/2026-tax_commitment.pdf"

TOWN_NAME = "Lagrange"
STATE_ABBR = "ME"
COUNTY_GEOID = "23019"
COSUBFP = "2301937760"
M_PER_FT = 0.3048006096012192  # US survey foot

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "lagrange")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "lagrange")
QA_DIR = os.path.join(REPO_ROOT, "qa", "lagrange")

COUSUB_GEO = os.path.join(REF_DIR, "lagrange_boundary.geojson")
ROADS_GEO = os.path.join(REF_DIR, "lagrange_roads.geojson")
RAILS_GEO = os.path.join(REF_DIR, "lagrange_rails.geojson")
WATER_GEO = os.path.join(REF_DIR, "lagrange_water.geojson")
COMMITMENT_PDF = os.path.join(RAW_DIR, COMMITMENT_PDF_NAME)

# 7 raster TaxMap PDFs (1"=660', ~400 DPI 1-bit bilevel PNG embedded inside each PDF)
ALL_SHEETS = ["1", "2", "3", "4", "5", "6", "7"]
SHEETS = {
    str(i): {
        "page": 1,
        "pdf": f"TaxMap{i}.pdf",
        "image": f"raw_map{i}.png",
        "url": f"{MAPS_BASE_URL}/TaxMap{i}.pdf",
    }
    for i in range(1, 8)
}

# Nominal physical scale: 1" = 660' at 400 DPI -> 400 / 660 = 0.60606 px/ft
NOMINAL_DPI = 400.0
SCALE_FT_PER_IN = 660.0
NOMINAL_PX_PER_FT = NOMINAL_DPI / SCALE_FT_PER_IN  # 0.6060606...
NOMINAL_FT_PER_PX = SCALE_FT_PER_IN / NOMINAL_DPI  # 1.65 ft/px

# Vectorization thresholds
MIN_PARCEL_FT2 = 2000.0       # ~0.046 ac
ROAD_SLIVER_HALFWIDTH_FT = 22.0
ROAD_NARROW_HALFWIDTH_FT = 45.0
ROAD_NARROW_COMPACT = 0.16
CONTAINER_MIN_ENCLOSED = 4

# Output
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.lagrange_me"


def raw_pdf_path(sheet: str) -> str:
    return os.path.join(RAW_DIR, SHEETS[sheet]["pdf"])


def raw_image_path(sheet: str) -> str:
    return os.path.join(WORK_DIR, SHEETS[sheet]["image"])


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
