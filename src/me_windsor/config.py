"""Central configuration for the Windsor, ME plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

DATA_DIR = os.path.join(REPO_ROOT, "data", "windsor")
PDF_DIR = os.path.join(DATA_DIR, "pdfs")
RASTER_DIR = os.path.join(DATA_DIR, "raster")
REF_DIR = os.path.join(DATA_DIR, "reference")
GEOREF_DIR = os.path.join(DATA_DIR, "georef")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "windsor")
QA_DIR = os.path.join(REPO_ROOT, "qa", "windsor")

for _d in (PDF_DIR, RASTER_DIR, REF_DIR, GEOREF_DIR, WORK_DIR, OUTPUT_DIR, QA_DIR):
    os.makedirs(_d, exist_ok=True)

PREFIX = "Windsor-2025-"
MAPS_SOURCE_URL = "https://windsor.maine.gov/town-of-windsor-tax-maps/"
MAPS_PDF_BASE = "https://windsor.maine.gov/wp-content/uploads/2026/01"
COMMITMENT_PDF = os.path.join(DATA_DIR, "2027-CommitmentBook.pdf")
COMMITMENT_URL = "https://windsor.maine.gov/wp-content/uploads/2026/09/2027-CommitmentBook.pdf"
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2027.json")
TAX_YEAR = 2026  # 2026-2027 Property Tax Commitment (dated 2026-09-18; FY27)

DB_TABLE = "acquire.windsor_me"

# Parcel sheets: rural (R) at 1in=500ft (measured /Measure dict; legend says 400ft),
# urban (U) at 1in=100ft.
RURAL_SHEETS = [f"R{n:02d}" for n in range(1, 13)]
URBAN_SHEETS = [f"U{n:02d}" for n in range(1, 6)]
PARCEL_SHEETS = RURAL_SHEETS + URBAN_SHEETS
OVERVIEW_SHEETS = ["Index", "Overall"]
ALL_SHEETS = OVERVIEW_SHEETS + PARCEL_SHEETS

SHEET_SCALE_FT_PER_IN = {
    **{s: 500.0 for s in RURAL_SHEETS},
    **{s: 100.0 for s in URBAN_SHEETS},
}

# Census reference
COUSUBFP = "86165"
STATEFP = "23"           # Maine
COUNTYFP = "011"         # Kennebec
GEOID = "2301186165"
TIGER_COUSUB = os.path.join(REF_DIR, "tl_2024_23_cousub.shp")
COUSUB_GEO = os.path.join(REF_DIR, "windsor_4326.geojson")
COUSUB_UTM = os.path.join(REF_DIR, "windsor_utm19n.geojson")
E911_ROADS = os.path.join(REF_DIR, "e911_roads.geojson")
E911_ADDRESSES = os.path.join(REF_DIR, "e911_addresses.geojson")
MAINE_LAKES = os.path.join(REF_DIR, "maine_lakes.geojson")

# CRS
CRS_GEO = "EPSG:4326"        # output GeoJSON / PostGIS
CRS_WORK = "EPSG:26919"      # NAD83 / UTM 19N (meters)
M_PER_FT = 0.3048

# Rendering
RENDER_DPI = 400             # raster DPI for vectorization (page is 30x24in)

# Text-layer font-size classification (PDF point sizes)
FONT_LOT_MIN = 13.5
FONT_ATTR_MAX = 13.0
FONT_ROAD_MAX = 9.0

# OCR endpoint
OCR_URL = "http://localhost:8000/v1/chat/completions"
OCR_MODEL = "glm-ocr"
OCR_MAX_WORKERS = 3          # hard cap: shared with sibling agents

# Outputs
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_RAW_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels_raw.geojsonl")


def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, f"{PREFIX}{sheet}.pdf")


def sheet_pdf_url(sheet: str) -> str:
    return f"{MAPS_PDF_BASE}/{PREFIX}{sheet}.pdf"
