"""Configuration for the Town of New Portland, Maine (Somerset County) raster tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://newportlandmaine.org/town-services/assessing/"
MAPS_URL = "https://newportlandmaine.org/wp-content/uploads/2025/07/Updated-maps_06022025095453-1.pdf"
COMMITMENT_URL = "https://newportlandmaine.org/wp-content/uploads/2026/08/2026-Real-Estate-Commitment-Book.pdf"

TOWN_NAME = "New Portland"
TOWN_ZIP = "04961"
STATE_ABBR = "ME"
COUNTY_NAME = "Somerset"
COUNTY_GEOID = "23025"
COSUBFP = "49205"
COUSUB_FULL = "2302549205"
TAX_YEAR = 2026
MAP_DATE = "2025-04-01"
MIL_RATE = 12.600

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "newportland")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
SHEETS_DIR = os.path.join(DATA_DIR, "sheets")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "newportland")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
QA_DIR = os.path.join(REPO_ROOT, "qa", "newportland")

MAPS_PDF = os.path.join(RAW_DIR, "Updated-maps_06022025095453-1.pdf")
COMMITMENT_PDF = os.path.join(RAW_DIR, "2026-Real-Estate-Commitment-Book.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "newportland_boundary.geojson")
ROADS_GEO = os.path.join(REF_DIR, "tiger_roads.geojson")
WATER_GEO = os.path.join(REF_DIR, "tiger_water.geojson")
STREAMS_GEO = os.path.join(REF_DIR, "tiger_streams.geojson")
INDEX_PNG = os.path.join(SHEETS_DIR, "index.png")
GEOREF_JSON = os.path.join(WORK_DIR, "sheet_georef.json")
META_JSON = os.path.join(WORK_DIR, "sheet_meta.json")

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.newportland_me"

# 24 tax map sheets (page 1 = Index, pages 2..25 = Maps 1..24)
# Maps 1-3 village insets (1"=100' original, ~0.325 m/px at 200-DPI 11x17 scan)
# Maps 4-24 rural (1"=400' original, ~1.300 m/px at 200-DPI 11x17 scan)
INSET_MAPS = ["1", "2", "3"]
RURAL_MAPS = [str(i) for i in range(4, 25)]
ALL_MAPS = [str(i) for i in range(1, 25)]

MAP_KIND = {
    "1": "village",   # North New Portland (inside M11/M12)
    "2": "village",   # East New Portland (inside M12/M19)
    "3": "village",   # West New Portland (inside M14/M16/M17)
    **{str(i): "rural" for i in range(4, 25)},
}

NOMINAL_SCALE_FT_PER_IN = {
    "1": 100.0,
    "2": 100.0,
    "3": 100.0,
    **{str(i): 400.0 for i in range(4, 25)},
}

# Native 1-bit upright sheets are 3400x2200 px (already compact & super sharp) -> WORK_DOWNSCALE = 1.0
WORK_DOWNSCALE = 1.0

# Local glm-ocr server (strictly capped <= 4 workers)
OCR_URL = "http://localhost:8000/v1/chat/completions"
OCR_MODEL = "glm-ocr"
OCR_WORKERS = 4


def sheet_pdf_page(map_id: str) -> int:
    """1-indexed PDF page number (page 1 = index, page 2 = Map 1, ..., page 25 = Map 24)."""
    return int(map_id) + 1


def sheet_full_path(map_id: str) -> str:
    return os.path.join(SHEETS_DIR, f"map_{int(map_id):02d}_full.png")


def sheet_work_path(map_id: str) -> str:
    return sheet_full_path(map_id)


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, SHEETS_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
