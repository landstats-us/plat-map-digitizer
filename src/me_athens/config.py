"""Configuration for the Town of Athens, Maine (Somerset County) raster tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://www.athens.maine.gov/resources"
MAPS_URL = "https://www.athens.maine.gov/resources"
MAP_PDF_URL_TMPL = "https://www.athens.maine.gov/wp-content/uploads/2020/04/ATHENS-{n}.pdf"
INDEX_PDF_URL = "https://www.athens.maine.gov/wp-content/uploads/2020/04/Tax-Map-Index.pdf"
COMMITMENT_URL = "https://www.athens.maine.gov/wp-content/uploads/2026/11/2026RealEstateCommitmentBookbyMap.pdf"

TOWN_NAME = "Athens"
TOWN_ZIP = "04912"
STATE_ABBR = "ME"
COUNTY_NAME = "Somerset"
COUNTY_GEOID = "23025"
COSUBFP = "01885"
COUSUB_FULL = "2302501885"
TAX_YEAR = 2026
MIL_RATE = 19.000

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "athens")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
SHEETS_DIR = os.path.join(DATA_DIR, "sheets")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "athens")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
QA_DIR = os.path.join(REPO_ROOT, "qa", "athens")

INDEX_PDF = os.path.join(RAW_DIR, "Tax-Map-Index.pdf")
COMMITMENT_PDF = os.path.join(RAW_DIR, "2026RealEstateCommitmentBookbyMap.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "athens_boundary.geojson")
ROADS_GEO = os.path.join(REF_DIR, "tiger_roads.geojson")
WATER_GEO = os.path.join(REF_DIR, "tiger_water.geojson")
STREAMS_GEO = os.path.join(REF_DIR, "tiger_streams.geojson")
GEOREF_JSON = os.path.join(WORK_DIR, "sheet_georef.json")

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.athens_me"

# 17 individual PDFs: Maps 1-14 rural (1"=500'), Maps 15-17 insets (1"=200')
RURAL_MAPS = [str(i) for i in range(1, 15)]
INSET_MAPS = ["15", "16", "17"]
ALL_MAPS = [str(i) for i in range(1, 18)]

MAP_KIND = {
    **{str(i): "rural" for i in range(1, 15)},
    "15": "village",     # Athens Village
    "16": "village",     # West Athens
    "17": "shoreline",   # Wentworth Pond
}

NOMINAL_SCALE_FT_PER_IN = {
    **{str(i): 500.0 for i in range(1, 15)},
    "15": 200.0,
    "16": 200.0,
    "17": 200.0,
}

# Inset parent relationships: insets supersede matching cutouts on rural sheets
INSET_PARENT = {
    "15": ["2", "3", "7"],
    "16": ["6", "9"],
    "17": ["12"],
}

# Working raster scale factor vs native 300-DPI PDF image
WORK_DOWNSCALE = 0.5  # 150 DPI for vectorization (~4700-5200 x 3640 px)

# Local glm-ocr server (strictly capped <= 4 workers)
OCR_URL = "http://localhost:8000/v1/chat/completions"
OCR_MODEL = "glm-ocr"
OCR_WORKERS = 4


def map_pdf_path(map_id: str) -> str:
    return os.path.join(RAW_DIR, f"ATHENS-{int(map_id)}.pdf")


def map_pdf_url(map_id: str) -> str:
    return MAP_PDF_URL_TMPL.format(n=int(map_id))


def sheet_full_path(map_id: str) -> str:
    return os.path.join(SHEETS_DIR, f"map_{int(map_id):02d}_full.png")


def sheet_work_path(map_id: str) -> str:
    return os.path.join(SHEETS_DIR, f"map_{int(map_id):02d}_work.png")


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, SHEETS_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
