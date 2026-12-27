"""Configuration for the Town of Burnham, Maine (Waldo County) raster tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://burnham-maine.us/resources"
MAPS_URL = "https://img1.wsimg.com/blobby/go/a5fbdd84-2eca-4232-90f1-4d64925d1775/downloads/TAX%20MAPS.pdf?ver=1662654232637"
COMMITMENT_URL = "https://img1.wsimg.com/blobby/go/a5fbdd84-2eca-4232-90f1-4d64925d1775/downloads/458ce555-7fc9-4fb6-93ee-09ba240cc9d5/2026%20RE%20COM.%20BK..pdf?ver=1787321547696"

TOWN_NAME = "Burnham"
TOWN_ZIP = "04922"
STATE_ABBR = "ME"
COUNTY_GEOID = "23027"
COSUBFP = "09270"
COUSUB_FULL = "2302709270"
TAX_YEAR = 2026
MIL_RATE = 20.050

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "burnham")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
SHEETS_DIR = os.path.join(DATA_DIR, "sheets")
RECT_DIR = os.path.join(DATA_DIR, "rectified")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "burnham")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
QA_DIR = os.path.join(REPO_ROOT, "qa", "burnham")

MAPS_PDF = os.path.join(RAW_DIR, "TAX_MAPS.pdf")
COMMITMENT_PDF = os.path.join(RAW_DIR, "2026_RE_COM_BK.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "burnham_boundary.geojson")
ROADS_GEO = os.path.join(REF_DIR, "tiger_roads.geojson")
WATER_GEO = os.path.join(REF_DIR, "tiger_water.geojson")
GEOREF_JSON = os.path.join(WORK_DIR, "sheet_georef.json")

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.burnham_me"

# 22-page TAX_MAPS.pdf: page 1 = Index Plan, pages 2..22 = Maps 1..21
RURAL_MAPS = [str(i) for i in range(1, 14)]       # Maps 1..13 (pages 2..14), 1"=500'
VILLAGE_MAPS = ["14", "15"]                        # Maps 14..15 (pages 15..16), village insets
SHORELINE_MAPS = [str(i) for i in range(16, 22)]  # Maps 16..21 (pages 17..22), Lake Winnecook insets
ALL_MAPS = [str(i) for i in range(1, 22)]

MAP_PDF_PAGE = {str(i): i + 1 for i in range(1, 22)}  # 1-indexed PDF page

# Approximate scale metadata (verified by georeferencing)
MAP_KIND = {
    **{str(i): "rural" for i in range(1, 14)},
    "14": "village",
    "15": "village",
    **{str(i): "shoreline" for i in range(16, 22)},
}

# Inset parent relationships: shoreline/village insets supersede the matching cutout on rural maps
INSET_PARENT = {
    "14": ["4", "5", "8"],
    "15": ["5", "8"],
    "16": ["7"],
    "17": ["7"],
    "18": ["3"],
    "19": ["3"],
    "20": ["3"],
    "21": ["3"],
}

# Local glm-ocr server (strictly capped <= 4 workers)
OCR_URL = "http://localhost:8000/v1/chat/completions"
OCR_MODEL = "glm-ocr"
OCR_WORKERS = 4


def sheet_raw_path(map_id: str) -> str:
    p = MAP_PDF_PAGE[str(map_id)]
    return os.path.join(SHEETS_DIR, f"page_{p:02d}.png")


def sheet_rect_path(map_id: str) -> str:
    return os.path.join(RECT_DIR, f"map_{int(map_id):02d}.png")


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, SHEETS_DIR, RECT_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
