"""Configuration for the Town of Chester, Maine (Penobscot County) tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "http://hamlinassociatesinc.com/Chester/ListFilesvb.aspx"
MAPS_BASE_URL = "http://hamlinassociatesinc.com/Chester/Maps/"
COMMITMENT_URL = "http://hamlinassociatesinc.com/Chester/Docs/ValuationBook.PDF"

TOWN_NAME = "Chester"
TOWN_ZIP = "04457"
STATE_ABBR = "ME"
COUNTY_GEOID = "23019"
COSUBFP = "12525"
COUSUB_FULL = "2301912525"
TAX_YEAR = 2026
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "chester")
RAW_DIR = os.path.join(DATA_DIR, "raw")
RAW_MAPS_DIR = os.path.join(RAW_DIR, "maps")
IMG_DIR = os.path.join(DATA_DIR, "images")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "chester")
QA_DIR = os.path.join(REPO_ROOT, "qa", "chester")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

COMMITMENT_PDF = os.path.join(RAW_DIR, "ValuationBook.PDF")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "chester_boundary.geojson")
EDGES_GEO = os.path.join(REF_DIR, "chester_edges.geojson")
WATER_GEO = os.path.join(REF_DIR, "chester_water.geojson")

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.chester_me"

ALL_SHEETS = [str(i) for i in range(1, 17)]
NATIVE_DPI = 300.0  # 10800 px / 36 in = 300 dpi

OCR_URL = "http://localhost:8000/v1/chat/completions"
OCR_MODEL = "glm-ocr"
OCR_MAX_WORKERS = 4


def ensure_dirs():
    for d in [RAW_DIR, RAW_MAPS_DIR, IMG_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, QA_DIR, BY_SHEET_DIR]:
        os.makedirs(d, exist_ok=True)


def raw_pdf_path(sheet: str) -> str:
    if sheet.lower() == "index":
        return os.path.join(RAW_MAPS_DIR, "INDEX.pdf")
    return os.path.join(RAW_MAPS_DIR, f"MAP_{sheet}.pdf")


def image_path(sheet: str) -> str:
    if sheet.lower() == "index":
        return os.path.join(IMG_DIR, "index.png")
    return os.path.join(IMG_DIR, f"map_{sheet}.png")
