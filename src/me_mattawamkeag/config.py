"""Configuration for the Town of Mattawamkeag, Maine (Penobscot County) tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

WEBSITE_URL = "http://hamlinassociatesinc.com/Mattawamkeag/"
SOURCE_URL = "http://hamlinassociatesinc.com/Mattawamkeag/ListFilesvb.aspx"
MAPS_BASE_URL = "http://hamlinassociatesinc.com/Mattawamkeag/Maps/"
COMMITMENT_URL = "http://hamlinassociatesinc.com/Mattawamkeag/Docs/ValuationBook.PDF"

TOWN_NAME = "Mattawamkeag"
TOWN_ZIP = "04459"
STATE_ABBR = "ME"
COUNTY_GEOID = "23019"
COSUBFP = "44270"
COUSUB_FULL = "2301944270"
TAX_YEAR = 2026
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "mattawamkeag")
RAW_DIR = os.path.join(DATA_DIR, "raw")
RAW_MAPS_DIR = os.path.join(RAW_DIR, "maps")
IMG_DIR = os.path.join(DATA_DIR, "images")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "mattawamkeag")
QA_DIR = os.path.join(REPO_ROOT, "qa", "mattawamkeag")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

COMMITMENT_PDF = os.path.join(RAW_DIR, "ValuationBook.PDF")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "mattawamkeag_boundary.geojson")
EDGES_GEO = os.path.join(REF_DIR, "mattawamkeag_edges.geojson")

# 27 tax map sheets from John E. O'Donnell & Associates (1981 base, updated 2026):
# Maps 1-17 = Urban U-1..U-17 (1" = 100', 3.00 px/ft at 300 DPI)
# Maps 18-27 = Rural R-1..R-10 (1" = 500', 0.60 px/ft at 300 DPI)
SHEETS: dict[str, dict] = {}
for _i in range(1, 18):
    SHEETS[str(_i)] = {
        "page": _i,
        "code": f"U-{_i}",
        "kind": "urban",
        "nominal_scale_ft_per_in": 100.0,
        "url": f"{MAPS_BASE_URL}MAP%20{_i}.pdf",
    }
for _i in range(18, 28):
    SHEETS[str(_i)] = {
        "page": _i,
        "code": f"R-{_i - 17}",
        "kind": "rural",
        "nominal_scale_ft_per_in": 500.0,
        "url": f"{MAPS_BASE_URL}MAP%20{_i}.pdf",
    }

INDEX_IMAGE = os.path.join(IMG_DIR, "index.png")
URBAN_SHEETS = [str(i) for i in range(1, 18)]
RURAL_SHEETS = [str(i) for i in range(18, 28)]
ALL_SHEETS = URBAN_SHEETS + RURAL_SHEETS

INK_THRESH = 165
NATIVE_DPI = 300.0
MIN_PARCEL_FT2_RURAL = 2000.0   # ~0.046 ac
MIN_PARCEL_FT2_URBAN = 600.0    # ~0.014 ac
CONTAINER_MIN_ENCLOSED = 3

OCR_URL = os.environ.get("OCR_URL", "http://localhost:8000/v1/chat/completions")
OCR_MODEL = os.environ.get("OCR_MODEL", "glm-ocr")
OCR_MAX_WORKERS = 4

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.mattawamkeag_me"


def ensure_dirs():
    for d in (RAW_DIR, RAW_MAPS_DIR, IMG_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, QA_DIR, BY_SHEET_DIR):
        os.makedirs(d, exist_ok=True)


def raw_pdf_path(sheet: str) -> str:
    if sheet.lower() == "index":
        return os.path.join(RAW_MAPS_DIR, "INDEX.pdf")
    return os.path.join(RAW_MAPS_DIR, f"MAP_{sheet}.pdf")


def image_path(sheet: str) -> str:
    if sheet.lower() == "index":
        return os.path.join(IMG_DIR, "index.png")
    return os.path.join(IMG_DIR, f"map_{sheet}.png")
