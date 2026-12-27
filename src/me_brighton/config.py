"""Configuration for Brighton Plantation, Maine (Somerset County) tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "http://hamlinassociatesinc.com/Brighton/ListFilesvb.aspx"
MAPS_BASE_URL = "http://hamlinassociatesinc.com/Brighton/Maps/"
COMMITMENT_URL = "http://hamlinassociatesinc.com/Brighton/Docs/ValuationBook.PDF"

TOWN_NAME = "Brighton Plantation"
TOWN_SHORT = "Brighton"
TOWN_ZIP = "04912"
STATE_ABBR = "ME"
COUNTY_GEOID = "23025"
COSUBFP = "07380"
COUSUB_FULL = "2302507380"
TAX_YEAR = 2026
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "brighton")
RAW_DIR = os.path.join(DATA_DIR, "raw")
IMG_DIR = os.path.join(DATA_DIR, "images")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "brighton")
QA_DIR = os.path.join(REPO_ROOT, "qa", "brighton")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

COMMITMENT_PDF = os.path.join(RAW_DIR, "ValuationBook.PDF")
TAX_ROLL_TXT = os.path.join(WORK_DIR, "valuation_book.txt")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "brighton_boundary.geojson")
TIGER_EDGES_GEO = os.path.join(REF_DIR, "tiger_edges.geojson")
NEIGHBORS_GEO = os.path.join(REF_DIR, "neighbors.geojson")
OVERTURE_WATER_GEO = os.path.join(REF_DIR, "overture_water.geojson")

# 4 native 300 dpi 1-bit CCITT tax map PDFs (uploaded 2026-07-30 by Hamlin Associates)
# All ~10800 x 7219-7253 px (36" x 24" D-size)
SHEETS = {
    "1": {
        "page": 1,
        "pdf": "MAP_1.pdf",
        "url": f"{MAPS_BASE_URL}MAP%201.pdf",
        "native_image": "native_1-000.png",
        "kind": "town_index",
        "nominal_scale_ft_per_in": 2540.0,
        "dpi": 300.0,
    },
    "2": {
        "page": 1,
        "pdf": "MAP_2.pdf",
        "url": f"{MAPS_BASE_URL}MAP%202.pdf",
        "native_image": "native_2-000.png",
        "kind": "detail",
        "nominal_scale_ft_per_in": 660.0,
        "dpi": 300.0,
    },
    "3": {
        "page": 1,
        "pdf": "MAP_3.pdf",
        "url": f"{MAPS_BASE_URL}MAP%203.pdf",
        "native_image": "native_3-000.png",
        "kind": "detail",
        "nominal_scale_ft_per_in": 660.0,
        "dpi": 300.0,
    },
    "4": {
        "page": 1,
        "pdf": "MAP_4.pdf",
        "url": f"{MAPS_BASE_URL}MAP%204.pdf",
        "native_image": "native_4-000.png",
        "kind": "detail",
        "nominal_scale_ft_per_in": 660.0,
        "dpi": 300.0,
    },
}

ALL_SHEETS = ["1", "2", "3", "4"]
DETAIL_SHEETS = ["2", "3", "4"]

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.brighton_me"


def native_image_path(sheet: str) -> str:
    return os.path.join(IMG_DIR, SHEETS[sheet]["native_image"])


def ensure_dirs():
    for d in (RAW_DIR, IMG_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
