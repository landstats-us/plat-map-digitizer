"""Configuration for the Town of Cornville, Maine (Somerset County) tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

WEBSITE_URL = "https://www.townofcornville.com"
ASSESSING_URL = "http://hamlinassociatesinc.com/Cornville/"
SOURCE_URL = "http://hamlinassociatesinc.com/Cornville/ListFilesvb.aspx"
MAPS_BASE_URL = "http://hamlinassociatesinc.com/Cornville/Maps/"
COMMITMENT_URL = "http://hamlinassociatesinc.com/Cornville/Docs/ValuationBook.PDF"

TOWN_NAME = "Cornville"
TOWN_ZIP = "04976"
STATE_ABBR = "ME"
COUNTY_GEOID = "23025"
COSUBFP = "14555"
COUSUB_FULL = "2302514555"
TAX_YEAR = 2026
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "cornville")
RAW_DIR = os.path.join(DATA_DIR, "raw")
IMG_DIR = os.path.join(DATA_DIR, "images")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "cornville")
QA_DIR = os.path.join(REPO_ROOT, "qa", "cornville")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

COMMITMENT_PDF = os.path.join(RAW_DIR, "ValuationBook.PDF")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "cornville_boundary.geojson")
EDGES_GEO = os.path.join(REF_DIR, "cornville_edges.geojson")
NEIGHBORS_GEO = os.path.join(REF_DIR, "neighbors.geojson")

# 12 non-overlapping map sheets + INDEX (L. Amazeen 1999 base, scanned July 2026, 300 DPI 1-bit CCITT)
# All sheets 1-12: 1" = 500' (300 dpi -> 0.600 px/ft -> 1.6667 ft/px -> 0.5080 m/px)
# 3 cols x 4 rows:
#   East col  (S->N): 1, 2, 3, 4
#   Mid col   (S->N): 5, 6, 7, 8
#   West col  (S->N): 9, 10, 11, 12
SHEETS = {
    str(i): {
        "page": 1,
        "pdf": f"MAP_{i}.pdf",
        "url": f"{MAPS_BASE_URL}MAP%20{i}.pdf",
        "image": f"map_{i}.png",
        "kind": "rural",
        "nominal_scale_ft_per_in": 500.0,
    }
    for i in range(1, 13)
}
INDEX_IMAGE = os.path.join(IMG_DIR, "index.png")
ALL_SHEETS = [str(i) for i in range(1, 13)]

GRID_POS = {
    "9": (0, 0), "5": (0, 1), "1": (0, 2),
    "10": (1, 0), "6": (1, 1), "2": (1, 2),
    "11": (2, 0), "7": (2, 1), "3": (2, 2),
    "12": (3, 0), "8": (3, 1), "4": (3, 2),
}

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.cornville_me"


def image_path(sheet: str) -> str:
    if sheet == "index":
        return INDEX_IMAGE
    return os.path.join(IMG_DIR, SHEETS[sheet]["image"])


def ensure_dirs():
    for d in (RAW_DIR, IMG_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
