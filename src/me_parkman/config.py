"""Configuration for the Town of Parkman, Maine (Piscataquis County) tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "http://hamlinassociatesinc.com/Parkman/ListFilesvb.aspx"
MAPS_BASE_URL = "http://hamlinassociatesinc.com/Parkman/Maps/"
COMMITMENT_URL = "http://hamlinassociatesinc.com/Parkman/Docs/ValuationBook.PDF"

TOWN_NAME = "Parkman"
TOWN_ZIP = "04443"
STATE_ABBR = "ME"
COUNTY_GEOID = "23021"
COSUBFP = "56765"
COUSUB_FULL = "2302156765"
TAX_YEAR = 2026
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "parkman")
RAW_DIR = os.path.join(DATA_DIR, "raw")
IMG_DIR = os.path.join(DATA_DIR, "images")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "parkman")
QA_DIR = os.path.join(REPO_ROOT, "qa", "parkman")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

COMMITMENT_PDF = os.path.join(RAW_DIR, "ValuationBook.PDF")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "parkman_boundary.geojson")
EDGES_GEO = os.path.join(REF_DIR, "parkman_edges.geojson")
NEIGHBORS_GEO = os.path.join(REF_DIR, "neighbors.geojson")

# 16 map sheets + Index (SLF, Inc., Skowhegan, Maine, 1979 base, PDFs uploaded 2026-07-29)
# ALL 16 maps are rural 1"=400' (300 dpi -> 0.7500 px/ft), forming a complete 4x4 grid.
SHEETS = {
    str(i): {
        "page": 1,
        "pdf": f"MAP_{i}.pdf",
        "url": f"{MAPS_BASE_URL}MAP%20{i}.pdf",
        "image": f"map_{i}.png",
        "kind": "rural",
        "nominal_scale_ft_per_in": 400.0,
    }
    for i in range(1, 17)
}
INDEX_IMAGE = os.path.join(IMG_DIR, "index.png")
RURAL_SHEETS = [str(i) for i in range(1, 17)]
VILLAGE_SHEETS: list[str] = []
ALL_SHEETS = RURAL_SHEETS

# 4x4 grid layout from index.png
# row 0=South (bordering Cambridge/Dexter), row 3=North (bordering Abbot/Guilford)
# col 0=West (bordering Wellington/Kingsbury), col 3=East (bordering Sangerville/Dexter)
GRID_POS = {
    "1":  (0, 0), "2":  (0, 1), "3":  (0, 2), "4":  (0, 3),
    "5":  (1, 0), "6":  (1, 1), "7":  (1, 2), "8":  (1, 3),
    "9":  (2, 0), "10": (2, 1), "11": (2, 2), "12": (2, 3),
    "13": (3, 0), "14": (3, 1), "15": (3, 2), "16": (3, 3),
}

INK_THRESH = 165
MIN_PARCEL_FT2_RURAL = 2200.0    # ~0.050 ac (captures small Harlow Pond shorefront lots)
MIN_PARCEL_FT2_VILLAGE = 800.0
CONTAINER_MIN_ENCLOSED = 4

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.parkman_me"


def raw_image_path(sheet: str) -> str:
    return os.path.join(IMG_DIR, SHEETS[sheet]["image"])


def ensure_dirs():
    for d in (RAW_DIR, IMG_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
