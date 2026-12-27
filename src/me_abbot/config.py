"""Configuration for the Town of Abbot, Maine (Piscataquis County) tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "http://hamlinassociatesinc.com/Abbot/ListFilesvb.aspx"
MAPS_BASE_URL = "http://hamlinassociatesinc.com/Abbot/Maps/"
COMMITMENT_URL = "http://hamlinassociatesinc.com/Abbot/Docs/ValuationBook.PDF"

TOWN_NAME = "Abbot"
TOWN_ZIP = "04406"
STATE_ABBR = "ME"
COUNTY_GEOID = "23021"
COSUBFP = "00100"
COUSUB_FULL = "2302100100"
TAX_YEAR = 2026
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "abbot")
RAW_DIR = os.path.join(DATA_DIR, "raw")
RAW_MAPS_DIR = os.path.join(RAW_DIR, "maps")
RAW_ROLL_DIR = os.path.join(RAW_DIR, "roll")
IMG_DIR = os.path.join(DATA_DIR, "images")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "abbot")
QA_DIR = os.path.join(REPO_ROOT, "qa", "abbot")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

COMMITMENT_PDF = os.path.join(RAW_ROLL_DIR, "ValuationBook.PDF")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "abbot_boundary.geojson")
EDGES_GEO = os.path.join(REF_DIR, "abbot_edges.geojson")
NEIGHBORS_GEO = os.path.join(REF_DIR, "neighbors.geojson")

# 18 map sheets + Index (James W. Sewall Company, 1973 base, PDFs uploaded 2026-07-29)
# Maps 1-9: rural 1"=500' (300 dpi -> 0.600 px/ft), 3 rows x 3 cols
# Maps 10-18: detail/village/pond blow-ups 1"=100' (300 dpi -> 3.000 px/ft)
#   10-11: village (Route 15/16 / Kingsbury Stream / Piscataquis River)
#   12-17: Piper Pond shoreline blow-ups
#   18: NW corner (Blanchard Rd)
SHEETS = {
    **{
        str(i): {
            "page": 1,
            "pdf": f"MAP_{i}.pdf",
            "url": f"{MAPS_BASE_URL}MAP%20{i}.pdf",
            "image": f"map_{i}.png",
            "kind": "rural",
            "nominal_scale_ft_per_in": 500.0,
        }
        for i in range(1, 10)
    },
    **{
        str(i): {
            "page": 1,
            "pdf": f"MAP_{i}.pdf",
            "url": f"{MAPS_BASE_URL}MAP%20{i}.pdf",
            "image": f"map_{i}.png",
            "kind": "village",
            "nominal_scale_ft_per_in": 100.0,
        }
        for i in range(10, 19)
    },
}
INDEX_IMAGE = os.path.join(IMG_DIR, "index.png")
RURAL_SHEETS = [str(i) for i in range(1, 10)]
VILLAGE_SHEETS = [str(i) for i in range(10, 19)]
ALL_SHEETS = RURAL_SHEETS + VILLAGE_SHEETS

# 3x3 grid layout from index.png (row 0=South bordering Parkman, row 2=North bordering Monson)
GRID_POS = {
    "1": (0, 0), "2": (0, 1), "3": (0, 2),
    "4": (1, 0), "5": (1, 1), "6": (1, 2),
    "7": (2, 0), "8": (2, 1), "9": (2, 2),
}

INK_THRESH = 165
MIN_PARCEL_FT2_RURAL = 2500.0    # ~0.057 ac
MIN_PARCEL_FT2_VILLAGE = 800.0   # ~0.018 ac
CONTAINER_MIN_ENCLOSED = 4

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.abbot_me"


def raw_image_path(sheet: str) -> str:
    return os.path.join(IMG_DIR, SHEETS[sheet]["image"])


def ensure_dirs():
    for d in (RAW_DIR, RAW_MAPS_DIR, RAW_ROLL_DIR, IMG_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
