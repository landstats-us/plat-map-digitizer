"""Configuration for the Town of Sangerville, Maine (Piscataquis County) tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "http://hamlinassociatesinc.com/Sangerville/ListFilesvb.aspx"
MAPS_BASE_URL = "http://hamlinassociatesinc.com/Sangerville/Maps/"
COMMITMENT_URL = "http://hamlinassociatesinc.com/Sangerville/Docs/ValuationBook.PDF"

TOWN_NAME = "Sangerville"
TOWN_ZIP = "04479"
STATE_ABBR = "ME"
COUNTY_GEOID = "23021"
COSUBFP = "65865"
COUSUB_FULL = "2302165865"
TAX_YEAR = 2026
MAX_MAP_NUM = 23
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "sangerville")
RAW_DIR = os.path.join(DATA_DIR, "raw")
RAW_MAPS_DIR = os.path.join(RAW_DIR, "maps")
RAW_ROLL_DIR = os.path.join(RAW_DIR, "roll")
IMG_DIR = os.path.join(DATA_DIR, "images")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "sangerville")
QA_DIR = os.path.join(REPO_ROOT, "qa", "sangerville")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

COMMITMENT_PDF = os.path.join(RAW_ROLL_DIR, "ValuationBook.PDF")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "sangerville_boundary.geojson")
EDGES_GEO = os.path.join(REF_DIR, "sangerville_edges.geojson")
NEIGHBORS_GEO = os.path.join(REF_DIR, "neighbors.geojson")

# 23 map sheets + Index (James W. Sewall Company, 1973 base, PDFs uploaded 2026-07-29)
# Maps 1-12: rural 1"=500' (300 dpi -> 0.600 px/ft), 4 rows x 3 cols
# Maps 13-17: Center Pond shoreline blow-ups 1"=100' (300 dpi -> 3.000 px/ft)
# Map 18: Manhanock Pond east/north shore blow-up 1"=100'
# Map 19: NW corner (south of village) blow-up 1"=100'
# Map 20: Village west (McPheters Rd / Pleasant Ave) 1"=100' (only the bottom-right "ENLARGED LOT 1" inset box is 1"=200')
# Maps 21-23: Village blow-ups (Pleasant St / Maple St / Piscataquis River) 1"=100'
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
        for i in range(1, 13)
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
        for i in range(13, 24)
    },
}
INDEX_IMAGE = os.path.join(IMG_DIR, "index.png")
RURAL_SHEETS = [str(i) for i in range(1, 13)]
VILLAGE_SHEETS = [str(i) for i in range(13, 24)]
ALL_SHEETS = RURAL_SHEETS + VILLAGE_SHEETS

# 4x3 grid layout from index.png (row 0=South bordering Dexter, row 3=North bordering Guilford)
GRID_POS = {
    "1": (0, 0), "2": (0, 1), "3": (0, 2),
    "4": (1, 0), "5": (1, 1), "6": (1, 2),
    "7": (2, 0), "8": (2, 1), "9": (2, 2),
    "10": (3, 0), "11": (3, 1), "12": (3, 2),
}

INK_THRESH = 175
MIN_PARCEL_FT2_RURAL = 2500.0    # ~0.057 ac
MIN_PARCEL_FT2_VILLAGE = 800.0   # ~0.018 ac
CONTAINER_MIN_ENCLOSED = 4

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.sangerville_me"


def raw_image_path(sheet: str) -> str:
    return os.path.join(IMG_DIR, SHEETS[sheet]["image"])


def ensure_dirs():
    for d in (RAW_DIR, RAW_MAPS_DIR, RAW_ROLL_DIR, IMG_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
