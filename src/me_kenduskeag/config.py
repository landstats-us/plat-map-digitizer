"""Configuration for the Town of Kenduskeag, Maine (Penobscot County) tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://kenduskeag.org/tax-maps/"
MAPS_PDF_URL = "https://kenduskeag.org/wp-content/uploads/2025/02/Full-Set-2.pdf"
COMMITMENT_URL = "https://kenduskeag.org/wp-content/uploads/2026/09/2026-commitment.pdf"
PDF_NAME = "Full-Set-2.pdf"

TOWN_NAME = "Kenduskeag"
TOWN_ZIP = "04450"
STATE_ABBR = "ME"
COUNTY_GEOID = "23019"
COSUBFP = "36325"
COUSUB_FULL = "2301936325"
TAX_YEAR = 2026
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "kenduskeag")
RAW_DIR = os.path.join(DATA_DIR, "raw")
IMG_DIR = os.path.join(DATA_DIR, "images")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "kenduskeag")
QA_DIR = os.path.join(REPO_ROOT, "qa", "kenduskeag")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

MAPS_PDF = os.path.join(RAW_DIR, "Full-Set-2.pdf")
COMMITMENT_PDF = os.path.join(RAW_DIR, "2026-commitment.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "kenduskeag_boundary.geojson")
EDGES_GEO = os.path.join(REF_DIR, "kenduskeag_edges.geojson")
NEIGHBORS_GEO = os.path.join(REF_DIR, "neighbors.geojson")
ADDR_RANGES_GEO = os.path.join(REF_DIR, "kenduskeag_addr_ranges.geojson")

# 11 pages in Full-Set-2.pdf: p1=Index, p2..p10=Maps 1..9 (1"=400'), p11=Map 10 (1"=100')
SHEETS = {
    "1":  {"page": 2,  "image": "map_1.jpeg",  "kind": "rural",   "nominal_scale_ft_per_in": 400.0},
    "2":  {"page": 3,  "image": "map_2.jpeg",  "kind": "rural",   "nominal_scale_ft_per_in": 400.0},
    "3":  {"page": 4,  "image": "map_3.jpeg",  "kind": "rural",   "nominal_scale_ft_per_in": 400.0},
    "4":  {"page": 5,  "image": "map_4.jpeg",  "kind": "rural",   "nominal_scale_ft_per_in": 400.0},
    "5":  {"page": 6,  "image": "map_5.jpeg",  "kind": "rural",   "nominal_scale_ft_per_in": 400.0},
    "6":  {"page": 7,  "image": "map_6.jpeg",  "kind": "rural",   "nominal_scale_ft_per_in": 400.0},
    "7":  {"page": 8,  "image": "map_7.jpeg",  "kind": "rural",   "nominal_scale_ft_per_in": 400.0},
    "8":  {"page": 9,  "image": "map_8.jpeg",  "kind": "rural",   "nominal_scale_ft_per_in": 400.0},
    "9":  {"page": 10, "image": "map_9.jpeg",  "kind": "rural",   "nominal_scale_ft_per_in": 400.0},
    "10": {"page": 11, "image": "map_10.jpeg", "kind": "village", "nominal_scale_ft_per_in": 100.0},
}
INDEX_IMAGE = os.path.join(IMG_DIR, "map_index.jpeg")
RURAL_SHEETS = [str(i) for i in range(1, 10)]
VILLAGE_SHEETS = ["10"]
ALL_SHEETS = RURAL_SHEETS + VILLAGE_SHEETS

# Grid layout from map_index.jpeg (row 0=South, row 2=North; col 0=West, col 2=East)
# Map 10 is a 1"=100' village blow-up cut out from the center of Map 5.
GRID_POS = {
    "1": (0, 0), "2": (0, 1), "3": (0, 2),
    "4": (1, 0), "5": (1, 1), "6": (1, 2),
    "7": (2, 0), "8": (2, 1), "9": (2, 2),
}

# Expected DPI of embedded images on 33" x 25" page (2376 x 1800 pt):
# 9324 / 33.0 = 282.55 px/in, 7512 / 25.0 = 300.48 px/in -> anisotropic?! We will calibrate!
# Check exact printed frontage dims and TIGER scale in calibrate.py.
INK_THRESH = 165
MIN_PARCEL_FT2_RURAL = 2000.0    # ~0.046 ac
MIN_PARCEL_FT2_VILLAGE = 800.0   # ~0.018 ac
CONTAINER_MIN_ENCLOSED = 4

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.kenduskeag_me"


def raw_image_path(sheet: str) -> str:
    return os.path.join(IMG_DIR, SHEETS[sheet]["image"])


def ensure_dirs():
    for d in (RAW_DIR, IMG_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
