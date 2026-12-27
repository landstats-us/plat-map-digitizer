"""Configuration for the Town of Edinburg, Maine (Penobscot County) tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

WEBSITE_URL = "https://edinburgmaine.org/real-estate-and-personal-property/"
SOURCE_URL = "http://hamlinassociatesinc.com/Edinburg/Maps/Edinburg%20Tax%20Maps.pdf"
COMMITMENT_URL = "http://hamlinassociatesinc.com/Edinburg/Docs/ValuationBook.PDF"

TOWN_NAME = "Edinburg"
TOWN_ZIP = "04448"
STATE_ABBR = "ME"
COUNTY_GEOID = "23019"
COSUBFP = "22710"
COUSUB_FULL = "2301922710"
TAX_YEAR = 2026
BOOK_DATE = "2026-10-23"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "edinburg")
RAW_DIR = os.path.join(DATA_DIR, "raw")
IMG_DIR = os.path.join(DATA_DIR, "images")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "edinburg")
QA_DIR = os.path.join(REPO_ROOT, "qa", "edinburg")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

MAPS_PDF = os.path.join(RAW_DIR, "edinburg_tax_maps.pdf")
COMMITMENT_PDF = os.path.join(RAW_DIR, "ValuationBook.PDF")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "edinburg_boundary.geojson")
EDGES_GEO = os.path.join(REF_DIR, "edinburg_edges.geojson")
HYDRO_GEO = os.path.join(REF_DIR, "edinburg_hydro.geojson")

# 5 map sheets + Index (James W. Sewall Company, 1976 base, scanned Feb 2021, uploaded Oct 2025)
# Native scans are 600 DPI (36" x 24" -> ~21594 x 14404 px).
# Maps 1-2: town-wide rural 1"=1000' (at 600 dpi -> 0.600 px/ft; at 300 dpi -> 0.300 px/ft)
# Maps 3-5: Penobscot River & subdivision detail 1"=500' (at 600 dpi -> 1.200 px/ft; at 300 dpi -> 0.600 px/ft)
SHEETS = {
    "1": {"page": 2, "image": "map_1.jpeg", "kind": "rural",  "nominal_scale_ft_per_in": 1000.0},
    "2": {"page": 3, "image": "map_2.jpeg", "kind": "rural",  "nominal_scale_ft_per_in": 1000.0},
    "3": {"page": 4, "image": "map_3.jpeg", "kind": "detail", "nominal_scale_ft_per_in": 500.0},
    "4": {"page": 5, "image": "map_4.jpeg", "kind": "detail", "nominal_scale_ft_per_in": 500.0},
    "5": {"page": 6, "image": "map_5.jpeg", "kind": "detail", "nominal_scale_ft_per_in": 500.0},
}
INDEX_IMAGE = os.path.join(IMG_DIR, "index.jpeg")
RURAL_SHEETS = ["1", "2"]
DETAIL_SHEETS = ["3", "4", "5"]
ALL_SHEETS = ["1", "2", "3", "4", "5"]

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.edinburg_me"


def raw_image_path(sheet: str) -> str:
    return os.path.join(IMG_DIR, SHEETS[sheet]["image"])


def ensure_dirs():
    for d in (RAW_DIR, IMG_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
