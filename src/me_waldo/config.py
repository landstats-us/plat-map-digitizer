"""Configuration for the Town of Waldo, Maine plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://townofwaldomaine.com/downloads/"
PDF_NAME = "2026-maps"

TOWN_NAME = "Waldo"
STATE_ABBR = "ME"
COUNTY_GEOID = "23027"
COSUBFP = "2302779480"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "waldo")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "waldo")
QA_DIR = os.path.join(REPO_ROOT, "qa", "waldo")

COUSUB_GEO = os.path.join(REF_DIR, "waldo_boundary.geojson")
EDGES_GEO = os.path.join(REF_DIR, "waldo_edges.geojson")
ADDRESSES_GEO = os.path.join(REF_DIR, "waldo_addresses.geojson")

# Map sheet -> PDF page (1-indexed), raw 2026 image filename, and source PDF URL
SHEETS = {
    "1": {"page": 1, "image": "map_1_2026.jpeg", "url": "https://townofwaldomaine.com/wp-content/uploads/2026/10/1.pdf"},
    "2": {"page": 1, "image": "map_2_2026.jpeg", "url": "https://townofwaldomaine.com/wp-content/uploads/2026/10/2.pdf"},
    "3": {"page": 1, "image": "map_3_2026.jpeg", "url": "https://townofwaldomaine.com/wp-content/uploads/2026/10/3.pdf"},
    "4": {"page": 1, "image": "map_4_2026.jpeg", "url": "https://townofwaldomaine.com/wp-content/uploads/2026/10/4.pdf"},
    "5": {"page": 1, "image": "map_5_2026.jpeg", "url": "https://townofwaldomaine.com/wp-content/uploads/2026/10/5.pdf"},
    "6": {"page": 1, "image": "map_6_2026.jpeg", "url": "https://townofwaldomaine.com/wp-content/uploads/2026/10/6.pdf"},
}
ALL_SHEETS = ["1", "2", "3", "4", "5", "6"]

# Nominal scale: 1" = 500' at 300 dpi (0.600 px/ft). Calibrated per sheet from the
# printed 0-1000 ft scale bar in calibrate.py.
NOMINAL_DPI = 300.0
NOMINAL_PX_PER_FT = 0.5985

# Vectorization thresholds
INK_THRESH = 155
MIN_PARCEL_FT2 = 2500.0       # ~0.057 ac
ROAD_SLIVER_HALFWIDTH_FT = 30.0
ROAD_NARROW_HALFWIDTH_FT = 55.0
ROAD_NARROW_COMPACT = 0.22
CONTAINER_MIN_ENCLOSED = 4

# Output
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.waldo_me"


def raw_image_path(sheet: str) -> str:
    return os.path.join(RAW_DIR, SHEETS[sheet]["image"])


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
