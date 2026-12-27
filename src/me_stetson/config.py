"""Configuration for the Town of Stetson, Maine plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "http://www.stetsonmaine.net/taxmaps.html"
PDF_BASE_URL = "http://www.stetsonmaine.net/Stetson_4_20_10/"
PDF_NAME = "stetson-taxmaps-2014"

TOWN_NAME = "Stetson"
STATE_ABBR = "ME"
COUNTY_GEOID = "23019"
COSUBFP = "2301974055"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "stetson")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "stetson")
QA_DIR = os.path.join(REPO_ROOT, "qa", "stetson")

COUSUB_GEO = os.path.join(REF_DIR, "stetson_boundary.geojson")
EDGES_GEO = os.path.join(REF_DIR, "stetson_edges.geojson")
ADDRESSES_GEO = os.path.join(REF_DIR, "stetson_addresses.geojson")
WATER_GEO = os.path.join(REF_DIR, "stetson_water.geojson")
INDEX_IMAGE = os.path.join(RAW_DIR, "map_Index.png")

RURAL_SHEETS = [str(i) for i in range(1, 13)]
URBAN_SHEETS = ["51", "52", "53", "54", "55"]
ALL_SHEETS = RURAL_SHEETS + URBAN_SHEETS

# Rural sheets: 1" = 500' (0-500-1000 ft scale bar)
# Urban/lake inset sheets: 1" = 100' (0-100-200 ft scale bar)
SHEETS = {
    s: {
        "page": 1,
        "image": f"map_{s}.png",
        "url": f"{PDF_BASE_URL}{s}.pdf",
        "kind": "urban" if s in URBAN_SHEETS else "rural",
        "scale_ft_per_in": 100.0 if s in URBAN_SHEETS else 500.0,
        "scale_bar_ft": 200.0 if s in URBAN_SHEETS else 1000.0,
    }
    for s in ALL_SHEETS
}

# Nominal px/ft calibrated per sheet from the printed scale bar in vectorize.py.
NOMINAL_RURAL_PX_PER_FT = 0.600
NOMINAL_URBAN_PX_PER_FT = 3.000

# Vectorization thresholds
INK_THRESH = 140
MIN_PARCEL_FT2_RURAL = 2500.0   # ~0.057 ac
MIN_PARCEL_FT2_URBAN = 1000.0   # ~0.023 ac (tiny lakefront camps on 53/54/55)
ROAD_SLIVER_HALFWIDTH_FT = 22.0
ROAD_NARROW_HALFWIDTH_FT = 42.0
ROAD_NARROW_COMPACT = 0.18
CONTAINER_MIN_ENCLOSED = 4

# Output
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.stetson_me"


def raw_image_path(sheet: str) -> str:
    return os.path.join(RAW_DIR, SHEETS[sheet]["image"])


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
