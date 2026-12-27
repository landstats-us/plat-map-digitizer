"""Configuration for the Town of Roxbury, Maine plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://roxburymaine.com/residents___visitors/real_estate__taxes/tax_maps.php"
BASE_DOC_URL = "https://roxburymaine.com/Document%20Center/Residents/Real%20Estatel%20Taxes/Tax%20Maps"
INDEX_URL = f"{BASE_DOC_URL}/INDEX.pdf"
COMMITMENT_URL = None  # No public real-estate tax commitment book posted online

TOWN_NAME = "Roxbury"
STATE_ABBR = "ME"
COUNTY_GEOID = "23017"
COSUBFP = "2301764185"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "roxbury")
RAW_DIR = os.path.join(DATA_DIR, "raw")
SHEET_DIR = os.path.join(RAW_DIR, "sheets")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "roxbury")
QA_DIR = os.path.join(REPO_ROOT, "qa", "roxbury")

COUSUB_GEO = os.path.join(REF_DIR, "roxbury_boundary.geojson")
NEIGHBORS_GEO = os.path.join(REF_DIR, "neighbors.geojson")
OSM_JSON = os.path.join(REF_DIR, "osm_roxbury.json")
TIGER_WATER_GEO = os.path.join(REF_DIR, "tiger_water.geojson")
INDEX_PDF = os.path.join(RAW_DIR, "index.pdf")

# Nominal scale on each Sackett & Brake 1983 sheet (printed in title block)
# Scans are ~300 DPI of reduced 11x17-ish copies (~3650x2550 px), so actual px/ft
# is determined empirically by georeferencing against TIGER/OSM/town corners!
SHEETS = {
    "1": {"page": 1, "pdf": "map_1.pdf", "image": "map_1.png", "scale_ft_per_in": 1000, "kind": "base", "url": f"{BASE_DOC_URL}/MAP%201.pdf"},
    "2": {"page": 1, "pdf": "map_2.pdf", "image": "map_2.png", "scale_ft_per_in": 1000, "kind": "base", "url": f"{BASE_DOC_URL}/MAP%202.pdf"},
    "3": {"page": 1, "pdf": "map_3.pdf", "image": "map_3.png", "scale_ft_per_in": 1000, "kind": "base", "url": f"{BASE_DOC_URL}/MAP%203.pdf"},
    "4": {"page": 1, "pdf": "map_4.pdf", "image": "map_4.png", "scale_ft_per_in": 1000, "kind": "base", "url": f"{BASE_DOC_URL}/MAP%204.pdf"},
    "5": {"page": 1, "pdf": "map_5.pdf", "image": "map_5.png", "scale_ft_per_in": 100, "kind": "inset", "parent": "3", "url": f"{BASE_DOC_URL}/MAP%205.pdf"},
    "6": {"page": 1, "pdf": "map_6.pdf", "image": "map_6.png", "scale_ft_per_in": 100, "kind": "inset", "parent": "3", "url": f"{BASE_DOC_URL}/MAP%206.pdf"},
    "7": {"page": 1, "pdf": "map_7.pdf", "image": "map_7.png", "scale_ft_per_in": 100, "kind": "inset", "parent": "3", "url": f"{BASE_DOC_URL}/MAP%207.pdf"},
    "8": {"page": 1, "pdf": "map_8.pdf", "image": "map_8.png", "scale_ft_per_in": 100, "kind": "inset", "parent": "3", "url": f"{BASE_DOC_URL}/MAP%208.pdf"},
    "9": {"page": 1, "pdf": "map_9.pdf", "image": "map_9.png", "scale_ft_per_in": 100, "kind": "inset", "parent": "3", "url": f"{BASE_DOC_URL}/MAP%209.pdf"},
    "10": {"page": 1, "pdf": "map_10.pdf", "image": "map_10.png", "scale_ft_per_in": 100, "kind": "inset", "parent": "3", "url": f"{BASE_DOC_URL}/MAP%2010.pdf"},
    "11": {"page": 1, "pdf": "map_11.pdf", "image": "map_11.png", "scale_ft_per_in": 100, "kind": "inset", "parent": "3", "url": f"{BASE_DOC_URL}/MAP%2011.pdf"},
    "12": {"page": 1, "pdf": "map_12.pdf", "image": "map_12.png", "scale_ft_per_in": 400, "kind": "inset", "parent": "1", "url": f"{BASE_DOC_URL}/MAP%2012.pdf"},
    "13": {"page": 1, "pdf": "map_13.pdf", "image": "map_13.png", "scale_ft_per_in": 100, "kind": "inset", "parent": "4", "url": f"{BASE_DOC_URL}/MAP%2013.pdf"},
}
ALL_SHEETS = [str(i) for i in range(1, 14)]
BASE_SHEETS = ["1", "2", "3", "4"]
INSET_SHEETS = ["5", "6", "7", "8", "9", "10", "11", "12", "13"]

# Output
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.roxbury_me"


def raw_pdf_path(sheet: str) -> str:
    return os.path.join(RAW_DIR, SHEETS[sheet]["pdf"])


def sheet_image_path(sheet: str) -> str:
    return os.path.join(SHEET_DIR, SHEETS[sheet]["image"])


def ensure_dirs():
    for d in (RAW_DIR, SHEET_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
