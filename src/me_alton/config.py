"""Configuration for the Town of Alton, Maine (Penobscot County) tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://www.altonmaine.org/government/tax-information.php"
MAPS_BASE_URL = "https://www.altonmaine.org/_cmsupl/tax/"
COMMITMENT_URL = "https://www.altonmaine.org/_cmsupl/tax/2026-re-commitmentbook.pdf"
TRIO_2021_XLS_URL = "https://www.altonmaine.org/_cmsupl/tax/2021-trio-map-lot.xls"

TOWN_NAME = "Alton"
TOWN_ZIP = "04468"
STATE_ABBR = "ME"
COUNTY_GEOID = "23019"
COSUBFP = "01115"
COUSUB_FULL = "2301901115"
TAX_YEAR = 2026
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "alton")
RAW_DIR = os.path.join(DATA_DIR, "raw")
SHEET_DIR = os.path.join(DATA_DIR, "work", "sheets")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "alton")
QA_DIR = os.path.join(REPO_ROOT, "qa", "alton")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

COMMITMENT_PDF = os.path.join(RAW_DIR, "2026-re-commitmentbook.pdf")
TRIO_2021_XLS = os.path.join(RAW_DIR, "2021-trio-map-lot.xls")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")
TRIO_2021_JSON = os.path.join(WORK_DIR, "trio_2021.json")

COUSUB_GEO = os.path.join(REF_DIR, "alton_boundary.geojson")
EDGES_GEO = os.path.join(REF_DIR, "alton_edges.geojson")
NEIGHBORS_GEO = os.path.join(REF_DIR, "neighbors.geojson")

# 8 single-page 400 dpi 1-bit CCITTFaxDecode scans, all 1" = 500' (0.8000 px/ft).
SHEETS = {
    "1": {"page": 1, "pdf": "alton-2021-01-17953.pdf", "image": "map_01.png", "kind": "rural", "nominal_scale_ft_per_in": 500.0},
    "2": {"page": 1, "pdf": "alton-2021-02.pdf",       "image": "map_02.png", "kind": "rural", "nominal_scale_ft_per_in": 500.0},
    "3": {"page": 1, "pdf": "alton-2021-03.pdf",       "image": "map_03.png", "kind": "rural", "nominal_scale_ft_per_in": 500.0},
    "4": {"page": 1, "pdf": "alton-2021-04.pdf",       "image": "map_04.png", "kind": "rural", "nominal_scale_ft_per_in": 500.0},
    "5": {"page": 1, "pdf": "alton-2021-05.pdf",       "image": "map_05.png", "kind": "rural", "nominal_scale_ft_per_in": 500.0},
    "6": {"page": 1, "pdf": "alton-2021-06.pdf",       "image": "map_06.png", "kind": "rural", "nominal_scale_ft_per_in": 500.0},
    "7": {"page": 1, "pdf": "alton-2021-07.pdf",       "image": "map_07.png", "kind": "rural", "nominal_scale_ft_per_in": 500.0},
    "8": {"page": 1, "pdf": "alton-2021-08.pdf",       "image": "map_08.png", "kind": "rural", "nominal_scale_ft_per_in": 500.0},
}
ALL_SHEETS = [str(i) for i in range(1, 9)]

# 4 rows (North=3 -> South=0) x 2 cols (West=0, East=1)
GRID_POS = {
    "1": (3, 0), "2": (3, 1),
    "3": (2, 0), "4": (2, 1),
    "5": (1, 0), "6": (1, 1),
    "7": (0, 0), "8": (0, 1),
}

# 400.00 dpi / 500 ft/in = 0.8000 px/ft
NOMINAL_DPI = 400.0
NOMINAL_PX_PER_FT = NOMINAL_DPI / 500.0
INK_THRESH = 160
MIN_PARCEL_FT2 = 2500.0  # ~0.057 ac

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.alton_me"


def raw_image_path(sheet: str) -> str:
    return os.path.join(SHEET_DIR, SHEETS[sheet]["image"])


def sheet_pdf_url(sheet: str) -> str:
    return MAPS_BASE_URL + SHEETS[sheet]["pdf"]


def ensure_dirs():
    for d in (RAW_DIR, SHEET_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
