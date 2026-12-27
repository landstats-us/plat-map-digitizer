"""Configuration for Weston, Maine (Aroostook County, cosbidfp=2300383785) tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(PKG_DIR, "..", ".."))

TOWN_NAME = "Weston"
COUNTY_NAME = "Aroostook"
COUNTY_GEOID = "23003"
COUSUB_FULL = "2300383785"
SLUG = "weston"
DB_TABLE = "acquire.weston_me"

DATA_DIR = os.path.join(ROOT_DIR, "data", SLUG)
RAW_DIR = os.path.join(DATA_DIR, "raw")
RAW_MAPS_DIR = os.path.join(RAW_DIR, "maps")
RAW_PAGES_DIR = os.path.join(RAW_DIR, "pages")
RAW_TAX_ROLL_DIR = os.path.join(RAW_DIR, "tax_roll")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(ROOT_DIR, "output", SLUG)
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "by_sheet")
QA_DIR = os.path.join(ROOT_DIR, "qa", SLUG)

COUSUB_GEO = os.path.join(REF_DIR, "weston_boundary.geojson")
TIGER_EDGES_GEO = os.path.join(REF_DIR, "tiger_edges.geojson")
TAX_ROLL_PDF = os.path.join(RAW_TAX_ROLL_DIR, "2026-RE-Commitment-Book-1.pdf")
TAX_ROLL_JSON = os.path.join(OUTPUT_DIR, "tax_roll_2026.json")
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "weston_parcels.geojsonl")

OFFICIAL_WEBSITE = "https://townofweston.net/"
MAPS_PAGE_URL = "https://townofweston.net/tax-maps/"
COMMITMENT_PAGE_URL = "https://townofweston.net/tax-commitments/"
TAX_ROLL_URL = "https://townofweston.net/wp-content/uploads/2026/09/2026-RE-Commitment-Book-1.pdf"

# Weston, ME lies in EPSG:26919 (NAD83 / UTM zone 19N)
CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"
M_PER_FT = 0.3048
RENDER_DPI = 300.0
INK_THRESH = 175

# Minimum polygon thresholds
MIN_PARCEL_FT2_RURAL = 4000.0     # ~0.09 ac at 1"=400' (rural sheets 1-16)
MIN_PARCEL_FT2_DETAIL = 1500.0    # ~0.034 ac at 1"=200' (detail sheets 13A, 17, 18, 19)
CONTAINER_MIN_ENCLOSED = 3

# Default sheet metadata (nominal_scale_ft_per_in will be verified against title blocks in calibrate.py)
def _url(fn: str) -> str:
    return f"http://townofwestonnet.ipower.com/wp-content/uploads/2017/06/{fn}"

SHEETS: dict[str, dict] = {
    "1":   {"file": "Weston_2015-001.pdf",  "url": _url("Weston_2015-001.pdf"),  "page": 1,  "kind": "rural",  "nominal_scale_ft_per_in": 400.0},
    "2":   {"file": "Weston_2015-002.pdf",  "url": _url("Weston_2015-002.pdf"),  "page": 2,  "kind": "rural",  "nominal_scale_ft_per_in": 400.0},
    "3":   {"file": "Weston_2015-003.pdf",  "url": _url("Weston_2015-003.pdf"),  "page": 3,  "kind": "rural",  "nominal_scale_ft_per_in": 400.0},
    "4":   {"file": "Weston_2015-004.pdf",  "url": _url("Weston_2015-004.pdf"),  "page": 4,  "kind": "rural",  "nominal_scale_ft_per_in": 400.0},
    "5":   {"file": "Weston_2015-005.pdf",  "url": _url("Weston_2015-005.pdf"),  "page": 5,  "kind": "rural",  "nominal_scale_ft_per_in": 400.0},
    "6":   {"file": "Weston_2015-006.pdf",  "url": _url("Weston_2015-006.pdf"),  "page": 6,  "kind": "rural",  "nominal_scale_ft_per_in": 400.0},
    "7":   {"file": "Weston_2015-007.pdf",  "url": _url("Weston_2015-007.pdf"),  "page": 7,  "kind": "rural",  "nominal_scale_ft_per_in": 400.0},
    "8":   {"file": "Weston_2015-008.pdf",  "url": _url("Weston_2015-008.pdf"),  "page": 8,  "kind": "rural",  "nominal_scale_ft_per_in": 400.0},
    "9":   {"file": "Weston_2015-009.pdf",  "url": _url("Weston_2015-009.pdf"),  "page": 9,  "kind": "rural",  "nominal_scale_ft_per_in": 400.0},
    "10":  {"file": "Weston_2015-010.pdf",  "url": _url("Weston_2015-010.pdf"),  "page": 10, "kind": "rural",  "nominal_scale_ft_per_in": 400.0},
    "11":  {"file": "Weston_2015-011.pdf",  "url": _url("Weston_2015-011.pdf"),  "page": 11, "kind": "rural",  "nominal_scale_ft_per_in": 400.0},
    "12":  {"file": "Weston_2015-012.pdf",  "url": _url("Weston_2015-012.pdf"),  "page": 12, "kind": "rural",  "nominal_scale_ft_per_in": 400.0},
    "13":  {"file": "Weston_2015-013.pdf",  "url": _url("Weston_2015-013.pdf"),  "page": 13, "kind": "rural",  "nominal_scale_ft_per_in": 400.0},
    "13A": {"file": "Weston_2015-013A.pdf", "url": _url("Weston_2015-013A.pdf"), "page": 14, "kind": "detail", "nominal_scale_ft_per_in": 200.0},
    "14":  {"file": "Weston_2015-014.pdf",  "url": _url("Weston_2015-014.pdf"),  "page": 15, "kind": "rural",  "nominal_scale_ft_per_in": 400.0},
    "15":  {"file": "Weston_2015-015.pdf",  "url": _url("Weston_2015-015.pdf"),  "page": 16, "kind": "rural",  "nominal_scale_ft_per_in": 400.0},
    "16":  {"file": "Weston_2015-016.pdf",  "url": _url("Weston_2015-016.pdf"),  "page": 17, "kind": "rural",  "nominal_scale_ft_per_in": 400.0},
    "17":  {"file": "Weston_2015-017.pdf",  "url": _url("Weston_2015-017.pdf"),  "page": 18, "kind": "detail", "nominal_scale_ft_per_in": 200.0},
    "18":  {"file": "Weston_2015-018.pdf",  "url": _url("Weston_2015-018.pdf"),  "page": 19, "kind": "detail", "nominal_scale_ft_per_in": 200.0},
    "19":  {"file": "Weston_2015-019.pdf",  "url": _url("Weston_2015-019.pdf"),  "page": 20, "kind": "detail", "nominal_scale_ft_per_in": 200.0},
}

RURAL_SHEETS = [str(i) for i in range(1, 17)]
DETAIL_SHEETS = ["13A", "17", "18", "19"]
ALL_SHEETS = RURAL_SHEETS + DETAIL_SHEETS

# Rural grid (row from south=0, col from west=0)
GRID_POS: dict[str, tuple[float, float]] = {
    "1":  (0.0, 0.5),
    "2":  (0.0, 1.5),
    "3":  (1.0, 0.5),
    "4":  (1.0, 1.5),
    "5":  (2.0, 0.0),
    "6":  (2.0, 0.9),
    "7":  (2.0, 1.8),
    "8":  (2.0, 2.7),
    "9":  (3.0, 0.5),
    "10": (3.0, 1.4),
    "11": (3.0, 2.3),
    "12": (4.0, 0.5),
    "13": (4.0, 1.4),
    "14": (4.0, 2.3),
    "15": (5.0, 0.5),
    "16": (5.0, 1.4),
}


def raw_image_path(sheet: str) -> str:
    return os.path.join(RAW_PAGES_DIR, f"map_{sheet}.png")


def ensure_dirs():
    for d in (RAW_MAPS_DIR, RAW_PAGES_DIR, RAW_TAX_ROLL_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
