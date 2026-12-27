"""Configuration for the Town of Lee, Maine (Penobscot County) raster tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://townofleemaine.com/tax-maps/"
MAPS_URL = "https://townofleemaine.com/wp-content/uploads/2021/10/tax-maps-town-of-lee.pdf"
COMMITMENT_PAGE_URL = "https://townofleemaine.com/tax-commitment/"
COMMITMENT_URL = "https://townofleemaine.com/wp-content/uploads/2025/09/2025-re-commitment.pdf"

TOWN_NAME = "Lee"
TOWN_ZIP = "04455"
STATE_ABBR = "ME"
COUNTY_GEOID = "23019"
COSUBFP = "38530"
COUSUB_FULL = "2301938530"
TAX_YEAR = 2025
M_PER_FT = 0.3048006096012192

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "lee")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
RASTER_DIR = os.path.join(DATA_DIR, "raster")
RECT_DIR = os.path.join(DATA_DIR, "rectified")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "lee")
QA_DIR = os.path.join(REPO_ROOT, "qa", "lee")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

MAPS_PDF = os.path.join(RAW_DIR, "tax-maps-town-of-lee.pdf")
COMMITMENT_PDF = os.path.join(RAW_DIR, "2025-re-commitment.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2025.json")

COUSUB_GEO = os.path.join(REF_DIR, "lee_boundary.geojson")
WATER_GEO = os.path.join(REF_DIR, "lee_water.geojson")
ROADS_GEO = os.path.join(REF_DIR, "lee_roads.geojson")
MOSAIC_TRANSFORM_JSON = os.path.join(WORK_DIR, "mosaic_transform.json")
INSET_TRANSFORMS_JSON = os.path.join(WORK_DIR, "inset_transforms.json")

# Index Plan grid (page 0 of tax-maps-town-of-lee.pdf):
# 12 rural maps (1"=500' ±) on a 3-col (W->E) x 4-row (S->N) grid.
# PDF pages: p0 = Index, p1..p12 = Maps 1..12, p13..p24 = Inset Maps 13..24 (1"=100' ±).
# (grid_row: 0=North..3=South, grid_col: 0=West..2=East)
RURAL_GRID = {
    "10": (0, 0), "11": (0, 1), "12": (0, 2),
    "07": (1, 0), "08": (1, 1), "09": (1, 2),
    "04": (2, 0), "05": (2, 1), "06": (2, 2),
    "01": (3, 0), "02": (3, 1), "03": (3, 2),
}

RURAL_SHEETS = sorted(RURAL_GRID.keys(), key=lambda s: int(s))
INSET_SHEETS = [f"{i:02d}" for i in range(13, 25)]
ALL_SHEETS = RURAL_SHEETS + INSET_SHEETS

SHEETS = {}
for code in ALL_SHEETS:
    mnum = int(code)
    is_rural = code in RURAL_GRID
    SHEETS[code] = {
        "sheet": code,
        "map_num": str(mnum),
        "map_code": f"{mnum:03d}",
        "pdf_page": mnum,  # 0-based: p0=index, p1=Map1 .. p24=Map24
        "scale_ft_per_in": 500.0 if is_rural else 100.0,
        "kind": "rural" if is_rural else "inset",
        "grid_row": RURAL_GRID[code][0] if is_rural else None,
        "grid_col": RURAL_GRID[code][1] if is_rural else None,
        "url": MAPS_URL,
    }

RENDER_DPI = 150  # 36x24 in -> 5400x3600 px (3.33 ft/px rural, 0.67 ft/px inset)
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.lee_me"


def raster_path(sheet: str) -> str:
    return os.path.join(RASTER_DIR, f"{sheet}.png")


def rect_path(sheet: str) -> str:
    return os.path.join(RECT_DIR, f"{sheet}.png")


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, RASTER_DIR, RECT_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
