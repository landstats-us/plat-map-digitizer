"""Configuration for the Town of Montville, Maine (Waldo County) raster tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://www.montvillemaine.org/taxcollector"
MAPS_URL = "https://www.montvillemaine.org/_files/ugd/3de6cf_3d273cb8e715498aa0e7924e08259f5e.pdf"
COMMITMENT_URL = "https://www.montvillemaine.org/_files/ugd/3de6cf_133b310242ba4929a9c6e7e2e6292d78.pdf"

TOWN_NAME = "Montville"
TOWN_ZIP = "04941"
STATE_ABBR = "ME"
COUNTY_GEOID = "23027"
COSUBFP = "46790"
COUSUB_FULL = "2302746790"
TAX_YEAR = 2026
M_PER_FT = 0.3048006096012192

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "montville")
PDF_DIR = os.path.join(DATA_DIR, "pdfs")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
RASTER_DIR = os.path.join(DATA_DIR, "raster")
RECT_DIR = os.path.join(DATA_DIR, "rectified")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "montville")
QA_DIR = os.path.join(REPO_ROOT, "qa", "montville")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

MAPS_PDF = os.path.join(PDF_DIR, "montville_2021_tax_maps.pdf")
COMMITMENT_PDF = os.path.join(PDF_DIR, "montville_2026_commitment_book.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "montville_boundary.geojson")
WATER_GEO = os.path.join(REF_DIR, "montville_water.geojson")
ROADS_GEO = os.path.join(REF_DIR, "montville_roads.geojson")
MOSAIC_TRANSFORM_JSON = os.path.join(WORK_DIR, "mosaic_transform.json")

# Index Plan grid coordinates (col: 0..12 = North -> South, row: 0..6 = East -> West)
# Note: Map 50 does not exist ("NO MAP # 50" on Index Plan).
# PDF pages: p0=cover, p1=Index Plan, p2..p50=Maps 1..49, p51..p54=Maps 51..54.
SHEET_GRID = {
    "01": (0, 3), "02": (0, 4),
    "03": (1, 2), "04": (1, 3), "05": (1, 4),
    "06": (2, 2), "07": (2, 3), "08": (2, 4),
    "09": (3, 2), "10": (3, 3), "11": (3, 4), "12": (3, 5),
    "13": (4, 2), "14": (4, 3), "15": (4, 4), "16": (4, 5),
    "17": (5, 0), "18": (5, 1), "19": (5, 2), "20": (5, 3), "21": (5, 4), "22": (5, 5), "23": (5, 6),
    "24": (6, 1), "25": (6, 2), "26": (6, 3), "27": (6, 4), "28": (6, 5), "29": (6, 6),
    "30": (7, 1), "31": (7, 2), "32": (7, 3), "33": (7, 4), "34": (7, 5), "35": (7, 6),
    "36": (8, 1), "37": (8, 2), "38": (8, 3), "39": (8, 4), "40": (8, 5), "41": (8, 6),
    "42": (9, 2), "43": (9, 3), "44": (9, 4), "45": (9, 5),
    "46": (10, 2), "47": (10, 3), "48": (10, 4), "49": (10, 5),
    "51": (11, 3), "52": (11, 4),
    "53": (12, 3), "54": (12, 4),
}

ALL_SHEETS = sorted(SHEET_GRID.keys(), key=lambda s: int(s))

SHEETS = {}
for code, (gc, gr) in SHEET_GRID.items():
    mnum = int(code)
    pidx = mnum + 1 if mnum <= 49 else mnum  # p2=Map1..p50=Map49, p51=Map51..p54=Map54
    SHEETS[code] = {
        "sheet": code,
        "map_num": str(mnum),
        "map_code": f"{mnum:03d}",
        "pdf_page": pidx,
        "grid_col": gc,  # increases N -> S (top -> bottom on individual north-up map sheet)
        "grid_row": gr,  # increases E -> W (right -> left on individual north-up map sheet)
        "url": MAPS_URL,
    }

# Canonical rectified neatline image dimensions (exact aspect ratio checked against scans!)
RECT_W = 3600
RECT_H = 2400
RENDER_DPI = 150

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.montville_me"


def rect_path(sheet: str) -> str:
    return os.path.join(RECT_DIR, f"{sheet}.png")


def ensure_dirs():
    for d in (PDF_DIR, REF_DIR, WORK_DIR, RASTER_DIR, RECT_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
