"""Configuration for the Town of Etna, Maine (Penobscot County) AutoCAD vector tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://www.townofetna.com/town-services/taxes-and-assessing/"
ASSESSING_URL = "https://www.maineassessment.com/etna"
COMMITMENT_2022_URL = "https://www.maineassessment.com/_files/ugd/85f57f_c03b7bee6bd04211a9f7c19e5ae073da.pdf"
COMMITMENT_2026_URL = "https://www.maineassessment.com/_files/ugd/85f57f_0a11d93dd3974dda9b69b7c1559ca005.pdf"

TOWN_NAME = "Etna"
STATE_ABBR = "ME"
COUNTY_GEOID = "23019"
COSUBFP = "23865"
COUSUB_FULL = "2301923865"

# Exact measured scale bar on Map-1..Map-8: 144.00 pt = 800 ft (1 in = 400 ft)
M_PER_FT = 0.3048006096012192
FT_PER_PT = 400.0 / 72.0
M_PER_PT = FT_PER_PT * M_PER_FT  # 1.6933367200067733 m/pt

# Standard neatline frame (rotated upright page coords, 2592 x 1728 pt)
FRAME_RECT_PT = (54.9, 28.02, 2344.08, 1613.64)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "etna")
PDF_DIR = os.path.join(DATA_DIR, "pdfs")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "etna")
QA_DIR = os.path.join(REPO_ROOT, "qa", "etna")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

COMMITMENT_2022_PDF = os.path.join(DATA_DIR, "2022-Commitment-Book-ML.pdf")
COMMITMENT_2026_PDF = os.path.join(DATA_DIR, "2026-Commitment-Book-ML.pdf")
TAX_ROLL_2022_JSON = os.path.join(WORK_DIR, "tax_roll_2022.json")
TAX_ROLL_2026_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "etna_boundary.geojson")
ROADS_GEO = os.path.join(REF_DIR, "etna_roads.geojson")
WATER_GEO = os.path.join(REF_DIR, "etna_water.geojson")

ALL_SHEETS = [f"M{i:02d}" for i in range(1, 9)]

PDF_FILES = {
    "M01": "Map-1-2022.pdf",
    "M02": "Map-2-2022.pdf",
    "M03": "Map-3-2022.pdf",
    "M04": "Map-4-2022.pdf",
    "M05": "Map-5-2022-1.pdf",
    "M06": "Map-6-2022.pdf",
    "M07": "Map-7-2022.pdf",
    "M08": "Map-8-2022.pdf",
}

# 2-col x 4-row Perry Land Surveying sheet grid: (col_west0_east1, row_south0_north3)
SHEET_GRID = {
    "M01": (0, 0), "M02": (1, 0),
    "M03": (0, 1), "M04": (1, 1),
    "M05": (0, 2), "M06": (1, 2),
    "M07": (0, 3), "M08": (1, 3),
}

SHEETS = {
    f"M{i:02d}": {
        "sheet": f"M{i:02d}",
        "map_num": str(i),
        "map_code": f"{i:02d}",
        "pdf": PDF_FILES[f"M{i:02d}"],
        "url": f"https://www.townofetna.com/wp-content/uploads/2024/10/{PDF_FILES[f'M{i:02d}']}",
        "grid": SHEET_GRID[f"M{i:02d}"],
    }
    for i in range(1, 9)
}

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.etna_me"


def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, SHEETS[sheet]["pdf"])


def ensure_dirs():
    for d in (PDF_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
