"""Configuration for the Town of Mexico, Maine plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

WEBSITE_URL = "https://mexicomaine.net/"
SOURCE_URL = "https://mexicomaine.net/wp-content/uploads/2024/08/TAX-MAPS.pdf"
COMMITMENT_URL = "https://mexicomaine.net/wp-content/uploads/2024/08/CommitmentBook.pdf"
MAPS_PDF_NAME = "TAX-MAPS.pdf"
COMMITMENT_PDF_NAME = "CommitmentBook.pdf"

TOWN_NAME = "Mexico"
STATE_ABBR = "ME"
COUNTY_GEOID = "23017"
COSUBFP = "2301745285"
TOWN_ACRES_REF = 15088.4
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

# Local glm-ocr endpoint (cap <= 4 workers)
OCR_URL = "http://localhost:8000/v1/chat/completions"
OCR_MODEL = "glm-ocr"
OCR_WORKERS = 4

DATA_DIR = os.path.join(REPO_ROOT, "data", "mexico")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
RENDERS_DIR = os.path.join(WORK_DIR, "renders")
VECTORS_DIR = os.path.join(WORK_DIR, "vectors")
OCR_DIR = os.path.join(WORK_DIR, "ocr")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "mexico")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
QA_DIR = os.path.join(REPO_ROOT, "qa", "mexico")

COUSUB_GEO = os.path.join(REF_DIR, "mexico_boundary.geojson")
ROADS_GEO = os.path.join(REF_DIR, "mexico_roads.geojson")
WATER_GEO = os.path.join(REF_DIR, "mexico_water.geojson")
MAPS_PDF = os.path.join(RAW_DIR, MAPS_PDF_NAME)
COMMITMENT_PDF = os.path.join(RAW_DIR, COMMITMENT_PDF_NAME)
TAX_ROLL_JSON = os.path.join(OUTPUT_DIR, "tax_roll_2023.json")
GEOREF_JSON = os.path.join(WORK_DIR, "georef_transforms.json")

# TAX-MAPS.pdf: p1 = Property Map Index (page_idx 0),
# p2..p28 = Maps 1..27 (page_idx 1..27), p29 = Base town map (page_idx 28).
INDEX_PAGE_IDX = 0
BASEMAP_PAGE_IDX = 28
ALL_SHEETS = [str(i) for i in range(1, 28)]
def _sheet_scale(i: int) -> int:
    if i <= 9:
        return 500
    if i in (10, 26, 27):
        return 200
    return 100


SHEETS = {
    str(i): {
        "pdf_page": i + 1,      # 1-indexed PDF page number
        "page_idx": i,          # 0-indexed PyMuPDF page index
        "scale_ft_per_in": _sheet_scale(i),
    }
    for i in range(1, 28)
}

# Working raster render DPI (native 1-bit scans are ~400 dpi on ~30"x24" pages:
# 12000 x 9550 px). We render at 150 dpi (rural 500'/in -> 1.02 m/px) or 200 dpi (urban 100'-200'/in -> 0.15-0.30 m/px).
RENDER_DPI_RURAL = 150
RENDER_DPI_URBAN = 200

# Output
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.mexico_me"


def ensure_dirs():
    for d in (
        RAW_DIR, REF_DIR, WORK_DIR, RENDERS_DIR, VECTORS_DIR, OCR_DIR,
        OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR,
    ):
        os.makedirs(d, exist_ok=True)
