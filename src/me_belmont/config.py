"""Configuration for the Town of Belmont, Maine plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://belmontme.org/taxinformation"
BASE_UPLOAD_URL = (
    "https://belmontme.org/vertical/sites/"
    "%7BC19B53D7-544C-4F30-965E-E8ADF50EF747%7D/uploads"
)
INDEX_PDF_NAME = "Index_2026.pdf"
INDEX_URL = f"{BASE_UPLOAD_URL}/{INDEX_PDF_NAME}"
COMMITMENT_PDF_NAME = "2026_RE_Tax_Commitment_-_Name.pdf"
COMMITMENT_URL = f"{BASE_UPLOAD_URL}/{COMMITMENT_PDF_NAME}"

TOWN_NAME = "Belmont"
STATE_ABBR = "ME"
COUNTY_GEOID = "23027"
COSUBFP = "2302704125"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "belmont")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "belmont")
QA_DIR = os.path.join(REPO_ROOT, "qa", "belmont")

COUSUB_GEO = os.path.join(REF_DIR, "belmont_boundary.geojson")
INDEX_PDF = os.path.join(RAW_DIR, INDEX_PDF_NAME)
COMMITMENT_PDF = os.path.join(RAW_DIR, COMMITMENT_PDF_NAME)

# Map sheet -> PDF filename, rendered PNG filename, source URL
SHEETS = {
    str(i): {
        "page": 1,
        "pdf": f"Map_{i}_2026.pdf",
        "image": f"map_{i}_2026.png",
        "url": f"{BASE_UPLOAD_URL}/Map_{i}_2026.pdf",
    }
    for i in range(1, 6)
}
ALL_SHEETS = ["1", "2", "3", "4", "5"]

# Rendered resolution (300 DPI: 2592x1728 pt -> 10800x7200 px; 1"=500' -> 0.600 px/ft)
RENDER_DPI = 300
NOMINAL_PX_PER_FT = 0.600

# Vectorization thresholds
MIN_PARCEL_FT2 = 1200.0       # ~0.028 ac (keeps tiny Tilden Pond & Rt 3 lots)
ROAD_SLIVER_HALFWIDTH_FT = 22.0
ROAD_NARROW_HALFWIDTH_FT = 45.0
ROAD_NARROW_COMPACT = 0.20
CONTAINER_MIN_ENCLOSED = 4

# Output
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.belmont_me"


def raw_pdf_path(sheet: str) -> str:
    return os.path.join(RAW_DIR, SHEETS[sheet]["pdf"])


def rendered_image_path(sheet: str) -> str:
    return os.path.join(WORK_DIR, SHEETS[sheet]["image"])


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
