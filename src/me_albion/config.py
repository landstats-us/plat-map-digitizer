"""Configuration for the Town of Albion, Maine plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

WEBSITE_URL = "https://townofalbionmaine.com"
SOURCE_URL = "https://townofalbionmaine.com/departments/tax-collector-treasurer/real-estate-property-tax-commitment-books-maps"
MAPS_BASE_URL = "https://townofalbionmaine.com/images/2026"
COMMITMENT_URL = f"{MAPS_BASE_URL}/2026_Commitment_Book.pdf"
INDEX_PDF_NAME = "MAP-INDEX.pdf"
INDEX_URL = f"{MAPS_BASE_URL}/{INDEX_PDF_NAME}"
COMMITMENT_PDF_NAME = "2026_Commitment_Book.pdf"

TOWN_NAME = "Albion"
STATE_ABBR = "ME"
COUNTY_GEOID = "23011"
COSUBFP = "2301100590"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "albion")
RAW_DIR = os.path.join(DATA_DIR, "raw")
RAW_MAPS_DIR = os.path.join(RAW_DIR, "maps")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "albion")
QA_DIR = os.path.join(REPO_ROOT, "qa", "albion")

COUSUB_GEO = os.path.join(REF_DIR, "albion_boundary.geojson")
INDEX_PDF = os.path.join(RAW_MAPS_DIR, INDEX_PDF_NAME)
COMMITMENT_PDF = os.path.join(RAW_DIR, COMMITMENT_PDF_NAME)
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")
TRANSFORMS_JSON = os.path.join(WORK_DIR, "transforms.json")

# Map sheets 01..17 (16 and 17 are 1"=200' / village & Lovejoy Pond insets)
ALL_SHEETS = [f"{i:02d}" for i in range(1, 18)]
SHEETS = {
    f"{i:02d}": {
        "page": 1,
        "map_int": i,
        "pdf": f"MAP-{i:02d}.pdf",
        "url": f"{MAPS_BASE_URL}/MAP-{i:02d}.pdf",
        "is_inset": i in (16, 17),
    }
    for i in range(1, 18)
}

# Local OpenAI-compatible OCR endpoint (capped at <= 4 workers)
OCR_URL = os.environ.get("ALBION_OCR_URL", "http://localhost:8000/v1/chat/completions")
OCR_MODEL = os.environ.get("ALBION_OCR_MODEL", "glm-ocr")
OCR_WORKERS = min(4, int(os.environ.get("ALBION_OCR_WORKERS", "4")))

# Output
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.albion_me"


def raw_pdf_path(sheet: str) -> str:
    return os.path.join(RAW_MAPS_DIR, SHEETS[sheet]["pdf"])


def ensure_dirs():
    for d in (RAW_DIR, RAW_MAPS_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
