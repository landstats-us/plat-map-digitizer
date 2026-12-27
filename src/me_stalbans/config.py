"""Configuration for the Town of St. Albans, Maine plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

WEBSITE_URL = "https://townofstalbans.net"
SOURCE_URL = "https://townofstalbans.net/pages/real-estate"
MAPS_BASE_URL = "https://townofstalbans.net/uploads"
COMMITMENT_PDF_NAME = "2026-re-commitment-book-map.lot.pdf"
COMMITMENT_URL = f"{MAPS_BASE_URL}/{COMMITMENT_PDF_NAME}"
INDEX_PDF_NAME = "albansindex.pdf"
INDEX_URL = f"{MAPS_BASE_URL}/{INDEX_PDF_NAME}"

TOWN_NAME = "St. Albans"
STATE_ABBR = "ME"
COUNTY_GEOID = "23025"
COSUBFP = "2302564850"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "stalbans")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "stalbans")
QA_DIR = os.path.join(REPO_ROOT, "qa", "stalbans")

COUSUB_GEO = os.path.join(REF_DIR, "stalbans_boundary.geojson")
INDEX_PDF = os.path.join(RAW_DIR, INDEX_PDF_NAME)
COMMITMENT_PDF = os.path.join(RAW_DIR, COMMITMENT_PDF_NAME)
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")
TRANSFORMS_JSON = os.path.join(WORK_DIR, "transforms.json")

# 32 logical sheets: 01..20 rural (1"=400'), 21..29 + 30A/30B/30C insets (1"=200')
# albans-30.pdf contains 3 side-by-side panels separated by vertical lw=1.08 lines.
PANEL_BOUNDS_30 = {
    "30A": (0.0, 461.44, 0.0, 681.88),
    "30B": (461.44, 813.40, 0.0, 681.88),
    "30C": (813.40, 1224.0, 0.0, 681.88),
}

ALL_SHEETS = [f"{i:02d}" for i in range(1, 30)] + ["30A", "30B", "30C"]
INSET_SHEETS = [f"{i:02d}" for i in range(21, 30)] + ["30A", "30B", "30C"]
RURAL_SHEETS = [f"{i:02d}" for i in range(1, 21)]

SHEETS: dict[str, dict] = {}
for i in range(1, 30):
    code = f"{i:02d}"
    SHEETS[code] = {
        "page": 1,
        "map_int": i,
        "pdf": f"albans-{i:02d}.pdf",
        "url": f"{MAPS_BASE_URL}/albans-{i:02d}.pdf",
        "is_inset": i >= 21,
        "panel_clip": None,
    }
for sub in ("30A", "30B", "30C"):
    SHEETS[sub] = {
        "page": 1,
        "map_int": 30,
        "pdf": "albans-30.pdf",
        "url": f"{MAPS_BASE_URL}/albans-30.pdf",
        "is_inset": True,
        "panel_clip": PANEL_BOUNDS_30[sub],
    }

# Local OpenAI-compatible OCR endpoint (capped at <= 4 workers)
OCR_URL = os.environ.get("STALBANS_OCR_URL", "http://localhost:8000/v1/chat/completions")
OCR_MODEL = os.environ.get("STALBANS_OCR_MODEL", "glm-ocr")
OCR_WORKERS = min(4, int(os.environ.get("STALBANS_OCR_WORKERS", "4")))

# Output
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.stalbans_me"


def raw_pdf_path(sheet: str) -> str:
    return os.path.join(RAW_DIR, SHEETS[sheet]["pdf"])


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
