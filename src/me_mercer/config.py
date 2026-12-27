"""Configuration for the Town of Mercer, Maine plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

WEBSITE_URL = "https://www.mercermaine.com/"
SOURCE_URL = "https://www.mercermaine.com/assessing/"
PDF_BASE_URL = "https://storage.googleapis.com/juniper-media-library/456/2025/10"
INDEX_PDF_NAME = "TOWN-OF-MERCER-INDEX.pdf"
INDEX_PDF_URL = f"{PDF_BASE_URL}/{INDEX_PDF_NAME}"
COMMITMENT_URL = (
    "https://storage.googleapis.com/juniper-media-library/456/2026/07/"
    "Real%20Estate%20Map%20Lot%20CommitmentBook.pdf"
)
COMMITMENT_PDF_NAME = "2026_RE_MapLot_CommitmentBook.pdf"

TOWN_NAME = "Mercer"
STATE_ABBR = "ME"
COUNTY_GEOID = "23025"
COSUBFP = "2302545110"
SLUG = "mercer"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", SLUG)
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "intermediate")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", SLUG)
QA_DIR = os.path.join(REPO_ROOT, "qa", SLUG)

COUSUB_GEO = os.path.join(REF_DIR, "mercer_boundary.geojson")
INDEX_PDF = os.path.join(RAW_DIR, INDEX_PDF_NAME)
COMMITMENT_PDF = os.path.join(RAW_DIR, COMMITMENT_PDF_NAME)

ALL_SHEETS = [str(i) for i in range(1, 16)]
INDEX_SCALE_FT_PER_PT = 27.77908  # from PDF /VP Measure dictionary (1" = 2000')


def sheet_pdf_path(sheet: str) -> str:
    return os.path.join(RAW_DIR, f"SHEET-{sheet}.pdf")


def sheet_pdf_url(sheet: str) -> str:
    return f"{PDF_BASE_URL}/SHEET-{sheet}.pdf"


# Intermediate artifacts
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")
CAD_INDEX_JSON = os.path.join(WORK_DIR, "cad_index.json")
CAD_SHEETS_JSON = os.path.join(WORK_DIR, "cad_sheets.json")
GEOREF_INDEX_JSON = os.path.join(WORK_DIR, "georef_index.json")
GEOREF_SHEETS_JSON = os.path.join(WORK_DIR, "georef_sheets.json")
OCR_CACHE_JSON = os.path.join(WORK_DIR, "ocr_cache.json")
OCR_LABELS_JSON = os.path.join(WORK_DIR, "ocr_labels.json")
LABELED_GEOJSONL = os.path.join(WORK_DIR, "labeled_parcels.geojsonl")

# Output / QA paths
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
VALIDATION_JSON = os.path.join(QA_DIR, "validation_report.json")
QA_PLOT_PNG = os.path.join(QA_DIR, "final_parcels_vs_tiger.png")
DB_TABLE = "acquire.mercer_me"

# Local VLM OCR service (capped at <= 4 workers)
OCR_ENDPOINT = "http://localhost:8000/v1/chat/completions"
OCR_MODEL = "glm-ocr"
OCR_WORKERS = 4


def ensure_dirs() -> None:
    for d in (RAW_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
