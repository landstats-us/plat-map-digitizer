"""Configuration for Garland, ME (Penobscot County, cosbidfp=2301927190) tax-map digitizer."""
from __future__ import annotations
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(ROOT, "data", "garland")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
SHEETS_DIR = os.path.join(WORK_DIR, "sheets")
OUTPUT_DIR = os.path.join(ROOT, "output", "garland")
OUTPUT_SHEETS_DIR = os.path.join(OUTPUT_DIR, "sheets")
QA_DIR = os.path.join(ROOT, "qa", "garland")

COUSUB_GEO = os.path.join(REF_DIR, "garland_boundary.geojson")
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2025.json")
COMMITMENT_PDF = os.path.join(RAW_DIR, "garland_2025_re_commitment.pdf")

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N
DB_TABLE = "acquire.garland_me"

COSBIDFP = "2301927190"
COUNTY_GEOID = "23019"
TOWN_NAME = "Garland"

SOURCE_URL = "https://www.garlandmaine.net/taxassessor"
ASSESSING_URL = "https://www.maineassessment.com/garland"
COMMITMENT_URL = "https://www.maineassessment.com/_files/ugd/85f57f_1f608222301d4ae0bf028969d03b175c.pdf"
COMMITMENT_2026_URL = "https://www.maineassessment.com/_files/ugd/85f57f_9ee124e7f0e44beba70a77f8eb5fa9d0.pdf"

ALL_SHEETS = [str(i) for i in range(1, 14)]
MAIN_SHEETS = [str(i) for i in range(1, 13)]
INSET_SHEETS = ["13"]

# Approximate sheet scales from printed scale bars (verified dynamically in georef.py)
MIN_PARCEL_FT2 = 1500.0
ROAD_SLIVER_HALFWIDTH_FT = 14.0
ROAD_NARROW_HALFWIDTH_FT = 34.0
ROAD_NARROW_COMPACT = 0.08
CONTAINER_MIN_ENCLOSED = 4

# Local OCR endpoint (capped at <= 4 workers)
OCR_URL = "http://localhost:8000/v1/chat/completions"
OCR_MODEL = "glm-ocr"
OCR_WORKERS = 4


def sheet_image_path(sheet: str) -> str:
    return os.path.join(SHEETS_DIR, f"map_{sheet}.png")


def sheet_pdf_path(sheet: str) -> str:
    return os.path.join(RAW_DIR, f"town_map_{sheet}.pdf")


def ensure_dirs() -> None:
    for d in (RAW_DIR, REF_DIR, WORK_DIR, SHEETS_DIR, OUTPUT_DIR, OUTPUT_SHEETS_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
