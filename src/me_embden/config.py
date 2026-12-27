"""Configuration for the Town of Embden, Maine plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://embden.maine.gov/town-departments/tax-collector/tax-maps/"
TAX_COLLECTOR_URL = "https://embden.maine.gov/town-departments/tax-collector/"
INDEX_PDF_URL = "https://embden.maine.gov/wp-content/uploads/2022/01/Index.pdf"
COMMITMENT_URL = "https://embden.maine.gov/wp-content/uploads/2026/09/2026-RE-Commitment-Book.pdf"

INDEX_PDF_NAME = "Index.pdf"
COMMITMENT_PDF_NAME = "2026-RE-Commitment-Book.pdf"

TOWN_NAME = "Embden"
STATE_ABBR = "ME"
COUNTY_GEOID = "23025"
COSUBFP = "2302523410"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "embden")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "embden")
QA_DIR = os.path.join(REPO_ROOT, "qa", "embden")

COUSUB_GEO = os.path.join(REF_DIR, "embden_boundary.geojson")
INDEX_PDF = os.path.join(RAW_DIR, INDEX_PDF_NAME)
COMMITMENT_PDF = os.path.join(RAW_DIR, COMMITMENT_PDF_NAME)

ALL_SHEETS = [str(i) for i in range(1, 36)]


def _sheet_scale(i: int) -> int:
    if i <= 12:
        return 500
    if i <= 33:
        return 100
    return 400


SHEET_URLS = {
    str(i): f"https://embden.maine.gov/wp-content/uploads/2022/01/Map-{i:02d}.pdf"
    for i in range(1, 36)
}

SHEETS = {
    str(i): {
        "page": 1,
        "pdf": f"Map-{i:02d}.pdf",
        "url": SHEET_URLS[str(i)],
        "scale_ft_per_in": _sheet_scale(i),
    }
    for i in range(1, 36)
}

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.embden_me"


def raw_pdf_path(sheet: str) -> str:
    return os.path.join(RAW_DIR, SHEETS[sheet]["pdf"])


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
