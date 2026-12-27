"""Configuration for the Town of Newport, Maine plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://newportme.org/taxmaps"
ASSESSOR_URL = "https://newportme.org/assessor"
BASE_UPLOAD_URL = (
    "https://newportme.org/vertical/sites/"
    "%7B0B8C3247-C1A9-4297-8B30-CE93B024C901%7D/uploads"
)
INDEX_PDF_NAME = "Index_Map.pdf"
COMMITMENT_PDF_NAME = "CommitmentBook_26-27.pdf"
COMMITMENT_URL = f"{BASE_UPLOAD_URL}/{COMMITMENT_PDF_NAME}"

TOWN_NAME = "Newport"
STATE_ABBR = "ME"
COUNTY_GEOID = "23019"
COSUBFP = "2301949065"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "newport")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "newport")
QA_DIR = os.path.join(REPO_ROOT, "qa", "newport")

COUSUB_GEO = os.path.join(REF_DIR, "newport_boundary.geojson")
INDEX_PDF = os.path.join(RAW_DIR, INDEX_PDF_NAME)
COMMITMENT_PDF = os.path.join(RAW_DIR, COMMITMENT_PDF_NAME)

ALL_SHEETS = [str(i) for i in range(1, 33)]
SHEETS = {
    str(i): {
        "page": 1,
        "pdf": f"Map_{i}.pdf",
        "url": f"{BASE_UPLOAD_URL}/Map_{i}.pdf",
    }
    for i in range(1, 33)
}

# Output
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.newport_me"


def raw_pdf_path(sheet: str) -> str:
    return os.path.join(RAW_DIR, SHEETS[sheet]["pdf"])


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
