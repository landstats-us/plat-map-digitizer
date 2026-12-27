"""Configuration for the Town of Morrill, Maine plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://morrillme.org/maps.html"
MAPS_BASE_URL = "https://morrillme.org/maps"
COMMITMENT_URL = "https://drive.google.com/file/d/1uHporJ6oeEkV5ghDYKnuD-oxDLG8Vbfy/view"
INDEX_PDF_NAME = "coindex.pdf"
COMMITMENT_PDF_NAME = "2026_RE_CommitmentBook.pdf"

TOWN_NAME = "Morrill"
STATE_ABBR = "ME"
COUNTY_GEOID = "23027"
COSUBFP = "2302747245"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "morrill")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "morrill")
QA_DIR = os.path.join(REPO_ROOT, "qa", "morrill")

COUSUB_GEO = os.path.join(REF_DIR, "morrill_boundary.geojson")
INDEX_PDF = os.path.join(RAW_DIR, INDEX_PDF_NAME)
COMMITMENT_PDF = os.path.join(RAW_DIR, COMMITMENT_PDF_NAME)

ALL_SHEETS = [str(i) for i in range(1, 12)]
SHEETS = {
    str(i): {
        "page": 1,
        "pdf": f"mo{i}.pdf",
        "url": f"{MAPS_BASE_URL}/mo{i}.pdf",
        "scale_ft_per_in": 200 if i == 11 else 400,
    }
    for i in range(1, 12)
}

# Output
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.morrill_me"


def raw_pdf_path(sheet: str) -> str:
    return os.path.join(RAW_DIR, SHEETS[sheet]["pdf"])


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
