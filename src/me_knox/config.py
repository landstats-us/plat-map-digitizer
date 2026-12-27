"""Configuration for the Town of Knox, Maine (Waldo County) plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://www.knoxmaine.com/documents/tax-maps/"
COMMITMENT_URL = "https://www.knoxmaine.com/wp-content/uploads/re-commitment-book.pdf"
INDEX_URL = "https://www.knoxmaine.com/wp-content/uploads/Map-Index.pdf"

TOWN_NAME = "Knox"
STATE_ABBR = "ME"
COUNTY_GEOID = "23027"
COUSUBFP = "37585"
COUSUB_FULL = "2302737585"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "knox")
PDF_DIR = os.path.join(DATA_DIR, "pdfs")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "knox")
QA_DIR = os.path.join(REPO_ROOT, "qa", "knox")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

COMMITMENT_PDF = os.path.join(DATA_DIR, "2026-re-commitment-book.pdf")
INDEX_PDF = os.path.join(PDF_DIR, "map_index.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "knox_boundary.geojson")
EDGES_GEO = os.path.join(REF_DIR, "knox_edges.geojson")
NEIGHBORS_GEO = os.path.join(REF_DIR, "knox_neighbors.geojson")
ADDRESSES_GEO = os.path.join(REF_DIR, "knox_addresses.geojson")

ALL_SHEETS = [f"{i:02d}" for i in range(1, 13)]

SHEETS = {
    f"{i:02d}": {
        "map_num": str(i),
        "pdf": f"tax_map_{i:02d}.pdf",
        "url": f"https://www.knoxmaine.com/wp-content/uploads/Map-{i}.pdf",
        "kind": "rural",
        "nominal_ft_per_in": 400.0,
    }
    for i in range(1, 13)
}

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.knox_me"


def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, SHEETS[sheet]["pdf"])


def ensure_dirs():
    for d in (PDF_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
