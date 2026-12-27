"""Configuration for the Town of Corinna, Maine (Penobscot County) plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

BASE_URL = "https://corinna.govoffice.com/vertical/sites/%7BC91AA869-77DC-4CEC-9260-E5F09258E156%7D/uploads"
SOURCE_URL = "https://corinna.govoffice.com/?SEC=B38405CA-19F9-4765-A8F4-0BE9513D0C01"
COMMITMENT_URL = f"{BASE_URL}/2026_RE_Alpha_Commitment_Book.pdf"
INDEX_URL = f"{BASE_URL}/Corinna_tax_maps_index.pdf"

TOWN_NAME = "Corinna"
STATE_ABBR = "ME"
COUNTY_GEOID = "23019"
COUSUBFP = "14310"
PARCEL_ZIP = "04928"
M_PER_FT = 0.3048006096012192

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "corinna")
PDF_DIR = os.path.join(DATA_DIR, "pdfs")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "corinna")
QA_DIR = os.path.join(REPO_ROOT, "qa", "corinna")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

COMMITMENT_PDF = os.path.join(DATA_DIR, "2026_RE_Alpha_Commitment_Book.pdf")
INDEX_PDF = os.path.join(PDF_DIR, "map_index.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "corinna_boundary.geojson")
EDGES_GEO = os.path.join(REF_DIR, "corinna_edges.geojson")
ADDRESSES_GEO = os.path.join(REF_DIR, "corinna_addresses.geojson")

ALL_SHEETS = [f"{i:02d}" for i in range(1, 23)]
RURAL_SHEETS = [f"{i:02d}" for i in range(1, 13)]
VILLAGE_SHEETS = [f"{i:02d}" for i in range(13, 23)]

SHEETS = {
    f"{i:02d}": {
        "map_num": str(i),
        "pdf": f"tax_map_{i:02d}.pdf",
        "url": f"{BASE_URL}/map_{i}.pdf",
        "kind": "rural" if i <= 12 else "village",
        "nominal_ft_per_in": 500.0 if i <= 12 else 100.0,
    }
    for i in range(1, 23)
}

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.corinna_me"


def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, SHEETS[sheet]["pdf"])


def ensure_dirs():
    for d in (PDF_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
