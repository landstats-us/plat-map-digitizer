"""Configuration for the Town of Frankfort, Maine (Waldo County) plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://frankfortme.com/tax-maps-and-records/tax-maps/"
COMMITMENT_URL = "https://frankfortme.com/app/uploads/2026/08/2026-Tax-Commitment-Book-by-Map-and-Lot.pdf"

TOWN_NAME = "Frankfort"
STATE_ABBR = "ME"
COUNTY_GEOID = "23027"
COUSUBFP = "26280"
COUSUB_FULL = "2302726280"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "frankfort")
PDF_DIR = os.path.join(DATA_DIR, "pdfs")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "frankfort")
QA_DIR = os.path.join(REPO_ROOT, "qa", "frankfort")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

COMMITMENT_PDF = os.path.join(DATA_DIR, "2026-Tax-Commitment-Book-by-Map-and-Lot.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "frankfort_boundary.geojson")
EDGES_GEO = os.path.join(REF_DIR, "frankfort_edges.geojson")
NEIGHBORS_GEO = os.path.join(REF_DIR, "frankfort_neighbors.geojson")
ADDRESSES_GEO = os.path.join(REF_DIR, "frankfort_addresses.geojson")

# Map sheet -> metadata. Rural sheets 1-9 are 1"=500' (72 pt/in => 0.144 pt/ft).
# Village insets 10-12 are 1"=100' (0.72 pt/ft). Map 13 is Swan Lake inset (check exact scale).
ALL_SHEETS = [f"{i:02d}" for i in range(1, 14)]

SHEETS = {
    f"{i:02d}": {
        "map_num": str(i),
        "pdf": f"tax_map_{i:02d}.pdf",
        "url": f"https://frankfortme.com/download/tax-map-{i:03d}/",
        "kind": "inset_village" if i in (10, 11, 12) else ("inset_lake" if i == 13 else "rural"),
        "nominal_ft_per_in": 100.0 if i in (10, 11, 12) else 500.0,
    }
    for i in range(1, 14)
}

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.frankfort_me"


def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, SHEETS[sheet]["pdf"])


def ensure_dirs():
    for d in (PDF_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
