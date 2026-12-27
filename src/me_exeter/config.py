"""Configuration for the Town of Exeter, Maine (Penobscot County) CAD vector tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://www.townofexetermaine.com/services/documents/index.php#outer-89sub-90"
UPLOAD_BASE = "https://webgen1files1.revize.com/exeterme/tax%20maps"
COMMITMENT_URL = "https://webgen1files1.revize.com/exeterme/2026%20Tax%20Commitment%20Book.pdf"

TOWN_NAME = "Exeter"
TOWN_ZIP = "04435"
STATE_ABBR = "ME"
COUNTY_GEOID = "23019"
COSUBFP = "24110"
COUSUB_FULL = "2301924110"
TAX_YEAR = 2026
M_PER_FT = 0.3048006096012192

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "exeter")
PDF_DIR = os.path.join(DATA_DIR, "pdfs")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "exeter")
QA_DIR = os.path.join(REPO_ROOT, "qa", "exeter")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

INDEX_PDF = os.path.join(PDF_DIR, "Exeter_Map_Index_2026.pdf")
INDEX_URL = f"{UPLOAD_BASE}/Exeter%20Map%20Index%202026.pdf"
COMMITMENT_PDF = os.path.join(PDF_DIR, "2026_Tax_Commitment_Book.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")
TRANSFORMS_JSON = os.path.join(WORK_DIR, "transforms.json")

COUSUB_GEO = os.path.join(REF_DIR, "exeter_boundary.geojson")
WATER_GEO = os.path.join(REF_DIR, "exeter_water.geojson")
ROADS_GEO = os.path.join(REF_DIR, "exeter_roads.geojson")

ALL_SHEETS = [f"M{i:02d}" for i in range(1, 14)]

SHEETS = {
    f"M{i:02d}": {
        "sheet": f"M{i:02d}",
        "map_num": str(i),
        "map_code": f"{i:03d}",
        "pdf": f"Exeter_Map_{i}_2026.pdf",
        "url": f"{UPLOAD_BASE}/Exeter%20Map%20{i}%202026.pdf",
    }
    for i in range(1, 14)
}

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.exeter_me"


def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, SHEETS[sheet]["pdf"])


def ensure_dirs():
    for d in (PDF_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
