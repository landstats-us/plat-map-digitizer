"""Configuration for the Town of Stockton Springs, Maine (Waldo County) GeoPDF tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://www.stocktonsprings.org/index.asp?SEC=E2069417-8762-47F6-80F2-3B10DE635E3E&DE=DBE4E34F-A89F-4374-994F-A5B45AFF97E7&Type=B_BASIC"
COMMITMENT_PAGE_URL = "https://www.stocktonsprings.org/index.asp?SEC=E2069417-8762-47F6-80F2-3B10DE635E3E&DE=D7A1ADE4-43B9-4A09-A0E5-6E05988FA55C&Type=B_BASIC"
UPLOAD_BASE = "https://www.stocktonsprings.org/vertical/sites/%7B8949E95B-F68F-4A72-B7A8-584080603AC0%7D/uploads"
COMMITMENT_URL = f"{UPLOAD_BASE}/2026_RE_Tax_Commitment_Book_-_MapLot.pdf"
COMMITMENT_NAME_URL = f"{UPLOAD_BASE}/2026_RE_Tax_Commitment_Book_-_Name.pdf"

TOWN_NAME = "Stockton Springs"
TOWN_ZIP = "04981"
STATE_ABBR = "ME"
COUNTY_GEOID = "23027"
COSUBFP = "74475"
COUSUB_FULL = "2302774475"
TAX_YEAR = 2026
M_PER_FT = 0.3048006096012192

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "stocktonsprings")
PDF_DIR = os.path.join(DATA_DIR, "pdfs")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
RASTER_DIR = os.path.join(DATA_DIR, "raster")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "stocktonsprings")
QA_DIR = os.path.join(REPO_ROOT, "qa", "stocktonsprings")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

COMMITMENT_PDF = os.path.join(PDF_DIR, "2026_RE_Tax_Commitment_Book_-_MapLot.pdf")
COMMITMENT_NAME_PDF = os.path.join(PDF_DIR, "2026_RE_Tax_Commitment_Book_-_Name.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "stocktonsprings_boundary.geojson")
WATER_GEO = os.path.join(REF_DIR, "stocktonsprings_water.geojson")
ROADS_GEO = os.path.join(REF_DIR, "stocktonsprings_roads.geojson")

# Sheet keys match the 2026 tax-roll map prefixes directly (R1..R7, U1, U2, U34, U5..U9)
SHEET_SPECS = [
    ("R1", "R1", "rural", "Map_R-1.pdf"),
    ("R2", "R2", "rural", "Map_R-2.pdf"),
    ("R3", "R3", "rural", "Map_R-3.pdf"),
    ("R4", "R4", "rural", "Map_R-4(1).pdf"),
    ("R5", "R5", "rural", "Map_R-5.pdf"),
    ("R6", "R6", "rural", "Map_R-6.pdf"),
    ("R7", "R7", "rural", "Map_R-7.pdf"),
    ("U1", "U1", "urban", "Map_U-1.pdf"),
    ("U2", "U2", "urban", "Map_U-2.pdf"),
    ("U34", "U34", "urban", "Map_U-3-4.pdf"),
    ("U5", "U5", "urban", "Map_U-5.pdf"),
    ("U6", "U6", "urban", "Map_U-6.pdf"),
    ("U7", "U7", "urban", "Map_U-7.pdf"),
    ("U8", "U8", "urban", "Map_U-8.pdf"),
    ("U9", "U9", "urban", "Map_U-9.pdf"),
]

ALL_SHEETS = [s[0] for s in SHEET_SPECS]
URBAN_SHEETS = [s[0] for s in SHEET_SPECS if s[2] == "urban"]
RURAL_SHEETS = [s[0] for s in SHEET_SPECS if s[2] == "rural"]

SHEETS = {
    key: {
        "sheet": key,
        "map_num": map_code,
        "map_code": map_code,
        "kind": kind,
        "pdf": fname,
        "url": f"{UPLOAD_BASE}/{fname}",
    }
    for key, map_code, kind, fname in SHEET_SPECS
}

INDEX_PDF = os.path.join(PDF_DIR, "01-Property_Map_Index_-_2025.pdf")
INDEX_URL = f"{UPLOAD_BASE}/01-Property_Map_Index_-_2025.pdf"

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.stocktonsprings_me"


def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, SHEETS[sheet]["pdf"])


def ensure_dirs():
    for d in (PDF_DIR, REF_DIR, WORK_DIR, RASTER_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
