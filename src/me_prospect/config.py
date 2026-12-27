"""Configuration for the Town of Prospect, Maine (Waldo County) GeoPDF tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://prospectmaine.gov/assessor/"
COMMITMENT_URL = "https://prospectmaine.gov/wp-content/uploads/2025/12/2025-Commitment-Book.pdf"

TOWN_NAME = "Prospect"
STATE_ABBR = "ME"
COUNTY_GEOID = "23027"
COSUBFP = "61210"
COUSUB_FULL = "2302761210"
M_PER_FT = 0.3048006096012192

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "prospect")
PDF_DIR = os.path.join(DATA_DIR, "pdfs")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "prospect")
QA_DIR = os.path.join(REPO_ROOT, "qa", "prospect")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

COMMITMENT_PDF = os.path.join(DATA_DIR, "2025-Commitment-Book.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2025.json")

COUSUB_GEO = os.path.join(REF_DIR, "prospect_boundary.geojson")
WATER_GEO = os.path.join(REF_DIR, "prospect_water.geojson")
EDGES_GEO = os.path.join(REF_DIR, "prospect_edges.geojson")
ROADS_GEO = os.path.join(REF_DIR, "prospect_roads.geojson")

ALL_SHEETS = [f"M{i:02d}" for i in range(1, 13)]

SHEETS = {
    f"M{i:02d}": {
        "sheet": f"M{i:02d}",
        "map_num": str(i),
        "map_code": f"{i:02d}",
        "pdf": f"Map{i}.pdf",
        "url": f"https://prospectmaine.gov/wp-content/uploads/2026/03/Map{i}.pdf",
    }
    for i in range(1, 13)
}

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.prospect_me"


def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, SHEETS[sheet]["pdf"])


def ensure_dirs():
    for d in (PDF_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
