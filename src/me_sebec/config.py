"""Configuration for the Town of Sebec, Maine plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://townofsebec.com/tax-maps.html"
FULL_MAP_PDF_URL = "https://townofsebec.com/uploads/1/3/0/7/130756851/sebec_tax_map_full_map_key-2026-model.pdf"
FULL_MAP_PDF_NAME = "sebec_tax_map_full_map_key-2026-model.pdf"
COMMITMENT_URL = "https://townofsebec.com/uploads/1/3/0/7/130756851/2026_map___lot_commitment_book.pdf"
COMMITMENT_PDF_NAME = "2026_map___lot_commitment_book.pdf"

TOWN_NAME = "Sebec"
STATE_ABBR = "ME"
COUNTY_GEOID = "23021"
COSUBFP = "2302166950"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "sebec")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "intermediate")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "sebec")
QA_DIR = os.path.join(REPO_ROOT, "qa", "sebec")

COUSUB_GEO = os.path.join(REF_DIR, "sebec_boundary.geojson")
OVERTURE_ROADS_GEO = os.path.join(REF_DIR, "overture_roads.geojson")
OVERTURE_WATER_GEO = os.path.join(REF_DIR, "overture_water.geojson")
FULL_MAP_PDF = os.path.join(RAW_DIR, FULL_MAP_PDF_NAME)
COMMITMENT_PDF = os.path.join(RAW_DIR, COMMITMENT_PDF_NAME)

ALL_SHEETS = [str(i) for i in range(1, 11)]

# Approximate sheet rectangles in CAD PDF y-flipped coords (x, H-y) from MATCH LINE layer.
# Column 1 (x < 1137): Maps 1..4; Column 2 (1137 <= x < 1793.5): Maps 5..8; Column 3: Maps 9, 10.
def sheet_from_cad_xy(x: float, y: float) -> str:
    if x < 1137.0:
        if y >= 1270.7:
            return "1"
        if y >= 846.5:
            return "2"
        if y >= 444.2:
            return "3"
        return "4"
    if x < 1793.5:
        if y >= 1276.7:
            return "5"
        if y >= 888.1:
            return "6"
        if y >= 440.6:
            return "7"
        return "8"
    if y >= 847.5:
        return "9"
    return "10"


# Output paths
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.sebec_me"


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
