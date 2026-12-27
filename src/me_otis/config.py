"""Configuration for the Town of Otis, Maine parcel ingestion pipeline."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://townofotis.com/"
FEATURESERVER_URL = (
    "https://services6.arcgis.com/sUTGVJQpZEsbqdVy/arcgis/rest/services/"
    "otis_parcel_2025_Final/FeatureServer/0"
)
ARCGIS_ITEM_ID = "638a0e8e95f54364b2843f800a83742b"
COMMITMENT_URL = (
    "https://townofotis.com/wp-content/uploads/2026/10/2027-Commitment-Map-Lot.pdf"
)
ARCGIS_GEOJSON_NAME = "otis_parcels_raw.geojson"
COMMITMENT_PDF_NAME = "2027_commitment_map_lot.pdf"

TOWN_NAME = "Otis"
STATE_ABBR = "ME"
COUNTY_GEOID = "23009"
COSUBFP = "2300955890"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "otis")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "otis")
QA_DIR = os.path.join(REPO_ROOT, "qa", "otis")

COUSUB_GEO = os.path.join(REF_DIR, "otis_boundary.geojson")
NEIGHBORS_GEO = os.path.join(REF_DIR, "neighbors.geojson")
WATER_POLYS_GEO = os.path.join(REF_DIR, "water_polys.geojson")
ROADS_GEO = os.path.join(REF_DIR, "roads.geojson")
ARCGIS_GEOJSON = os.path.join(RAW_DIR, ARCGIS_GEOJSON_NAME)
COMMITMENT_PDF = os.path.join(RAW_DIR, COMMITMENT_PDF_NAME)
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2027.json")

ALL_SHEETS = [
    "R01", "R02", "R03", "R04", "R05", "R06", "R07", "R08", "R09", "R10", "R11", "R12", "R13",
    "U01", "U02", "U03", "U04", "U05", "U06", "U07", "U08", "U09",
]

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.otis_me"


def sheet_page(sheet: str) -> int:
    s = str(sheet).strip().upper()
    if s.startswith("R") and s[1:].isdigit():
        return int(s[1:])
    if s.startswith("U") and s[1:].isdigit():
        return 100 + int(s[1:])
    return 0


def ensure_dirs() -> None:
    for d in (RAW_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
