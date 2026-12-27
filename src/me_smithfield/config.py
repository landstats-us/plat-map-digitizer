"""Configuration for the Town of Smithfield, Maine parcel digitization pipeline."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

OFFICIAL_WEBSITE = "https://smithfieldmaine.us/"
SOURCE_URL = "https://smithfieldmaine.us/assessing/"
WEBMAP_URL = (
    "https://www.arcgis.com/home/webmap/viewer.html"
    "?webmap=d655d632fec44d9681f4e80e416fc9d1"
)
FEATURESERVER_URL = (
    "https://services7.arcgis.com/8reqIUumvYktzomD/arcgis/rest/services/"
    "Smithfield__Maine_WFL1/FeatureServer/1"
)
COMMITMENT_URL = (
    "https://smithfieldmaine.us/wp-content/uploads/2026/09/"
    "2026-27-RE-Committment-Book-MapLot-Order.pdf"
)
COMMITMENT_PDF_NAME = "2026_27_re_commitment_maplot.pdf"
KVCOG_GEOJSON_NAME = "kvcog_smithfield_parcels.geojson"
KVCOG_BOUNDARY_NAME = "kvcog_smithfield_boundary.geojson"

TOWN_NAME = "Smithfield"
STATE_ABBR = "ME"
COUNTY_GEOID = "23025"
COSUBFP = "2302569155"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "smithfield")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "smithfield")
QA_DIR = os.path.join(REPO_ROOT, "qa", "smithfield")

COUSUB_GEO = os.path.join(REF_DIR, "smithfield_boundary.geojson")
KVCOG_GEOJSON = os.path.join(RAW_DIR, KVCOG_GEOJSON_NAME)
KVCOG_BOUNDARY = os.path.join(RAW_DIR, KVCOG_BOUNDARY_NAME)
COMMITMENT_PDF = os.path.join(RAW_DIR, COMMITMENT_PDF_NAME)
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

ALL_SHEETS = [f"{i:02d}" for i in range(1, 23)]

# Output
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.smithfield_me"


def sheet_page(sheet: str) -> int:
    s = str(sheet).strip().upper()
    m = "".join(ch for ch in s if ch.isdigit())
    return int(m) if m else 0


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
