"""Configuration for the Town of Rome, Maine parcel digitization pipeline."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://www.romemaine.com/308/Property-Maps"
WEBMAP_URL = (
    "https://www.arcgis.com/home/webmap/viewer.html"
    "?webmap=3fc4c62f6b2847d0ac62a36e94149f6f&extent=-70.1119%2C44.4809%2C-69.6529%2C44.6523"
)
FEATURESERVER_URL = (
    "https://services7.arcgis.com/8reqIUumvYktzomD/arcgis/rest/services/"
    "RomeTaxMapDigitization/FeatureServer/15"
)
COMMITMENT_URL = "https://www.romemaine.com/DocumentCenter/View/1065/2026-Commitment-Book-Map-and-Lot"
COMMITMENT_PAGE_URL = "https://www.romemaine.com/318/Commitment-Book-RE-Map-and-Lot"
COMMITMENT_PDF_NAME = "2026_commitment_book_map_lot.pdf"
KVCOG_GEOJSON_NAME = "kvcog_rome_parcels.geojson"
INDEX_PDF_NAME = "rome_map_index.pdf"

TOWN_NAME = "Rome"
STATE_ABBR = "ME"
COUNTY_GEOID = "23011"
COSUBFP = "2301163835"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "rome")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "rome")
QA_DIR = os.path.join(REPO_ROOT, "qa", "rome")

COUSUB_GEO = os.path.join(REF_DIR, "rome_boundary.geojson")
KVCOG_GEOJSON = os.path.join(RAW_DIR, KVCOG_GEOJSON_NAME)
INDEX_PDF = os.path.join(RAW_DIR, INDEX_PDF_NAME)
COMMITMENT_PDF = os.path.join(RAW_DIR, COMMITMENT_PDF_NAME)
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

ALL_SHEETS = [
    "01", "02", "03", "04", "05", "06", "07", "08", "09", "10",
    "11", "12", "13", "14", "14A", "15", "15II", "16", "17", "18",
    "19", "20", "21", "22", "23", "24", "25", "26", "27", "28",
    "29", "30", "31",
]

# Output
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.rome_me"


def sheet_page(sheet: str) -> int:
    s = str(sheet).strip().upper()
    m = "".join(ch for ch in s if ch.isdigit())
    return int(m) if m else 0


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
