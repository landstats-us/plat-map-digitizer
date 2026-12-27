"""Configuration for the Town of Portage Lake, Maine plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://townofportage.org/tax-info-forms/tax-maps/"
BASE_UPLOAD_URL = "https://townofportage.org/wp-content/uploads/2019/10"
KEY_PDF_NAME = "Portage-Lake-Tax-Maps-Key.pdf"
KEY_URL = f"{BASE_UPLOAD_URL}/{KEY_PDF_NAME}"
COMMITMENT_PDF_NAME = "RE-Commitment-Book-2026.pdf"
COMMITMENT_URL = "https://townofportage.org/wp-content/uploads/2026/07/RE-Commitment-Book-2026.pdf"

TOWN_NAME = "Portage Lake"
STATE_ABBR = "ME"
COUNTY_GEOID = "23003"
COSUBFP = "2300360300"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "portagelake")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
SHEETS_IMG_DIR = os.path.join(WORK_DIR, "sheets_300dpi")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "portagelake")
QA_DIR = os.path.join(REPO_ROOT, "qa", "portagelake")

COUSUB_GEO = os.path.join(REF_DIR, "portagelake_boundary.geojson")
TIGER_EDGES_GEO = os.path.join(REF_DIR, "tiger_edges.geojson")
TIGER_WATER_GEO = os.path.join(REF_DIR, "tiger_water.geojson")
KEY_PDF = os.path.join(RAW_DIR, KEY_PDF_NAME)
COMMITMENT_PDF = os.path.join(RAW_DIR, COMMITMENT_PDF_NAME)
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

# Map key -> PDF filename, rendered PNG filename, scale (ft per inch if known), sheet role
RAW_PDF_MAP = {
    "1": "tax_map_1.pdf",
    "1A": "tax_map_1A.pdf",
    "2": "tax_map_2.pdf",
    "3": "tax_map_3.pdf",
    "4": "tax_map_4.pdf",
    "4A": "tax_map_4A.pdf",
    "5": "tax_map_5.pdf",
    "6": "tax_map_6.pdf",
    "7": "tax_Map_7.pdf",
    "8": "tax_map_8.pdf",
    "9": "tax_map_9.pdf",
    "10": "tax_map_10.pdf",
    "11": "tax_map_11.pdf",
    "12": "tax_map_12.pdf",
    "13": "tax_map_13.pdf",
    "14": "tax_map_14.pdf",
    "15": "tax_map_15.pdf",
    "16": "tax_map_16.pdf",
    "17": "tax_map_17.pdf",
    "18": "tax_map_18.pdf",
    "19": "tax_map_19.pdf",
    "20": "tax_map_20.pdf",
    "21": "tax_map_21.pdf",
    "22": "tax_map_22.pdf",
    "22G": "tax_map_22_garagelots.pdf",
    "23": "tax_map_23.pdf",
    "24": "tax_map_24.pdf",
}

SHEETS = {
    k: {
        "page": 1,
        "pdf": fn,
        "image": os.path.splitext(fn)[0].lower() + ".png",
        "url": f"{BASE_UPLOAD_URL}/{fn}",
    }
    for k, fn in RAW_PDF_MAP.items()
}

BASE_SHEETS = ["1", "2", "3", "4", "5", "6", "7", "8", "9"]
INSET_SHEETS = [
    "1A", "4A",
    "10", "11", "12", "13", "14", "15",
    "16", "17", "18", "19", "20",
    "21", "22", "22G", "23", "24",
]
ALL_SHEETS = BASE_SHEETS + INSET_SHEETS

# Rendered 300 DPI: 1224x792 pt -> 5100x3300 px
RENDER_DPI = 300

# Output
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.portagelake_me"


def raw_pdf_path(sheet: str) -> str:
    return os.path.join(RAW_DIR, SHEETS[sheet]["pdf"])


def rendered_image_path(sheet: str) -> str:
    return os.path.join(SHEETS_IMG_DIR, SHEETS[sheet]["image"])


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, SHEETS_IMG_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
