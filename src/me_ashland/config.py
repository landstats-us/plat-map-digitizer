"""Configuration for Ashland, Maine (Aroostook County) tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://townofashland.org/departments/code-enforcement/#Assessing"
MAPS_DRIVE_URL = "https://drive.google.com/drive/folders/1HdNvU0_3k5OIDYuxfl4U1K1wHwvONK0e"
TAX_CARDS_DRIVE_URL = "https://drive.google.com/drive/folders/1aziGM9LOjF7yW-2ZBm5Qh9Kv6sPONPmv"

TOWN_NAME = "Ashland"
TOWN_SHORT = "Ashland"
TOWN_ZIP = "04732"
STATE_ABBR = "ME"
COUNTY_GEOID = "23003"
COSUBFP = "01710"
COUSUB_FULL = "2300301710"
TAX_YEAR = 2021  # Latest assessment year printed on the public tax cards
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "ashland")
RAW_DIR = os.path.join(DATA_DIR, "raw")
RAW_MAPS_DIR = os.path.join(RAW_DIR, "maps")
RAW_CARDS_DIR = os.path.join(RAW_DIR, "tax_cards")
IMG_DIR = os.path.join(DATA_DIR, "images")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "intermediate")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "ashland")
QA_DIR = os.path.join(REPO_ROOT, "qa", "ashland")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

COUSUB_GEO = os.path.join(REF_DIR, "ashland_boundary.geojson")
TIGER_REF_JSON = os.path.join(REF_DIR, "tiger_features_utm.json")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll.json")
TRANSFORMS_JSON = os.path.join(WORK_DIR, "transforms.json")
OCR_CACHE_JSON = os.path.join(WORK_DIR, "ocr_cache.json")
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.ashland_me"

# Native extracted 1-bit CCITT raster images are 9000 x 7200 px at 300 dpi (30" x 24").
NATIVE_DPI = 300.0
IMG_W = 9000
IMG_H = 7200

RURAL_SHEETS = [f"{i:02d}" for i in range(1, 37)]
VILLAGE_SHEETS = [f"{i:02d}" for i in range(37, 54)]
ALL_SHEETS = RURAL_SHEETS + VILLAGE_SHEETS

# Printed scales verified from PDF footers (1"=400' for 1-36, 1"=100' for 37-53).
SHEET_SCALE_FT_PER_IN = {
    **{s: 400.0 for s in RURAL_SHEETS},
    **{s: 100.0 for s in VILLAGE_SHEETS},
}

# Sheets with village/inset cutouts drawn at 1"=100' on higher-numbered maps
INSET_SHEETS_COVERING = {
    "13": ["37", "41", "42", "43", "44", "47"],
    "14": ["38", "39", "40", "44", "45", "46", "47", "48", "49"],
    "17": ["50", "51", "52"],
    "18": ["52"],
    "28": ["53"],
}

# GLM-OCR local server config (capped at <= 4 workers)
OCR_URL = "http://localhost:8000/v1/chat/completions"
OCR_MODEL = "glm-ocr"
OCR_WORKERS = 4


def sheet_img_path(sheet: str) -> str:
    if sheet.upper() == "INDEX":
        return os.path.join(IMG_DIR, "index.png")
    return os.path.join(IMG_DIR, f"map_{int(sheet):02d}.png")


def sheet_pdf_path(sheet: str) -> str:
    if sheet.upper() == "INDEX":
        return os.path.join(RAW_MAPS_DIR, "Ashland List of Maps.pdf")
    return os.path.join(RAW_MAPS_DIR, f"Ashland Map {int(sheet)}.pdf")


def ensure_dirs():
    for d in (RAW_DIR, RAW_MAPS_DIR, RAW_CARDS_DIR, IMG_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
