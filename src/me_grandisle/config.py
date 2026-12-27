"""Configuration for Grand Isle, Maine (Aroostook County) tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

OFFICIAL_WEBSITE = "https://grandislemaine.com/"
MAPS_PAGE_URL = "https://grandislemaine.com/tax-maps"
COMMITMENT_URL = None  # No downloadable commitment book / tax roll published online; maps carry owner + deed book/page labels.

TOWN_NAME = "Grand Isle town"
TOWN_SHORT = "Grand Isle"
TOWN_ZIP = "04746"
STATE_ABBR = "ME"
COUNTY_GEOID = "23003"
COSUBFP = "28590"
COUSUB_FULL = "2300328590"
MAP_YEAR = 2018  # "Revised Jan. 31, 2018" by Matthew MacDonald, Land Surveyor, Madawaska, ME
TAX_YEAR = 2018
M_PER_FT = 0.3048006096012192  # US survey foot

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "grandisle")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "intermediate")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "grandisle")
QA_DIR = os.path.join(REPO_ROOT, "qa", "grandisle")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

COUSUB_GEO = os.path.join(REF_DIR, "grandisle_boundary.geojson")
TIGER_EDGES_UTM = os.path.join(REF_DIR, "tiger_edges_utm.geojson")
TRANSFORMS_JSON = os.path.join(WORK_DIR, "transforms.json")
OCR_CACHE_JSON = os.path.join(WORK_DIR, "ocr_cache.json")
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.grandisle_me"

PDF_BASE_URL = "https://img1.wsimg.com/blobby/go/c836c9ec-65bd-4dce-ac5d-30a486e2d0c3"
SHEET_FILES = {
    "index": ("2018_Grand_Isle_Tax_Map_Index.pdf", f"{PDF_BASE_URL}/2018%20Grand%20Isle%20Tax%20Map%20Index.pdf"),
    "1": ("2018_Grand_Isle_Tax_Map_One.pdf", f"{PDF_BASE_URL}/2018%20Grand%20Isle%20Tax%20Map%20One.pdf"),
    "2": ("2018_Grand_Isle_Tax_Map_Two-0001.pdf", f"{PDF_BASE_URL}/2018%20Grand%20Isle%20Tax_Map_Two-0001.pdf".replace("_", "%20")),
    "3": ("2018_Grand_Isle_Tax_Map_Three.pdf", f"{PDF_BASE_URL}/2018%20Grand%20Isle%20Tax%20Map%20Three.pdf"),
    "4": ("2018_Grand_Isle_Tax_Map_Four.pdf", f"{PDF_BASE_URL}/2018%20Grand%20Isle%20Tax%20Map%20Four.pdf"),
    "5": ("2018_Grand_Isle_Tax_Map_Five.pdf", f"{PDF_BASE_URL}/2018%20Grand%20Isle%20Tax%20Map%20Five.pdf"),
    "6": ("2018_Grand_Isle_Tax_Map_Six.pdf", f"{PDF_BASE_URL}/2018%20Grand%20Isle%20Tax%20Map%20Six.pdf"),
    "7": ("2018_Grand_Isle_Tax_Map_Seven.pdf", f"{PDF_BASE_URL}/2018%20Grand%20Isle%20Tax%20Map%20Seven.pdf"),
    "8": ("2018_Grand_Isle_Tax_Map_Eight.pdf", f"{PDF_BASE_URL}/2018%20Grand%20Isle%20Tax%20Map%20Eight.pdf"),
    "9": ("2018_Grand_Isle_Tax_Map_Nine.pdf", f"{PDF_BASE_URL}/2018%20Grand%20Isle%20Tax%20Map%20Nine.pdf"),
    "10": ("2018_Grand_Isle_Tax_Map_Ten.pdf", f"{PDF_BASE_URL}/2018%20Grand%20Isle%20Tax%20Map%20Ten.pdf"),
    "11": ("2018_Grand_Isle_Tax_Map_Eleven.pdf", f"{PDF_BASE_URL}/2018%20Grand%20Isle%20Tax%20Map%20Eleven.pdf"),
    "12": ("2018_Grand_Isle_Tax_Map_Twelve.pdf", f"{PDF_BASE_URL}/2018%20Grand%20Isle%20Tax%20Map%20Twelve.pdf"),
}

# Fix exact URL for Map Two (avoid replacing underscore? there is none before .replace):
SHEET_FILES["2"] = (
    "2018_Grand_Isle_Tax_Map_Two-0001.pdf",
    f"{PDF_BASE_URL}/2018%20Grand%20Isle%20Tax%20Map%20Two-0001.pdf",
)

RURAL_SHEETS = ["1", "2", "3", "4", "5", "6"]
OVERVIEW_SHEET = ["7"]
INSET_SHEETS = ["8", "9", "10", "11", "12"]
ALL_SHEETS = RURAL_SHEETS + OVERVIEW_SHEET + INSET_SHEETS

# Nominal printed map scales (reduced to 17x11" tabloid PDF)
SHEET_NOMINAL_FT_PER_IN = {
    **{s: 500.0 for s in RURAL_SHEETS},
    "7": 1000.0,
    **{s: 100.0 for s in INSET_SHEETS},
}

# Map insets back to parent rural sheet(s)
INSET_PARENTS = {
    "8": ["1"],
    "9": ["1"],
    "10": ["1", "2"],
    "11": ["2", "3"],
    "12": ["3"],
}

# Local glm-ocr endpoint (capped at <= 4 workers)
OCR_URL = "http://localhost:8000/v1/chat/completions"
OCR_MODEL = "glm-ocr"
OCR_WORKERS = 4


def sheet_pdf_path(sheet: str) -> str:
    return os.path.join(RAW_DIR, SHEET_FILES[str(sheet)][0])


def sheet_source_url(sheet: str) -> str:
    return SHEET_FILES[str(sheet)][1]


def sheet_vectors_path(sheet: str) -> str:
    return os.path.join(WORK_DIR, f"vectors_{sheet}.json")


def sheet_polys_path(sheet: str) -> str:
    return os.path.join(BY_SHEET_DIR, f"sheet_{sheet}.geojsonl")


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
