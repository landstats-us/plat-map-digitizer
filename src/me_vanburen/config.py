"""Configuration for Van Buren, Maine (Aroostook County) tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

OFFICIAL_WEBSITE = "https://www.vanburenmaine.com/"
MAPS_PAGE_URL = "https://www.vanburenmaine.com/government/assessor_s_office.php"
PDF_BASE_URL = "https://www.vanburenmaine.com/Assessor/Tax%20Maps"
COMMITMENT_URL = "https://www.vanburenmaine.com/Assessor/Commitments/VB_2023-24_RE_Tax%20Commitment.pdf"

TOWN_NAME = "Van Buren town"
TOWN_SHORT = "Van Buren"
TOWN_ZIP = "04785"
STATE_ABBR = "ME"
COUNTY_GEOID = "23003"
COSUBFP = "78570"
COUSUB_FULL = "2300378570"
MAP_YEAR = 2013  # Digitized from Town of Van Buren Tax Maps (April 1, 2003 Revision), updated 2013
TAX_YEAR = 2023  # 2023-24 Real Estate Tax Commitment Book (09/05/2023, mill rate 20.500)
M_PER_FT = 0.3048006096012192  # US survey foot
RENDER_DPI = 450.0  # 1224x792 pt (17x11") -> 7650x4950 px

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "vanburen")
RAW_DIR = os.path.join(DATA_DIR, "raw")
RAW_MAPS_DIR = os.path.join(RAW_DIR, "maps")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "intermediate")
PAGES_DIR = os.path.join(WORK_DIR, "pages")
RAW_POLYS_DIR = os.path.join(WORK_DIR, "raw_polys")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "vanburen")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
QA_DIR = os.path.join(REPO_ROOT, "qa", "vanburen")

COUSUB_GEO = os.path.join(REF_DIR, "vanburen_boundary.geojson")
TIGER_EDGES_UTM = os.path.join(REF_DIR, "tiger_edges_utm.geojson")
COMMITMENT_PDF = os.path.join(RAW_DIR, "VB_2023-24_RE_Tax_Commitment.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll.json")
TRANSFORMS_JSON = os.path.join(WORK_DIR, "transforms.json")
OCR_CACHE_JSON = os.path.join(WORK_DIR, "ocr_cache.json")
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.vanburen_me"

ALL_SHEETS = [
    "1", "2", "3", "3A", "4", "5", "6", "7", "8", "9", "10", "11",
    "12A", "12B", "13", "14", "15", "16", "17", "18", "18B", "18C",
    "19", "20", "21", "22", "23", "24", "25",
]

# Rural 1"=500' sheets vs urban 1"=100'/200' sheets (verified empirically below)
RURAL_SHEETS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"]
URBAN_SHEETS = [s for s in ALL_SHEETS if s not in RURAL_SHEETS]

# Local glm-ocr endpoint (capped at <= 4 workers)
OCR_URL = "http://localhost:8000/v1/chat/completions"
OCR_MODEL = "glm-ocr"
OCR_WORKERS = 4


def sheet_pdf_path(sheet: str) -> str:
    return os.path.join(RAW_MAPS_DIR, f"Map_{sheet}.pdf")


def sheet_img_path(sheet: str) -> str:
    return os.path.join(PAGES_DIR, f"Map_{sheet}.png")


def sheet_source_url(sheet: str) -> str:
    return f"{PDF_BASE_URL}/Map_{sheet}.pdf"


def sheet_raw_polys_path(sheet: str) -> str:
    return os.path.join(RAW_POLYS_DIR, f"map_{sheet}.geojsonl")


def sheet_polys_path(sheet: str) -> str:
    return os.path.join(BY_SHEET_DIR, f"sheet_{sheet}.geojsonl")


def norm_map(m: str) -> str:
    m = str(m).strip().upper().lstrip("0")
    return m or "0"


def norm_lot(lot: str) -> str:
    s = str(lot).strip().upper()
    # Keep alphanumeric suffix, strip leading zeros on numeric stem
    import re
    mo = re.match(r"^0*(\d+)(.*)$", s)
    if mo:
        return mo.group(1) + mo.group(2)
    return s


def ensure_dirs():
    for d in (RAW_DIR, RAW_MAPS_DIR, REF_DIR, WORK_DIR, PAGES_DIR, RAW_POLYS_DIR,
              OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
