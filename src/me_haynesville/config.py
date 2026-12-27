"""Configuration for the Town of Haynesville, Maine (Aroostook County) GeoPDF tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

WEBSITE_URL = "https://haynesvilleme.gov/"
MAPS_PAGE_URL = "https://haynesvilleme.gov/2026-tax-maps"
COMMITMENT_PAGE_URL = "https://haynesvilleme.gov/tax-commitments"
COMMITMENT_URL = (
    "https://img1.wsimg.com/blobby/go/01267b6b-256b-4a8b-b7b1-92fff014b1b4/"
    "downloads/4ec281c6-55d9-4bcb-a484-4fffd9daf443/"
    "Haynesville%20Commitment%20Book%202026%20By%20MAP%20and%20LO.pdf?ver=1798032775755"
)
INDEX_PDF_URL = (
    "https://img1.wsimg.com/blobby/go/01267b6b-256b-4a8b-b7b1-92fff014b1b4/"
    "downloads/c8cbf553-9e24-4f30-be29-dcffd37a9b6f/"
    "2026%20Tax%20Map%20-%20INDEX.pdf?ver=1798032774642"
)

SHEET_URLS = {
    "1": (
        "https://img1.wsimg.com/blobby/go/01267b6b-256b-4a8b-b7b1-92fff014b1b4/"
        "downloads/86ffb726-be61-411a-86a8-bd35e4350237/"
        "2026%20Tax%20Map%20-%20Map%201.pdf?ver=1798032774642"
    ),
    "2": (
        "https://img1.wsimg.com/blobby/go/01267b6b-256b-4a8b-b7b1-92fff014b1b4/"
        "downloads/d20ce558-86d0-47b6-bd0f-68cf1f6442b9/"
        "2026%20Tax%20Map%20-%20Map%202.pdf?ver=1798032774642"
    ),
    "3": (
        "https://img1.wsimg.com/blobby/go/01267b6b-256b-4a8b-b7b1-92fff014b1b4/"
        "downloads/df051315-2240-4e4a-812b-64ea5ae42966/"
        "2026%20Tax%20Map%20-%20Map%203.pdf?ver=1798032774642"
    ),
    "4": (
        "https://img1.wsimg.com/blobby/go/01267b6b-256b-4a8b-b7b1-92fff014b1b4/"
        "downloads/3c4015c2-61a9-4e4e-8558-976bba8f7e9b/"
        "2026%20Tax%20Map%20-%20Map%204.pdf?ver=1798032774642"
    ),
    "5": (
        "https://img1.wsimg.com/blobby/go/01267b6b-256b-4a8b-b7b1-92fff014b1b4/"
        "downloads/811e1269-3372-4f15-8221-050309496e26/"
        "2026%20Tax%20Map%20-%20Map%205.pdf?ver=1798032774642"
    ),
}

TOWN_NAME = "Haynesville"
STATE_ABBR = "ME"
COUNTY_GEOID = "23003"
COSUBFP = "2300332195"
TAX_YEAR = 2026
SOURCE_URL = MAPS_PAGE_URL

M_PER_FT = 0.3048006096012192
ACRES_PER_M2 = 1.0 / 4046.8564224
CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "haynesville")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "haynesville")
QA_DIR = os.path.join(REPO_ROOT, "qa", "haynesville")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

BOUNDARY_GEOJSON = os.path.join(REF_DIR, "haynesville_boundary.geojson")
INDEX_PDF = os.path.join(RAW_DIR, "2026_Tax_Map_INDEX.pdf")
COMMITMENT_PDF = os.path.join(RAW_DIR, "Haynesville_Commitment_2026_By_Map_Lot.pdf")
COMMITMENT_OWNER_PDF = os.path.join(RAW_DIR, "Haynesville_Commitment_2026_By_Owner.pdf")

TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")
GEOREF_JSON = os.path.join(WORK_DIR, "georef.json")
TILES_JSON = os.path.join(WORK_DIR, "map_index_tiles.json")
EXTRACTED_JSON = os.path.join(WORK_DIR, "extracted_sheets.json")
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_GEOJSON = os.path.join(OUTPUT_DIR, "haynesville_parcels.geojson")
VALIDATION_REPORT = os.path.join(QA_DIR, "validation_report.json")
DB_TABLE = "acquire.haynesville_me"

ALL_SHEETS = ["1", "2", "3", "4", "5"]
SHEET_SCALES = {"1": 1000, "2": 1000, "3": 500, "4": 500, "5": 200}


def raw_pdf_path(sheet: str) -> str:
    return os.path.join(RAW_DIR, f"2026_Tax_Map_{sheet}.pdf")


def ensure_dirs() -> None:
    for d in (RAW_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
