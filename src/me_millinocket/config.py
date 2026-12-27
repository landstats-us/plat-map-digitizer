"""Configuration for the Town of Millinocket, Maine parcel digitization pipeline."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

WEBSITE_URL = "https://millinocket.org/"
MAPS_PAGE_URL = "https://millinocket.org/assessing/"
COMMITMENT_URL = (
    "https://millinocket.org/wp-content/uploads/2026/10/"
    "Real-Estate-Commitment-BK-4-1-26-FY27.pdf"
)
MAP_LOT_LIST_URL = (
    "https://millinocket.org/wp-content/uploads/2026/12/Map-Lot-Listing-4-1-26.pdf"
)
STREET_LIST_URL = (
    "https://millinocket.org/wp-content/uploads/2026/12/Street-Listing-4-1-26.pdf"
)
TAX_MAP_INDEX_URL = "https://millinocket.org/wp-content/uploads/2019/03/Tax-Map-Index.pdf"

TOWN_NAME = "Millinocket"
STATE_ABBR = "ME"
COUNTY_GEOID = "23019"
COSUBFP = "2301945810"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "millinocket")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
SHEETS_IMG_DIR = os.path.join(WORK_DIR, "sheets")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "millinocket")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
QA_DIR = os.path.join(REPO_ROOT, "qa", "millinocket")

COUSUB_GEO = os.path.join(REF_DIR, "millinocket_boundary.geojson")
COMMITMENT_PDF = os.path.join(RAW_DIR, "Real-Estate-Commitment-BK-4-1-26-FY27.pdf")
MAP_LOT_LIST_PDF = os.path.join(RAW_DIR, "Map-Lot-Listing-4-1-26.pdf")
TAX_MAP_INDEX_PDF = os.path.join(RAW_DIR, "Tax-Map-Index.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")
TRANSFORMS_JSON = os.path.join(WORK_DIR, "sheet_transforms.json")
INDEX_TF_JSON = os.path.join(WORK_DIR, "index_transform.json")
TIGER_REF_JSON = os.path.join(REF_DIR, "tiger_features_utm.json")

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.millinocket_me"

RURAL_SHEETS = [f"R{i:02d}" for i in range(1, 9)]
URBAN_SHEETS = [f"U{i:02d}" for i in range(1, 20)]
ALL_SHEETS = RURAL_SHEETS + URBAN_SHEETS

# Printed scale on 17"x11" tabloid sheets (ft per inch)
SHEET_SCALE_FT_PER_IN = {
    "INDEX": 1500.0,
    **{s: 500.0 for s in RURAL_SHEETS},
    **{s: 100.0 for s in URBAN_SHEETS},
}
RENDER_DPI = 200


def sheet_pdf_url(sheet: str) -> str:
    if sheet == "R07":
        return "https://millinocket.org/wp-content/uploads/2024/08/Map-R07.pdf"
    if sheet == "INDEX":
        return TAX_MAP_INDEX_URL
    return f"https://millinocket.org/wp-content/uploads/2019/03/Map-{sheet}.pdf"


def sheet_pdf_path(sheet: str) -> str:
    if sheet == "INDEX":
        return TAX_MAP_INDEX_PDF
    return os.path.join(RAW_DIR, f"Map-{sheet}.pdf")


def sheet_png_path(sheet: str) -> str:
    return os.path.join(SHEETS_IMG_DIR, f"{sheet}.png")


def ensure_dirs():
    for d in (
        RAW_DIR,
        REF_DIR,
        WORK_DIR,
        SHEETS_IMG_DIR,
        OUTPUT_DIR,
        PARCELS_BY_SHEET_DIR,
        QA_DIR,
    ):
        os.makedirs(d, exist_ok=True)
