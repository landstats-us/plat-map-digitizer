"""Configuration for the Town of Chebeague Island, Maine plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://www.townofchebeagueisland.org/index.asp?SEC=91F203C8-856C-4338-B7CB-B4D32630C656"
MAPS_BASE_URL = (
    "https://www.townofchebeagueisland.org/vertical/sites/"
    "%7B984705D3-C709-4324-9040-19247D095968%7D/uploads"
)
COMMITMENT_PDF_NAME = "RE_COMMITMENT_BOOK2027.pdf"
COMMITMENT_URL = f"{MAPS_BASE_URL}/{COMMITMENT_PDF_NAME}"
CARDS_I09_I11_PDF_NAME = "I09-001_to_I11-003_cards.pdf"
CARDS_I09_I11_URL = f"{MAPS_BASE_URL}/I09-001_to_I11-003.pdf"
INDEX_PNG_NAME = "ToCI_Tax_Map_Index.png"

TOWN_NAME = "Chebeague Island"
STATE_ABBR = "ME"
COUNTY_GEOID = "23005"
COSUBFP = "2300512300"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "chebeagueisland")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "chebeagueisland")
QA_DIR = os.path.join(REPO_ROOT, "qa", "chebeagueisland")

COUSUB_GEO = os.path.join(REF_DIR, "chebeagueisland_boundary.geojson")
COMMITMENT_PDF = os.path.join(RAW_DIR, COMMITMENT_PDF_NAME)
CARDS_I09_I11_PDF = os.path.join(RAW_DIR, CARDS_I09_I11_PDF_NAME)
INDEX_PNG = os.path.join(RAW_DIR, INDEX_PNG_NAME)

# Note: There is no sheet I08 in Chebeague Island's tax map set.
ALL_SHEETS = ["I01", "I02", "I03", "I04", "I05", "I06", "I07", "I09", "I10", "I11"]
SHEETS = {
    s: {
        "page": 1,
        "pdf": f"TaxMaps_11x17_{s}.pdf",
        "url": f"{MAPS_BASE_URL}/TaxMaps_11x17_{s}(1).pdf",
        "map_int": int(s[1:]),
    }
    for s in ALL_SHEETS
}

EXTRACTED_JSON = os.path.join(WORK_DIR, "extracted_raw.json")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2027.json")
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.chebeagueisland_me"


def raw_pdf_path(sheet: str) -> str:
    return os.path.join(RAW_DIR, SHEETS[sheet]["pdf"])


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
