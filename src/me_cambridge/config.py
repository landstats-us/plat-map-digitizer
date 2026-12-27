"""Configuration for the Town of Cambridge, Maine (Somerset County) tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "http://hamlinassociatesinc.com/cambridge/ListFilesvb.aspx"
MAPS_BASE_URL = "http://hamlinassociatesinc.com/cambridge/Maps/"
COMMITMENT_URL = "http://hamlinassociatesinc.com/cambridge/Docs/ValuationBook.PDF"

TOWN_NAME = "Cambridge"
TOWN_ZIP = "04923"
STATE_ABBR = "ME"
COUNTY_GEOID = "23025"
COSUBFP = "09655"
COUSUB_FULL = "2302509655"
TAX_YEAR = 2026
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "cambridge")
RAW_DIR = os.path.join(DATA_DIR, "raw")
RAW_MAPS_DIR = os.path.join(RAW_DIR, "maps")
RAW_ROLL_DIR = os.path.join(RAW_DIR, "docs")
IMG_DIR = os.path.join(DATA_DIR, "images")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "cambridge")
QA_DIR = os.path.join(REPO_ROOT, "qa", "cambridge")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

COMMITMENT_PDF = os.path.join(RAW_ROLL_DIR, "ValuationBook.PDF")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "cambridge_boundary.geojson")
EDGES_GEO = os.path.join(REF_DIR, "cambridge_edges.geojson")
NEIGHBORS_GEO = os.path.join(REF_DIR, "neighbors.geojson")

# 10 map sheets (North Kennebec Regional Planning Commission & Harold Dowse)
# Maps 1, 3-10: rural 1"=660' (300 dpi -> 0.4545 px/ft)
# Map 2: Cambridge Village / Cambridge Pond blow-up 1"=330' (300 dpi -> 0.9091 px/ft)
SHEETS = {
    str(i): {
        "page": 1,
        "pdf": f"MAP_{i}.pdf",
        "url": f"{MAPS_BASE_URL}MAP%20{i}.pdf",
        "image": f"map_{i}.png",
        "kind": "village" if i == 2 else "rural",
        "nominal_scale_ft_per_in": 330.0 if i == 2 else 660.0,
    }
    for i in range(1, 11)
}
RURAL_SHEETS = [str(i) for i in (1, 3, 4, 5, 6, 7, 8, 9, 10)]
VILLAGE_SHEETS = ["2"]
ALL_SHEETS = RURAL_SHEETS + VILLAGE_SHEETS

# Initial UTM (EPSG:26919) prior centers read directly from tiger_overview.png
SHEET_PRIORS_UTM: dict[str, tuple[float, float]] = {
    "1": (460700.0, 4987600.0),   # NW panhandle bordering Parkman/Wellington
    "2": (462600.0, 4985600.0),   # Cambridge Village / Pond blow-up (1"=330')
    "3": (461500.0, 4984900.0),   # SW wedge bordering Harmony
    "4": (463300.0, 4987900.0),   # North-central bordering Parkman
    "5": (463500.0, 4984800.0),   # South-central + Cambridge Pond + Main Stream
    "6": (466100.0, 4989100.0),   # North-east-central bordering Parkman
    "7": (466300.0, 4987100.0),   # East-central diagonal road
    "8": (466300.0, 4984900.0),   # South-east bordering Ripley along Main Stream
    "9": (469600.0, 4989900.0),   # Far NE corner bordering Parkman/Ripley
    "10": (468400.0, 4987600.0),  # East peninsula along Main Stream bordering Ripley
}

INK_THRESH = 165
MIN_PARCEL_FT2_RURAL = 2500.0
MIN_PARCEL_FT2_VILLAGE = 800.0
CONTAINER_MIN_ENCLOSED = 4

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.cambridge_me"


def raw_image_path(sheet: str) -> str:
    return os.path.join(IMG_DIR, SHEETS[sheet]["image"])


def ensure_dirs():
    for d in (RAW_DIR, RAW_MAPS_DIR, RAW_ROLL_DIR, IMG_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
