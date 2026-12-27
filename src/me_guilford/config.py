"""Configuration for the Town of Guilford, Maine (Piscataquis County) tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

WEBSITE_URL = "https://townofguilford.com/"
MAPS_PAGE_URL = "https://townofguilford.com/departments/town-office/tax-information/"
COMBINED_PDF_URL = "https://townofguilford.com/wp-content/uploads/Tax_Map_Guilford_combined-1.pdf"
COMMITMENT_URL = "https://townofguilford.com/wp-content/uploads/2025_Guilford_Commitment_Book.pdf"

TOWN_NAME = "Guilford"
TOWN_ZIP = "04443"
STATE_ABBR = "ME"
COUNTY_GEOID = "23021"
COSUBFP = "30095"
COUSUB_FULL = "2302130095"
TAX_YEAR = 2025
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "guilford")
RAW_DIR = os.path.join(DATA_DIR, "raw")
SHEET_DIR = os.path.join(DATA_DIR, "work", "sheets_rect")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "guilford")
QA_DIR = os.path.join(REPO_ROOT, "qa", "guilford")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

COMBINED_PDF = os.path.join(RAW_DIR, "Tax_Map_Guilford_combined-1.pdf")
COMMITMENT_PDF = os.path.join(RAW_DIR, "2025_Guilford_Commitment_Book.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2025.json")

COUSUB_GEO = os.path.join(REF_DIR, "guilford_boundary.geojson")
EDGES_GEO = os.path.join(REF_DIR, "guilford_edges.geojson")
WATER_POLYS_GEO = os.path.join(REF_DIR, "guilford_water_polys.geojson")
NEIGHBORS_GEO = os.path.join(REF_DIR, "neighbors.geojson")

# 20 tax maps inside Tax_Map_Guilford_combined-1.pdf (page 1 is Property Map Index; pages 2..21 are Maps 1..20).
# Native CCITT image is 12000 x ~9620 px placed across 30" x 24" (x=432..2592 pt) -> 400.02 dpi.
NOMINAL_DPI = 400.02

SHEETS = {}
for i in range(1, 21):
    s = str(i)
    if i <= 9:
        kind = "rural"
        scale = 500.0
    elif i <= 16:
        kind = "village"
        scale = 100.0
    elif i <= 19:
        kind = "pond_inset"
        scale = 100.0
    else:
        kind = "inset"
        scale = 200.0
    SHEETS[s] = {
        "page": i + 1,  # 1-indexed PDF page
        "image": f"map_{i:02d}.png",
        "kind": kind,
        "nominal_scale_ft_per_in": scale,
        "nominal_px_per_ft": NOMINAL_DPI / scale,
    }

RURAL_SHEETS = [str(i) for i in range(1, 10)]
VILLAGE_SHEETS = [str(i) for i in range(10, 17)]
POND_SHEETS = [str(i) for i in range(17, 20)]
INSET_SHEETS = [str(i) for i in range(10, 21)]
ALL_SHEETS = [str(i) for i in range(1, 21)]

# 3 rows (North=2 -> South=0) x 3 cols (West=0 -> East=2)
GRID_POS = {
    "7": (2, 0), "8": (2, 1), "9": (2, 2),
    "4": (1, 0), "5": (1, 1), "6": (1, 2),
    "1": (0, 0), "2": (0, 1), "3": (0, 2),
}

# Which sheets have CAI Technologies vector white-out/line revision overlays in the PDF
REVISED_SHEETS = {"1", "2", "3", "4", "6", "7", "11", "12", "19"}

OCR_URL = os.environ.get("OCR_URL", "http://localhost:8000/v1/chat/completions")
OCR_MODEL = os.environ.get("OCR_MODEL", "glm-ocr")

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.guilford_me"


def rect_image_path(sheet: str) -> str:
    return os.path.join(SHEET_DIR, SHEETS[sheet]["image"])


def ensure_dirs():
    for d in (RAW_DIR, SHEET_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
