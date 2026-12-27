"""Configuration for the Town of Oakfield, Maine (Aroostook County) tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

WEBSITE_URL = "https://www.oakfieldme.org/"
MAPS_PAGE_URL = "https://www.oakfieldme.org/online-forms"
COMMITMENT_PAGE_URL = "https://www.oakfieldme.org/index.asp?SEC=8C25C788-A16D-4B56-ADAC-981FED3FA5F1"
COMMITMENT_URL = (
    "https://www.oakfieldme.org/vertical/sites/"
    "%7BD2794B8C-60B4-4246-A7A2-B97C2A034DA9%7D/uploads/2020taxcommitt.pdf"
)

TOWN_NAME = "Oakfield"
TOWN_ZIP = "04763"
STATE_ABBR = "ME"
COUNTY_GEOID = "23003"
COSUBFP = "54385"
COUSUB_FULL = "2300354385"
TAX_YEAR = 2020
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "oakfield")
RAW_DIR = os.path.join(DATA_DIR, "raw")
RAW_MAPS_DIR = os.path.join(RAW_DIR, "tax_maps")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
SHEET_DIR = os.path.join(WORK_DIR, "sheets_rect")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "oakfield")
QA_DIR = os.path.join(REPO_ROOT, "qa", "oakfield")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

INDEX_PDF = os.path.join(RAW_MAPS_DIR, "TaxMapIndex.pdf")
COMMITMENT_PDF = os.path.join(RAW_DIR, "2020taxcommitt.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2020.json")

COUSUB_GEO = os.path.join(REF_DIR, "oakfield_boundary.geojson")
EDGES_GEO = os.path.join(REF_DIR, "oakfield_edges.geojson")
WATER_POLYS_GEO = os.path.join(REF_DIR, "oakfield_water_polys.geojson")
NEIGHBORS_GEO = os.path.join(REF_DIR, "neighbors.geojson")

# 27 downloadable tax map PDFs from https://www.oakfieldme.org/online-forms
# Note: Tax Map 09 (east edge, Meduxnekeag Lake) is absent from the town website.
SHEET_FILES: dict[str, tuple[str, str]] = {
    "1": ("Tax_Map_01.pdf", "https://www.oakfieldme.org/uploads/dm/11562/Tax_Map_01"),
    "2": ("Tax_Map_02.pdf", "https://www.oakfieldme.org/uploads/dm/11563/Tax_Map_02"),
    "3": ("Tax_Map_03.pdf", "https://www.oakfieldme.org/uploads/dm/11564/Tax_Map_03"),
    "4": ("Tax_Map_04.pdf", "https://www.oakfieldme.org/uploads/dm/11565/Tax_Map_04"),
    "5": ("Tax_Map_05.pdf", "https://www.oakfieldme.org/uploads/dm/11566/Tax_Map_05"),
    "6": ("Tax_Map_06.pdf", "https://www.oakfieldme.org/uploads/dm/11567/Tax_Map_06"),
    "7": ("Tax_Map_07.pdf", "https://www.oakfieldme.org/uploads/dm/11568/Tax_Map_07"),
    "8": ("Tax_Map_08.pdf", "https://www.oakfieldme.org/uploads/dm/11569/Tax_Map_08"),
    "10": ("Tax_Map_10.pdf", "https://www.oakfieldme.org/uploads/dm/11570/Tax_Map_10"),
    "11": ("Tax_Map_11.pdf", "https://www.oakfieldme.org/uploads/dm/11571/Tax_Map_11"),
    "12": ("Tax_Map_12.pdf", "https://www.oakfieldme.org/uploads/dm/11572/Tax_Map_12"),
    "13": ("Tax_Map_13.pdf", "https://www.oakfieldme.org/uploads/dm/11573/Tax_Map_13"),
    "13A": ("Tax_Map_13a.pdf", "https://www.oakfieldme.org/uploads/dm/11574/Tax_Map_13a"),
    "14": ("Tax_Map_14.pdf", "https://www.oakfieldme.org/uploads/dm/11575/Tax_Map_14"),
    "15": ("Tax_Map_15.pdf", "https://www.oakfieldme.org/uploads/dm/11576/Tax_Map_15"),
    "16": ("Tax_Map_16.pdf", "https://www.oakfieldme.org/uploads/dm/11577/Tax_Map_16"),
    "16A": ("Tax_Map_16a.pdf", "https://www.oakfieldme.org/uploads/dm/11578/Tax_Map_16a"),
    "17": ("Tax_Map_17.pdf", "https://www.oakfieldme.org/uploads/dm/11579/Tax_Map_17"),
    "18": ("Tax_Map_18.pdf", "https://www.oakfieldme.org/uploads/dm/11580/Tax_Map_18"),
    "19": ("Tax_Map_19.pdf", "https://www.oakfieldme.org/uploads/dm/11581/Tax_Map_19"),
    "20": ("Tax_Map_20.pdf", "https://www.oakfieldme.org/uploads/dm/11582/Tax_Map_20"),
    "21": ("Tax_Map_21.pdf", "https://www.oakfieldme.org/uploads/dm/11583/Tax_Map_21"),
    "22": ("Tax_Map_22.pdf", "https://www.oakfieldme.org/uploads/dm/11584/Tax_Map_22"),
    "23": ("Tax_Map_23.pdf", "https://www.oakfieldme.org/uploads/dm/11585/Tax_Map_23"),
    "23A": ("Tax_Map_23a.pdf", "https://www.oakfieldme.org/uploads/dm/11586/Tax_Map_23a"),
    "24": ("Tax_Map_24.pdf", "https://www.oakfieldme.org/uploads/dm/11587/Tax_Map_24"),
    "25": ("Tax_Map_25.pdf", "https://www.oakfieldme.org/uploads/dm/11588/Tax_Map_25"),
}

ALL_SHEETS = list(SHEET_FILES.keys())
RURAL_SHEETS = ["1", "2", "3", "4", "5", "6", "7", "8", "10", "11", "12"]
VILLAGE_SHEETS = ["14", "15", "16", "16A", "17", "18", "19", "20", "21"]
LAKE_SKITACOOK_SHEETS = ["13", "13A"]
LAKE_SPAULDING_SHEETS = ["22", "23", "23A"]
LAKE_TIMONEY_SHEETS = ["24", "25"]
INSET_SHEETS = LAKE_SKITACOOK_SHEETS + VILLAGE_SHEETS + LAKE_SPAULDING_SHEETS + LAKE_TIMONEY_SHEETS

# 3 cols (W=0..E=2) x 4 rows (S=0..N=3) grid for rural sheets (Map 9 at (2, 2) missing online)
GRID_POS = {
    "10": (3, 0), "11": (3, 1), "12": (3, 2),
    "7":  (2, 0), "8":  (2, 1), # "9": (2, 2) missing PDF
    "4":  (1, 0), "5":  (1, 1), "6":  (1, 2),
    "1":  (0, 0), "2":  (0, 1), "3":  (0, 2),
}

# Embedded grayscale JPEG scan resolution: ~4706x3702 px at 150 dpi
NOMINAL_DPI = 150.0

SHEETS: dict[str, dict] = {}
for idx_s, s in enumerate(ALL_SHEETS, 1):
    fname, url = SHEET_FILES[s]
    if s in RURAL_SHEETS:
        kind = "rural"
        scale = 500.0
    elif s in VILLAGE_SHEETS:
        kind = "village"
        scale = 100.0
    else:
        kind = "lake_inset"
        scale = 100.0
    SHEETS[s] = {
        "index": idx_s,
        "pdf": os.path.join(RAW_MAPS_DIR, fname),
        "url": url,
        "image": f"map_{s.lower()}.png",
        "kind": kind,
        "nominal_scale_ft_per_in": scale,
        "nominal_px_per_ft": NOMINAL_DPI / scale,
    }

OCR_URL = os.environ.get("OCR_URL", "http://localhost:8000/v1/chat/completions")
OCR_MODEL = os.environ.get("OCR_MODEL", "glm-ocr")

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.oakfield_me"


def rect_image_path(sheet: str) -> str:
    return os.path.join(SHEET_DIR, SHEETS[sheet]["image"])


def ensure_dirs():
    for d in (RAW_DIR, RAW_MAPS_DIR, SHEET_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
