"""Configuration for the Town of Willimantic, Maine (Piscataquis County) tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

WEBSITE_URL = "https://www.willimanticme.com/"
SOURCE_URL = "http://hamlinassociatesinc.com/Willimantic/ListFilesvb.aspx"
MAPS_BASE_URL = "http://hamlinassociatesinc.com/Willimantic/Maps/"
COMMITMENT_URL = "http://hamlinassociatesinc.com/Willimantic/Docs/ValuationBook.PDF"

TOWN_NAME = "Willimantic"
TOWN_ZIP = "04443"
STATE_ABBR = "ME"
COUNTY_GEOID = "23021"
COSUBFP = "85710"
COUSUB_FULL = "2302185710"
TAX_YEAR = 2026
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "willimantic")
RAW_DIR = os.path.join(DATA_DIR, "raw")
RAW_MAPS_DIR = os.path.join(RAW_DIR, "maps")
RAW_ROLL_DIR = os.path.join(RAW_DIR, "roll")
IMG_DIR = os.path.join(DATA_DIR, "images")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "willimantic")
QA_DIR = os.path.join(REPO_ROOT, "qa", "willimantic")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

COMMITMENT_PDF = os.path.join(RAW_ROLL_DIR, "ValuationBook.PDF")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "willimantic_boundary.geojson")
EDGES_GEO = os.path.join(REF_DIR, "willimantic_edges.geojson")
WATER_POLYS_GEO = os.path.join(REF_DIR, "willimantic_water_polys.geojson")
NEIGHBORS_GEO = os.path.join(REF_DIR, "neighbors.geojson")

# 27 tax map sheets + Index (James W. Sewall Company, 1990 base, 300 dpi 10800x7200 1-bit CCITT)
# Maps 1-18: rural 3x6 grid at 1"=400' (0.750 px/ft). Note MAP 18 uses MAP_18_space.pdf (300 dpi).
# Maps 19-27: shoreline/detail blow-ups (scales confirmed from title_blocks.png).
SHEETS = {
    **{
        str(i): {
            "page": 1,
            "pdf": "MAP_18_space.pdf" if i == 18 else f"MAP_{i:02d}.pdf",
            "url": f"{MAPS_BASE_URL}MAP%2018%20.pdf" if i == 18 else f"{MAPS_BASE_URL}MAP%20{i:02d}.pdf",
            "image": f"map_{i}.png",
            "kind": "rural",
            "nominal_scale_ft_per_in": 400.0,
        }
        for i in range(1, 19)
    },
    **{
        str(i): {
            "page": 1,
            "pdf": f"MAP_{i:02d}.pdf",
            "url": f"{MAPS_BASE_URL}MAP%20{i:02d}.pdf",
            "image": f"map_{i}.png",
            "kind": "detail",
            "nominal_scale_ft_per_in": 200.0,
        }
        for i in range(19, 28)
    },
}
INDEX_IMAGE = os.path.join(IMG_DIR, "index_2.png")
RURAL_SHEETS = [str(i) for i in range(1, 19)]
DETAIL_SHEETS = [str(i) for i in range(19, 28)]
ALL_SHEETS = RURAL_SHEETS + DETAIL_SHEETS

# 6x3 grid in north-up orientation (row 0=South/Guilford, row 5=North/Elliotsville; col 0=West/Monson, col 2=East/Bowerbank)
GRID_POS = {
    "1": (0, 0), "2": (0, 1), "3": (0, 2),
    "4": (1, 0), "5": (1, 1), "6": (1, 2),
    "7": (2, 0), "8": (2, 1), "9": (2, 2),
    "10": (3, 0), "11": (3, 1), "12": (3, 2),
    "13": (4, 0), "14": (4, 1), "15": (4, 2),
    "16": (5, 0), "17": (5, 1), "18": (5, 2),
}

INK_THRESH = 165
MIN_PARCEL_FT2_RURAL = 2500.0    # ~0.057 ac
MIN_PARCEL_FT2_DETAIL = 800.0    # ~0.018 ac

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.willimantic_me"


def raw_image_path(sheet: str) -> str:
    return os.path.join(IMG_DIR, SHEETS[sheet]["image"])


def ensure_dirs():
    for d in (RAW_DIR, RAW_MAPS_DIR, RAW_ROLL_DIR, IMG_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
