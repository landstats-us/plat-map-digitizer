"""Configuration for the Town of Vienna, Maine plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://viennamaine.org/drupal-54/"
PDF_URL = "https://viennamaine.org/sites/default/files/taxmaps/Vienna_Tax_Maps_20260401_rev_26.2.pdf"
PDF_NAME = "Vienna_Tax_Maps_20260401_rev_26.2.pdf"
COMMITMENT_URL = "https://viennamaine.org/sites/default/files/clerk/2018_Tax_Committment_Book.pdf"
COMMITMENT_PDF_NAME = "2018_Tax_Committment_Book.pdf"

TOWN_NAME = "Vienna"
STATE_ABBR = "ME"
COUNTY_GEOID = "23011"
COSUBFP = "2301179025"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "vienna")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
RAW_PAGES_DIR = os.path.join(WORK_DIR, "raw_pages")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "vienna")
QA_DIR = os.path.join(REPO_ROOT, "qa", "vienna")

TAX_MAPS_PDF = os.path.join(RAW_DIR, PDF_NAME)
COMMITMENT_PDF = os.path.join(RAW_DIR, COMMITMENT_PDF_NAME)

COUSUB_GEO = os.path.join(REF_DIR, "vienna_boundary.geojson")
ROADS_GEO = os.path.join(REF_DIR, "vienna_roads.geojson")
WATER_GEO = os.path.join(REF_DIR, "vienna_water.geojson")
ADDRESSES_GEO = os.path.join(REF_DIR, "vienna_addresses.geojson")

# Map panels (PDF page 1 is index; Map 5 is split into 5A and 5B; Map 9 has main + Egypt Pond insert)
ALL_MAPS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "11"]
ALL_PANELS = ["2", "3", "4", "5A", "5B", "6", "7", "8", "9", "9I", "10", "11"]

# Map panel -> PDF page (1-indexed), tax map number string, expected scale (ft/in on 36x24" sheet)
# Embedded images are 5400x3600 px on 36x24" pages => 150.0 dpi
IMAGE_DPI = 150.0
PANELS = {
    "2":  {"page": 2,  "map": "2",  "scale_ft_per_in": 400.0},
    "3":  {"page": 3,  "map": "3",  "scale_ft_per_in": 400.0},
    "4":  {"page": 4,  "map": "4",  "scale_ft_per_in": 400.0},
    "5A": {"page": 5,  "map": "5",  "scale_ft_per_in": 400.0},
    "5B": {"page": 5,  "map": "5",  "scale_ft_per_in": 400.0},
    "6":  {"page": 6,  "map": "6",  "scale_ft_per_in": 400.0},
    "7":  {"page": 7,  "map": "7",  "scale_ft_per_in": 400.0},
    "8":  {"page": 8,  "map": "8",  "scale_ft_per_in": 400.0},
    "9":  {"page": 9,  "map": "9",  "scale_ft_per_in": 400.0},
    "9I": {"page": 9,  "map": "9",  "scale_ft_per_in": 400.0},
    "10": {"page": 10, "map": "10", "scale_ft_per_in": 400.0},
    "11": {"page": 11, "map": "11", "scale_ft_per_in": 400.0},
}

# Vectorization defaults (tuned for 150 dpi black-and-white York Hill Surveying sheets)
MIN_PARCEL_FT2 = 2500.0
ROAD_SLIVER_HALFWIDTH_FT = 28.0
ROAD_NARROW_HALFWIDTH_FT = 48.0
ROAD_NARROW_COMPACT = 0.22
CONTAINER_MIN_ENCLOSED = 4

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.vienna_me"


def raw_page_path(page_num: int) -> str:
    return os.path.join(RAW_PAGES_DIR, f"page_{page_num:02d}.png")


def panel_image_path(panel: str) -> str:
    return raw_page_path(PANELS[panel]["page"])


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, RAW_PAGES_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
