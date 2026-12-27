"""Configuration for the Town of Shirley, Maine (Piscataquis County) tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

WEBSITE_URL = "https://shirleymaine.org/"
TAXES_PAGE_URL = "https://shirleymaine.org/taxes/"
MAPS_PDF_URL = "https://shirleymaine.org/wp-content/uploads/2023/09/Tax-Maps-Combined.pdf"
MAP_PDF_URLS = {
    str(i): f"https://shirleymaine.org/wp-content/uploads/2023/09/Tax-Map-{i}.pdf"
    for i in range(1, 12)
}
COMMITMENT_URL = "https://shirleymaine.org/wp-content/uploads/2025/09/CommitmentBook-2025.pdf"

TOWN_NAME = "Shirley"
TOWN_ZIP = "04485"
STATE_ABBR = "ME"
COUNTY_GEOID = "23021"
COSUBFP = "68140"
COUSUB_FULL = "2302168140"
TAX_YEAR = 2025
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "shirley")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PAGES_DIR = os.path.join(DATA_DIR, "pages")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "shirley")
QA_DIR = os.path.join(REPO_ROOT, "qa", "shirley")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

COMMITMENT_PDF = os.path.join(RAW_DIR, "CommitmentBook-2025.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2025.json")

COUSUB_GEO = os.path.join(REF_DIR, "shirley_boundary.geojson")
EDGES_GEO = os.path.join(REF_DIR, "shirley_edges.geojson")
NEIGHBORS_GEO = os.path.join(REF_DIR, "neighbors.geojson")

# 11 James W. Sewall Company tax-map sheets (Apr 01, 2007), scanned at 300 dpi (2550x3300 JPEG).
# Note: Map 2 is rotated 90° CCW relative to upright; all other sheets are rotated 90° CW.
# Base sheets 1-4: 1 inch = 1000± feet (4 quadrants covering entire town).
# Rural/corridor insets 5-9: 1 inch = 500± feet.
# Village detail insets 10-11: 1 inch = 100± feet (Shirley Mills & Shirley Corner).
SHEETS = {
    "1":  {"page": 1,  "kind": "base",    "rot_deg_pil": -90, "nominal_ft_per_in": 1000.0},
    "2":  {"page": 2,  "kind": "base",    "rot_deg_pil":  90, "nominal_ft_per_in": 1000.0},
    "3":  {"page": 3,  "kind": "base",    "rot_deg_pil": -90, "nominal_ft_per_in": 1000.0},
    "4":  {"page": 4,  "kind": "base",    "rot_deg_pil": -90, "nominal_ft_per_in": 1000.0},
    "5":  {"page": 5,  "kind": "inset",   "rot_deg_pil": -90, "nominal_ft_per_in": 500.0},
    "6":  {"page": 6,  "kind": "inset",   "rot_deg_pil": -90, "nominal_ft_per_in": 500.0},
    "7":  {"page": 7,  "kind": "inset",   "rot_deg_pil": -90, "nominal_ft_per_in": 500.0},
    "8":  {"page": 8,  "kind": "inset",   "rot_deg_pil": -90, "nominal_ft_per_in": 500.0},
    "9":  {"page": 9,  "kind": "inset",   "rot_deg_pil": -90, "nominal_ft_per_in": 500.0},
    "10": {"page": 10, "kind": "village", "rot_deg_pil": -90, "nominal_ft_per_in": 100.0},
    "11": {"page": 11, "kind": "village", "rot_deg_pil": -90, "nominal_ft_per_in": 100.0},
}

BASE_SHEETS = ["1", "2", "3", "4"]
INSET_SHEETS = ["5", "6", "7", "8", "9"]
VILLAGE_SHEETS = ["10", "11"]
ALL_SHEETS = BASE_SHEETS + INSET_SHEETS + VILLAGE_SHEETS

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.shirley_me"


def ensure_dirs():
    for d in (RAW_DIR, PAGES_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
