"""Configuration for the Town of Canaan, Maine plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

TOWN_NAME = "Canaan"
STATE_ABBR = "ME"
COUNTY_GEOID = "23025"
COSUBFP = "2302509935"
TOWN_ACRES_REF = 26939.92  # TIGER public.scratch_me_cousub in EPSG:26919

WEBSITE_URL = "https://www.townofcanaan.com"
SOURCE_URL = "https://www.townofcanaan.com/1207/Property-Taxes"
MAPS_PDF_URL = "https://www.townofcanaan.com/DocumentCenter/View/326"
INDEX_PDF_URL = "https://www.townofcanaan.com/DocumentCenter/View/327"
COMMITMENT_URL = "https://www.townofcanaan.com/DocumentCenter/View/405/2026-RE-Commitment-Book-"

M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)
M2_PER_ACRE = 4046.8564224

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "canaan")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "canaan")
SHEETS_OUT_DIR = os.path.join(OUTPUT_DIR, "sheets")
QA_DIR = os.path.join(REPO_ROOT, "qa", "canaan")

MAPS_PDF_PATH = os.path.join(RAW_DIR, "tax_maps_full.pdf")
INDEX_PDF_PATH = os.path.join(RAW_DIR, "tax_map_index.pdf")
COMMITMENT_PDF_PATH = os.path.join(RAW_DIR, "commitment_2026.pdf")
BOUNDARY_GEOJSON = os.path.join(REF_DIR, "canaan_boundary.geojson")
TIGER_REF_DIR = REF_DIR
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")
INDEX_GEOREF_JSON = os.path.join(REF_DIR, "index_georef.json")
SHEET_BOUNDS_GEOJSON = os.path.join(REF_DIR, "sheet_boundaries.geojson")
SHEET_TRANSFORMS_JSON = os.path.join(WORK_DIR, "sheet_transforms.json")
SHEETS_RAW_DIR = os.path.join(WORK_DIR, "sheets_raw")
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")

DB_TABLE = "acquire.canaan_me"

INDEX_PAGE_1 = 2   # Canaan Tax Map Index 1 (1"=1320')
INDEX_PAGE_ALL = 5 # Canaan Tax Map Index All (1"=2640')

# (sheet_id, map_code, page_no_1based, nominal_ft_per_in, priority)
# priority 2 = village / enlarged inset sheets that override rural priority 1
SHEETS = [
    ("U1",  "U1",  6,  100.0, 2),
    ("U2",  "U2",  7,  100.0, 2),
    ("U3",  "U3",  8,  100.0, 2),
    ("U4",  "U4",  9,  500.0, 2),
    ("01",  "1",   10, 500.0, 1),
    ("01A", "1A",  11, 100.0, 2),
    ("02",  "2",   12, 500.0, 1),
    ("03",  "3",   13, 500.0, 1),
    ("04",  "4",   14, 500.0, 1),
    ("04A", "4A",  15, 100.0, 2),
    ("05",  "5",   16, 500.0, 1),
    ("06",  "6",   17, 500.0, 1),
    ("07",  "7",   18, 500.0, 1),
    ("07A", "7A",  19, 100.0, 2),
    ("08",  "8",   20, 500.0, 1),
    ("08A", "8A",  21, 100.0, 2),
    ("08B", "8B",  22, 100.0, 2),
    ("09",  "9",   23, 500.0, 1),
    ("10",  "10",  24, 500.0, 1),
    ("10A", "10A", 25, 100.0, 2),
    ("11",  "11",  26, 500.0, 1),
    ("12",  "12",  27, 500.0, 1),
    ("13",  "13",  28, 500.0, 1),
    ("14",  "14",  29, 500.0, 1),
]

SHEET_BY_ID = {s[0]: {"sheet_id": s[0], "map_code": s[1], "page_no": s[2], "ft_per_in": s[3], "priority": s[4]} for s in SHEETS}
SHEET_IDS = [s[0] for s in SHEETS]

# Interior-hole sliver guard thresholds
HOLE_MIN_AREA_M2 = 200.0
HOLE_MIN_COMPACT = 0.25

# Minimum parcel polygon area in m^2 (~0.02 ac = 81 m^2)
MIN_PARCEL_AREA_M2 = 80.0
