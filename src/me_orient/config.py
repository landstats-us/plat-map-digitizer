"""Configuration for the Town of Orient, Maine (Aroostook County) plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

OFFICIAL_WEBSITE = "https://townofweston.net/"
SOURCE_URL = "https://townofweston.net/orient-tax-maps/"
COMMITMENT_URL = "https://townofweston.net/wp-content/uploads/2026/10/Orient-26-Commitment-Book.pdf"
COMMITMENT_2025_URL = "http://townofweston.net/wp-content/uploads/2025/10/Orient-Commitment-Book-2025.pdf"

TOWN_NAME = "Orient"
STATE_ABBR = "ME"
COUNTY_GEOID = "23003"
COUSUB_FULL = "2300355435"
TOWN_ACRES_REF = 24079.8
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DB_TABLE = "acquire.orient_me"

DATA_DIR = os.path.join(REPO_ROOT, "data", "orient")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
INTER_DIR = os.path.join(DATA_DIR, "intermediate")
SHEETS_IMG_DIR = os.path.join(INTER_DIR, "sheets")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "orient")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
QA_DIR = os.path.join(REPO_ROOT, "qa", "orient")

COMMITMENT_PDF = os.path.join(RAW_DIR, "Orient-26-Commitment-Book.pdf")
TAX_ROLL_JSON = os.path.join(INTER_DIR, "tax_roll_2026.json")

BOUNDARY_GEO = os.path.join(REF_DIR, "orient_boundary.geojson")
NEIGHBORS_GEO = os.path.join(REF_DIR, "orient_neighbors.geojson")
SEC_ROADS_GEO = os.path.join(REF_DIR, "orient_sec_roads.geojson")
LOCAL_ROADS_GEO = os.path.join(REF_DIR, "orient_local_roads.geojson")
WATER_AREA_GEO = os.path.join(REF_DIR, "orient_water_area.geojson")
HYDRO_LINEAR_GEO = os.path.join(REF_DIR, "orient_hydro_linear.geojson")
NHD_WATERBODY_GEO = os.path.join(REF_DIR, "orient_nhd_waterbody.geojson")
NHD_FLOWLINES_GEO = os.path.join(REF_DIR, "orient_nhd_flowlines.geojson")

GEOREF_JSON = os.path.join(INTER_DIR, "sheet_transforms.json")
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "orient_parcels.geojsonl")
PARCELS_GEOJSON = os.path.join(OUTPUT_DIR, "orient_parcels.geojson")
VALIDATION_JSON = os.path.join(QA_DIR, "validation_report.json")

UPLOAD_BASE = "http://townofweston.net/wp-content/uploads/2025/11"

SHEET_FILES = {
    "01": "Tax-Map-1-2.pdf",
    "02": "Tax-Map-2.pdf",
    "03": "Tax-Map-3.pdf",
    "04": "Tax-Map-4.pdf",
    "05": "Tax-Map-5.pdf",
    "06": "Tax-Map-6.pdf",
    "07": "Tax-Map-7.pdf",
    "08": "Tax-Map-8.pdf",
    "09": "Tax-Map-9.pdf",
    "10": "Tax-Map-10.pdf",
    "11": "Tax-Map-11.pdf",
    "12": "Tax-Map-12.pdf",
    "13": "Tax-Map-13.pdf",
    "14": "Tax-Map-14.pdf",
    "15": "Tax-Map-15.pdf",
    "16": "Tax-Map16.pdf",
    "17": "Tax-Map-17.pdf",
    "18": "Tax-Map-18.pdf",
    "19": "Tax-Map-19.pdf",
}

ALL_SHEETS = [f"{i:02d}" for i in range(1, 20)]

# Nominal scales read from title blocks (feet per inch on 17x11 reduced sheet — verify empirically during georef)
SHEETS = {
    s: {
        "map_num": str(int(s)),
        "pdf": SHEET_FILES[s],
        "url": f"{UPLOAD_BASE}/{SHEET_FILES[s]}",
        "kind": "town_base" if s == "01" else ("rural" if int(s) <= 7 else "lake_inset"),
        "nominal_ft_per_in": 2000.0 if s == "01" else (400.0 if int(s) <= 7 else 100.0),
    }
    for s in ALL_SHEETS
}

# Inset hierarchy: lake insets (08-19) supersede rural sheets (02-07), which supersede town base (01).
SHEET_PRIORITY = (
    [f"{i:02d}" for i in range(8, 20)]
    + [f"{i:02d}" for i in range(2, 8)]
    + ["01"]
)

OCR_URL = "http://localhost:8000/v1/chat/completions"
OCR_MODEL = "glm-ocr"
OCR_WORKERS = 4
