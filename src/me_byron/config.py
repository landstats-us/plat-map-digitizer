"""Configuration for the Town of Byron, Maine plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://jeodonnell.com/services/digital-map-samples/"
INDEX_PDF_URL = "https://jeodonnell.com/wp-content/uploads/2024/03/Byron2023-Index.pdf"
MAP18_PDF_URL = "https://jeodonnell.com/wp-content/uploads/2024/03/Byron2023-Map18.pdf"
MAP001_PDF_URL = "https://jeodonnell.com/wp-content/uploads/2016/03/Byron-Map001.pdf"
OVERALL_PDF_URL = "https://jeodonnell.com/wp-content/uploads/2016/03/Byron-Overall.pdf"
KERSEYRE_PDF_URL = "http://www.kerseyre.com/docs/realestate/Byron-1642-tax-maps.pdf"

TOWN_NAME = "Byron"
STATE_ABBR = "ME"
COUNTY_GEOID = "23017"
COSUBFP = "2301709550"
TOWN_AC_REF = 33639.1
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "byron")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "byron")
QA_DIR = os.path.join(REPO_ROOT, "qa", "byron")

COUSUB_GEO = os.path.join(REF_DIR, "byron_boundary.geojson")
INDEX_PDF = os.path.join(RAW_DIR, "Byron2023-Index.pdf")
MAP18_PDF = os.path.join(RAW_DIR, "Byron2023-Map18.pdf")
MAP001_PDF = os.path.join(RAW_DIR, "Byron-Map001.pdf")
OVERALL_PDF = os.path.join(RAW_DIR, "Byron-Overall.pdf")
KERSEYRE_PDF = os.path.join(RAW_DIR, "Byron-1642-tax-maps.pdf")

ALL_SHEETS = [str(i) for i in range(1, 19)]
LABELED_SHEETS = {"1": MAP001_PDF, "18": MAP18_PDF}

# Intermediate and output artifacts
GEOREF_JSON = os.path.join(WORK_DIR, "georef.json")
INLINE_LABELS_JSON = os.path.join(WORK_DIR, "inline_labels.json")
RAW_PARCELS_GEOJSONL = os.path.join(WORK_DIR, "raw_parcels.geojsonl")
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.byron_me"


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
