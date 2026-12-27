"""Configuration for the Town of Swanville, Maine (Waldo County) parcel pipeline."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://www.swanvillemaine.org/swanville-tax-maps"
PORTAL_URL = "https://www.maineassessment.com/swanville"
KMZ_URL = (
    "https://4a1b1e2a-906f-4969-8e26-d6a9ca3c78df.filesusr.com/ugd/"
    "85f57f_2fd9b2599a04495683e18d5127361db5.kmz?dn=SwanvilleParcelsApril%202025.kmz"
)

TOWN_NAME = "Swanville"
STATE_ABBR = "ME"
COUNTY_GEOID = "23027"
COUSUBFP = "75525"
PARCEL_ZIP = "04915"
TAX_YEAR = 2025

DATA_DIR = os.path.join(REPO_ROOT, "data", "swanville")
KMZ_PATH = os.path.join(DATA_DIR, "SwanvilleParcelsApril2025.kmz")
REF_DIR = os.path.join(DATA_DIR, "reference")
COUSUB_GEO = os.path.join(REF_DIR, "swanville_boundary.geojson")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "swanville")
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
VALIDATION_JSON = os.path.join(OUTPUT_DIR, "validation_report.json")
QA_DIR = os.path.join(REPO_ROOT, "qa", "swanville")
DB_TABLE = "acquire.swanville_me"


def ensure_dirs():
    for d in (DATA_DIR, REF_DIR, OUTPUT_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
