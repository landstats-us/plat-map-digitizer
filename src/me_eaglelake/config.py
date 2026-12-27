"""Configuration for the Town of Eagle Lake, Maine (Aroostook County) parcel pipeline."""
from __future__ import annotations

import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

TOWN_NAME = "Eagle Lake"
STATE_ABBR = "ME"
COUNTY_NAME = "Aroostook"
COUNTY_GEOID = "23003"
COUSUBFP = "19420"
COSBIDFP = "2300319420"
PARCEL_ZIP = "04739"
TOWN_ACRES_REF = 25269.4
KMZ_YEAR = 2024

WEBSITE_URL = "https://www.townofeaglelake.org/"
ASSESSORS_URL = "https://www.townofeaglelake.org/assessors-office/"
TAX_MAPS_URL = "https://www.townofeaglelake.org/tax-maps/"
TAX_CARDS_URL = "https://www.townofeaglelake.org/property-tax-cards/"
KMZ_URL = (
    "https://e830e27b-e31b-4953-af10-b1800a879538.filesusr.com/ugd/"
    "987e43_747bc7779f504498808b44fcd1cdb6e0.kmz?dn=EagleLakeParcels2024.kmz"
)
TAX_CARD_BASE_URL = "https://storage.googleapis.com/juniper-media-library/584/2026/04/"
TAX_CARD_FILES = (
    "A-E.pdf",
    "F-J.pdf",
    "K-M.pdf",
    "N-Q.pdf",
    "R-S.pdf",
    "T-V.pdf",
    "W-Z.pdf",
)
MAP_INDEX_URL = TAX_CARD_BASE_URL + "Map%20Index.pdf"

DATA_DIR = os.path.join(REPO_ROOT, "data", "eaglelake")
RAW_DIR = os.path.join(DATA_DIR, "raw")
KMZ_PATH = os.path.join(RAW_DIR, "EagleLakeParcels2024.kmz")
MAP_INDEX_PDF = os.path.join(RAW_DIR, "Map_Index.pdf")
TAX_CARD_PATHS = [os.path.join(RAW_DIR, fn) for fn in TAX_CARD_FILES]

REF_DIR = os.path.join(DATA_DIR, "reference")
COUSUB_GEO = os.path.join(REF_DIR, "eaglelake_boundary.geojson")

OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "eaglelake")
TAX_CARDS_JSON = os.path.join(OUTPUT_DIR, "tax_cards.json")
RAW_PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels_raw.geojsonl")
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")

QA_DIR = os.path.join(REPO_ROOT, "qa", "eaglelake")
VALIDATION_JSON = os.path.join(QA_DIR, "validation_report.json")
QA_PLOT_PNG = os.path.join(QA_DIR, "final_parcels_vs_tiger.png")

DB_TABLE = "acquire.eaglelake_me"
UTM_EPSG = "EPSG:26919"
SQ_M_PER_ACRE = 4046.8564224


def ensure_dirs() -> None:
    for d in (DATA_DIR, RAW_DIR, REF_DIR, OUTPUT_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
