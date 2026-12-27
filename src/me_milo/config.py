"""Configuration for the Town of Milo, Maine (Piscataquis County) parcel pipeline."""
from __future__ import annotations

import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

TOWN_NAME = "Milo"
STATE_ABBR = "ME"
COUNTY_NAME = "Piscataquis"
COUNTY_GEOID = "23021"
COUSUBFP = "46020"
COSBIDFP = "2302146020"
PARCEL_ZIP = "04463"
TOWN_ACRES_REF = 21734.2
TAX_YEAR = 2025

WEBSITE_URL = "https://www.milomaine.org/town-clerk-tax-collector/pages/tax-information"
PORTAL_URL = "https://www.maineassessment.com/milo"
KMZ_URL = (
    "https://4a1b1e2a-906f-4969-8e26-d6a9ca3c78df.filesusr.com/ugd/"
    "85f57f_fb8e8813dca446a8ac48051235e8bc2b.kmz?dn=MiloParcels.kmz"
)
COMMITMENT_ML_URL = (
    "https://www.maineassessment.com/_files/ugd/"
    "85f57f_e202455444ff474098f02adb4e2cf907.pdf"
)
COMMITMENT_AZ_URL = (
    "https://www.maineassessment.com/_files/ugd/"
    "85f57f_6d91e58f87c7463caf2e6074d1b1e988.pdf"
)
TREE_GROWTH_URL = (
    "https://www.maineassessment.com/_files/ugd/"
    "85f57f_bdeca0f551a148f2977e8c2a6754fa8e.pdf"
)
INDEX_MAP_URL = (
    "https://www.maineassessment.com/_files/ugd/"
    "85f57f_6d3e8ea8579f4d4991872c98e009aa79.pdf"
)

DATA_DIR = os.path.join(REPO_ROOT, "data", "milo")
RAW_DIR = os.path.join(DATA_DIR, "raw")
KMZ_PATH = os.path.join(RAW_DIR, "MiloParcels.kmz")
COMMITMENT_ML_PDF = os.path.join(RAW_DIR, "2025_RE_Commitment_ML.pdf")
COMMITMENT_AZ_PDF = os.path.join(RAW_DIR, "2025_RE_Commitment_AZ.pdf")
TREE_GROWTH_PDF = os.path.join(RAW_DIR, "2025_Tree_Growth.pdf")
INDEX_MAP_PDF = os.path.join(RAW_DIR, "Index.pdf")

REF_DIR = os.path.join(DATA_DIR, "reference")
COUSUB_GEO = os.path.join(REF_DIR, "milo_boundary.geojson")

OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "milo")
TAX_ROLL_JSON = os.path.join(OUTPUT_DIR, "tax_roll_2025.json")
RAW_PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels_raw.geojsonl")
CONTEXT_LAYERS_GEOJSONL = os.path.join(OUTPUT_DIR, "context_layers.geojsonl")
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")

QA_DIR = os.path.join(REPO_ROOT, "qa", "milo")
VALIDATION_JSON = os.path.join(QA_DIR, "validation_report.json")
QA_PLOT_PNG = os.path.join(QA_DIR, "final_parcels_vs_tiger.png")

DB_TABLE = "acquire.milo_me"
UTM_EPSG = "EPSG:26919"
SQ_M_PER_ACRE = 4046.8564224


def ensure_dirs() -> None:
    for d in (DATA_DIR, RAW_DIR, REF_DIR, OUTPUT_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
