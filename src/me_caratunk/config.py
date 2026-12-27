"""Configuration for the Town of Caratunk, Maine (Somerset County) parcel pipeline."""
from __future__ import annotations

import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

TOWN_NAME = "Caratunk"
STATE_ABBR = "ME"
COUNTY_NAME = "Somerset"
COUNTY_GEOID = "23025"
COUSUBFP = "10495"
COSBIDFP = "2302510495"
PARCEL_ZIP = "04925"
TOWN_ACRES_REF = 35368.7
TAX_YEAR = 2025

WEBSITE_URL = "https://caratunkmaine.gov/"
PORTAL_URL = "https://www.maineassessment.com/caratunk"
KMZ_URL = (
    "https://4a1b1e2a-906f-4969-8e26-d6a9ca3c78df.filesusr.com/ugd/"
    "85f57f_a92f364d3b764b67b2c1d7b81b5b617a.kmz?dn=CaratunkParcels.kmz"
)
COMMITMENT_XLS_URL = (
    "https://www.maineassessment.com/_files/ugd/"
    "85f57f_d1264dc9200246f1bac8f39c0b60972b.xls?dn=Caratunk%202025%20Committment.xls"
)
MAP_INDEX_URL = (
    "https://www.maineassessment.com/_files/ugd/"
    "85f57f_8cd09f2d5a6249069595db6bf3bf20d1.pdf"
)

DATA_DIR = os.path.join(REPO_ROOT, "data", "caratunk")
RAW_DIR = os.path.join(DATA_DIR, "raw")
KMZ_PATH = os.path.join(RAW_DIR, "CaratunkParcels.kmz")
COMMITMENT_XLS = os.path.join(RAW_DIR, "Caratunk_2025_Commitment.xls")
MAP_INDEX_PDF = os.path.join(RAW_DIR, "Map_Index.pdf")

REF_DIR = os.path.join(DATA_DIR, "reference")
COUSUB_GEO = os.path.join(REF_DIR, "caratunk_boundary.geojson")

OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "caratunk")
TAX_ROLL_JSON = os.path.join(OUTPUT_DIR, "tax_roll_2025.json")
RAW_PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels_raw.geojsonl")
CONTEXT_LAYERS_GEOJSONL = os.path.join(OUTPUT_DIR, "context_layers.geojsonl")
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")

QA_DIR = os.path.join(REPO_ROOT, "qa", "caratunk")
VALIDATION_JSON = os.path.join(QA_DIR, "validation_report.json")
QA_PLOT_PNG = os.path.join(QA_DIR, "final_parcels_vs_tiger.png")

DB_TABLE = "acquire.caratunk_me"
UTM_EPSG = "EPSG:26919"
SQ_M_PER_ACRE = 4046.8564224


def ensure_dirs() -> None:
    for d in (DATA_DIR, RAW_DIR, REF_DIR, OUTPUT_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
