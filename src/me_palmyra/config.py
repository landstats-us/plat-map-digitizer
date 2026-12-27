"""Configuration for the Town of Palmyra, Maine (Somerset County) parcel pipeline."""
from __future__ import annotations

import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

TOWN_NAME = "Palmyra"
STATE_ABBR = "ME"
COUNTY_NAME = "Somerset"
COUNTY_GEOID = "23025"
COUSUBFP = "56520"
COSBIDFP = "2302556520"
PARCEL_ZIP = "04965"
TOWN_ACRES_REF = 26520.2
TAX_YEAR = 2026
MILL_RATE = 11.700

WEBSITE_URL = "https://palmyratown.org/tax_and_assessing.php"
PORTAL_URL = "https://www.maineassessment.com/palmyra"
KML_URL = (
    "https://4a1b1e2a-906f-4969-8e26-d6a9ca3c78df.filesusr.com/ugd/"
    "85f57f_6df5ce8065ff4b20b2c5a70cde1c9126.kml?dn=Palmyra2021.kml"
)
COMMITMENT_ML_URL = (
    "https://palmyratown.org/files/tax_assessing/"
    "2026%20Real%20Estate%20by%20Map%20and%20Lot"
)
COMMITMENT_NAME_URL = (
    "https://palmyratown.org/files/tax_assessing/"
    "2026%20Real%20Estate%20by%20Name.pdf"
)
TREE_GROWTH_URL = (
    "https://www.maineassessment.com/_files/ugd/"
    "85f57f_356822882e1b4606a3c6237b86653759.pdf"
)
ZONING_MAP_URL = (
    "https://palmyratown.org/files/tax_assessing/Palmyra2026_ZoningMap.pdf"
)

DATA_DIR = os.path.join(REPO_ROOT, "data", "palmyra")
KML_PATH = os.path.join(DATA_DIR, "Palmyra2021.kml")
COMMITMENT_ML_PDF = os.path.join(DATA_DIR, "2026_RE_by_Map_Lot.pdf")
COMMITMENT_NAME_PDF = os.path.join(DATA_DIR, "2026_RE_by_Name.pdf")

REF_DIR = os.path.join(DATA_DIR, "reference")
TREE_GROWTH_PDF = os.path.join(REF_DIR, "2025_Tree_Growth.pdf")
ZONING_MAP_PDF = os.path.join(REF_DIR, "Palmyra2026_ZoningMap.pdf")
COUSUB_GEO = os.path.join(REF_DIR, "palmyra_boundary.geojson")

OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "palmyra")
TAX_ROLL_JSON = os.path.join(OUTPUT_DIR, "tax_roll_2026.json")
RAW_PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels_raw.geojsonl")
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")

QA_DIR = os.path.join(REPO_ROOT, "qa", "palmyra")
VALIDATION_JSON = os.path.join(QA_DIR, "validation_report.json")
QA_PLOT_PNG = os.path.join(QA_DIR, "final_parcels_vs_tiger.png")

DB_TABLE = "acquire.palmyra_me"
UTM_EPSG = "EPSG:26919"
SQ_M_PER_ACRE = 4046.8564224


def ensure_dirs() -> None:
    for d in (DATA_DIR, REF_DIR, OUTPUT_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
