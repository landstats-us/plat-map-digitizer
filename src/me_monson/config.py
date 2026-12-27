"""Configuration for the Town of Monson, Maine parcel digitization pipeline."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

WEBSITE_URL = "https://www.monsonmaine.org/"
MAPS_PAGE_URL = "https://www.monsonmaine.org/assessing"
EXPERIENCE_URL = "https://experience.arcgis.com/experience/a097565bb82b4fe8b27b108c24dfc5f0"
WEBMAP_URL = "https://www.arcgis.com/home/item.html?id=b2b698ed72524f81bdf4081ae45edb87"
SOURCE_URL = (
    "https://services6.arcgis.com/hMnIyCeAplgVPOoe/arcgis/rest/services/"
    "Parcels2024/FeatureServer/1"
)
PDF_INDEX_URL = "https://www.monsonmaine.org/s/0Index-Maps-11x17-1.pdf"
COMMITMENT_PAGE_URL = "https://www.monsonmaine.org/assessing"
COMMITMENT_URL = "https://www.monsonmaine.org/s/2025-RE-Commitment-Alpha.pdf"

TOWN_NAME = "Monson"
STATE_ABBR = "ME"
COUNTY_GEOID = "23021"
COSUBFP = "2302146580"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_NATIVE = "EPSG:26847"  # NAD83 / Maine East (ftUS)
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "monson")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "monson")
QA_DIR = os.path.join(REPO_ROOT, "qa", "monson")

COUSUB_GEO = os.path.join(REF_DIR, "monson_boundary.geojson")
ARCGIS_GEOJSON = os.path.join(RAW_DIR, "monson_parcels_2024.geojson")
PDF_INDEX_MAP = os.path.join(RAW_DIR, "0Index-Maps-11x17-1.pdf")
COMMITMENT_PDF = os.path.join(RAW_DIR, "2025_RE_Commitment_Alpha.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2025.json")

ALL_MAPS = [str(i) for i in range(1, 30)]

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.monson_me"


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
