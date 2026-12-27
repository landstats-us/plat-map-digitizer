"""Configuration for Andover, Maine (Oxford County, cosbidfp 2301701325)."""
from __future__ import annotations
import os

TOWN_NAME = "Andover"
COUNTY_NAME = "Oxford"
STATE = "ME"
COUNTY_GEOID = "23017"
COSBIDFP = "2301701325"
SLUG = "andover"
DB_TABLE = "acquire.andover_me"

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(BASE_DIR, "data", SLUG)
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
CAMA_DIR = os.path.join(DATA_DIR, "cama")
WORK_DIR = os.path.join(DATA_DIR, "processed")
OUT_DIR = os.path.join(BASE_DIR, "output", SLUG)
QA_DIR = os.path.join(BASE_DIR, "qa", SLUG)

BOUNDARY_GEOJSON = os.path.join(REF_DIR, "andover_boundary.geojson")
INDEX_PDF = os.path.join(RAW_DIR, "Andover_IndexMap.pdf")
COVER_PDF = os.path.join(RAW_DIR, "Andover_Cover_Page.pdf")
JEO_CAMA_JSON = os.path.join(CAMA_DIR, "jeo_cama.json")
JEO_CARDS_JSONL = os.path.join(CAMA_DIR, "cards.jsonl")
TAX_ROLL_JSON = os.path.join(CAMA_DIR, "tax_roll_2026.json")
PARCELS_GEOJSONL = os.path.join(OUT_DIR, "parcels.geojsonl")

SOURCE_URL = "https://jeodonnell.com/cama/andover/"
TOWN_WEBSITE = "https://www.andovermaine.gov/"
S3_BASE = "https://jeo-cama-files.s3.amazonaws.com/andover/"

ALL_SHEETS = [f"{i:03d}" for i in range(1, 18)]

SHEETS = {
    s: {
        "page": int(s),
        "pdf": os.path.join(RAW_DIR, f"Andover_2026_{s}.pdf"),
        "url": f"{S3_BASE}Andover%202026%20{s}.pdf",
        "scale_ft_in": 100 if s in ("016", "017") else (600 if s == "011" else 500),
    }
    for s in ALL_SHEETS
}

INDEX_URL = f"{S3_BASE}Andover%20IndexMap.pdf"

EPSG_WGS84 = 4326
EPSG_UTM = 26919
ACRES_PER_M2 = 1.0 / 4046.8564224


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, CAMA_DIR, WORK_DIR, OUT_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
