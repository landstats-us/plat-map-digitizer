"""Configuration for Moose River, Maine (Somerset County) tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "http://hamlinassociatesinc.com/MooseRiver/ListFilesvb.aspx"
MAPS_BASE_URL = "http://hamlinassociatesinc.com/MooseRiver/Maps/"
COMMITMENT_URL = "http://hamlinassociatesinc.com/MooseRiver/Docs/ValuationBook.PDF"

TOWN_NAME = "Moose River"
TOWN_SHORT = "Moose River"
TOWN_ZIP = "04945"
STATE_ABBR = "ME"
COUNTY_GEOID = "23025"
COSUBFP = "47140"
COUSUB_FULL = "2302547140"
TAX_YEAR = 2026
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "mooseriver")
RAW_DIR = os.path.join(DATA_DIR, "raw")
IMG_DIR = os.path.join(DATA_DIR, "images")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "mooseriver")
QA_DIR = os.path.join(REPO_ROOT, "qa", "mooseriver")

COMMITMENT_PDF = os.path.join(RAW_DIR, "ValuationBook.PDF")
TAX_ROLL_TXT = os.path.join(WORK_DIR, "valuation_book.txt")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "mooseriver_boundary.geojson")
TIGER_EDGES_GEO = os.path.join(REF_DIR, "tiger_edges.geojson")
NEIGHBORS_GEO = os.path.join(REF_DIR, "neighbors.geojson")

# Both PDFs on hamlinassociatesinc.com are server-truncated single-stream CCITT G4 files
# missing endstream, Width (2 0 obj), Height (3 0 obj), Length (4 0 obj), xref, trailer, and EOFB.
# Widths were recovered by scanning libtiff Fax4Decode; rows stop mid-image at byte EOF.
SHEETS = {
    "1": {
        "pdf": "Mooseriver_Map_1.PDF",
        "url": f"{MAPS_BASE_URL}Mooseriver%20Map%201.PDF",
        "server_bytes": 2563204,
        "recovered_width_px": 21600,   # 36 in @ 600 dpi
        "recovered_height_px": 13511,  # truncated mid-stream (22.5 in)
        "nominal_scale_ft_per_in": 300.0,
        "dpi": 600.0,
        "recovered_image": "map1_partial_21600x13511.png",
        "preview_image": "map1_partial_preview.png",
        "truncated": True,
    },
    "2": {
        "pdf": "Mooseriver_Map_2.PDF",
        "url": f"{MAPS_BASE_URL}Mooseriver%20Map%202.PDF",
        "server_bytes": 1073720,
        "recovered_width_px": 14400,   # 24 in @ 600 dpi
        "recovered_height_px": 10171,  # truncated mid-stream (17.0 in)
        "nominal_scale_ft_per_in": None,
        "dpi": 600.0,
        "recovered_image": "map2_partial_14400x10171.png",
        "preview_image": "map2_partial_preview.png",
        "truncated": True,
    },
}

DB_TABLE = "acquire.mooseriver_me"
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")


def ensure_dirs():
    for d in (RAW_DIR, IMG_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
