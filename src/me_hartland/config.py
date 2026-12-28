"""Configuration for the Town of Hartland, Maine (Somerset County, 2302531740)."""
from __future__ import annotations

import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://townofhartlandme.com/real-estate-taxes"
TAX_ROLL_URL = SOURCE_URL

TOWN_NAME = "Hartland"
TOWN_ZIP = "04943"
STATE_ABBR = "ME"
COUNTY_GEOID = "23025"
COSUBFP = "31740"
COUSUB_FULL = "2302531740"
TAX_YEAR = 2027
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)
ACRES_PER_M2 = 1.0 / 4046.8564224

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DB_TABLE = "acquire.hartland_me"

DATA_DIR = os.path.join(REPO_ROOT, "data", "me_hartland")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "me_hartland")
QA_DIR = os.path.join(REPO_ROOT, "qa", "me_hartland")

INDEX_PDF = os.path.join(DATA_DIR, "Hartland_Tax_Map_0_Index.pdf")
COMMITMENT_PDF = os.path.join(DATA_DIR, "Hartland_2027_Map_and_Lot_Book.pdf")

BOUNDARY_GEOJSON = os.path.join(REF_DIR, "hartland_boundary.geojson")
E911_GEOJSON = os.path.join(REF_DIR, "hartland_e911.geojson")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2027.json")
GEOREF_JSON = os.path.join(WORK_DIR, "georef.json")
CAD_POLYS_GEOJSON = os.path.join(WORK_DIR, "cad_polygons.geojson")
MAP_BOUNDS_GEOJSON = os.path.join(WORK_DIR, "map_boundaries.geojson")
VECTOR_LABELS_JSON = os.path.join(WORK_DIR, "vector_labels.json")
RASTER_LABELS_JSON = os.path.join(WORK_DIR, "raster_labels.json")
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")

# Exact printed sheet metadata (scale in ft/inch at 24"x36" for vector PDFs;
# raster PDFs are 1221x789 pt = 16.96"x10.96" half-size plots, 10176x6576 px).
VECTOR_SHEETS: dict[str, dict] = {
    "1":  {"file": "Hartland_Tax_Map_1.pdf",  "scale_ft_in": 500.0},
    "3":  {"file": "Hartland_Tax_Map_3.pdf",  "scale_ft_in": 520.0},
    "5":  {"file": "Hartland_Tax_Map_5.pdf",  "scale_ft_in": 500.0},
    "7":  {"file": "Hartland_Tax_Map_7.pdf",  "scale_ft_in": 500.0},
    "9":  {"file": "Hartland_Tax_Map_9.pdf",  "scale_ft_in": 500.0},
    "11": {"file": "Hartland_Tax_Map_11.pdf", "scale_ft_in": 500.0},
    "12": {"file": "Hartland_Tax_Map_12.pdf", "scale_ft_in": 1000.0},
    "13": {"file": "Hartland_Tax_Map_13.pdf", "scale_ft_in": 100.0},
    "14": {"file": "Hartland_Tax_Map_14.pdf", "scale_ft_in": 100.0},
    "15": {"file": "Hartland_Tax_Map_15.pdf", "scale_ft_in": 100.0},
    "16": {"file": "Hartland_Tax_Map_16.pdf", "scale_ft_in": 100.0},
    "17": {"file": "Hartland_Tax_Map_17.pdf", "scale_ft_in": 100.0},
    "21": {"file": "Hartland_Tax_Map_21.pdf", "scale_ft_in": 100.0},
    "22": {"file": "Hartland_Tax_Map_22.pdf", "scale_ft_in": 100.0},
    "26": {"file": "Hartland_Tax_Map_26.pdf", "scale_ft_in": 200.0},
    "27": {"file": "Hartland_Tax_Map_27.pdf", "scale_ft_in": 200.0},
    "28": {"file": "Hartland_Tax_Map_28.pdf", "scale_ft_in": 200.0},
    "29": {"file": "Hartland_Tax_Map_29.pdf", "scale_ft_in": 200.0},
}

RASTER_SHEETS: dict[str, dict] = {
    "2":     {"file": "Hartland_Tax_Map_2.pdf",     "maps": ["2"]},
    "4":     {"file": "Hartland_Tax_Map_4.pdf",     "maps": ["4"]},
    "6":     {"file": "Hartland_Tax_Map_6.pdf",     "maps": ["6"]},
    "8":     {"file": "Hartland_Tax_Map_8.pdf",     "maps": ["8"]},
    "10":    {"file": "Hartland_Tax_Map_10.pdf",    "maps": ["10"]},
    "18":    {"file": "Hartland_Tax_Map_18.pdf",    "maps": ["18"]},
    "19":    {"file": "Hartland_Tax_Map_19.pdf",    "maps": ["19"]},
    "20":    {"file": "Hartland_Tax_Map_20.pdf",    "maps": ["20"]},
    "23":    {"file": "Hartland_Tax_Map_23.pdf",    "maps": ["23"]},
    "24-25": {"file": "Hartland_Tax_Map_24-25.pdf", "maps": ["24", "25"]},
}

DOWNTOWN_MAPS = {"17", "18", "19", "20", "21", "22", "23"}
