"""Configuration for the Town of Jackman, Maine (Somerset County) raster tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://jackmanme.net/assessing"
MAPS_URL = "https://jackmanme.net/index.asp?SEC=3E10EE33-F792-4687-B9C8-92215E8F2E41&DE=91A0D70F-BF94-46EC-AC1A-769AAF1BD9C9"
BASE_UPLOAD_URL = "https://jackmanme.net/vertical/sites/%7B51EB72E9-3442-4EDF-AC20-00E0B0D413C3%7D/uploads"
MAP_PDF_URL_TMPL = BASE_UPLOAD_URL + "/Jackman_2025_Map_{n}.pdf"
COVER_PDF_URL = BASE_UPLOAD_URL + "/Jackman_2025_Cover.pdf"
COMMITMENT_URL = BASE_UPLOAD_URL + "/2026_Real_Estate_Commitment_Book_Map-Lot.pdf"

TOWN_NAME = "Jackman"
TOWN_ZIP = "04945"
STATE_ABBR = "ME"
COUNTY_NAME = "Somerset"
COUNTY_GEOID = "23025"
COSUBFP = "35345"
COUSUB_FULL = "2302535345"
TAX_YEAR = 2026
MIL_RATE = 12.570

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "jackman")
RAW_DIR = os.path.join(DATA_DIR, "raw")
RAW_MAPS_DIR = os.path.join(RAW_DIR, "maps_2025")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
SHEETS_DIR = os.path.join(DATA_DIR, "sheets")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "jackman")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
QA_DIR = os.path.join(REPO_ROOT, "qa", "jackman")

COVER_PDF = os.path.join(RAW_MAPS_DIR, "Jackman_2025_Cover.pdf")
COMMITMENT_PDF = os.path.join(RAW_DIR, "2026_Real_Estate_Commitment_Book_Map-Lot.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "jackman_boundary.geojson")
ROADS_GEO = os.path.join(REF_DIR, "tiger_roads.geojson")
RAIL_GEO = os.path.join(REF_DIR, "tiger_rail.geojson")
WATER_GEO = os.path.join(REF_DIR, "tiger_water.geojson")
STREAMS_GEO = os.path.join(REF_DIR, "tiger_streams.geojson")
GEOREF_JSON = os.path.join(WORK_DIR, "sheet_georef.json")

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.jackman_me"

# 15 individual tax map PDFs (2025 revision, SLF Inc. 1980 base):
# Maps 1-8 rural/shoreline, Maps 9-15 village/insets
RURAL_MAPS = [str(i) for i in range(1, 9)]
INSET_MAPS = [str(i) for i in range(9, 16)]
ALL_MAPS = [str(i) for i in range(1, 16)]

MAP_KIND = {
    **{str(i): "rural" for i in range(1, 9)},
    "9": "shoreline",   # Wood Pond west shore
    "10": "village",    # Main St / Rt 201 corridor
    "11": "village",    # Jackman Village (west of Main St)
    "12": "village",    # Jackman Village (Coburn Ave / east of RR)
    "13": "village",    # Main St north along Wood Pond
    "14": "village",    # Dennistown / Moose River / Main St
    "15": "village",    # Moose River / Heald Stream Rd
}

# Placeholder — updated after visually inspecting scales_1_15.png
NOMINAL_SCALE_FT_PER_IN = {
    "1": 1000.0,
    "2": 1000.0,
    "3": 400.0,
    "4": 400.0,
    "5": 400.0,
    "6": 400.0,
    "7": 400.0,
    "8": 400.0,
    "9": 100.0,
    "10": 100.0,
    "11": 100.0,
    "12": 100.0,
    "13": 100.0,
    "14": 100.0,
    "15": 100.0,
}

# Working raster scale factor vs native 300-DPI PDF image (10800x7350 -> 5400x3675)
WORK_DOWNSCALE = 0.5

# Local glm-ocr server (strictly capped <= 4 workers)
OCR_URL = "http://localhost:8000/v1/chat/completions"
OCR_MODEL = "glm-ocr"
OCR_WORKERS = 4


def map_pdf_path(map_id: str) -> str:
    return os.path.join(RAW_MAPS_DIR, f"Jackman_2025_Map_{int(map_id)}.pdf")


def map_pdf_url(map_id: str) -> str:
    return MAP_PDF_URL_TMPL.format(n=int(map_id))


def sheet_full_path(map_id: str) -> str:
    return os.path.join(SHEETS_DIR, f"map_{int(map_id):02d}_full.png")


def sheet_work_path(map_id: str) -> str:
    return os.path.join(SHEETS_DIR, f"map_{int(map_id):02d}_work.png")


def ensure_dirs():
    for d in (RAW_DIR, RAW_MAPS_DIR, REF_DIR, WORK_DIR, SHEETS_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
