"""Configuration for the Lowell, Maine (Penobscot County, cousub 2301941435) tax-map digitizer."""
from __future__ import annotations
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT, "data", "lowell")
RAW_DIR = os.path.join(DATA_DIR, "raw")
RAW_PAGES_DIR = os.path.join(DATA_DIR, "raw_pages")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(ROOT, "output", "lowell")
SHEETS_OUT_DIR = os.path.join(OUTPUT_DIR, "sheets")
QA_DIR = os.path.join(ROOT, "qa", "lowell")

TOWN_NAME = "Lowell"
COUNTY_NAME = "Penobscot"
COUNTY_GEOID = "23019"
COSBIDFP = "2301941435"
TOWN_ACRES_REF = 25743.9

WEBSITE_URL = "https://lowellme.org/"
MAPS_URL = "https://lowellme.org/tax-info/"
COMMITMENT_URL = "https://lowellme.org/download/198/2026-committment-documents/1770/2026-commitment-book.pdf"
COMMITMENT_PDF = os.path.join(RAW_DIR, "2026-commitment-book.pdf")
TAX_YEAR = 2026

MAP_URLS = {
    "01": "https://lowellme.org/download/44/tax-maps/1168/map01.pdf",
    "02": "https://lowellme.org/download/44/tax-maps/1167/map02.pdf",
    "03": "https://lowellme.org/download/44/tax-maps/1171/map03.pdf",
    "04": "https://lowellme.org/download/44/tax-maps/1169/map04.pdf",
    "05": "https://lowellme.org/download/44/tax-maps/1170/map05.pdf",
    "06": "https://lowellme.org/download/44/tax-maps/1174/map06.pdf",
    "07": "https://lowellme.org/download/44/tax-maps/1172/map07.pdf",
    "08": "https://lowellme.org/download/44/tax-maps/1176/map08.pdf",
    "09": "https://lowellme.org/download/44/tax-maps/1175/map09.pdf",
    "10": "https://lowellme.org/download/44/tax-maps/1173/map10.pdf",
    "11": "https://lowellme.org/download/44/tax-maps/1179/map11.pdf",
    "12": "https://lowellme.org/download/44/tax-maps/1180/map12.pdf",
    "13": "https://lowellme.org/download/44/tax-maps/1177/map13.pdf",
    "14": "https://lowellme.org/download/44/tax-maps/1178/map14.pdf",
}

ALL_SHEETS = [f"{i:02d}" for i in range(1, 15)]
SHEETS = {
    s: {
        "sheet": s,
        "map_num": str(int(s)),
        "map_code": f"{int(s):03d}",
        "pdf": os.path.join(RAW_DIR, f"map{s}.pdf"),
        "raw_png": os.path.join(RAW_PAGES_DIR, f"map{s}.png"),
        "url": MAP_URLS[s],
    }
    for s in ALL_SHEETS
}

# Reference files
BOUNDARY_GEOJSON = os.path.join(REF_DIR, "lowell_boundary.geojson")
TIGER_EDGES_GEOJSON = os.path.join(REF_DIR, "tiger_edges.geojson")
TIGER_WATER_GEOJSON = os.path.join(REF_DIR, "tiger_water.geojson")

# Outputs
TAX_ROLL_JSON = os.path.join(OUTPUT_DIR, "tax_roll_2026.json")
TRANSFORMS_JSON = os.path.join(WORK_DIR, "transforms.json")
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
RECON_JSON = os.path.join(OUTPUT_DIR, "reconciliation_2026.json")
VALIDATION_JSON = os.path.join(QA_DIR, "validation_report.json")

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N (meters)
DB_TABLE = "acquire.lowell_me"

OCR_URL = os.environ.get("GLM_OCR_URL", "http://localhost:8000/v1/chat/completions")
OCR_MODEL = os.environ.get("GLM_OCR_MODEL", "glm-ocr")
OCR_MAX_WORKERS = 4


def ensure_dirs() -> None:
    for d in (RAW_DIR, RAW_PAGES_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, SHEETS_OUT_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
