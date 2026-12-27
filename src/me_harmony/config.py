"""Configuration for Harmony, Maine (Somerset County, cousub 2302531355) tax-map digitizer."""
from __future__ import annotations
import os

TOWN_NAME = "Harmony"
COUNTY_NAME = "Somerset"
STATE = "ME"
COUNTY_GEOID = "23025"
COUSUB_FULL = "2302531355"
SLUG = "harmony"
DB_TABLE = "acquire.harmony_me"

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

WEBSITE_URL = "http://hamlinassociatesinc.com/Harmony/"
MAPS_URL = "http://hamlinassociatesinc.com/Harmony/ListFilesvb.aspx"
COMMITMENT_URL = "http://hamlinassociatesinc.com/Harmony/Docs/ValuationBook.PDF"

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(REPO_ROOT, "data", SLUG)
RAW_MAPS_DIR = os.path.join(DATA_DIR, "raw", "maps")
RAW_DOCS_DIR = os.path.join(DATA_DIR, "raw", "docs")
REF_DIR = os.path.join(DATA_DIR, "reference")
SHEETS_DIR = os.path.join(DATA_DIR, "sheets")
GEOREF_DIR = os.path.join(DATA_DIR, "georef")
VEC_DIR = os.path.join(DATA_DIR, "vector")
OCR_DIR = os.path.join(DATA_DIR, "ocr")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", SLUG)
OUT_SHEETS_DIR = os.path.join(OUTPUT_DIR, "sheets")
QA_DIR = os.path.join(REPO_ROOT, "qa", SLUG)

VALUATION_PDF = os.path.join(RAW_DOCS_DIR, "ValuationBook.PDF")
TAX_ROLL_JSON = os.path.join(DATA_DIR, "tax_roll_2026.json")

COUSUB_GEO = os.path.join(REF_DIR, "harmony_boundary.geojson")
ROADS_GEO = os.path.join(REF_DIR, "tiger_roads.geojson")
STREAMS_GEO = os.path.join(REF_DIR, "tiger_streams.geojson")
WATER_GEO = os.path.join(REF_DIR, "tiger_water.geojson")

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
MANIFEST_JSON = os.path.join(SHEETS_DIR, "manifest.json")
GEOREF_JSON = os.path.join(GEOREF_DIR, "transforms.json")
LABEL_OVERRIDES_JSON = os.path.join(os.path.dirname(__file__), "label_overrides.json")

# Local glm-ocr server (strictly capped at <= 4 workers)
OCR_URL = "http://localhost:8000/v1/chat/completions"
OCR_MODEL = "glm-ocr"
OCR_WORKERS = 4

# Printed scales on Paul Herrick / NKRPC 24"-wide sheets scanned at 300 dpi
FT_TO_M = 0.3048
RURAL_M_PER_PX = (660.0 / 300.0) * FT_TO_M    # 0.67056 m/px (1" = 660 ft @ 300 dpi)
VILLAGE_M_PER_PX = (220.0 / 300.0) * FT_TO_M  # 0.22352 m/px (1" = 220 ft @ 300 dpi)

# Canonical logical sheets -> source PDF + crop box (x0, y0, x1, y1 in full-res px, or None for full page)
# Maps 6 & 11 share a PDF (11 on top, 6 on bottom).
# Maps 16 & 17 share a PDF (16 left, 17 right, 17 shoreline detail inset bottom).
# Map 10 has a 1"=220' detail inset at bottom right for lots 38..47.
SHEET_DEFS = [
    {"id": "1",  "map": "1",  "source_pdf": "MAP 1.pdf",           "scale_m_per_px": RURAL_M_PER_PX,   "crop": None, "role": "rural"},
    {"id": "2",  "map": "2",  "source_pdf": "MAP 2.pdf",           "scale_m_per_px": RURAL_M_PER_PX,   "crop": None, "role": "rural"},
    {"id": "3",  "map": "3",  "source_pdf": "MAP 3.pdf",           "scale_m_per_px": RURAL_M_PER_PX,   "crop": None, "role": "rural"},
    {"id": "4",  "map": "4",  "source_pdf": "MAP 4.pdf",           "scale_m_per_px": RURAL_M_PER_PX,   "crop": None, "role": "rural"},
    {"id": "5",  "map": "5",  "source_pdf": "MAP 5.pdf",           "scale_m_per_px": RURAL_M_PER_PX,   "crop": None, "role": "rural"},
    {"id": "6",  "map": "6",  "source_pdf": "MAP 6 AND 11.pdf",    "scale_m_per_px": RURAL_M_PER_PX,   "crop": (0, 3900, 7200, 7238), "role": "rural"},
    {"id": "8",  "map": "8",  "source_pdf": "MAP 8.pdf",           "scale_m_per_px": RURAL_M_PER_PX,   "crop": None, "role": "rural"},
    {"id": "9",  "map": "9",  "source_pdf": "MAP 9.pdf",           "scale_m_per_px": RURAL_M_PER_PX,   "crop": None, "role": "rural"},
    {"id": "10", "map": "10", "source_pdf": "MAP 10.pdf",          "scale_m_per_px": RURAL_M_PER_PX,   "crop": None, "role": "rural"},
    {"id": "10_inset", "map": "10", "source_pdf": "MAP 10.pdf",    "scale_m_per_px": VILLAGE_M_PER_PX, "crop": (4100, 5200, 5750, 6650), "role": "inset"},
    {"id": "11", "map": "11", "source_pdf": "MAP 6 AND 11.pdf",    "scale_m_per_px": RURAL_M_PER_PX,   "crop": (0, 0, 7200, 3950), "role": "rural"},
    {"id": "12", "map": "12", "source_pdf": "MAP 12.pdf",          "scale_m_per_px": RURAL_M_PER_PX,   "crop": None, "role": "rural"},
    {"id": "13", "map": "13", "source_pdf": "MAP 13.pdf",          "scale_m_per_px": RURAL_M_PER_PX,   "crop": None, "role": "rural"},
    {"id": "14", "map": "14", "source_pdf": "MAP 14.pdf",          "scale_m_per_px": RURAL_M_PER_PX,   "crop": None, "role": "rural"},
    {"id": "16", "map": "16", "source_pdf": "MAP 16 AND 17.pdf",   "scale_m_per_px": RURAL_M_PER_PX,   "crop": (0, 0, 3150, 7254), "role": "rural"},
    {"id": "17", "map": "17", "source_pdf": "MAP 16 AND 17.pdf",   "scale_m_per_px": RURAL_M_PER_PX,   "crop": (3150, 0, 7200, 5600), "role": "rural"},
    {"id": "17_inset", "map": "17", "source_pdf": "MAP 16 AND 17.pdf", "scale_m_per_px": VILLAGE_M_PER_PX, "crop": (2550, 5450, 5700, 7254), "role": "inset"},
    {"id": "18", "map": "18", "source_pdf": "MAP 18.pdf",          "scale_m_per_px": VILLAGE_M_PER_PX, "crop": None, "role": "village"},
]

# Physical map number -> display order / source_page equivalent (for schema consistency)
MAP_PAGE_ORDER = {
    "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6,
    "8": 8, "9": 9, "10": 10, "11": 11, "12": 12, "13": 13,
    "14": 14, "16": 16, "17": 17, "18": 18,
}


def ensure_dirs():
    for d in (
        DATA_DIR, RAW_MAPS_DIR, RAW_DOCS_DIR, REF_DIR,
        SHEETS_DIR, GEOREF_DIR, VEC_DIR, OCR_DIR,
        OUTPUT_DIR, OUT_SHEETS_DIR, QA_DIR,
    ):
        os.makedirs(d, exist_ok=True)
