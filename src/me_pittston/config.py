"""Central configuration for the Pittston, ME plat-map digitizer.

Pittston's 2025 tax maps are a *vector* GIS product (parcels are real PDF vector
paths), unlike Windsor's 1976 raster plots. Same surveyor lineage though:
"originally compiled 1975 by John E. O'Donnell & Associates, digitally updated
thru April 1 2025 by Eastern Mapping Services, Newburgh ME."

All Pittston data/output/QA is namespaced under data/pittston, output/pittston,
qa/pittston so it never collides with the Windsor layer at the project root.

Modules import siblings flatly (`import config as C`); run them from this folder
or via run_all.py (which adds this dir to the subprocess path).
"""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))             # src/me_pittston
ROOT = os.path.dirname(os.path.dirname(PKG_DIR))                  # project root
TOWN = "pittston"

DATA_DIR = os.path.join(ROOT, "data", TOWN)
PDF_DIR = os.path.join(DATA_DIR, "pdfs")
RASTER_DIR = os.path.join(DATA_DIR, "raster")
WORK_DIR = os.path.join(DATA_DIR, "work")
GEOREF_DIR = os.path.join(DATA_DIR, "georef")
REF_DIR = os.path.join(DATA_DIR, "reference")
SHARED_REF_DIR = os.path.join(ROOT, "data", "reference")         # shared TIGER shapefile
OUTPUT_DIR = os.path.join(ROOT, "output", TOWN)
QA_DIR = os.path.join(ROOT, "qa", TOWN)
for _d in (PDF_DIR, RASTER_DIR, WORK_DIR, GEOREF_DIR, REF_DIR, OUTPUT_DIR, QA_DIR):
    os.makedirs(_d, exist_ok=True)

# ---- sheets ----
RURAL_SHEETS = [f"R-{n}" for n in range(1, 14)]      # R-1 .. R-13  (1in = 500ft)
URBAN_SHEETS = [f"U-{n}" for n in range(1, 27)]      # U-1 .. U-26  (1in = 100ft)
PARCEL_SHEETS = RURAL_SHEETS + URBAN_SHEETS
OVERVIEW_SHEETS = ["Index", "RoadMap"]
ALL_SHEETS = OVERVIEW_SHEETS + PARCEL_SHEETS

# scale: ground feet per PDF point. The drawn scale bar is a fixed 144 pt (2in)
# on every sheet; only the printed number changes. Confirmed by OCR of the bar
# label: R-sheets "500-0-500" (72pt=1in=500ft); U-sheets "100-0-100" (1in=100ft).
FT_PER_PT_RURAL = 500.0 / 72.0       # 6.9444
FT_PER_PT_URBAN = 100.0 / 72.0       # 1.3889

def ft_per_pt(sheet: str) -> float:
    return FT_PER_PT_URBAN if sheet.startswith("U") else FT_PER_PT_RURAL

# ---- vector palette (DeviceRGB triples observed in the PDFs) ----
COL_PARCEL_FILL = (0.92, 0.92, 0.86)   # tan: every parcel polygon is filled tan
COL_PARCEL_STROKE = (0.14, 0.14, 0.14) # dark gray: parcel boundary stroke
COL_TOWNLINE = (0.83, 0.25, 0.83)      # magenta: municipal boundary (detail sheets)
COL_TOWNLINE_IDX = (0.56, 0.0, 1.0)    # violet: town boundary on the Index sheet
COL_STREAM = (0.02, 0.02, 0.96)        # blue stroke: streams
COL_ROAD_FILL = (0.77, 0.77, 0.77)     # gray fill: road surfaces
COL_WATER_FILLS = [(0.71, 0.81, 0.92), (0.27, 0.59, 0.84), (0.92, 0.94, 1.0)]
COL_BG = (1.0, 1.0, 1.0)               # white map-face background (= neatline)
COLOR_TOL = 0.03

# minimum real parcel size to keep (drops fill slivers / hatch fragments).
MIN_PARCEL_FT2 = 1500.0                # ~0.034 acre

# ---- Census reference ----
COUSUBFP = "59110"
STATEFP = "23"            # Maine
COUNTYFP = "011"         # Kennebec
GEOID = "2301159110"
# authoritative TIGER figures (tl_2024_23_cousub): ALAND/AWATER in m^2, centroid
ALAND_M2 = 83328106
AWATER_M2 = 3268946
CENTROID_LATLON = (44.1795084, -69.7039223)
TIGER_COUSUB_SHP = os.path.join(SHARED_REF_DIR, "tl_2024_23_cousub.shp")
COUSUB_GEO = os.path.join(REF_DIR, "pittston_4326.geojson")
COUSUB_UTM = os.path.join(REF_DIR, "pittston_utm19n.geojson")

# ---- CRS ----
CRS_GEO = "EPSG:4326"        # output GeoJSON (WGS84)
CRS_WORK = "EPSG:26919"      # UTM 19N (meters) — geometry ops / fitting
M_PER_FT = 0.3048

# ---- rendering (for OCR of the outlined label text) ----
RENDER_DPI = 300

def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, f"{sheet}.pdf")
