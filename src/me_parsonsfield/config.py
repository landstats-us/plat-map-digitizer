"""Central configuration for the Parsonsfield, ME plat-map digitizer.

Parsonsfield (York County, ME; cousubfp=56870) publishes 35 sheets of 2025 tax
maps: R1..R21 (rural) + U1..U14 (urban). All data/output/QA is namespaced under
data/parsonsfield, output/parsonsfield, qa/parsonsfield so it never collides with
the other town layers.

Modules import siblings flatly (`import config as C`); run them from this folder
or via run_all.py (which puts this dir on the subprocess path).

Scale / vector-vs-raster facts are confirmed in inspect.py and recorded here.
"""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))             # src/me_parsonsfield
ROOT = os.path.dirname(os.path.dirname(PKG_DIR))                 # project root
TOWN = "parsonsfield"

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
RURAL_SHEETS = [f"R{n}" for n in range(1, 22)]      # R1 .. R21
URBAN_SHEETS = [f"U{n}" for n in range(1, 15)]      # U1 .. U14
PARCEL_SHEETS = RURAL_SHEETS + URBAN_SHEETS
ALL_SHEETS = PARCEL_SHEETS

# scale: ground feet per PDF point. Refined from the embedded /Measure dict and/or
# scale-bar OCR in inspect.py / calibrate.py. Typical Maine tax-map plotting:
# rural 1"=400ft, urban 1"=100ft. Overridden per-sheet by calibration when present.
FT_PER_PT_RURAL = 400.0 / 72.0
FT_PER_PT_URBAN = 100.0 / 72.0

def ft_per_pt(sheet: str) -> float:
    return FT_PER_PT_URBAN if sheet.startswith("U") else FT_PER_PT_RURAL

# minimum real parcel size to keep (drops fill slivers / hatch fragments).
MIN_PARCEL_FT2 = 1500.0                # ~0.034 acre

# ---- Census reference (tl_2024_23_cousub) ----
COUSUBFP = "56870"
STATEFP = "23"           # Maine
COUNTYFP = "031"         # York
GEOID = "2303156870"
ALAND_M2 = 152514239     # authoritative TIGER land area (m^2) ~37,687 ac
AWATER_M2 = 2656226
CENTROID_LATLON = (43.7333572, -70.8940422)
TIGER_COUSUB_SHP = os.path.join(SHARED_REF_DIR, "tl_2024_23_cousub.shp")
COUSUB_GEO = os.path.join(REF_DIR, "parsonsfield_4326.geojson")
COUSUB_UTM = os.path.join(REF_DIR, "parsonsfield_utm19n.geojson")

# ---- CRS ----
CRS_GEO = "EPSG:4326"        # output GeoJSON (WGS84)
CRS_WORK = "EPSG:26919"      # UTM 19N (meters) — geometry ops / fitting
M_PER_FT = 0.3048

# ---- rendering / vectorization ----
RENDER_DPI = 400             # page is 1224x792pt -> 6800x4400px; good for thin linework
INK_THRESH = 195             # grayscale < this = ink; high, because the scanned 1976
                             # linework is faint (see vectorize.py)

def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, f"{sheet}.pdf")
