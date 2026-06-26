"""Central configuration for the Cornish, ME plat-map digitizer.

Cornish's 2024 tax maps are AutoCAD plots in the same O'Donnell & Associates
(Auburn, ME) lineage as Windsor's: each sheet is a 30x24in page whose parcel
LINEWORK is a raster image (1-bit CCITT/PNG for most sheets, a flattened RGB
raster for a handful), NOT extractable vectors. So parcels are recovered by image
processing (region polygonization), exactly like the Windsor pipeline -- unlike
Pittston, whose parcels were true PDF vector paths.

Two raster classes (see render.py):
  * 1-bit linework sheets  (R01-R03,R05,R06,R08, U01,U03,U05): crisp ~400-600 dpi
    boundary raster + a sparse extractable vector-text layer + a /Measure scale.
  * flattened RGB sheets   (R04,R07, U02,U04,U06,U07): one 150-300 dpi color image,
    NO vector text and NO /Measure dict -> scale comes from the group fallback and
    all labels come from OCR.

All Cornish data/output/QA is namespaced under data/cornish, output/cornish,
qa/cornish so it never collides with the Windsor layer at the project root.
Modules import siblings flatly (`import config as C`); run them from this folder
or via run_all.py (which runs each as a subprocess from this dir).
"""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))            # src/me_cornish
ROOT = os.path.dirname(os.path.dirname(PKG_DIR))                 # project root
TOWN = "cornish"
PREFIX = "Cornish-2024-"

DATA_DIR = os.path.join(ROOT, "data", TOWN)
PDF_DIR = os.path.join(DATA_DIR, "pdfs")
RASTER_DIR = os.path.join(DATA_DIR, "raster")
WORK_DIR = os.path.join(DATA_DIR, "work")
GEOREF_DIR = os.path.join(DATA_DIR, "georef")
REF_DIR = os.path.join(DATA_DIR, "reference")
SHARED_REF_DIR = os.path.join(ROOT, "data", "reference")        # shared TIGER shapefile
OUTPUT_DIR = os.path.join(ROOT, "output", TOWN)
QA_DIR = os.path.join(ROOT, "qa", TOWN)
for _d in (PDF_DIR, RASTER_DIR, WORK_DIR, GEOREF_DIR, REF_DIR, OUTPUT_DIR, QA_DIR):
    os.makedirs(_d, exist_ok=True)

# ---- sheets ----
RURAL_SHEETS = [f"R{n:02d}" for n in range(1, 9)]    # R01..R08  (1in = 500ft)
URBAN_SHEETS = [f"U{n:02d}" for n in range(1, 8)]    # U01..U07  (1in = 100ft)
PARCEL_SHEETS = RURAL_SHEETS + URBAN_SHEETS
OVERVIEW_SHEETS = ["Cover", "Index", "Overall"]
ALL_SHEETS = OVERVIEW_SHEETS + PARCEL_SHEETS

# Sheets flattened to a single RGB image (no 1-bit linework layer, no vector text,
# no /Measure dict). Lower native resolution; labels available only via OCR.
FLATTENED_SHEETS = {"R04", "R07", "U02", "U04", "U06", "U07", "Cover", "Index", "Overall"}

# scale: feet of ground per inch of paper. Authoritative source is each sheet's
# embedded /Measure dict (rural C=6.94439 -> 1in=500ft; urban C=1.38888 ->
# 1in=100ft). calibrate.py reads it per-sheet; flattened sheets fall back here.
SHEET_SCALE_FT_PER_IN = {**{s: 500.0 for s in RURAL_SHEETS},
                         **{s: 100.0 for s in URBAN_SHEETS}}
RURAL_FALLBACK_FT_PER_IN = 500.0
URBAN_FALLBACK_FT_PER_IN = 100.0

def scale_ft_per_in(sheet: str) -> float:
    return URBAN_FALLBACK_FT_PER_IN if sheet.startswith("U") else RURAL_FALLBACK_FT_PER_IN

# ---- Census reference (TIGER tl_2024_23_cousub, Cornish town) ----
COUSUBFP = "14485"
STATEFP = "23"            # Maine
COUNTYFP = "031"         # York County
GEOID = "2303114485"
ALAND_M2 = 57434675      # authoritative TIGER land area (m^2)
AWATER_M2 = 506343
CENTROID_LATLON = (43.7671861, -70.8088630)   # TIGER INTPTLAT/INTPTLON
TIGER_COUSUB_SHP = os.path.join(SHARED_REF_DIR, "tl_2024_23_cousub.shp")
COUSUB_GEO = os.path.join(REF_DIR, "cornish_4326.geojson")
COUSUB_UTM = os.path.join(REF_DIR, "cornish_utm19n.geojson")

# ---- CRS ----
CRS_GEO = "EPSG:4326"        # output GeoJSON (WGS84)
CRS_WORK = "EPSG:26919"      # UTM 19N (meters) — geometry ops / fitting
M_PER_FT = 0.3048

# ---- rendering / vectorization ----
RENDER_DPI = 400             # raster render DPI for vectorization (page is 30x24in)

def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, f"{PREFIX}{sheet}.pdf")
