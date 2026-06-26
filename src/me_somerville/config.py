"""Central configuration for the Somerville, ME plat-map digitizer.

Somerville's 2024 "Property Map" series (Northeast Encroachments, Inc., April 2024)
is a vector PDF set, but unlike Pittston the parcels are NOT individual closed fills/
strokes: the boundaries form a shared-edge LINE NETWORK and each parcel is a FACE of
that network. Parcels are isolated by polygonizing the network and keeping the faces
that contain a vector lot-number label (Somerville PDFs DO carry extractable text).

All Somerville data/output/QA is namespaced under data/somerville, output/somerville,
qa/somerville. Modules import siblings flatly (`import config as C`).
"""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(PKG_DIR))
TOWN = "somerville"
TOWN_TITLE = "Somerville"

DATA_DIR = os.path.join(ROOT, "data", TOWN)
PDF_DIR = os.path.join(DATA_DIR, "pdfs")
RASTER_DIR = os.path.join(DATA_DIR, "raster")
WORK_DIR = os.path.join(DATA_DIR, "work")
GEOREF_DIR = os.path.join(DATA_DIR, "georef")
REF_DIR = os.path.join(DATA_DIR, "reference")
SHARED_REF_DIR = os.path.join(ROOT, "data", "reference")
OUTPUT_DIR = os.path.join(ROOT, "output", TOWN)
QA_DIR = os.path.join(ROOT, "qa", TOWN)
for _d in (PDF_DIR, RASTER_DIR, WORK_DIR, GEOREF_DIR, REF_DIR, OUTPUT_DIR, QA_DIR):
    os.makedirs(_d, exist_ok=True)

# ---- sheets ----
# Maps 1-10 are the main 1"=400' grid; Maps 11-16 are 1"=100' INSET sheets that
# detail dense areas (lakefront/village) inside Map 5's extent.
RURAL_SHEETS = [f"Map{n:02d}" for n in range(1, 11)]    # Map01..Map10  (1in=400ft)
URBAN_SHEETS = [f"Map{n:02d}" for n in range(11, 17)]   # Map11..Map16  (1in=100ft)
PARCEL_SHEETS = RURAL_SHEETS + URBAN_SHEETS
OVERVIEW_SHEETS = ["Index"]
ALL_SHEETS = OVERVIEW_SHEETS + PARCEL_SHEETS

# scale: printed on each sheet — main grid "1 inch = 400 feet", insets "1 inch = 100 feet".
FT_PER_PT_RURAL = 400.0 / 72.0
FT_PER_PT_URBAN = 100.0 / 72.0

def ft_per_pt(sheet: str) -> float:
    try:
        n = int(sheet.replace("Map", ""))
    except ValueError:
        return FT_PER_PT_RURAL
    return FT_PER_PT_URBAN if n >= 11 else FT_PER_PT_RURAL

# ---- vector palette (DeviceRGB) ----
# Parcel boundaries + ROW/shoreline lines (the network to polygonize). Public ROW is
# black; parcel boundary mid-gray; shoreline/other grays; town line is the heaviest.
BOUNDARY_STROKES = [(0.61, 0.61, 0.61), (0.51, 0.51, 0.51), (0.31, 0.31, 0.31),
                    (0.70, 0.70, 0.70), (0.0, 0.0, 0.0), (0.2, 0.2, 0.2), (0.8, 0.8, 0.8)]
COL_TOWNLINE = (0.2, 0.2, 0.2)         # heaviest line (width > 1.5 pt) = Townline
TOWNLINE_MIN_WIDTH = 1.5
COL_WATER_FILLS = [(0.88, 0.88, 0.88), (0.90, 0.90, 0.90)]   # lakes/ponds/wetland shading
COL_ADJACENT_FILL = (0.95, 0.95, 0.95)                       # "Adjacent Maps" shading
COLOR_TOL = 0.06
SNAP_GRID_PT = 0.75                    # close sub-pixel network gaps before polygonize

MIN_PARCEL_FT2 = 1500.0

# lot-label vector text (page-point font sizes): lot ids ~10 pt; road/place names larger
LOT_FONT_MIN = 8.0
LOT_FONT_MAX = 13.0

# ---- Census reference ----
COUSUBFP = "69645"
STATEFP = "23"            # Maine
COUNTYFP = "015"         # Lincoln
GEOID = "2301569645"
ALAND_M2 = 56817709
AWATER_M2 = 2261495
CENTROID_LATLON = (44.2892739, -69.4857471)
TIGER_COUSUB_SHP = os.path.join(SHARED_REF_DIR, "tl_2024_23_cousub.shp")
COUSUB_GEO = os.path.join(REF_DIR, "somerville_4326.geojson")
COUSUB_UTM = os.path.join(REF_DIR, "somerville_utm19n.geojson")

# ---- CRS ----
CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"      # UTM 19N
M_PER_FT = 0.3048

RENDER_DPI = 300

def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, f"{sheet}.pdf")
