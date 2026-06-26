"""Central configuration for the Farmingdale, ME plat-map digitizer.

Farmingdale's 2024 tax maps (revised April 1, 2024) are a *vector* GIS product like
the neighbouring Pittston layer, but the parcels are NOT closed fill polygons — they
are FACES of a shared-edge black line network (the Somerville situation). The title
block declares the maps are plotted on the "MAINE STATE PLANE COORDINATE GRID; WEST
ZONE; NAD 1983; US FEET" base, north-up, so:

  * page -> ground is a pure scale + translation (NO rotation) when we work in the
    maps' own CRS, Maine State Plane West (EPSG:26984).  We exploit that: assemble
    sheets by shared parcels, then fit the fabric to the Census cousub by a small
    rigid transform (translation + a tiny residual rotation).
  * detail sheets are 1in = 200ft (inland, Map01..Map20) or 1in = 100ft (the dense
    village along the Kennebec, Map21..Map33); the Index is 1in = 1000ft.

All data/output/QA is namespaced under data/farmingdale, output/farmingdale,
qa/farmingdale so it never collides with the sibling town layers.

Modules import siblings flatly (`import config as C`); run from this folder or via
run_all.py (which adds this dir to the subprocess path).
"""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))             # src/me_farmingdale
ROOT = os.path.dirname(os.path.dirname(PKG_DIR))                  # project root
TOWN = "farmingdale"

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
# Inland sheets 1..20 plot at 1in=200ft; the village cluster 21..33 plot at 1in=100ft
# (confirmed by OCR of the scale bar on each title block; Map18->200, Map31->100 set
# from their Index position and verified by shared-parcel stitch consistency).
SHEETS_200 = [f"Map{n:02d}" for n in range(1, 21)]    # 1in = 200ft
SHEETS_100 = [f"Map{n:02d}" for n in range(21, 34)]   # 1in = 100ft
PARCEL_SHEETS = SHEETS_200 + SHEETS_100
INDEX_SHEET = "Index"
ALL_SHEETS = [INDEX_SHEET] + PARCEL_SHEETS

# CRITICAL: the PRINTED scale is wrong. The title block reads "1 INCH = 200 FEET" but
# the plotted scale bar measures 200 ft = 32.7 pt, i.e. the maps were photo-reduced to
# ~1 INCH = 440 FEET (a 2.20x reduction of the labelled 1975 O'Donnell scale — the same
# trap the Windsor layer hit, where 400 was really 500). The village "100 FEET" sheets
# reduce identically to ~1 INCH = 220 FEET. Calibrated from the scale bar, NOT the label.
FT_PER_PT_200 = 200.0 / 32.7      # 6.116 ground ft per PDF point  (~440 ft/in)
FT_PER_PT_100 = FT_PER_PT_200 / 2.0   # 3.058  (~220 ft/in)
FT_PER_PT_INDEX = 1000.0 / 72.0  # placeholder; the Index scale is solved in georeference

def ft_per_pt(sheet: str) -> float:
    if sheet == INDEX_SHEET:
        return FT_PER_PT_INDEX
    return FT_PER_PT_100 if sheet in SHEETS_100 else FT_PER_PT_200

# ---- vector palette (DeviceRGB triples observed in the PDFs) ----
# Parcel boundaries are BLACK strokes at width ~0.72 pt; the dense black 0.36 strokes
# are label-glyph outlines (lot numbers) and are excluded from the parcel network.
COL_BLACK = (0.0, 0.0, 0.0)
COL_TOWNLINE = (0.72, 0.54, 0.0)  # brown/gold: the municipal (town) boundary line
COL_TEAL = (0.43, 0.87, 0.65)    # secondary parcel/subdivision boundary on some sheets
COL_ROAD = (0.6, 0.6, 0.6)       # gray: road right-of-way / pavement edges
COL_GREEN = (0.0, 1.0, 0.0)      # roads on the Index / vegetation edge on details
COL_WATER = (0.0, 0.0, 1.0)      # blue: streams / water lines
COL_RED = (1.0, 0.0, 0.0)        # route markers / utility
COLOR_TOL = 0.06
PARCEL_WIDTH = 0.72              # parcel-wall stroke width (pt)
WIDTH_TOL = 0.22

# Endpoint bridging connects near segment-endpoint pairs within BRIDGE_PT to close the
# hairline gaps that stop a face from closing (corners, T-junctions, dashed lines),
# while a modest SNAP_GRID_PT cleans residual sub-point slop. Bridging closes gaps
# WITHOUT the wholesale lot-merging a large snap grid causes.
BRIDGE_PT = 3.5          # ~10ft at 1in=200ft, ~5ft at 1in=100ft (nearest-neighbour only)
SNAP_GRID_PT = 0.8
# keep faces in this ground-area band (ft^2): drop label slivers and giant containers
MIN_PARCEL_FT2 = 1200.0          # ~0.028 acre
MAX_PARCEL_FT2 = 12_000_000.0    # ~275 acre (a few legit large rural parcels exist)
# faces more elongated than this (perimeter^2 / area) are road/ROW corridors, not lots.
# Set generous so long riverfront / road-frontage lots survive; true road corridors are
# far more elongated still.
MAX_ELONGATION = 180.0
# A polygonized face whose boundary lies more than MAX_ROAD_FRAC on the gray road ROW is
# a road corridor / median / fork, not a parcel — dropped. A real road-fronting lot has
# only one side on the road (~0.25), so it survives. ROAD_FRAC_EPS (pt) is the match band.
MAX_ROAD_FRAC = 0.50
ROAD_FRAC_EPS = 2.0
# The big road/place-name LABELS on the map face (MANCHESTER, WEST GARDINER, HALLOWELL,
# street names) are drawn with the same 0.72-pt black stroke as parcels, so the counters
# of letters (the holes in O/A/D/R/B...) polygonize into 1-2 acre "parcels". Their giveaway
# is a SHORT median boundary edge (letter strokes ~8-12 ft) — rotation-invariant — whereas
# a real lot (even a small village one) has edges >= ~30 ft. Drop faces below this.
MIN_MEDIAN_EDGE_FT = 16.0
# ROAD / RIGHT-OF-WAY CORRIDOR rejection. The local roads (Northern Ave, Myrick, the
# discontinued Bowman St, the State-of-Maine / former Maine Central RAILROAD ROW along the
# Kennebec, parcel-frontage ROW gaps) are drawn with the SAME black strokes as parcels —
# only the Turnpike casing is gray — so the gray road_buf test above can't see them. A road
# shows up instead as the thin face BETWEEN its two edge-lines: very elongated (high OBB
# aspect ratio) and narrow (small OBB width), and it carries NO lot number. We drop a face
# that is both elongated and narrow UNLESS a lot label sits squarely on it (token inside its
# bbox AND hugging the polygon within ROAD_LABEL_SPARE_PT) — that marks a genuine narrow
# remnant lot (e.g. Map32 lot "9A") whose label OCR landed just off the thin polygon. A
# thin road sliver's neighbouring labels lie PERPENDICULAR to it, so they fall outside its
# narrow cross-range (not in-bbox) and don't spare it.  (Verified by per-face visual QA: this
# pair drops 14/14 road+ROW corridors and 1 double-line artifact, sparing the 1 real lot.)
ROAD_AR = 5.0                 # OBB aspect ratio (long/short) at/above which a face is a corridor
ROAD_MAX_W_FT = 80.0          # ... and only if its OBB short side (width) is below this
ROAD_LABEL_SPARE_PT = 10.0    # a lot token in-bbox and within this of the polygon spares it

# ---- Census reference ----
COUSUBFP = "24670"
STATEFP = "23"           # Maine
COUNTYFP = "011"         # Kennebec
GEOID = "2301124670"
NAME = "Farmingdale"
ALAND_M2 = 29_109_539
AWATER_M2 = 792_902
CENTROID_LATLON = (44.2605484, -69.8278048)
TIGER_COUSUB_SHP = os.path.join(SHARED_REF_DIR, "tl_2024_23_cousub.shp")
COUSUB_GEO = os.path.join(REF_DIR, "farmingdale_4326.geojson")
COUSUB_UTM = os.path.join(REF_DIR, "farmingdale_utm19n.geojson")
COUSUB_WORK = os.path.join(REF_DIR, "farmingdale_spwest.geojson")

# ---- CRS ----
CRS_GEO = "EPSG:4326"        # output GeoJSON (WGS84)
CRS_WORK = "EPSG:26984"      # NAD83 / Maine State Plane West (m) — the maps' native grid
CRS_UTM = "EPSG:26919"       # UTM 19N (m) — kept for cross-town comparison
M_PER_FT = 0.3048

# ---- rendering ----
RENDER_DPI = 300

def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, f"{sheet}.pdf")
