"""Central configuration for the Farmingdale, ME plat-map digitizer.

Farmingdale's April 1, 2026 tax maps (bundled PDFs on farmingdalemaine.org) are
monochrome vector GIS sheets (black parcel/townline/road strokes + blue water).
Parcels are FACES of a shared-edge black line network (0.72 pt parcel/road walls,
1.08 pt town/map-limit lines). The title block declares Maine State Plane West,
NAD 1983, US Feet — rotated -13.02 deg from page-up (matches the red north arrow
on every sheet and fits TIGER roads to median 9.3 m).

Exact PDF /VP /Measure scales:
  * Index (Map00Index_Final.pdf): 30.55931 ft/pt (~1in = 2200 ft)
  * Map01..Map20 ("1in = 200ft" printed): 6.11186 ft/pt (~1in = 440 ft, exact 5:1)
  * Map21..Map33 ("1in = 100ft" printed): 3.05593 ft/pt (~1in = 220 ft, exact 10:1)

Tax roll: FY2026/2027 Real Estate Tax Commitment Book (committed 08/05/2026,
mil rate 11.500, 2026 town-wide revaluation, 1,454 accounts reconciled to $0.00).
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

# Exact /VP /Measure scales (ft per PDF point), verified against TIGER roads (0.03% match)
FT_PER_PT_200 = 6.11186             # Map01..Map20 (~440 ft/in, 2.20x reduced)
FT_PER_PT_100 = 3.05593             # Map21..Map33 (~220 ft/in, 2.20x reduced)
FT_PER_PT_INDEX = 30.55931          # Index (~2200 ft/in, exact 5x / 10x ratios)
GRID_ROTATION_DEG = -13.020         # clockwise rotation from page-up to Maine SP West grid north

# Official April 2026 map bundle URLs and FY2026/2027 tax commitment book URL
MAPS_PAGE_URL = "https://www.farmingdalemaine.org/index.asp?SEC=1669CBB4-D22B-4FA7-A38F-65D7C1185D74"
MAPS_BASE_URL = (
    "https://www.farmingdalemaine.org/vertical/sites/"
    "%7B32B44972-31FB-40C4-A8E7-7D872AE7C7A6%7D/uploads/"
)
TAX_ROLL_URL = MAPS_BASE_URL + "2027_RE_Alpha_Tax_Commitment_Book.pdf"
TAX_YEAR = 2027                     # FY2026/2027 ("2027 Tax Commitment", assessed as of April 1, 2026)

SHEET_BUNDLE_MAP = {
    **{f"Map{n:02d}": "Maps_1_to_4.pdf" for n in range(1, 5)},
    **{f"Map{n:02d}": "Maps_5_to_8.pdf" for n in range(5, 9)},
    **{f"Map{n:02d}": "Maps_9_to_12.pdf" for n in range(9, 13)},
    **{f"Map{n:02d}": "Maps_13_to_16.pdf" for n in range(13, 17)},
    **{f"Map{n:02d}": "Maps_17_to_20.pdf" for n in range(17, 21)},
    **{f"Map{n:02d}": "Maps_21_to_24.pdf" for n in range(21, 25)},
    **{f"Map{n:02d}": "Maps_25_to_28.pdf" for n in range(25, 29)},
    **{f"Map{n:02d}": "Maps_29_to_31.pdf" for n in range(29, 32)},
    **{f"Map{n:02d}": "Maps_32_to_33.pdf" for n in range(32, 34)},
}


def sheet_source_url(sheet: str) -> str:
    return MAPS_BASE_URL + SHEET_BUNDLE_MAP.get(sheet, "Map00Index_Final.pdf")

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
