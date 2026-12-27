"""Central configuration for the Otisfield, ME plat-map digitizer.

Otisfield's 2026 tax maps are in the John E. O'Donnell & Associates (Auburn, ME)
raster lineage (same vendor as Windsor / Newfield / Cornish): each sheet is a
30x24in page whose parcel LINEWORK is a baked-in raster image, NOT extractable
vectors. So parcels are recovered by image processing (watershed vectorization)
+ OCR, exactly like the Windsor/Newfield/Cornish raster pipelines -- unlike the
vector towns (Pittston, Somerville, Farmingdale).

Sheets:
  * overview : Cover, Index   (Index gives the sheet layout grid -> placement)
  * rural    : R01..R13       (large-lot sheets, 1in = 400/500 ft, calibrated)
  * urban    : U01..U21 + U09A (village/lakeshore detail, 1in = 100 ft)

Otisfield is a TALL, NARROW town (Oxford County): ~10.8 km E-W x ~18.1 km N-S,
with significant water (~9.75% of the cousub -- Thompson Lake along the W edge,
plus Pleasant/Saturday/Heart/Hancock/Moose Ponds). Water is excluded via the
TIGER AREAWATER mask (cousub - water == ALAND), so it is never parcelled and
coverage is measured against LAND.

All Otisfield data/output/QA is namespaced under data/otisfield, output/otisfield,
qa/otisfield. Modules import siblings flatly (`import config as C`); run them from
this folder or via run_all.py.
"""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))            # src/me_otisfield
ROOT = os.path.dirname(os.path.dirname(PKG_DIR))                 # project root
TOWN = "otisfield"
PREFIX = "Otisfield 2026 "        # remote S3 basename prefix (note the spaces)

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
RURAL_SHEETS = [f"R{n:02d}" for n in range(1, 14)]              # R01..R13
URBAN_SHEETS = [f"U{n:02d}" for n in range(1, 22)] + ["U09A"]   # U01..U21 + U09A
URBAN_SHEETS = sorted(URBAN_SHEETS, key=lambda s: (int(s[1:3]), s))  # keep U09 before U09A
PARCEL_SHEETS = RURAL_SHEETS + URBAN_SHEETS
OVERVIEW_SHEETS = ["Cover", "Index"]
ALL_SHEETS = OVERVIEW_SHEETS + PARCEL_SHEETS

# Remote filename extension is mixed-case on S3 (most ".PDF", R02 is ".pdf").
# download.py tries both; locally everything is saved as "<sheet>.pdf".
REMOTE_EXT = {s: "PDF" for s in ALL_SHEETS}
REMOTE_EXT["R02"] = "pdf"

# Two raster classes (see render.py / classification):
#   * 1-bit CCITT linework (~17600x14050 px, ~587dpi): crisp boundary raster + a
#     sparse extractable vector-text layer + an embedded /Measure scale dict.
#   * flattened RGB image (6000x4800, 200dpi native): one color image, NO vector
#     text, NO /Measure -> scale from the group fallback, all labels via OCR.
FLATTENED_SHEETS = {"R12", "U02", "U03", "U04", "U05", "U07", "U09A", "U11",
                    "U12", "U13", "U14", "U15", "U16", "U18", "U19", "U20"}

# scale: feet of ground per inch of paper. O'Donnell rural sheets are typically
# 1in=400 or 500ft and urban 1in=100ft; the TRUE scale is calibrated per-sheet
# from the embedded /Measure dict or the printed scale bar (calibrate.py), never
# trusted from the legend text. These are fallbacks until calibration runs.
RURAL_FALLBACK_FT_PER_IN = 500.0
URBAN_FALLBACK_FT_PER_IN = 100.0

# Sheets whose true printed scale bar differs from the group fallback (verified
# visually from the printed scale bar AND from parcel acreage ratios; U20 has no
# /Measure dict because it is a flattened RGB scan, U21 has /Measure=200.0).
SCALE_OVERRIDES_FT_PER_IN = {
    "U20": 200.0,
    "U21": 200.0,
}

def scale_ft_per_in(sheet: str) -> float:
    if sheet in SCALE_OVERRIDES_FT_PER_IN:
        return SCALE_OVERRIDES_FT_PER_IN[sheet]
    return URBAN_FALLBACK_FT_PER_IN if sheet.startswith("U") else RURAL_FALLBACK_FT_PER_IN

# ---- Census reference (TIGER tl_2024_23_cousub, Otisfield town) ----
COUSUBFP = "55960"
STATEFP = "23"            # Maine
COUNTYFP = "017"          # Oxford County
GEOID = "2301755960"
NAME = "Otisfield"
ALAND_M2 = 103412686      # authoritative TIGER land area (m^2)
AWATER_M2 = 11178247      # ~9.75% water (Thompson Lake + ponds)
CENTROID_LATLON = (44.0906202, -70.5494194)   # TIGER INTPTLAT/INTPTLON
TIGER_COUSUB_SHP = os.path.join(SHARED_REF_DIR, "tl_2024_23_cousub.shp")
COUSUB_GEO = os.path.join(REF_DIR, "otisfield_4326.geojson")
COUSUB_UTM = os.path.join(REF_DIR, "otisfield_utm19n.geojson")

# ---- water (TIGER AREAWATER, Oxford Co 23017) ----
AREAWATER_URL = "https://www2.census.gov/geo/tiger/TIGER2024/AREAWATER/tl_2024_23017_areawater.zip"
TIGER_AREAWATER_SHP = os.path.join(SHARED_REF_DIR, "tl_2024_23017_areawater.shp")
WATER_UTM = os.path.join(REF_DIR, "otisfield_water_utm19n.geojson")

# ---- CRS ----
CRS_GEO = "EPSG:4326"        # output GeoJSON (WGS84)
CRS_WORK = "EPSG:26919"      # UTM 19N (meters) — geometry ops / fitting
M_PER_FT = 0.3048

# Compilation tilt: the 1969 O'Donnell compilation (and every detail sheet) is
# drawn rotated so the long town fits the landscape page. The detail-sheet content
# is therefore tilted ~46deg from true north (measured from the sheets' north arrow,
# confirmed: lot lines run lower-left->upper-right). The INDEX, by contrast, is drawn
# north-up (its silhouette fits the cousub at ~0deg rotation). So: place each sheet's
# CONTENT rotated by CONTENT_ROT_DEG to align it to UTM north; place each sheet's
# CENTRE by its north-up position on the Index (index.SHEET_CENTERS_FRAC). Sign/exact
# value verified by the placed-mosaic overlay (georeference.py preview).
CONTENT_ROT_DEG = 46.0

# ---- rendering / vectorization ----
RENDER_DPI = 300             # raster render DPI for vectorization
INK_THRESH = 140             # grayscale < this = ink (boundary linework)

# vectorize tuning (feet) — refined during inspection.
MIN_PARCEL_FT2 = 0.18 * 43560.0       # 0.18 ac floor for a real lot
ROAD_SLIVER_HALFWIDTH_FT = 22.0       # max-inscribed-radius below this => sliver/road casing
ROAD_NARROW_HALFWIDTH_FT = 38.0       # below this AND low compactness => road corridor
ROAD_NARROW_COMPACT = 0.20
CONTAINER_MIN_ENCLOSED = 4            # drop a basin enclosing >= this many other basins

def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, f"{sheet}.pdf")

def raster_path(sheet: str) -> str:
    return os.path.join(RASTER_DIR, f"{sheet}.png")
