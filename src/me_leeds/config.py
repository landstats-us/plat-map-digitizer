"""Central configuration for the Leeds, ME plat-map digitizer.

Leeds's tax maps are **PROPERTY MAPs prepared by the James W. Sewall Company
(Old Town, ME)** — 15 photogrammetric sheets at a uniform plotted scale of
**1 inch = 500 feet**. Each PDF is a single baked-in grayscale raster image
(~12200x10000 px on a 30.5x24.25in page); there are NO embedded vector paths,
NO text layer and NO /Measure dict. So parcels are recovered by image processing
(watershed vectorization) + OCR, exactly like the Windsor/Newfield/Cornish raster
pipelines — NOT the Pittston vector path.

There is NO index sheet and NO overall sheet: all 15 are detail sheets. Sheet
adjacency is printed on the maps themselves — interior neatline edges are
"MATCH LINE"s labelled with the adjacent Leeds map number; exterior edges carry
the neighbouring TOWN name (WALES, MONMOUTH, GREENE, TURNER, LIVERMORE, WAYNE,
LEWISTON ...). The 15-sheet layout is reconstructed from that adjacency
(sheet_layout.py, a reviewed lookup verified by overlay).

Leeds is a TALL, NARROW town (~9.9 km E-W x ~18.4 km N-S) with significant water
(Androscoggin Lake / Allen Pond, ~7.7% of the cousub).

All Leeds data/output/QA is namespaced under data/leeds, output/leeds, qa/leeds.
Modules import siblings flatly (`import config as C`); run them from this folder
or via run_all.py.
"""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))            # src/me_leeds
ROOT = os.path.dirname(os.path.dirname(PKG_DIR))                 # project root
TOWN = "leeds"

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
SHEETS = [str(n) for n in range(1, 16)]    # "1".."15"
PARCEL_SHEETS = SHEETS

def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, f"Map_{sheet}.pdf")

def raster_path(sheet: str) -> str:
    return os.path.join(RASTER_DIR, f"{sheet}.png")

# scale: feet of ground per inch of paper. Sewall plotted every Leeds sheet at
# "1 INCH = 500 FEET" (title block). No /Measure dict to verify against, so this
# is the nominal plot scale; the global silhouette->cousub ICP fit refines the
# true ground scale (absorbing the "+/-" photo-reduction wobble).
PLOT_SCALE_FT_PER_IN = 500.0

def scale_ft_per_in(sheet: str) -> float:
    return PLOT_SCALE_FT_PER_IN

# ---- Census reference (TIGER tl_2024_23_cousub, Leeds town) ----
COUSUBFP = "38565"
STATEFP = "23"            # Maine
COUNTYFP = "001"          # Androscoggin County
GEOID = "2300138565"
NAME = "Leeds"
ALAND_M2 = 103737920      # authoritative TIGER land area (m^2)
AWATER_M2 = 8699246       # ~7.7% water (Androscoggin Lake / Allen Pond)
CENTROID_LATLON = (44.2953505, -70.1330740)   # TIGER INTPTLAT/INTPTLON
TIGER_COUSUB_SHP = os.path.join(SHARED_REF_DIR, "tl_2024_23_cousub.shp")
COUSUB_GEO = os.path.join(REF_DIR, "leeds_4326.geojson")
COUSUB_UTM = os.path.join(REF_DIR, "leeds_utm19n.geojson")

# ---- water (TIGER AREAWATER, Androscoggin Co 23001) ----
# Leeds is ~7.7% water (Androscoggin Lake 1374ac, Androscoggin/Dead Rivers, ponds).
# cousub MINUS this water == TIGER ALAND exactly, so it is the authoritative water
# mask: water is excluded from the parcel fabric + gap-fill, and coverage is measured
# against LAND (cousub - water). Source AREAWATER zip cached in the shared ref dir.
AREAWATER_URL = "https://www2.census.gov/geo/tiger/TIGER2024/AREAWATER/tl_2024_23001_areawater.zip"
TIGER_AREAWATER_SHP = os.path.join(SHARED_REF_DIR, "tl_2024_23001_areawater.shp")
WATER_UTM = os.path.join(REF_DIR, "leeds_water_utm19n.geojson")

# ---- CRS ----
CRS_GEO = "EPSG:4326"        # output GeoJSON (WGS84)
CRS_WORK = "EPSG:26919"      # UTM 19N (meters) — geometry ops / fitting
M_PER_FT = 0.3048

# ---- rendering / vectorization ----
RENDER_DPI = 300             # raster render DPI (native image is ~400dpi on a 30x24in page)
INK_THRESH = 140             # grayscale < this = ink (boundary linework)

# vectorize tuning (feet). MIN_PARCEL_FT2: a real lot floor; small village lots on
# a 500ft map are ~0.2ac. Road/sliver rejection: a real lot is not a thin ribbon
# (the land it sits on is reclaimed by gap-fill into the flanking lots).
MIN_PARCEL_FT2 = 0.18 * 43560.0       # 0.18 ac
ROAD_SLIVER_HALFWIDTH_FT = 22.0       # max-inscribed-radius below this => sliver/road casing
ROAD_NARROW_HALFWIDTH_FT = 38.0       # below this AND low compactness => road corridor
ROAD_NARROW_COMPACT = 0.20
CONTAINER_MIN_ENCLOSED = 4            # drop a basin enclosing >= this many other basin centroids
                                      # (zoning-district boundary curves / block outlines)
