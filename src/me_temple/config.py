"""Central configuration for the Temple, ME plat-map digitizer.

Temple's tax maps were prepared by **Acme Engineering & Design, Inc. (Chesterville,
ME) in 1976**, digitized by **R. Mitchell & Associates (Temple, ME)** and updated by
the town assessors through **December 2005** (the "Temple_2005" set). Each sheet is a
36x24 inch landscape page whose parcel LINEWORK is a baked-in **1-bit CCITT raster**
(~14400x9984 px) -- there are NO extractable vector paths, NO vector text layer and
NO /Measure scale dict. So parcels are recovered by image processing (watershed
vectorization) + OCR, exactly like the Windsor / Newfield / Cornish / Leeds raster
pipelines -- NOT the Pittston/Somerville vector path.

Sheet set (13 PDFs, hosted on townoftemple.org/wp-content/uploads/2020/06/):
  * R1..R9   rural detail/overview sheets
  * U1,U2,U4,U6  urban village blow-ups (U3,U5 do not exist)
There is NO separate Index or Overall sheet; the smallest-scale rural sheet doubles
as a whole-town overview (see OVERVIEW_SHEETS, set from recon).

Unlike Leeds, Temple PRINTS BOTH per-lot ACREAGE ("154 AC.") and boundary frontage
DIMENSIONS ("2616.58'") -> both are OCR'd (labels.py) and used to reconcile areas and
calibrate the ground scale (validate.py). Scale is stated PER SHEET in the title block
("Scale 1" = NNN'") and VARIES by sheet (R1=500', R9=600', R5=800', urban ~200') --
there is no single town scale, so each sheet carries its own scale_ft_per_in.

Temple = Franklin County, ME (cousubfp 75980). A roughly square town (~11.7 km E-W x
~13.3 km N-S) with only ~0.65% water (eight small named ponds: Staples, Drury, Varnum,
Jessie, Grants, Mud, Holman, Ballard) -> a light TIGER AREAWATER mask excludes them.

All Temple data/output/QA is namespaced under data/temple, output/temple, qa/temple so
it never collides with the other town layers. Modules import siblings flatly
(`import config as C`); run them from this folder or via run_all.py.
"""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))            # src/me_temple
ROOT = os.path.dirname(os.path.dirname(PKG_DIR))                 # project root
TOWN = "temple"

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
# Canonical sheet keys are the map ids ("R1".."R9","U1",...); the PDF basename uses the
# town's "Temple_2005-<R|U>-<NNN>" convention.
#
# Layout (from a 13-agent recon fan-out, cross-validated for adjacency symmetry, HIGH
# confidence): the 9 RURAL sheets tile the whole town in a clean 3x3 grid; there is NO
# index/overview sheet. The 4 URBAN sheets (U1,U2,U4,U6) are village BLOW-UPS of
# sub-areas of R9 (the SE sheet) -- they are NOT separate tiles, so they are handled
# apart from the tiling (see urban.py) to avoid duplicating R9's village parcels.
RURAL_SHEETS = [f"R{n}" for n in range(1, 10)]            # R1..R9  (the 3x3 tiling)
URBAN_SHEETS = ["U1", "U2", "U4", "U6"]                   # blow-ups of R9; U3,U5 absent
ALL_SHEETS = RURAL_SHEETS + URBAN_SHEETS

# The sheets that tile the town and form the primary parcel fabric.
GRID_SHEETS = RURAL_SHEETS
PARCEL_SHEETS = RURAL_SHEETS


def _pdf_basename(sheet: str) -> str:
    kind = sheet[0]                                       # 'R' or 'U'
    num = int(sheet[1:])
    return f"Temple_2005-{kind}-{num:03d}.pdf"            # Temple_2005-R-001.pdf


def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, _pdf_basename(sheet))


def raster_path(sheet: str) -> str:
    return os.path.join(RASTER_DIR, f"{sheet}.png")


# scale: feet of ground per inch of paper, read from each sheet's title-block
# "Scale 1" = NNN'". VARIES per sheet. Filled from recon; refined/validated against the
# printed acreages + dimensions by the global fit. (Values confirmed by sheet recon.)
SHEET_SCALE_FT_PER_IN = {
    "R1": 500.0, "R2": 600.0, "R3": 500.0, "R4": 800.0, "R5": 800.0,
    "R6": 600.0, "R7": 600.0, "R8": 800.0, "R9": 600.0,
    "U1": 200.0, "U2": 200.0, "U4": 200.0, "U6": 100.0,
}


def scale_ft_per_in(sheet: str) -> float:
    return SHEET_SCALE_FT_PER_IN.get(sheet, 500.0)


# ---- Census reference (TIGER tl_2024_23_cousub, Temple town) ----
COUSUBFP = "75980"
STATEFP = "23"            # Maine
COUNTYFP = "007"          # Franklin County
GEOID = "2300775980"
NAME = "Temple"
ALAND_M2 = 92006328       # authoritative TIGER land area (m^2) ~ 22,735 ac
AWATER_M2 = 597791        # ~0.65% water (eight small ponds)
CENTROID_LATLON = (44.6965860, -70.2672030)   # TIGER INTPTLAT/INTPTLON
TIGER_COUSUB_SHP = os.path.join(SHARED_REF_DIR, "tl_2024_23_cousub.shp")
COUSUB_GEO = os.path.join(REF_DIR, "temple_4326.geojson")
COUSUB_UTM = os.path.join(REF_DIR, "temple_utm19n.geojson")

# ---- water (TIGER AREAWATER, Franklin Co 23007) ----
AREAWATER_URL = "https://www2.census.gov/geo/tiger/TIGER2024/AREAWATER/tl_2024_23007_areawater.zip"
TIGER_AREAWATER_SHP = os.path.join(SHARED_REF_DIR, "tl_2024_23007_areawater.shp")
WATER_UTM = os.path.join(REF_DIR, "temple_water_utm19n.geojson")

# ---- CRS ----
CRS_GEO = "EPSG:4326"        # output GeoJSON (WGS84)
CRS_WORK = "EPSG:26919"      # UTM 19N (meters) — geometry ops / fitting
M_PER_FT = 0.3048

# ---- rendering / vectorization ----
RENDER_DPI = 300             # raster render DPI (native 1-bit image is ~400dpi on 36x24in)
INK_THRESH = 150             # grayscale < this = ink (boundary linework)

# vectorize tuning (feet). MIN_PARCEL_FT2: a real lot floor; small village lots on a
# 200ft urban map are ~0.1 ac. Road/sliver rejection: a real lot is not a thin ribbon
# (the land it sits on is reclaimed by gap-fill into the flanking lots).
MIN_PARCEL_FT2 = 0.12 * 43560.0       # 0.12 ac
ROAD_SLIVER_HALFWIDTH_FT = 22.0       # max-inscribed-radius below this => sliver/road casing
ROAD_NARROW_HALFWIDTH_FT = 40.0       # below this AND low compactness => road corridor
ROAD_NARROW_COMPACT = 0.20
CONTAINER_MIN_ENCLOSED = 5            # drop a basin enclosing >= this many other basin centroids
