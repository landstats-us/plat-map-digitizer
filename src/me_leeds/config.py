"""Central configuration for the Leeds, ME plat-map digitizer.

Leeds's tax maps are PROPERTY MAPs prepared by the James W. Sewall Company
(Old Town, ME), sourced from https://townofleeds.com/tax-information/ (WordPress
uploads dated 2026-08-17, uploaded 2026-09-29; superseding the older 2025-11-10
GoDaddy scans which lacked 2026 splits such as Map 1 lots 13A/13B/14A/14B/20B/
36-3/36-3A/53-1 and Map 9 lots 1A-2..1A-6).

- Maps 1-14: 14 base sheets at "1 INCH = 500 +/- FEET" (30.50 x 23.88 in,
  12200x10000 1-bit CCITTFaxDecode raster inside PDF; no vectors/text/GeoPDF).
- Map 15: INSET sheet of the Map 12 Androscoggin Lake north shore (Lakeshore Dr)
  at "1 INCH = 200 +/- FEET" (0.4x linear scale relative to Maps 1-14).

Tax commitment book: 2027 Real Estate Tax Commitment Book (dated 08/20/2026,
mil rate 12.700, 286 pages, native text), also from townofleeds.com.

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
PDF_DIR = os.path.join(DATA_DIR, "pdfs_2026")
LEGACY_PDF_DIR = os.path.join(DATA_DIR, "pdfs")
RASTER_DIR = os.path.join(DATA_DIR, "raster")
WORK_DIR = os.path.join(DATA_DIR, "work")
GEOREF_DIR = os.path.join(DATA_DIR, "georef")
REF_DIR = os.path.join(DATA_DIR, "reference")
TAX_ROLL_DIR = os.path.join(DATA_DIR, "tax_roll")
SHARED_REF_DIR = os.path.join(ROOT, "data", "reference")        # shared TIGER shapefile
OUTPUT_DIR = os.path.join(ROOT, "output", TOWN)
QA_DIR = os.path.join(ROOT, "qa", TOWN)
for _d in (PDF_DIR, RASTER_DIR, WORK_DIR, GEOREF_DIR, REF_DIR, TAX_ROLL_DIR, OUTPUT_DIR, QA_DIR):
    os.makedirs(_d, exist_ok=True)

# ---- source URLs ----
SOURCE_PAGE_URL = "https://townofleeds.com/tax-information/"
WP_UPLOAD_BASE = "https://townofleeds.com/wp-content/uploads/2026/09"
TAX_ROLL_URL = f"{WP_UPLOAD_BASE}/2027-Commitment-book.pdf"
TAX_ROLL_PDF = os.path.join(TAX_ROLL_DIR, "2027-Commitment-book.pdf")
TAX_ROLL_JSON = os.path.join(TAX_ROLL_DIR, "roll_2027.json")
TAX_YEAR = 2027
MIL_RATE = 12.700

# ---- sheets ----
SHEETS = [str(n) for n in range(1, 16)]    # "1".."15"
BASE_SHEETS = [str(n) for n in range(1, 15)]  # 1"=500' grid sheets
INSET_SHEETS = {"15": {"parent": "12", "scale_ft_per_in": 200.0}}
PARCEL_SHEETS = SHEETS

def pdf_url(sheet: str) -> str:
    return f"{WP_UPLOAD_BASE}/MAP-{sheet}.pdf"

def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, f"MAP-{sheet}.pdf")

def raster_path(sheet: str) -> str:
    return os.path.join(RASTER_DIR, f"{sheet}.png")

PLOT_SCALE_FT_PER_IN = 500.0

def scale_ft_per_in(sheet: str) -> float:
    if sheet in INSET_SHEETS:
        return INSET_SHEETS[sheet]["scale_ft_per_in"]
    return PLOT_SCALE_FT_PER_IN

# ---- Census reference (TIGER tl_2024_23_cousub, Leeds town) ----
COUSUBFP = "38565"
STATEFP = "23"            # Maine
COUNTYFP = "001"          # Androscoggin County
GEOID = "2300138565"
NAME = "Leeds"
ALAND_M2 = 103737920      # authoritative TIGER land area (m^2)
AWATER_M2 = 8699246       # ~7.7% water (Androscoggin Lake / rivers / ponds)
CENTROID_LATLON = (44.2953505, -70.1330740)   # TIGER INTPTLAT/INTPTLON
TIGER_COUSUB_SHP = os.path.join(SHARED_REF_DIR, "tl_2024_23_cousub.shp")
COUSUB_GEO = os.path.join(REF_DIR, "leeds_4326.geojson")
COUSUB_UTM = os.path.join(REF_DIR, "leeds_utm19n.geojson")
EDGES_UTM = os.path.join(REF_DIR, "leeds_edges_utm19n.geojson")

# ---- water (TIGER AREAWATER, Androscoggin Co 23001) ----
AREAWATER_URL = "https://www2.census.gov/geo/tiger/TIGER2024/AREAWATER/tl_2024_23001_areawater.zip"
TIGER_AREAWATER_SHP = os.path.join(SHARED_REF_DIR, "tl_2024_23001_areawater.shp")
WATER_UTM = os.path.join(REF_DIR, "leeds_water_utm19n.geojson")

# ---- CRS ----
CRS_GEO = "EPSG:4326"        # output GeoJSON (WGS84)
CRS_WORK = "EPSG:26919"      # UTM 19N (meters) — geometry ops / fitting
M_PER_FT = 0.3048

# ---- rendering / vectorization ----
RENDER_DPI = 300             # native 1-bit CCITT image is 400dpi (12200x10000); 300dpi is crisp
INK_THRESH = 140             # grayscale < this = ink (boundary linework)

# vectorize tuning (feet)
MIN_PARCEL_FT2 = 0.10 * 43560.0       # 0.10 ac (captures small Map 15 lakefront lots ~0.12-0.25 ac)
ROAD_SLIVER_HALFWIDTH_FT = 18.0       # max-inscribed-radius below this => sliver/road casing
ROAD_NARROW_HALFWIDTH_FT = 32.0       # below this AND low compactness => road corridor
ROAD_NARROW_COMPACT = 0.18
CONTAINER_MIN_ENCLOSED = 4            # drop a basin enclosing >= this many other basin centroids

# ---- DB target ----
DB_TABLE = "acquire.leeds_me"
