"""Central configuration for the Somerville, ME plat-map digitizer & tax-roll loader.

Somerville's 2024 "Property Map" series (Northern Geomantics, Inc., April 1, 2024)
is a set of 16 Esri ArcMap 10.4.1 **Geospatial PDFs** (+ Index) with:
  - Embedded NAD83 / UTM zone 19N georeferencing (/VP /BBox /Measure /LPTS /GPTS),
    rotated -12.0 deg; matches GDAL's PDF driver GeoTransform to <= 0.0003 m.
  - Clean PDF Optional Content Groups (OCGs): `Parcels_a`, `ROW`, `Other ROWs`,
    `Lakes, ponds, rivers`, `ME_HYD24_A`, `Hooks`, `Lots_48h`/`Lots_12h`,
    `Maps_48h`/`Maps_12h`, `Towns_48h`/`Towns_12h`.

Paired with the Town of Somerville 2026-2027 Real Estate Tax Commitment Book PDF
(dated 09/30/2026, mil rate 14.450, 103 pages, 556 accounts, $97,172,900 total).
"""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(PKG_DIR))
TOWN = "somerville"
TOWN_TITLE = "Somerville"
COUNTY = "Lincoln"
COUNTYFP = "015"
STATEFP = "23"
COUSUBFP = "69645"
GEOID = "2301569645"

TAX_YEAR = 2026
MIL_RATE = 14.450
MAPS_VINTAGE = "April 1, 2024 (Northern Geomantics, Inc., Esri ArcMap 10.4.1 GeoPDF)"
TAX_ROLL_VINTAGE = "2026-2027 Real Estate Tax Commitment Book (09/30/2026, mil rate 14.450)"

SOURCE_PAGE_URL = "https://www.somervillemaine.org/home/services/addressing-officer-tax-assessment"
TAX_ROLL_URL = "https://drive.google.com/file/d/1dWJivjEk37yZ4Zaasksg0YGLeiOhi6pC/view?usp=sharing"

DRIVE_IDS = {
    "Map01": "1oQsS67lWfLB_-3QafdR02Dng4ESNRDwh", "Map02": "1CHdUwl-o-e9oAd3eDQ1efrRmYmN-P0iT",
    "Map03": "11uvakhXRR3YlaJRNHhKsWrAjv6YixGat", "Map04": "16j-Ri4aK3QihFyle2jS59Sa3tP2jjWsW",
    "Map05": "1ylN5pZIAGZqEWkXF2zQDmoY-fNWL2ev1", "Map06": "1miZfq9eUFZufzfWeAxVWZKnFbih4MJUr",
    "Map07": "1MyHEeahynCDIHFOP9nTE7-1Bm7TrehDd", "Map08": "1sMgR8EY5_sR2thX6ZlQ2GzPbz0NDWcuU",
    "Map09": "1XXl5AfrJdk7K3NSUTFLW6Dhoggt_rl4k", "Map10": "11FR9gAge3Ab1j7o4JjUPkaM88JZZ58Lr",
    "Map11": "1uZ83rRKpRFlYstbGbiPmFbnUOzFjSYYO", "Map12": "1WdLSZfF3yPOyKacR9MPj2qhX2Dnk-lhj",
    "Map13": "1D8rrDZ5zv0jw9ygv9MGeuNtemphP0AOS", "Map14": "1NJh2b3qJkZ8_ZSAnkLY4ZlN0yV9SBZZi",
    "Map15": "1HyyCYbMKIIyk9xV4r-okXssVrRGlfuch", "Map16": "1VQj2UPCvF4kVsOBsq4t7gC4z3MChvv6-",
    "Index": "1S9oacPyYc0XDhj06899c-9CFySfI4sz4",
}

DATA_DIR = os.path.join(ROOT, "data", TOWN)
PDF_DIR = os.path.join(DATA_DIR, "pdfs")
TAX_ROLL_DIR = os.path.join(DATA_DIR, "tax_roll")
RASTER_DIR = os.path.join(DATA_DIR, "raster")
WORK_DIR = os.path.join(DATA_DIR, "work")
GEOREF_DIR = os.path.join(DATA_DIR, "georef")
REF_DIR = os.path.join(DATA_DIR, "reference")
SHARED_REF_DIR = os.path.join(ROOT, "data", "reference")
OUTPUT_DIR = os.path.join(ROOT, "output", TOWN)
QA_DIR = os.path.join(ROOT, "qa", TOWN)
for _d in (PDF_DIR, TAX_ROLL_DIR, RASTER_DIR, WORK_DIR, GEOREF_DIR, REF_DIR, OUTPUT_DIR, QA_DIR):
    os.makedirs(_d, exist_ok=True)

TAX_ROLL_PDF = os.path.join(TAX_ROLL_DIR, "commitment_2026_2027_re.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
VALIDATION_JSON = os.path.join(QA_DIR, "validation_report.json")
QA_PNG = os.path.join(QA_DIR, "final_parcels_vs_tiger.png")

DB_TABLE = "acquire.somerville_me"

# ---- sheets ----
# Maps 1-10 are the main 1"=400' grid; Maps 11-16 are 1"=100' INSET sheets.
RURAL_SHEETS = [f"Map{n:02d}" for n in range(1, 11)]
URBAN_SHEETS = [f"Map{n:02d}" for n in range(11, 17)]
PARCEL_SHEETS = RURAL_SHEETS + URBAN_SHEETS
OVERVIEW_SHEETS = ["Index"]
ALL_SHEETS = OVERVIEW_SHEETS + PARCEL_SHEETS

FT_PER_PT_RURAL = 400.0 / 72.0
FT_PER_PT_URBAN = 100.0 / 72.0

def ft_per_pt(sheet: str) -> float:
    try:
        n = int(sheet.replace("Map", ""))
    except ValueError:
        return FT_PER_PT_RURAL
    return FT_PER_PT_URBAN if n >= 11 else FT_PER_PT_RURAL

def sheet_num(sheet: str) -> int:
    return int(sheet.replace("Map", ""))

def sheet_url(sheet: str) -> str:
    fid = DRIVE_IDS.get(sheet)
    return f"https://drive.google.com/file/d/{fid}/view?usp=sharing" if fid else SOURCE_PAGE_URL

def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, f"{sheet}.pdf")

# ---- vector geometry params (UTM meters) ----
COL_TOWNLINE = (0.2, 0.2, 0.2)
TOWNLINE_MIN_WIDTH = 1.5
COLOR_TOL = 0.06
SNAP_GRID_M = 0.05          # 5 cm snap grid in UTM 19N to close microscopic PDF gaps
MIN_PARCEL_M2 = 50.0        # ignore tiny annotation boxes/slivers < 50 m^2

# ---- Census reference ----
ALAND_M2 = 56817709
AWATER_M2 = 2261495
CENTROID_LATLON = (44.2892739, -69.4857471)
TIGER_COUSUB_SHP = os.path.join(SHARED_REF_DIR, "tl_2024_23_cousub.shp")
COUSUB_GEO = os.path.join(REF_DIR, "somerville_4326.geojson")
COUSUB_UTM = os.path.join(REF_DIR, "somerville_utm19n.geojson")

# ---- CRS ----
CRS_GEO = "EPSG:4326"
CRS_NAD83 = "EPSG:4269"
CRS_WORK = "EPSG:26919"      # NAD83 / UTM zone 19N
M_PER_FT = 0.3048
ACRES_PER_M2 = 1.0 / 4046.8564224
