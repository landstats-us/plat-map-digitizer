"""Central configuration for the Livermore, ME plat-map digitizer.

Livermore's 2026 tax maps are John E. O'Donnell & Associates (Auburn, ME)
plots in the SAME lineage as Windsor's / Cornish's: each sheet is a large-format
page whose parcel LINEWORK is a baked raster image (1-bit CCITT linework on most
sheets, a flattened RGB raster on some), NOT extractable vectors. So parcels are
recovered by image processing (watershed vectorization) + OCR, like the Windsor /
Newfield / Cornish raster pipelines -- NOT the Pittston vector-path path.

Sheet set (45 PDFs, hosted on jeo-cama-files.s3.amazonaws.com/livermore/):
  * Cover, Index, Overall            -- key/overview sheets (no parcels of their own)
  * R01..R14   rural  (1in = 500ft)  -- tile the whole town on a reconstructed grid
  * U01..U28   urban  (1in = 100ft)  -- village blow-ups that OVERLAP the rural grid

Two raster classes are handled uniformly by render.py (it rasterizes the whole page
to grayscale at RENDER_DPI, so it doesn't matter how the linework is stored):
  * 1-bit linework sheets carry a sparse extractable vector-text layer + a /Measure
    scale dict (calibrate.py reads it: rural C~6.94 -> 1in=500ft; urban C~1.39 ->
    1in=100ft).
  * flattened RGB sheets carry NO text layer and NO /Measure -> scale = group fallback
    and labels come from OCR.

Livermore = Androscoggin County, ME. A tall-ish town (~11 km E-W x ~11 km N-S) with
modest water (Androscoggin River on the east; ~4.5% of the cousub). NOTE: do not
confuse with the separate town of Livermore Falls (cousubfp 40770) to the NE.

All Livermore data/output/QA is namespaced under data/livermore, output/livermore,
qa/livermore so it never collides with the other town layers at the project root.
Modules import siblings flatly (`import config as C`); run them from this folder or
via run_all.py (which runs each as a subprocess from this dir).
"""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))            # src/me_livermore
ROOT = os.path.dirname(os.path.dirname(PKG_DIR))                 # project root
TOWN = "livermore"
PREFIX = "Livermore 2026 "        # PDF basename prefix; sheet + ".PDF" appended
SOURCE_URL = "https://jeodonnell.com/cama/livermore/"
TAX_YEAR = 2026
DB_TABLE = "acquire.livermore_me"

DATA_DIR = os.path.join(ROOT, "data", TOWN)
PDF_DIR = os.path.join(DATA_DIR, "pdfs")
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

# ---- sheets ----
RURAL_SHEETS = [f"R{n:02d}" for n in range(1, 15)]    # R01..R14  (1in = 500ft)
URBAN_SHEETS = [f"U{n:02d}" for n in range(1, 29)]    # U01..U28  (1in = 100ft)
PARCEL_SHEETS = RURAL_SHEETS + URBAN_SHEETS
OVERVIEW_SHEETS = ["Cover", "Index", "Overall"]
ALL_SHEETS = OVERVIEW_SHEETS + PARCEL_SHEETS

# Sheets flattened to a single RGB image (n_img=1, ~9000x7200 @300dpi in 2026: no 1-bit
# linework layer, no vector text, no /Measure dict). Determined by probing all 45 2026 PDFs.
# U19, U20, U21, U24 were upgraded in July 2026 to 1-bit CCITT linework with /Measure dicts.
FLATTENED_SHEETS = {"Cover", "Index", "Overall",
                    "U02", "U04", "U05", "U06", "U08", "U12", "U14", "U15", "U17",
                    "U18", "U23", "U28"}

# Sheets whose 2026 PDF differs from 2025 (updated July 2026 or upgraded to 9000x7200).
UPDATED_2026_SHEETS = [
    "R01", "R02", "R03", "R04", "R06", "R07", "R08", "R11", "R12",
    "U02", "U04", "U05", "U06", "U08", "U12", "U14", "U15", "U17",
    "U18", "U19", "U20", "U21", "U23", "U24", "U25", "U28",
]

# scale: feet of ground per inch of paper. Authoritative source is each sheet's
# embedded /Measure dict (rural C=6.94439 -> 1in=500ft; urban C=1.38888 ->
# 1in=100ft). calibrate.py reads it per-sheet; flattened sheets fall back here.
SHEET_SCALE_FT_PER_IN = {**{s: 500.0 for s in RURAL_SHEETS},
                         **{s: 100.0 for s in URBAN_SHEETS}}
RURAL_FALLBACK_FT_PER_IN = 500.0
URBAN_FALLBACK_FT_PER_IN = 100.0

def scale_ft_per_in(sheet: str) -> float:
    return URBAN_FALLBACK_FT_PER_IN if sheet.startswith("U") else RURAL_FALLBACK_FT_PER_IN

# ---- Census reference (TIGER tl_2024_23_cousub, Livermore town) ----
COUSUBFP = "40665"
STATEFP = "23"            # Maine
COUNTYFP = "001"          # Androscoggin County
GEOID = "2300140665"
NAME = "Livermore"
ALAND_M2 = 97435658       # authoritative TIGER land area (m^2)
AWATER_M2 = 4596036       # ~4.5% water (Androscoggin River / Bartlett & Brettuns ponds)
CENTROID_LATLON = (44.4116381, -70.2161865)   # TIGER INTPTLAT/INTPTLON
TIGER_COUSUB_SHP = os.path.join(SHARED_REF_DIR, "tl_2024_23_cousub.shp")
COUSUB_GEO = os.path.join(REF_DIR, "livermore_4326.geojson")
COUSUB_UTM = os.path.join(REF_DIR, "livermore_utm19n.geojson")

# in-town water: TIGER AREAWATER for Androscoggin County (23001), clipped to cousub
TIGER_WATER_SHP = os.path.join(SHARED_REF_DIR, f"tl_2024_23{COUNTYFP}_areawater.shp")
WATER_GEO = os.path.join(REF_DIR, "livermore_water_4326.geojson")
WATER_UTM = os.path.join(REF_DIR, "livermore_water_utm19n.geojson")
ROADS_UTM = os.path.join(REF_DIR, "livermore_roads_utm19n.geojson")
JEO_SUMMARY_JSON = os.path.join(TAX_ROLL_DIR, "jeo_cama_summary.json")
JEO_CARDS_JSONL = os.path.join(TAX_ROLL_DIR, "jeo_cards.jsonl")
TAX_ROLL_JSON = os.path.join(TAX_ROLL_DIR, "livermore_2026_tax_roll.json")
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")

# ---- CRS ----
CRS_GEO = "EPSG:4326"        # output GeoJSON (WGS84)
CRS_WORK = "EPSG:26919"      # UTM 19N (meters) — geometry ops / fitting
M_PER_FT = 0.3048

# ---- rendering / vectorization ----
RENDER_DPI = 300             # raster render DPI for vectorization (large-format page)

def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, f"{PREFIX}{sheet}.pdf")
