"""Central configuration for the Newfield, ME plat-map digitizer.

Newfield's tax maps (https://newfieldme.org/tax_maps.php) are the John E.
O'Donnell & Associates (Auburn ME, 1977) photogrammetric property maps — the SAME
surveyor lineage as Windsor (1976) and Pittston (1975). Unlike Pittston's modern
vector GIS PDFs, Newfield's are RASTER scans: every PDF page is a single 1584x2448
RGB image (no vector paths, no embedded text, no /Measure, no /GEO). So the parcel
linework must be VECTORIZED by image processing (like me_windsor), and the only
scale source is the printed "SCALE IN FEET" bar (no /Measure dict to read).

63 numbered detail sheets (Map 1..63) tile the town in an irregular layout shown on
the Index sheet; an Overview sheet draws the whole town on one page. Detail sheets
are windows of one photogrammetric compilation, so they share orientation; rural
sheets are 1in=400ft, village inset sheets are larger scale (read per-sheet).

All data/output/QA is namespaced under data/newfield, output/newfield, qa/newfield
so it never collides with the Windsor (root) or Pittston layers.

Modules import siblings flatly (`import config as C`); run them from this folder
or via run_all.py.
"""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))             # src/me_newfield
ROOT = os.path.dirname(os.path.dirname(PKG_DIR))                  # project root
TOWN = "newfield"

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
N_SHEETS = 63
PARCEL_SHEETS = [f"Map_{n}" for n in range(1, N_SHEETS + 1)]     # Map_1 .. Map_63
OVERVIEW_SHEETS = ["Index", "Overview"]
ALL_SHEETS = OVERVIEW_SHEETS + PARCEL_SHEETS

# scale: most detail sheets carry a "SCALE IN FEET  0-200-400" bar -> 1in=400ft.
# calibrate.py measures the bar per sheet; this is the fallback when the bar read
# fails. Village inset sheets are larger scale and are recovered from the bar.
FT_PER_PT_DEFAULT = 400.0 / 72.0      # 1in (72pt) = 400ft  -> 5.5556 ft/pt

# ---- rendering ----
# The embedded image is 1584x2448 (~144 dpi for this 17x11in page). We render the
# page at 300 dpi for processing headroom (mild upscale; helps morphology/OCR).
RENDER_DPI = 300
PAGE_W_PT, PAGE_H_PT = 1224.0, 792.0  # all sheets (landscape, page /Rotate 270)

# raster vectorization (watershed) thresholds
MIN_PARCEL_FT2 = 4000.0               # ~0.09 acre: drop slivers / text speckle
INK_THRESH = 215                      # grayscale < this = ink (linework/text; catches faint scans)
# Road/sliver rejection: a real lot is not a long thin ribbon. Drop a watershed
# basin that is a pure sliver, OR narrow AND elongated (a road corridor / road
# casing strip). The dropped land is re-absorbed into the flanking lots by the
# georeference gap-fill (so roads become part of adjacent lots, never standalone
# parcels). dmax = inscribed-circle radius (ft); compact = 4*pi*area/perim^2.
ROAD_SLIVER_HALFWIDTH_FT = 18.0       # inscribed radius below this => sliver, drop
ROAD_NARROW_HALFWIDTH_FT = 30.0       # narrow ...
ROAD_NARROW_COMPACT = 0.20            # ... AND elongated (low compactness) => road, drop

# ---- Census reference (TIGER tl_2024_23_cousub, Newfield town) ----
COUSUBFP = "48750"
STATEFP = "23"            # Maine
COUNTYFP = "031"         # York
GEOID = "2303148750"
NAMELSAD = "Newfield town"
# authoritative TIGER figures: ALAND/AWATER in m^2, interior point lat/lon
ALAND_M2 = 83577794
AWATER_M2 = 3019421
CENTROID_LATLON = (43.6380776, -70.8760109)
TIGER_COUSUB_SHP = os.path.join(SHARED_REF_DIR, "tl_2024_23_cousub.shp")
COUSUB_GEO = os.path.join(REF_DIR, "newfield_4326.geojson")
COUSUB_UTM = os.path.join(REF_DIR, "newfield_utm19n.geojson")

# ---- CRS ----
CRS_GEO = "EPSG:4326"        # output GeoJSON (WGS84)
CRS_WORK = "EPSG:26919"      # UTM 19N (meters) — geometry ops / fitting (Newfield ~ -70.88 lon)
M_PER_FT = 0.3048


def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, f"{sheet}.pdf")


def raster_path(sheet: str, dpi: int = RENDER_DPI) -> str:
    return os.path.join(RASTER_DIR, f"{sheet}_{dpi}.png")
