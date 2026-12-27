"""Configuration for the New Canada, Maine parcel digitization pipeline."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]  # plat-map-digitizer/
SLUG = "newcanada"

TOWN_NAME = "New Canada"
COUNTY_NAME = "Aroostook"
COUNTY_GEOID = "23003"
COSBIDFP = "2300348575"
TIGER_ACRES_REF = 23278.4  # From prompt metadata; PostGIS scratch_me_cousub area computed dynamically

UTM_CRS = "EPSG:26919"  # NAD83 / UTM zone 19N (matches GeoPDF native CRS)
OUT_CRS = "EPSG:4326"

DB_TABLE = "acquire.newcanada_me"
DB_HOST = "graybase"
DB_NAME = "landstats"
DB_USER = "claude"

SOURCE_PDF_URL = "https://www.nmgis.com/_files/ugd/40a5c6_ae4cd8fc205e4f02a3e64db148f5a243.pdf"
AERIAL_INDEX_URL = "https://www.nmgis.com/_files/ugd/40a5c6_da839ca85ac445a29c7f48419383e0ef.pdf"
SOURCE_SITE_URL = "https://www.nmgis.com/"
NMGIS_SAMPLE_URL = (
    "https://services8.arcgis.com/tP1IS9NvZ4FqQDt6/arcgis/rest/services/"
    "Tax_Parcel_Sample/FeatureServer/0"
)

DATA_DIR = BASE_DIR / "data" / SLUG
RAW_DIR = DATA_DIR / "raw"
REF_DIR = DATA_DIR / "reference"
INTERMEDIATE_DIR = DATA_DIR / "intermediate"
OUTPUT_DIR = BASE_DIR / "output" / SLUG
QA_DIR = BASE_DIR / "qa" / SLUG

TAX_MAP_PDF = RAW_DIR / "2026_Tax_Map_Set.pdf"
BOUNDARY_GEOJSON = REF_DIR / "newcanada_boundary.geojson"
NMGIS_SAMPLE_26919_JSON = REF_DIR / "nmgis_tm1_sample_26919.json"

SHEET_TABLES_JSON = INTERMEDIATE_DIR / "sheet_tables.json"
RAW_PARCELS_GEOJSON = INTERMEDIATE_DIR / "raw_parcels_utm.geojson"
SHEETS_GEOJSON = INTERMEDIATE_DIR / "sheets_utm.geojson"
WATERBODIES_GEOJSON = INTERMEDIATE_DIR / "waterbodies_utm.geojson"
HOOKS_GEOJSON = INTERMEDIATE_DIR / "hooks_utm.geojson"
LABELED_PARCELS_GEOJSON = INTERMEDIATE_DIR / "labeled_parcels_utm.geojson"

FINAL_PARCELS_GEOJSON = OUTPUT_DIR / "newcanada_parcels.geojson"
FINAL_PARCELS_UTM_GEOJSON = OUTPUT_DIR / "newcanada_parcels_utm.geojson"
VALIDATION_REPORT_JSON = QA_DIR / "validation_report.json"

# 1-indexed PDF pages in 2026_Tax_Map_Set.pdf
INDEX_PAGE = 1
SHEET_PAGES = {
    "1": 3,
    "2A": 4,
    "2B": 5,
    "2C": 6,
    "3": 7,
}

# Fill RGB colors (rounded to 3 decimals) for TaxMapBoundary Index layer on Page 1
SHEET_FILL_COLORS = {
    (1.0, 0.922, 0.745): "1",
    (0.745, 0.91, 1.0): "2A",
    (1.0, 1.0, 0.745): "2B",
    (0.827, 1.0, 0.745): "2C",
    (1.0, 0.745, 0.745): "3",
}

M2_PER_ACRE = 4046.8564224
SLIVER_HOLE_MAX_M2 = 50.0  # Absorb interior holes smaller than ~0.012 ac (non-water rounding slivers)
OVERLAP_TOL_M2 = 0.01
