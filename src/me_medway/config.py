"""Configuration for the Town of Medway, Maine (Penobscot County) tax-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

WEBSITE_URL = "https://www.medwaymaine.org/"
SOURCE_URL = "https://www.medwaymaine.org/pdf/tax-maps.pdf"
MAPS_PDF_URL = "https://www.medwaymaine.org/pdf/tax-maps.pdf"
COMMITMENT_URL = "https://www.medwaymaine.org/pdf/real-estate-tax.pdf?dte=20231005"
PDF_NAME = "tax-maps.pdf"

TOWN_NAME = "Medway"
TOWN_ZIP = "04460"
STATE_ABBR = "ME"
COUNTY_GEOID = "23019"
COSUBFP = "45005"
COUSUB_FULL = "2301945005"
TAX_YEAR = 2023
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "medway")
RAW_DIR = os.path.join(DATA_DIR, "raw")
IMG_DIR = os.path.join(DATA_DIR, "images")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "medway")
QA_DIR = os.path.join(REPO_ROOT, "qa", "medway")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

MAPS_PDF = os.path.join(RAW_DIR, "tax-maps.pdf")
COMMITMENT_PDF = os.path.join(RAW_DIR, "real-estate-tax.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2023.json")

COUSUB_GEO = os.path.join(REF_DIR, "medway_boundary.geojson")
EDGES_GEO = os.path.join(REF_DIR, "medway_edges.geojson")
WATER_GEO = os.path.join(REF_DIR, "medway_water.geojson")
NEIGHBORS_GEO = os.path.join(REF_DIR, "neighbors.geojson")

# 19 pages in tax-maps.pdf: page k == Map k
# Map 1: town-wide overview & large lots 1-1..1-8 (~1"=2000', scale bar 0-5000 ft)
# Maps 2..11: rural/corridor sheets (nominal 1"=400' on original sheet, reduced to 17"x11")
# Maps 12..19: village/corridor detail sheets (nominal 1"=200' on original sheet, reduced to 17"x11")
SHEETS = {
    "1":  {"page": 1,  "image": "map_1.png",  "kind": "overview", "nominal_scale_ft_per_in": 2000.0},
    "2":  {"page": 2,  "image": "map_2.png",  "kind": "rural",    "nominal_scale_ft_per_in": 400.0},
    "3":  {"page": 3,  "image": "map_3.png",  "kind": "rural",    "nominal_scale_ft_per_in": 400.0},
    "4":  {"page": 4,  "image": "map_4.png",  "kind": "rural",    "nominal_scale_ft_per_in": 400.0},
    "5":  {"page": 5,  "image": "map_5.png",  "kind": "rural",    "nominal_scale_ft_per_in": 400.0},
    "6":  {"page": 6,  "image": "map_6.png",  "kind": "rural",    "nominal_scale_ft_per_in": 400.0},
    "7":  {"page": 7,  "image": "map_7.png",  "kind": "rural",    "nominal_scale_ft_per_in": 400.0},
    "8":  {"page": 8,  "image": "map_8.png",  "kind": "rural",    "nominal_scale_ft_per_in": 400.0},
    "9":  {"page": 9,  "image": "map_9.png",  "kind": "rural",    "nominal_scale_ft_per_in": 400.0},
    "10": {"page": 10, "image": "map_10.png", "kind": "rural",    "nominal_scale_ft_per_in": 400.0},
    "11": {"page": 11, "image": "map_11.png", "kind": "rural",    "nominal_scale_ft_per_in": 400.0},
    "12": {"page": 12, "image": "map_12.png", "kind": "village",  "nominal_scale_ft_per_in": 200.0},
    "13": {"page": 13, "image": "map_13.png", "kind": "village",  "nominal_scale_ft_per_in": 200.0},
    "14": {"page": 14, "image": "map_14.png", "kind": "village",  "nominal_scale_ft_per_in": 200.0},
    "15": {"page": 15, "image": "map_15.png", "kind": "village",  "nominal_scale_ft_per_in": 200.0},
    "16": {"page": 16, "image": "map_16.png", "kind": "village",  "nominal_scale_ft_per_in": 200.0},
    "17": {"page": 17, "image": "map_17.png", "kind": "village",  "nominal_scale_ft_per_in": 200.0},
    "18": {"page": 18, "image": "map_18.png", "kind": "village",  "nominal_scale_ft_per_in": 200.0},
    "19": {"page": 19, "image": "map_19.png", "kind": "village",  "nominal_scale_ft_per_in": 200.0},
}
OVERVIEW_SHEETS = ["1"]
RURAL_SHEETS = [str(i) for i in range(2, 12)]
VILLAGE_SHEETS = [str(i) for i in range(12, 20)]
DETAIL_SHEETS = RURAL_SHEETS + VILLAGE_SHEETS
ALL_SHEETS = OVERVIEW_SHEETS + DETAIL_SHEETS

INK_THRESH = 180
MIN_PARCEL_FT2_OVERVIEW = 20000.0
MIN_PARCEL_FT2_RURAL = 2000.0
MIN_PARCEL_FT2_VILLAGE = 800.0

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.medway_me"


def raw_image_path(sheet: str) -> str:
    return os.path.join(IMG_DIR, SHEETS[sheet]["image"])


def ensure_dirs():
    for d in (RAW_DIR, IMG_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
