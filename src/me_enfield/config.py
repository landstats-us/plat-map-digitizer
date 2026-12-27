"""Configuration for the Town of Enfield, Maine parcel digitization pipeline."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

WEBSITE_URL = "https://www.enfieldmaine.org/"
MAPS_PAGE_URL = "https://www.enfieldmaine.org/government/code_enforcement/property_and_zoning_maps.php"
EXPERIENCE_URL = "https://experience.arcgis.com/experience/8cb6477518fe4a48867bc9ec14892b12"
WEBMAP_URL = "https://enfieldme.maps.arcgis.com/home/item.html?id=1ddca776b57f485897a5d070d4636d5a"
SOURCE_URL = (
    "https://services8.arcgis.com/jqm5HC8ZxsAxibf0/arcgis/rest/services/"
    "Enfield_Parcels_2025/FeatureServer/0"
)
PDF_MAPS_URL = (
    "https://www.enfieldmaine.org/Documents/Government/"
    "Property%20and%20Zoning%20Maps/Property%20tax%20maps%202021.pdf"
)
COMMITMENT_PAGE_URL = (
    "https://www.enfieldmaine.org/government/tax_collector/property_tax_billing.php"
)
COMMITMENT_URL = (
    "https://www.enfieldmaine.org/Documents/Tax%20Collector/2027%20RE%20CommitmentBook.pdf"
)

TOWN_NAME = "Enfield"
STATE_ABBR = "ME"
COUNTY_GEOID = "23019"
COSUBFP = "2301923620"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_NATIVE = "EPSG:26847"  # NAD83 / Maine East (ftUS)
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "enfield")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "enfield")
QA_DIR = os.path.join(REPO_ROOT, "qa", "enfield")

COUSUB_GEO = os.path.join(REF_DIR, "enfield_boundary.geojson")
ARCGIS_GEOJSON = os.path.join(RAW_DIR, "enfield_parcels_2026.geojson")
PDF_MAPS_2021 = os.path.join(RAW_DIR, "property_tax_maps_2021.pdf")
COMMITMENT_PDF = os.path.join(RAW_DIR, "2027_re_commitment_book.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2027.json")

ALL_MAPS = [str(i) for i in range(1, 30)]

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.enfield_me"


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
