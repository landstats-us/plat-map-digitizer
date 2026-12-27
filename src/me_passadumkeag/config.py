"""Configuration for the Town of Passadumkeag, Maine plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

WEBSITE_URL = "https://www.townofpassadumkeag.org/"
MAPS_PAGE_URL = "https://www.townofpassadumkeag.org/tax-info/tax-maps"
COMMITMENT_PAGE_URL = "https://www.townofpassadumkeag.org/tax-info/tax-commitments"
COMMITMENT_URL = "https://www.townofpassadumkeag.org/_downloads/4eeffb351af5384c03efe13e80fe6908"
COVER_URL = "https://www.townofpassadumkeag.org/_downloads/9f114476f172e053ed74c61b2964600d"

TOWN_NAME = "Passadumkeag"
STATE_ABBR = "ME"
COUNTY_GEOID = "23019"
COSUBFP = "2301957045"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "passadumkeag")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
RAW_IMGS_DIR = os.path.join(WORK_DIR, "raw_imgs")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "passadumkeag")
QA_DIR = os.path.join(REPO_ROOT, "qa", "passadumkeag")

COUSUB_GEO = os.path.join(REF_DIR, "passadumkeag_boundary.geojson")
TIGER_ROADS_GEO = os.path.join(REF_DIR, "tiger_roads.geojson")
RAILROAD_GEO = os.path.join(REF_DIR, "railroad.geojson")
COMMITMENT_PDF = os.path.join(RAW_DIR, "commitment_2025.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2025.json")

SHEET_SPECS = {
    "1": ("map_01_sw", 500, "https://www.townofpassadumkeag.org/_downloads/f53847696e7be6a701fc69649ad2e619"),
    "2": ("map_02_se", 500, "https://www.townofpassadumkeag.org/_downloads/87d704e7b0a61693bd26f13573dc56ab"),
    "3": ("map_03_sw", 500, "https://www.townofpassadumkeag.org/_downloads/7eeb47cba1f5794868776ddc7640d2f3"),
    "4": ("map_04_se", 500, "https://www.townofpassadumkeag.org/_downloads/b0c3bda77e52881fd99d88e6a84da1a7"),
    "5": ("map_05_nw", 500, "https://www.townofpassadumkeag.org/_downloads/ec7810ad83290d3ae2adeb3cdb80541e"),
    "6": ("map_06_ne", 500, "https://www.townofpassadumkeag.org/_downloads/5672123ae9612c234c314f1bc3a7dd8c"),
    "7": ("map_07_nw", 500, "https://www.townofpassadumkeag.org/_downloads/74080fc25628c16c88f5598434f37f7e"),
    "8": ("map_08_ne", 500, "https://www.townofpassadumkeag.org/_downloads/731523e89ecb6974a679ef192fbafd62"),
    "9": ("map_09_village", 100, "https://www.townofpassadumkeag.org/_downloads/6d585c46f9950612a8c1a9e61be65f93"),
}

ALL_SHEETS = [str(i) for i in range(1, 10)]
SHEETS = {
    k: {
        "page": int(k),
        "stem": stem,
        "pdf": f"{stem}.pdf",
        "img": f"{stem}.jpeg",
        "scale_ft_per_in": sc,
        "url": url,
    }
    for k, (stem, sc, url) in SHEET_SPECS.items()
}

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.passadumkeag_me"


def raw_img_path(sheet: str) -> str:
    return os.path.join(RAW_IMGS_DIR, SHEETS[sheet]["img"])


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, RAW_IMGS_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
