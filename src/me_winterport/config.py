"""Configuration for the Town of Winterport, Maine (Waldo County) plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://www.winterportmaine.gov/services/tax_maps.php"
COMMITMENT_2023_URL = (
    "https://cms1files.revize.com/winterport/commitment%20books/"
    "Tax%20Commitment%20Book%20by%20map%20and%20lot.pdf?t=202407300838350"
)
COMMITMENT_2025_URL = (
    "https://cms1files.revize.com/winterport/"
    "2025-2026%20by%20Map%20%26%20Lot.pdf?t=202509091203400"
)
COMMITMENT_2027_URL = (
    "https://cms1files.revize.com/winterport/"
    "2027%20Winterport%20RE%20Commitment%20Book.pdf?t=202609031110210"
)

TOWN_NAME = "Winterport"
STATE_ABBR = "ME"
COUNTY_GEOID = "23027"
COUSUBFP = "86760"
COUSUB_FULL = "2302786760"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "winterport")
PDF_DIR = os.path.join(DATA_DIR, "pdfs")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "winterport")
QA_DIR = os.path.join(REPO_ROOT, "qa", "winterport")
BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")

COMMITMENT_2023_PDF = os.path.join(DATA_DIR, "tax_commitment_book_2023_2024_map_lot.pdf")
COMMITMENT_2025_PDF = os.path.join(DATA_DIR, "tax_commitment_book_2025_2026_map_lot.pdf")
COMMITMENT_2027_PDF = os.path.join(DATA_DIR, "tax_commitment_book_2027.pdf")

TAX_ROLL_2023_JSON = os.path.join(WORK_DIR, "tax_roll_2023_2024.json")
TAX_ROLL_2025_JSON = os.path.join(WORK_DIR, "tax_roll_2025_2026.json")
TAX_ROLL_2027_JSON = os.path.join(WORK_DIR, "tax_roll_2027.json")

COUSUB_GEO = os.path.join(REF_DIR, "winterport_boundary.geojson")
WATER_GEO = os.path.join(REF_DIR, "winterport_water.geojson")
EDGES_GEO = os.path.join(REF_DIR, "winterport_edges.geojson")
NEIGHBORS_GEO = os.path.join(REF_DIR, "winterport_neighbors.geojson")
ROADS_GEO = os.path.join(REF_DIR, "winterport_roads.geojson")
ADDRESSES_GEO = os.path.join(REF_DIR, "winterport_addresses.geojson")

RURAL_SHEETS = [f"R{i:02d}" for i in range(1, 14)]
URBAN_SHEETS = [f"U{i:02d}" for i in range(1, 7)]
ALL_SHEETS = RURAL_SHEETS + URBAN_SHEETS

_BASE = "https://cms1files.revize.com/winterport/"

SHEETS = {}
for _i in range(1, 14):
    _k = f"R{_i:02d}"
    SHEETS[_k] = {
        "sheet": _k,
        "map_code": _k,
        "map_label": f"R-{_i}",
        "pdf": f"Wint-{_i:02d}.pdf",
        "url": f"{_BASE}Wint-{_i:02d}.pdf",
        "kind": "rural",
        "nominal_ft_per_in": 400.0,
    }
for _i in range(1, 7):
    _k = f"U{_i:02d}"
    SHEETS[_k] = {
        "sheet": _k,
        "map_code": _k,
        "map_label": f"U-{_i}",
        "pdf": f"Wint-u{_i}.pdf",
        "url": f"{_BASE}Wint-u{_i}.pdf",
        "kind": "urban",
        "nominal_ft_per_in": 100.0,
    }

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
DB_TABLE = "acquire.winterport_me"


def pdf_path(sheet: str) -> str:
    return os.path.join(PDF_DIR, SHEETS[sheet]["pdf"])


def ensure_dirs():
    for d in (PDF_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
