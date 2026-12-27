"""Configuration for Frenchville, Maine parcel digitization."""
from __future__ import annotations
import os

TOWN_NAME = "Frenchville"
COUNTY_NAME = "Aroostook"
COUNTY_GEOID = "23003"
COSBIDFP = "2300326735"
TOWN_ACRES_REF = 18534.03
SLUG = "frenchville"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_DIR = os.path.join(BASE_DIR, "data", SLUG, "raw")
REF_DIR = os.path.join(BASE_DIR, "data", SLUG, "reference")
WORK_DIR = os.path.join(BASE_DIR, "data", SLUG, "work")
OUTPUT_DIR = os.path.join(BASE_DIR, "output", SLUG)
QA_DIR = os.path.join(BASE_DIR, "qa", SLUG)

COUSUB_GEO = os.path.join(REF_DIR, "frenchville_boundary.geojson")
TIGER_ROADS_GEO = os.path.join(REF_DIR, "tiger_roads.geojson")
INDEX_PDF = os.path.join(RAW_DIR, "Index.pdf")
TAX_ROLL_PDF = os.path.join(RAW_DIR, "2026_Real_Estate_Commitment_Book.pdf")

GEOREF_JSON = os.path.join(WORK_DIR, "georef.json")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")
SHEET_ZONES_GEOJSON = os.path.join(WORK_DIR, "sheet_zones_utm.geojson")
SHEETS_DIR = os.path.join(WORK_DIR, "sheets")
PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "frenchville_parcels.geojsonl")
PARCELS_GEOJSON = os.path.join(OUTPUT_DIR, "frenchville_parcels.geojson")
VALIDATION_JSON = os.path.join(QA_DIR, "validation_report.json")
QA_PNG = os.path.join(QA_DIR, "final_parcels_vs_tiger.png")

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N (native ArcGIS Pro projection)

DB_TABLE = "acquire.frenchville_me"

SOURCE_URL = "https://frenchville.org/departments/financial-services/tax-assessor/maps/"
MAPS_DRIVE_URL = "https://drive.google.com/drive/folders/1xPcRZeqlm0D8EZqDVIJvKU8gyc6Q-x41?usp=sharing"
TAX_ROLL_URL = "https://frenchville.org/departments/financial-services/tax-assessor/commitment-book/"

# Ordered list of sheets (1..21 plus 8A).
SHEETS = [
    "1", "2", "3", "4", "5", "6", "7", "8", "8A", "9", "10", "11",
    "12", "13", "14", "15", "16", "17", "18", "19", "20", "21",
]

# Inset (1"=100') sheets override overview (1"=500') sheets during merge.
INSET_SHEETS = {"8A", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21"}

# Exact RGB fill colors of each Tax Map zone polygon in ArcGIS Pro exports (rounded to 2 decimals).
# Verified across Index.pdf and individual Tax_Map_*.pdf sheets.
SHEET_ZONE_RGB = {
    "1":  (0.66, 0.23, 0.34),
    "2":  (0.45, 0.59, 0.22),
    "3":  (0.88, 0.52, 0.32),
    "4":  (0.80, 0.88, 0.58),
    "5":  (0.44, 0.50, 0.92),
    "6":  (0.56, 0.37, 0.54),
    "7":  (0.42, 0.76, 0.48),
    "8":  (0.62, 0.67, 0.84),
    "8A": (0.82, 0.55, 0.62),
    "9":  (0.90, 0.98, 0.35),
    "10": (0.57, 0.98, 0.49),
    "11": (0.84, 0.69, 0.62),
    "12": (0.40, 0.80, 0.67),
    "13": (0.86, 0.69, 0.39),
    "14": (0.22, 0.52, 0.36),
    "15": (0.20, 0.24, 0.58),
    "16": (0.80, 0.80, 0.40),
    "17": (0.57, 0.47, 0.37),
    "18": (0.90, 0.60, 0.00),
    "19": (0.45, 0.54, 0.27),
    "20": (0.84, 0.62, 0.74),  # Also drawn as (0.90, 0.98, 0.35) on Map 11/19 (same as Map 9, distinguished by latitude)
    "21": (0.48, 0.71, 0.96),
}

# Map frame clip rect in PDF points (excluding outer page border and right legend panel)
MAP_CLIP_RECT = (55.0, 28.0, 2318.0, 1696.0)

# Tax lot line RGB stroke color in all ArcGIS Pro exports
LOT_LINE_RGB = (0.659, 0.439, 0.0)


def sheet_pdf_path(sheet_id: str) -> str:
    return os.path.join(RAW_DIR, f"Tax_Map_{sheet_id}.pdf")


def sheet_page_num(sheet_id: str) -> int:
    # Stable integer page id for DB column source_page (8A -> 80)
    if sheet_id == "8A":
        return 80
    return int(sheet_id)


def map_code(sheet_id: str) -> str:
    """Normalize sheet_id to commitment-book map code ('01'..'21', '08A')."""
    if sheet_id == "8A":
        return "08A"
    return f"{int(sheet_id):02d}"


def normalize_lot(raw: str) -> str:
    """Normalize lot string: uppercase, trim spaces, collapse internal spacing."""
    import re
    s = raw.strip().upper()
    s = re.sub(r"\s+", " ", s)
    # Remove leading zeros on numeric base part: '035' -> '35', '018 A' -> '18 A'
    m = re.match(r"^0*(\d+)(.*)$", s)
    if m:
        num, rest = m.group(1), m.group(2).strip()
        # Normalize '18A' -> '18 A', '22H-1' -> '22 H-1', '18 A' -> '18 A'
        if rest:
            rest = re.sub(r"^\s*-?\s*", "", rest)
            return f"{num} {rest}"
        return num
    return s


def canonical_parcelid(sheet_id: str, lot_raw: str) -> str:
    """Return canonical ID matching commitment book format, e.g. '08A-020', '10-035', '06-001 A'."""
    import re
    mc = map_code(sheet_id)
    s = lot_raw.strip().upper()
    s = re.sub(r"\s+", " ", s)
    m = re.match(r"^0*(\d+)(.*)$", s)
    if m:
        num = int(m.group(1))
        rest = re.sub(r"^\s*", "", m.group(2)).strip()
        # Handle '22 H-1' vs '22H-1' vs '22H1'
        if rest:
            rest = re.sub(r"\s+", "", rest)
            return f"{mc}-{num:03d} {rest}"
        return f"{mc}-{num:03d}"
    return f"{mc}-{s}"
