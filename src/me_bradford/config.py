"""Configuration for the Town of Bradford, Maine plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

WEBSITE_URL = "https://www.bradfordme.gov"
SOURCE_URL = "https://www.bradfordme.gov/tax-assessor"
COMMITMENT_URL = "https://www.bradfordme.gov/_files/ugd/900436_19297c86f39f4c37ba78fe1925c5d817.pdf"
INDEX_URL = "https://www.bradfordme.gov/_files/ugd/900436_831f5a80811146879de217ce20ac7835.pdf"

SHEET_URLS = {
    "1": "https://www.bradfordme.gov/_files/ugd/900436_97605b39dfed4767a1de9cd3d160242b.pdf",
    "2": "https://www.bradfordme.gov/_files/ugd/900436_cfff12dc3ccd4b75a3ee3d218245b90f.pdf",
    "3": "https://www.bradfordme.gov/_files/ugd/900436_c9126232ca37450985110a40bf963599.pdf",
    "4": "https://www.bradfordme.gov/_files/ugd/900436_6d215e51ce6e4386abe303834bc445e4.pdf",
    "5": "https://www.bradfordme.gov/_files/ugd/900436_12f833c754374f36b0ad4b376f205119.pdf",
    "6": "https://www.bradfordme.gov/_files/ugd/900436_bef520a0e2c14bd8849a00511628614c.pdf",
    "7": "https://www.bradfordme.gov/_files/ugd/900436_c95b2abbd0004f9db2a1aa9bf3a8f25e.pdf",
    "8": "https://www.bradfordme.gov/_files/ugd/900436_5677365d643f4711b359527caed51953.pdf",
    "9": "https://www.bradfordme.gov/_files/ugd/900436_d2cdf55256404b7d901add21243924ba.pdf",
    "10": "https://www.bradfordme.gov/_files/ugd/900436_229ab8998fd0438386cff6ea70a8872e.pdf",
    "11": "https://www.bradfordme.gov/_files/ugd/900436_766181aac2ab425a8cb5e3255defa1c8.pdf",
    "12": "https://www.bradfordme.gov/_files/ugd/900436_27d818c5bb5b4163b930877ad3e38a07.pdf",
    "13": "https://www.bradfordme.gov/_files/ugd/900436_6da6924524164bbda477657d907cb897.pdf",
    "14": "https://www.bradfordme.gov/_files/ugd/900436_745bb20099864877841b25746e84bd58.pdf",
    "15": "https://www.bradfordme.gov/_files/ugd/900436_a54e127bc8364fbf879540e739caff94.pdf",
}

TOWN_NAME = "Bradford"
STATE_ABBR = "ME"
COUNTY_GEOID = "23019"
COSUBFP = "2301906575"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "bradford")
RAW_DIR = os.path.join(DATA_DIR, "raw")
RAW_MAPS_DIR = os.path.join(RAW_DIR, "maps")
RAW_COMMIT_DIR = os.path.join(RAW_DIR, "commitment")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "bradford")
QA_DIR = os.path.join(REPO_ROOT, "qa", "bradford")

COUSUB_GEO = os.path.join(REF_DIR, "bradford_boundary.geojson")
ROADS_GEO = os.path.join(REF_DIR, "bradford_roads.geojson")
INDEX_PDF = os.path.join(RAW_MAPS_DIR, "index.pdf")
COMMITMENT_PDF = os.path.join(RAW_COMMIT_DIR, "bradford_2026_commitment_re.pdf")
TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")
GEOREF_JSON = os.path.join(WORK_DIR, "georef_transforms.json")

ALL_SHEETS = [str(i) for i in range(1, 16)]
INSET_SHEETS = {"13", "14", "15"}

SHEETS = {
    str(i): {
        "page": 1,
        "pdf": f"map_{i:02d}.pdf",
        "url": SHEET_URLS[str(i)],
        "scale_ft_per_in": 200 if i in (13, 14, 15) else 500,
    }
    for i in range(1, 16)
}

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.bradford_me"


def raw_pdf_path(sheet: str) -> str:
    return os.path.join(RAW_MAPS_DIR, SHEETS[sheet]["pdf"])


def ensure_dirs():
    for d in (RAW_DIR, RAW_MAPS_DIR, RAW_COMMIT_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
