"""Configuration for the Town of Brownville, Maine plat-map digitizer."""
from __future__ import annotations
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

SOURCE_URL = "https://www.brownville.org/tax-information"
INDEX_PDF_URL = "https://www.brownville.org/_files/ugd/78f5a4_f2c68c04ce7a4df2b079f20b9242b7bf.pdf"
COMMITMENT_URL = "https://www.brownville.org/_files/ugd/78f5a4_530349c06a084ccb9964a51757442bb2.pdf"
OWNERS_REPORT_URL = "https://www.brownville.org/_files/ugd/78f5a4_549a0b0e244841519b4d8207def1ea7d.pdf"

INDEX_PDF_NAME = "index_map.pdf"
COMMITMENT_PDF_NAME = "2026_re_commitment_book.pdf"
OWNERS_REPORT_PDF_NAME = "owners_by_map_lot.pdf"

TOWN_NAME = "Brownville"
STATE_ABBR = "ME"
COUNTY_GEOID = "23021"
COSUBFP = "2302108325"
M_PER_FT = 0.3048006096012192  # US survey foot (Maine standard)

CRS_GEO = "EPSG:4326"
CRS_WORK = "EPSG:26919"  # NAD83 / UTM zone 19N

DATA_DIR = os.path.join(REPO_ROOT, "data", "brownville")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REF_DIR = os.path.join(DATA_DIR, "reference")
WORK_DIR = os.path.join(DATA_DIR, "work")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "brownville")
QA_DIR = os.path.join(REPO_ROOT, "qa", "brownville")

COUSUB_GEO = os.path.join(REF_DIR, "brownville_boundary.geojson")
INDEX_PDF = os.path.join(RAW_DIR, INDEX_PDF_NAME)
COMMITMENT_PDF = os.path.join(RAW_DIR, COMMITMENT_PDF_NAME)
OWNERS_REPORT_PDF = os.path.join(RAW_DIR, OWNERS_REPORT_PDF_NAME)

SHEET_URLS = {
    "1": "https://www.brownville.org/_files/ugd/78f5a4_338edd1723d94172af3a6cc0d51f604f.pdf",
    "2": "https://www.brownville.org/_files/ugd/78f5a4_e384ba03dc314f429fd13b1a591087c9.pdf",
    "3": "https://www.brownville.org/_files/ugd/78f5a4_db545ca77799463493ad7063b6757afc.pdf",
    "4": "https://www.brownville.org/_files/ugd/78f5a4_d25d33537b0349aaa82a3a7d20a6147a.pdf",
    "5": "https://www.brownville.org/_files/ugd/78f5a4_15f3229040ac4ef883c6be1f8e69b30d.pdf",
    "6": "https://www.brownville.org/_files/ugd/78f5a4_f48b247304b94b4b91fb795a4675bbc2.pdf",
    "7": "https://www.brownville.org/_files/ugd/78f5a4_b786dbde1a1b4a29ba385b4f7b825fee.pdf",
    "8": "https://www.brownville.org/_files/ugd/78f5a4_4ec2dde796f644759e767f66087740fc.pdf",
    "9": "https://www.brownville.org/_files/ugd/78f5a4_5b7171e58a224e1e8174de33821432db.pdf",
    "10": "https://www.brownville.org/_files/ugd/78f5a4_2e6c12f8dfb54d6e82c16b34258cfcb1.pdf",
    "11": "https://www.brownville.org/_files/ugd/78f5a4_d1dd21e6f0d24aa19fe9c731e9daccd1.pdf",
    "12": "https://www.brownville.org/_files/ugd/78f5a4_3603fc255763452683a93aeda2b2461c.pdf",
    "13": "https://www.brownville.org/_files/ugd/78f5a4_60723df98a9b410aa551030c35fe8e5b.pdf",
    "14": "https://www.brownville.org/_files/ugd/78f5a4_758957611aa645b5ada0d8736c6efa68.pdf",
    "15": "https://www.brownville.org/_files/ugd/78f5a4_7200cbf001eb4e748b608577c46a317e.pdf",
    "16": "https://www.brownville.org/_files/ugd/78f5a4_ff3b2b3c161f40edaacc8b0baf49cf81.pdf",
    "17": "https://www.brownville.org/_files/ugd/78f5a4_3dd892986c834127a14c37f83c7546ab.pdf",
    "18": "https://www.brownville.org/_files/ugd/78f5a4_dd60f8c8abeb4eb1aab9c087e924fa91.pdf",
    "19": "https://www.brownville.org/_files/ugd/78f5a4_ec643a851057451eaf88aa2cd5c018a5.pdf",
    "20": "https://www.brownville.org/_files/ugd/78f5a4_5a05a480c5c4415ca7019145e242acd2.pdf",
    "21": "https://www.brownville.org/_files/ugd/78f5a4_e6fc784a08494299a2b65dbfe9df6040.pdf",
    "22": "https://www.brownville.org/_files/ugd/78f5a4_d0e635743c4d4690a6ac50df1c2411f8.pdf",
}

ALL_SHEETS = [str(i) for i in range(1, 23)]
SHEETS = {
    str(i): {
        "page": 1,
        "pdf": f"map_{i:02d}.pdf",
        "url": SHEET_URLS[str(i)],
        "scale_ft_per_in": 500 if i <= 12 else 100,
    }
    for i in range(1, 23)
}

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
PARCELS_BY_SHEET_DIR = os.path.join(OUTPUT_DIR, "sheets")
DB_TABLE = "acquire.brownville_me"


def raw_pdf_path(sheet: str) -> str:
    return os.path.join(RAW_DIR, SHEETS[sheet]["pdf"])


def ensure_dirs():
    for d in (RAW_DIR, REF_DIR, WORK_DIR, OUTPUT_DIR, PARCELS_BY_SHEET_DIR, QA_DIR):
        os.makedirs(d, exist_ok=True)
