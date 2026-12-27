"""Configuration for the Town of Wellington, Maine (Piscataquis County) parcel pipeline."""
from __future__ import annotations

import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PKG_DIR))

TOWN_NAME = "Wellington"
STATE_ABBR = "ME"
COUNTY_NAME = "Piscataquis"
COUNTY_GEOID = "23021"
COUSUBFP = "81405"
COSBIDFP = "2302181405"
PARCEL_ZIP = "04942"
TOWN_ACRES_REF = 25555.19
TAX_YEAR = 2026

WEBSITE_URL = "https://www.townofwellington.org/"
PORTAL_URL = "https://www.maineassessment.com/wellington"
COMMITMENT_URL = (
    "https://www.maineassessment.com/_files/ugd/"
    "85f57f_92812ba091ee45b09250c99cad39968c.pdf"
)
COMMITMENT_AZ_URL = (
    "https://www.maineassessment.com/_files/ugd/"
    "85f57f_59e886121bee4a67927c754ff3763190.pdf"
)
TREE_GROWTH_URL = (
    "https://www.maineassessment.com/_files/ugd/"
    "85f57f_0b332858e250495798dc3297786d3205.pdf"
)
INDEX_MAP_URL = (
    "https://www.maineassessment.com/_files/ugd/"
    "85f57f_52ecd493cf8f4ef5a8b27984fe99ab76.pdf"
)

MAP_URLS = {
    "1": "https://www.maineassessment.com/_files/ugd/85f57f_e2e9f11a348a447c8cd9e7e587fc9743.pdf",
    "2": "https://www.maineassessment.com/_files/ugd/85f57f_d49ec766dcdf4dab9d47ea3e862c3489.pdf",
    "3": "https://www.maineassessment.com/_files/ugd/85f57f_6b6ee3585de441b484632f1b3c464a5f.pdf",
    "4": "https://www.maineassessment.com/_files/ugd/85f57f_042705f7995b485394df7c2dd0f3e0d3.pdf",
    "5": "https://www.maineassessment.com/_files/ugd/85f57f_f54fe24d734442be87fc000dcf538be4.pdf",
    "6": "https://www.maineassessment.com/_files/ugd/85f57f_0eb47d3a8a1249ab8792064c303e0835.pdf",
    "7": "https://www.maineassessment.com/_files/ugd/85f57f_f410821c002b4836a7af22a5338d5bed.pdf",
    "8": "https://www.maineassessment.com/_files/ugd/85f57f_92a46dc869874cf7b93753a2ecc310d1.pdf",
    "9": "https://www.maineassessment.com/_files/ugd/85f57f_cdf2b3f6057d4d98bf21eefa0bea338c.pdf",
    "10": "https://www.maineassessment.com/_files/ugd/85f57f_f52aa0fa980a40ce8d184a8ef595dda0.pdf",
    "11": "https://www.maineassessment.com/_files/ugd/85f57f_4e8fd2775e6f40218f33cb5141a858b5.pdf",
    "12": "https://www.maineassessment.com/_files/ugd/85f57f_cb4cff9988464fa78fc2f4973d8d1fed.pdf",
    "13": "https://www.maineassessment.com/_files/ugd/85f57f_53fc7065e6ec4691bfe838214ce890b3.pdf",
}

# Rural sheets 1-12: 3 cols x 4 rows (S->N: 1-3, 4-6, 7-9, 10-12), scale 1"=500'
# Village inset 13: Route 154 / Parkman Rd / Huffs Corner Rd / Higgins Stream, scale 1"=100'
SHEETS = {
    str(i): {
        "pdf": f"Map_{i:02d}.pdf",
        "kind": "village" if i == 13 else "rural",
        "scale_ft_per_in": 100.0 if i == 13 else 500.0,
        "url": MAP_URLS[str(i)],
        "grid_col": None if i == 13 else (i - 1) % 3,
        "grid_row": None if i == 13 else (i - 1) // 3,  # 0=south, 3=north
    }
    for i in range(1, 14)
}

DATA_DIR = os.path.join(REPO_ROOT, "data", "wellington")
RAW_DIR = os.path.join(DATA_DIR, "raw")
WORK_DIR = os.path.join(DATA_DIR, "work")
REF_DIR = os.path.join(DATA_DIR, "reference")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "wellington")
QA_DIR = os.path.join(REPO_ROOT, "qa", "wellington")

COMMITMENT_PDF = os.path.join(RAW_DIR, "2026_RE_Commitment_ML.pdf")
COMMITMENT_AZ_PDF = os.path.join(RAW_DIR, "2026_RE_Commitment_AZ.pdf")
TREE_GROWTH_PDF = os.path.join(RAW_DIR, "2026_Tree_Growth.pdf")
INDEX_MAP_PDF = os.path.join(RAW_DIR, "Map_Index.pdf")
COUSUB_GEO = os.path.join(REF_DIR, "wellington_boundary.geojson")

TAX_ROLL_JSON = os.path.join(WORK_DIR, "tax_roll_2026.json")
TREE_GROWTH_JSON = os.path.join(WORK_DIR, "tree_growth_2026.json")
SHEET_META_JSON = os.path.join(WORK_DIR, "sheet_meta.json")
GEOREF_JSON = os.path.join(WORK_DIR, "georef.json")
OCR_CACHE_JSON = os.path.join(WORK_DIR, "ocr_cache.json")
OVERRIDES_JSON = os.path.join(PKG_DIR, "label_overrides.json")

PARCELS_GEOJSONL = os.path.join(OUTPUT_DIR, "parcels.geojsonl")
RECON_JSON = os.path.join(OUTPUT_DIR, "reconciliation_2026.json")
VALIDATION_JSON = os.path.join(QA_DIR, "validation_report.json")
QA_PLOT_PNG = os.path.join(QA_DIR, "final_parcels_vs_tiger.png")

OCR_URL = "http://localhost:8000/v1/chat/completions"
OCR_MODEL = "glm-ocr"
OCR_WORKERS = 4

DB_TABLE = "acquire.wellington_me"
UTM_EPSG = "EPSG:26919"
SQ_M_PER_ACRE = 4046.8564224
FT_TO_M = 0.3048


def ensure_dirs() -> None:
    for d in (
        DATA_DIR,
        RAW_DIR,
        WORK_DIR,
        REF_DIR,
        OUTPUT_DIR,
        QA_DIR,
        os.path.join(QA_DIR, "vectorize"),
        os.path.join(QA_DIR, "georef"),
        os.path.join(QA_DIR, "labeled"),
    ):
        os.makedirs(d, exist_ok=True)
