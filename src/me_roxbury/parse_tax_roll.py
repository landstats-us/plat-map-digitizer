"""Tax-roll normalization helpers for Roxbury, Maine.

No public real-estate tax commitment book is posted online at roxburymaine.com
(verified across tax_maps.php, real_estate__taxes/index.php, document_center,
tax_collector.php, and the 2025 Annual Report). This module provides consistent
lot-label normalization helpers and writes an empty metadata manifest so the
pipeline stays structurally aligned with other Maine towns.
"""
from __future__ import annotations
import json
import os
import re
import config as C

TAX_ROLL_JSON = os.path.join(C.WORK_DIR, "tax_roll.json")


def normalize_ocr_lot(raw: str | None) -> str | None:
    if not raw:
        return None
    s = str(raw).strip().upper()
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace(" ", "")
    s = re.sub(r"^LOT#?:?", "", s)
    s = re.sub(r"^[^0-9]+", "", s)
    s = re.sub(r"[^0-9A-Z\-]+$", "", s)
    if not s or not re.search(r"\d", s):
        return None
    # Common OCR fixes for Sackett & Brake hand-lettered / stenciled font
    s = re.sub(r"(\d)-O(\b|$)", r"\g<1>0", s)
    s = re.sub(r"^O(\d)", r"0\1", s)
    # Fix leading/double dashes
    s = re.sub(r"-+", "-", s).strip("-")
    if not re.fullmatch(r"\d{1,3}[A-Z]?(?:-\d{1,3}[A-Z]?)?", s):
        # Accept patterns like 10-1A, 3-2A, 31-2A, 33-1, 42-1, 5A-1, 69B, 17-1
        if not re.fullmatch(r"\d{1,3}[A-Z]?-\d{1,3}[A-Z]?", s):
            return None
    return s


def canonical_map_lot(sheet: str, lot: str | None) -> str | None:
    if not lot:
        return None
    return f"{sheet}-{lot.strip().upper()}"


def main():
    C.ensure_dirs()
    out = {
        "town": C.TOWN_NAME,
        "state": C.STATE_ABBR,
        "source_url": C.COMMITMENT_URL,
        "status": "unavailable_online",
        "n_accounts": 0,
        "records": [],
    }
    with open(TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {TAX_ROLL_JSON} (no online commitment book available for Roxbury, ME)")


if __name__ == "__main__":
    main()
