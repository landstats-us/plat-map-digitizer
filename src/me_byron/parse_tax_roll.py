"""Stage 0: Record tax-roll status and extract inline PDF annotations for Byron, ME.

No standalone Real Estate Tax Commitment Book or online assessing database is
published for the Town of Byron, Maine (Oxford County). However, two individual
born-digital AutoCAD tax-map sheets are publicly available:
  - Byron2023-Map18.pdf (revised April 1, 2023; NE quadrant, Map 18)
  - Byron-Map001.pdf    (created Jan 3, 2012; Byron village inset, Map 1)

This script extracts embedded vector text spans (lot numbers, deeded acreages,
owner names, deed book/page references) along with their raw PDF coordinates into
data/byron/work/inline_labels.json so clip_merge.py can attach verified inline
attributes to spatially matched parcels on Maps 1 and 18.
"""
from __future__ import annotations
import json
import re
import pymupdf
import config as C

LOT_RE = re.compile(r"^\d{1,3}[A-Z]?$")
ACRES_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*Ac\.?$", re.IGNORECASE)
DEED_RE = re.compile(r"^(\d{3,5})\s*/\s*(\d{1,4})$")
SKIP_WORDS = {
    "LEGEND", "BYRON", "MAINE", "PROPERTY", "MAP", "INDEX", "SCALE", "IN", "FEET",
    "LOT", "DIMENSION", "PROPERTY", "HOOKS", "RIGHT", "OF", "WAY", "EASEMENT",
    "ABUTTING", "PARCEL", "NUMBER", "SUBDIVISION", "STREET", "ADDRESS", "NO.",
    "TOWNSHIP", "D", "E", "NORTH", "WELD", "ROXBURY", "ANDOVER", "SURPLUS", "TWP",
    "REVISED", "APRIL", "FOR", "ASSESSMENT", "PURPOSES", "ONLY", "NOT", "CONVEYANCES",
    "BROOK", "RIVER", "ROAD", "LANE", "DRIVE", "SWIFT", "GARLAND", "POND", "EAST",
    "WEST", "BRANCH", "DINGLE", "HILL", "CAMPGROUND", "VILLAGE", "NOYES", "Trestle",
    "TRESTLE", "R11", "74", "18",
}


def _extract_spans(pdf_path: str, sheet: str) -> list[dict]:
    """Return text spans with raw unrotated PDF coordinates (center x, y) inside the map frame.

    Note: PyMuPDF's page.get_text('dict') returns coordinates in the unrotated page space
    (matching page.get_drawings()), regardless of page.rotation.
    """
    doc = pymupdf.open(pdf_path)
    page = doc[0]
    d = page.get_text("dict")
    spans = []
    for blk in d["blocks"]:
        if blk.get("type") != 0:
            continue
        for line in blk.get("lines", []):
            txt = "".join(sp["text"] for sp in line.get("spans", [])).strip()
            if not txt:
                continue
            bbox = pymupdf.Rect(line["bbox"])
            cx, cy = (bbox.x0 + bbox.x1) * 0.5, (bbox.y0 + bbox.y1) * 0.5
            # Filter out right-hand title/legend panel
            if sheet == "18":
                if cy > 2300 or cx < 40:
                    continue
            else:
                if cx > 2300 or cx < 40:
                    continue
            max_sz = max(sp.get("size", 0.0) for sp in line.get("spans", []))
            spans.append({
                "text": txt,
                "x": round(float(cx), 2),
                "y": round(float(cy), 2),
                "size": round(float(max_sz), 2),
                "bbox_raw": [round(float(v), 2) for v in (bbox.x0, bbox.y0, bbox.x1, bbox.y1)],
            })
    return spans


def _classify_spans(spans: list[dict], sheet: str) -> list[dict]:
    """Group nearby lot number, acreage, owner, and deed spans into parcel label records."""
    lots = []
    acres = []
    deeds = []
    owners = []
    for sp in spans:
        t = sp["text"].strip()
        if not t:
            continue
        # Ignore huge abutting map labels ("Map 11", "Map 15", etc.) and dimensions ("123.47'")
        if re.match(r"^Map\s+\d+$", t, re.IGNORECASE):
            continue
        if re.match(r"^\d+(?:\.\d+)?'$", t) or re.match(r"^\d+\.\d+$", t):
            continue
        if re.match(r"^P/?O\s+", t, re.IGNORECASE):
            continue
        if re.match(r"^\d+\s*±?\s*$", t) and sheet == "18" and sp["size"] < 8.5:
            # Tiny numbers are often street addresses or lot dimensions in Map18
            continue
        m_ac = ACRES_RE.match(t)
        if m_ac:
            acres.append({**sp, "val": float(m_ac.group(1))})
            continue
        m_dd = DEED_RE.match(t)
        if m_dd:
            deeds.append({**sp, "val": f"{m_dd.group(1)}/{m_dd.group(2)}"})
            continue
        # Lot numbers: small integer/alphanumeric; exclude 4-digit street addresses & road numbers
        if LOT_RE.match(t):
            if sheet == "18":
                # In Map18, parcel numbers are 1..25ish (sometimes 4A, 8A, 8B, 8C, etc.)
                # Street addresses are 3-4 digits (610, 1066, etc.) or even numbers along roads
                if len(t) >= 3 and t.isdigit():
                    continue
                if t in ("18", "74", "6", "12", "13", "11", "15", "16", "17", "7", "8") and sp["size"] > 20:
                    continue
                # Lot numbers on Map18 are generally ~10-18 pt (vs tiny street addr ~6-8 pt)
                if sp["size"] >= 8.5:
                    lots.append({**sp, "val": t})
            else:
                if t == "1" and sp["size"] > 30:
                    continue
                if len(t) >= 3 and t.isdigit():
                    continue
                if sp["size"] >= 10.0:
                    lots.append({**sp, "val": t})
            continue
        # Owner text (skip all-caps road/legend words)
        if t.upper() in SKIP_WORDS:
            continue
        if t.isupper() and len(t) > 2:
            # Road names / town names / abutting map labels are ALL CAPS
            continue
        if re.search(r"[a-z]", t) and "jeodonnell" not in t.lower() and "bald hill" not in t.lower() and "gloucester" not in t.lower() and "purpose" not in t.lower():
            if len(t) >= 3 and not re.match(r"^(Map|Scale|Rev)", t, re.IGNORECASE):
                owners.append({**sp, "val": t})

    # Attach nearest acreage/deed/owner within a local radius of each lot number
    used_ac = set()
    used_dd = set()
    used_ow = set()
    records = []
    # Prefer matching tightest pairs first
    max_r = 95.0 if sheet == "18" else 135.0
    for lt in lots:
        lx, ly = lt["x"], lt["y"]
        best_ac = None
        best_ac_d = max_r
        for i, ac in enumerate(acres):
            if i in used_ac:
                continue
            dist = ((ac["x"] - lx) ** 2 + (ac["y"] - ly) ** 2) ** 0.5
            if dist < best_ac_d:
                best_ac_d = dist
                best_ac = (i, ac)
        if best_ac:
            used_ac.add(best_ac[0])

        best_dd = None
        best_dd_d = max_r * 1.15
        anchor_x = best_ac[1]["x"] if best_ac else lx
        anchor_y = best_ac[1]["y"] if best_ac else ly
        for i, dd in enumerate(deeds):
            if i in used_dd:
                continue
            dist = ((dd["x"] - anchor_x) ** 2 + (dd["y"] - anchor_y) ** 2) ** 0.5
            if dist < best_dd_d:
                best_dd_d = dist
                best_dd = (i, dd)
        if best_dd:
            used_dd.add(best_dd[0])

        # Owner may span 1-2 lines right near anchor
        ow_parts = []
        for i, ow in enumerate(owners):
            if i in used_ow:
                continue
            dist = ((ow["x"] - anchor_x) ** 2 + (ow["y"] - anchor_y) ** 2) ** 0.5
            if dist < (max_r * 0.9 if sheet == "18" else max_r * 1.0):
                ow_parts.append((dist, i, ow["val"]))
        ow_parts.sort()
        owner_str = None
        if ow_parts:
            # Keep closest up to 2 spans if very close to each other
            chosen = ow_parts[:2] if len(ow_parts) > 1 and ow_parts[1][0] < ow_parts[0][0] + 25 else ow_parts[:1]
            for _, idx, _ in chosen:
                used_ow.add(idx)
            owner_str = " ".join(v for _, _, v in chosen).strip()

        records.append({
            "sheet": sheet,
            "lot": lt["val"],
            "x_raw": lx,
            "y_raw": ly,
            "size": lt["size"],
            "taxacres": best_ac[1]["val"] if best_ac else None,
            "deed_ref": best_dd[1]["val"] if best_dd else None,
            "owner": owner_str,
            "bbox_raw": lt["bbox_raw"],
        })
    return records


def main():
    C.ensure_dirs()
    out = {
        "commitment_book_url": None,
        "status": "NO_COMMITMENT_BOOK_ONLINE",
        "note": (
            "No standalone real-estate tax commitment book or online assessing "
            "database exists for Byron, ME. Extracted inline vector annotations "
            "from Byron2023-Map18.pdf (2023) and Byron-Map001.pdf (2012) only."
        ),
        "sheets": {},
    }
    for sheet, pdf_path in sorted(C.LABELED_SHEETS.items()):
        spans = _extract_spans(pdf_path, sheet)
        recs = _classify_spans(spans, sheet)
        out["sheets"][sheet] = {
            "pdf": pdf_path,
            "n_spans": len(spans),
            "n_records": len(recs),
            "records": recs,
            "all_spans": spans,
        }
        print(f"Sheet {sheet}: {len(spans)} spans -> {len(recs)} lot label records")
        for r in recs[:12]:
            print(f"  {sheet}-{r['lot']:4s} ac={str(r['taxacres']):6s} deed={str(r['deed_ref']):10s} owner={r['owner']}")
    with open(C.INLINE_LABELS_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {C.INLINE_LABELS_JSON}")


if __name__ == "__main__":
    main()
