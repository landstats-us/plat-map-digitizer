"""Extract the vector text layer from each plat sheet.

The plat PDFs carry parcel attributes as real vector text (lot numbers, acreages,
owner names, road names) positioned in PDF-point coordinates. We harvest every
text span, classify it by font size + content, and cluster attribute tokens
around the large lot-number labels (which sit near parcel centroids).

Output: data/work/<sheet>.labels.json  with all tokens + assembled parcel-label
clusters, all coordinates in PDF points (origin top-left, y-down).
"""
from __future__ import annotations
import json, math, os, re, sys
import fitz
import src.me_windsor.config as C

AC_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(?:AC|A\.?C\.?|ACRES?)$", re.I)
NUM_RE = re.compile(r"^\d+(?:\.\d+)?$")
# lot id: digits with optional trailing letter(s), optionally a dash group (e.g. 72, 72A, 80B, 1-1)
LOTID_RE = re.compile(r"^\d{1,4}[A-Z]{0,2}(?:-\d{1,3}[A-Z]{0,2})?$")


def extract_tokens(page: fitz.Page):
    """Return list of token dicts with text, size, font, center, bbox, angle."""
    toks = []
    d = page.get_text("dict")
    for block in d["blocks"]:
        if block.get("type", 0) != 0:
            continue  # skip image blocks
        for line in block["lines"]:
            dirx, diry = line.get("dir", (1.0, 0.0))
            angle = math.degrees(math.atan2(diry, dirx))
            for span in line["spans"]:
                t = span["text"].strip()
                if not t:
                    continue
                x0, y0, x1, y1 = span["bbox"]
                toks.append({
                    "text": t,
                    "size": round(span["size"], 2),
                    "font": span["font"],
                    "cx": round((x0 + x1) / 2, 2),
                    "cy": round((y0 + y1) / 2, 2),
                    "bbox": [round(v, 2) for v in span["bbox"]],
                    "angle": round(angle, 1),
                })
    return toks


def classify(tok):
    t = tok["text"]
    sz = tok["size"]
    if AC_RE.match(t):
        return "acreage"
    if sz >= C.FONT_LOT_MIN and LOTID_RE.match(t):
        return "lot"
    if sz <= C.FONT_ROAD_MAX:
        return "road_or_note"
    # medium font: owner names or annotations
    return "owner_or_note"


def acre_value(t):
    m = AC_RE.match(t)
    return float(m.group(1)) if m else None


def cluster_parcels(tokens):
    """Attach nearby acreage + owner tokens to each lot-number token.

    Lot numbers sit at/near parcel label anchors. We greedily attach the closest
    unused acreage and owner tokens within a radius scaled to font size.
    """
    lots = [t for t in tokens if classify(t) == "lot"]
    acres = [t for t in tokens if classify(t) == "acreage"]
    owners = [t for t in tokens if classify(t) == "owner_or_note"]
    used_ac, used_ow = set(), set()
    parcels = []
    for lot in lots:
        lx, ly = lot["cx"], lot["cy"]
        # search radius: lot/acre/owner are stacked within ~3x font height
        R = max(40.0, lot["size"] * 4.0)

        def nearest(cands, used):
            best, bd = None, 1e9
            for i, c in enumerate(cands):
                if i in used:
                    continue
                dd = math.hypot(c["cx"] - lx, c["cy"] - ly)
                if dd < bd:
                    bd, best = dd, i
            return best, bd
        ai, ad = nearest(acres, used_ac)
        oi, od = nearest(owners, used_ow)
        ac, ow = None, None
        if ai is not None and ad <= R:
            used_ac.add(ai); ac = acres[ai]
        if oi is not None and od <= R:
            used_ow.add(oi); ow = owners[oi]
        parcels.append({
            "lot_id": lot["text"],
            "anchor": [lx, ly],
            "lot_size": lot["size"],
            "acreage": acre_value(ac["text"]) if ac else None,
            "acre_text": ac["text"] if ac else None,
            "owner": ow["text"] if ow else None,
        })
    return parcels


def process(sheet: str):
    doc = fitz.open(C.pdf_path(sheet))
    page = doc[0]
    toks = extract_tokens(page)
    parcels = cluster_parcels(toks)
    by_class = {}
    for t in toks:
        by_class.setdefault(classify(t), 0)
        by_class[classify(t)] += 1
    out = {
        "sheet": sheet,
        "scale_ft_per_in": C.SHEET_SCALE_FT_PER_IN.get(sheet),
        "page_pts": [page.rect.width, page.rect.height],
        "n_tokens": len(toks),
        "class_counts": by_class,
        "n_parcels_labeled": len(parcels),
        "n_with_acreage": sum(1 for p in parcels if p["acreage"]),
        "n_with_owner": sum(1 for p in parcels if p["owner"]),
        "tokens": toks,
        "parcels": parcels,
    }
    path = os.path.join(C.WORK_DIR, f"{sheet}.labels.json")
    with open(path, "w") as f:
        json.dump(out, f)
    return out


if __name__ == "__main__":
    sheets = sys.argv[1:] or C.PARCEL_SHEETS
    print(f"{'sheet':6} {'toks':>5} {'lots':>5} {'acre':>5} {'ownr':>5} {'roads':>6}  sample lot ids")
    tot = 0
    for s in sheets:
        o = process(s)
        cc = o["class_counts"]
        lots = [p["lot_id"] for p in o["parcels"]][:8]
        print(f"{s:6} {o['n_tokens']:5d} {o['n_parcels_labeled']:5d} "
              f"{o['n_with_acreage']:5d} {o['n_with_owner']:5d} "
              f"{cc.get('road_or_note',0):6d}  {lots}")
        tot += o["n_parcels_labeled"]
    print(f"\nTOTAL labeled parcels across {len(sheets)} sheets: {tot}")
