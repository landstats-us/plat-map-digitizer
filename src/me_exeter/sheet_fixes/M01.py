"""Verified extraction for Exeter, ME (Penobscot County, 23019) tax-map sheet M01.

Fixes over raw raster extraction (M01.raw_polys.json, 76 polys, 66/74 roll26):
  1. Exclude `TAXSTRM` from boundary rasterization so stream-bisected, land-hooked parcels
     re-extract seamlessly without a 1-pt slit:
       - `#68` (37.7 ac) + `13` (127.8 ac) -> `13` (~165.5 ac vs 160.0 ac tax, r=1.03)
       - `#62` (14.8 ac) + `31` (31.7 ac)  -> `31` (~46.5 ac vs 40.0 ac tax, r=1.16)
  2. Remove the internal `UPDATE93` curve separating `8` (45.1 ac) and unlabeled `#1` (45.8 ac)
     so `8` re-extracts as one ~91.0 ac polygon (vs 96.0 ac tax, r=0.95). That curve also
     clipped the NW corner of `#11`.
  3. Clip the `PARCEL` line at y~577 between x=718.08..870.24 so unlabeled strip `#11` (2.1 ac),
     explicitly land-hooked to `9-1` by the `UPDATE99` Z-bar, merges seamlessly into `9-1`
     (~14.7 ac vs 16.0 ac tax, r=0.92). Keep x=870.24..1089.84 intact (south line of `11`).
  4. Remove the `UPDATE93` horizontal line (1088.16, 1020.24)-(1242.96, 1021.20) sitting 4.3 pt
     north of the continuous `UPDATE-90` (`3750±`) line and extend the east `UPDATE 2013` line of
     `14` down to y=1026.0 so drafting sliver `#61` (0.43 ac) absorbs cleanly into `14`.
  5. Normalize label punctuation missed by extract_sheet.py:
       - `11.01` -> `lot_canon="11-1"`, `lot_raw="11.01"` (2.8 ac vs 2.75 ac tax)
       - `11.02` -> `lot_canon="11-2"`, `lot_raw="11.02"` (2.9 ac vs 2.75 ac tax)
       - `10A`   -> `lot_canon="10-A"`, `lot_raw="10A"` (4.4 ac vs 5.0 ac tax)
  6. Assign cross-sheet partial `p/o 4-8` (8.8 ac):
       - `owner_sheet="M04"`, `lot_canon="8"`, `lot_raw="p/o 4-8"`, `is_partial=True`
  7. Keep labeled parcel `5-2` (22.8 ac, no 2026 roll account; likely consolidated with `1-5`,
     which is 44.7 ac tax vs 24.7 ac for `5` alone and 47.4 ac combined).
  8. Document historic secondary label `23-A` inside `19` (no `1-23-A` in 2026 roll; `19` is
     59.7 ac vs 61.0 ac tax) and unmapped 2026 roll accounts (`1-14-ON`, `1-23-ON`, `1-12-1`,
     `1-18-5`, `1-34`).

Run standalone:
  python3 src/me_exeter/sheet_fixes/M01.py
"""
from __future__ import annotations

import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(HERE)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import cv2
import numpy as np
import pymupdf
from shapely import STRtree
from shapely.geometry import Point, Polygon

import config as C
import extract_sheet as E
import geo_utils as G

SHEET = "M01"
MAP_NUM = "1"
MAP_CODE = "001"

# Same boundary layers as extract_sheet.py EXCEPT TAXSTRM (streams bisect land-hooked lots 13 and 31).
BDY_LAYERS_NO_STRM = {"PARCEL", "PARCELS", "BOUND", "MATCH", "ROW", "0"}
RASTER_SC = 2.0
MIN_HOLE_PX2 = 1200.0
MIN_FACE_PX2 = 200.0
APPROX_EPS_PX = 1.5

# Extended lot regex supporting dots as separators (e.g. 11.01, 11.02) and alpha suffixes (e.g. 10A).
LOT_ID_DOT_RE = re.compile(r"^(?:p/?o\s+)?(\d{1,3}[A-Z]?(?:[-.]\d{1,3}[A-Z]?)*)$", re.I)
PO_OTHER_RE = re.compile(r"^p/?o\s+(\d{1,2})-(\d{1,3}[A-Z]?(?:[-.]\d{1,3}[A-Z]?)*)$", re.I)

# Lot-ID canonicalizations where CAD omits a hyphen or uses a dot.
LOT_CANON_OVERRIDES = {
    "10A": "10-A",
}

# Parcel-level audit notes attached to specific verified parcels.
PARCEL_NOTES = {
    ("M01", "8"): (
        "Merged unlabeled east half (#1, 45.8 ac) across UPDATE93 curve with 8 (45.1 ac); "
        "combined ~91.0 ac vs 96.0 ac tax (r=0.95). No missing ~45 ac account on M01."
    ),
    ("M01", "9-1"): (
        "Merged unlabeled north strip (#11, 2.1 ac) across PARCEL line y~577 via UPDATE99 "
        "land-hook tie bar; combined ~14.7 ac vs 16.0 ac tax (r=0.92)."
    ),
    ("M01", "10-A"): "Normalized CAD label '10A' to roll lot '10-A' (001-010-A).",
    ("M01", "11-1"): "Normalized dotted CAD label '11.01' to roll lot '11-1' (001-011-001).",
    ("M01", "11-2"): "Normalized dotted CAD label '11.02' to roll lot '11-2' (001-011-002).",
    ("M01", "13"): (
        "Merged land-hooked east part (#68, 37.7 ac) across excluded TAXSTRM; "
        "combined ~165.5 ac vs 160.0 ac tax (r=1.03)."
    ),
    ("M01", "31"): (
        "Merged land-hooked west part (#62, 14.8 ac) across excluded TAXSTRM; "
        "combined ~46.5 ac vs 40.0 ac tax (r=1.16)."
    ),
    ("M01", "14"): (
        "Absorbed CAD double-line drafting sliver #61 (0.43 ac) between offset UPDATE93 line "
        "(y~1020.7) and continuous UPDATE-90 3750+/- line (y~1025.5). Also note roll lot 1-12-1 "
        "(6.0 ac, 777 Greenbush Rd, B13815P136, Curtis Paul) is undrawn/unlabeled on the 2026 PDF "
        "and shares situs/deed with 1-14 and building-only sub-account 1-14-ON; left unsplit "
        "(dashed UPDATE 2013 linework inside 14 has no lot label)."
    ),
    ("M01", "14-1"): (
        "CAD dimensions show ~200 ft frontage x ~500 ft depth (~2.32 ac), matching adjacent "
        "14-2 (2.42 ac) and 14-3 (2.50 ac); 4.26 ac on 2026 roll appears to be a roll discrepancy."
    ),
    ("M01", "18-2"): (
        "Undivided on 2026 PDF; 1-18-5 (29.0 ac, Crocker, same deed B12969P114) is not drawn "
        "separately. Combined 18-2 + 18-5 = 56.0 ac tax vs 56.8 ac calc (r=1.01)."
    ),
    ("M01", "19"): (
        "Also contains historic secondary label '23-A' inside the same polygon (no 1-23-A in "
        "2026 roll; 19 is 59.7 ac calc vs 61.0 ac tax, r=0.98)."
    ),
    ("M01", "23"): "Building-only sub-account 1-23-ON (acct 992, 441 Stetson Rd) links to parent 1-23.",
    ("M01", "33"): (
        "Undivided on 2026 PDF; 1-34 (30.0 ac, Goodblood, same owner) is not drawn separately. "
        "Combined 33 + 34 = 62.0 ac tax vs 81.0 ac calc (r=1.31)."
    ),
    ("M01", "5"): (
        "Adjacent labeled lot 5-2 (22.8 ac) has no separate 2026 roll account; likely consolidated "
        "with 1-5 on the roll (44.7 ac tax vs 24.7 ac for 5 alone, 47.4 ac combined, r=1.06)."
    ),
    ("M01", "5-2"): (
        "Drawn and labeled '5-2' (12.6 pt) on 2026 PDF behind UPDATE-90 line with no tie-bar, "
        "but absent from 2026 roll; likely consolidated into 1-5 (44.7 ac tax vs 47.4 ac combined)."
    ),
    ("M04", "8"): "Cross-sheet partial labeled 'p/o 4-8' north match line to M04 (4-8, Trott Forest Products).",
}


def _norm_lot(s: str) -> str:
    canon = E._norm_lot(s)
    return LOT_CANON_OVERRIDES.get(canon, canon)


def _iter_filtered_segments(pg: pymupdf.Page):
    """Yield (a, b) boundary segments with targeted M01 CAD fixes applied."""
    removed_curve = 0
    clipped_9_1 = 0
    removed_61_line = 0
    for d in pg.get_drawings():
        ly = d.get("layer") or ""
        if not (ly in BDY_LAYERS_NO_STRM or ly.upper().startswith("UPD")):
            continue
        r = d["rect"]
        items = d.get("items") or []

        # Fix 2: Drop the 14-segment UPDATE93 curve dividing 8 (#5) and unlabeled #1 (and clipping #11 NW corner).
        if (
            ly == "UPDATE93"
            and len(items) == 14
            and 715 <= r.x0 <= 722
            and 285 <= r.y0 <= 292
            and 975 <= r.x1 <= 985
            and 564 <= r.y1 <= 572
        ):
            removed_curve += 1
            continue

        # Fix 4a: Drop the offset UPDATE93 horizontal line creating drafting sliver #61 above UPDATE-90.
        if (
            ly == "UPDATE93"
            and len(items) == 1
            and 1085 <= r.x0 <= 1091
            and 1018 <= r.y0 <= 1023
            and 1240 <= r.x1 <= 1246
            and 1019 <= r.y1 <= 1024
        ):
            removed_61_line += 1
            continue

        for a, b in E._extract_segs(items):
            # Fix 3: Clip the PARCEL line between land-hooked strip #11 and 9-1 (x=718.08..870.24),
            # preserving x=870.24..1089.84 (south edge of lot 11 / north edge of lot 9).
            if (
                ly == "PARCEL"
                and 575.5 <= a[1] <= 579.5
                and 575.5 <= b[1] <= 579.5
                and min(a[0], b[0]) < 725.0
                and max(a[0], b[0]) > 1085.0
            ):
                y_at_clip = a[1] + (870.24 - a[0]) / (b[0] - a[0]) * (b[1] - a[1])
                right_pt = a if a[0] > b[0] else b
                clipped_9_1 += 1
                yield (870.24, y_at_clip), right_pt
                continue

            cx = 0.5 * (a[0] + b[0])
            cy = 0.5 * (a[1] + b[1])
            if E._in_legend_or_title(cx, cy):
                continue
            yield a, b

    # Fix 4b: Extend lot 14's east UPDATE 2013 line from (1242.96, 1021.20) down to meet UPDATE-90 (~1025.5).
    yield (1242.96, 1020.50), (1242.96, 1026.00)

    assert removed_curve == 1, f"Expected 1 UPDATE93 curve removed in lot 8, got {removed_curve}"
    assert clipped_9_1 == 1, f"Expected 1 PARCEL line clipped at #11/9-1, got {clipped_9_1}"
    assert removed_61_line == 1, f"Expected 1 UPDATE93 sliver line removed at #61, got {removed_61_line}"


def _extract_faces(pg: pymupdf.Page, tf: dict, sc: float = RASTER_SC):
    W = int(math.ceil(pg.rect.width * sc))
    H = int(math.ceil(pg.rect.height * sc))
    ink = np.zeros((H, W), dtype=np.uint8)
    for a, b in _iter_filtered_segments(pg):
        p0 = (int(round(a[0] * sc)), int(round(a[1] * sc)))
        p1 = (int(round(b[0] * sc)), int(round(b[1] * sc)))
        cv2.line(ink, p0, p1, 255, 2)

    ink_c = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    white = 255 - ink_c
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats((white > 0).astype(np.uint8), connectivity=4)

    polys = []
    for i in range(1, n_cc):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < MIN_FACE_PX2 or area > 0.35 * W * H:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if x <= 2 or y <= 2 or x + bw >= W - 2 or y + bh >= H - 2:
            continue
        m = np.zeros((bh + 2, bw + 2), dtype=np.uint8)
        m[1:bh + 1, 1:bw + 1] = (cc[y:y + bh, x:x + bw] == i).astype(np.uint8)
        cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hier is None or not cnts:
            continue
        hier = hier[0]
        ox, oy = x - 1, y - 1
        for ci, cnt in enumerate(cnts):
            if hier[ci][3] != -1 or cv2.contourArea(cnt) < MIN_FACE_PX2:
                continue
            ap = cv2.approxPolyDP(cnt, APPROX_EPS_PX, True)
            if len(ap) < 3:
                continue
            ext = [(float(p[0][0] + ox) / sc, float(p[0][1] + oy) / sc) for p in ap]
            ext.append(ext[0])
            holes = []
            ch = hier[ci][2]
            while ch != -1:
                hcnt = cnts[ch]
                if cv2.contourArea(hcnt) >= MIN_HOLE_PX2:
                    hap = cv2.approxPolyDP(hcnt, APPROX_EPS_PX, True)
                    if len(hap) >= 3:
                        hr = [(float(p[0][0] + ox) / sc, float(p[0][1] + oy) / sc) for p in hap]
                        hr.append(hr[0])
                        holes.append(hr)
                ch = hier[ch][0]
            base = Polygon(ext, holes)
            for poly in E._extract_poly_list(base.buffer(0.5 / sc, join_style=2)):
                ext_u = [G.pdf_pt_to_utm(px, py, tf) for px, py in poly.exterior.coords]
                hs_u = [[G.pdf_pt_to_utm(px, py, tf) for px, py in h.coords] for h in poly.interiors]
                ac = abs(Polygon(ext_u, hs_u).area) / 4046.8564224
                if ac < 0.02:
                    continue
                polys.append((poly, ac))
    return polys


def _extract_all_lot_labels(pg: pymupdf.Page):
    labels = []
    for blk in pg.get_text("dict")["blocks"]:
        for ln in blk.get("lines", []):
            for sp in ln.get("spans", []):
                txt = sp["text"].strip()
                if not txt:
                    continue
                bb = sp["bbox"]
                cx, cy = (bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0
                if E._in_legend_or_title(cx, cy):
                    continue
                sz = sp["size"]
                if sp["font"] == "ArialMT" and 10.5 <= sz <= 14.5:
                    if txt.lower() in ("legend", "sheet", "exeter"):
                        continue
                    mo = PO_OTHER_RE.match(txt)
                    if mo and mo.group(1) != MAP_NUM:
                        labels.append({
                            "text": txt,
                            "owner_sheet": f"M{int(mo.group(1)):02d}",
                            "lot_canon": _norm_lot(mo.group(2)),
                            "is_partial": True,
                            "cx": round(cx, 2),
                            "cy": round(cy, 2),
                        })
                        continue
                    m = LOT_ID_DOT_RE.match(txt)
                    if m:
                        labels.append({
                            "text": txt,
                            "owner_sheet": SHEET,
                            "lot_canon": _norm_lot(m.group(1)),
                            "is_partial": bool(re.match(r"^p/?o\s+", txt, re.I)),
                            "cx": round(cx, 2),
                            "cy": round(cy, 2),
                        })
    return labels


def _to_utm_poly(rings: list, tf: dict):
    ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in rings[0]]
    holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h] for h in rings[1:]]
    return G.clean_polygonal(Polygon(ext, holes))


def _render_verified_qa(pg: pymupdf.Page, parcels: list[dict], exp_lots: set[str], out_png: str):
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    for p in parcels:
        pts_ext = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["owner_sheet"] != SHEET:
            col = (0, 165, 255)  # orange: cross-sheet p/o
        elif p["lot_canon"] and p["lot_canon"] in exp_lots:
            col = (100, 210, 100)  # green: matched 2026 roll
        elif p["lot_canon"]:
            col = (240, 200, 70)  # cyan/blue: mapped lot not in 2026 roll (5-2)
        else:
            col = (120, 120, 240)  # red/pink: unlabeled
        cv2.fillPoly(overlay, [pts_ext], col)
        for h in p["rings"][1:]:
            pts_h = np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32)
            cv2.fillPoly(overlay, [pts_h], (255, 255, 255))
        cv2.polylines(img, [pts_ext], True, (130, 50, 0), 1)

    blended = cv2.addWeighted(overlay, 0.34, img, 0.66, 0)
    for p in parcels:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        rp = poly.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        if p["owner_sheet"] != SHEET:
            tag = f"p/o {int(p['owner_sheet'][1:])}-{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        elif p["lot_canon"]:
            tag = f"{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        else:
            tag = f"UNLBL ({p['calc_acres_utm']:.1f})"
        fsc = 0.30 if p["calc_acres_utm"] < 6.0 else 0.38
        cv2.putText(blended, tag, (cx - 18, cy + 3), cv2.FONT_HERSHEY_SIMPLEX, fsc, (0, 0, 150), 1, cv2.LINE_AA)

    # Compact legend in upper-left blank space
    matched_n = len({p["lot_canon"] for p in parcels if p["owner_sheet"] == SHEET and p["lot_canon"] in exp_lots})
    po_n = sum(1 for p in parcels if p["owner_sheet"] != SHEET)
    unlbl_n = sum(1 for p in parcels if not p["lot_canon"])
    lines = [
        f"M01 VERIFIED  ({len(parcels)} parcels)",
        f"2026 roll matched: {matched_n}/{len(exp_lots)}",
        f"Cross-sheet p/o: {po_n}  Unlabeled: {unlbl_n}",
        "Green = M01 roll26 | Orange = p/o 4-8 | Cyan = 5-2 (not in roll)",
    ]
    cv2.rectangle(blended, (18, 18), (520, 108), (255, 255, 255), -1)
    cv2.rectangle(blended, (18, 18), (520, 108), (80, 80, 80), 1)
    for idx, line in enumerate(lines):
        cv2.putText(blended, line, (28, 38 + idx * 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (20, 20, 20), 1, cv2.LINE_AA)

    cv2.imwrite(out_png, blended)


def main():
    raw_path = os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")
    exp_path = os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")
    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")

    raw = json.load(open(raw_path))
    exp = json.load(open(exp_path))
    tf = raw["transform"]
    exp_lots = exp["lots"]
    exp_set = set(exp_lots.keys())

    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]

    faces = _extract_faces(pg, tf)
    labels = _extract_all_lot_labels(pg)
    geom_list = [p for p, _ in faces]
    tree = STRtree(geom_list)

    hits = {i: [] for i in range(len(faces))}
    unmatched_labels = []
    for lbl in labels:
        pt = Point(lbl["cx"], lbl["cy"])
        cands = [int(i) for i in tree.query(pt) if geom_list[int(i)].contains(pt)]
        if cands:
            hits[min(cands, key=lambda i: geom_list[i].area)].append(lbl)
        else:
            unmatched_labels.append(lbl)
    assert not unmatched_labels, f"Unmatched lot labels: {unmatched_labels}"

    parcels = []
    for i, (poly, ac) in enumerate(faces):
        lls = hits[i]
        if len(lls) > 1:
            texts = sorted(l["text"] for l in lls)
            assert texts == ["19", "23-A"], f"Unexpected multi-label polygon {i}: {texts}"
            chosen = next(l for l in lls if l["text"] == "19")
        elif len(lls) == 1:
            chosen = lls[0]
        else:
            raise AssertionError(
                f"Unexpected unlabeled polygon {i}: ac={ac:.3f} bounds={[round(v, 1) for v in poly.bounds]}"
            )

        ext = [[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]
        if ext[0] != ext[-1]:
            ext.append(ext[0])
        holes = []
        for h in poly.interiors:
            hr = [[round(x, 2), round(y, 2)] for x, y in h.coords]
            if hr[0] != hr[-1]:
                hr.append(hr[0])
            holes.append(hr)

        osh = chosen["owner_sheet"]
        lc = chosen["lot_canon"]
        parcels.append({
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": chosen["text"],
            "map_acres": None,
            "calc_acres_utm": round(ac, 3),
            "is_partial": bool(chosen["is_partial"]),
            "note": PARCEL_NOTES.get((osh, lc), ""),
            "rings": [ext] + holes,
        })

    # Sort deterministically: M01 lots in natural numeric order, then cross-sheet partials.
    def _sort_key(p):
        parts = [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p["lot_canon"] or "")]
        return (0 if p["owner_sheet"] == SHEET else 1, p["owner_sheet"], [str(x).zfill(6) if isinstance(x, int) else x for x in parts])

    parcels.sort(key=_sort_key)

    # Validate geometry validity and zero internal overlaps > 1 m^2 in BOTH PDF pt and UTM.
    utm_geoms = []
    for idx, p in enumerate(parcels):
        g_pdf = Polygon(p["rings"][0], p["rings"][1:])
        g_utm = _to_utm_poly(p["rings"], tf)
        assert g_pdf.is_valid and g_pdf.area > 0, f"Invalid PDF geom at idx={idx} {p['owner_sheet']}-{p['lot_canon']}"
        assert g_utm is not None and g_utm.is_valid and g_utm.area > 0, f"Invalid UTM geom at idx={idx} {p['owner_sheet']}-{p['lot_canon']}"
        assert p["rings"][0][0] == p["rings"][0][-1], f"Unclosed ext ring at idx={idx}"
        for h in p["rings"][1:]:
            assert h[0] == h[-1], f"Unclosed hole ring at idx={idx}"
        utm_geoms.append(g_utm)

    overlaps = []
    for i in range(len(utm_geoms)):
        for j in range(i + 1, len(utm_geoms)):
            if utm_geoms[i].intersects(utm_geoms[j]):
                oa = utm_geoms[i].intersection(utm_geoms[j]).area
                if oa > 1.0:
                    overlaps.append((
                        f"{parcels[i]['owner_sheet']}-{parcels[i]['lot_canon']}",
                        f"{parcels[j]['owner_sheet']}-{parcels[j]['lot_canon']}",
                        round(oa, 2),
                    ))
    assert not overlaps, f"Internal overlaps > 1 m^2: {overlaps}"

    out = {
        "sheet": SHEET,
        "map_num": MAP_NUM,
        "map_code": MAP_CODE,
        "transform": tf,
        "parcels": parcels,
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)

    _render_verified_qa(pg, parcels, exp_set, out_png)

    # Summary audit report
    matched = {p["lot_canon"] for p in parcels if p["owner_sheet"] == SHEET and p["lot_canon"] in exp_set}
    missing = sorted(exp_set - matched)
    extras = [(p["owner_sheet"], p["lot_canon"], p["calc_acres_utm"]) for p in parcels if not (p["owner_sheet"] == SHEET and p["lot_canon"] in exp_set)]
    unlabeled = sum(1 for p in parcels if not p["lot_canon"])
    print(f"Wrote {out_json} and {out_png}")
    print(f"  parcels={len(parcels)} roll26={len(matched)}/{len(exp_set)} unlabeled={unlabeled} invalid=0 overlaps>1m2=0")
    print(f"  cross-sheet/extras={extras}")
    print(f"  unmapped roll26 ({len(missing)}): {missing}")

    outliers = []
    for p in parcels:
        if p["owner_sheet"] != SHEET or p["lot_canon"] not in exp_lots:
            continue
        tac = sum((r.get("taxacres") or 0) for r in exp_lots[p["lot_canon"]])
        if tac > 0:
            ratio = p["calc_acres_utm"] / tac
            if ratio > 1.5 or ratio < 0.67:
                outliers.append((p["lot_canon"], p["calc_acres_utm"], tac, round(ratio, 3)))
    print(f"  area-ratio outliers (>1.5x or <0.67x): {outliers}")

    print("\n  Key merged / normalized parcels:")
    for key in [
        ("M01", "8"), ("M01", "9-1"), ("M01", "10-A"), ("M01", "11-1"), ("M01", "11-2"),
        ("M01", "13"), ("M01", "14"), ("M01", "31"), ("M01", "5"), ("M01", "5-2"),
        ("M01", "18-2"), ("M01", "33"), ("M01", "19"), ("M04", "8"),
    ]:
        p = next((x for x in parcels if (x["owner_sheet"], x["lot_canon"]) == key), None)
        if p:
            tac = sum((r.get("taxacres") or 0) for r in exp_lots[key[1]]) if key[0] == SHEET and key[1] in exp_lots else None
            rstr = f"{p['calc_acres_utm']/tac:.3f}" if tac else "n/a"
            print(f"    {key[0]}-{key[1]:5s} raw={p['lot_raw']:8s} calc={p['calc_acres_utm']:7.3f} tax={str(tac):>6s} r={rstr:>5s} partial={p['is_partial']}")


if __name__ == "__main__":
    main()
