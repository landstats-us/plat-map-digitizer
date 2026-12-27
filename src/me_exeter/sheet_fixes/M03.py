"""Verified parcel extraction and sheet fixes for Exeter, ME tax map M03 (2026).

Fixes applied on top of data/exeter/work/M03.raw_polys.json + Exeter_Map_3_2026.pdf:
  1. Close 4.97 pt SW corner gap on lot 3 (ROW end 526.56,1210.80 to PARCEL 530.64,1213.68)
     and extract lot 3 (~250.7 ac, roll 3-3: 204.0 ac Perkco Supply, Inc.).
  2. Close dashed northern MATCH line (y=253.44, x=1636.32..1892.50) and extract cross-sheet
     partial p/o 6-57 (~49.7 ac, owner_sheet='M06', lot_canon='57', is_partial=True).
  3. Relabel 3 raw unlabeled polygons whose map text was skipped by extract_sheet.py:
       - #8  (4.41 ac) -> 16-1  (map text '16.01', non-standard decimal notation)
       - #72 (1.07 ac) -> 31-1  (map text '31.1', font size 10.1 pt < 10.5 pt threshold)
       - #78 (3.21 ac) -> 31-2  (map text '31.02', non-standard decimal notation)
  4. Label cemetery polygon #27 (0.58 ac, drawn with cross symbol on Tibbetts Rd between
     9-2 and 13, no text label) as lot_canon='9-3', lot_raw=None (roll 3-9-3: Town of Exeter,
     1.0 ac placeholder, $6,700 exempt / $0 taxable — only town lot on Tibbetts Rd and only
     missing 9-x lot).
  5. Merge #52 (0.94 ac) back into lot 18 (1.98 -> 2.92 ac vs 4.00 ac roll): the bisecting line
     is an UPDATE99 land-hook / tie symbol crossing Eaton Rd, not a parcel split.
  6. Merge #94 (1.95 ac) back into lot 38 (12.05 -> 13.99 ac vs 14.00 ac roll): the curved
     TAXSTRM line along the east side of lot 38 split off a 1.95 ac lobe; lot 38 extends to
     the stream (38+#94 = 13.99 ac vs 14.00 ac roll; lot 36 remains 35.84 ac vs 35.00 ac roll).
  7. Absorb 5 closed TAXSTRM pond/wetland loops inside lot 22 (#23, #37, #39, #44, #50) into
     lot 22 (70.45 -> 71.44 ac vs 70.00 ac roll) and remove the spurious holes/overlap (#50
     overlapped lot 22 in raw extraction).
  8. Preserve raw lots 19-2 and 32 as drawn:
       - 19-2 (7.59 ac): valid 2026 account 732 (Ogden, 8.0 ac, 33 Eaton Rd), where
         parse_tax_roll.py left map_lot_raw=None and kept '003-019-002+' inside situs_addr.
       - 32 (79.67 ac) & 32-1 (4.18 ac): both account 662 (Eastman, 74.41 ac, 66 Call Rd)
         and account 1017 (Swift, 4.53 ac, 76 Call Rd) carry '003-032-001' in the 2026 roll;
         polygons match their respective acreages (1.07x and 0.92x).

Note on 2026 roll sub-accounts with no separate polygon:
  - 3-14-ON (acct 835, Bemis, $0, taxacres=None) attaches to parent lot 3-14.
  - 3-31-2-ON (acct 720, Verrill, $25,110, taxacres=None) attaches to parent lot 3-31-2.
"""
from __future__ import annotations
import json
import math
import os
import sys
import cv2
import numpy as np
import pymupdf
from shapely.geometry import Polygon, MultiPolygon, Point
from shapely.ops import unary_union

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G
import extract_sheet as ES

SHEET = "M03"
RAW_PATH = os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")
EXP_PATH = os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")
PDF_PATH = C.pdf_path(SHEET)
OUT_JSON = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
OUT_PNG = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")


def _poly_from_rings(rings: list) -> Polygon:
    return Polygon(rings[0], rings[1:])


def _geom_to_rings(poly: Polygon, nd: int = 2) -> list:
    def _ring(coords):
        pts = [[round(float(x), nd), round(float(y), nd)] for x, y in coords]
        if pts and pts[0] != pts[-1]:
            pts.append(pts[0])
        return pts

    return [_ring(poly.exterior.coords)] + [_ring(h.coords) for h in poly.interiors]


def _geom_utm_acres(geom, tf: dict) -> float:
    g = G.clean_polygonal(geom)
    if g is None:
        return 0.0
    polys = [g] if isinstance(g, Polygon) else list(g.geoms)
    total_m2 = 0.0
    for p in polys:
        ext_u = [G.pdf_pt_to_utm(x, y, tf) for x, y in p.exterior.coords]
        hs_u = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in p.interiors]
        total_m2 += abs(Polygon(ext_u, hs_u).area)
    return total_m2 / 4046.8564224


def _geom_to_utm(geom, tf: dict):
    g = G.clean_polygonal(geom)
    if g is None:
        return None
    polys = [g] if isinstance(g, Polygon) else list(g.geoms)
    upolys = []
    for p in polys:
        ext_u = [G.pdf_pt_to_utm(x, y, tf) for x, y in p.exterior.coords]
        hs_u = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in p.interiors]
        up = G.clean_polygonal(Polygon(ext_u, hs_u))
        if up is not None:
            if isinstance(up, Polygon):
                upolys.append(up)
            else:
                upolys.extend(up.geoms)
    if not upolys:
        return None
    return upolys[0] if len(upolys) == 1 else MultiPolygon(upolys)


def _extract_closed_cc_polys(pg: pymupdf.Page, seeds: list[tuple[str, tuple[float, float]]], sc: float = ES.RASTER_SC) -> dict[str, Polygon]:
    """Rasterize M03 boundary layers with explicit gap closures for lot 3 and p/o 6-57."""
    W = int(math.ceil(pg.rect.width * sc))
    H = int(math.ceil(pg.rect.height * sc))
    ink = np.zeros((H, W), dtype=np.uint8)
    for d in pg.get_drawings():
        ly = d.get("layer") or ""
        if ly in ES.BDY_LAYERS or ly.upper().startswith("UPD"):
            for a, b in ES._extract_segs(d.get("items") or []):
                cx = 0.5 * (a[0] + b[0])
                cy = 0.5 * (a[1] + b[1])
                if ES._in_legend_or_title(cx, cy):
                    continue
                p0 = (int(round(a[0] * sc)), int(round(a[1] * sc)))
                p1 = (int(round(b[0] * sc)), int(round(b[1] * sc)))
                cv2.line(ink, p0, p1, 255, 2)

    def _bridge(p0: tuple[float, float], p1: tuple[float, float]):
        cv2.line(
            ink,
            (int(round(p0[0] * sc)), int(round(p0[1] * sc))),
            (int(round(p1[0] * sc)), int(round(p1[1] * sc))),
            255,
            2,
        )

    # Gap 1: Lot 3 SW corner (ROW ends at 526.56,1210.80; PARCEL starts at 530.64,1213.68)
    _bridge((526.56, 1210.80), (530.64, 1213.68))
    # Gap 2: p/o 6-57 dashed northern MATCH line (y=253.44, spans 1636.32..1892.50)
    _bridge((1636.32, 253.44), (1893.00, 253.44))

    ink_c = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    white = 255 - ink_c
    _, cc, stats, _ = cv2.connectedComponentsWithStats((white > 0).astype(np.uint8), connectivity=4)

    out = {}
    for name, (sx, sy) in seeds:
        lbl = int(cc[int(round(sy * sc)), int(round(sx * sc))])
        if lbl <= 1:
            raise RuntimeError(f"Seed for {name} at ({sx}, {sy}) hit background/ink (lbl={lbl})")
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if x <= 2 or y <= 2 or x + bw >= W - 2 or y + bh >= H - 2:
            raise RuntimeError(f"Seed for {name} leaked to page border: bbox=({x},{y},{x+bw},{y+bh})")
        m = np.zeros((bh + 2, bw + 2), dtype=np.uint8)
        m[1:bh + 1, 1:bw + 1] = (cc[y:y + bh, x:x + bw] == lbl).astype(np.uint8)
        cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hier is None or not cnts:
            raise RuntimeError(f"No contours found for {name}")
        hier = hier[0]
        ox, oy = x - 1, y - 1
        polys = []
        for ci, cnt in enumerate(cnts):
            if hier[ci][3] != -1 or cv2.contourArea(cnt) < ES.MIN_FACE_PX2:
                continue
            ap = cv2.approxPolyDP(cnt, ES.APPROX_EPS_PX, True)
            if len(ap) < 3:
                continue
            ext = [(float(p[0][0] + ox) / sc, float(p[0][1] + oy) / sc) for p in ap]
            ext.append(ext[0])
            holes = []
            ch = hier[ci][2]
            while ch != -1:
                hcnt = cnts[ch]
                if cv2.contourArea(hcnt) >= ES.MIN_HOLE_PX2:
                    hap = cv2.approxPolyDP(hcnt, ES.APPROX_EPS_PX, True)
                    if len(hap) >= 3:
                        hr = [(float(p[0][0] + ox) / sc, float(p[0][1] + oy) / sc) for p in hap]
                        hr.append(hr[0])
                        holes.append(hr)
                ch = hier[ch][0]
            base = Polygon(ext, holes)
            for poly in ES._extract_poly_list(base.buffer(0.5 / sc, join_style=2)):
                polys.append(poly)
        if not polys:
            raise RuntimeError(f"Empty cleaned geometry for {name}")
        out[name] = max(polys, key=lambda p: p.area)
    return out


def _bridge_merge(g1, g2, bridge_r: float = 1.5):
    """Merge two polygons separated by a single rasterized stroke without shifting exterior edges."""
    gap_fill = g1.buffer(bridge_r, join_style=2).intersection(g2.buffer(bridge_r, join_style=2))
    merged = G.clean_polygonal(unary_union([g1, g2, gap_fill]))
    # Guard against any stray micro-sliver if gap_fill missed a corner pixel
    if not isinstance(merged, Polygon):
        merged = G.clean_polygonal(merged.buffer(0.25, join_style=2).buffer(-0.25, join_style=2))
    return merged


def _resolve_overlaps_m2(items: list[dict], tf: dict, tol_m2: float = 0.05) -> int:
    """Trim tiny raster-buffer edge overlaps from the larger neighbor so internal overlaps <= tol_m2."""
    # Sort smaller parcels first so they keep exact geometry; larger parcel yields hairline sliver
    items.sort(key=lambda it: it["geom"].area)
    trimmed = 0
    for i in range(len(items)):
        gi_u = _geom_to_utm(items[i]["geom"], tf)
        for j in range(i + 1, len(items)):
            if not items[i]["geom"].intersects(items[j]["geom"]):
                continue
            gj_u = _geom_to_utm(items[j]["geom"], tf)
            inter_m2 = gi_u.intersection(gj_u).area
            if inter_m2 > tol_m2:
                diff = G.clean_polygonal(items[j]["geom"].difference(items[i]["geom"]))
                if diff is not None:
                    items[j]["geom"] = diff
                    trimmed += 1
    return trimmed


def _render_qa(pg: pymupdf.Page, parcels: list[dict], exp_lots: set[str], out_png: str):
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()

    for p in parcels:
        ext = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["owner_sheet"] != SHEET:
            col = (0, 215, 255)  # yellow/gold: cross-sheet p/o
        elif p["lot_canon"] == "9-3" and p["lot_raw"] is None:
            col = (230, 175, 90)  # blue-ish: cemetery inferred match
        elif p["lot_canon"] and p["lot_canon"] in exp_lots:
            col = (110, 210, 110)  # green: matched 2026 expected roll
        elif p["lot_canon"]:
            col = (90, 220, 255)  # amber: labeled, roll-note (19-2, 32)
        else:
            col = (120, 120, 240)  # red: unlabeled
        cv2.fillPoly(overlay, [ext], col)
        for h in p["rings"][1:]:
            hp = np.array([[x * sc, y * sc] for x, y in h], dtype=np.int32)
            cv2.fillPoly(overlay, [hp], (255, 255, 255))
            cv2.polylines(img, [hp], True, (0, 0, 200), 1)
        cv2.polylines(img, [ext], True, (160, 60, 0), 1)

    blended = cv2.addWeighted(overlay, 0.32, img, 0.68, 0)
    for p in parcels:
        poly = _poly_from_rings(p["rings"])
        rp = poly.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        if p["owner_sheet"] != SHEET:
            tag = f"p/o {int(p['owner_sheet'][1:])}-{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        elif p["lot_canon"]:
            tag = f"{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        else:
            tag = f"UNK ({p['calc_acres_utm']:.1f})"
        cv2.putText(blended, tag, (cx - 18, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 150), 1, cv2.LINE_AA)

    # Compact legend inside clean empty margin between compass and sheet-(2) marker
    lx, ly = 90, 540
    legend = [
        ((110, 210, 110), "M03 in expected_roll"),
        ((90, 220, 255), "M03 roll-note (19-2, 32)"),
        ((230, 175, 90), "M03 inferred cemetery (9-3)"),
        ((0, 215, 255), "Cross-sheet p/o (6-57)"),
    ]
    for k, (col, txt) in enumerate(legend):
        yy = ly + k * 20
        cv2.rectangle(blended, (lx, yy - 10), (lx + 18, yy + 3), col, -1)
        cv2.rectangle(blended, (lx, yy - 10), (lx + 18, yy + 3), (80, 80, 80), 1)
        cv2.putText(blended, txt, (lx + 24, yy + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    cv2.imwrite(out_png, blended)


def build_m03():
    C.ensure_dirs()
    raw = json.load(open(RAW_PATH))
    exp = json.load(open(EXP_PATH))
    exp_lots = set(exp["lots"].keys())
    tf = raw["transform"]

    by_id = {p["id"]: p for p in raw["parcels"]}
    geoms = {pid: G.clean_polygonal(_poly_from_rings(p["rings"])) for pid, p in by_id.items()}

    # Extract missing closed polygons (lot 3 and p/o 6-57) from PDF
    doc = pymupdf.open(PDF_PATH)
    pg = doc[0]
    extracted = _extract_closed_cc_polys(
        pg,
        seeds=[
            ("lot_3", (734.19, 1008.16)),
            ("po_6_57", (1790.88, 278.35)),
        ],
    )

    # IDs consumed by merges/absorbs
    DROP_IDS = {23, 37, 39, 44, 50, 52, 94}

    # Check lot 22 pond blobs all fall inside lot 22's exterior before filling holes
    p22_ext = Polygon(geoms[9].exterior.coords)
    for pid in (23, 37, 39, 44, 50):
        outside = geoms[pid].difference(p22_ext).area
        if outside > 1.0:
            raise RuntimeError(f"TAXSTRM blob #{pid} extends outside lot 22 exterior by {outside:.2f} pt^2")

    # Relabel / note maps keyed by raw id
    RELABLE = {
        8: ("16-1", "16.01", "Map text '16.01' skipped by extract_sheet; matches roll 3-16-1 (4.02 ac)."),
        72: ("31-1", "31.1", "Map text '31.1' (10.1 pt) below 10.5 pt filter; matches roll 3-31-1 (2.15 ac; map draws 1.07 ac incl. SW wedge)."),
        78: ("31-2", "31.02", "Map text '31.02' skipped by extract_sheet; matches roll 3-31-2 (4.00 ac)."),
        27: ("9-3", None, "Unlabeled cemetery polygon (cross symbol) on Tibbetts Rd; inferred match to roll 3-9-3 (Town of Exeter, 1.0 ac placeholder, $6,700 exempt)."),
    }
    NOTES = {
        48: "Valid 2026 roll account 732 (Ogden, 8.0 ac, 33 Eaton Rd); parse_tax_roll.py left map_lot_raw=None with '003-019-002+' inside situs_addr.",
        79: "2026 roll maps both acct 1017 (Swift, 4.53 ac, 76 Call Rd) and acct 662 (Eastman, 74.41 ac, 66 Call Rd) to 003-032-001; this polygon is Swift (32-1).",
        80: "2026 roll mis-codes acct 662 (Eastman, 74.41 ac, 66 Call Rd) as 003-032-001 instead of 003-032; preserved as map lot 32.",
        35: "Map dimensions ~2280x700 ft (~36 ac); 2026 roll lists 20.20 ac for 3-4-1 and 116.00 ac for 3-4 (combined 144.1 ac vs 136.2 ac roll).",
        63: "Map dimensions ~220x250 ft (~1.47 ac); 2026 roll lists 6.00 ac for 3-19-7 (genuine map-vs-roll discrepancy).",
    }

    items = []
    for p in raw["parcels"]:
        pid = p["id"]
        if pid in DROP_IDS:
            continue
        geom = geoms[pid]
        owner_sheet = SHEET
        lot_canon = p["lot_canon"]
        lot_raw = p["lot_raw"]
        is_partial = bool(p.get("is_partial", False))
        note = NOTES.get(pid, "")

        if pid in RELABLE:
            lot_canon, lot_raw, note = RELABLE[pid]
        elif pid == 9:
            # Lot 22: fill the 2 interior TAXSTRM holes and absorb overlapping #50
            geom = G.clean_polygonal(p22_ext)
            note = "Absorbed 5 closed TAXSTRM pond/wetland loops (#23, #37, #39, #44, #50) and removed spurious holes/overlap."
        elif pid == 49:
            # Lot 18: merge #52 separated by UPDATE99 land-hook symbol across Eaton Rd
            geom = _bridge_merge(geoms[49], geoms[52], bridge_r=1.5)
            note = "Merged raw #52 (0.94 ac) separated by UPDATE99 land-hook symbol crossing Eaton Rd (total 2.92 ac vs 4.00 ac roll)."
        elif pid == 81:
            # Lot 38: merge #94 separated by TAXSTRM stream along E side of lot 38
            geom = _bridge_merge(geoms[81], geoms[94], bridge_r=1.5)
            note = "Merged raw #94 (1.95 ac) separated by TAXSTRM stream along E edge of lot 38 (total ~14.0 ac vs 14.00 ac roll)."

        items.append({
            "owner_sheet": owner_sheet,
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "is_partial": is_partial,
            "note": note,
            "geom": geom,
        })

    # Add newly extracted lot 3 and cross-sheet p/o 6-57
    items.append({
        "owner_sheet": SHEET,
        "lot_canon": "3",
        "lot_raw": "3",
        "is_partial": False,
        "note": "Closed 4.97 pt SW corner gap between ROW (526.56,1210.80) and PARCEL (530.64,1213.68) to extract from PDF.",
        "geom": extracted["lot_3"],
    })
    items.append({
        "owner_sheet": "M06",
        "lot_canon": "57",
        "lot_raw": "p/o 6-57",
        "is_partial": True,
        "note": "Closed dashed northern MATCH line (y=253.44) to extract cross-sheet partial from Map 6.",
        "geom": extracted["po_6_57"],
    })

    # Trim any tiny raster-buffer edge overlaps so internal overlaps == 0
    trimmed = _resolve_overlaps_m2(items, tf, tol_m2=0.05)

    # Sort deterministically by (owner_sheet, lot_canon)
    items.sort(key=lambda it: (it["owner_sheet"], it["lot_canon"] or "ZZZ"))

    parcels = []
    for it in items:
        g = G.clean_polygonal(it["geom"])
        if g is None:
            raise RuntimeError(f"Empty geometry for {it['owner_sheet']}-{it['lot_canon']}")
        # Preserve MultiPolygon parts if any ever occur
        subpolys = [g] if isinstance(g, Polygon) else list(g.geoms)
        for sp in subpolys:
            ac = _geom_utm_acres(sp, tf)
            parcels.append({
                "owner_sheet": it["owner_sheet"],
                "lot_canon": it["lot_canon"],
                "lot_raw": it["lot_raw"],
                "map_acres": None,
                "calc_acres_utm": round(ac, 3),
                "is_partial": it["is_partial"],
                "note": it["note"],
                "rings": _geom_to_rings(sp),
            })

    # Validate geometry integrity and internal overlaps in UTM m^2
    invalid = []
    utm_geoms = []
    for i, p in enumerate(parcels):
        gp = _poly_from_rings(p["rings"])
        if not gp.is_valid or gp.is_empty:
            invalid.append((i, p["owner_sheet"], p["lot_canon"], "pdf_invalid"))
        gu = _geom_to_utm(gp, tf)
        if gu is None or not gu.is_valid or gu.is_empty:
            invalid.append((i, p["owner_sheet"], p["lot_canon"], "utm_invalid"))
        utm_geoms.append((gp, gu))

    overlaps = []
    for i in range(len(parcels)):
        for j in range(i + 1, len(parcels)):
            if utm_geoms[i][0].intersects(utm_geoms[j][0]):
                a_m2 = utm_geoms[i][1].intersection(utm_geoms[j][1]).area
                if a_m2 > 1.0:
                    overlaps.append((
                        f"{parcels[i]['owner_sheet']}-{parcels[i]['lot_canon']}",
                        f"{parcels[j]['owner_sheet']}-{parcels[j]['lot_canon']}",
                        round(a_m2, 2),
                    ))

    out = {
        "sheet": SHEET,
        "map_num": raw["map_num"],
        "map_code": raw["map_code"],
        "transform": tf,
        "parcels": parcels,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)

    _render_qa(pg, parcels, exp_lots, OUT_PNG)

    m03_lots = {p["lot_canon"] for p in parcels if p["owner_sheet"] == SHEET and p["lot_canon"]}
    matched = sorted(m03_lots & exp_lots)
    missing = sorted(exp_lots - m03_lots)
    extra = sorted(m03_lots - exp_lots)
    cross = [f"{p['owner_sheet']}-{p['lot_canon']}" for p in parcels if p["owner_sheet"] != SHEET]
    unlab = sum(1 for p in parcels if not p["lot_canon"])

    print(f"Wrote {OUT_JSON} ({len(parcels)} parcels; trimmed {trimmed} hairline edge overlaps)")
    print(f"Wrote {OUT_PNG}")
    print(f"Matched expected_roll: {len(matched)}/{len(exp_lots)} | missing={missing} | extra_m03={extra} | cross={cross} | unlab={unlab}")
    print(f"Invalid: {invalid} | Overlaps > 1 m^2: {overlaps}")


if __name__ == "__main__":
    build_m03()
