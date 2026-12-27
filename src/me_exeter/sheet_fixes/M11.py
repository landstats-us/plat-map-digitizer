"""Verified extraction & sheet fixes for Exeter, ME Map 11 (Exeter_Map_11_2026.pdf).

Fixes applied relative to raw extract_sheet.py output:
1. Bridge dashed UPDATE99 divider between 14-1 and 14 (y ~ 1027.7).
2. Bridge dashed MATCH lines to close cross-sheet partials:
   - p/o 8-3  (owner_sheet=M08, lot_canon=3,  is_partial=True)
   - p/o 8-25 (owner_sheet=M08, lot_canon=25, is_partial=True)
   - p/o 12-14 (owner_sheet=M12, lot_canon=14, is_partial=True, including the
     bottom discontinued-Champeon-Rd notch joined by a land-hook arrow)
3. Suppress internal PARCEL lines separating #9 from #8/#11 and TAXSTRM segments
   inside lot 8 so all four land-hook-connected parts of lot 8 (#8, #9, #11,
   and P/O 8 east of the stream/transmission easement) extract as one clean
   lot 8 polygon (~270.7 ac vs 250.0 taxacres, ratio ~1.08).
4. Assign alpha-suffixed lot labels missed by extract_sheet regex: 2-A, 2-B, 2-C.
5. Assign 17-1 via the curved green leader arrow south of Champeon Rd (note: no
   separate 2026 tax-roll account for 11-17-1; likely assessed with 11-17).
6. Note: 11-5-1 (acct 833, 3.0 ac, BILL & BARB GOURLEY INC, Valley Ave) is not
   drawn on Map 11 (unmapped out-conveyance; lot 5 measures ~30.1 ac vs 21.58).
"""
from __future__ import annotations
import json
import math
import os
import sys
import cv2
import numpy as np
import pymupdf
from shapely import STRtree
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(HERE)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G
import extract_sheet as ES

SHEET = "M11"
MAP_NUM = "11"
MAP_CODE = "011"
SC = ES.RASTER_SC


def _utm_area_ac(poly: Polygon, tf: dict) -> float:
    ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext, holes).area) / 4046.8564224


def _suppress_seg(ly: str, a: tuple[float, float], b: tuple[float, float]) -> bool:
    mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
    # Suppress TAXSTRM inside lot 8 so #8/#11/#12 (P/O 8) merge cleanly across stream.
    if ly == "TAXSTRM" and 1665.0 <= mx <= 2046.0 and 422.0 <= my <= 850.0:
        return True
    # Suppress the two PARCEL lines separating #9 from #8 and #11 (joined by hook arrow).
    if ly == "PARCEL":
        # #9 south edge: (1670.40,537.60) -> (1585.44,537.84)
        if 1584.0 <= min(a[0], b[0]) and max(a[0], b[0]) <= 1672.0 and 536.0 <= my <= 539.5 and abs(a[1] - b[1]) < 2.0:
            return True
        # #9 west edge: (1585.44,537.84) -> (1586.88,418.32)
        if 1584.0 <= mx <= 1588.5 and 416.0 <= min(a[1], b[1]) and max(a[1], b[1]) <= 540.0 and abs(a[0] - b[0]) < 3.0:
            return True
        # #8/#11 divider line: (1671.60,422.64) -> (1666.80,882.48) ONLY north of lot 20 (y <= 683.5)
        # Keep the portion south of lot 20's NW corner (we split it below when drawing).
        # Bottom notch of p/o 12-14 (joined by hook arrow across discontinued Champeon Rd):
        # (1894.32,1240.56)-(1893.60,1218.00)-(2021.76,1214.64)-(2022.96,1238.40)
        if 1892.0 <= mx <= 2025.0 and 1213.0 <= my <= 1242.0:
            return True
    return False


def _extract_faces(pg: pymupdf.Page, tf: dict) -> list[tuple[Polygon, float]]:
    W = int(math.ceil(pg.rect.width * SC))
    H = int(math.ceil(pg.rect.height * SC))
    ink = np.zeros((H, W), dtype=np.uint8)

    def draw(a, b):
        cv2.line(ink, (int(round(a[0] * SC)), int(round(a[1] * SC))),
                 (int(round(b[0] * SC)), int(round(b[1] * SC))), 255, 2)

    for d in pg.get_drawings():
        ly = d.get("layer") or ""
        if ly in ES.BDY_LAYERS or ly.upper().startswith("UPD"):
            for a, b in ES._extract_segs(d.get("items") or []):
                mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
                if ES._in_legend_or_title(mx, my):
                    continue
                if _suppress_seg(ly, a, b):
                    continue
                # For the vertical PARCEL line (1671.60,422.64)->(1666.80,882.48) separating #8/#11
                # north of lot 20, keep only the portion bounding lot 20 (y >= 677.5).
                if ly == "PARCEL" and abs(a[0] - 1671.6) < 2.0 and abs(b[0] - 1666.8) < 2.0 and min(a[1], b[1]) < 430.0 and max(a[1], b[1]) > 875.0:
                    y_cut = 632.0
                    # interpolate x at y_cut
                    t = (y_cut - a[1]) / (b[1] - a[1])
                    xc = a[0] + t * (b[0] - a[0])
                    draw((xc, y_cut), b)
                    continue
                draw(a, b)

    # Exact CAD bridge lines:
    # 1. UPDATE99 divider between 14-1 and 14 (extended 3 pt to meet ROW and PARCEL)
    draw((1265.0, 1027.70), (1419.5, 1027.44))
    # 2. South MATCH line closing p/o 8-3
    draw((827.04, 969.36), (985.0, 973.60))
    # 3. South MATCH line closing p/o 8-25
    draw((1030.32, 975.60), (1261.0, 979.20))
    # 4. East MATCH line closing p/o 12-14 (north corner to bottom PARCEL line)
    draw((2043.84, 848.40), (2042.88, 1242.72))

    # Also bridge the tiny gap between p/o 8-25 top/west line if any: check exact rendered faces!
    ink_c = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    white = 255 - ink_c
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats((white > 0).astype(np.uint8), connectivity=4)

    polys: list[tuple[Polygon, float]] = []
    for i in range(1, n_cc):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < ES.MIN_FACE_PX2 or area > 0.35 * W * H:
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
            if hier[ci][3] != -1 or cv2.contourArea(cnt) < ES.MIN_FACE_PX2:
                continue
            ap = cv2.approxPolyDP(cnt, ES.APPROX_EPS_PX, True)
            if len(ap) < 3:
                continue
            ext = [(float(p[0][0] + ox) / SC, float(p[0][1] + oy) / SC) for p in ap]
            ext.append(ext[0])
            holes = []
            ch = hier[ci][2]
            while ch != -1:
                hcnt = cnts[ch]
                if cv2.contourArea(hcnt) >= ES.MIN_HOLE_PX2:
                    hap = cv2.approxPolyDP(hcnt, ES.APPROX_EPS_PX, True)
                    if len(hap) >= 3:
                        hr = [(float(p[0][0] + ox) / SC, float(p[0][1] + oy) / SC) for p in hap]
                        hr.append(hr[0])
                        holes.append(hr)
                ch = hier[ch][0]
            base = Polygon(ext, holes)
            for poly in ES._extract_poly_list(base.buffer(0.5 / SC, join_style=2)):
                ac = _utm_area_ac(poly, tf)
                if ac < 0.02:
                    continue
                polys.append((poly, ac))
    return polys


def _ring_coords(ring) -> list[list[float]]:
    coords = [[round(float(x), 2), round(float(y), 2)] for x, y in ring.coords]
    if coords[0] != coords[-1]:
        coords.append(coords[0])
    return coords


def build() -> dict:
    raw = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")))
    tf = raw["transform"]
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))["lots"]

    pg = pymupdf.open(C.pdf_path(SHEET))[0]
    faces = _extract_faces(pg, tf)
    geoms = [p for p, _ in faces]
    tree = STRtree(geoms)

    # Start with standard CAD labels (excluding P/O 8 since lot 8 is merged as one polygon).
    lot_labels, other_labels = ES._extract_labels(pg, MAP_NUM)
    manual_labels = [
        {"owner_sheet": "M11", "lot_canon": "2-A", "lot_raw": "2-A", "is_partial": False, "cx": 800.19, "cy": 813.69, "note": "alpha suffix label"},
        {"owner_sheet": "M11", "lot_canon": "2-B", "lot_raw": "2-B", "is_partial": False, "cx": 762.68, "cy": 787.10, "note": "alpha suffix label"},
        {"owner_sheet": "M11", "lot_canon": "2-C", "lot_raw": "2-C", "is_partial": False, "cx": 733.20, "cy": 756.19, "note": "alpha suffix label"},
        {"owner_sheet": "M11", "lot_canon": "17-1", "lot_raw": "17-1", "is_partial": False, "cx": 1465.05, "cy": 1249.26, "note": "green leader arrow from 17-1 south of Champeon Rd; no separate 2026 roll acct"},
        {"owner_sheet": "M08", "lot_canon": "3", "lot_raw": "p/o 8-3", "is_partial": True, "cx": 902.91, "cy": 942.61, "note": "cross-sheet p/o closed along MATCH line"},
        {"owner_sheet": "M08", "lot_canon": "25", "lot_raw": "p/o 8-25", "is_partial": True, "cx": 1150.14, "cy": 949.10, "note": "cross-sheet p/o closed along MATCH line"},
        {"owner_sheet": "M12", "lot_canon": "14", "lot_raw": "p/o 12-14", "is_partial": True, "cx": 1980.04, "cy": 1022.48, "note": "cross-sheet p/o closed along MATCH line; includes bottom notch per hook arrow"},
    ]

    all_labels = []
    for l in lot_labels:
        if l["text"].upper() == "P/O 8" or l["lot_canon"] == "17-1":
            continue
        note = ""
        if l["lot_canon"] == "8":
            note = "merged #8 + #9 + #11 + P/O 8 across TAXSTRM per 3 land-hook arrows"
        elif l["lot_canon"] in ("14", "14-1"):
            note = "split along bridged UPDATE99 dashed line"
        all_labels.append({
            "owner_sheet": SHEET,
            "lot_canon": l["lot_canon"],
            "lot_raw": l["text"],
            "is_partial": False,
            "cx": l["cx"],
            "cy": l["cy"],
            "note": note,
        })
    all_labels.extend(manual_labels)

    hits: dict[int, list[dict]] = {i: [] for i in range(len(faces))}
    unmatched = []
    for lbl in all_labels:
        pt = Point(lbl["cx"], lbl["cy"])
        cands = [int(i) for i in tree.query(pt) if geoms[int(i)].contains(pt)]
        if cands:
            hits[min(cands, key=lambda i: geoms[i].area)].append(lbl)
        else:
            unmatched.append(lbl)

    if unmatched:
        raise RuntimeError(f"M11 unmatched labels: {unmatched}")

    # Trim any hairline raster-dilation overlap (> 0) in increasing area order.
    order = sorted(range(len(faces)), key=lambda i: faces[i][1])
    accepted: list[tuple[int, Polygon]] = []
    acc_geoms: list[Polygon] = []
    for i in order:
        if not hits[i]:
            continue  # drop any unlabeled slivers/road strips
        g = G.clean_polygonal(faces[i][0])
        if g is None:
            continue
        if acc_geoms:
            u = unary_union([ag for ag in acc_geoms if ag.intersects(g)])
            if not u.is_empty:
                g = G.clean_polygonal(g.difference(u))
        if g is None or g.area <= 0:
            continue
        # Keep largest polygon if difference produced micro-slivers
        if hasattr(g, "geoms"):
            g = max(g.geoms, key=lambda p: p.area)
        accepted.append((i, g))
        acc_geoms.append(g)

    parcels = []
    for i, poly in accepted:
        lls = hits[i]
        if len(lls) > 1:
            raise RuntimeError(f"M11 multi-label face #{i}: {lls}")
        l = lls[0]
        ac = _utm_area_ac(poly, tf)
        parcels.append({
            "owner_sheet": l["owner_sheet"],
            "lot_canon": l["lot_canon"],
            "lot_raw": l["lot_raw"],
            "map_acres": None,
            "calc_acres_utm": round(ac, 3),
            "is_partial": bool(l["is_partial"]),
            "note": l["note"],
            "rings": [_ring_coords(poly.exterior)] + [_ring_coords(h) for h in poly.interiors],
        })

    # Verify zero unlabeled dropped surprises & dump QA stats.
    dropped = [(i, round(faces[i][1], 3), [round(faces[i][0].representative_point().x, 1), round(faces[i][0].representative_point().y, 1)])
               for i in range(len(faces)) if not hits[i]]
    print(f"M11 dropped unlabeled faces ({len(dropped)}): {dropped}")

    # Validate geometry + internal overlaps in UTM.
    utm_geoms = []
    invalid = 0
    for p in parcels:
        ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in p["rings"][0]]
        holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h] for h in p["rings"][1:]]
        g = Polygon(ext, holes)
        if not g.is_valid or g.is_empty:
            invalid += 1
        utm_geoms.append(g)
    ov_count = 0
    max_ov = 0.0
    ut = STRtree(utm_geoms)
    for i, g in enumerate(utm_geoms):
        for j in ut.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(utm_geoms[j])
            if not inter.is_empty and inter.area > 1.0:
                ov_count += 1
                max_ov = max(max_ov, inter.area)
                print(f"  OVERLAP {parcels[i]['lot_canon']} vs {parcels[j]['lot_canon']}: {inter.area:.2f} m2")

    own_lots = {p["lot_canon"] for p in parcels if p["owner_sheet"] == SHEET and p["lot_canon"]}
    matched = own_lots & set(exp.keys())
    missing = sorted(set(exp.keys()) - own_lots)
    extra = sorted(own_lots - set(exp.keys()))
    print(f"M11 parcels={len(parcels)} own_roll={len(matched)}/{len(exp)} invalid={invalid} overlaps>1m2={ov_count} (max={max_ov:.2f} m2)")
    print(f"  missing_roll={missing} extra_own={extra}")
    for p in sorted(parcels, key=lambda x: (x["owner_sheet"], x["lot_canon"] or "")):
        if p["owner_sheet"] == SHEET and p["lot_canon"] in exp:
            tac = sum(r.get("taxacres") or 0 for r in exp[p["lot_canon"]])
            r = p["calc_acres_utm"] / tac if tac > 0 else None
            if r is not None and (r > 1.5 or r < 0.67):
                print(f"  OUTLIER {p['lot_canon']}: calc={p['calc_acres_utm']:.3f} tac={tac:.3f} ratio={r:.2f}")

    assert invalid == 0, f"Invalid geometries: {invalid}"
    assert ov_count == 0, f"Overlaps > 1 m2: {ov_count}"

    out = {
        "sheet": SHEET,
        "map_num": MAP_NUM,
        "map_code": MAP_CODE,
        "transform": tf,
        "parcels": parcels,
    }
    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_json, "w") as f:
        json.dump(out, f)

    # Render QA PNG
    rsc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(rsc, rsc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for p in parcels:
        pts = np.array([[x * rsc, y * rsc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["owner_sheet"] != SHEET:
            col = (235, 190, 90)
        elif p["lot_canon"] in exp:
            col = (110, 210, 110)
        else:
            col = (90, 220, 255)
        cv2.fillPoly(overlay, [pts], col)
        for h in p["rings"][1:]:
            hpts = np.array([[x * rsc, y * rsc] for x, y in h], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (150, 50, 0), 1)
    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)
    for p in parcels:
        g = Polygon(p["rings"][0], p["rings"][1:])
        rp = g.representative_point()
        cx, cy = int(rp.x * rsc), int(rp.y * rsc)
        lbl = f"{p['lot_canon']}" if p["owner_sheet"] == SHEET else f"{p['owner_sheet']}-{p['lot_canon']}"
        tag = f"{lbl} ({p['calc_acres_utm']:.1f})"
        cv2.putText(blended, tag, (cx - 20, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 170), 1, cv2.LINE_AA)
    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    cv2.imwrite(out_png, blended)
    print(f"Wrote {out_json} and {out_png}")
    return out


if __name__ == "__main__":
    build()
