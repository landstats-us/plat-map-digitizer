"""Verified extraction & sheet fixes for Exeter, ME Map 13 (Exeter_Map_13_2026.pdf).

Exeter Corners village inset (1"=200'), preserving the locked transform in
M13.raw_polys.json (0.5 m median error vs M08 Cider Hill Rd / Exeter Rd corner).

Fixes applied relative to raw extract_sheet.py output:
1. Bridge collinear dashed DISCONT segments along Old Avenue Road and its spur
   between lots 4 and 5 (closing endpoints cleanly to ROW / PARCEL / UPDATE 2013)
   so the entire NW block closes: 4, 5 (house lot + backland west of spur joined
   by green land-hook arrow!), 6-2, 7, 8, and 9.
   - Lot 5 has 2 parts separated by the discontinued spur road: 5 house lot
     (~0.88 ac) and 5 backland north of lots 1-4 / east of stream (~6.71 ac);
     total ~7.59 ac vs 8.0 taxacres (ratio ~0.95)! Both emitted with
     owner_sheet=M13, lot_canon=5, is_partial=True so clip_merge dissolves them
     into one MultiPolygon without inventing road ownership across the spur.
2. Normalize 9A -> lot_canon="9-A" (lot_raw="9A") to match 2026 roll 13-9-A.
3. Resolve multi-label #22 (['18-1', '18-3']) and unlabeled #24: the green
   target-circle leader arrow from 18-3 points directly into #24 (~0.53 ac vs
   0.60 taxacres), while #22 is 18-1 (~2.06 ac vs 2.15 taxacres).
4. Drop discontinued Old Avenue Rd and spur ROW strips.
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

SHEET = "M13"
MAP_NUM = "13"
MAP_CODE = "013"
SC = ES.RASTER_SC


def _utm_area_ac(poly: Polygon, tf: dict) -> float:
    ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext, holes).area) / 4046.8564224


def _bridge_discont(segs: list[tuple[tuple[float, float], tuple[float, float]]]) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    pts = []
    for i, (a, b) in enumerate(segs):
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy)
        if L > 1.0:
            pts.append((i, a, (-dx / L, -dy / L)))
            pts.append((i, b, (dx / L, dy / L)))
    bridges = []
    for i in range(len(pts)):
        si, p, d = pts[i]
        best = None
        for j in range(len(pts)):
            if i == j:
                continue
            sj, q, e = pts[j]
            if si == sj:
                continue
            vx, vy = q[0] - p[0], q[1] - p[1]
            dist = math.hypot(vx, vy)
            if 0.5 < dist < 24.0:
                ux, uy = vx / dist, vy / dist
                if d[0] * ux + d[1] * uy > 0.92 and (-e[0]) * ux + (-e[1]) * uy > 0.92:
                    if best is None or dist < best[0]:
                        best = (dist, p, q)
        if best:
            bridges.append((best[1], best[2]))
    return bridges


def _extract_faces(pg: pymupdf.Page, tf: dict) -> list[tuple[Polygon, float]]:
    W = int(math.ceil(pg.rect.width * SC))
    H = int(math.ceil(pg.rect.height * SC))
    ink = np.zeros((H, W), dtype=np.uint8)

    def draw(a, b):
        cv2.line(ink, (int(round(a[0] * SC)), int(round(a[1] * SC))),
                 (int(round(b[0] * SC)), int(round(b[1] * SC))), 255, 2)

    discont_segs = []
    for d in pg.get_drawings():
        ly = d.get("layer") or ""
        if ly in ES.BDY_LAYERS or ly == "DISCONT" or ly.upper().startswith("UPD"):
            for a, b in ES._extract_segs(d.get("items") or []):
                mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
                if ES._in_legend_or_title(mx, my):
                    continue
                if ly == "DISCONT":
                    # Only include/bridge Old Avenue Rd & spur in NW block; leave SE DISCONT
                    # open so lots 18-3 (0.53 ac) and 19 (0.45 ac) are not fragmented.
                    if max(a[0], b[0]) < 1255.0 and max(a[1], b[1]) < 780.0:
                        draw(a, b)
                        discont_segs.append((a, b))
                    continue
                draw(a, b)

    for a, b in _bridge_discont(discont_segs):
        draw(a, b)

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
    tf = raw["transform"]  # locked transform vs M08 intersection (0.5 m median err)
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))["lots"]

    pg = pymupdf.open(C.pdf_path(SHEET))[0]
    faces = _extract_faces(pg, tf)
    geoms = [p for p, _ in faces]
    tree = STRtree(geoms)

    lot_labels, _ = ES._extract_labels(pg, MAP_NUM)
    all_labels = []
    for l in lot_labels:
        lc = l["lot_canon"]
        if lc == "18-3":
            continue  # target-circle leader arrow points into #24 below
        note = ""
        is_po = False
        if lc == "9A":
            lc = "9-A"
            note = "normalized 9A -> 9-A to match 2026 roll 13-9-A"
        elif lc == "5":
            is_po = True
            note = "house lot 5; hook arrow across discontinued spur joins backland north of lots 1-4"
        elif lc in ("4", "6-2", "7", "8", "9"):
            note = "closed along bridged DISCONT Old Avenue Rd / spur"
        elif lc == "18-1":
            note = "resolved multi-label with 18-3 (leader arrow points to strip #24)"
        all_labels.append({
            "owner_sheet": SHEET,
            "lot_canon": lc,
            "lot_raw": l["text"],
            "is_partial": is_po,
            "cx": l["cx"],
            "cy": l["cy"],
            "note": note,
        })

    all_labels.extend([
        {"owner_sheet": SHEET, "lot_canon": "18-3", "lot_raw": "18-3", "is_partial": False,
         "cx": 1642.68, "cy": 1039.10, "note": "green target-circle leader arrow from 18-3 label"},
        {"owner_sheet": SHEET, "lot_canon": "5", "lot_raw": "p/o 5", "is_partial": True,
         "cx": 950.0, "cy": 650.0, "note": "backland of lot 5 north of lots 1-4, west of spur; joined by green hook arrow"},
    ])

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
        raise RuntimeError(f"M13 unmatched labels: {unmatched}")

    # Trim any hairline raster-dilation overlap in increasing area order.
    order = sorted(range(len(faces)), key=lambda i: faces[i][1])
    accepted: list[tuple[int, Polygon]] = []
    acc_geoms: list[Polygon] = []
    for i in order:
        if not hits[i]:
            continue  # drop discontinued road / stream slivers
        g = G.clean_polygonal(faces[i][0])
        if g is None:
            continue
        if acc_geoms:
            u = unary_union([ag for ag in acc_geoms if ag.intersects(g)])
            if not u.is_empty:
                g = G.clean_polygonal(g.difference(u))
        if g is None or g.area <= 0:
            continue
        if hasattr(g, "geoms"):
            g = max(g.geoms, key=lambda p: p.area)
        accepted.append((i, g))
        acc_geoms.append(g)

    parcels = []
    for i, poly in accepted:
        lls = hits[i]
        if len(lls) > 1:
            raise RuntimeError(f"M13 multi-label face #{i}: {lls}")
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

    dropped = [(i, round(faces[i][1], 3), [round(faces[i][0].representative_point().x, 1), round(faces[i][0].representative_point().y, 1)])
               for i in range(len(faces)) if not hits[i]]
    print(f"M13 dropped unlabeled faces ({len(dropped)}): {dropped}")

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

    ac_by_lot: dict[str, float] = {}
    for p in parcels:
        ac_by_lot[p["lot_canon"]] = ac_by_lot.get(p["lot_canon"], 0.0) + p["calc_acres_utm"]
    own_lots = set(ac_by_lot.keys())
    matched = own_lots & set(exp.keys())
    missing = sorted(set(exp.keys()) - own_lots)
    extra = sorted(own_lots - set(exp.keys()))
    print(f"M13 parcels={len(parcels)} own_roll={len(matched)}/{len(exp)} invalid={invalid} overlaps>1m2={ov_count} (max={max_ov:.2f} m2)")
    print(f"  missing_roll={missing} extra_own={extra}")
    for lc in sorted(matched):
        tac = sum(r.get("taxacres") or 0 for r in exp[lc])
        ac = ac_by_lot[lc]
        r = ac / tac if tac > 0 else None
        if r is not None and (r > 1.5 or r < 0.67):
            print(f"  OUTLIER {lc}: calc={ac:.3f} tac={tac:.3f} ratio={r:.2f}")
    for lc in ("4", "5", "6-1", "6-2", "7", "8", "9", "9-A", "14", "18-1", "18-3"):
        if lc in ac_by_lot and lc in exp:
            tac = sum(r.get("taxacres") or 0 for r in exp[lc])
            print(f"  CHECK {lc:5s}: calc={ac_by_lot[lc]:7.3f} tac={tac:7.3f} ratio={ac_by_lot[lc]/tac:.2f}")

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

    rsc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(rsc, rsc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for p in parcels:
        pts = np.array([[x * rsc, y * rsc] for x, y in p["rings"][0]], dtype=np.int32)
        col = (235, 190, 90) if p["is_partial"] else ((110, 210, 110) if p["lot_canon"] in exp else (90, 220, 255))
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
        tag = f"{p['lot_canon']} ({p['calc_acres_utm']:.2f})"
        cv2.putText(blended, tag, (cx - 20, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 170), 1, cv2.LINE_AA)
    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    cv2.imwrite(out_png, blended)
    print(f"Wrote {out_json} and {out_png}")
    return out


if __name__ == "__main__":
    build()
