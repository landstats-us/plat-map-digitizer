"""Verified extraction & sheet fixes for Exeter, ME Map 12 (Exeter_Map_12_2026.pdf).

Fixes applied relative to raw extract_sheet.py output:
1. Close short CAD gaps to split all 4 multi-label polygons:
   - #7  (6-1 / 14): extend horizontal PARCEL line (578.64,495.60)->(1055.04,502.56)
     to meet Downing Rd PARCEL line at ~(1060, 502.6).
   - #21 (10 / 14): extend UPDATE 2013 lot-10 corner lines onto PARCEL lines.
   - #35 (19 / 19A): extend UPDATE 2025 lot-19A lines onto Holts Mill Rd PARCEL line.
   - #37 (20 / 21): extend lot-21 PARCEL line onto Holts Mill Rd PARCEL line.
2. Close open sheet edges:
   - Lot 13: bridge north DISCONT edge of Peabody Rd (1530.96,1238.40)->(1677.12,1241.28).
   - Lot 14 south: bridge west MATCH line (542.64,1083.12)->(541.92,963.12) and up
     to (542.16,840.0) only as needed (note #31 east of stream stays labeled 12-14).
3. Merge land-hook-connected multi-part lots:
   - 10-1: merge #28 box (1.84 ac) with surrounding #27 (4.90 ac) per 3 hook arrows (~6.74 ac vs 9.0).
   - 14:   merge #7-south, #20, #21-rest, #14-south, and #31 (straddling match line
           with M11 p/o 12-14) all as owner_sheet=M12, lot_canon=14 (suppressing internal
           dividers between #7-south, #20, #21-rest, #14-south).
   - 26:   label #3 (31.12 ac, east of North Branch Kenduskeag Stream) as owner_sheet=M12,
           lot_canon=26, is_partial=True alongside #9 (25.59 ac) per land-hook arrow
           (sum ~56.71 ac vs 57.00 ac across accts 899 + 1043).
   - 19:   label #36 (1.63 ac, east of stream) as owner_sheet=M12, lot_canon=19,
           is_partial=True alongside main lot 19 per land-hook arrow.
4. Normalize 22A -> lot_canon="22-A" (lot_raw="22A") to match 2026 roll 12-22-A.
5. Drop all 8 double-bank TAXSTRM stream-channel slivers (#1, #2, #10, #12, #16, #18, #24, #29).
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

SHEET = "M12"
MAP_NUM = "12"
MAP_CODE = "012"
SC = ES.RASTER_SC


def _utm_area_ac(poly: Polygon, tf: dict) -> float:
    ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
    holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext, holes).area) / 4046.8564224


def _suppress_seg(ly: str, a: tuple[float, float], b: tuple[float, float]) -> bool:
    mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
    # Suppress internal TAXSTRM inside west lot 14 (east of #31's western bank) so wedges (32)/(40)
    # stay part of lot 14 instead of being split off.
    if ly == "TAXSTRM" and 525.0 <= mx <= 650.0 and 838.0 <= my <= 1095.0:
        return True
    if ly != "PARCEL":
        return False
    # Suppress the 3 internal box edges of 10-1 (#28) so it merges cleanly with #27 per 3 hook arrows.
    if 1172.0 <= mx <= 1227.0 and 746.0 <= my <= 784.0:
        # Left edge (1175.04,747.12)-(1173.84,782.40)
        if abs(a[0] - b[0]) < 3.0 and abs(mx - 1174.4) < 3.0:
            return True
        # Bottom edge (1173.84,782.40)-(1224.24,782.88)
        if abs(a[1] - b[1]) < 3.0 and abs(my - 782.6) < 3.0:
            return True
        # Right edge (1224.24,782.88)-(1225.68,748.32)
        if abs(a[0] - b[0]) < 3.0 and abs(mx - 1225.0) < 3.0:
            return True
    # Suppress internal lot-14 dividers (hook-arrow connected):
    # 1) (544.32,631.68) -> (1168.08,645.12) up to lot 10's west corner (x=1124.40) handled below
    # 2) (968.16,847.20) -> (968.64,640.80) between #20 and #21
    if abs(a[0] - 968.16) < 2.0 and abs(b[0] - 968.64) < 2.0 and 639.0 <= min(a[1], b[1]) and max(a[1], b[1]) <= 849.0:
        return True
    # 3) (454.32,838.56) -> (1129.68,850.08) split in _extract_faces (keep west of x=542.16 to seal #31!)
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
                # Split (544.32,631.68)->(1168.08,645.12): suppress ONLY 577.44..1124.40
                # so #7-south merges into #20/#21, while keeping the west lip (544.32..577.44)
                # and the north edge of lot 10 (1124.40..1168.08).
                if ly == "PARCEL" and abs(a[0] - 544.32) < 2.0 and abs(b[0] - 1168.08) < 2.0:
                    xw, xe = 577.44, 1124.40
                    tw = (xw - a[0]) / (b[0] - a[0])
                    te = (xe - a[0]) / (b[0] - a[0])
                    draw(a, (xw, a[1] + tw * (b[1] - a[1])))
                    draw((xe, a[1] + te * (b[1] - a[1])), b)
                    continue
                # Split (454.32,838.56)->(1129.68,850.08): keep x <= 542.16 to close top of #31,
                # suppress x > 542.16 so south-14 merges cleanly with #20/#21.
                if ly == "PARCEL" and min(a[0], b[0]) < 460.0 and max(a[0], b[0]) > 1125.0 and 836.0 <= min(a[1], b[1]) and max(a[1], b[1]) <= 852.0:
                    x_cut = 542.16
                    t = (x_cut - a[0]) / (b[0] - a[0])
                    yc = a[1] + t * (b[1] - a[1])
                    draw(a, (x_cut, yc))
                    continue
                draw(a, b)

    # Exact CAD bridge lines to close hairline gaps & open edges:
    # 1. Lot 6-1 / 14 divider: extend (578.64,495.60)->(1055.04,502.56) to Downing Rd PARCEL line
    draw((1054.0, 502.55), (1061.0, 502.66))
    # 2. Lot 10 (UPDATE 2013): ensure both ends meet PARCEL lines cleanly
    draw((1124.40, 644.16), (1124.40, 643.00))
    draw((1188.00, 680.40), (1192.00, 678.00))
    # 3. Lot 19A (UPDATE 2025): bridge Holts Mill Rd edge to PARCEL line (1687.44,965.76)->(1713.60,422.40)
    draw((1687.0, 949.5), (1691.76, 952.56))
    draw((1690.80, 1001.28), (1684.5, 994.5))
    # 4. Lot 21 (PARCEL inside #37): bridge bottom-right end to PARCEL line (1687.44,965.76)->(1713.60,422.40)
    draw((1684.32, 956.88), (1689.0, 958.5))
    draw((1686.00, 922.32), (1690.0, 924.5))
    # 5. Lot 13 south edge: bridge north DISCONT line of Peabody Rd
    draw((1530.96, 1238.40), (1677.12, 1241.28))
    # 6. Lot 14 south west edge: bridge west MATCH line to close south 14
    draw((542.64, 1083.12), (541.92, 963.12))
    # 7. Lot 14 south bottom edge: bridge 6 pt gap between PARCEL (1093.92,1244.40) and Peabody Rd ROW (1100.16,1240.32)
    draw((1093.92, 1244.40), (1102.56, 1244.40))
    draw((1100.16, 1240.32), (1102.56, 1247.28))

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

    lot_labels, _ = ES._extract_labels(pg, MAP_NUM)
    all_labels = []
    for l in lot_labels:
        lc = l["lot_canon"]
        note = ""
        is_po = False
        if lc == "22A":
            lc = "22-A"
            note = "normalized 22A -> 22-A to match 2026 roll 12-22-A"
        elif lc == "10-1":
            note = "merged #28 box + #27 surround per 3 land-hook arrows"
        elif lc == "26":
            is_po = True
            note = "west of North Branch Kenduskeag Stream; hook arrow joins east part (#3)"
        elif lc == "19":
            is_po = True
            note = "main lot 19 west of stream; split from 19A along UPDATE 2025 line"
        elif lc == "14":
            note = "merged 14 parts connected by land-hook arrows"
        elif lc in ("6-1", "10", "19A", "20", "21"):
            note = "split from multi-label polygon using exact CAD linework"
        elif lc == "13":
            note = "closed south edge along north DISCONT line of Peabody Rd"
        all_labels.append({
            "owner_sheet": SHEET,
            "lot_canon": lc,
            "lot_raw": l["text"],
            "is_partial": is_po,
            "cx": l["cx"],
            "cy": l["cy"],
            "note": note,
        })

    # Add hook-arrow-linked & match-line partial labels:
    all_labels.extend([
        {"owner_sheet": SHEET, "lot_canon": "26", "lot_raw": "p/o 26", "is_partial": True, "cx": 2173.45, "cy": 552.12,
         "note": "east of North Branch Kenduskeag Stream; land-hook arrow joins lot 26"},
        {"owner_sheet": SHEET, "lot_canon": "19", "lot_raw": "p/o 19", "is_partial": True, "cx": 2215.57, "cy": 902.62,
         "note": "east of stream; land-hook arrow joins lot 19"},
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
        raise RuntimeError(f"M12 unmatched labels: {unmatched}")

    # Deduplicate multiple '14' labels hitting the same merged 14 face.
    for i, lls in hits.items():
        if len(lls) > 1:
            keys = {(l["owner_sheet"], l["lot_canon"]) for l in lls}
            if len(keys) == 1:
                hits[i] = [lls[0]]
            else:
                raise RuntimeError(f"M12 multi-label face #{i} ({faces[i][1]:.3f} ac): {lls}")

    # Trim any hairline raster-dilation overlap in increasing area order.
    order = sorted(range(len(faces)), key=lambda i: faces[i][1])
    accepted: list[tuple[int, Polygon]] = []
    acc_geoms: list[Polygon] = []
    for i in order:
        if not hits[i]:
            continue  # drop stream channel slivers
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
        l = hits[i][0]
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
    print(f"M12 dropped unlabeled faces ({len(dropped)}): {dropped}")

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

    # Compute combined area per lot_canon for ratio check.
    ac_by_lot: dict[str, float] = {}
    for p in parcels:
        ac_by_lot[p["lot_canon"]] = ac_by_lot.get(p["lot_canon"], 0.0) + p["calc_acres_utm"]
    own_lots = set(ac_by_lot.keys())
    matched = own_lots & set(exp.keys())
    missing = sorted(set(exp.keys()) - own_lots)
    extra = sorted(own_lots - set(exp.keys()))
    print(f"M12 parcels={len(parcels)} own_roll={len(matched)}/{len(exp)} invalid={invalid} overlaps>1m2={ov_count} (max={max_ov:.2f} m2)")
    print(f"  missing_roll={missing} extra_own={extra}")
    for lc in sorted(matched):
        tac = sum(r.get("taxacres") or 0 for r in exp[lc])
        ac = ac_by_lot[lc]
        r = ac / tac if tac > 0 else None
        if r is not None and (r > 1.5 or r < 0.67):
            print(f"  OUTLIER {lc}: calc={ac:.3f} tac={tac:.3f} ratio={r:.2f}")
    for lc in ("6-1", "10", "10-1", "13", "14", "19", "19A", "20", "21", "22-A", "26"):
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
        tag = f"{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        cv2.putText(blended, tag, (cx - 20, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 170), 1, cv2.LINE_AA)
    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    cv2.imwrite(out_png, blended)
    print(f"Wrote {out_json} and {out_png}")
    return out


if __name__ == "__main__":
    build()
