"""Extract vector parcel polygons and embedded text labels from Stockton Springs, ME GeoPDFs.

Layer & typography structure (consistent across R1..R7 and U1..U9):
  * OCG layer 'Parcel_Poly': exact parcel boundaries (stroked black outlines, 'l' and 'qu' items).
  * OCG layer 'Parcel_Poly_Gray': gray-filled polygons (adjacent sheets, rights-of-way, exempt, or
    common/water parcels — saved separately in raw_polys.json so sheet agents can inspect them).
  * Embedded text spans inside main 'Layers' viewport /BBox:
      - Lot ID: Arial-BoldMT, 4.0 <= size <= 12.0 (excludes 1.4 pt inset text & 36 pt neighbor maps)
      - Acreage: Arial-ItalicMT, 3.0 <= size <= 12.0, e.g. '15.20 AC', '2.80AC', '.50 AC'
"""
from __future__ import annotations
import argparse
import json
import math
import os
import re
import cv2
import numpy as np
import pymupdf
from shapely import STRtree
from shapely.geometry import LineString, Polygon, Point, box
from shapely.ops import unary_union, polygonize
import config as C
import geo_utils as G

ACRE_RE = re.compile(r"^\s*([\d,]*\.?\d+)\s*AC(?:\s*\(\?\))?\s*$", re.I)
# Allow digits, optional dash segments, optional trailing letter(s), e.g. 1, 8A, 12-1, 12-1A, 15B-2
LOT_ID_RE = re.compile(r"^(?:p/?o\s+)?(\d{1,3}[A-Z]?(?:-\d{1,3}[A-Z]?)*)$", re.I)
# Also catch combined/prefixed labels like U34-1, R1-5, or "LOT 12"
LOT_WORD_RE = re.compile(r"^(?:LOT\s+)?(\d{1,3}[A-Z]?(?:-\d{1,3}[A-Z]?)*)$", re.I)
PO_OTHER_MAP_RE = re.compile(r"^(?:P/?O\s+)?[RU]\s*-?\s*\d", re.I)


def _norm_lot(s: str) -> str:
    parts = []
    for p in s.upper().strip().split("-"):
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        parts.append(f"{m.group(1)}{m.group(2)}" if m else p)
    return "-".join(parts)


def _extract_items_as_segs(items):
    out = []
    for it in items:
        kind = it[0]
        if kind == "l":
            a, b = it[1], it[2]
            if math.hypot(b.x - a.x, b.y - a.y) > 0.02:
                out.append(((a.x, a.y), (b.x, b.y)))
        elif kind == "c":
            pts = [it[1], it[2], it[3], it[4]]
            prev = (pts[0].x, pts[0].y)
            for k in range(1, 9):
                t = k / 8.0
                u = 1.0 - t
                x = u**3 * pts[0].x + 3 * u**2 * t * pts[1].x + 3 * u * t**2 * pts[2].x + t**3 * pts[3].x
                y = u**3 * pts[0].y + 3 * u**2 * t * pts[1].y + 3 * u * t**2 * pts[2].y + t**3 * pts[3].y
                if math.hypot(x - prev[0], y - prev[1]) > 0.02:
                    out.append((prev, (x, y)))
                prev = (x, y)
        elif kind == "re":
            r = it[1]
            c = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
            for k in range(4):
                out.append((c[k], c[(k + 1) % 4]))
        elif kind == "qu":
            q = it[1]
            c = [(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y)]
            for k in range(4):
                if math.hypot(c[(k + 1) % 4][0] - c[k][0], c[(k + 1) % 4][1] - c[k][1]) > 0.02:
                    out.append((c[k], c[(k + 1) % 4]))
    return out


def _extract_embedded_labels(page: pymupdf.Page, vp_ydown: tuple[float, float, float, float]):
    vx0, vy0, vx1, vy1 = vp_ydown
    lot_labels = []
    acre_labels = []
    other_bold = []

    for blk in page.get_text("dict")["blocks"]:
        for ln in blk.get("lines", []):
            # Also check full joined line text in case spans split a lot ID
            spans = [sp for sp in ln.get("spans", []) if sp["text"].strip()]
            for sp in spans:
                txt = sp["text"].strip()
                bb = sp["bbox"]
                cx, cy = (bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0
                if not (vx0 <= cx <= vx1 and vy0 <= cy <= vy1):
                    continue
                font = sp["font"]
                sz = sp["size"]
                if "Bold" in font and 4.0 <= sz <= 12.0:
                    if txt.lower() in ("legend", "scale", "feet", "north"):
                        continue
                    is_po = bool(re.match(r"^p/?o\s+", txt, re.I))
                    m = LOT_ID_RE.match(txt) or LOT_WORD_RE.match(txt)
                    if m:
                        lot_labels.append({
                            "text": txt,
                            "lot_canon": _norm_lot(m.group(1)),
                            "is_po": is_po,
                            "cx": round(cx, 2),
                            "cy": round(cy, 2),
                            "size": round(sz, 1),
                        })
                    else:
                        other_bold.append({
                            "text": txt,
                            "cx": round(cx, 2),
                            "cy": round(cy, 2),
                            "size": round(sz, 1),
                        })
                elif "Italic" in font and 3.0 <= sz <= 12.0:
                    ma = ACRE_RE.match(txt)
                    if ma:
                        try:
                            ac_val = float(ma.group(1).replace(",", ""))
                        except ValueError:
                            continue
                        acre_labels.append({
                            "text": txt,
                            "acres": ac_val,
                            "cx": round(cx, 2),
                            "cy": round(cy, 2),
                            "size": round(sz, 1),
                        })
    return lot_labels, acre_labels, other_bold


def _polygonize_layer(pg: pymupdf.Page, layer_name: str, vp_poly, tf: dict):
    lines = []
    for d in pg.get_drawings():
        if (d.get("layer") or "") != layer_name:
            continue
        for a, b in _extract_items_as_segs(d.get("items") or []):
            lines.append(LineString([a, b]))
    if not lines:
        return []
    clipped = []
    vp_buf = vp_poly.buffer(1.0)
    for ls in lines:
        inter = ls.intersection(vp_buf)
        if inter.is_empty:
            continue
        for g in (inter.geoms if hasattr(inter, "geoms") else [inter]):
            if isinstance(g, LineString) and g.length > 0.02:
                clipped.append(g)
    clipped.append(vp_poly.exterior)
    noded = unary_union(clipped)
    faces = list(polygonize(noded))
    out = []
    for poly in faces:
        if poly.is_empty or poly.area < 20.0:
            continue
        # Skip the huge background frame polygon (>80% of viewport)
        if poly.area > 0.80 * vp_poly.area:
            continue
        ext_utm = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
        holes_utm = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
        pu = Polygon(ext_utm, holes_utm)
        ac = abs(pu.area) / 4046.8564224
        if ac < 0.005:
            continue
        out.append((poly, ac))
    return out


def extract_sheet(sheet: str):
    C.ensure_dirs()
    tf = G.read_geopdf_transform(C.pdf_path(sheet))
    vp_ydown = tuple(tf["vp_ydown"])
    vp_poly = box(*vp_ydown)

    doc = pymupdf.open(C.pdf_path(sheet))
    pg = doc[0]

    raw_polys = _polygonize_layer(pg, "Parcel_Poly", vp_poly, tf)
    gray_polys = _polygonize_layer(pg, "Parcel_Poly_Gray", vp_poly, tf)
    lot_labels, acre_labels, other_bold = _extract_embedded_labels(pg, vp_ydown)

    # Match labels strictly inside Parcel_Poly polygons (smallest containing wins)
    geom_list = [p for p, _ in raw_polys]
    tree = STRtree(geom_list) if geom_list else None

    lot_hits = {i: [] for i in range(len(raw_polys))}
    unmatched_lots = []
    for lbl in lot_labels:
        pt = Point(lbl["cx"], lbl["cy"])
        cands = [int(i) for i in tree.query(pt) if geom_list[int(i)].contains(pt)] if tree else []
        if cands:
            best = min(cands, key=lambda i: geom_list[i].area)
            lot_hits[best].append(lbl)
        else:
            unmatched_lots.append(lbl)

    acre_hits = {i: [] for i in range(len(raw_polys))}
    for lbl in acre_labels:
        pt = Point(lbl["cx"], lbl["cy"])
        cands = [int(i) for i in tree.query(pt) if geom_list[int(i)].contains(pt)] if tree else []
        if cands:
            best = min(cands, key=lambda i: geom_list[i].area)
            acre_hits[best].append(lbl)

    exp = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.expected_roll.json")))
    exp_lots = set(exp["lots"].keys())

    parcels = []
    dropped_unlabeled_large = 0
    for i, (poly, ac) in enumerate(raw_polys):
        lls = lot_hits[i]
        als = acre_hits[i]
        # Skip huge unlabeled margin/water/road surround faces (>25 ac with no lot or acre label)
        if not lls and not als and ac > 25.0:
            dropped_unlabeled_large += 1
            continue
        rp = poly.representative_point()
        lot_canon = lls[0]["lot_canon"] if lls else None
        lot_raw = lls[0]["text"] if lls else None
        is_po = bool(lls[0]["is_po"]) if lls else False
        multi_labels = [l["text"] for l in lls] if len(lls) > 1 else None
        map_acres = als[0]["acres"] if als else None
        parcels.append({
            "id": len(parcels),
            "layer": "Parcel_Poly",
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "multi_labels": multi_labels,
            "map_acres": map_acres,
            "calc_acres_utm": round(ac, 4),
            "is_partial": is_po,
            "in_roll_2026": bool(lot_canon and lot_canon in exp_lots),
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "rings": [[[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]]
            + [[[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly.interiors],
        })

    # Record Parcel_Poly_Gray polygons with any labels falling inside them (for inspection)
    gray_out = []
    if gray_polys:
        gg = [p for p, _ in gray_polys]
        gtree = STRtree(gg)
        ghits = {i: [] for i in range(len(gray_polys))}
        for lbl in lot_labels:
            pt = Point(lbl["cx"], lbl["cy"])
            cands = [int(i) for i in gtree.query(pt) if gg[int(i)].contains(pt)]
            if cands:
                ghits[min(cands, key=lambda i: gg[i].area)].append(lbl)
        for i, (poly, ac) in enumerate(gray_polys):
            if ac > 500.0 and not ghits[i]:
                continue
            rp = poly.representative_point()
            gray_out.append({
                "id": i,
                "layer": "Parcel_Poly_Gray",
                "calc_acres_utm": round(ac, 4),
                "labels": [l["text"] for l in ghits[i]],
                "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
                "rings": [[[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]]
                + [[[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly.interiors],
            })

    # Render annotated QA PNG
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["multi_labels"]:
            col = (0, 165, 255)      # orange = multi-label (check!)
        elif p["in_roll_2026"]:
            col = (110, 210, 110)    # green = exact 2026 roll match!
        elif p["lot_canon"]:
            col = (90, 220, 255)     # yellow = labeled, not exact roll match
        else:
            col = (120, 120, 240)    # red = unlabeled
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(img, [pts], True, (160, 60, 0), 1)
    blended = cv2.addWeighted(overlay, 0.28, img, 0.72, 0)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        if p["lot_canon"]:
            cv2.putText(blended, p["lot_canon"], (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 180), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(C.QA_DIR, f"{sheet}_raw_polys.png"), blended)

    matched_roll = len({p["lot_canon"] for p in parcels if p["in_roll_2026"]})
    multi_n = sum(1 for p in parcels if p["multi_labels"])
    out = {
        "sheet": sheet,
        "map_num": C.SHEETS[sheet]["map_num"],
        "map_code": C.SHEETS[sheet]["map_code"],
        "kind": C.SHEETS[sheet]["kind"],
        "transform": tf,
        "vp_ydown": list(vp_ydown),
        "counts": {
            "raw_faces": len(raw_polys),
            "polys": len(parcels),
            "labeled": sum(1 for p in parcels if p["lot_canon"]),
            "unlabeled": sum(1 for p in parcels if not p["lot_canon"]),
            "multi_label": multi_n,
            "in_roll_2026_uniq": matched_roll,
            "expected_roll_2026": len(exp_lots),
            "expected_roll_2026_accts": exp["expected_account_count"],
            "dropped_unlabeled_large": dropped_unlabeled_large,
            "embedded_lot_labels": len(lot_labels),
            "unmatched_lot_labels": len(unmatched_lots),
            "embedded_acre_labels": len(acre_labels),
            "gray_polys": len(gray_out),
            "other_bold": len(other_bold),
        },
        "parcels": parcels,
        "gray_polys": gray_out,
        "unmatched_lot_labels": unmatched_lots,
        "all_lot_labels": lot_labels,
        "all_acre_labels": acre_labels,
        "other_bold": other_bold,
    }
    with open(os.path.join(C.WORK_DIR, f"{sheet}.raw_polys.json"), "w") as f:
        json.dump(out, f)

    c = out["counts"]
    print(
        f"{sheet:3s}: polys={c['polys']:3d} lbl={c['labeled']:3d} unlbl={c['unlabeled']:2d} "
        f"roll26={c['in_roll_2026_uniq']:3d}/{c['expected_roll_2026']:3d} "
        f"multi={c['multi_label']:2d} unm_lbl={c['unmatched_lot_labels']:2d} "
        f"gray={c['gray_polys']:3d} other_b={c['other_bold']:2d} resid={tf['fit_max_resid_m']:.3f}m"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sheets", nargs="*")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    targets = C.ALL_SHEETS if args.all else [s.upper() for s in args.sheets]
    for s in targets:
        extract_sheet(s)


if __name__ == "__main__":
    main()
