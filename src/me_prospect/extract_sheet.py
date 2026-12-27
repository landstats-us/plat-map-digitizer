"""Extract razor-sharp vector parcel polygons and born-digital embedded text labels
(parcel IDs + assessed acreages) from Prospect, ME ArcGIS Pro 3.6 GeoPDFs.

Layer & typography structure (consistent across Map1..Map12):
  * OCG layer 'Parcels' (rgb ~(0.0, 0.36, 0.9), w=1.25): exact parcel boundaries!
  * OCG layer 'Parcels (Outside)': adjacent map parcels (yellow tint) — EXCLUDED!
  * Embedded text spans inside 'Tax Map' viewport /BBox:
      - Parcel ID: ArialMT, rgb ~(0.9, 0.0, 0.0) (size ~14 pt; 'p/o X' = part of lot X)
      - Adjacent 'P/O M-L' (size ~12 pt): outside this map (EXCLUDED unless inside)
      - Assessed acreage: ArialMT, gray ~(0.41, 0.41, 0.41), e.g. '6.25 AC'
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

ACRE_RE = re.compile(r"^\s*([\d,]+\.?\d*)\s*AC(?:\s*\(\?\))?\s*$", re.I)
LOT_ID_RE = re.compile(r"^(?:p/?o\s+)?(\d{1,3}(?:-\d{1,3})*[A-Z]?)$", re.I)
PO_OTHER_MAP_RE = re.compile(r"^P/O\s+(\d{1,2})-(\d)", re.I)


def _norm_lot(s: str) -> str:
    parts = []
    for p in s.upper().strip().split("-"):
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        parts.append(f"{m.group(1)}{m.group(2)}" if m else p)
    return "-".join(parts)


def _extract_items_as_segs(items, clip_rect: pymupdf.Rect | None = None):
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
                out.append((c[k], c[(k + 1) % 4]))
    return out


def _extract_embedded_labels(page: pymupdf.Page, vp_rect_ydown: tuple[float, float, float, float]):
    vx0, vy0, vx1, vy1 = vp_rect_ydown
    lot_labels = []
    acre_labels = []
    po_other_labels = []

    for blk in page.get_text("dict")["blocks"]:
        for ln in blk.get("lines", []):
            for sp in ln.get("spans", []):
                txt = sp["text"].strip()
                if not txt:
                    continue
                bb = sp["bbox"]
                cx, cy = (bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0
                if not (vx0 <= cx <= vx1 and vy0 <= cy <= vy1):
                    continue
                c_int = sp["color"]
                r, g, b = ((c_int >> 16) & 255) / 255.0, ((c_int >> 8) & 255) / 255.0, (c_int & 255) / 255.0
                sz = sp["size"]
                # Red parcel IDs (in-map) vs P/O other-map labels
                if r > 0.7 and g < 0.25 and b < 0.25:
                    if PO_OTHER_MAP_RE.match(txt):
                        po_other_labels.append({"text": txt, "cx": round(cx, 2), "cy": round(cy, 2), "size": round(sz, 1)})
                    else:
                        is_po = bool(re.match(r"^p/?o\s+", txt, re.I))
                        m = LOT_ID_RE.match(txt)
                        if m:
                            lot_labels.append({
                                "text": txt,
                                "lot_canon": _norm_lot(m.group(1)),
                                "is_po": is_po,
                                "cx": round(cx, 2),
                                "cy": round(cy, 2),
                                "size": round(sz, 1),
                            })
                # Gray assessed acreages
                elif abs(r - g) < 0.1 and abs(g - b) < 0.1 and 0.2 <= r <= 0.65:
                    ma = ACRE_RE.match(txt)
                    if ma:
                        acre_labels.append({
                            "text": txt,
                            "acres": float(ma.group(1).replace(",", "")),
                            "cx": round(cx, 2),
                            "cy": round(cy, 2),
                        })
    return lot_labels, acre_labels, po_other_labels


def extract_sheet(sheet: str):
    C.ensure_dirs()
    tf = G.read_geopdf_transform(C.pdf_path(sheet))
    bx0, by0, bx1, by1 = tf["bbox_yup"]
    ph = tf["page_size_pt"][1]
    vp_ydown = (bx0, ph - by1, bx1, ph - by0)
    vp_poly = box(*vp_ydown)

    doc = pymupdf.open(C.pdf_path(sheet))
    pg = doc[0]

    # Collect ONLY 'Parcels' layer strokes (and also check if any 'Water (Parcels)' is a pond/parcel)
    parcel_lines = []
    for d in pg.get_drawings():
        layer = d.get("layer") or ""
        if layer != "Parcels":
            continue
        segs = _extract_items_as_segs(d.get("items") or [])
        for a, b in segs:
            parcel_lines.append(LineString([a, b]))

    # Note: clip to viewport boundary so open-edge lots touching the neatline close cleanly!
    clipped_lines = []
    for ls in parcel_lines:
        inter = ls.intersection(vp_poly.buffer(1.0))
        if inter.is_empty:
            continue
        for g in (inter.geoms if hasattr(inter, "geoms") else [inter]):
            if isinstance(g, LineString) and g.length > 0.02:
                clipped_lines.append(g)
    # Include the neatline box itself so edge parcels close cleanly
    clipped_lines.append(vp_poly.exterior)

    noded = unary_union(clipped_lines)
    faces = list(polygonize(noded))

    lot_labels, acre_labels, po_other_labels = _extract_embedded_labels(pg, vp_ydown)

    # Filter faces: keep faces containing a lot label (or reasonable parcel size without a P/O other-map label)
    # Build polygon list
    raw_polys = []
    for poly in faces:
        if poly.is_empty or poly.area < 40.0:
            continue
        # Convert to UTM to measure real area in acres
        ext_utm = [G.pdf_pt_to_utm(x, y, tf) for x, y in poly.exterior.coords]
        holes_utm = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h.coords] for h in poly.interiors]
        pu = Polygon(ext_utm, holes_utm)
        ac = abs(pu.area) / 4046.8564224
        if ac < 0.02:
            continue
        raw_polys.append((poly, ac))

    # Match labels strictly inside polygons (smallest containing polygon wins)
    geom_list = [p for p, _ in raw_polys]
    tree = STRtree(geom_list)

    lot_hits = {i: [] for i in range(len(raw_polys))}
    for lbl in lot_labels:
        pt = Point(lbl["cx"], lbl["cy"])
        cands = [int(i) for i in tree.query(pt) if geom_list[int(i)].contains(pt)]
        if cands:
            best = min(cands, key=lambda i: geom_list[i].area)
            lot_hits[best].append(lbl)

    acre_hits = {i: [] for i in range(len(raw_polys))}
    for lbl in acre_labels:
        pt = Point(lbl["cx"], lbl["cy"])
        cands = [int(i) for i in tree.query(pt) if geom_list[int(i)].contains(pt)]
        if cands:
            best = min(cands, key=lambda i: geom_list[i].area)
            acre_hits[best].append(lbl)

    other_hits = {i: [] for i in range(len(raw_polys))}
    for lbl in po_other_labels:
        pt = Point(lbl["cx"], lbl["cy"])
        cands = [int(i) for i in tree.query(pt) if geom_list[int(i)].contains(pt)]
        if cands:
            best = min(cands, key=lambda i: geom_list[i].area)
            other_hits[best].append(lbl)

    exp = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.expected_roll.json")))
    exp_lots = set(exp["lots"].keys())

    parcels = []
    dropped_outside = 0
    for i, (poly, ac) in enumerate(raw_polys):
        lls = lot_hits[i]
        als = acre_hits[i]
        ols = other_hits[i]
        # Skip pure outside-map faces (P/O other map, no in-map lot label)
        if not lls and ols:
            dropped_outside += 1
            continue
        # Skip blank road/river/margin faces > 50 ac with no label
        if not lls and ac > 25.0:
            dropped_outside += 1
            continue
        # Skip tiny unlabeled slivers
        if not lls and not als:
            dropped_outside += 1
            continue
        rp = poly.representative_point()
        lot_canon = lls[0]["lot_canon"] if lls else None
        lot_raw = lls[0]["text"] if lls else None
        is_po = bool(lls[0]["is_po"]) if lls else False
        # Flag multi-label polygons so the per-map subagent catches any unsplit divider!
        multi_labels = [l["text"] for l in lls] if len(lls) > 1 else None
        map_acres = als[0]["acres"] if als else None
        parcels.append({
            "id": len(parcels),
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "multi_labels": multi_labels,
            "map_acres": map_acres,
            "calc_acres_utm": round(ac, 4),
            "is_partial": is_po,
            "in_roll_2025": bool(lot_canon and lot_canon in exp_lots),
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
        elif p["in_roll_2025"]:
            col = (110, 210, 110)    # green = exact 2025 roll match!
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
            cv2.putText(blended, p["lot_canon"], (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 180), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(C.QA_DIR, f"{sheet}_raw_polys.png"), blended)

    matched_roll = len({p["lot_canon"] for p in parcels if p["in_roll_2025"]})
    multi_n = sum(1 for p in parcels if p["multi_labels"])
    out = {
        "sheet": sheet,
        "map_num": C.SHEETS[sheet]["map_num"],
        "map_code": C.SHEETS[sheet]["map_code"],
        "transform": tf,
        "vp_ydown": list(vp_ydown),
        "counts": {
            "raw_faces": len(faces),
            "polys": len(parcels),
            "labeled": sum(1 for p in parcels if p["lot_canon"]),
            "multi_label": multi_n,
            "in_roll_2025_uniq": matched_roll,
            "expected_roll_2025": len(exp_lots),
            "dropped_outside": dropped_outside,
            "embedded_lot_labels": len(lot_labels),
            "embedded_acre_labels": len(acre_labels),
        },
        "parcels": parcels,
    }
    with open(os.path.join(C.WORK_DIR, f"{sheet}.raw_polys.json"), "w") as f:
        json.dump(out, f)

    c = out["counts"]
    print(
        f"{sheet}: polys={c['polys']:3d} labeled={c['labeled']:3d} "
        f"roll25={c['in_roll_2025_uniq']:3d}/{c['expected_roll_2025']:3d} "
        f"multi={c['multi_label']:2d} (raw_lbls={c['embedded_lot_labels']:3d}, drop={c['dropped_outside']:2d})"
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
