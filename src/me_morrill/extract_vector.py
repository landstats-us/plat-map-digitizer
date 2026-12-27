"""Stage 2: directly extract pure vector parcel polygons and exact Arial-BoldMT
lot labels from Morrill's born-digital Esri ArcMap 10.7.1 GeoPDFs (mo1..mo11).

Zero rasterization, zero thresholding, zero OCR:
  * Sheet clip window = inner hole polygon of layer 'IndexMask'
  * Line network      = 'ParcelLines' + 'Town Boundary' + 'WaterPolys' + sheet mask edge
  * Water exclusion   = filled polygons of layer 'WaterPolys'
  * Lot labels        = 'Arial-BoldMT' spans with 12.0 <= size <= 14.5 (excluding LEGEND/GN)

Outputs:
  * data/morrill/work/mo<sheet>.polys.json   (UTM 19N GeoJSON-like polygon records)
  * data/morrill/work/mo<sheet>.labels.json  (exact vector label assignments)
  * data/morrill/work/sheet_masks.json       (exact IndexMask inner polygons in UTM)
  * qa/morrill/vectorize/mo<sheet>.poly.png  (when --dbg)
"""
from __future__ import annotations
import json
import os
import re
import sys
import cv2
import numpy as np
import pymupdf
import shapely
from shapely import STRtree
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, mapping
from shapely.ops import polygonize, unary_union
import config as C
import geo_utils as G
from parse_tax_roll import TAX_ROLL_JSON, canonical_map_lot, loose_lot_key, normalize_map_label

_ACRES_PER_M2 = 1.0 / 4046.8564224


def _drawing_paths_utm(d: dict, coeff: np.ndarray, close_re: bool = True) -> list[list[tuple[float, float]]]:
    paths: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []

    def add_pt(x: float, y: float):
        if not cur or np.hypot(x - cur[-1][0], y - cur[-1][1]) > 1e-4:
            cur.append((x, y))

    for item in d["items"]:
        op = item[0]
        if op == "l":
            p1, p2 = item[1], item[2]
            if cur and np.hypot(p1.x - cur[-1][0], p1.y - cur[-1][1]) > 0.15:
                if len(cur) >= 2:
                    paths.append(cur)
                cur = []
            add_pt(p1.x, p1.y)
            add_pt(p2.x, p2.y)
        elif op == "c":
            p0, p1, p2, p3 = item[1], item[2], item[3], item[4]
            if cur and np.hypot(p0.x - cur[-1][0], p0.y - cur[-1][1]) > 0.15:
                if len(cur) >= 2:
                    paths.append(cur)
                cur = []
            for t in np.linspace(0.0, 1.0, 9):
                mt = 1.0 - t
                x = mt ** 3 * p0.x + 3 * mt ** 2 * t * p1.x + 3 * mt * t ** 2 * p2.x + t ** 3 * p3.x
                y = mt ** 3 * p0.y + 3 * mt ** 2 * t * p1.y + 3 * mt * t ** 2 * p2.y + t ** 3 * p3.y
                add_pt(x, y)
        elif op == "qu":
            if len(cur) >= 2:
                paths.append(cur)
                cur = []
            q = item[1]
            paths.append([(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y), (q.ul.x, q.ul.y)])
        elif op == "re":
            if len(cur) >= 2:
                paths.append(cur)
                cur = []
            r = item[1]
            pts = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
            if close_re:
                pts.append((r.x0, r.y0))
            paths.append(pts)
    if len(cur) >= 2:
        paths.append(cur)

    out = []
    for p in paths:
        arr = np.column_stack([np.asarray(p, dtype=np.float64), np.ones(len(p))]) @ coeff
        out.append([(float(x), float(y)) for x, y in arr])
    return out


def _clean_poly(g):
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = g.buffer(0)
    mp = G.to_multipolygon(g)
    return mp


def _extract_sheet_mask(drawings: list[dict], coeff: np.ndarray) -> Polygon:
    im = [d for d in drawings if d.get("layer") == "IndexMask"]
    polys = []
    for d in im:
        for sp in _drawing_paths_utm(d, coeff):
            if len(sp) >= 4:
                g = Polygon(sp).buffer(0)
                if g.area > 1000.0:
                    polys.append(g)
    polys.sort(key=lambda g: -g.area)
    if len(polys) >= 2:
        # Inner hole of the white IndexMask overlay is the visible sheet window!
        return max(polys[1:], key=lambda g: g.area)
    if polys:
        return polys[0]
    raise RuntimeError("No IndexMask polygon found")


def _extract_water_polys(drawings: list[dict], coeff: np.ndarray, mask: Polygon):
    polys = []
    for d in drawings:
        if d.get("layer") != "WaterPolys":
            continue
        for sp in _drawing_paths_utm(d, coeff):
            if len(sp) >= 4:
                g = Polygon(sp).buffer(0)
                if g.area >= 200.0 and g.intersects(mask):
                    polys.append(g)
    return unary_union(polys) if polys else None


def _extract_lot_labels(pg, coeff: np.ndarray, mask: Polygon, sheet: str) -> list[dict]:
    labels = []
    # Keep slightly buffered mask so edge labels aren't lost
    mask_buf = mask.buffer(15.0)
    for b in pg.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        for l in b["lines"]:
            for s in l["spans"]:
                if "Bold" not in s["font"]:
                    continue
                sz = float(s["size"])
                if not (11.5 <= sz <= 14.5):
                    continue
                txt = s["text"].strip()
                if not txt or txt.upper() in ("LEGEND", "GN", "MAP", "NO.", "MORRILL"):
                    continue
                if txt.upper().startswith("P/O"):
                    continue
                # Must contain a digit to be a parcel lot label
                if not any(ch.isdigit() for ch in txt):
                    continue
                bb = s["bbox"]
                cx_pt = 0.5 * (bb[0] + bb[2])
                cy_pt = 0.5 * (bb[1] + bb[3])
                u = np.array([cx_pt, cy_pt, 1.0]) @ coeff
                pt = Point(float(u[0]), float(u[1]))
                if not mask_buf.contains(pt):
                    continue
                # Keep raw and normalized label
                norm = normalize_map_label(txt)
                labels.append({
                    "raw": txt,
                    "lot": norm,
                    "x": float(u[0]),
                    "y": float(u[1]),
                    "size": round(sz, 2),
                    "sheet": sheet,
                })
    return labels


def _looks_like_dashed_line(d: dict) -> bool:
    dashes = d.get("dashes")
    if not dashes:
        return False
    s = str(dashes).strip()
    return s != "[] 0" and s != "[]" and s != ""


def _build_lines(drawings: list[dict], coeff: np.ndarray, mask: Polygon, include_dashed: bool = True) -> list[LineString]:
    mask_buf = mask.buffer(25.0)
    lines: list[LineString] = []
    # 1. ParcelLines + Town Boundary + WaterPolys shoreline
    for d in drawings:
        layer = d.get("layer")
        if layer not in ("ParcelLines", "Town Boundary", "WaterPolys"):
            continue
        if layer == "ParcelLines" and not include_dashed and _looks_like_dashed_line(d):
            continue
        for sp in _drawing_paths_utm(d, coeff):
            if len(sp) < 2:
                continue
            ls = LineString(sp)
            if ls.length < 0.2:
                continue
            if not ls.intersects(mask_buf):
                continue
            lines.append(ls)
    # 2. Exact sheet mask boundary seals cut parcels along match lines & Map 11 inset!
    lines.append(LineString(mask.exterior.coords))
    return lines


def _snap_and_polygonize(lines: list[LineString], mask: Polygon, grid_m: float = 0.25) -> list[Polygon]:
    """Node vector line segments (with small precision snap to close CAD micro-gaps)
    and polygonize into disjoint faces clipped to the sheet mask."""
    clipped = []
    for ls in lines:
        c = ls.intersection(mask.buffer(2.0))
        if c.is_empty:
            continue
        if c.geom_type == "LineString" and c.length >= 0.2:
            clipped.append(c)
        elif hasattr(c, "geoms"):
            for g in c.geoms:
                if g.geom_type == "LineString" and g.length >= 0.2:
                    clipped.append(g)

    # First snap to precision grid (0.25 m closes sub-foot CAD drafting gaps)
    snapped = [shapely.set_precision(ls, grid_m) for ls in clipped]
    noded = unary_union(snapped)
    faces = list(polygonize(noded))
    out = []
    for f in faces:
        if f.area < 40.0:  # < ~0.01 ac
            continue
        fc = f.intersection(mask)
        mp = _clean_poly(fc)
        if mp is None:
            continue
        for p in mp.geoms:
            if p.area >= 40.0:
                out.append(p)
    return out


def _is_road_or_sliver(p: Polygon) -> bool:
    area = p.area
    perim = p.length
    compact = (4.0 * np.pi * area / (perim ** 2)) if perim > 0 else 0.0
    mrr = p.minimum_rotated_rectangle
    coords = list(mrr.exterior.coords)
    if len(coords) >= 4:
        e1 = np.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
        e2 = np.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
        short_s, long_s = min(e1, e2), max(e1, e2)
    else:
        short_s, long_s = 0.0, 0.0
    # Unlabeled road corridors & tiny narrow slivers
    if compact < 0.025:
        return True
    if area < 250.0 and short_s < 8.0:
        return True
    if short_s < 18.0 and (long_s / max(1e-6, short_s)) > 6.5 and compact < 0.22:
        return True
    return False


def _assign_labels(faces: list[Polygon], labels: list[dict], water_union) -> tuple[list[dict], list[dict]]:
    """Assign each vector lot label to its containing face; drop water & unlabeled roads."""
    # Filter water faces first (keep label assignment from dropping a tiny island if labeled)
    face_pts = {i: [] for i in range(len(faces))}
    unplaced = []
    tree = STRtree(faces)

    for lb in labels:
        pt = Point(lb["x"], lb["y"])
        hits = [int(i) for i in tree.query(pt) if faces[int(i)].covers(pt)]
        if hits:
            # Prefer smallest containing face
            hits.sort(key=lambda i: faces[i].area)
            face_pts[hits[0]].append(lb)
        else:
            unplaced.append(lb)

    # Check if an unplaced label is just outside a small face (< 25 m away, e.g. leader line!)
    still_unplaced = []
    for lb in unplaced:
        pt = Point(lb["x"], lb["y"])
        buf = pt.buffer(25.0)
        cand = [(int(i), faces[int(i)].distance(pt), faces[int(i)].area)
                for i in tree.query(buf) if not face_pts[int(i)]]
        # Only snap if clearly outside water and nearby
        cand = [c for c in cand if c[1] <= 22.0 and (water_union is None or faces[c[0]].intersection(water_union).area < 0.5 * faces[c[0]].area)]
        if cand:
            cand.sort(key=lambda c: (c[1], c[2]))
            face_pts[cand[0][0]].append({**lb, "snapped_m": round(cand[0][1], 1)})
        else:
            still_unplaced.append(lb)

    polys_out = []
    for i, f in enumerate(faces):
        lbs = face_pts[i]
        water_frac = (f.intersection(water_union).area / f.area) if (water_union is not None and f.area > 0) else 0.0
        if water_frac >= 0.60 and not lbs:
            continue
        if not lbs and _is_road_or_sliver(f):
            continue
        if not lbs and f.area < 400.0:  # unlabeled < 0.10 ac sliver
            continue
        chosen = None
        if len(lbs) == 1:
            chosen = lbs[0]
        elif len(lbs) > 1:
            # Keep all labels recorded; primary = first/closest to representative point
            rp = f.representative_point()
            lbs_sorted = sorted(lbs, key=lambda x: np.hypot(x["x"] - rp.x, x["y"] - rp.y))
            chosen = lbs_sorted[0]
        # Compute compactness
        compact = (4.0 * np.pi * f.area / (f.length ** 2)) if f.length > 0 else 0.0
        polys_out.append({
            "id": i,
            "geometry_utm": mapping(f),
            "area_m2": round(f.area, 2),
            "area_acres": round(f.area * _ACRES_PER_M2, 3),
            "compact": round(compact, 3),
            "water_frac": round(water_frac, 3),
            "lot": chosen["lot"] if chosen else None,
            "label_raw": chosen["raw"] if chosen else "",
            "all_labels": [x["raw"] for x in lbs],
            "snapped_m": chosen.get("snapped_m", 0.0) if chosen else None,
        })
    return polys_out, still_unplaced


def plot_qa(sheet: str, polys: list[dict], mask: Polygon, water_union, unplaced: list[dict]):
    minx, miny, maxx, maxy = mask.bounds
    pad = 80.0
    minx -= pad; miny -= pad; maxx += pad; maxy += pad
    W = 2000
    scale = W / (maxx - minx)
    H = int(round((maxy - miny) * scale))
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)

    def to_img(coords):
        arr = np.asarray(coords, dtype=np.float64)[:, :2]
        xs = (arr[:, 0] - minx) * scale
        ys = H - (arr[:, 1] - miny) * scale
        return np.column_stack([xs, ys]).astype(np.int32)

    if water_union is not None:
        ws = water_union.geoms if hasattr(water_union, "geoms") else [water_union]
        for w in ws:
            if w.geom_type == "Polygon":
                cv2.fillPoly(canvas, [to_img(list(w.exterior.coords))], (245, 225, 195))

    from shapely.geometry import shape
    rng = np.random.default_rng(100 + int(sheet))
    for p in polys:
        g = shape(p["geometry_utm"])
        if p["lot"]:
            col = [int(c) for c in rng.integers(120, 235, size=3)]
        else:
            col = (195, 195, 195)
        if len(p["all_labels"]) > 1:
            col = (120, 140, 255)  # highlight multi-label faces in reddish!
        cv2.fillPoly(canvas, [to_img(list(g.exterior.coords))], col)
        for hr in g.interiors:
            cv2.fillPoly(canvas, [to_img(list(hr.coords))], (255, 255, 255))
        cv2.polylines(canvas, [to_img(list(g.exterior.coords))], True, (35, 35, 35), 1)
        rp = g.representative_point()
        cx, cy = to_img([[rp.x, rp.y]])[0]
        lbl = p["lot"] or f"?{p['id']}"
        cv2.putText(canvas, lbl, (int(cx) - 12, int(cy) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (20, 20, 20), 1)

    for lb in unplaced:
        cx, cy = to_img([[lb["x"], lb["y"]]])[0]
        cv2.circle(canvas, (int(cx), int(cy)), 5, (0, 0, 220), -1)
        cv2.putText(canvas, lb["raw"], (int(cx) + 6, int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 200), 1)

    cv2.polylines(canvas, [to_img(list(mask.exterior.coords))], True, (0, 100, 0), 2)
    d = os.path.join(C.QA_DIR, "vectorize")
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f"mo{sheet}.poly.png")
    cv2.imwrite(out, canvas)
    return out


def extract_sheet(sheet: str, georef: dict, tax_keys_by_map: dict, dbg: bool = False) -> tuple[dict, Polygon]:
    pdf_path = C.raw_pdf_path(sheet)
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    coeff = np.array(georef[sheet]["pt_to_utm"], dtype=np.float64)
    drawings = pg.get_drawings()

    mask = _extract_sheet_mask(drawings, coeff)
    water_union = _extract_water_polys(drawings, coeff, mask)
    labels = _extract_lot_labels(pg, coeff, mask, sheet)
    lines = _build_lines(drawings, coeff, mask, include_dashed=True)
    faces = _snap_and_polygonize(lines, mask, grid_m=0.25)
    polys, unplaced = _assign_labels(faces, labels, water_union)

    expected = tax_keys_by_map.get(sheet, set())
    found = set(canonical_map_lot(sheet, p["lot"]) for p in polys if p["lot"])
    matched = found & expected
    multi_lbl = sum(1 for p in polys if len(p["all_labels"]) > 1)
    unlabeled = sum(1 for p in polys if not p["lot"])
    tot_ac = sum(p["area_acres"] for p in polys)
    mask_ac = mask.area * _ACRES_PER_M2

    out = {
        "sheet": sheet,
        "mask_acres": round(mask_ac, 2),
        "n_faces_raw": len(faces),
        "n_labels_pdf": len(labels),
        "n_polys": len(polys),
        "total_acres": round(tot_ac, 2),
        "n_expected_roll": len(expected),
        "n_matched_roll": len(matched),
        "n_multi_label": multi_lbl,
        "n_unlabeled": unlabeled,
        "n_unplaced_labels": len(unplaced),
        "missing_roll_keys": sorted(expected - found),
        "extra_map_keys": sorted(found - expected),
        "unplaced_labels": unplaced,
        "polys": polys,
    }
    with open(os.path.join(C.WORK_DIR, f"mo{sheet}.polys.json"), "w") as f:
        json.dump(out, f)

    if dbg:
        plot_qa(sheet, polys, mask, water_union, unplaced)

    print(
        f"mo{sheet:2s}: faces={len(faces):3d} -> polys={len(polys):3d} ({tot_ac:6.1f}/{mask_ac:6.1f} ac)  "
        f"labels={len(labels):3d}  roll={len(matched):3d}/{len(expected):3d}  "
        f"multi_lbl={multi_lbl:2d}  unlbl={unlabeled:2d}  unplaced={len(unplaced):2d}",
        flush=True,
    )
    return out, mask


def main():
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    tax_roll = json.load(open(TAX_ROLL_JSON))
    tax_keys_by_map: dict[str, set[str]] = {s: set() for s in C.ALL_SHEETS}
    for r in tax_roll["records"]:
        if r.get("map") and r.get("canonical_key"):
            tax_keys_by_map[r["map"]].add(r["canonical_key"])

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dbg = "--dbg" in sys.argv
    sheets = args or C.ALL_SHEETS

    masks_path = os.path.join(C.WORK_DIR, "sheet_masks.json")
    masks = json.load(open(masks_path)) if os.path.exists(masks_path) else {}

    tot_m, tot_e = 0, 0
    for s in sheets:
        out, mask = extract_sheet(s, georef, tax_keys_by_map, dbg=dbg)
        masks[s] = {"area_acres": out["mask_acres"], "geometry_utm": mapping(mask)}
        tot_m += out["n_matched_roll"]
        tot_e += out["n_expected_roll"]
    with open(masks_path, "w") as f:
        json.dump(masks, f)
    print(f"TOTAL FIRST PASS: {tot_m}/{tot_e} ({100*tot_m/max(1,tot_e):.1f}%) distinct tax-roll lots matched!")


if __name__ == "__main__":
    main()
