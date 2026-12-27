"""Extract pure vector parcel polygons, adjacent-sheet masks, road lines, hooks, and
OCR-labeled parcel IDs from Etna, ME Perry Land Surveying AutoCAD PDFs (Map1..Map8).

Key PDF structure (consistent across all 8 sheets, 36"x24", rotation=270, 1"=400'):
  * Parcel boundaries:
      - teal (0.29,0.58,0.44) w=0.72 (M01..M06)
      - magenta (0.72,0.0,0.54) w=0.72 (M07)
      - blue (0.0,0.18,0.72) w=0.72 (M08)
      - black w=1.02 paths with bbox diagonal >= 25 pt (parcel lines on M02..M08 & overlaps)
  * Pure parcel IDs (ZERO road names, ZERO dims, ZERO wetlands!):
      - black w=1.02 short paths (bbox diagonal < 25 pt) -> rendered cleanly and OCR'd via RapidOCR
  * Road centerlines (for georeferencing):
      - gray (0.33,0.33,0.33) / (0.46,0.46,0.46) w=1.5
  * Adjacent-map overlap masks:
      - saturated non-gray filled polygons (olive, cyan, green, orange, peach, salmon, magenta)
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
from rapidocr_onnxruntime import RapidOCR
from shapely import STRtree
from shapely.geometry import LineString, Polygon, Point, box, mapping
from shapely.ops import nearest_points, polygonize, unary_union
from shapely import union_all
import config as C
import geo_utils as G

PARCEL_COLORS = {
    (0.29, 0.58, 0.44),  # teal (M01..M06)
    (0.72, 0.00, 0.54),  # magenta (M07)
    (0.00, 0.18, 0.72),  # blue (M08)
}

LOT_OCR_RE = re.compile(r"^(\d{1,3}(?:[-.]\d{1,3}[A-Z]?)*[A-Z]?)$", re.I)

_OCR = None


def _get_ocr():
    global _OCR
    if _OCR is None:
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
        os.environ.setdefault("MKL_NUM_THREADS", "2")
        _OCR = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    return _OCR


def _round_col(c):
    if not c or len(c) < 3:
        return None
    return tuple(round(float(x), 2) for x in c[:3])


def _is_saturated_mask(fill) -> bool:
    c = _round_col(fill)
    if c is None:
        return False
    return (max(c) - min(c)) >= 0.25


def _extract_segs_rot(items, rm: pymupdf.Matrix):
    out = []
    for it in items:
        k = it[0]
        if k == "l":
            a, b = it[1] * rm, it[2] * rm
            if math.hypot(b.x - a.x, b.y - a.y) > 0.02:
                out.append(((a.x, a.y), (b.x, b.y)))
        elif k == "c":
            pts = [it[1] * rm, it[2] * rm, it[3] * rm, it[4] * rm]
            prev = (pts[0].x, pts[0].y)
            for j in range(1, 9):
                t = j / 8.0
                u = 1.0 - t
                x = u**3 * pts[0].x + 3 * u**2 * t * pts[1].x + 3 * u * t**2 * pts[2].x + t**3 * pts[3].x
                y = u**3 * pts[0].y + 3 * u**2 * t * pts[1].y + 3 * u * t**2 * pts[2].y + t**3 * pts[3].y
                if math.hypot(x - prev[0], y - prev[1]) > 0.02:
                    out.append((prev, (x, y)))
                prev = (x, y)
        elif k == "re":
            r = it[1] * rm
            cs = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
            for j in range(4):
                out.append((cs[j], cs[(j + 1) % 4]))
        elif k == "qu":
            q = it[1]
            cs = [(p.x, p.y) for p in (q.ul * rm, q.ur * rm, q.lr * rm, q.ll * rm)]
            for j in range(4):
                out.append((cs[j], cs[(j + 1) % 4]))
    return out


def _norm_lot(s: str) -> str:
    s = s.upper().strip().replace(" ", "")
    s = s.replace("—", "-").replace("–", "-").replace("_", "-")
    parts = []
    for p in s.split("-"):
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        parts.append(f"{m.group(1)}{m.group(2)}" if m else p)
    return "-".join(parts)


def _snap_dangles(ls_list: list[LineString], max_gap: float = 2.0) -> list[LineString]:
    from collections import Counter
    deg = Counter()
    for l in ls_list:
        cs = list(l.coords)
        deg[(round(cs[0][0], 1), round(cs[0][1], 1))] += 1
        deg[(round(cs[-1][0], 1), round(cs[-1][1], 1))] += 1
    tree = STRtree(ls_list)
    bridges = []
    for i, l in enumerate(ls_list):
        cs = list(l.coords)
        for pt_xy in (cs[0], cs[-1]):
            if deg[(round(pt_xy[0], 1), round(pt_xy[1], 1))] != 1:
                continue
            p = Point(pt_xy)
            best_d, best_q = max_gap + 1.0, None
            for j in tree.query(p.buffer(max_gap)):
                j = int(j)
                if j == i:
                    continue
                d = ls_list[j].distance(p)
                if 0.001 < d < best_d:
                    best_d = d
                    best_q = nearest_points(p, ls_list[j])[1]
            if best_q is not None:
                bridges.append(LineString([p, best_q]))
    return ls_list + bridges


def _ocr_label_clusters(lbl_canvas: np.ndarray, sc: float, sheet: str) -> list[dict]:
    """Run full-page RapidOCR detection + recognition on the pure w=1.02 parcel-ID canvas."""
    ocr = _get_ocr()
    img_bgr = cv2.cvtColor(lbl_canvas, cv2.COLOR_GRAY2BGR)
    res, _ = ocr(img_bgr, use_det=True, use_cls=False, use_rec=True)
    labels = []
    for item in (res or []):
        if not item or len(item) < 3:
            continue
        box_pts, txt, score = item[0], str(item[1]).strip(), float(item[2])
        if not txt or score < 0.45:
            continue
        xs = [float(p[0]) / sc for p in box_pts]
        ys = [float(p[1]) / sc for p in box_pts]
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
        t_clean = txt.replace(" ", "").replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")
        t_clean = t_clean.replace("—", "-").replace("–", "-").strip(",;: ")
        if "P/O" in txt.upper() or "MAP" in txt.upper():
            labels.append({
                "text": txt,
                "lot_canon": None,
                "is_po_other": True,
                "score": round(score, 3),
                "cx": round(cx, 2),
                "cy": round(cy, 2),
                "bbox": [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)],
            })
            continue
        m = LOT_OCR_RE.match(t_clean)
        if m:
            labels.append({
                "text": txt,
                "lot_canon": _norm_lot(m.group(1)),
                "score": round(score, 3),
                "cx": round(cx, 2),
                "cy": round(cy, 2),
                "bbox": [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)],
            })
    return labels


def extract_sheet(sheet: str):
    C.ensure_dirs()
    pdf_p = C.pdf_path(sheet)
    doc = pymupdf.open(pdf_p)
    pg = doc[0]
    rm = pg.rotation_matrix
    fx0, fy0, fx1, fy1 = C.FRAME_RECT_PT
    frame_poly = box(fx0, fy0, fx1, fy1)

    parcel_lines = []
    road_lines = []
    mask_polys = []
    hooks = []

    sc = 1.0  # crisp 72 dpi (2592x1728) for fast full-page RapidOCR detection + rec
    W, H = int(math.ceil(pg.rect.width * sc)), int(math.ceil(pg.rect.height * sc))
    lbl_canvas = np.full((H, W), 255, dtype=np.uint8)
    mask_canvas = np.zeros((int(pg.rect.height), int(pg.rect.width)), dtype=np.uint8)

    for d in pg.get_drawings():
        r = d["rect"] * rm
        if r.x0 > fx1 or r.x1 < fx0 or r.y0 > fy1 or r.y1 < fy0:
            continue
        col = _round_col(d.get("color"))
        fill = _round_col(d.get("fill"))
        w = round(d.get("width") or 0, 2)
        items = d.get("items") or []
        segs = _extract_segs_rot(items, rm)
        if not segs:
            continue

        # 1. Adjacent-sheet colored overlay masks (exclude overlapping neighbor strips!)
        if fill is not None and _is_saturated_mask(fill):
            pts = np.array([[s[0][0], s[0][1]] for s in segs] + [[segs[-1][1][0], segs[-1][1][1]]], dtype=np.int32)
            if len(pts) >= 3:
                cv2.fillPoly(mask_canvas, [pts], 255)
            continue

        if fill is not None:
            continue

        diag = math.hypot(r.width, r.height)

        # 2. Pure colored parcel boundaries (M01..M08)
        if col in PARCEL_COLORS:
            for a, b in segs:
                parcel_lines.append(LineString([a, b]))
        # 3. Black w=1.02: parcel lines (diag >= 25) vs pure parcel-ID labels (ALL diag < 25!)
        elif col == (0.0, 0.0, 0.0) and w == 1.02:
            if diag >= 25.0:
                for a, b in segs:
                    parcel_lines.append(LineString([a, b]))
            else:
                # Always draw onto lbl_canvas so NO digit '1' is ever eaten!
                for a, b in segs:
                    cv2.line(lbl_canvas, (int(round(a[0] * sc)), int(round(a[1] * sc))),
                             (int(round(b[0] * sc)), int(round(b[1] * sc))), 0, 2)
                # Record Z-hook candidates separately (diagonal/bar stroke > glyph height)
                max_seg = max(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs)
                if diag >= 12.0 and len(segs) <= 3 and max_seg >= 10.5:
                    hooks.append({
                        "bbox": [round(r.x0, 1), round(r.y0, 1), round(r.x1, 1), round(r.y1, 1)],
                        "cx": round((r.x0 + r.x1) / 2.0, 2),
                        "cy": round((r.y0 + r.y1) / 2.0, 2),
                        "segs": [[[round(a[0], 2), round(a[1], 2)], [round(b[0], 2), round(b[1], 2)]] for a, b in segs],
                    })
        # 4. Road dashed lines (for georeferencing)
        elif col in ((0.33, 0.33, 0.33), (0.46, 0.46, 0.46)) and w >= 1.4:
            for a, b in segs:
                road_lines.append([round(a[0], 2), round(a[1], 2), round(b[0], 2), round(b[1], 2)])

    # Clip parcel lines to frame and polygonize
    clipped = []
    for ls in parcel_lines:
        inter = ls.intersection(frame_poly.buffer(1.0))
        if inter.is_empty:
            continue
        for g in (inter.geoms if hasattr(inter, "geoms") else [inter]):
            if isinstance(g, LineString) and g.length > 0.05:
                clipped.append(g)
    clipped.append(frame_poly.exterior)
    snapped_in = _snap_dangles(clipped, max_gap=4.0)
    noded = union_all(snapped_in, grid_size=0.05)
    faces = list(polygonize(noded))

    # Build adjacent-sheet mask union (raster check is ultra-robust against self-intersecting fills)
    lot_labels = _ocr_label_clusters(lbl_canvas, sc, sheet)
    in_map_labels = [l for l in lot_labels if not l.get("is_po_other") and l.get("lot_canon")]

    # Filter faces: drop those >= 60% covered by colored adjacent-map mask
    # (note: also keep track of ALL non-mask faces >= 0.02 ac)
    raw_polys = []
    dropped_mask = 0
    for poly in faces:
        if poly.is_empty or poly.area < 15.0:
            continue
        ac_nom = poly.area * (C.M_PER_PT ** 2) / 4046.8564224
        if ac_nom < 0.02 or ac_nom > 1200.0:
            continue
        # Sample mask_canvas inside polygon centroid & interior grid
        rp = poly.representative_point()
        rx, ry = min(max(int(round(rp.x)), 0), mask_canvas.shape[1] - 1), min(max(int(round(rp.y)), 0), mask_canvas.shape[0] - 1)
        if mask_canvas[ry, rx] > 0:
            dropped_mask += 1
            continue
        # Check mask fraction inside bbox using tiny rasterization for seam-touching faces
        b0, b1, b2, b3 = [int(round(v)) for v in poly.bounds]
        b0, b1 = max(0, b0), max(0, b1)
        b2, b3 = min(mask_canvas.shape[1], b2 + 1), min(mask_canvas.shape[0], b3 + 1)
        if b2 > b0 and b3 > b1:
            sub_m = np.zeros((b3 - b1, b2 - b0), dtype=np.uint8)
            pts = np.array([[x - b0, y - b1] for x, y in poly.exterior.coords], dtype=np.int32)
            cv2.fillPoly(sub_m, [pts], 255)
            tot = int(np.count_nonzero(sub_m))
            if tot > 0 and (np.count_nonzero(mask_canvas[b1:b3, b0:b2] & sub_m) / tot) >= 0.55:
                dropped_mask += 1
                continue
        raw_polys.append((poly, ac_nom))

    # Match OCR labels inside polygons (smallest containing polygon wins)
    geoms = [p for p, _ in raw_polys]
    tree = STRtree(geoms) if geoms else None
    hits_by_poly = {i: [] for i in range(len(raw_polys))}
    if tree is not None:
        for lbl in in_map_labels:
            pt = Point(lbl["cx"], lbl["cy"])
            cands = [int(i) for i in tree.query(pt) if geoms[int(i)].contains(pt)]
            if cands:
                best = min(cands, key=lambda i: geoms[i].area)
                hits_by_poly[best].append(lbl)

    exp = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.expected_roll.json")))
    exp_lots = set(exp["lots"].keys())

    parcels = []
    dropped_blank = 0
    for i, (poly, ac) in enumerate(raw_polys):
        lls = hits_by_poly[i]
        # Skip huge unlabelled outer-town margin faces
        if not lls and ac > 120.0:
            dropped_blank += 1
            continue
        rp = poly.representative_point()
        lot_canon = lls[0]["lot_canon"] if lls else None
        lot_raw = lls[0]["text"] if lls else None
        multi = [l["text"] for l in lls] if len(lls) > 1 else None
        # Skip tiny unlabelled road/margin slivers < 0.15 ac
        if not lls and ac < 0.15:
            dropped_blank += 1
            continue
        parcels.append({
            "id": len(parcels),
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "multi_labels": multi,
            "calc_acres_nom": round(ac, 4),
            "in_roll_2022": bool(lot_canon and lot_canon in exp_lots),
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "rings": [[[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]]
            + [[[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly.interiors],
        })

    # Save pure-label image (1x) + QA overlay + road/hook/mask intermediates
    cv2.imwrite(os.path.join(C.QA_DIR, f"{sheet}_labels_only.png"), lbl_canvas)

    qsc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(qsc, qsc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for p in parcels:
        pts = np.array([[x * qsc, y * qsc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["multi_labels"]:
            col = (0, 165, 255)      # orange = multi-label
        elif p["in_roll_2022"]:
            col = (110, 210, 110)    # green = exact 2022 roll match
        elif p["lot_canon"]:
            col = (90, 220, 255)     # yellow = OCR label not in roll
        else:
            col = (120, 120, 240)    # red = unlabeled face
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(img, [pts], True, (160, 60, 0), 1)
    blended = cv2.addWeighted(overlay, 0.28, img, 0.72, 0)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * qsc), int(p["rep_pt"][1] * qsc)
        if p["lot_canon"]:
            cv2.putText(blended, p["lot_canon"], (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 180), 1, cv2.LINE_AA)
    for hk in hooks:
        cv2.circle(blended, (int(hk["cx"] * qsc), int(hk["cy"] * qsc)), 5, (255, 0, 255), 1)
    cv2.imwrite(os.path.join(C.QA_DIR, f"{sheet}_raw_polys.png"), blended)

    matched_roll = len({p["lot_canon"] for p in parcels if p["in_roll_2022"]})
    out = {
        "sheet": sheet,
        "map_num": C.SHEETS[sheet]["map_num"],
        "map_code": C.SHEETS[sheet]["map_code"],
        "frame_pt": list(C.FRAME_RECT_PT),
        "counts": {
            "raw_faces": len(faces),
            "polys": len(parcels),
            "labeled": sum(1 for p in parcels if p["lot_canon"]),
            "multi_label": sum(1 for p in parcels if p["multi_labels"]),
            "in_roll_2022_uniq": matched_roll,
            "expected_roll_2022": len(exp_lots),
            "dropped_mask": dropped_mask,
            "dropped_blank": dropped_blank,
            "ocr_labels": len(in_map_labels),
            "hooks": len(hooks),
        },
        "hooks": hooks,
        "road_segs": road_lines,
        "parcels": parcels,
    }
    with open(os.path.join(C.WORK_DIR, f"{sheet}.raw_polys.json"), "w") as f:
        json.dump(out, f)

    c = out["counts"]
    print(
        f"{sheet}: polys={c['polys']:3d} labeled={c['labeled']:3d} "
        f"roll22={c['in_roll_2022_uniq']:3d}/{c['expected_roll_2022']:3d} "
        f"multi={c['multi_label']:2d} hooks={c['hooks']:2d} "
        f"(ocr={c['ocr_labels']:3d}, mask_drop={c['dropped_mask']:2d}, blank_drop={c['dropped_blank']:2d})",
        flush=True,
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
