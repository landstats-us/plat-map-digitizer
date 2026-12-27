"""Reusable helpers for sealing tiny scan gaps, inspecting OCR matches, and writing verified sheet JSONs."""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union
import config as C
import geo_utils as G
from parse_tax_roll import normalize_lot_id

RECT_DIR = os.path.join(C.WORK_DIR, "rectified")
QA_VER_DIR = os.path.join(C.QA_DIR, "verified")


def extract_with_seals(
    sheet: str,
    seals: list[tuple[int, int, int, int]] | None = None,
    seal_thickness: int = 4,
    close_ksize: int = 3,
    close_iters: int = 2,
    min_face_px: int = 120,
    max_hole_fill_px: int = 2200,
    simplify_eps: float = 1.0,
    erase_boxes: list[tuple[int, int, int, int]] | None = None,
    erase_polys: list[list[tuple[int, int]]] | None = None,
    save_qa: bool = True,
) -> list[dict]:
    """Re-extract white-basin polygons from rectified mapXX.png after applying optional black seal lines."""
    tfs = json.load(open(C.TRANSFORMS_JSON))
    tf = tfs[sheet]
    im = cv2.imread(os.path.join(RECT_DIR, f"map{sheet}.png"), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    work = im.copy()
    if erase_boxes:
        for x0, y0, x1, y1 in erase_boxes:
            work[y0:y1, x0:x1] = 255
    if erase_polys:
        for pts in erase_polys:
            cv2.fillPoly(work, [np.array(pts, dtype=np.int32)], 255)
    if seals:
        for x0, y0, x1, y1 in seals:
            cv2.line(work, (int(x0), int(y0)), (int(x1), int(y1)), 0, seal_thickness)

    ink = (work < 195).astype(np.uint8)
    ink[:4, :] = 1
    ink[-4:, :] = 1
    ink[:, :4] = 1
    ink[:, -4:] = 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    ink_c = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k, iterations=close_iters)
    white = (1 - ink_c).astype(np.uint8) * 255

    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats((white > 0).astype(np.uint8))
    clean = np.zeros_like(white)
    for i in range(1, n_cc):
        if stats[i, cv2.CC_STAT_AREA] >= min_face_px:
            clean[cc == i] = 255

    contours, hier = cv2.findContours(clean, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    polys = []
    if hier is not None:
        hier = hier[0]
        for idx, cnt in enumerate(contours):
            if hier[idx][3] != -1:
                continue
            area_px = cv2.contourArea(cnt)
            if area_px < min_face_px:
                continue
            approx = cv2.approxPolyDP(cnt, simplify_eps, True)
            if len(approx) < 3:
                continue
            ring = [[round(float(p[0][0]), 1), round(float(p[0][1]), 1)] for p in approx]
            ring.append(ring[0])
            holes = []
            ch = hier[idx][2]
            while ch != -1:
                if cv2.contourArea(contours[ch]) >= max_hole_fill_px:
                    ha = cv2.approxPolyDP(contours[ch], simplify_eps, True)
                    if len(ha) >= 3:
                        hr = [[round(float(p[0][0]), 1), round(float(p[0][1]), 1)] for p in ha]
                        hr.append(hr[0])
                        holes.append(hr)
                ch = hier[ch][0]
            poly = Polygon(ring, holes)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty or poly.geom_type != "Polygon":
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            touches_edges = int(x <= 8) + int(y <= 8) + int(x + bw >= W - 8) + int(y + bh >= H - 8)
            ext_utm = G.apply_affine_2d(np.asarray(ring, dtype=float), tf["coef_x"], tf["coef_y"])
            h_utm = [G.apply_affine_2d(np.asarray(h, dtype=float), tf["coef_x"], tf["coef_y"]) for h in holes]
            ac_utm = abs(float(Polygon(ext_utm, h_utm).area)) / 4046.8564224
            rp = poly.representative_point()
            polys.append({
                "id": 0,
                "area_px": round(float(area_px), 1),
                "calc_acres_utm": round(ac_utm, 3),
                "touches_edges": touches_edges,
                "rep_pt": [round(rp.x, 1), round(rp.y, 1)],
                "bbox": [int(x), int(y), int(x + bw), int(y + bh)],
                "rings": [ring] + holes,
            })

    polys.sort(key=lambda p: -p["area_px"])
    for i, p in enumerate(polys):
        p["id"] = i

    if save_qa:
        os.makedirs(QA_VER_DIR, exist_ok=True)
        sc = 0.5
        vis = cv2.cvtColor(cv2.resize(work, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        ov = vis.copy()
        pal = [(170, 225, 170), (225, 200, 165), (195, 185, 230), (165, 220, 230), (230, 220, 165), (220, 180, 220)]
        for p in polys:
            if p["area_px"] > 0.25 * H * W or p["touches_edges"] >= 2:
                continue
            pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
            cv2.fillPoly(ov, [pts], pal[p["id"] % len(pal)])
            cv2.polylines(vis, [pts], True, (180, 60, 0), 1)
        out_img = cv2.addWeighted(ov, 0.30, vis, 0.70, 0)
        for p in polys:
            if p["area_px"] > 0.25 * H * W or p["touches_edges"] >= 2:
                continue
            cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
            tag = f"#{p['id']}({p['calc_acres_utm']:.1f})"
            cv2.putText(out_img, tag, (max(2, cx - 26), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(out_img, tag, (max(2, cx - 26), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(QA_VER_DIR, f"map{sheet}_sealed.png"), out_img)
    return polys


def save_verified_sheet(sheet: str, parcels: list[dict], check_expected: bool = True) -> dict:
    """Save data/lowell/work/<sheet>.fixed.json and render qa/lowell/verified/map<sheet>_verified.png.

    Each item in parcels: {lot, rings, map_acres?, map_override?, tf_key?, is_partial?, note?}
    """
    tfs = json.load(open(C.TRANSFORMS_JSON))
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.expected_roll.json")))
    exp_lots = exp["lots"]

    out_path = os.path.join(C.WORK_DIR, f"{sheet}.fixed.json")
    with open(out_path, "w") as f:
        json.dump({"sheet": sheet, "parcels": parcels}, f)

    im = cv2.imread(os.path.join(RECT_DIR, f"map{sheet}.png"), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    sc = 0.5
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    ov = vis.copy()

    assigned_lots = set()
    matched_lots = set()
    for i, rec in enumerate(parcels):
        lot = normalize_lot_id(str(rec["lot"]))
        assigned_lots.add(lot)
        in_roll = lot in exp_lots
        if in_roll:
            matched_lots.add(lot)
        tf = tfs[rec.get("tf_key", sheet)]
        ext_utm = G.apply_affine_2d(np.asarray(rec["rings"][0], dtype=float), tf["coef_x"], tf["coef_y"])
        hs_utm = [G.apply_affine_2d(np.asarray(h, dtype=float), tf["coef_x"], tf["coef_y"]) for h in rec["rings"][1:]]
        ca = abs(float(Polygon(ext_utm, hs_utm).area)) / 4046.8564224
        ta = exp_lots[lot][0]["taxacres"] if (in_roll and exp_lots[lot][0]["taxacres"] is not None) else None

        pts = np.array([[x * sc, y * sc] for x, y in rec["rings"][0]], dtype=np.int32)
        col = (140, 225, 140) if in_roll else (150, 200, 255)
        cv2.fillPoly(ov, [pts], col)
        cv2.polylines(vis, [pts], True, (0, 120, 0) if in_roll else (0, 100, 220), 1)
        poly_px = Polygon(rec["rings"][0])
        rp = poly_px.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        tag = f"{lot} {ca:.1f}/{ta:.1f}" if ta else f"{lot} ({ca:.1f})"
        cv2.putText(ov, tag, (max(2, cx - 28), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(ov, tag, (max(2, cx - 28), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 60, 0) if in_roll else (0, 60, 180), 1, cv2.LINE_AA)

    blended = cv2.addWeighted(ov, 0.38, vis, 0.62, 0)
    # Re-draw crisp labels on top
    for rec in parcels:
        lot = normalize_lot_id(str(rec["lot"]))
        in_roll = lot in exp_lots
        poly_px = Polygon(rec["rings"][0])
        rp = poly_px.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        cv2.putText(blended, lot, (max(2, cx - 12), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, lot, (max(2, cx - 12), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 70, 0) if in_roll else (0, 50, 200), 1, cv2.LINE_AA)

    missing = sorted(set(exp_lots.keys()) - assigned_lots)
    summary = f"map{sheet}: {len(parcels)} polys, {len(matched_lots)}/{len(exp_lots)} roll lots, missing={missing}"
    cv2.putText(blended, summary[:120], (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(blended, summary[:120], (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 150), 1, cv2.LINE_AA)
    os.makedirs(QA_VER_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(QA_VER_DIR, f"map{sheet}_verified.png"), blended)
    if check_expected:
        print(summary)
    return {"sheet": sheet, "polys": len(parcels), "matched": len(matched_lots), "expected": len(exp_lots), "missing": missing}
