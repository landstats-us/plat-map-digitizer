"""Vectorize rectified Montville, ME 1"=200' scanned tax-map sheets into raw parcel polygons.

Because Austin Engineering Co. maps are crisp black ink on pure white scans:
  1. Threshold dark ink (< 195), paint neatline border black (closes edge lots).
  2. Gently close 1-2 px scan hairlines (no dilation of roads or text).
  3. Find connected white regions (`cv2.findContours` RETR_CCOMP) >= min_area_px.
     Small text-loop holes inside a parcel (< 1,500 px^2) are filled cleanly so
     printed lot numbers / dimensions do not punch holes in parcels.
  4. Simplify with Douglas-Peucker (eps = 1.2 px ~ 0.7 m) and compute UTM acres
     from data/montville/work/mosaic_transform.json.
  5. Save data/montville/work/<S>.raw_polys.json and qa/montville/<S>_raw_polys.png
     (with clear polygon ID numbers + UTM acres stamped over the original scan).
"""
from __future__ import annotations
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from shapely.geometry import Polygon
import config as C
import geo_utils as G

INK_THRESH = 222
MIN_FACE_PX = 250          # ~0.02 ac (captures tiny triangular corner lots)
MAX_HOLE_FILL_PX = 1800    # swallows digit/letter loops (0, 4, 6, 8, 9, O, etc.)
SIMPLIFY_EPS_PX = 1.2


def _poly_utm_acres(ring: list, holes: list, sheet: str, tf: dict) -> float:
    ext = [G.rect_px_to_utm(sheet, x, y, tf) for x, y in ring]
    hs = [[G.rect_px_to_utm(sheet, x, y, tf) for x, y in h] for h in holes]
    return abs(Polygon(ext, hs).area) / 4046.8564224


def vectorize_sheet(sheet: str, tf: dict | None = None) -> dict:
    if tf is None:
        tf = G.load_mosaic_transform()
    im = cv2.imread(C.rect_path(sheet), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(C.rect_path(sheet))
    H, W = im.shape

    # 1. Binary ink mask (1 = ink, 0 = white)
    ink = (im < INK_THRESH).astype(np.uint8)
    # Paint outer neatline black so parcels meeting the edge close cleanly
    ink[:4, :] = 1
    ink[-4:, :] = 1
    ink[:, :4] = 1
    ink[:, -4:] = 1

    # 2. Seal faint 1-4 px scan breaks (elliptical close, iter=2) without bridging ~25-px roads
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink_closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k_close, iterations=2)

    # White space mask
    white = (1 - ink_closed).astype(np.uint8) * 255
    # Remove tiny noise specks (< 20 px)
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats((white > 0).astype(np.uint8))
    clean_white = np.zeros_like(white)
    for i in range(1, n_cc):
        if stats[i, cv2.CC_STAT_AREA] >= MIN_FACE_PX:
            clean_white[cc == i] = 255

    # Distance transform for road-ribbon detection (max inscribed half-width in px)
    dist = cv2.distanceTransform(clean_white, cv2.DIST_L2, 3)

    # 3. Extract contours with hierarchy (RETR_CCOMP: top-level white components + holes)
    contours, hier = cv2.findContours(clean_white, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    polys = []
    if hier is not None:
        hier = hier[0]
        for idx, cnt in enumerate(contours):
            if hier[idx][3] != -1:
                continue  # skip holes; handled under parent
            area_px = cv2.contourArea(cnt)
            if area_px < MIN_FACE_PX:
                continue
            approx = cv2.approxPolyDP(cnt, SIMPLIFY_EPS_PX, True)
            if len(approx) < 3:
                continue
            ring = [[round(float(p[0][0]), 1), round(float(p[0][1]), 1)] for p in approx]
            ring.append(ring[0])
            holes = []
            ch = hier[idx][2]
            while ch != -1:
                ha = cv2.contourArea(contours[ch])
                if ha >= MAX_HOLE_FILL_PX:
                    h_app = cv2.approxPolyDP(contours[ch], SIMPLIFY_EPS_PX, True)
                    if len(h_app) >= 3:
                        hr = [[round(float(p[0][0]), 1), round(float(p[0][1]), 1)] for p in h_app]
                        hr.append(hr[0])
                        holes.append(hr)
                ch = hier[ch][0]

            poly = Polygon(ring, holes)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty or poly.geom_type != "Polygon":
                continue
            # Bounding box & road-ribbon flags
            x, y, bw, bh = cv2.boundingRect(cnt)
            mask_roi = np.zeros((bh, bw), dtype=np.uint8)
            cv2.drawContours(mask_roi, [cnt - np.array([[[x, y]]])], -1, 1, -1)
            max_hw = float(dist[y:y + bh, x:x + bw][mask_roi > 0].max()) if mask_roi.any() else 0.0
            perim = max(1.0, cv2.arcLength(cnt, True))
            compact = 4.0 * np.pi * area_px / (perim * perim)
            # Check if touches neatline frame
            touches_edge = int(x <= 6) + int(y <= 6) + int(x + bw >= W - 6) + int(y + bh >= H - 6)
            likely_road = bool(max_hw < 19.0 and compact < 0.14)
            ac_utm = _poly_utm_acres(ring, holes, sheet, tf)
            rp = poly.representative_point()
            polys.append({
                "id": len(polys),
                "area_px": round(float(area_px), 1),
                "calc_acres_utm": round(ac_utm, 3),
                "max_hw_px": round(max_hw, 1),
                "compact": round(compact, 3),
                "touches_edges": touches_edge,
                "likely_road": likely_road,
                "rep_pt": [round(rp.x, 1), round(rp.y, 1)],
                "bbox": [int(x), int(y), int(x + bw), int(y + bh)],
                "rings": [ring] + holes,
            })

    # Sort descending by area so outer huge white background faces are easy to spot (id=0 etc.)
    polys.sort(key=lambda p: -p["area_px"])
    for new_id, p in enumerate(polys):
        p["id"] = new_id

    # Save QA image (half-scale 1800x1200 — crystal clear & tiny for read_file!)
    sc = 0.5
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    palette = [
        (170, 225, 170), (225, 200, 165), (195, 185, 230), (165, 220, 230),
        (230, 220, 165), (220, 180, 220), (175, 230, 200), (225, 185, 185),
    ]
    for p in polys:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["area_px"] > 0.25 * H * W:
            continue  # don't tint huge blank outside-town sky
        col = (200, 200, 255) if p["likely_road"] else palette[p["id"] % len(palette)]
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(vis, [pts], True, (180, 60, 0) if not p["likely_road"] else (0, 0, 200), 1)
    blended = cv2.addWeighted(overlay, 0.30, vis, 0.70, 0)
    for p in polys:
        if p["area_px"] > 0.25 * H * W:
            continue
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        tag = f"#{p['id']} ({p['calc_acres_utm']:.1f})"
        cv2.putText(blended, tag, (max(2, cx - 28), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(2, cx - 28), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(C.QA_DIR, f"{sheet}_raw_polys.png"), blended)

    exp_path = os.path.join(C.WORK_DIR, f"{sheet}.expected_roll.json")
    exp = json.load(open(exp_path)) if os.path.exists(exp_path) else {"expected_account_count": 0, "expected_lot_count": 0}
    out = {
        "sheet": sheet,
        "map_num": C.SHEETS[sheet]["map_num"],
        "map_code": C.SHEETS[sheet]["map_code"],
        "rect_w": W,
        "rect_h": H,
        "expected_roll_lots": exp["expected_lot_count"],
        "expected_roll_accts": exp["expected_account_count"],
        "counts": {
            "total": len(polys),
            "non_road": sum(1 for p in polys if not p["likely_road"] and p["area_px"] <= 0.25 * H * W),
            "likely_road": sum(1 for p in polys if p["likely_road"]),
        },
        "polys": polys,
    }
    with open(os.path.join(C.WORK_DIR, f"{sheet}.raw_polys.json"), "w") as f:
        json.dump(out, f)
    return out["counts"] | {"sheet": sheet, "exp_accts": exp["expected_account_count"]}


def main():
    C.ensure_dirs()
    tf = G.load_mosaic_transform()
    targets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_SHEETS
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(vectorize_sheet, targets, [tf] * len(targets)))
    for r in res:
        print(f"sheet {r['sheet']}: total={r['total']:3d} non_road={r['non_road']:3d} road={r['likely_road']:2d} exp_roll={r['exp_accts']:2d}")


if __name__ == "__main__":
    main()
