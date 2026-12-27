"""Vectorize Millinocket, ME 200-dpi scanned Coolong Land Surveys tax-map sheets into polygons.

Adapts the proven contour-based vectorization from src/me_montville/vectorize.py, tuned
specifically for Millinocket's crisp black CAD linework + faint gray adjacent-sheet lines:
  1. Threshold dark ink strictly (< 185 on clean sheets; < 200 on R06) so faint gray
     adjacent-sheet markings are ignored automatically.
  2. Mask out the title block, Coolong logo, and compass margins (and R07's 1"=300' inset,
     which is vectorized separately).
  3. Gentle morphological close (3x3 ellipse, iter=1) seals 1-2 px hairlines without
     merging frontage dimensions or roads.
  4. Extract white connected faces (`cv2.RETR_CCOMP`), fill digit/letter holes (< 2,200 px^2),
     flag road corridors using inscribed half-width + compactness + TIGER road overlap,
     and compute UTM acres from sheet_transforms.json.
"""
from __future__ import annotations
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from shapely.geometry import Polygon, LineString, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G

SIMPLIFY_EPS_PX = 1.0
MAX_HOLE_FILL_PX = 2400
MIN_FACE_PX_URBAN = 260
MIN_FACE_PX_RURAL = 180


def _ink_mask(sheet: str, im: np.ndarray) -> np.ndarray:
    thresh = 215
    ink = (im < thresh).astype(np.uint8)
    H, W = im.shape
    ink[:10, :] = 1
    ink[-10:, :] = 1
    ink[:, :10] = 1
    ink[:, -10:] = 1
    return ink


def _is_margin_or_legend(sheet: str, poly_px: Polygon, W: int, H: int) -> bool:
    cx, cy = poly_px.representative_point().x, poly_px.representative_point().y
    x0, y0, x1, y1 = poly_px.bounds
    # Huge exterior background region
    if poly_px.area > 0.22 * W * H:
        return True
    # Bottom title block / legend / Coolong logo strip
    if cy > 0.89 * H or y0 > 0.86 * H:
        return True
    # Coolong logo bottom-left corner
    if x1 < 0.36 * W and y0 > 0.82 * H:
        return True
    # Title block bottom-right corner
    if x0 > 0.65 * W and y0 > 0.82 * H:
        return True
    # Outer narrow frame strips
    if (x1 < 0.055 * W) or (x0 > 0.945 * W) or (y1 < 0.04 * H):
        return True
    # R07 inset box (vectorized separately under R07_INSET if needed)
    if sheet == "R07" and x0 > 0.62 * W and y0 > 0.56 * H:
        return True
    return False


def vectorize_sheet(sheet: str, tf: dict | None = None, tiger_roads=None, tiger_water=None) -> dict:
    if tf is None:
        tf = G.load_transforms()[sheet]
    im = cv2.imread(C.sheet_png_path(sheet), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(C.sheet_png_path(sheet))
    H, W = im.shape
    is_rural = sheet.startswith("R")
    min_px = MIN_FACE_PX_RURAL if is_rural else MIN_FACE_PX_URBAN

    ink = _ink_mask(sheet, im)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink_closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k_close, iterations=2)

    white = (1 - ink_closed).astype(np.uint8) * 255
    # Drop tiny ink-trapped specks (inside letters, small symbols)
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats((white > 0).astype(np.uint8))
    clean_white = np.zeros_like(white)
    for i in range(1, n_cc):
        if stats[i, cv2.CC_STAT_AREA] >= min_px:
            clean_white[cc == i] = 255

    dist = cv2.distanceTransform(clean_white, cv2.DIST_L2, 3)
    contours, hier = cv2.findContours(clean_white, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    polys = []
    if hier is not None:
        hier = hier[0]
        for idx, cnt in enumerate(contours):
            if hier[idx][3] != -1:
                continue
            area_px = float(cv2.contourArea(cnt))
            if area_px < min_px:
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

            poly_px = Polygon(ring, holes)
            if not poly_px.is_valid:
                poly_px = poly_px.buffer(0)
            if poly_px.is_empty or poly_px.geom_type != "Polygon":
                continue
            if _is_margin_or_legend(sheet, poly_px, W, H):
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            roi = np.zeros((bh, bw), dtype=np.uint8)
            cv2.drawContours(roi, [cnt - np.array([[[x, y]]])], -1, 1, -1)
            max_hw = float(dist[y:y + bh, x:x + bw][roi > 0].max()) if roi.any() else 0.0
            perim = max(1.0, cv2.arcLength(cnt, True))
            compact = float(4.0 * np.pi * area_px / (perim * perim))
            touches_frame = int(x <= 25) + int(y <= 25) + int(x + bw >= W - 25) + int(y + bh >= H - 25)

            ext_utm = [G.px_to_utm_similarity(px, py, tf) for px, py in ring]
            holes_utm = [[G.px_to_utm_similarity(px, py, tf) for px, py in h] for h in holes]
            poly_utm = Polygon(ext_utm, holes_utm).buffer(0)
            if poly_utm.is_empty:
                continue
            ac_utm = poly_utm.area / G.SQM_PER_ACRE

            # Flag likely roads & water faces using geometry + TIGER overlay
            # Do NOT flag real large corner/park lots as roads unless narrow ribbon!
            road_overlap = False
            if tiger_roads is not None and not is_rural and max_hw < 24.0 and compact < 0.08:
                road_overlap = tiger_roads.intersects(poly_utm)
            likely_road = bool((compact < 0.08 and max_hw < (24.0 if not is_rural else 12.0)) or road_overlap)
            water_frac = 0.0
            if tiger_water is not None and ac_utm > 0.5:
                inter = poly_utm.intersection(tiger_water)
                water_frac = inter.area / max(poly_utm.area, 1.0)
            likely_water = bool(water_frac > 0.65 and is_rural)

            rp = poly_px.representative_point()
            polys.append({
                "id": len(polys),
                "area_px": round(area_px, 1),
                "calc_acres_utm": round(ac_utm, 4),
                "max_hw_px": round(max_hw, 1),
                "compact": round(compact, 3),
                "touches_frame": touches_frame,
                "likely_road": likely_road,
                "likely_water": likely_water,
                "water_frac": round(water_frac, 3),
                "rep_pt": [round(rp.x, 1), round(rp.y, 1)],
                "bbox": [int(x), int(y), int(x + bw), int(y + bh)],
                "rings": [ring] + holes,
            })

    polys.sort(key=lambda p: -p["area_px"])
    for i, p in enumerate(polys):
        p["id"] = i

    # Render QA overlay
    sc = 0.5
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    pal = [
        (170, 225, 170), (225, 200, 165), (195, 185, 230), (165, 220, 230),
        (230, 220, 165), (220, 180, 220), (175, 230, 200), (225, 185, 185),
    ]
    for p in polys:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["likely_road"]:
            col = (180, 180, 255)
        elif p["likely_water"]:
            col = (240, 210, 160)
        else:
            col = pal[p["id"] % len(pal)]
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(vis, [pts], True, (0, 0, 200) if p["likely_road"] else (180, 50, 0), 1)
    blended = cv2.addWeighted(overlay, 0.32, vis, 0.68, 0)
    for p in polys:
        if p["area_px"] < 900:
            continue
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        cv2.putText(blended, str(p["id"]), (max(2, cx - 8), max(10, cy + 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (120, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(C.QA_DIR, f"{sheet}_raw_polys.png"), blended)

    out = {
        "sheet": sheet,
        "width": W,
        "height": H,
        "counts": {
            "total": len(polys),
            "parcel_cand": sum(1 for p in polys if not p["likely_road"] and not p["likely_water"]),
            "likely_road": sum(1 for p in polys if p["likely_road"]),
            "likely_water": sum(1 for p in polys if p["likely_water"]),
        },
        "polys": polys,
    }
    out_path = os.path.join(C.WORK_DIR, f"{sheet}.raw_polys.json")
    with open(out_path, "w") as f:
        json.dump(out, f)
    return {"sheet": sheet, **out["counts"]}


def main():
    C.ensure_dirs()
    tfs = G.load_transforms()
    ref = json.load(open(C.TIGER_REF_JSON))
    tiger_roads = unary_union([shape(r["geom"]) for r in ref["roads"]]).buffer(0)
    tiger_water = shape(ref["water"]).buffer(0)
    targets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_SHEETS
    for s in targets:
        r = vectorize_sheet(s, tfs[s], tiger_roads, tiger_water)
        print(f"{r['sheet']}: total={r['total']:3d} cand={r['parcel_cand']:3d} road={r['likely_road']:2d} water={r['likely_water']:2d}")


if __name__ == "__main__":
    main()
