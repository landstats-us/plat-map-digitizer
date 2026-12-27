"""Vectorize rectified Lee, ME tax-map sheets (01..12 rural, 13..24 inset) into raw parcel polygons.

James W. Sewall Co. scans are ultra-clean black ink on pure white (<210 is ~2.5% of pixels).
Strategy:
  1. Mask out outer frame border, legend/title block, and north arrow.
  2. Threshold dark ink (< INK_THRESH). Apply gentle morphological close (3x3 ellipse, iter=1)
     to seal 1-2 px hairline breaks WITHOUT closing narrow roads or camp lots.
  3. Find connected white basins (`cv2.findContours` RETR_CCOMP) >= min_area_px.
     Fill small interior text-loop holes (< MAX_HOLE_FILL_PX) so printed lot digits do not
     punch holes in parcels.
  4. Simplify with Douglas-Peucker (eps=1.1 px rural ~ 1.1 m, eps=1.6 px inset ~ 0.33 m).
  5. Transform coordinates to UTM 19N (EPSG:26919) using mosaic_transform.json / inset_transforms.json
     and save data/lee/work/<S>.raw_polys.json + qa/lee/<S>_raw_polys.png.
"""
from __future__ import annotations
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from shapely.geometry import Polygon
import config as C

INK_THRESH = 230
MIN_FACE_PX_RURAL = 140   # ~0.035 ac @ 1.015 m/px
MIN_FACE_PX_INSET = 600   # ~0.006 ac (266 sq ft) @ 0.203 m/px
MAX_HOLE_FILL_RURAL = 1200
MAX_HOLE_FILL_INSET = 6000


def _sheet_seal_lines(sheet: str) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Surgical dark strokes (in rectified px) closing dashed/faint matchlines before basin extraction."""
    return {
        "01": [
            ((570, 415), (3240, 415)),      # top edge (1-2, 1-28)
            ((570, 415), (570, 1280)),      # west edge (1-2)
            ((2935, 1000), (3110, 1280)),   # closes 1-28 along Mattakeunk shoreline
            ((3175, 1221), (3675, 1221)),   # north edge (P/O 2-19)
            ((3155, 2975), (3820, 2975)),   # south edge (P/O 2-19)
            ((3520, 1221), (3820, 2975)),   # east edge (P/O 2-19)
            ((3178, 1221), (3178, 2975)),   # west edge (P/O 2-19)
        ],
        "03": [
            ((560, 2120), (560, 3045)),     # west edge (P/O 2-64)
            ((560, 3045), (1055, 3045)),    # south edge (P/O 2-64)
        ],
        "05": [
            ((655, 440), (3220, 440)),      # top edge (P/O 8-2, 5-21, 5-23, 5-27, 5-28)
            ((3220, 440), (3220, 900)),     # east edge near 5-27/28
        ],
        "06": [
            ((1025, 290), (2690, 290)),     # top edge (6-17, 6-18, 6-18B, 6-36)
            ((2140, 2920), (3445, 2920)),   # south matchline (6-31, 6-33)
            ((3155, 2080), (3155, 2920)),   # separates 6-31 / 6-33A
        ],
        "09": [
            ((305, 195), (3700, 195)),      # top matchline (9-4, P/O 12-1)
            ((305, 195), (315, 1525)),      # west matchline (9-4 NW, P/O 8-39)
            ((1965, 3165), (2450, 3165)),   # south edge (9-4)
            ((2450, 3165), (2960, 3165)),   # south edge (9-3)
            ((3690, 195), (3690, 2960)),    # east SPRINGFIELD line
            ((310, 195), (310, 3000)),      # safety west boundary
        ],
        "11": [
            ((680, 1118), (3585, 1118)),    # top WINN border
            ((2460, 1118), (2460, 1530)),   # east edge (11-12)
            ((2350, 1530), (2460, 1530)),   # seals 11-8 top
        ],
        "12": [
            ((430, 2765), (2010, 2765)),    # south dashed matchline (P/O 9-4)
            ((450, 2500), (450, 2780)),     # west edge (P/O 9-4 lower)
            ((450, 2500), (1040, 2500)),    # step (P/O 9-4)
            ((1040, 1658), (2095, 1658)),   # north dashed edge (P/O 9-4)
            ((2095, 1658), (2095, 2500)),   # east edge (P/O 9-4 upper)
            ((2001, 2500), (2095, 2500)),   # east step (P/O 9-4)
            ((2001, 2500), (2001, 2765)),   # east edge (P/O 9-4 lower)
            ((450, 1650), (1020, 1650)),    # separates 12-13 from P/O 9-4
            ((440, 810), (1530, 810)),      # top WINN line over Dwinal Pond
            ((450, 810), (450, 1670)),      # west edge 12-13
        ],
    }.get(sheet, [])


def load_all_transforms() -> dict[str, dict]:
    out = {}
    if os.path.exists(C.MOSAIC_TRANSFORM_JSON):
        out.update(json.load(open(C.MOSAIC_TRANSFORM_JSON))["sheets"])
    if os.path.exists(C.INSET_TRANSFORMS_JSON):
        out.update(json.load(open(C.INSET_TRANSFORMS_JSON)))
    return out


def sheet_px_to_utm(tf: dict, x: float, y: float) -> tuple[float, float]:
    W, H = tf["rect_w"], tf["rect_h"]
    sc = tf["sc_m_per_px"]
    th = math.radians(tf["theta_deg"])
    ct, st = math.cos(th), math.sin(th)
    lx = (x - W * 0.5) * sc
    ly = (H * 0.5 - y) * sc
    return (tf["cx_m"] + ct * lx - st * ly, tf["cy_m"] + st * lx + ct * ly)


def vectorize_sheet(sheet: str, tf: dict | None = None) -> dict:
    if tf is None:
        tf = load_all_transforms()[sheet]
    is_rural = C.SHEETS[sheet]["kind"] == "rural"
    im = cv2.imread(C.rect_path(sheet), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(C.rect_path(sheet))
    H, W = im.shape

    ink = (im < INK_THRESH).astype(np.uint8)
    # Paint outer border frame solid black so edge parcels close cleanly
    ink[:10, :] = 1
    ink[-10:, :] = 1
    ink[:, :10] = 1
    ink[:, -10:] = 1
    if is_rural:
        ink[:, 4355:] = 1  # drop right-hand mylar margin strip
    # Exclude legend/title strip below neatline area
    ink[int(H * 0.905):, :] = 1
    for p1, p2 in _sheet_seal_lines(sheet):
        cv2.line(ink, p1, p2, 1, 3)

    # Gentle close to seal 1-2 px scan hairlines (iter=1 preserves narrow roads & lots)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink_closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k_close, iterations=1)
    white = (1 - ink_closed).astype(np.uint8) * 255

    min_px = MIN_FACE_PX_RURAL if is_rural else MIN_FACE_PX_INSET
    max_hole_px = MAX_HOLE_FILL_RURAL if is_rural else MAX_HOLE_FILL_INSET
    eps = 1.1 if is_rural else 1.6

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
            area_px = cv2.contourArea(cnt)
            if area_px < min_px:
                continue
            approx = cv2.approxPolyDP(cnt, eps, True)
            if len(approx) < 3:
                continue
            ring = [[round(float(p[0][0]), 1), round(float(p[0][1]), 1)] for p in approx]
            ring.append(ring[0])
            holes = []
            ch = hier[idx][2]
            while ch != -1:
                ha = cv2.contourArea(contours[ch])
                if ha >= max_hole_px:
                    h_app = cv2.approxPolyDP(contours[ch], eps, True)
                    if len(h_app) >= 3:
                        hr = [[round(float(p[0][0]), 1), round(float(p[0][1]), 1)] for p in h_app]
                        hr.append(hr[0])
                        holes.append(hr)
                ch = hier[ch][0]

            poly = Polygon(ring, holes)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty:
                continue
            if poly.geom_type == "MultiPolygon":
                sub_polys = [g for g in poly.geoms if g.area >= min_px * 0.5]
                if not sub_polys:
                    continue
                poly = max(sub_polys, key=lambda g: g.area)
            elif poly.geom_type != "Polygon":
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            roi = np.zeros((bh, bw), dtype=np.uint8)
            cv2.drawContours(roi, [cnt - np.array([[[x, y]]])], -1, 1, -1)
            max_hw = float(dist[y:y + bh, x:x + bw][roi > 0].max()) if roi.any() else 0.0
            perim = max(1.0, cv2.arcLength(cnt, True))
            compact = 4.0 * np.pi * area_px / (perim * perim)
            touches_outer = (x <= 12) or (y <= 12) or (x + bw >= (4350 if is_rural else W - 12))
            is_bg = bool(area_px > (0.28 if sheet == "09" else 0.14) * H * W and touches_outer)
            hw_thresh = 16.0 if is_rural else 55.0
            likely_road = bool((not is_bg) and max_hw < hw_thresh and compact < 0.12)
            # Also compute UTM area
            ac_utm = area_px * (tf["sc_m_per_px"] ** 2) / 4046.8564224
            rp = poly.representative_point()
            polys.append({
                "id": 0,
                "area_px": round(float(area_px), 1),
                "calc_acres_utm": round(ac_utm, 3),
                "max_hw_px": round(max_hw, 1),
                "compact": round(compact, 3),
                "touches_outer": bool(touches_outer),
                "is_bg": is_bg,
                "likely_road": likely_road,
                "skip_ocr": bool(is_bg or likely_road),
                "rep_pt": [round(rp.x, 1), round(rp.y, 1)],
                "bbox": [int(x), int(y), int(x + bw), int(y + bh)],
                "rings": [ring] + holes,
            })

    polys.sort(key=lambda p: -p["area_px"])
    for i, p in enumerate(polys):
        p["id"] = i

    # Render QA image (1774x1394)
    sc = 0.40
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    ov = vis.copy()
    palette = [
        (170, 225, 170), (225, 200, 165), (195, 185, 230), (165, 220, 230),
        (230, 220, 165), (220, 180, 220), (175, 230, 200), (225, 185, 185),
    ]
    for p in polys:
        if p["is_bg"]:
            continue
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        col = (200, 200, 255) if p["likely_road"] else palette[p["id"] % len(palette)]
        cv2.fillPoly(ov, [pts], col)
        cv2.polylines(vis, [pts], True, (0, 0, 200) if p["likely_road"] else (180, 60, 0), 1)
    bl = cv2.addWeighted(ov, 0.30, vis, 0.70, 0)
    for p in polys:
        if p["is_bg"]:
            continue
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        tag = f"#{p['id']}"
        cv2.putText(bl, tag, (max(2, cx - 14), max(10, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(bl, tag, (max(2, cx - 14), max(10, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(C.QA_DIR, f"{sheet}_raw_polys.png"), bl)

    exp_path = os.path.join(C.WORK_DIR, f"{sheet}.expected_roll.json")
    exp = json.load(open(exp_path)) if os.path.exists(exp_path) else {"expected_account_count": 0, "expected_lot_count": 0}
    out = {
        "sheet": sheet,
        "kind": C.SHEETS[sheet]["kind"],
        "map_num": C.SHEETS[sheet]["map_num"],
        "map_code": C.SHEETS[sheet]["map_code"],
        "rect_w": W,
        "rect_h": H,
        "expected_roll_lots": exp["expected_lot_count"],
        "expected_roll_accts": exp["expected_account_count"],
        "counts": {
            "total": len(polys),
            "non_bg_non_road": sum(1 for p in polys if not p["skip_ocr"]),
            "likely_road": sum(1 for p in polys if p["likely_road"]),
            "bg": sum(1 for p in polys if p["is_bg"]),
        },
        "polys": polys,
    }
    with open(os.path.join(C.WORK_DIR, f"{sheet}.raw_polys.json"), "w") as f:
        json.dump(out, f)
    return out["counts"] | {"sheet": sheet, "exp_accts": exp["expected_account_count"]}


def main():
    C.ensure_dirs()
    tfs = load_all_transforms()
    targets = sys.argv[1:] if len(sys.argv) > 1 else [s for s in C.ALL_SHEETS if s in tfs]
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(vectorize_sheet, targets, [tfs[s] for s in targets]))
    for r in res:
        print(f"M{r['sheet']}: total={r['total']:3d} parcel_cand={r['non_bg_non_road']:3d} road={r['likely_road']:2d} bg={r['bg']} exp_roll={r['exp_accts']:3d}")


if __name__ == "__main__":
    main()
