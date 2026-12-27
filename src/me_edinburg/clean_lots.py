"""Extract ultra-clean t=120 highlighter-free parcel basins for Maps 1, 3, 4, 5
so clip_merge.py can upgrade any lot that had gray highlighter / bold digit bites."""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
from scipy import ndimage
from shapely.geometry import Polygon, mapping
import config as C
import georef as GR
import vectorize as V


def extract_clean(sheet: str, cal: dict, gf: dict, thresh: int = 120):
    path = os.path.join(C.WORK_DIR, f"map_{sheet}_300.png")
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    H, W = gray.shape
    x0, y0, x1, y1 = cal["sheets"][sheet]["neatline_px"]
    M = np.array(gf["sheets"][sheet]["matrix_px_to_utm"], dtype=np.float64)
    m_per_px = gf["sheets"][sheet]["m_per_px"]

    valid = V._mask_rect_norm(H, W, V.EXCLUSION_RECTS.get(sheet, []))
    frame = np.zeros((H, W), dtype=bool)
    frame[max(0, y0 + 18):min(H, y1 - 18), max(0, x0 + 18):min(W, x1 - 18)] = True
    valid &= frame

    # Pure black drafting ink ONLY — drops gray/green/pink highlighter & bold lot-number stamps!
    ink = ((gray < thresh) & valid).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    areas = st[:, cv2.CC_STAT_AREA]
    md = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
    mn = np.maximum(1, np.minimum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]))
    keep = (areas >= 900) | (md >= 95) | ((md >= 30) & (md / mn >= 3.2))
    keep[0] = False
    line_ink = keep[lbl].astype(np.uint8)

    walls = cv2.morphologyEx(
        line_ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    ) | cv2.morphologyEx(
        line_ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 1))
    ) | cv2.morphologyEx(
        line_ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 13))
    )
    if sheet == "5":
        cv2.line(walls, (int(0.510 * W), int(0.858 * H)), (int(0.618 * W), int(0.858 * H)), 1, thickness=5)

    walls_seal = cv2.dilate(walls, np.ones((3, 3), np.uint8))
    bg = (walls_seal == 0).astype(np.uint8)
    n_bg, lbl_bg, st_bg, _ = cv2.connectedComponentsWithStats(bg, 4)
    border_ids = set(np.unique(np.concatenate([
        lbl_bg[0, :], lbl_bg[-1, :], lbl_bg[:, 0], lbl_bg[:, -1]
    ])))
    border_ids.discard(0)

    min_ac = 0.20 if sheet == "1" else 0.12
    min_m2 = min_ac * 4046.8564224
    min_px = max(300, int(min_m2 / (m_per_px ** 2)))
    max_px = int(0.35 * H * W)
    boxes = ndimage.find_objects(lbl_bg)

    out = []
    for i in range(1, n_bg):
        if i in border_ids:
            continue
        a_px = int(st_bg[i, cv2.CC_STAT_AREA])
        if a_px < min_px or a_px > max_px:
            continue
        sl = boxes[i - 1]
        sub = (lbl_bg[sl] == i).astype(np.uint8)
        cnts, hier = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        oy, ox = sl[0].start, sl[1].start
        pts_ext = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float64) + np.array([ox, oy])
        if len(pts_ext) < 4:
            continue
        poly = Polygon(GR.apply_affine(M, pts_ext))
        if not poly.is_valid:
            poly = poly.buffer(0)
        poly = poly.buffer(1.8 * m_per_px, join_style=2).simplify(0.6 if sheet != "1" else 1.2, preserve_topology=True)
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        if poly.area < min_m2 * 0.8:
            continue
        out.append({"calc_ac": round(float(poly.area / 4046.8564224), 3), "geometry_utm": mapping(poly)})

    op = os.path.join(C.WORK_DIR, f"map_{sheet}.clean120.json")
    json.dump({"sheet": sheet, "n": len(out), "polys": out}, open(op, "w"))
    print(f"clean120 map_{sheet}: {len(out)} hole-free basins -> {op}", flush=True)


def main():
    cal = json.load(open(os.path.join(C.WORK_DIR, "calibration.json")))
    gf = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    for s in ("1", "3", "4", "5"):
        extract_clean(s, cal, gf, thresh=120)


if __name__ == "__main__":
    main()
