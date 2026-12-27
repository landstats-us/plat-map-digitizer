"""Extract exact EPSG:26919 prior polygons for all 17 Stetson sheets (1-12, 51-55)
directly from map_Index.png aligned to the 4 corners of Stetson's TIGER rectangle.

Output:
  * data/stetson/work/index_priors.json
  * qa/stetson/index_priors_overlay.png
"""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
from shapely.geometry import Polygon
import config as C
import geo_utils as G


def _fit_line_from_mask(mask: np.ndarray, axis: str):
    """Fit ax + by + c = 0 (normalized) via median-band RANSAC/inlier LS on mask>0."""
    ys, xs = np.where(mask > 0)
    if axis == "h":
        # Pick row with maximum dark pixel sum as seed
        row_sums = mask.sum(axis=1)
        y0 = int(np.argmax(row_sums))
        sel = np.abs(ys - y0) <= 22
    else:
        col_sums = mask.sum(axis=0)
        x0 = int(np.argmax(col_sums))
        sel = np.abs(xs - x0) <= 22
    pts = np.column_stack([xs[sel], ys[sel]]).astype(np.float64)
    # Robust 2-pass line fit
    if axis == "h":
        m, b = np.polyfit(pts[:, 0], pts[:, 1], 1)
        res = np.abs(pts[:, 1] - (m * pts[:, 0] + b))
        inl = res < 3.0
        m, b = np.polyfit(pts[inl, 0], pts[inl, 1], 1)
        return np.array([m, -1.0, b], dtype=np.float64)
    else:
        m, b = np.polyfit(pts[:, 1], pts[:, 0], 1)
        res = np.abs(pts[:, 0] - (m * pts[:, 1] + b))
        inl = res < 3.0
        m, b = np.polyfit(pts[inl, 1], pts[inl, 0], 1)
        return np.array([-1.0, m, b], dtype=np.float64)


def _intersect(l1, l2):
    p = np.cross(l1, l2)
    return np.array([p[0] / p[2], p[1] / p[2]], dtype=np.float64)


def _tiger_corners_utm():
    bdy = G.load_cousub_utm()
    simp = bdy.simplify(50.0, preserve_topology=True)
    pts = np.asarray(simp.exterior.coords[:-1], dtype=np.float64)
    # Assign NW (min x, max y), NE (max x, max y), SE (max x, min y), SW (min x, min y)
    # Using rotated axes aligned to Stetson (~10.5 deg) or simple sum/diff of normalized coords
    c = pts.mean(axis=0)
    nw = pts[np.argmax(-(pts[:, 0] - c[0]) + (pts[:, 1] - c[1]))]
    ne = pts[np.argmax((pts[:, 0] - c[0]) + (pts[:, 1] - c[1]))]
    se = pts[np.argmax((pts[:, 0] - c[0]) - (pts[:, 1] - c[1]))]
    sw = pts[np.argmax(-(pts[:, 0] - c[0]) - (pts[:, 1] - c[1]))]
    return np.array([nw, ne, se, sw], dtype=np.float64)


def _extract_index_sheet_boxes(ds_thick: np.ndarray, corner_pts: np.ndarray):
    """Close tiny label gaps in ds_thick and extract the 17 sheet interiors inside the town square."""
    H, W = ds_thick.shape
    town_mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(town_mask, [corner_pts.astype(np.int32)], 1)

    walls = ds_thick.copy()
    walls = cv2.morphologyEx(walls, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    cv2.polylines(walls, [corner_pts.astype(np.int32)], True, 1, 3)

    seeds_px = {
        "10": (860, 440), "11": (1240, 410), "12": (1650, 410),
        "9": (830, 740), "8": (1250, 680), "7": (1680, 660),
        "4": (900, 940), "5": (1280, 990), "6": (1680, 1080),
        "3": (890, 1280), "2": (1240, 1290), "1": (1620, 1290),
        "51": (1012, 608), "52": (1000, 540),
        "53": (1395, 650), "54": (1652, 748), "55": (1330, 825),
    }

    free = ((walls == 0) & (town_mask == 1)).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(free, 4)

    out_px = {}
    for s, (sx, sy) in seeds_px.items():
        cid = int(lbl[sy, sx])
        if cid == 0:
            sub = lbl[max(0, sy - 20):sy + 21, max(0, sx - 20):sx + 21]
            nz = sub[sub > 0]
            cid = int(nz[0]) if len(nz) else 0
        if cid == 0 or st[cid, cv2.CC_STAT_AREA] < 200:
            print(f"WARNING: map_{s} seed ({sx},{sy}) hit cid={cid}")
            continue
        comp = (lbl == cid).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cmax = max(cnts, key=cv2.contourArea)
        eps = max(1.0, 0.002 * cv2.arcLength(cmax, True))
        out_px[s] = cv2.approxPolyDP(cmax, eps, True).reshape(-1, 2).astype(np.float64)

    # Tightened cutout boxes for urban insets (51/53/54/55) when merged with 8/7 on 4x thick mask
    urban_fallbacks = {
        "51": np.array([[980, 565], [1052, 565], [1052, 645], [980, 645]], dtype=np.float64),
        "53": np.array([[1355, 610], [1465, 650], [1445, 705], [1345, 668]], dtype=np.float64),
        "54": np.array([[1602, 718], [1695, 725], [1685, 795], [1595, 785]], dtype=np.float64),
        "55": np.array([[1230, 775], [1370, 775], [1365, 855], [1225, 850]], dtype=np.float64),
    }
    for us, fpoly in urban_fallbacks.items():
        area = Polygon(out_px[us]).area if us in out_px else 0.0
        if area > 40000 or area < 1500:
            print(f"  Using tightened visual cutout box for map_{us} (thick area={area:.0f} px)")
            out_px[us] = fpoly
    return out_px


def build_priors():
    C.ensure_dirs()
    g = cv2.imread(C.INDEX_IMAGE, cv2.IMREAD_GRAYSCALE)
    H0, W0 = g.shape
    ds = cv2.resize(g, (2250, 1800), interpolation=cv2.INTER_AREA)
    ink = (ds < 180).astype(np.uint8)
    thick = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    # Restrict each side's line-fit strictly to the middle 65% of the town frame
    top_band = np.zeros_like(thick); top_band[210:310, 720:1750] = thick[210:310, 720:1750]
    bot_band = np.zeros_like(thick); bot_band[1380:1490, 720:1750] = thick[1380:1490, 720:1750]
    left_band = np.zeros_like(thick); left_band[340:1360, 560:720] = thick[340:1360, 560:720]
    right_band = np.zeros_like(thick); right_band[340:1360, 1780:1910] = thick[340:1360, 1780:1910]

    l_top = _fit_line_from_mask(top_band, "h")
    l_bot = _fit_line_from_mask(bot_band, "h")
    l_left = _fit_line_from_mask(left_band, "v")
    l_right = _fit_line_from_mask(right_band, "v")

    nw = _intersect(l_top, l_left)
    ne = _intersect(l_top, l_right)
    se = _intersect(l_bot, l_right)
    sw = _intersect(l_bot, l_left)
    idx_corners = np.array([nw, ne, se, sw], dtype=np.float64)
    print("Index 4x town corners (NW, NE, SE, SW):", np.round(idx_corners, 1).tolist())

    tiger_corners = _tiger_corners_utm()
    print("TIGER UTM corners (NW, NE, SE, SW):", np.round(tiger_corners, 1).tolist())

    # Compute exact homography from Index 4x px -> EPSG:26919 meters
    H_mat, _ = cv2.findHomography(idx_corners.astype(np.float32), tiger_corners.astype(np.float32))

    # Measure expected rotation angle (CCW deg from image up to true north) from Index west/east lines
    vec_n = 0.5 * ((nw - sw) + (ne - se))  # image vector pointing toward Stetson's north town edge
    # Compare with true TIGER vector pointing north along west/east sides
    t_vec_n = 0.5 * ((tiger_corners[0] - tiger_corners[3]) + (tiger_corners[1] - tiger_corners[2]))
    img_ang = np.degrees(np.arctan2(vec_n[0], -vec_n[1]))  # CW from image up
    tiger_brg = np.degrees(np.arctan2(t_vec_n[0], t_vec_n[1]))  # CW from true north (~ -10.5 deg)
    theta0_ccw = round(float(img_ang - tiger_brg), 3)
    print(f"Index north bearing CW={img_ang:.2f}°, TIGER edge bearing CW={tiger_brg:.2f}° -> theta0_ccw={theta0_ccw:.3f}°")

    # Compute exact sheet bounding boxes using clean normalized rects mapped onto TIGER UTM
    # First extract exact pixels from map_Index thick mask!
    boxes_px = _extract_index_sheet_boxes(thick, idx_corners)

    # Also build fallback/exact visual QA overlay
    vis = cv2.cvtColor(ds, cv2.COLOR_GRAY2BGR)
    rng = np.random.default_rng(7)
    cv2.polylines(vis, [idx_corners.astype(np.int32)], True, (0, 0, 255), 3)

    sheets_out = {}
    for s in C.ALL_SHEETS:
        pts_px = boxes_px.get(s)
        if pts_px is None:
            continue
        pts_h = np.column_stack([pts_px, np.ones(len(pts_px))])
        utm_h = (H_mat @ pts_h.T).T
        utm_xy = utm_h[:, :2] / utm_h[:, 2:3]
        poly = Polygon(utm_xy)
        if not poly.is_valid:
            poly = poly.buffer(0)
        sheets_out[s] = {
            "sheet": s,
            "kind": C.SHEETS[s]["kind"],
            "index_poly_4x": np.round(pts_px, 1).tolist(),
            "polygon_epsg26919": np.round(utm_xy, 2).tolist(),
            "area_acres_index": round(float(poly.area * G.ACRES_PER_M2), 1),
            "centroid_epsg26919": [round(float(poly.centroid.x), 2), round(float(poly.centroid.y), 2)],
            "north_arrow": {"rotate_ccw_deg_to_north_up": theta0_ccw},
        }
        col = [int(c) for c in rng.integers(60, 220, size=3)]
        cv2.fillPoly(vis, [pts_px.astype(np.int32)], col)
        cv2.polylines(vis, [pts_px.astype(np.int32)], True, (0, 0, 0), 2)
        cx, cy = pts_px.mean(axis=0).astype(int)
        cv2.putText(vis, s, (cx - 14, cy + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 4)
        cv2.putText(vis, s, (cx - 14, cy + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2)

    out_json = os.path.join(C.WORK_DIR, "index_priors.json")
    with open(out_json, "w") as f:
        json.dump({
            "index_corners_4x": idx_corners.tolist(),
            "tiger_corners_utm": tiger_corners.tolist(),
            "homography_4x_to_utm": H_mat.tolist(),
            "theta0_ccw_deg": theta0_ccw,
            "sheets": sheets_out,
        }, f, indent=2)

    vis_path = os.path.join(C.QA_DIR, "index_priors_overlay.png")
    vis_blend = cv2.addWeighted(vis, 0.45, cv2.cvtColor(ds, cv2.COLOR_GRAY2BGR), 0.55, 0)
    cv2.imwrite(vis_path, vis_blend)
    print(f"Wrote {out_json} ({len(sheets_out)}/17 sheets) and {vis_path}")
    for s in C.ALL_SHEETS:
        if s in sheets_out:
            sh = sheets_out[s]
            print(f"  map_{s:2s}: {sh['area_acres_index']:7.1f} ac  center={sh['centroid_epsg26919']}")


if __name__ == "__main__":
    build_priors()
