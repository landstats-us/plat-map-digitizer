"""Detect the outer neatline quad on each Lowell, ME scan and perspective-warp to 2640x2140 px."""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
import config as C

RECT_W = 2640
RECT_H = 2140


def order_quad(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as [TL, TR, BR, BL]."""
    pts = np.asarray(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def find_neatline_quad(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    small = cv2.resize(gray, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    ink = (small < 200).astype(np.uint8) * 255
    ink = cv2.dilate(ink, np.ones((5, 5), np.uint8), iterations=1)
    cnts, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
    for cnt in cnts[:5]:
        area_frac = cv2.contourArea(cnt) / (small.shape[0] * small.shape[1])
        if area_frac < 0.55:
            continue
        peri = cv2.arcLength(cnt, True)
        for eps in (0.01, 0.015, 0.02, 0.03):
            approx = cv2.approxPolyDP(cnt, eps * peri, True)
            if len(approx) == 4:
                return order_quad(approx.reshape(4, 2) * 2.0)
        pts = cnt.reshape(-1, 2).astype(np.float32) * 2.0
        return order_quad(np.array([
            pts[np.argmin(pts[:, 0] + pts[:, 1])],
            pts[np.argmin(-pts[:, 0] + pts[:, 1])],
            pts[np.argmax(pts[:, 0] + pts[:, 1])],
            pts[np.argmax(-pts[:, 0] + pts[:, 1])],
        ]))
    # Fallback for sheets with broken/missing neatline edge (e.g. map13): find long straight frame segments via Hough/projections
    raw_ink = (gray < 180).astype(np.uint8)
    row_sum = raw_ink.sum(axis=1)
    col_sum = raw_ink.sum(axis=0)
    top_cand = np.where(row_sum[:h // 8] > w * 0.25)[0]
    bot_cand = np.where(row_sum[7 * h // 8:] > w * 0.25)[0] + 7 * h // 8
    left_cand = np.where(col_sum[:w // 4] > h * 0.25)[0]
    right_cand = np.where(col_sum[3 * w // 4:] > h * 0.25)[0] + 3 * w // 4
    top = float(top_cand[0]) if len(top_cand) else 30.0
    bot = float(bot_cand[-1]) if len(bot_cand) else h - 40.0
    left = float(left_cand[0]) if len(left_cand) else 420.0
    right = float(right_cand[-1]) if len(right_cand) else w - 355.0
    return np.array([[left, top], [right, top], [right, bot], [left, bot]], dtype=np.float32)


def refine_corner_lines(gray: np.ndarray, rough_quad: np.ndarray, band: int = 18) -> np.ndarray:
    """Refine each neatline edge by fitting a robust line to dark pixels near the rough edge."""
    h, w = gray.shape
    ink_pts_y, ink_pts_x = None, None
    edges = []
    pairs = [(0, 1), (1, 2), (2, 3), (3, 0)]
    for i, j in pairs:
        p1, p2 = rough_quad[i].astype(float), rough_quad[j].astype(float)
        v = p2 - p1
        length = np.hypot(*v)
        u = v / length
        n = np.array([-u[1], u[0]])
        # Sample strips along the middle 80% of the edge
        ts = np.linspace(0.08 * length, 0.92 * length, 400)
        xs = p1[0] + u[0] * ts
        ys = p1[1] + u[1] * ts
        pts = []
        for x0, y0 in zip(xs, ys):
            # search along normal in [-band, band]
            ds = np.arange(-band, band + 1)
            sx = np.rint(x0 + n[0] * ds).astype(int)
            sy = np.rint(y0 + n[1] * ds).astype(int)
            ok = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
            if not ok.any():
                continue
            vals = gray[sy[ok], sx[ok]]
            dark = np.where(vals < 160)[0]
            if len(dark):
                mid = dark[len(dark) // 2]
                pts.append([sx[ok][mid], sy[ok][mid]])
        if len(pts) < 20:
            # Missing neatline edge (e.g. map13 top): keep rough edge direction
            v = (p2 - p1) / np.hypot(*(p2 - p1))
            edges.append((p1, v))
            continue
        pts = np.array(pts, dtype=np.float32)
        # Fit line using cv2.fitLine with Huber loss (robust to ticks/breaks/text)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        edges.append((np.array([x0, y0], dtype=float), np.array([vx, vy], dtype=float)))

    def intersect(e1, e2):
        p1, v1 = e1
        p2, v2 = e2
        A = np.column_stack([v1, -v2])
        t = np.linalg.solve(A, p2 - p1)[0]
        return p1 + t * v1

    # Intersect consecutive edges: (3,0)->TL, (0,1)->TR, (1,2)->BR, (2,3)->BL
    return np.array([
        intersect(edges[3], edges[0]),
        intersect(edges[0], edges[1]),
        intersect(edges[1], edges[2]),
        intersect(edges[2], edges[3]),
    ], dtype=np.float32)


def main():
    C.ensure_dirs()
    rect_dir = os.path.join(C.WORK_DIR, "rectified")
    os.makedirs(rect_dir, exist_ok=True)
    meta = {}
    dst = np.array([[0, 0], [RECT_W - 1, 0], [RECT_W - 1, RECT_H - 1], [0, RECT_H - 1]], dtype=np.float32)
    for s in C.ALL_SHEETS:
        raw_path = C.SHEETS[s]["raw_png"]
        gray = cv2.imread(raw_path, cv2.IMREAD_GRAYSCALE)
        rough = find_neatline_quad(gray)
        quad = refine_corner_lines(gray, rough)
        H = cv2.getPerspectiveTransform(quad, dst)
        warped = cv2.warpPerspective(gray, H, (RECT_W, RECT_H), flags=cv2.INTER_LINEAR, borderValue=255)
        out_path = os.path.join(rect_dir, f"map{s}.png")
        cv2.imwrite(out_path, warped)
        # Measure edge lengths and rotation angle
        top_dx, top_dy = quad[1] - quad[0]
        rot_deg = float(np.degrees(np.arctan2(top_dy, top_dx)))
        meta[s] = {
            "raw_shape": list(gray.shape),
            "rect_shape": [RECT_H, RECT_W],
            "quad": np.round(quad, 2).tolist(),
            "rot_deg": round(rot_deg, 3),
            "width_px": round(float(np.hypot(*(quad[1] - quad[0]))), 1),
            "height_px": round(float(np.hypot(*(quad[3] - quad[0]))), 1),
        }
        print(f"map{s}: rot={rot_deg:+.3f}deg w={meta[s]['width_px']} h={meta[s]['height_px']} TL={meta[s]['quad'][0]}")
    with open(os.path.join(rect_dir, "rectify_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
