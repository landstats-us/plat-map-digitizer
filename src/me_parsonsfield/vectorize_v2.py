"""Stage 3 (v2): crisp parcel polygonization for Parsonsfield, ME 1970 O'Donnell
tax maps (R1..R21 rural + U1..U14 urban).

Key improvements over v1:
  1. Uses exact consensus neatline crops (frames_v2.json) with R7 rotated 90 deg CW.
  2. Splits dual-inset urban sheets U6 (top/bot) and U7 (top/bot) into separate panels.
  3. Filters isolated text/noise specks BEFORE building boundary walls so parcel
     interiors stay clean and text doesn't trigger bogus lines.
  4. Bridges genuine broken/erased straight lot lines using ONLY *true* dangling
     endpoints (no ink in the forward +-55 deg wedge, single ink direction behind),
     stopping immediately when the ray hits an existing boundary wall (never shooting
     across rivers or cutting intact lots). Also allows slightly longer collinear
     tip-to-tip bridges to heal wide white-out gaps (e.g., R1 lots 7, 13B, 17, 20).
  5. Excludes roads/water/margins (connected to sheet border) cleanly, extracts
     vector polygons with interior holes preserved ONLY when occupied by another
     parcel (prevents nesting overlap and interior-hole slivers).

Outputs: data/parsonsfield/work/<panel>.polys.json (where panel is R1..R21, U1..U5,
U6a, U6b, U7a, U7b, U8..U14).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import cv2
import numpy as np
from scipy import ndimage

import config as C

FRAMES_PATH = os.path.join(C.RASTER_DIR, "frames_v2.json")


def get_panels():
    """Return list of (panel_id, sheet, crop_box_in_face) tuples."""
    frames = json.load(open(FRAMES_PATH))
    panels = []
    for s in C.PARCEL_SHEETS:
        fr = frames[s]["frame_px"]
        x0, y0, x1, y1 = fr
        pad = 12
        fx0, fy0, fx1, fy1 = x0 + pad, y0 + pad, x1 - pad, y1 - pad
        H = fy1 - fy0
        if s == "U6":
            # blank horizontal divider band measured at y in [1660, 2118]
            panels.append(("U6a", "U6", (fx0, fy0, fx1, fy0 + 1880)))
            panels.append(("U6b", "U6", (fx0, fy0 + 1890, fx1, fy1)))
        elif s == "U7":
            # blank horizontal divider band measured at y in [2159, 2526]
            panels.append(("U7a", "U7", (fx0, fy0, fx1, fy0 + 2340)))
            panels.append(("U7b", "U7", (fx0, fy0 + 2350, fx1, fy1)))
        else:
            panels.append((s, s, (fx0, fy0, fx1, fy1)))
    return panels


def load_panel_face(sheet: str, box: tuple[int, int, int, int]) -> np.ndarray:
    fn = "R7_upright.png" if sheet == "R7" else f"{sheet}.png"
    gray = cv2.imread(os.path.join(C.RASTER_DIR, fn), cv2.IMREAD_GRAYSCALE)
    fx0, fy0, fx1, fy1 = box
    return gray[fy0:fy1, fx0:fx1]


def _sector_has_ink(ink: np.ndarray, sx: float, sy: float, vx: float, vy: float,
                    r_min: int = 8, r_max: int = 28, half_angle_deg: float = 55.0) -> bool:
    """Return True if any ink pixel exists in the forward wedge centered on (vx, vy)."""
    H, W = ink.shape
    ang0 = math.atan2(vy, vx)
    ha = math.radians(half_angle_deg)
    for ang_off in np.linspace(-ha, ha, 9):
        ca = math.cos(ang0 + ang_off)
        sa = math.sin(ang0 + ang_off)
        for r in range(r_min, r_max + 1, 4):
            px = int(round(sx + ca * r))
            py = int(round(sy + sa * r))
            if 0 <= px < W and 0 <= py < H and ink[py, px] > 0:
                return True
    return False


def _bridge_dangling_lines(closed: np.ndarray, max_ray: int = 260,
                           max_pair_dist: int = 480) -> tuple[np.ndarray, np.ndarray]:
    """Extend ONLY genuine dangling straight-line endpoints.

    Two rules:
      A) Collinear tip-to-tip: two dangling tips pointing at each other (angle diff
         <= 10 deg, perp offset <= 14 px, distance <= max_pair_dist) are linked.
      B) Short tip-to-wall: a single dangling tip shoots straight forward up to
         `max_ray` px; stops at the FIRST existing wall pixel (only if line segment
         was long >= 80 px so curved/short noise doesn't spawn rays).
    """
    H, W = closed.shape
    segs = cv2.HoughLinesP(
        closed * 255, 1, np.pi / 360, threshold=55, minLineLength=70, maxLineGap=18
    )
    added = np.zeros_like(closed)
    if segs is None:
        return closed, added

    # Collect genuine dangling tips: (x, y, vx, vy, seg_len)
    tips = []
    for s in segs[:, 0, :]:
        x1, y1, x2, y2 = float(s[0]), float(s[1]), float(s[2]), float(s[3])
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        if L < 70:
            continue
        ux, uy = dx / L, dy / L
        for (sx, sy, vx, vy) in ((x1, y1, -ux, -uy), (x2, y2, ux, uy)):
            # Skip tips right on the sheet border
            if sx < 20 or sx >= W - 20 or sy < 20 or sy >= H - 20:
                continue
            # Require NO ink anywhere in the forward +-55 deg wedge (8..32 px)
            if _sector_has_ink(closed, sx, sy, vx, vy, r_min=8, r_max=32, half_angle_deg=55.0):
                continue
            tips.append((sx, sy, vx, vy, L))

    # Deduplicate nearby tips pointing in nearly the same direction using cKDTree
    from scipy.spatial import cKDTree as _KT
    tips.sort(key=lambda t: -t[4])
    kept_tips = []
    if tips:
        # fast greedy spatial dedup via grid cell hash
        grid = {}
        cs = 18.0
        for t in tips:
            sx, sy, vx, vy, L = t
            gx, gy = int(sx // cs), int(sy // cs)
            dup = False
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    for k in grid.get((gx + ox, gy + oy), ()):
                        if math.hypot(sx - k[0], sy - k[1]) < 18 and (vx * k[2] + vy * k[3]) > 0.90:
                            dup = True
                            break
                    if dup:
                        break
                if dup:
                    break
            if not dup:
                kept_tips.append(t)
                grid.setdefault((gx, gy), []).append(t)

    # Rule A: collinear tip-to-tip bridge using cKDTree (O(n log n), <0.05s!)
    from scipy.spatial import cKDTree
    paired = set()
    cos_tol = math.cos(math.radians(12.0))
    n_pair = 0
    if len(kept_tips) >= 2:
        pts_arr = np.array([[t[0], t[1]] for t in kept_tips], float)
        tree = cKDTree(pts_arr)
        cand_pairs = sorted(tree.query_pairs(r=max_pair_dist))
        # Sort candidates by distance so shortest collinear pairs match first
        scored = []
        for i, j in cand_pairs:
            xi, yi, vxi, vyi, li = kept_tips[i]
            xj, yj, vxj, vyj, lj = kept_tips[j]
            dx, dy = xj - xi, yj - yi
            d = math.hypot(dx, dy)
            if d < 18:
                continue
            if -(vxi * vxj + vyi * vyj) < cos_tol:
                continue
            ux, uy = dx / d, dy / d
            if (ux * vxi + uy * vyi) < cos_tol or (-ux * vxj - uy * vyj) < cos_tol:
                continue
            if abs(dx * (-vyi) + dy * vxi) > 16.0:
                continue
            scored.append((d, i, j))
        scored.sort()
        for d, i, j in scored:
            if i in paired or j in paired:
                continue
            xi, yi = kept_tips[i][0], kept_tips[i][1]
            xj, yj = kept_tips[j][0], kept_tips[j][1]
            cv2.line(added, (int(round(xi)), int(round(yi))), (int(round(xj)), int(round(xj * 0 + yj))), 1, 3)
            paired.add(i)
            paired.add(j)
            n_pair += 1

    # Rule B: remaining straight dangling tips shoot up to max_ray px to nearest wall
    n_ray = 0
    for i, (sx, sy, vx, vy, L) in enumerate(kept_tips):
        if i in paired or L < 110:
            continue
        hit = None
        for step in range(18, max_ray, 3):
            px = int(round(sx + vx * step))
            py = int(round(sy + vy * step))
            if not (0 <= px < W and 0 <= py < H):
                break
            if closed[py, px] > 0:
                hit = (px, py)
                break
        if hit is not None:
            cv2.line(added, (int(round(sx)), int(round(sy))), hit, 1, 3)
            n_ray += 1

    return closed | added, added


def vectorize_panel(panel_id: str, sheet: str, box: tuple[int, int, int, int],
                    dbg: bool = False, save_json: bool = True) -> dict:
    t0 = time.time()
    face = load_panel_face(sheet, box)
    H, W = face.shape
    is_urban = sheet.startswith("U")

    ink = (face < 205).astype(np.uint8)
    # 1. Close FIRST on raw ink so dashed matchlines (M.L.), dashed roads (Hasty Rd,
    #    Dearborn Rd, Middle Rd), and dashed lot lines join into continuous long CCs!
    #    (Closing *after* CC filtering previously deleted every 15-35 px dash!)
    k_dash = 11 if not is_urban else 7
    ink_joined = cv2.morphologyEx(
        ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dash, k_dash))
    )
    # 2. Now filter out isolated text blobs/words/tree symbols; joined dashed lines
    #    and real boundaries are long connected components (>> 80 px).
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink_joined, 8)
    keep = np.zeros(n, dtype=bool)
    min_dim = 65 if not is_urban else 48
    min_area = 900 if not is_urban else 450
    for i in range(1, n):
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        a = stats[i, cv2.CC_STAT_AREA]
        if max(w, h) >= min_dim or a >= min_area:
            keep[i] = True
    closed = np.zeros_like(ink)
    closed[keep[lbl]] = 1

    # 3. Also bridge genuine dashed gaps along original ink (wait: 1-px close of k=21
    #    would thicken walls; directional open-dash gap bridging via _bridge_dangling_lines
    #    handles remaining white-out gaps cleanly without swallowing narrow lots!)
    max_ray = 190 if not is_urban else 55
    max_pair = 480 if not is_urban else 180
    walls, added = _bridge_dangling_lines(closed, max_ray=max_ray, max_pair_dist=max_pair)

    # Also mildly seal tiny 1-2px cracks from diagonal rays
    walls = cv2.dilate(walls, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    bg = (walls == 0).astype(np.uint8)
    nbg, bglbl = cv2.connectedComponents(bg, connectivity=4)
    border_labels = set(np.concatenate([
        bglbl[0, :], bglbl[-1, :], bglbl[:, 0], bglbl[:, -1]
    ]).tolist()) - {0}
    exterior = np.isin(bglbl, list(border_labels))
    interior = ((bg > 0) & (~exterior)).astype(np.uint8)

    min_area_px = 260 if not is_urban else 900
    min_inradius = 5.5 if not is_urban else 8.0
    max_area_px = int(0.80 * H * W)  # allow giant 600-ac rural tracts (e.g. R10 lot 5)

    # Use distance transform only to reject thin road corridors & double-line slivers!
    # We keep the exact interior connected component shape (dilated back 1px to cancel wall half-thickness).
    n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(interior, connectivity=4)
    boxes = ndimage.find_objects(cc_lbl)

    polys = []
    rej = {"area": 0, "sliver": 0, "degenerate": 0}
    # For checking whether a hole holds another parcel
    for i in range(1, n_cc):
        a = int(cc_stats[i, cv2.CC_STAT_AREA])
        if a < min_area_px or a > max_area_px:
            rej["area"] += 1
            continue
        sl = boxes[i - 1]
        if sl is None:
            continue
        sub = (cc_lbl[sl] == i).astype(np.uint8)
        dt = cv2.distanceTransform(sub, cv2.DIST_L2, 3)
        if dt.max() < min_inradius:
            rej["sliver"] += 1
            continue
        # Reject extreme skinny corridors (likely road strips enclosed by 2 bridges)
        # Compactness check: perimeter^2 / (4*pi*area) > 60 AND max_inradius < 22px -> road strip!
        cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            rej["degenerate"] += 1
            continue
        hier = hier[0]
        oy, ox = sl[0].start, sl[1].start
        outers = [k for k in range(len(cnts)) if hier[k][3] == -1]
        oi = max(outers, key=lambda k: cv2.contourArea(cnts[k]))
        ext_cnt = cnts[oi]
        perim = cv2.arcLength(ext_cnt, True)
        ext_area = float(cv2.contourArea(ext_cnt))
        if ext_area > 0 and (perim * perim) / (4.0 * math.pi * ext_area) > 75 and dt.max() < 24:
            rej["sliver"] += 1
            continue

        def simp(c):
            eps = max(1.2, 0.0008 * cv2.arcLength(c, True))
            return (cv2.approxPolyDP(c, eps, True).reshape(-1, 2) + [ox, oy]).tolist()

        ext = simp(ext_cnt)
        if len(ext) < 3:
            rej["degenerate"] += 1
            continue

        # Keep hole ONLY if another valid parcel component occupies it
        holes = []
        k = hier[oi][2]
        hole_area_sum = 0.0
        while k != -1:
            ck = cnts[k]
            ha = float(cv2.contourArea(ck))
            if ha > min_area_px:
                M = cv2.moments(ck)
                if M["m00"] > 0:
                    hx = int(M["m10"] / M["m00"]) + ox
                    hy = int(M["m01"] / M["m00"]) + oy
                    if 0 <= hy < H and 0 <= hx < W:
                        mv = int(cc_lbl[hy, hx])
                        if 1 <= mv < n_cc and mv != i and cc_stats[mv, cv2.CC_STAT_AREA] >= min_area_px:
                            h = simp(ck)
                            if len(h) >= 3:
                                holes.append(h)
                                hole_area_sum += ha
            k = hier[k][0]

        px_area = max(0.0, ext_area - hole_area_sum)
        if px_area < min_area_px:
            rej["area"] += 1
            continue
        x, y, bw, bh = cv2.boundingRect(ext_cnt)
        x += ox
        y += oy
        # True centroid of exterior ring for fallback labeling
        M0 = cv2.moments(ext_cnt)
        cx = (M0["m10"] / M0["m00"] + ox) if M0["m00"] > 0 else x + bw / 2.0
        cy = (M0["m01"] / M0["m00"] + oy) if M0["m00"] > 0 else y + bh / 2.0
        polys.append({
            "id": len(polys) + 1,
            "rings": [ext] + holes,
            "px_area": round(px_area, 1),
            "centroid_px": [round(cx, 1), round(cy, 1)],
            "bbox_px": [int(x), int(y), int(bw), int(bh)],
            "n_vertices": len(ext),
            "n_holes": len(holes),
            "edge_touch": bool(x <= 2 or y <= 2 or x + bw >= W - 2 or y + bh >= H - 2),
        })

    # Compute fraction of sheet face covered by kept parcels
    cov_px = sum(p["px_area"] for p in polys)
    out = {
        "panel": panel_id,
        "sheet": sheet,
        "box_px": list(box),
        "face_wh": [W, H],
        "n_parcels": len(polys),
        "face_coverage_pct": round(cov_px / (H * W) * 100.0, 2),
        "rejected": rej,
        "parcels": polys,
    }
    if save_json:
        json.dump(out, open(os.path.join(C.WORK_DIR, f"{panel_id}.polys_v2.json"), "w"))

    if dbg:
        vis = cv2.cvtColor(face, cv2.COLOR_GRAY2BGR)
        overlay = vis.copy()
        rng = np.random.default_rng(42)
        for p in polys:
            col = tuple(int(v) for v in rng.integers(80, 230, size=3))
            pts = np.array(p["rings"][0], np.int32)
            cv2.fillPoly(overlay, [pts], col)
            for h in p["rings"][1:]:
                cv2.fillPoly(overlay, [np.array(h, np.int32)], (255, 255, 255))
        cv2.addWeighted(overlay, 0.42, vis, 0.58, 0, vis)
        for p in polys:
            pts = np.array(p["rings"][0], np.int32)
            cv2.polylines(vis, [pts], True, (0, 120, 0), 2)
        vis[added > 0] = (0, 0, 255)
        sc = 1500.0 / max(H, W)
        d = os.path.join(C.QA_DIR, "vectorize_v2")
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f"{panel_id}.png"), cv2.resize(vis, (int(W * sc), int(H * sc))))
    print(f"{panel_id:4s} {len(polys):4d} polys  cov={out['face_coverage_pct']:5.1f}%  rej={rej}  ({time.time()-t0:.1f}s)", flush=True)
    return out


def main():
    from concurrent.futures import ProcessPoolExecutor
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dbg = "--dbg" in sys.argv
    panels = get_panels()
    if args:
        panels = [p for p in panels if p[0] in args or p[1] in args]
    with ProcessPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(vectorize_panel, pid, sheet, box, dbg) for pid, sheet, box in panels]
        for f in futs:
            f.result()


if __name__ == "__main__":
    main()
