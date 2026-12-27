"""Stage 2: Vectorize all 11 deskewed Shirley, ME tax-map sheets (3300x2550).

Outputs per sheet:
  * data/shirley/work/map_<s>.polys.json
  * data/shirley/work/map_<s>.lines2x.png   (for fast chamfer georeferencing)
  * qa/shirley/vectorize/map_<s>.poly.png    (when --dbg)
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
from shapely.geometry import Polygon, Point
import config as C


# Initial px/ft estimates (calibrated from town extent ~54,000 ft x 42,500 ft across ~2330x1810 px frames).
# Refined per sheet in georeference.py against TIGER roads, hydro, and town boundary.
INIT_PX_PER_FT = {
    "1":  0.084,   # 1" = 1000' reduced onto letter scan
    "2":  0.084,
    "3":  0.084,
    "4":  0.084,
    "5":  0.168,   # 1" = 500'
    "6":  0.168,
    "7":  0.168,
    "8":  0.168,
    "9":  0.168,
    "10": 0.840,   # 1" = 100'
    "11": 0.840,
}

# Safe inner drawing boxes (x0, y0, x1, y1) inside the outer printed neatline/scanner bars.
# Excludes scanner edge artifacts while preserving 100% of parcel linework.
INNER_MASK_BOX = {
    "1":  (280, 480, 2700, 2280),
    "2":  (340, 250, 2740, 2210),
    "3":  (360, 300, 2760, 2200),
    "4":  (400, 270, 2780, 2170),
    "5":  (440, 250, 2860, 2160),
    "6":  (320, 330, 2760, 2220),
    "7":  (440, 260, 2860, 2180),
    "8":  (340, 240, 2760, 2160),
    "9":  (360, 260, 2760, 2180),
    "10": (250, 280, 2460, 2210),
    "11": (250, 420, 2780, 2280),
}

# Manual seam closures in deskewed image px (verified visually on zoom crops).
# Filled in iteratively after first-pass vectorization QA.
SEAM_CLOSURES: dict[str, list[tuple[tuple[int, int], tuple[int, int]]]] = {}


def _bridge_dashes(ink: np.ndarray, lbl: np.ndarray, stats: np.ndarray,
                   areas: np.ndarray, max_dim: np.ndarray,
                   ext_px: float = 28.0, min_long: float = 10.0,
                   max_short: float = 7.0, min_ratio: float = 2.4,
                   collinear_dist_px: float = 180.0, max_perp_px: float = 8.0,
                   min_cos: float = 0.96) -> np.ndarray:
    """Bridge collinear dashes (dashed match lines, lot dividers, R/W lines)."""
    dash_canvas = np.zeros_like(ink)
    dash_ids = np.where((areas >= 8) & (areas <= 3000) & (max_dim >= min_long) & (max_dim <= 360))[0]
    segs = []
    for cid in dash_ids:
        if cid == 0:
            continue
        bx = int(stats[cid, cv2.CC_STAT_LEFT])
        by = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        sub = (lbl[by:by + bh, bx:bx + bw] == cid)
        ys, xs = np.where(sub)
        if len(xs) < 6:
            continue
        pts = np.column_stack([xs, ys]).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        long_s, short_s = max(rw, rh), max(1.0, min(rw, rh))
        if long_s < min_long or short_s > max_short or long_s / short_s < min_ratio:
            continue
        mean = pts.mean(axis=0)
        centered = pts - mean
        _, evecs = np.linalg.eigh(np.cov(centered.T))
        u = evecs[:, -1]
        proj = centered @ u
        c_abs = mean + np.array([bx, by])
        pa = c_abs + u * float(proj.min())
        pb = c_abs + u * float(proj.max())
        segs.append((cid, c_abs, u, pa, pb, long_s, bx, by, bw, bh))

    if len(segs) >= 2:
        centers = np.array([s[1] for s in segs], dtype=np.float64)
        dirs = np.array([s[2] for s in segs], dtype=np.float64)
        from scipy.spatial import cKDTree
        tree = cKDTree(centers)
        pairs = tree.query_pairs(r=collinear_dist_px)
        # Group candidate hits per segment
        hits_by_i: dict[int, list[int]] = {}
        for i, j in pairs:
            if abs(float(dirs[i] @ dirs[j])) < min_cos:
                continue
            dv = centers[j] - centers[i]
            perp = abs(float(dv[0] * (-dirs[i][1]) + dv[1] * dirs[i][0]))
            if perp <= max_perp_px:
                hits_by_i.setdefault(i, []).append(j)
                hits_by_i.setdefault(j, []).append(i)
        for i, js in hits_by_i.items():
            cid, c_abs, u, pa, pb, long_s, bx, by, bw, bh = segs[i]
            sub = (lbl[by:by + bh, bx:bx + bw] == cid)
            dash_canvas[by:by + bh, bx:bx + bw][sub] = 1
            for j in js:
                if j <= i:
                    continue
                best_pair = min(
                    [(pa, segs[j][3]), (pa, segs[j][4]), (pb, segs[j][3]), (pb, segs[j][4])],
                    key=lambda ab: np.linalg.norm(ab[0] - ab[1]),
                )
                if float(np.linalg.norm(best_pair[0] - best_pair[1])) <= ext_px * 2.2:
                    p1, p2 = best_pair
                    cv2.line(dash_canvas, (int(round(p1[0])), int(round(p1[1]))),
                             (int(round(p2[0])), int(round(p2[1]))), 1, thickness=2)
    return dash_canvas


def _bridge_match_dashes(line_ink: np.ndarray, lbl: np.ndarray, stats: np.ndarray,
                         areas: np.ndarray, max_dim: np.ndarray,
                         ext_px: float = 28.0) -> np.ndarray:
    H, W = line_ink.shape
    out = np.zeros_like(line_ink)
    cand_ids = np.where((areas >= 8) & (areas <= 2000) & (max_dim >= 10) & (max_dim <= 200))[0]
    for cid in cand_ids:
        if cid == 0:
            continue
        bx = int(stats[cid, cv2.CC_STAT_LEFT])
        by = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        sub = (lbl[by:by + bh, bx:bx + bw] == cid)
        ys, xs = np.where(sub)
        if len(xs) < 6:
            continue
        pts = np.column_stack([xs, ys]).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        long_s, short_s = max(rw, rh), max(1.0, min(rw, rh))
        if long_s < 10.0 or short_s > 6.5 or long_s / short_s < 2.4:
            continue
        mean = pts.mean(axis=0)
        centered = pts - mean
        _, evecs = np.linalg.eigh(np.cov(centered.T))
        u = evecs[:, -1]
        proj = centered @ u
        c_abs = mean + np.array([bx, by])
        pa = c_abs + u * float(proj.min())
        pb = c_abs + u * float(proj.max())
        hit_a = hit_b = None
        for d in range(2, int(ext_px) + 1):
            if hit_a is None:
                px, py = int(round(pa[0] - u[0] * d)), int(round(pa[1] - u[1] * d))
                if 2 <= px < W - 2 and 2 <= py < H - 2 and line_ink[py - 2:py + 3, px - 2:px + 3].any():
                    hit_a = (px, py)
            if hit_b is None:
                px, py = int(round(pb[0] + u[0] * d)), int(round(pb[1] + u[1] * d))
                if 2 <= px < W - 2 and 2 <= py < H - 2 and line_ink[py - 2:py + 3, px - 2:px + 3].any():
                    hit_b = (px, py)
            if hit_a is not None and hit_b is not None:
                break
        if hit_a is not None and hit_b is not None:
            out[by:by + bh, bx:bx + bw][sub] = 1
            cv2.line(out, (int(round(pa[0])), int(round(pa[1]))), hit_a, 1, thickness=2)
            cv2.line(out, (int(round(pb[0])), int(round(pb[1]))), hit_b, 1, thickness=2)
    return out


def _draw_seam_closures(wall: np.ndarray, sheet: str, box: tuple[int, int, int, int]):
    x0, y0, _, _ = box
    for (p1, p2) in SEAM_CLOSURES.get(sheet, []):
        cv2.line(wall, (p1[0] - x0, p1[1] - y0), (p2[0] - x0, p2[1] - y0), 1, thickness=3)


def vectorize_sheet(sheet: str, dbg: bool = False):
    img_path = os.path.join(C.WORK_DIR, "deskewed", f"map_{int(sheet):02d}.png")
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    H, W = gray.shape
    x0, y0, x1, y1 = INNER_MASK_BOX[sheet]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    roi = gray[y0:y1, x0:x1]
    rh, rw = roi.shape

    # Catch faint 1-px lines on Canon JPEG scans without amplifying speck noise
    ink = (roi < 240).astype(np.uint8)
    # Remove isolated 1-2 px noise specks before closing
    n_s, lbl_s, st_s, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    a_s = st_s[:, cv2.CC_STAT_AREA]
    ink = ((a_s[lbl_s] >= 3) & (lbl_s > 0)).astype(np.uint8)

    # Pre-close faint 1-4 px scan breaks so thin parcel lines stay connected
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ink_closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k3)

    # Connected component filter: keep linework (big connected components) and drop isolated text glyphs
    n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(ink_closed, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    max_dim = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])

    kind = C.SHEETS[sheet]["kind"]
    keep_min_dim = 28 if kind == "base" else (36 if kind == "inset" else 48)
    keep_min_area = 35 if kind == "base" else (55 if kind == "inset" else 75)
    line_mask = ((max_dim >= keep_min_dim) | (areas >= keep_min_area * 4)) & (areas >= keep_min_area)
    line_mask[0] = False
    line_ink = line_mask[lbl].astype(np.uint8)

    # Bridge dashed lines (town boundary / match lines / ROWs)
    dash_col = _bridge_dashes(ink_closed, lbl, stats, areas, max_dim, ext_px=34.0,
                              min_long=9.0, max_short=7.5, min_ratio=2.3)
    dash_m = _bridge_match_dashes(line_ink, lbl, stats, areas, max_dim, ext_px=32.0)
    wall = np.clip(line_ink | dash_col | dash_m, 0, 1).astype(np.uint8)

    # Apply any sheet-specific seam closures
    _draw_seam_closures(wall, sheet, (x0, y0, x1, y1))

    # Close tiny gaps (<= 4 px) along parcel boundaries before flood-fill
    wall_seal = cv2.morphologyEx(wall, cv2.MORPH_CLOSE, k5)
    wall_seal = cv2.dilate(wall_seal, k3, iterations=1)
    # Also ensure outer ROI frame itself is open whitespace so background doesn't get trapped
    free = (wall_seal == 0).astype(np.uint8)

    # Flood-fill connected components of white space (regions bounded by parcel walls)
    # Label free space
    n_reg, reg_lbl, reg_stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)

    # Find border-touching region(s) (exterior whitespace outside the drawn map)
    border_ids = set(np.unique(np.concatenate([
        reg_lbl[0, :], reg_lbl[-1, :], reg_lbl[:, 0], reg_lbl[:, -1]
    ])))

    # Also ignore title block / legend regions (bottom-right and bottom-left corners)
    title_x = int(rw * 0.65)
    title_y = int(rh * 0.85)
    leg_x = int(rw * 0.25)
    leg_y = int(rh * 0.88)

    min_px_area = {
        "base": 350,     # ~0.11 ac @ 0.084 px/ft? Wait: 350 / (0.084^2) = 49,600 ft^2 ~ 1.1 ac
        "inset": 250,    # 250 / (0.168^2) = 8,858 ft^2 ~ 0.20 ac
        "village": 400,  # 400 / (0.84^2) = 567 ft^2 ~ 0.013 ac
    }[kind]
    max_px_area = int(rh * rw * 0.28)

    # Expand region back by 1 px (undo wall_seal dilation) via distance or contour approximation
    parcels = []
    next_id = 1
    for rid in range(1, n_reg):
        if rid in border_ids:
            continue
        area = int(reg_stats[rid, cv2.CC_STAT_AREA])
        if area < min_px_area or area > max_px_area:
            continue
        bx = int(reg_stats[rid, cv2.CC_STAT_LEFT])
        by = int(reg_stats[rid, cv2.CC_STAT_TOP])
        bw = int(reg_stats[rid, cv2.CC_STAT_WIDTH])
        bh = int(reg_stats[rid, cv2.CC_STAT_HEIGHT])
        cx, cy = bx + bw / 2.0, by + bh / 2.0
        if (cx > title_x and cy > title_y) or (cx < leg_x and cy > leg_y):
            continue
        # Extract contour with holes
        sub = (reg_lbl[by:by + bh, bx:bx + bw] == rid).astype(np.uint8)
        # Re-dilate slightly by 1 px to kiss the true centerline of the parcel wall
        sub_pad = cv2.copyMakeBorder(sub, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
        sub_pad = cv2.dilate(sub_pad, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
        cnts, hier = cv2.findContours(sub_pad, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None or not cnts:
            continue
        # Largest top-level contour is exterior
        best_c = max(
            [(i, cv2.contourArea(c)) for i, c in enumerate(cnts) if hier[0][i][3] == -1],
            key=lambda x: x[1],
            default=(None, 0),
        )[0]
        if best_c is None:
            continue
        def _to_abs_ring(cnt):
            eps = 0.8 if kind != "village" else 1.1
            approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
            return [[int(p[0] + bx - 2 + x0), int(p[1] + by - 2 + y0)] for p in approx]

        ext_ring = _to_abs_ring(cnts[best_c])
        if len(ext_ring) < 3:
            continue
        holes = []
        child = hier[0][best_c][2]
        while child != -1:
            if cv2.contourArea(cnts[child]) >= 120:
                hr = _to_abs_ring(cnts[child])
                if len(hr) >= 3:
                    holes.append(hr)
            child = hier[0][child][0]
        try:
            poly = Polygon(ext_ring, holes)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty or poly.area < min_px_area:
                continue
            rp = poly.representative_point()
        except Exception:
            continue

        minx, miny, maxx, maxy = poly.bounds
        parcels.append({
            "id": next_id,
            "rings": [ext_ring] + holes,
            "bbox_px": [int(minx), int(miny), int(maxx - minx), int(maxy - miny)],
            "pos_px": [round(rp.x, 1), round(rp.y, 1)],
            "px_area": round(float(poly.area), 1),
        })
        next_id += 1

    out = {
        "sheet": sheet,
        "kind": kind,
        "neatline_px": [x0, y0, x1, y1],
        "px_per_ft": INIT_PX_PER_FT[sheet],
        "parcel_count": len(parcels),
        "parcels": parcels,
    }
    with open(os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json"), "w") as f:
        json.dump(out, f)

    if dbg:
        dbg_dir = os.path.join(C.QA_DIR, "vectorize")
        os.makedirs(dbg_dir, exist_ok=True)
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        rng = np.random.default_rng(42 + int(sheet))
        overlay = vis.copy()
        for p in parcels:
            col = tuple(int(c) for c in rng.integers(40, 220, 3))
            pts = np.array(p["rings"][0], dtype=np.int32)
            cv2.fillPoly(overlay, [pts], col)
            cv2.polylines(vis, [pts], True, col, 2)
            cv2.putText(vis, str(p["id"]), (int(p["pos_px"][0]) - 8, int(p["pos_px"][1]) + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 180), 1)
        vis = cv2.addWeighted(overlay, 0.30, vis, 0.70, 0)
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 180, 0), 3)
        cv2.imwrite(os.path.join(dbg_dir, f"map_{sheet}.poly.png"), vis)

    print(f"map_{sheet:>2s} ({kind:7s}): {len(parcels):3d} parcels (roi={rw}x{rh})", flush=True)


def main():
    C.ensure_dirs()
    dbg = "--dbg" in sys.argv
    sheets = [a for a in sys.argv[1:] if not a.startswith("--")] or C.ALL_SHEETS
    for s in sheets:
        vectorize_sheet(s, dbg=dbg)


if __name__ == "__main__":
    main()
