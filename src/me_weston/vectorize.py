"""Stage 2: vectorize all 20 Weston tax-map sheets (Maps 1-16 rural 1"=400', Maps 13A/17/18/19 detail 1"=200').

Also masks out inset boxes on M7, M10, M11, M13, M14, M19 during main-sheet polygon extraction
so inset rectangles don't merge into main-sheet parcels (insets are handled separately).

Outputs per sheet:
  * data/weston/work/map_<s>.polys.json
  * data/weston/work/map_<s>.lines4x.png
  * qa/weston/vectorize/map_<s>.poly.png  (when --dbg)
"""
from __future__ import annotations
import concurrent.futures
import json
import os
import sys
import cv2
import numpy as np
from scipy import ndimage
from shapely.geometry import Polygon, Point
from shapely.prepared import prep
from shapely import STRtree
import config as C


def _bridge_match_dashes(line_ink: np.ndarray, lbl: np.ndarray,
                         stats: np.ndarray, areas: np.ndarray, max_dim: np.ndarray,
                         ext_px: float = 42.0, min_long: float = 14.0,
                         max_short: float = 8.5, min_ratio: float = 2.8) -> np.ndarray:
    """Seal Sewall long-dash--short-dash--long-dash match lines: keep any thin dash
    whose BOTH extended endpoints hit an existing wall line within ext_px."""
    H, W = line_ink.shape
    out = np.zeros_like(line_ink)
    cand_ids = np.where((areas >= 18) & (areas <= 3000) & (max_dim >= min_long) & (max_dim <= 220))[0]
    for cid in cand_ids:
        if cid == 0:
            continue
        bx = int(stats[cid, cv2.CC_STAT_LEFT])
        by = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        sub = (lbl[by:by + bh, bx:bx + bw] == cid)
        ys, xs = np.where(sub)
        if len(xs) < 10:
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
        pmin, pmax = float(proj.min()), float(proj.max())
        c_abs = mean + np.array([bx, by])
        pa = c_abs + u * pmin
        pb = c_abs + u * pmax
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


def _bridge_dashes(lbl: np.ndarray, stats: np.ndarray,
                   areas: np.ndarray, max_dim: np.ndarray, shape: tuple[int, int],
                   ext_px: float, min_long: float, max_short: float, min_ratio: float,
                   collinear_dist_px: float = 300.0, max_perp_px: float = 10.0,
                   min_cos: float = 0.98) -> np.ndarray:
    dash_canvas = np.zeros(shape, dtype=np.uint8)
    dash_ids = np.where((areas >= 25) & (areas <= 5000) & (max_dim >= min_long) & (max_dim <= 500))[0]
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
        if len(xs) < 12:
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
        pmin, pmax = float(proj.min()), float(proj.max())
        c_abs = mean + np.array([bx, by])
        pa = c_abs + u * pmin
        pb = c_abs + u * pmax
        segs.append((cid, c_abs, u, pa, pb, long_s, bx, by, bw, bh))

    if len(segs) >= 2:
        centers = np.array([s[1] for s in segs], dtype=np.float64)
        dirs = np.array([s[2] for s in segs], dtype=np.float64)
        for i, (cid, c_abs, u, pa, pb, long_s, bx, by, bw, bh) in enumerate(segs):
            dvec = centers - c_abs
            dist = np.linalg.norm(dvec, axis=1)
            ok = (dist > 1.0) & (dist <= collinear_dist_px)
            if not ok.any():
                continue
            cand = np.where(ok)[0]
            cos_u = np.abs(dirs[cand] @ u)
            perp = np.abs(dvec[cand, 0] * (-u[1]) + dvec[cand, 1] * u[0])
            hits = cand[(cos_u >= min_cos) & (perp <= max_perp_px)]
            if len(hits) == 0:
                continue
            sub = (lbl[by:by + bh, bx:bx + bw] == cid)
            dash_canvas[by:by + bh, bx:bx + bw][sub] = 1
            for j in hits:
                best_pair = min(
                    [(pa, segs[j][3]), (pa, segs[j][4]), (pb, segs[j][3]), (pb, segs[j][4])],
                    key=lambda ab: np.linalg.norm(ab[0] - ab[1]),
                )
                d_end = float(np.linalg.norm(best_pair[0] - best_pair[1]))
                if d_end <= ext_px * 2.0:
                    p1, p2 = best_pair
                    cv2.line(dash_canvas, (int(round(p1[0])), int(round(p1[1]))),
                             (int(round(p2[0])), int(round(p2[1]))), 1, thickness=2)
    return dash_canvas


# Full-image pixel polygons/rectangles to blank out before vectorizing main sheets
INSET_MASKS: dict[str, list[list[tuple[int, int]]]] = {
    "10": [
        [(8996, 1906), (10055, 1906), (10055, 6700), (8996, 6700)],  # Inset #1 Foss Cemetery Sub Div (keep frame wall at x=8990!)
    ],
    "11": [
        # Inset #1 Little River Cove (1"=200')
        [(3910, 360), (6320, 360), (6510, 1840), (5460, 1950), (5620, 3820), (4100, 6750), (3470, 6500), (4130, 3450)],
        # Inset #2 Five Islands box (bottom-right)
        [(8870, 4520), (9990, 4520), (9990, 6640), (8870, 6640)],
    ],
    "14": [
        # Inset #1 G.P. Cedar Point Subdivision (1"=200')
        [(8280, 326), (10048, 326), (10048, 2750), (7760, 2600)],
    ],
    "19": [
        [(8820, 3450), (10038, 3450), (10038, 6680), (8820, 6680)],  # Inset #1 G.P. Deering Lake Sub (lots 21-29)
        [(8820, 332),  (10038, 332),  (10038, 3445), (8820, 3445)],  # Inset #2 Lakeville Shores (lots 30-36)
        [(1240, 2890), (3845, 2890),  (3845, 6170),  (1240, 6170)],  # Inset #3 Deering Lake Acres (P/O 13-25A/B/C)
    ],
}

# Visually verified seam/match-line closures (full-image px) for dashed/faint outer edges
SEAM_CLOSURES: dict[str, list[tuple[tuple[int, int], tuple[int, int]]]] = {
    "2": [
        ((3605, 1480), (5760, 1480)),   # North edge of 2-8 west of stream
        ((5760, 1480), (8090, 1480)),   # North edge of 2-8 east of stream to Grand Lake
        ((8080, 1480), (8130, 1540)),   # Connect to Grand Lake north shore start
        ((5150, 1480), (5120, 1650)),   # Connect dashed road start
        ((1300, 570), (2080, 570)),     # Ensure 2-4 top closed
        ((1260, 5130), (9680, 5130)),   # Danforth town line bottom continuity
    ],
    "4": [
        ((4540, 6650), (4540, 7010)),   # P/O 2-8 west match line to south border
        ((4540, 7010), (6870, 7010)),   # P/O 2-8 south match line (west peninsula)
        ((6870, 7010), (9370, 6900)),   # P/O 2-8 south match line (east peninsula)
    ],
    "6": [
        ((1260, 2670), (1260, 6460)),   # West match line border with M5
        ((1260, 6460), (2450, 6460)),   # Bottom-left match line
    ],
    "8": [
        ((3940, 745), (7540, 745)),     # P/O 11-1 north match line strip
        ((3940, 400), (3940, 745)),     # Left connector
    ],
    "9": [
        ((1355, 389), (1355, 6270)),    # Bancroft west town line for P/O 15-29 & P/O 3-18
        ((1355, 389), (6280, 389)),     # Top match line to M12 (P/O 15-29)
        ((6280, 389), (6280, 520)),     # Seal top of brook
        ((1355, 5476), (4080, 5476)),   # P/O 3-18 north/west divider
        ((1355, 6270), (4080, 6270)),   # P/O 3-18 bottom/west match line
        ((4080, 5476), (4080, 6270)),   # Connect to M9-1 west edge
    ],
    "10": [
        ((7728, 386), (9980, 405)),     # 10-34 north town/match line
        ((9980, 405), (9980, 1906)),    # 10-34 east edge above Inset #1
        ((8530, 1906), (8990, 1906)),   # Connect 10-34 south edge to Inset #1 wall
        ((8990, 1906), (8990, 6680)),   # Keep Inset #1 wall solid so P/O 11-1 seals cleanly
        ((5080, 6680), (8990, 6680)),   # Bottom match line sealing P/O 11-1
    ],
    "11": [
        ((2558, 594), (3260, 594)),     # West 11-1 top match line
        ((2558, 594), (2558, 1970)),    # West 11-1 upper-west wall
        ((1877, 1970), (2558, 1970)),   # Jog west
        ((1877, 1970), (1877, 6646)),   # West 11-1 west match line
        ((1877, 6646), (3680, 6646)),   # West 11-1 south match line
        ((5885, 594), (7760, 594)),     # East 11-1 top match line (HUGE!)
        ((7760, 594), (7760, 1000)),    # East 11-1 NE corner to Grand Lake shore
        ((5885, 594), (5885, 1900)),    # East 11-1 NW wall along Inset #1
        ((3945, 6646), (6326, 6646)),   # Center-east 11-1 south match line
        ((6290, 6500), (6326, 6750)),   # Seal bottom end of Little River Cove peninsula
    ],
    "12": [
        ((1300, 740), (1300, 6780)),    # Bancroft west town line (P/O 15-29/31)
        ((1300, 740), (5280, 740)),     # Top match line (P/O 15-*)
        ((1300, 6780), (6020, 6780)),   # Bottom match line to M9
    ],
    "14": [
        ((2860, 1422), (8850, 3000)),   # Orient town line continuity (closes Deering Lake gap)
        ((3385, 6700), (7760, 6700)),   # P/O 11-1 south match line continuity
        ((7700, 6550), (7760, 6700)),   # Connect Grand Lake shore to south match line
        ((3385, 6450), (3433, 6700)),   # Connect Deering Lake shore to south match line
    ],
    "16": [
        ((2760, 1318), (5910, 1318)),   # Orient line north edge of P/O 15-12
        ((2760, 1318), (2760, 2720)),   # P/O 15-12 west edge
        ((3497, 4148), (4040, 4148)),   # P/O 15-12 south edge west of Faulkner Lake
        ((4640, 4148), (5910, 4148)),   # P/O 15-12 south edge east of Faulkner Lake
        ((6050, 5600), (8860, 5580)),   # P/O 13-8F bottom dashed match line
    ],
    "13A": [
        ((5360, 1020), (6925, 520)),    # Lot 10 north dashed edge
        ((6925, 520), (7035, 1370)),    # Lot 10 east dashed edge
        ((7560, 5880), (8740, 5600)),   # Lot 21 south dashed edge
        ((8640, 4950), (8740, 5600)),   # Lot 21 east dashed edge
    ],
}


def vectorize_sheet(sheet: str, cal: dict, dbg: bool = False):
    C.ensure_dirs()
    path = C.raw_image_path(sheet)
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)

    sc = cal["sheets"][sheet]
    x0, y0, x1, y1 = sc["neatline_px"]
    px_per_ft = float(sc["nominal_px_per_ft"])
    ft_per_px = 1.0 / px_per_ft
    is_detail = (C.SHEETS[sheet]["kind"] == "detail")

    face = gray[y0:y1, x0:x1].copy()
    H, W = face.shape
    ink = (face < C.INK_THRESH).astype(np.uint8)

    # Blank out any inset boxes belonging to other scales/locations
    for poly_pts in INSET_MASKS.get(sheet, ()):
        arr = np.asarray(poly_pts, dtype=np.int32) - np.array([x0, y0], dtype=np.int32)
        cv2.fillPoly(ink, [arr], 0)
        if sheet in ("11",):
            cv2.polylines(ink, [arr], True, 1, thickness=4)

    # Erase isolated north arrow component
    na = sc.get("north_arrow")
    if na and abs(na["cw_tilt_deg"]) < 60.0 and na["area_px"] < 80000:
        nbx, nby, nbw, nbh = na["bbox_px"]
        ax0, ay0 = max(0, nbx - x0 - 4), max(0, nby - y0 - 4)
        ax1, ay1 = min(W, nbx - x0 + nbw + 4), min(H, nby - y0 + nbh + 4)
        if ax1 > ax0 and ay1 > ay0:
            sub_ink = ink[ay0:ay1, ax0:ax1]
            na_n, na_lbl, na_st, _ = cv2.connectedComponentsWithStats(sub_ink, 8)
            for ci in range(1, na_n):
                if abs(int(na_st[ci, cv2.CC_STAT_AREA]) - na["area_px"]) < max(4000, 0.25 * na["area_px"]):
                    sub_ink[na_lbl == ci] = 0

    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    areas = stats[:, cv2.CC_STAT_AREA]
    bws = stats[:, cv2.CC_STAT_WIDTH]
    bhs = stats[:, cv2.CC_STAT_HEIGHT]
    max_dim = np.maximum(bws, bhs)
    min_dim = np.maximum(1, np.minimum(bws, bhs))

    if is_detail:
        keep_comp = (areas >= 2500) | (max_dim >= 170) | ((max_dim >= 55) & (min_dim <= 12) & (max_dim / min_dim >= 4.0))
        close_k = 5
        rect_k = 9
        dash_ext = 70.0
        min_area_ft2 = C.MIN_PARCEL_FT2_DETAIL
        min_inradius_ft = 10.0
        road_sliver_hw_ft = 14.0
        road_narrow_hw_ft = 24.0
        road_narrow_compact = 0.20
    else:
        keep_comp = (areas >= 1600) | (max_dim >= 130) | ((max_dim >= 42) & (min_dim <= 9) & (max_dim / min_dim >= 5.5))
        close_k = 7
        rect_k = 9
        dash_ext = 75.0
        min_area_ft2 = C.MIN_PARCEL_FT2_RURAL
        min_inradius_ft = 12.0
        road_sliver_hw_ft = 18.0
        road_narrow_hw_ft = 38.0
        road_narrow_compact = 0.18

    keep_comp[0] = False
    line_ink = keep_comp[lbl].astype(np.uint8)

    dash_canvas = _bridge_dashes(
        lbl, stats, areas, max_dim, line_ink.shape,
        ext_px=dash_ext,
        min_long=42.0 if not is_detail else 50.0,
        max_short=10.0 if not is_detail else 12.0,
        min_ratio=4.2 if not is_detail else 3.2,
        collinear_dist_px=300.0,
        max_perp_px=9.0 if not is_detail else 14.0,
        min_cos=0.985 if not is_detail else 0.96,
    )
    match_canvas = _bridge_match_dashes(
        line_ink, lbl, stats, areas, max_dim,
        ext_px=45.0 if not is_detail else 60.0,
        min_long=14.0 if not is_detail else 25.0,
        max_short=8.0 if not is_detail else 12.0,
        min_ratio=2.8,
    )

    combined = line_ink | dash_canvas | match_canvas
    for (ax, ay), (bx, by) in SEAM_CLOSURES.get(sheet, ()):
        cv2.line(combined, (ax - x0, ay - y0), (bx - x0, by - y0), 1, thickness=3)
    walls = (
        cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)))
        | cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (rect_k, 1)))
        | cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, rect_k)))
    )

    ds_h, ds_w = max(1, H // 4), max(1, W // 4)
    l_ds = cv2.resize(line_ink * 255, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(C.WORK_DIR, f"map_{sheet}.lines4x.png"), l_ds)

    bg = (walls == 0).astype(np.uint8)
    n_bg, lbl_bg, st_bg, _ = cv2.connectedComponentsWithStats(bg, 4)

    border_ids = set(np.unique(np.concatenate([
        lbl_bg[0, :], lbl_bg[-1, :], lbl_bg[:, 0], lbl_bg[:, -1]
    ])))
    border_ids.discard(0)

    min_area_px = int(min_area_ft2 * (px_per_ft ** 2))
    max_area_px = int(0.45 * H * W)
    min_inradius_px = min_inradius_ft * px_per_ft

    rej = {"border": 0, "area": 0, "sliver": 0, "degenerate": 0, "road": 0, "container": 0}
    polys = []
    boxes = ndimage.find_objects(lbl_bg)

    for i in range(1, n_bg):
        if i in border_ids:
            rej["border"] += 1
            continue
        a = int(st_bg[i, cv2.CC_STAT_AREA])
        if a < min_area_px or a > max_area_px:
            rej["area"] += 1
            continue
        sl = boxes[i - 1]
        sub = (lbl_bg[sl] == i).astype(np.uint8)
        dt_sub = cv2.distanceTransform(sub, cv2.DIST_L2, 3)
        dmax = float(dt_sub.max())
        if dmax < min_inradius_px:
            rej["sliver"] += 1
            continue
        cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            rej["degenerate"] += 1
            continue
        hier = hier[0]
        oy2, ox2 = sl[0].start, sl[1].start

        def simp(c):
            eps = max(1.0, 0.0010 * cv2.arcLength(c, True))
            return cv2.approxPolyDP(c, eps, True).reshape(-1, 2) + [ox2 + x0, oy2 + y0]

        outers = [m for m in range(len(cnts)) if hier[m][3] == -1]
        oi = max(outers, key=lambda m: cv2.contourArea(cnts[m]))
        ext = simp(cnts[oi])
        if len(ext) < 3:
            rej["degenerate"] += 1
            continue
        holes = []
        m = hier[oi][2]
        while m != -1:
            if cv2.contourArea(cnts[m]) > 0.5 * min_area_px:
                h_pts = simp(cnts[m])
                if len(h_pts) >= 3:
                    holes.append(h_pts.tolist())
            m = hier[m][0]
        rings = [ext.tolist()] + holes
        px_area = float(cv2.contourArea(ext)) - sum(cv2.contourArea(np.array(h)) for h in holes)
        if px_area < min_area_px:
            rej["area"] += 1
            continue

        perim = sum(cv2.arcLength(np.array(r, np.int32), True) for r in rings)
        compact = float(4 * np.pi * px_area / (perim ** 2)) if perim > 0 else 0.0
        dmax_ft = dmax * ft_per_px
        if dmax_ft < road_sliver_hw_ft or (dmax_ft < road_narrow_hw_ft and compact < road_narrow_compact):
            rej["road"] += 1
            continue

        bx, by, bw, bh = cv2.boundingRect(cnts[oi])
        cx = bx + bw / 2.0 + ox2 + x0
        cy = by + bh / 2.0 + oy2 + y0
        iy, ix = np.unravel_index(np.argmax(dt_sub), dt_sub.shape)
        pos_x = float(ix + ox2 + x0)
        pos_y = float(iy + oy2 + y0)

        polys.append({
            "id": int(i),
            "rings": rings,
            "px_area": px_area,
            "area_acres_scale": round(px_area * (ft_per_px ** 2) / 43560.0, 3),
            "centroid_px": [float(cx), float(cy)],
            "pos_px": [pos_x, pos_y],
            "bbox_px": [int(bx + ox2 + x0), int(by + oy2 + y0), int(bw), int(bh)],
            "n_vertices": int(len(ext)),
            "n_holes": len(holes),
            "dmax_ft": round(dmax_ft, 1),
            "compact": round(compact, 3),
        })

    if len(polys) > 1:
        geoms, cents = [], []
        for p in polys:
            try:
                g = Polygon(p["rings"][0], p["rings"][1:])
                if not g.is_valid:
                    g = g.buffer(0)
            except Exception:
                g = None
            geoms.append(g)
            cents.append(Point(p["pos_px"]))
        tree = STRtree(cents)
        keep = []
        for gi, g in enumerate(geoms):
            if g is None or g.is_empty:
                keep.append(polys[gi])
                continue
            pg = prep(g)
            cnt = sum(1 for j in tree.query(g) if j != gi and pg.contains(cents[j]))
            if cnt >= C.CONTAINER_MIN_ENCLOSED:
                rej["container"] += 1
            else:
                keep.append(polys[gi])
        polys = keep

    out = {
        "sheet": sheet,
        "kind": C.SHEETS[sheet]["kind"],
        "image_wh": [int(gray.shape[1]), int(gray.shape[0])],
        "neatline_px": [x0, y0, x1, y1],
        "px_per_ft": px_per_ft,
        "ft_per_px": ft_per_px,
        "n_parcels": len(polys),
        "total_acres": round(sum(p["area_acres_scale"] for p in polys), 1),
        "rejected": rej,
        "parcels": polys,
    }
    out_path = os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")
    with open(out_path, "w") as f:
        json.dump(out, f)

    if dbg:
        prev = cv2.cvtColor(face, cv2.COLOR_GRAY2BGR)
        overlay = prev.copy()
        rng = np.random.default_rng(42)
        for p in polys:
            color = [int(c) for c in rng.integers(80, 230, size=3)]
            pts = np.array(p["rings"][0], np.int32) - np.array([x0, y0])
            cv2.fillPoly(overlay, [pts], color)
            for hr in p["rings"][1:]:
                hpts = np.array(hr, np.int32) - np.array([x0, y0])
                cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        prev = cv2.addWeighted(overlay, 0.45, prev, 0.55, 0)
        for p in polys:
            for ri, ring in enumerate(p["rings"]):
                pts = np.array(ring, np.int32) - np.array([x0, y0])
                cv2.polylines(prev, [pts], True, (0, 0, 220) if ri else (0, 110, 0), 2)
        sc_img = 1600 / max(H, W)
        prev = cv2.resize(prev, (int(W * sc_img), int(H * sc_img)))
        d = os.path.join(C.QA_DIR, "vectorize")
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f"map_{sheet}.poly.png"), prev)

    return out


def main():
    cv2.setNumThreads(2)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dbg = "--dbg" in sys.argv
    sheets = args or C.ALL_SHEETS
    cal = json.load(open(os.path.join(C.WORK_DIR, "calibration.json")))
    results = {}
    if len(sheets) > 1:
        import multiprocessing as mp
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(4, len(sheets)), mp_context=mp.get_context("spawn")) as ex:
            futs = {ex.submit(vectorize_sheet, s, cal, dbg): s for s in sheets}
            for fut in concurrent.futures.as_completed(futs):
                s = futs[fut]
                results[s] = fut.result()
    else:
        for s in sheets:
            results[s] = vectorize_sheet(s, cal, dbg=dbg)

    tot_rural_n = tot_rural_ac = 0.0
    for s in sheets:
        o = results[s]
        if o["kind"] == "rural":
            tot_rural_n += o["n_parcels"]
            tot_rural_ac += o["total_acres"]
        print(
            f"map_{s:>3s} ({o['kind']:6s}): {o['n_parcels']:4d} parcels  {o['total_acres']:7.1f} ac  "
            f"px/ft={o['px_per_ft']:.4f}  rej={o['rejected']}",
            flush=True,
        )
    print(f"RURAL TOTAL: {int(tot_rural_n)} parcels, {tot_rural_ac:.1f} ac (roll = 17,289.5 ac, town = 25,940.9 ac)", flush=True)


if __name__ == "__main__":
    main()
