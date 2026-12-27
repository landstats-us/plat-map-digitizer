"""Stage 2: vectorize all 19 Medway tax-map sheets from crisp raw 1-bit scans (5104x3300).

Scales:
  * Map 1  (overview, ~1"=2000' reduced): ~0.0715 px/ft
  * Maps 2-11 (rural,  1"=400'  reduced): ~0.3333 px/ft
  * Maps 12-19 (village, 1"=200' reduced): ~0.6667 px/ft

Outputs per sheet:
  * data/medway/work/map_<s>.polys.json
  * data/medway/work/map_<s>.lines2x.png   (for fast chamfer georeferencing)
  * qa/medway/vectorize/map_<s>.poly.png  (when --dbg)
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


def initial_px_per_ft(sheet: str, frame_w: float) -> float:
    kind = C.SHEETS[sheet]["kind"]
    # Standard frame width is ~3880 px; slight scan-zoom factor for sheets 1/8/10/11/18
    zoom = frame_w / 3880.0 if frame_w > 3000 else 1.0
    if kind == "overview":
        return 0.0712 * zoom
    elif kind == "rural":
        return 0.3333 * zoom
    else:
        return 0.6665 * zoom


def detect_raw_frame_quad(gray: np.ndarray):
    """Detect inner safe polygon of the outer black rectangular neatline on a raw scan."""
    h, w = gray.shape
    dark = (gray < 140)

    def fit_line(pts, axis):
        if len(pts) < 4:
            return 0.0, 0.0
        a = np.array(pts, dtype=np.float64)
        x, y = (a[:, 0], a[:, 1]) if axis == "h" else (a[:, 1], a[:, 0])
        m, b = np.polyfit(x, y, 1)
        for _ in range(3):
            r = np.abs(y - (m * x + b))
            keep = r <= max(3.0, np.percentile(r, 70))
            if keep.sum() < 4:
                break
            m, b = np.polyfit(x[keep], y[keep], 1)
        return float(m), float(b)

    top_pts, bot_pts, left_pts, right_pts = [], [], [], []
    for fx in np.linspace(0.30, 0.86, 20):
        cx = int(w * fx)
        yt = np.where(dark[:int(h * 0.08), cx])[0]
        yt = yt[yt > 10]
        if len(yt):
            top_pts.append((cx, float(yt[0])))
        yb = np.where(dark[int(h * 0.92):h - 10, cx])[0] + int(h * 0.92)
        if len(yb):
            bot_pts.append((cx, float(yb[-1])))
    for fy in np.linspace(0.16, 0.84, 20):
        cy = int(h * fy)
        xl = np.where(dark[cy, int(w * 0.16):int(w * 0.30)])[0] + int(w * 0.16)
        if len(xl):
            left_pts.append((float(xl[0]), cy))
        xr = np.where(dark[cy, int(w * 0.92):w - 10])[0] + int(w * 0.92)
        if len(xr):
            right_pts.append((float(xr[-1]), cy))

    mt, bt = fit_line(top_pts, "h")
    mb, bb = fit_line(bot_pts, "h")
    ml, bl = fit_line(left_pts, "v")
    mr, br = fit_line(right_pts, "v")

    # Intersect lines to get 4 corners
    def inter(mh, bh, mv, bv):
        denom = 1.0 - mh * mv
        y = (mh * bv + bh) / denom
        x = mv * y + bv
        return [float(x), float(y)]

    tl = inter(mt, bt, ml, bl)
    tr = inter(mt, bt, mr, br)
    br_pt = inter(mb, bb, mr, br)
    bl_pt = inter(mb, bb, ml, bl)
    fw = 0.5 * ((tr[0] - tl[0]) + (br_pt[0] - bl_pt[0]))
    fh = 0.5 * ((bl_pt[1] - tl[1]) + (br_pt[1] - tr[1]))
    x0 = int(max(tl[0], bl_pt[0]) + 4)
    x1 = int(min(tr[0], br_pt[0]) - 4)
    y0 = int(max(tl[1], tr[1]) + 4)
    y1 = int(min(bl_pt[1], br_pt[1]) - 4)
    x0 = max(500, min(x0, 1500))
    x1 = max(4500, min(x1, w - 5))
    y0 = max(10, min(y0, 250))
    y1 = max(3000, min(y1, h - 5))
    # Map 10's lot 10-1 touches the top neatline; keep the frame edge closed only when needed
    return [x0, y0, x1, y1], float(fw), float(fh)


def _bridge_match_dashes(line_ink: np.ndarray, lbl: np.ndarray, stats: np.ndarray,
                         areas: np.ndarray, max_dim: np.ndarray,
                         ext_px: float = 28.0, min_long: float = 12.0,
                         max_short: float = 6.5, min_ratio: float = 2.6) -> np.ndarray:
    """Seal Sewall long-dash--short-dash--long-dash match lines: keep any thin dash
    whose BOTH extended endpoints hit an existing wall line within ext_px."""
    H, W = line_ink.shape
    out = np.zeros_like(line_ink)
    cand_ids = np.where((areas >= 12) & (areas <= 2000) & (max_dim >= min_long) & (max_dim <= 200))[0]
    for cid in cand_ids:
        if cid == 0:
            continue
        bx = int(stats[cid, cv2.CC_STAT_LEFT])
        by = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        sub = (lbl[by:by + bh, bx:bx + bw] == cid)
        ys, xs = np.where(sub)
        if len(xs) < 8:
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


def _bridge_dashes(ink: np.ndarray, lbl: np.ndarray, stats: np.ndarray,
                   areas: np.ndarray, max_dim: np.ndarray, ext_px: float,
                   min_long: float, max_short: float, min_ratio: float,
                   collinear_dist_px: float = 200.0, max_perp_px: float = 9.0,
                   min_cos: float = 0.96) -> np.ndarray:
    """Bridge collinear thin dashes (match lines, dashed lot dividers, ROWs)."""
    dash_canvas = np.zeros_like(ink)
    dash_ids = np.where((areas >= 14) & (areas <= 3500) & (max_dim >= min_long) & (max_dim <= 400))[0]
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
        if len(xs) < 8:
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
                if float(np.linalg.norm(best_pair[0] - best_pair[1])) <= ext_px * 2.2:
                    p1, p2 = best_pair
                    cv2.line(dash_canvas, (int(round(p1[0])), int(round(p1[1]))),
                             (int(round(p2[0])), int(round(p2[1]))), 1, thickness=2)
    return dash_canvas


# Manual seam closures (raw image px) verified on pixel-grid crops for dashed match lines / faint scans.
SEAM_CLOSURES: dict[str, list[tuple[tuple[int, int], tuple[int, int]]]] = {
    "6": [
        # North dashed match line closing lots 6-26..6-19
        ((1860, 262), (3460, 182)),
        # North border of lot 6-17 (note hatched NE edge)
        ((3550, 100), (4645, 360)),
        # South dashed match line closing lots 6-9, 6-10, 6-16
        ((2140, 2892), (3170, 2705)),
        ((3170, 2705), (3680, 2515)),
        ((3680, 2515), (4160, 2600)),
        ((4160, 2600), (4650, 2820)),
    ],
    "9": [
        # East dashed match line separating 9-4, 9-5, 9-6 from Map 10
        ((4850, 695), (4810, 1810)),
        # Connect top-right of 9-4 and bottom-right of 9-6 cleanly
        ((3550, 1040), (4842, 1040)),
        ((3550, 1800), (4812, 1800)),
        # Close 9-6 (Gateway Inn, 61 ac) along east matchline and Rt 11/157
        ((4812, 1800), (4812, 2125)),
        ((4400, 2178), (4812, 2125)),
        ((4100, 1980), (4400, 2178)),
    ],
    "13": [
        # Close east edge of 13-68 into Map 14 match line
        ((4590, 2400), (4815, 2900)),
    ],
    "15": [
        # Close top-right edge of 15-53-1 along Hathaway Farm Rd
        ((4580, 110), (4800, 110)),
        ((4770, 60), (4810, 200)),
    ],
    "18": [
        # Close 18-4 (north & south faint lines + east edge x=3370)
        ((2850, 622), (3372, 610)),
        ((2867, 1048), (3370, 1044)),
        ((3371, 610), (3371, 1046)),
        # Close 18-5, 18-6, 18-8 horizontal & east lines
        ((2871, 1126), (3085, 1126)),
        ((2873, 1200), (3080, 1200)),
        ((2875, 1318), (3072, 1318)),
        ((2877, 1396), (3064, 1396)),
        ((3085, 1046), (3064, 1398)),
        # Close 18-1 and 18-3 south matchline & bottom edge
        ((2730, 2945), (3380, 2920)),
        ((3100, 2598), (3380, 2580)),
        ((2735, 2530), (2735, 2945)),
    ],
}


def vectorize_sheet(sheet: str, dbg: bool = False):
    C.ensure_dirs()
    path = C.raw_image_path(sheet)
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)

    nl, fw, fh = detect_raw_frame_quad(gray)
    x0, y0, x1, y1 = nl
    px_per_ft = initial_px_per_ft(sheet, fw)
    ft_per_px = 1.0 / px_per_ft
    kind = C.SHEETS[sheet]["kind"]

    face = gray[y0:y1, x0:x1]
    H, W = face.shape
    raw_ink = (face < C.INK_THRESH).astype(np.uint8)

    # Pre-close 1-2 px 1-bit scan breaks BEFORE connected-component filtering
    # so thin property lines never shatter into short text-sized fragments!
    ink = cv2.morphologyEx(raw_ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    areas = stats[:, cv2.CC_STAT_AREA]
    bws = stats[:, cv2.CC_STAT_WIDTH]
    bhs = stats[:, cv2.CC_STAT_HEIGHT]
    max_dim = np.maximum(bws, bhs)
    min_dim = np.maximum(1, np.minimum(bws, bhs))

    if kind == "village":
        keep_comp = (areas >= 450) | (max_dim >= 70) | ((max_dim >= 22) & (min_dim <= 9) & (max_dim / min_dim >= 3.2))
        close_k, rect_k = 7, 9
        dash_ext = 60.0
        min_area_ft2 = C.MIN_PARCEL_FT2_VILLAGE
        min_inradius_ft = 8.0
        road_sliver_hw_ft = 12.0
        road_narrow_hw_ft = 20.0
        road_narrow_compact = 0.22
        container_min = 4
        max_area_frac = 0.45
    elif kind == "rural":
        keep_comp = (areas >= 280) | (max_dim >= 50) | ((max_dim >= 16) & (min_dim <= 7) & (max_dim / min_dim >= 3.0))
        close_k, rect_k = 7, 9
        dash_ext = 65.0
        min_area_ft2 = C.MIN_PARCEL_FT2_RURAL
        min_inradius_ft = 9.0
        road_sliver_hw_ft = 16.0
        road_narrow_hw_ft = 32.0
        road_narrow_compact = 0.18
        container_min = 4
        max_area_frac = 0.45
    else:  # overview (Map 1)
        keep_comp = (areas >= 300) | (max_dim >= 55)
        close_k, rect_k = 5, 7
        dash_ext = 25.0
        min_area_ft2 = C.MIN_PARCEL_FT2_OVERVIEW
        min_inradius_ft = 35.0
        road_sliver_hw_ft = 0.0
        road_narrow_hw_ft = 0.0
        road_narrow_compact = 0.0
        container_min = 100
        max_area_frac = 0.65

    keep_comp[0] = False
    line_ink = keep_comp[lbl].astype(np.uint8)

    if kind != "overview":
        dash_canvas = _bridge_dashes(
            line_ink, lbl, stats, areas, max_dim,
            ext_px=dash_ext,
            min_long=14.0 if kind == "rural" else 20.0,
            max_short=8.5 if kind == "rural" else 9.5,
            min_ratio=2.8,
            collinear_dist_px=260.0 if kind == "rural" else 280.0,
            max_perp_px=9.0 if kind == "rural" else 11.0,
        )
        match_canvas = _bridge_match_dashes(
            line_ink, lbl, stats, areas, max_dim,
            ext_px=45.0 if kind == "rural" else 50.0,
            min_long=12.0 if kind == "rural" else 16.0,
            max_short=7.5 if kind == "rural" else 8.5,
            min_ratio=2.5,
        )
        combined = line_ink | dash_canvas | match_canvas
    else:
        combined = line_ink

    # Close map frame top border for Map 10 (10-1 touches y=y0 directly)
    if sheet == "10":
        combined[0:3, :] = 1

    for (ax, ay), (bx, by) in SEAM_CLOSURES.get(sheet, ()):
        cv2.line(combined, (ax - x0, ay - y0), (bx - x0, by - y0), 1, thickness=2)

    walls = (
        cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)))
        | cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (rect_k, 1)))
        | cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, rect_k)))
    )

    # Save 2x downsampled clean linework mask for georeferencing
    ds_h, ds_w = max(1, H // 2), max(1, W // 2)
    l_ds = cv2.resize(line_ink * 255, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(C.WORK_DIR, f"map_{sheet}.lines2x.png"), l_ds)

    bg = (walls == 0).astype(np.uint8)
    n_bg, lbl_bg, st_bg, _ = cv2.connectedComponentsWithStats(bg, 4)

    border_ids = set(np.unique(np.concatenate([
        lbl_bg[0, :], lbl_bg[-1, :], lbl_bg[:, 0], lbl_bg[:, -1]
    ])))
    border_ids.discard(0)

    min_area_px = int(min_area_ft2 * (px_per_ft ** 2))
    max_area_px = int(max_area_frac * H * W)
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
            eps = max(0.8, 0.0010 * cv2.arcLength(c, True))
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
        if kind != "overview" and (
            dmax_ft < road_sliver_hw_ft or (dmax_ft < road_narrow_hw_ft and compact < road_narrow_compact)
        ):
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

    if len(polys) > 1 and kind != "overview":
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
            if cnt >= container_min:
                rej["container"] += 1
            else:
                keep.append(polys[gi])
        polys = keep

    out = {
        "sheet": sheet,
        "kind": kind,
        "image_wh": [int(gray.shape[1]), int(gray.shape[0])],
        "neatline_px": nl,
        "frame_wh": [round(fw, 1), round(fh, 1)],
        "px_per_ft": round(px_per_ft, 6),
        "ft_per_px": round(ft_per_px, 6),
        "n_parcels": len(polys),
        "total_acres": round(sum(p["area_acres_scale"] for p in polys), 1),
        "rejected": rej,
        "parcels": polys,
    }
    with open(os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json"), "w") as f:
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
    results = {}
    if len(sheets) > 1:
        import multiprocessing as mp
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(4, len(sheets)), mp_context=mp.get_context("spawn")) as ex:
            futs = {ex.submit(vectorize_sheet, s, dbg): s for s in sheets}
            for fut in concurrent.futures.as_completed(futs):
                s = futs[fut]
                results[s] = fut.result()
    else:
        for s in sheets:
            results[s] = vectorize_sheet(s, dbg=dbg)

    for s in sheets:
        o = results[s]
        print(
            f"map_{s:>2s} ({o['kind']:8s}): {o['n_parcels']:4d} polys  {o['total_acres']:8.1f} ac  "
            f"px/ft={o['px_per_ft']:.4f}  nl={o['neatline_px']}  rej={o['rejected']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
