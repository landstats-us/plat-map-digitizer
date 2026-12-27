"""Stage 2: vectorize all 13 Wellington, ME SLF tax-map sheets from upright native 1-bit PNGs.

Outputs per sheet:
  * data/wellington/work/map_<s>.polys.json
  * data/wellington/work/map_<s>.lines2x.png   (for chamfer georeferencing)
  * qa/wellington/vectorize/map_<s>.poly.png    (when --dbg)
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import sys

import cv2
import numpy as np
from scipy import ndimage
from shapely import STRtree
from shapely.geometry import Point, Polygon
from shapely.prepared import prep

import config as C


# Manual seam closures in FULL native image pixels ((ax, ay), (bx, by))
# Verified directly on qa/wellington/vectorize/grid_*.png overlays.
SEAM_CLOSURES: dict[str, list[tuple[tuple[int, int], tuple[int, int]]]] = {
    "1": [
        # Lot 13 top horizontal edge & east seam along Rt 154
        ((3420, 1935), (4545, 1945)),
        ((4528, 1910), (4528, 2780)),
        ((4200, 2750), (4545, 2755)),
        # Lot 23 (Part of Map 2 Lot 4) dashed east edge + south town line
        ((5640, 1380), (5640, 4220)),
        ((5290, 4220), (5640, 4220)),
        ((5400, 1380), (5640, 1380)),
    ],
    "2": [
        ((1140, 1180), (1140, 4200)),
        ((1140, 4200), (1600, 4200)),
        ((1140, 1180), (1625, 1180)),
        ((1625, 1180), (1625, 535)),
        ((1140, 2740), (3160, 2740)),
        ((2160, 3440), (3170, 3440)),
        ((3170, 3440), (3170, 4170)),
        ((3130, 1120), (3505, 1120)),
        ((3470, 1120), (3470, 620)),
        ((4200, 540), (5380, 540)),
        ((5380, 540), (5380, 2660)),
    ],
    "3": [
        ((3400, 1270), (3820, 1270)),
        ((3400, 1270), (3400, 2480)),
        ((4120, 1350), (4800, 1350)),
        ((4800, 1350), (4800, 2450)),
        ((4800, 2450), (5580, 2440)),
        ((4800, 1350), (6100, 1350)),
    ],
    "4": [
        ((5500, 2000), (5500, 2500)),
        ((5300, 2500), (5500, 2500)),
    ],
    "5": [
        ((2400, 1005), (3465, 1005)),
        ((4570, 250), (5755, 250)),
        ((4570, 250), (4570, 995)),
        ((5755, 250), (5755, 1950)),
        ((5740, 1850), (5740, 4240)),
        ((4280, 4240), (5740, 4240)),
    ],
    "6": [
        ((1090, 725), (4190, 785)),
        ((4190, 785), (4700, 750)),
        ((1090, 725), (1030, 4120)),
        ((1030, 4120), (5800, 4120)),
        ((4190, 785), (4180, 4120)),
        ((1070, 1135), (2135, 1135)),
        ((2135, 1135), (2135, 1800)),
        ((4950, 2320), (5310, 2320)),
        ((4950, 2320), (4950, 2560)),
        ((4720, 2560), (4950, 2560)),
        ((4720, 2560), (4720, 2670)),
        ((4720, 2670), (5060, 2670)),
        ((5060, 2670), (5100, 3070)),
        ((5100, 3070), (5600, 2940)),
        ((5310, 2320), (5580, 2940)),
    ],
    "7": [
        # Lot 4 & 4-6 top dashed match line
        ((1380, 510), (2590, 510)),
        ((2340, 330), (2590, 330)),
        ((2590, 330), (2590, 520)),
        ((2000, 730), (2340, 330)),
        # Lot 14 top dashed match line (wider span to close seam)
        ((3950, 510), (4850, 510)),
        # Lot 19 top/right tiny gap
        ((5490, 1465), (5735, 1465)),
        ((5735, 1465), (5735, 1625)),
        # Lot 28 east dashed line
        ((5735, 2530), (5735, 3270)),
    ],
    "8": [
        # Part of Map 7 Lot 28 west/bottom/top dashed match lines (exact measured x=1185, y=4200, lot1 SW x=2062)
        ((1185, 2740), (1185, 4200)),
        ((1185, 4200), (2075, 4200)),
        ((1185, 2740), (2260, 2740)),
        ((2062, 3680), (2062, 4205)),
        # P/O Map 5 Lot 11 small box bottom right
        ((5030, 3355), (5475, 3355)),
        ((5030, 3355), (5030, 3560)),
        ((5030, 3560), (5475, 3560)),
        ((5475, 3355), (5475, 3560)),
    ],
    "9": [
        ((1030, 4520), (5700, 4520)),
        ((5700, 3000), (5700, 4520)),
        ((1030, 4200), (1030, 4520)),
        ((4400, 3410), (4520, 3410)),
        ((4400, 3410), (4400, 3540)),
        ((4400, 3540), (4520, 3540)),
        ((4520, 3410), (4520, 3540)),
        ((3940, 4520), (4540, 4520)),
    ],
    "10": [
        # Lot 1 west/bottom/top edges
        ((1035, 1860), (1035, 4120)),
        ((1035, 4120), (1600, 4120)),
        ((1035, 1860), (1440, 1860)),
        # Lot 17 giant east, north (Kingsbury), and south dashed match lines
        ((3120, 725), (5415, 725)),
        ((5415, 725), (5405, 4180)),
        ((3250, 4180), (5405, 4180)),
    ],
    "11": [
        # Lot 1-1 dashed north/east/south edges
        ((2140, 2965), (3190, 2965)),
        ((3190, 2965), (3190, 3985)),
        ((2140, 3985), (3190, 3985)),
        # Giant Part of Map 10 Lot 17 north (Kingsbury), west (x=1035), east (x=5474), and stepped south match lines
        ((1035, 543), (5474, 500)),
        ((1035, 543), (1035, 3005)),
        ((5474, 500), (5405, 4010)),
        ((3190, 3435), (4220, 3435)),
        ((4220, 3435), (4220, 4010)),
        ((4220, 4010), (5405, 4010)),
    ],
    "12": [
        # Lot 20-3 west/north/south dashed edges
        ((3015, 395), (3115, 1745)),
        ((3015, 395), (3425, 395)),
        ((3115, 1745), (3435, 1745)),
        # Part of Map 10 Lot 17 west dashed match line & south line
        ((1100, 405), (970, 3910)),
        ((970, 3910), (3010, 3910)),
    ],
}


def _bridge_dashes(
    ink: np.ndarray,
    lbl: np.ndarray,
    stats: np.ndarray,
    areas: np.ndarray,
    max_dim: np.ndarray,
    ext_px: float,
    min_long: float,
    max_short: float,
    min_ratio: float,
    collinear_dist_px: float = 240.0,
    max_perp_px: float = 9.0,
    min_cos: float = 0.96,
) -> np.ndarray:
    """Bridge collinear thin dashes (dashed roads, match lines, dashed lot lines)."""
    dash_canvas = np.zeros_like(ink)
    dash_ids = np.where((areas >= 12) & (areas <= 3500) & (max_dim >= min_long) & (max_dim <= 420))[0]
    segs = []
    for cid in dash_ids:
        if cid == 0:
            continue
        bx = int(stats[cid, cv2.CC_STAT_LEFT])
        by = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        sub = lbl[by : by + bh, bx : bx + bw] == cid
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
        for cid, c_abs, u, pa, pb, _long_s, bx, by, bw, bh in segs:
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
            sub = lbl[by : by + bh, bx : bx + bw] == cid
            dash_canvas[by : by + bh, bx : bx + bw][sub] = 1
            for j in hits:
                best_pair = min(
                    [(pa, segs[j][3]), (pa, segs[j][4]), (pb, segs[j][3]), (pb, segs[j][4])],
                    key=lambda ab: np.linalg.norm(ab[0] - ab[1]),
                )
                if float(np.linalg.norm(best_pair[0] - best_pair[1])) <= ext_px * 2.2:
                    p1, p2 = best_pair
                    cv2.line(
                        dash_canvas,
                        (int(round(p1[0])), int(round(p1[1]))),
                        (int(round(p2[0])), int(round(p2[1]))),
                        1,
                        thickness=2,
                    )
    return dash_canvas


def _bridge_match_dashes(
    line_ink: np.ndarray,
    lbl: np.ndarray,
    stats: np.ndarray,
    areas: np.ndarray,
    max_dim: np.ndarray,
    ext_px: float = 48.0,
    min_long: float = 12.0,
    max_short: float = 8.0,
    min_ratio: float = 2.4,
) -> np.ndarray:
    """Seal dash segments whose BOTH extended endpoints hit existing wall ink."""
    H, W = line_ink.shape
    out = np.zeros_like(line_ink)
    cand_ids = np.where((areas >= 12) & (areas <= 2500) & (max_dim >= min_long) & (max_dim <= 260))[0]
    for cid in cand_ids:
        if cid == 0:
            continue
        bx = int(stats[cid, cv2.CC_STAT_LEFT])
        by = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        sub = lbl[by : by + bh, bx : bx + bw] == cid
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
                if 2 <= px < W - 2 and 2 <= py < H - 2 and line_ink[py - 2 : py + 3, px - 2 : px + 3].any():
                    hit_a = (px, py)
            if hit_b is None:
                px, py = int(round(pb[0] + u[0] * d)), int(round(pb[1] + u[1] * d))
                if 2 <= px < W - 2 and 2 <= py < H - 2 and line_ink[py - 2 : py + 3, px - 2 : px + 3].any():
                    hit_b = (px, py)
            if hit_a is not None and hit_b is not None:
                break
        if hit_a is not None and hit_b is not None:
            out[by : by + bh, bx : bx + bw][sub] = 1
            cv2.line(out, (int(round(pa[0])), int(round(pa[1]))), hit_a, 1, thickness=2)
            cv2.line(out, (int(round(pb[0])), int(round(pb[1]))), hit_b, 1, thickness=2)
    return out


def vectorize_sheet(sheet: str, meta_all: dict, dbg: bool = False) -> dict:
    C.ensure_dirs()
    m = meta_all[sheet]
    img_path = os.path.join(C.WORK_DIR, f"map_{sheet}.png")
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(img_path)

    H_full, W_full = gray.shape
    # Crop strictly inside neatline so title block & outer thick border are excluded
    x0 = max(0, int(m["frame_l"]) + 28)
    y0 = max(0, int(m["frame_t"]) + 28)
    x1 = min(W_full, int(m["title_div_x"]) - 28)
    y1 = min(H_full, int(m["frame_b"]) - 28)
    face = gray[y0:y1, x0:x1]
    H, W = face.shape

    kind = C.SHEETS[sheet]["kind"]
    px_per_ft = float(m["px_per_ft"])
    if px_per_ft <= 0:
        px_per_ft = 2.02 if kind == "village" else 0.404
    ft_per_px = 1.0 / px_per_ft

    raw_ink = (face < 128).astype(np.uint8)
    # Close tiny 1-2 px scan breaks BEFORE connected-component filtering
    ink = cv2.morphologyEx(raw_ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    areas = stats[:, cv2.CC_STAT_AREA]
    bws = stats[:, cv2.CC_STAT_WIDTH]
    bhs = stats[:, cv2.CC_STAT_HEIGHT]
    max_dim = np.maximum(bws, bhs)
    min_dim = np.maximum(1, np.minimum(bws, bhs))

    if kind == "village":
        keep_comp = (areas >= 400) | (max_dim >= 75) | ((max_dim >= 22) & (min_dim <= 9) & (max_dim / min_dim >= 3.0))
        close_k, rect_k = 7, 9
        dash_ext = 65.0
        min_area_ft2 = 1500.0
        min_inradius_ft = 10.0
        road_sliver_hw_ft = 14.0
        road_narrow_hw_ft = 26.0
        road_narrow_compact = 0.22
        container_min = 4
        max_area_frac = 0.45
    else:
        keep_comp = (areas >= 280) | (max_dim >= 55) | ((max_dim >= 16) & (min_dim <= 8) & (max_dim / min_dim >= 2.8))
        close_k, rect_k = 7, 9
        dash_ext = 70.0
        min_area_ft2 = 3000.0
        min_inradius_ft = 10.0
        road_sliver_hw_ft = 15.0
        road_narrow_hw_ft = 28.0
        road_narrow_compact = 0.16
        container_min = 4
        max_area_frac = 0.70  # Map 11 lot 10-17 covers ~55% of the sheet!

    keep_comp[0] = False
    line_ink = keep_comp[lbl].astype(np.uint8)

    dash_canvas = _bridge_dashes(
        line_ink, lbl, stats, areas, max_dim,
        ext_px=dash_ext,
        min_long=14.0 if kind == "rural" else 20.0,
        max_short=8.5 if kind == "rural" else 10.0,
        min_ratio=2.6,
        collinear_dist_px=260.0 if kind == "rural" else 300.0,
        max_perp_px=9.0 if kind == "rural" else 11.0,
    )
    match_canvas = _bridge_match_dashes(
        line_ink, lbl, stats, areas, max_dim,
        ext_px=55.0 if kind == "rural" else 60.0,
        min_long=12.0 if kind == "rural" else 16.0,
        max_short=8.0 if kind == "rural" else 9.0,
        min_ratio=2.4,
    )
    combined = line_ink | dash_canvas | match_canvas

    for (ax, ay), (bx, by) in SEAM_CLOSURES.get(sheet, ()):
        cv2.line(combined, (ax - x0, ay - y0), (bx - x0, by - y0), 1, thickness=3)

    walls = (
        cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)))
        | cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (rect_k, 1)))
        | cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, rect_k)))
    )

    # Save 2x downsampled linework for fast chamfer georeferencing
    l_ds = cv2.resize(line_ink * 255, (max(1, W // 2), max(1, H // 2)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(C.WORK_DIR, f"map_{sheet}.lines2x.png"), l_ds)

    bg = (walls == 0).astype(np.uint8)
    n_bg, lbl_bg, st_bg, _ = cv2.connectedComponentsWithStats(bg, 4)
    border_ids = set(
        np.unique(np.concatenate([lbl_bg[0, :], lbl_bg[-1, :], lbl_bg[:, 0], lbl_bg[:, -1]]))
    )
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
            eps = max(0.8, 0.0008 * cv2.arcLength(c, True))
            return cv2.approxPolyDP(c, eps, True).reshape(-1, 2) + [ox2 + x0, oy2 + y0]

        outers = [m_idx for m_idx in range(len(cnts)) if hier[m_idx][3] == -1]
        oi = max(outers, key=lambda m_idx: cv2.contourArea(cnts[m_idx]))
        ext = simp(cnts[oi])
        if len(ext) < 3:
            rej["degenerate"] += 1
            continue
        holes = []
        m_idx = hier[oi][2]
        min_hole_px = 4500.0 if kind == "rural" else 2500.0
        while m_idx != -1:
            if cv2.contourArea(cnts[m_idx]) > min_hole_px:
                h_pts = simp(cnts[m_idx])
                if len(h_pts) >= 3:
                    holes.append(h_pts.tolist())
            m_idx = hier[m_idx][0]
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

    # Drop accidental outer container polygons (containing >= container_min other polygons)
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
            if cnt >= container_min:
                rej["container"] += 1
            else:
                keep.append(polys[gi])
        polys = keep

    out = {
        "sheet": sheet,
        "kind": kind,
        "image_wh": [int(W_full), int(H_full)],
        "neatline_px": [x0, y0, x1, y1],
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
                cv2.fillPoly(overlay, [np.array(hr, np.int32) - np.array([x0, y0])], (255, 255, 255))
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


def main() -> None:
    cv2.setNumThreads(2)
    with open(C.SHEET_META_JSON) as f:
        meta_all = json.load(f)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dbg = "--dbg" in sys.argv
    sheets = args or sorted(C.SHEETS, key=lambda k: int(k))
    results = {}
    if len(sheets) > 1:
        import multiprocessing as mp

        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(4, len(sheets)), mp_context=mp.get_context("spawn")
        ) as ex:
            futs = {ex.submit(vectorize_sheet, s, meta_all, dbg): s for s in sheets}
            for fut in concurrent.futures.as_completed(futs):
                s = futs[fut]
                results[s] = fut.result()
    else:
        for s in sheets:
            results[s] = vectorize_sheet(s, meta_all, dbg=dbg)
    for s in sheets:
        o = results[s]
        print(
            f"map_{s:>2s} ({o['kind']:7s}): {o['n_parcels']:4d} polys  {o['total_acres']:8.1f} ac  "
            f"px/ft={o['px_per_ft']:.4f}  rej={o['rejected']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
