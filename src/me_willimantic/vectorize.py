"""Stage 2: vectorize all 27 Willimantic tax-map sheets (Maps 1-18 rural 1"=400', Maps 19-27 detail 1"=200').

Tuned for clean 1990 James W. Sewall 1-bit CCITT scans:
  * Orientation-invariant (minAreaRect) thin-stroke detection keeps diagonal dashed
    shorelines, double-dashed private roads, and match lines at any angle.
  * Mutual-facing collinear/gentle-curve dash bridging seals dash-dot-dash Sebec Lake
    shorelines (including across frontage gaps like '160(S)') and sheet-edge match lines.
  * Two-ended wall bridging seals short match-line dashes meeting solid lot dividers.

Outputs per sheet:
  * data/willimantic/work/map_<s>.polys.json
  * data/willimantic/work/map_<s>.lines4x.png
  * qa/willimantic/vectorize/map_<s>.poly.png  (when --dbg)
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

cv2.setNumThreads(1)


def _extract_thin_segments(lbl: np.ndarray, stats: np.ndarray, areas: np.ndarray,
                           max_dim: np.ndarray, min_long: float = 20.0,
                           max_long: float = 480.0, max_short: float = 11.5,
                           min_ratio: float = 2.3, max_avg_w: float = 7.0):
    """Orientation-invariant extractor for thin straight drafted dashes at ANY angle."""
    cand_ids = np.where(
        (areas >= 18) & (areas <= 5000) & (max_dim >= min_long * 0.72) & (max_dim <= max_long)
    )[0]
    segs = []
    for cid in cand_ids:
        if cid == 0:
            continue
        bx = int(stats[cid, cv2.CC_STAT_LEFT])
        by = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        area = int(areas[cid])
        # Quick prefilter on bbox area vs ink area isn't safe for diagonals; use minAreaRect
        sub = (lbl[by:by + bh, bx:bx + bw] == cid)
        ys, xs = np.where(sub)
        if len(xs) < 12:
            continue
        pts = np.column_stack([xs, ys]).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        long_s, short_s = max(rw, rh), max(1.0, min(rw, rh))
        if long_s < min_long or short_s > max_short or (long_s / short_s) < min_ratio:
            continue
        if (area / long_s) > max_avg_w:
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
    return segs


def _bridge_dashes_and_walls(line_ink: np.ndarray, lbl: np.ndarray, segs: list,
                             max_gap_dash: float, max_gap_wall: float,
                             max_perp_px: float, min_cos: float,
                             max_curve_gap: float = 105.0, min_curve_cos: float = 0.80) -> np.ndarray:
    """Bridge thin dashes to collinear/gently-curving neighboring dashes AND to solid walls."""
    H, W = line_ink.shape
    out = np.zeros_like(line_ink)
    if not segs:
        return out

    centers = np.array([s[1] for s in segs], dtype=np.float64)
    dirs = np.array([s[2] for s in segs], dtype=np.float64)
    end_a = np.array([s[3] for s in segs], dtype=np.float64)
    end_b = np.array([s[4] for s in segs], dtype=np.float64)
    kept_flags = [False] * len(segs)

    # 1. Pairwise dash-to-dash bridging (using endpoint distance & mutual-facing alignment)
    for i, (cid, c_abs, u, pa, pb, long_s, bx, by, bw, bh) in enumerate(segs):
        dvec = centers - c_abs
        cdist = np.linalg.norm(dvec, axis=1)
        cand = np.where((cdist > 1.0) & (cdist <= max_gap_dash + 280.0))[0]
        if len(cand) == 0:
            continue
        cos_u = np.abs(dirs[cand] @ u)
        for j, cu in zip(cand.tolist(), cos_u.tolist()):
            if j <= i or cu < min_curve_cos:
                continue
            # Closest endpoint pair
            pairs = (
                (pa, end_a[j], -u, -dirs[j]),
                (pa, end_b[j], -u, dirs[j]),
                (pb, end_a[j], u, -dirs[j]),
                (pb, end_b[j], u, dirs[j]),
            )
            p1, p2, d1, d2 = min(pairs, key=lambda t: float(np.linalg.norm(t[0] - t[1])))
            gap = float(np.linalg.norm(p2 - p1))
            if gap > max_gap_dash:
                continue
            if gap < 1e-3:
                connect = True
            else:
                v = (p2 - p1) / gap
                # Perpendicular offset from ray d1 and ray d2
                a1 = float(v @ d1)
                a2 = float((-v) @ d2)
                if cu >= min_cos:
                    perp = abs((p2[0] - p1[0]) * (-d1[1]) + (p2[1] - p1[1]) * d1[0])
                    connect = (a1 >= 0.85 and a2 >= 0.85 and perp <= max_perp_px)
                else:
                    # Gentle shoreline curve (e.g. Sebec Lake dash-dot-dash & frontage label gap)
                    connect = (gap <= max_curve_gap and a1 >= 0.78 and a2 >= 0.78)
            if connect:
                kept_flags[i] = True
                kept_flags[j] = True
                cv2.line(out, (int(round(p1[0])), int(round(p1[1]))),
                         (int(round(p2[0])), int(round(p2[1]))), 1, thickness=3)

    # 2. Extend each kept (or wall-facing) dash endpoint to hit nearby solid wall ink
    for i, (cid, c_abs, u, pa, pb, long_s, bx, by, bw, bh) in enumerate(segs):
        hit_a = hit_b = None
        lim = int(max_gap_wall)
        for d in range(2, lim + 1):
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
        if kept_flags[i]:
            sub = (lbl[by:by + bh, bx:bx + bw] == cid)
            out[by:by + bh, bx:bx + bw][sub] = 1
            if hit_a is not None:
                cv2.line(out, (int(round(pa[0])), int(round(pa[1]))), hit_a, 1, thickness=3)
            if hit_b is not None:
                cv2.line(out, (int(round(pb[0])), int(round(pb[1]))), hit_b, 1, thickness=3)
        elif hit_a is not None and hit_b is not None:
            sub = (lbl[by:by + bh, bx:bx + bw] == cid)
            out[by:by + bh, bx:bx + bw][sub] = 1
            cv2.line(out, (int(round(pa[0])), int(round(pa[1]))), hit_a, 1, thickness=3)
            cv2.line(out, (int(round(pb[0])), int(round(pb[1]))), hit_b, 1, thickness=3)
    return out


# Visually verified seam/match-line closures (full-image px) for any stubborn gaps
SEAM_CLOSURES: dict[str, list[tuple[tuple[int, int], tuple[int, int]]]] = {}


def vectorize_sheet(sheet: str, cal: dict, dbg: bool = False):
    cv2.setNumThreads(1)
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

    face = gray[y0:y1, x0:x1]
    H, W = face.shape
    ink = (face < C.INK_THRESH).astype(np.uint8)

    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    areas = stats[:, cv2.CC_STAT_AREA]
    bws = stats[:, cv2.CC_STAT_WIDTH]
    bhs = stats[:, cv2.CC_STAT_HEIGHT]
    max_dim = np.maximum(bws, bhs)

    if is_detail:
        keep_solid = (areas >= 1800) | (max_dim >= 120)
        close_k = 21
        rect_k = 23
        min_area_ft2 = C.MIN_PARCEL_FT2_DETAIL
        min_inradius_ft = 10.0
        road_sliver_hw_ft = 14.0
        road_narrow_hw_ft = 22.0
        road_narrow_compact = 0.24
        segs = _extract_thin_segments(lbl, stats, areas, max_dim,
                                      min_long=20.0, max_short=18.0, min_ratio=2.0, max_avg_w=9.5)
        bridge_kw = dict(max_gap_dash=245.0, max_gap_wall=155.0, max_perp_px=26.0,
                         min_cos=0.85, max_curve_gap=215.0, min_curve_cos=0.62)
    else:
        keep_solid = (areas >= 1200) | (max_dim >= 100)
        close_k = 7
        rect_k = 9
        min_area_ft2 = C.MIN_PARCEL_FT2_RURAL
        min_inradius_ft = 12.0
        road_sliver_hw_ft = 18.0
        road_narrow_hw_ft = 38.0
        road_narrow_compact = 0.20
        segs = _extract_thin_segments(lbl, stats, areas, max_dim,
                                      min_long=20.0, max_short=11.5, min_ratio=2.2, max_avg_w=6.8)
        bridge_kw = dict(max_gap_dash=195.0, max_gap_wall=115.0, max_perp_px=15.0,
                         min_cos=0.92, max_curve_gap=150.0, min_curve_cos=0.78)

    keep_solid[0] = False
    line_ink = keep_solid[lbl].astype(np.uint8)
    bridge_canvas = _bridge_dashes_and_walls(line_ink, lbl, segs, **bridge_kw)

    combined = line_ink | bridge_canvas
    # Auto-close straight outer sheet-cut match-line box on rural maps (where P/O lots
    # terminate on the unframed rectangular sheet edge).
    if not is_detail:
        # Exclude corner L-crop marks (~150px, tiny area) when fitting outer sheet-cut rectangle
        frame_keep = (areas >= 1200) | (max_dim >= 450)
        frame_keep[0] = False
        frame_ink = frame_keep[lbl]
        ly, lx = np.where(frame_ink)
        if len(lx) > 0:
            rx0, rx1 = int(lx.min()), int(lx.max())
            ry0, ry1 = int(ly.min()), int(ly.max())
            if rx1 - rx0 > 500 and ry1 - ry0 > 200:
                cv2.rectangle(combined, (rx0, ry0), (rx1, ry1), 1, thickness=2)
    for (ax, ay), (bx, by) in SEAM_CLOSURES.get(sheet, ()):
        cv2.line(combined, (ax - x0, ay - y0), (bx - x0, by - y0), 1, thickness=3)
    walls = (
        cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)))
        | cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (rect_k, 1)))
        | cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, rect_k)))
    )

    ds_h, ds_w = max(1, H // 4), max(1, W // 4)
    l_ds = cv2.resize(combined * 255, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(C.WORK_DIR, f"map_{sheet}.lines4x.png"), l_ds)

    bg = (walls == 0).astype(np.uint8)
    n_bg, lbl_bg, st_bg, _ = cv2.connectedComponentsWithStats(bg, 4)

    border_ids = set(np.unique(np.concatenate([
        lbl_bg[0, :], lbl_bg[-1, :], lbl_bg[:, 0], lbl_bg[:, -1]
    ])))
    border_ids.discard(0)

    min_area_px = int(min_area_ft2 * (px_per_ft ** 2))
    max_area_px = int(0.85 * H * W)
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
            eps = max(1.0, 0.0008 * cv2.arcLength(c, True))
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
            if cnt >= 4:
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
    cv2.setNumThreads(1)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dbg = "--dbg" in sys.argv
    sheets = args or C.ALL_SHEETS
    cal = json.load(open(os.path.join(C.WORK_DIR, "calibration.json")))
    results = {}
    if len(sheets) > 1:
        import multiprocessing as mp
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(2, len(sheets)), mp_context=mp.get_context("spawn")) as ex:
            futs = {ex.submit(vectorize_sheet, s, cal, dbg): s for s in sheets}
            for fut in concurrent.futures.as_completed(futs):
                s = futs[fut]
                results[s] = fut.result()
                o = results[s]
                print(
                    f"map_{s:>2s} ({o['kind']:6s}): {o['n_parcels']:4d} parcels  {o['total_acres']:7.1f} ac  "
                    f"px/ft={o['px_per_ft']:.4f}  rej={o['rejected']}",
                    flush=True,
                )
    else:
        for s in sheets:
            o = vectorize_sheet(s, cal, dbg=dbg)
            results[s] = o
            print(
                f"map_{s:>2s} ({o['kind']:6s}): {o['n_parcels']:4d} parcels  {o['total_acres']:7.1f} ac  "
                f"px/ft={o['px_per_ft']:.4f}  rej={o['rejected']}",
                flush=True,
            )

    if len(sheets) == len(C.ALL_SHEETS):
        tot_r_n = sum(results[s]["n_parcels"] for s in C.RURAL_SHEETS)
        tot_r_ac = sum(results[s]["total_acres"] for s in C.RURAL_SHEETS)
        tot_d_n = sum(results[s]["n_parcels"] for s in C.DETAIL_SHEETS)
        tot_d_ac = sum(results[s]["total_acres"] for s in C.DETAIL_SHEETS)
        print(f"RURAL (1-18): {tot_r_n} parcels, {tot_r_ac:.1f} ac (TIGER ALAND=27,636.9 ac)")
        print(f"DETAIL (19-27): {tot_d_n} parcels, {tot_d_ac:.1f} ac")


if __name__ == "__main__":
    main()
