"""Stage 2: vectorize all 27 Mattawamkeag tax-map sheets (Maps 1-17 urban 1"=100',
Maps 18-27 rural 1"=500').

Outputs per sheet:
  * data/mattawamkeag/work/map_<s>.polys.json
  * data/mattawamkeag/work/map_<s>.walls4x.png
  * data/mattawamkeag/work/map_<s>.lines4x.png
  * qa/mattawamkeag/vectorize/map_<s>.poly.png  (when --dbg)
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


def _bridge_match_dashes(line_ink: np.ndarray, lbl: np.ndarray, stats: np.ndarray,
                         areas: np.ndarray, max_dim: np.ndarray,
                         ext_px: float = 42.0, min_long: float = 16.0,
                         max_short: float = 8.0, min_ratio: float = 2.8) -> np.ndarray:
    """Seal thin dash segments whose BOTH extended endpoints hit an existing wall line."""
    H, W = line_ink.shape
    out = np.zeros_like(line_ink)
    cand_ids = np.where((areas >= 20) & (areas <= 3000) & (max_dim >= min_long) & (max_dim <= 240))[0]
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
                   collinear_dist_px: float = 280.0, max_perp_px: float = 12.0,
                   min_cos: float = 0.96) -> np.ndarray:
    """Bridge thin collinear dashes (match lines, dashed lot dividers, power lines) only
    when another dash lies collinearly nearby."""
    dash_canvas = np.zeros_like(ink)
    dash_ids = np.where((areas >= 25) & (areas <= 4500) & (max_dim >= min_long) & (max_dim <= 450))[0]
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


# Visually verified seam/match-line closures (full-image px) closing dashed town lines & M.L. edges
SEAM_CLOSURES: dict[str, list[tuple[tuple[int, int], tuple[int, int]]]] = {
    "18": [  # R-1: Winn line + U-1 edge for lots 1-8 (72 ac) and 7 (145 ac)
        ((3080, 6280), (7750, 6280)),
        ((3080, 5880), (3080, 6280)),
        ((7750, 5800), (7750, 6280)),
    ],
    "20": [  # R-3: Winn/Webster/Kingman lines for 20-2 (502 ac), 20-1 (1100 ac), 20-3 (234 ac), plus north R-4-1
        ((790, 6235), (8970, 6685)),
        ((790, 4200), (790, 6235)),
        ((790, 4200), (1050, 4200)),
        ((8970, 1750), (8970, 6685)),
        ((8800, 1800), (8970, 1800)),
        ((790, 305), (8970, 305)),
        ((790, 305), (790, 3300)),
        ((2775, 3400), (2795, 6500)),
    ],
    "21": [  # R-4: entire sheet (outside CP RR) is 21-1 (PENOBSCOT FOREST LLC, 8503.2 ac)
        ((690, 260), (8870, 260)),
        ((8870, 260), (8870, 6640)),
        ((690, 6640), (8870, 6640)),
        ((690, 260), (690, 6640)),
    ],
    "23": [  # R-6: close dashed U-14/U-13 cutout along Old Medway / Rt 157 for lots 7..15
        ((2160, 2480), (3080, 2290)),
        ((2160, 2480), (2420, 3290)),
        ((2420, 3290), (2640, 4120)),
    ],
    "24": [  # R-7: Molunkus line for 14A (135 ac), 4 (89 ac), 3 (16 ac); R-6/R-8 for 1 (127 ac)/1A
        ((1700, 420), (6560, 360)),
        ((1700, 420), (2180, 1280)),
        ((6560, 360), (6560, 670)),
        ((5700, 6465), (7880, 6465)),
        ((7880, 5600), (7880, 6465)),
    ],
    "25": [  # R-8: 25-13 (PRENTISS & CARLISLE, 2573 ac) Molunkus + M.L. R-9-13 / R-8-13
        ((2130, 420), (7450, 290)),
        ((2130, 420), (2220, 4800)),
        ((7380, 1700), (7410, 2650)),
        ((2220, 4700), (2350, 6660)),
        ((2350, 6660), (5860, 6660)),
        ((5800, 5020), (5860, 6660)),
        ((7350, 290), (7380, 2000)),
    ],
    "26": [  # R-9: Molunkus top line + M.L. R-8-13 left + R-4-1 bottom-right
        ((2380, 260), (7120, 260)),
        ((2430, 260), (2390, 2520)),
        ((7060, 260), (7060, 2100)),
        ((6000, 6580), (7100, 6580)),
        ((7060, 5500), (7060, 6580)),
        ((5730, 1480), (5810, 1480)),
        ((5850, 1100), (5850, 1400)),
        ((6220, 260), (6220, 520)),
    ],
    "27": [  # R-10: Macwahoc/Kingman lines for 26-3 (65 ac), 26-2 (565 ac), and 21-1
        ((740, 200), (8920, 200)),
        ((8920, 200), (8920, 6580)),
        ((740, 6580), (8920, 6580)),
        ((740, 200), (740, 6580)),
        ((5545, 200), (5545, 1110)),
        ((5545, 1085), (7220, 1085)),
        ((7220, 200), (7220, 1085)),
        ((5545, 3585), (8920, 3585)),
    ],
}


def vectorize_sheet(sheet: str, cal: dict, dbg: bool = False):
    C.ensure_dirs()
    path = C.image_path(sheet)
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)

    sc = cal["sheets"][sheet]
    x0, y0, x1, y1 = sc["neatline_px"]
    px_per_ft = float(sc["nominal_px_per_ft"])
    ft_per_px = 1.0 / px_per_ft
    is_urban = (C.SHEETS[sheet]["kind"] == "urban")

    face = gray[y0:y1, x0:x1]
    H, W = face.shape
    ink = (face < C.INK_THRESH).astype(np.uint8)

    # Erase isolated north arrow component (without touching crossing parcel lines)
    na = sc.get("north_arrow")
    if na:
        nbx, nby, nbw, nbh = na["bbox_px"]
        ax0, ay0 = max(0, nbx - x0 - 4), max(0, nby - y0 - 4)
        ax1, ay1 = min(W, nbx - x0 + nbw + 4), min(H, nby - y0 + nbh + 4)
        if ax1 > ax0 and ay1 > ay0:
            sub_ink = ink[ay0:ay1, ax0:ax1]
            na_n, na_lbl, na_st, _ = cv2.connectedComponentsWithStats(sub_ink, 8)
            for ci in range(1, na_n):
                if abs(int(na_st[ci, cv2.CC_STAT_AREA]) - na["area_px"]) < max(3500, 0.25 * na["area_px"]):
                    sub_ink[na_lbl == ci] = 0

    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    areas = stats[:, cv2.CC_STAT_AREA]
    bws = stats[:, cv2.CC_STAT_WIDTH]
    bhs = stats[:, cv2.CC_STAT_HEIGHT]
    max_dim = np.maximum(bws, bhs)
    min_dim = np.maximum(1, np.minimum(bws, bhs))

    if is_urban:
        keep_comp = (areas >= 3000) | (max_dim >= 180) | ((max_dim >= 60) & (min_dim <= 12) & (max_dim / min_dim >= 4.0))
        close_k, rect_k, dash_ext = 5, 9, 75.0
        min_area_ft2 = C.MIN_PARCEL_FT2_URBAN
        min_inradius_ft = 9.0
        road_sliver_hw_ft = 12.0
        road_narrow_hw_ft = 20.0
        road_narrow_compact = 0.22
    else:
        keep_comp = (areas >= 1400) | (max_dim >= 115) | ((max_dim >= 28) & (min_dim <= 8) & (max_dim / min_dim >= 4.0))
        close_k, rect_k, dash_ext = 7, 9, 85.0
        min_area_ft2 = C.MIN_PARCEL_FT2_RURAL
        min_inradius_ft = 10.0
        road_sliver_hw_ft = 18.0
        road_narrow_hw_ft = 38.0
        road_narrow_compact = 0.18

    keep_comp[0] = False
    line_ink = keep_comp[lbl].astype(np.uint8)

    dash_canvas = _bridge_dashes(
        line_ink, lbl, stats, areas, max_dim,
        ext_px=dash_ext,
        min_long=24.0 if not is_urban else 50.0,
        max_short=10.5 if not is_urban else 12.0,
        min_ratio=3.2,
    )
    match_canvas = _bridge_match_dashes(
        line_ink, lbl, stats, areas, max_dim,
        ext_px=45.0 if not is_urban else 60.0,
        min_long=14.0 if not is_urban else 30.0,
        max_short=8.0 if not is_urban else 12.0,
        min_ratio=2.8,
    )

    combined = line_ink | dash_canvas | match_canvas
    for (ax, ay), (bx, by) in SEAM_CLOSURES.get(sheet, ()):
        cv2.line(combined, (ax - x0, ay - y0), (bx - x0, by - y0), 1, thickness=8)

    walls = (
        cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)))
        | cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (rect_k, 1)))
        | cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, rect_k)))
    )

    ds_h, ds_w = max(1, H // 4), max(1, W // 4)
    cv2.imwrite(os.path.join(C.WORK_DIR, f"map_{sheet}.walls4x.png"),
                cv2.resize(walls * 255, (ds_w, ds_h), interpolation=cv2.INTER_AREA))
    cv2.imwrite(os.path.join(C.WORK_DIR, f"map_{sheet}.lines4x.png"),
                cv2.resize(line_ink * 255, (ds_w, ds_h), interpolation=cv2.INTER_AREA))

    bg = (walls == 0).astype(np.uint8)
    n_bg, lbl_bg, st_bg, _ = cv2.connectedComponentsWithStats(bg, 4)
    border_ids = set(np.unique(np.concatenate([
        lbl_bg[0, :], lbl_bg[-1, :], lbl_bg[:, 0], lbl_bg[:, -1]
    ])))
    border_ids.discard(0)

    min_area_px = int(min_area_ft2 * (px_per_ft ** 2))
    max_area_px = int(0.96 * H * W)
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
        polys.append({
            "id": int(i),
            "rings": rings,
            "px_area": px_area,
            "area_acres_scale": round(px_area * (ft_per_px ** 2) / 43560.0, 3),
            "centroid_px": [float(cx), float(cy)],
            "pos_px": [float(ix + ox2 + x0), float(iy + oy2 + y0)],
            "bbox_px": [int(bx + ox2 + x0), int(by + oy2 + y0), int(bw), int(bh)],
            "n_vertices": int(len(ext)),
            "n_holes": len(holes),
            "dmax_ft": round(dmax_ft, 1),
            "compact": round(compact, 3),
        })

    if len(polys) > 1 and sheet not in ("20", "21", "25", "27"):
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
        "code": C.SHEETS[sheet]["code"],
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
                cv2.polylines(prev, [np.array(ring, np.int32) - np.array([x0, y0])],
                              True, (0, 0, 220) if ri else (0, 110, 0), 2)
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

    tot_u_n = tot_u_ac = tot_r_n = tot_r_ac = 0.0
    for s in sheets:
        o = results[s]
        if o["kind"] == "urban":
            tot_u_n += o["n_parcels"]
            tot_u_ac += o["total_acres"]
        else:
            tot_r_n += o["n_parcels"]
            tot_r_ac += o["total_acres"]
        print(
            f"map_{s:>2s} ({o['code']:>4s} {o['kind']:5s}): {o['n_parcels']:4d} parcels  "
            f"{o['total_acres']:8.1f} ac  rej={o['rejected']}",
            flush=True,
        )
    print(f"URBAN (1-17): {int(tot_u_n)} parcels, {tot_u_ac:.1f} ac | RURAL (18-27): {int(tot_r_n)} parcels, {tot_r_ac:.1f} ac")


if __name__ == "__main__":
    main()
