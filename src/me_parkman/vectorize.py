"""Stage 2: vectorize all 16 Parkman tax-map sheets (SLF 1"=400', 0.7500 px/ft).

Outputs per sheet:
  * data/parkman/work/map_<s>.polys.json
  * data/parkman/work/map_<s>.lines4x.png   (for fast chamfer georeferencing)
  * qa/parkman/vectorize/map_<s>.poly.png  (when --dbg)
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
                         ext_px: float = 120.0, min_long: float = 28.0,
                         max_short: float = 13.0, min_ratio: float = 3.2) -> np.ndarray:
    """Seal SLF dashed match lines (long--short--long): keep any thin dash
    whose BOTH extended endpoints hit an existing wall line within ext_px."""
    H, W = line_ink.shape
    out = np.zeros_like(line_ink)
    cand_ids = np.where((areas >= 40) & (areas <= 4000) & (max_dim >= min_long) & (max_dim <= 450))[0]
    pad_hit = 5
    for cid in cand_ids:
        if cid == 0:
            continue
        bx = int(stats[cid, cv2.CC_STAT_LEFT])
        by = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        sub = (lbl[by:by + bh, bx:bx + bw] == cid)
        ys, xs = np.where(sub)
        if len(xs) < 16:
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
        for d in range(4, int(ext_px) + 1):
            if hit_a is None:
                px, py = int(round(pa[0] - u[0] * d)), int(round(pa[1] - u[1] * d))
                if pad_hit <= px < W - pad_hit and pad_hit <= py < H - pad_hit:
                    y_a, x_a = py - pad_hit, px - pad_hit
                    patch = (line_ink[y_a:y_a + 2 * pad_hit + 1, x_a:x_a + 2 * pad_hit + 1] > 0) & (
                        lbl[y_a:y_a + 2 * pad_hit + 1, x_a:x_a + 2 * pad_hit + 1] != cid
                    )
                    if patch.any():
                        py2, px2 = np.argwhere(patch)[0]
                        hit_a = (x_a + int(px2), y_a + int(py2))
            if hit_b is None:
                px, py = int(round(pb[0] + u[0] * d)), int(round(pb[1] + u[1] * d))
                if pad_hit <= px < W - pad_hit and pad_hit <= py < H - pad_hit:
                    y_b, x_b = py - pad_hit, px - pad_hit
                    patch = (line_ink[y_b:y_b + 2 * pad_hit + 1, x_b:x_b + 2 * pad_hit + 1] > 0) & (
                        lbl[y_b:y_b + 2 * pad_hit + 1, x_b:x_b + 2 * pad_hit + 1] != cid
                    )
                    if patch.any():
                        py2, px2 = np.argwhere(patch)[0]
                        hit_b = (x_b + int(px2), y_b + int(py2))
            if hit_a is not None and hit_b is not None:
                break
        if hit_a is not None and hit_b is not None:
            out[by:by + bh, bx:bx + bw][sub] = 1
            cv2.line(out, (int(round(pa[0])), int(round(pa[1]))), hit_a, 1, thickness=3)
            cv2.line(out, (int(round(pb[0])), int(round(pb[1]))), hit_b, 1, thickness=3)
    return out


def _bridge_dashes(lbl: np.ndarray, stats: np.ndarray,
                   areas: np.ndarray, max_dim: np.ndarray, shape: tuple[int, int],
                   ext_px: float, min_long: float, max_short: float, min_ratio: float,
                   collinear_dist_px: float = 340.0, max_perp_px: float = 10.0,
                   min_cos: float = 0.985) -> np.ndarray:
    """Bridge thin collinear dashes (match lines, dashed lot dividers, county lines)."""
    dash_canvas = np.zeros(shape, dtype=np.uint8)
    dash_ids = np.where((areas >= 25) & (areas <= 5500) & (max_dim >= min_long) & (max_dim <= 500))[0]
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


# Visually verified seam/match-line closures (full-image px) from coordinate-gridded QA crops.
SEAM_CLOSURES: dict[str, list[tuple[tuple[int, int], tuple[int, int]]]] = {
    "7": [
        ((8050, 6980), (8980, 6980)),   # Lot 9 south edge across Snow Brook
        ((7350, 7080), (8980, 7080)),   # Lot 9 south edge neatline fallback
        ((5500, 500), (6950, 500)),     # Top sheet limit (M11 P/O lots)
    ],
    "9": [
        ((2515, 4880), (3660, 4740)),   # Lot 16-13 south dashed road edge
        ((2515, 5020), (3660, 4840)),   # Lot 16-14 north dashed road edge
        ((2490, 6670), (3160, 6670)),   # Lot 16-14 south edge across brook
        ((3140, 6670), (3140, 6860)),
        ((2960, 1750), (3260, 3260)),   # Lot 16-15 west dashed line
        ((3140, 3230), (3140, 4880)),   # Lot 16-13/16-15 line
    ],
    "11": [
        ((7280, 7110), (8220, 7110)),   # Lot 11 south edge touching neatline (x=7338..8166)
    ],
    "14": [
        ((2580, 6670), (5460, 6500)),   # Bottom match line (2-3, P/O 10-45, 45-1, 43-2, 43-1)
        ((6900, 6630), (7760, 6630)),   # Lot 25-1/25-2 south edge (Crow Hill Rd)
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

    face = gray[y0:y1, x0:x1]
    H, W = face.shape
    ink = (face < C.INK_THRESH).astype(np.uint8)

    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    areas = stats[:, cv2.CC_STAT_AREA]
    bws = stats[:, cv2.CC_STAT_WIDTH]
    bhs = stats[:, cv2.CC_STAT_HEIGHT]
    max_dim = np.maximum(bws, bhs)
    min_dim = np.maximum(1, np.minimum(bws, bhs))

    # 1"=400' -> 0.7500 px/ft; text/digits are ~40-90 px tall, parcel lines are long connected components.
    keep_comp = (areas >= 1800) | (max_dim >= 140) | ((max_dim >= 50) & (min_dim <= 9) & (max_dim / min_dim >= 6.0))
    keep_comp[0] = False
    line_ink = keep_comp[lbl].astype(np.uint8)

    dash_canvas = _bridge_dashes(
        lbl, stats, areas, max_dim, line_ink.shape,
        ext_px=80.0,
        min_long=46.0,
        max_short=10.5,
        min_ratio=4.5,
        collinear_dist_px=340.0,
        max_perp_px=10.0,
        min_cos=0.985,
    )
    match_canvas = _bridge_match_dashes(
        line_ink, lbl, stats, areas, max_dim,
        ext_px=125.0,
        min_long=28.0,
        max_short=13.0,
        min_ratio=3.2,
    )

    combined = line_ink | dash_canvas | match_canvas
    for (ax, ay), (bx, by) in SEAM_CLOSURES.get(sheet, ()):
        cv2.line(combined, (ax - x0, ay - y0), (bx - x0, by - y0), 1, thickness=3)
    close_k, rect_k = 7, 11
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

    min_area_px = int(C.MIN_PARCEL_FT2_RURAL * (px_per_ft ** 2))
    max_area_px = int(0.45 * H * W)
    min_inradius_px = 12.0 * px_per_ft
    road_sliver_hw_ft = 18.0
    road_narrow_hw_ft = 38.0
    road_narrow_compact = 0.19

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
        sc_img = 1800 / max(H, W)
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

    tot_n = tot_ac = 0.0
    for s in sheets:
        o = results[s]
        tot_n += o["n_parcels"]
        tot_ac += o["total_acres"]
        print(
            f"map_{s:>2s}: {o['n_parcels']:4d} parcels  {o['total_acres']:7.1f} ac  "
            f"px/ft={o['px_per_ft']:.4f}  rej={o['rejected']}",
            flush=True,
        )
    print(f"TOTAL: {int(tot_n)} parcels, {tot_ac:.1f} ac (town area = 29,474.6 ac, land = 28,948.5 ac)", flush=True)


if __name__ == "__main__":
    main()
