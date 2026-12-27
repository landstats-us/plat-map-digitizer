"""Stage 2: vectorize all 18 Abbot tax-map sheets (Maps 1-9 rural 1"=500', Maps 10-18 detail 1"=100').

Outputs per sheet:
  * data/abbot/work/map_<s>.polys.json
  * data/abbot/work/map_<s>.lines4x.png
  * qa/abbot/vectorize/map_<s>.poly.png  (when --dbg)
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
                         ext_px: float = 36.0, min_long: float = 14.0,
                         max_short: float = 7.5, min_ratio: float = 3.0) -> np.ndarray:
    """Seal Sewall long-dash--short-dash--long-dash match lines: keep any thin dash
    whose BOTH extended endpoints hit an existing wall line within ext_px."""
    H, W = line_ink.shape
    out = np.zeros_like(line_ink)
    cand_ids = np.where((areas >= 18) & (areas <= 2500) & (max_dim >= min_long) & (max_dim <= 200))[0]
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
                   collinear_dist_px: float = 280.0, max_perp_px: float = 10.0,
                   min_cos: float = 0.97) -> np.ndarray:
    """Bridge thin collinear dashes (match lines, dashed lot dividers) ONLY when
    another dash lies collinearly nearby."""
    dash_canvas = np.zeros(shape, dtype=np.uint8)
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


# Visually verified seam/match-line closures (full-image px) for dashed outer edges
# that otherwise leak into the sheet border.
SEAM_CLOSURES: dict[str, list[tuple[tuple[int, int], tuple[int, int]]]] = {
    "1": [
        # Lot 2 west (Kingsbury town line) and south (Parkman town line)
        ((1330, 1150), (1415, 2000)),
        ((1415, 2000), (1655, 6818)),
        ((1655, 6818), (3848, 6780)),
        # Lot 19 east edge & tie to lot 20 / lot 18
        ((6836, 3495), (7925, 3495)),
        ((7925, 3495), (7965, 4920)),
        ((6836, 4920), (7965, 4920)),
    ],
    "2": [
        # Lot 28 top/east/south edges
        ((7000, 1495), (8100, 1470)),
        ((8100, 1470), (8100, 2096)),
        ((7000, 2096), (8100, 2096)),
        # Lot 8-1 box edges
        ((4860, 4920), (5848, 4920)),
        ((5848, 4920), (5855, 5790)),
        ((4860, 4920), (4860, 5790)),
        ((4860, 5790), (5855, 5790)),
        # Lot 1 bottom-left near Parkman
        ((1325, 6160), (1325, 6770)),
        ((1325, 6770), (2060, 6770)),
    ],
    "3": [
        # Top match line for lots 73 & 78
        ((4550, 740), (7760, 710)),
        ((6730, 710), (6730, 1520)),
        # Lot 16 west edge
        ((1180, 1690), (1200, 2400)),
        # Lot 81-1 right edge (Guilford town line)
        ((7895, 1600), (8035, 3260)),
    ],
    "4": [
        # Lot 13 (I.P. CO. / Weymouth) north, east, and south match lines
        ((5545, 505), (7300, 505)),
        ((7300, 505), (7305, 3810)),
        ((5545, 3810), (7810, 3810)),
        # Lot 7 / 8-3 south match line
        ((5422, 6876), (6680, 6876)),
        ((6680, 6080), (6680, 6876)),
    ],
    "5": [
        # Lot 34 north match line
        ((3960, 520), (6500, 520)),
        # Lot 5 north, west, east, and south closure to West Rd
        ((1140, 3816), (3116, 3816)),
        ((1140, 3816), (1140, 5767)),
        ((3116, 3816), (3116, 5767)),
        ((1140, 5767), (3116, 5767)),
        # South match line across lots 3, 6-2, 6, 6-3-1, 6-3, 13, 15, 59
        ((480, 5750), (480, 6474)),
        ((480, 6474), (8205, 6474)),
        ((8205, 5750), (8205, 6474)),
    ],
    "6": [
        # Lot 60 (R.L. Usher) north match line
        ((4020, 520), (6500, 520)),
        # Town of Abbot east parcel south closure
        ((6540, 6900), (7580, 6900)),
    ],
    "7": [
        # Lot 6 west/south edge
        ((1650, 2110), (2880, 2110)),
        ((1650, 2110), (1650, 2905)),
        ((1650, 2905), (2880, 2905)),
    ],
    "8": [
        # Lot 17 south match line
        ((3800, 6910), (6500, 6910)),
        ((3800, 5750), (3800, 6910)),
    ],
    "9": [
        # Monson town line (just above clipped top neatline on Map 9)
        ((1440, 560), (8040, 560)),
        # Lot 6-1 / 7-1 west edge
        ((1440, 560), (1440, 3550)),
        # Lot 35 south match line
        ((6850, 6910), (8040, 6910)),
        ((8040, 4800), (8040, 6910)),
    ],
    "11": [
        # Lot 19 (Goodridge) west/south/east closures & lot 16-1 north tie
        ((3675, 5580), (3675, 6700)),
        ((3675, 6700), (6732, 6700)),
        ((6732, 6490), (6732, 6700)),
        ((6850, 5065), (6850, 6500)),
        ((6850, 5065), (7850, 5065)),
        ((6850, 6500), (8315, 6500)),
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
    is_village = (C.SHEETS[sheet]["kind"] == "village")

    face = gray[y0:y1, x0:x1]
    H, W = face.shape
    ink = (face < C.INK_THRESH).astype(np.uint8)

    # Erase isolated north arrow component
    na = sc.get("north_arrow")
    if na:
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

    if is_village:
        keep_comp = (areas >= 3500) | (max_dim >= 200) | ((max_dim >= 65) & (min_dim <= 12) & (max_dim / min_dim >= 4.0))
        close_k = 5
        rect_k = 9
        dash_ext = 75.0
        min_area_ft2 = C.MIN_PARCEL_FT2_VILLAGE
        min_inradius_ft = 10.0
        road_sliver_hw_ft = 14.0
        road_narrow_hw_ft = 22.0
        road_narrow_compact = 0.24
    else:
        keep_comp = (areas >= 1500) | (max_dim >= 120) | ((max_dim >= 45) & (min_dim <= 8) & (max_dim / min_dim >= 6.0))
        close_k = 7
        rect_k = 9
        dash_ext = 70.0
        min_area_ft2 = C.MIN_PARCEL_FT2_RURAL
        min_inradius_ft = 12.0
        road_sliver_hw_ft = 18.0
        road_narrow_hw_ft = 38.0
        road_narrow_compact = 0.20

    keep_comp[0] = False
    line_ink = keep_comp[lbl].astype(np.uint8)

    dash_canvas = _bridge_dashes(
        lbl, stats, areas, max_dim, line_ink.shape,
        ext_px=dash_ext,
        min_long=42.0 if not is_village else 55.0,
        max_short=9.5 if not is_village else 12.0,
        min_ratio=4.5 if not is_village else 3.2,
        collinear_dist_px=280.0,
        max_perp_px=9.0 if not is_village else 14.0,
        min_cos=0.985 if not is_village else 0.96,
    )
    match_canvas = _bridge_match_dashes(
        line_ink, lbl, stats, areas, max_dim,
        ext_px=42.0 if not is_village else 60.0,
        min_long=14.0 if not is_village else 30.0,
        max_short=7.5 if not is_village else 12.0,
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

    tot_rural_n = tot_rural_ac = tot_vill_n = tot_vill_ac = 0.0
    for s in sheets:
        o = results[s]
        if o["kind"] == "rural":
            tot_rural_n += o["n_parcels"]
            tot_rural_ac += o["total_acres"]
        else:
            tot_vill_n += o["n_parcels"]
            tot_vill_ac += o["total_acres"]
        print(
            f"map_{s:>2s} ({o['kind']:7s}): {o['n_parcels']:4d} parcels  {o['total_acres']:7.1f} ac  "
            f"px/ft={o['px_per_ft']:.4f}  rej={o['rejected']}",
            flush=True,
        )
    print(f"RURAL (1-9): {int(tot_rural_n)} parcels, {tot_rural_ac:.1f} ac (town area = 22,847.2 ac)", flush=True)
    print(f"DETAIL (10-18): {int(tot_vill_n)} parcels, {tot_vill_ac:.1f} ac", flush=True)


if __name__ == "__main__":
    main()
