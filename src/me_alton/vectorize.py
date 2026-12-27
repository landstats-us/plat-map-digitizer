"""Stage 3: Vectorize all 8 rectified 400 dpi Alton tax-map sheets (all 1" = 500', 0.8000 px/ft).

Outputs per sheet:
  * data/alton/work/map_<s>.polys.json
  * qa/alton/vectorize/map_<s>.poly.png  (when --dbg)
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

CAL_JSON = os.path.join(C.WORK_DIR, "calibration.json")

# Manual exact seam/match-line closures (in rectified sheet px) verified on gaps_4.png / gaps_7.png.
SEAM_CLOSURES: dict[str, list[tuple[tuple[int, int], tuple[int, int]]]] = {
    "4": [
        ((4860, 3400), (4940, 2900)),   # 4-26 NE edge across '1650±'
        ((4920, 4170), (5240, 4600)),   # 4-26 E diag across '860±'
        ((1125, 6135), (1465, 6670)),   # 4-28 SW dashed line
        ((3380, 6060), (3530, 6060)),   # 4-28/4-26 Bennoch Rd west edge
        ((10500, 8820), (11050, 8430)), # 4-6 / 6-1 / 6-2 dashed line
    ],
    "7": [
        ((10240, 7350), (10310, 7350)), # 7-86 south edge across gap between 83-2 / 83-3
        ((10560, 2860), (10220, 3250)), # Pug Brook N
        ((10200, 3700), (10200, 4050)), # Pug Brook mid
        ((10300, 4900), (10215, 5140)), # Pug Brook into 86-1
        ((4850, 7250), (5120, 6880)),   # Pushaw Stream near lot 61
    ],
}


def _bridge_match_dashes(line_ink: np.ndarray, lbl: np.ndarray, stats: np.ndarray,
                         areas: np.ndarray, max_dim: np.ndarray,
                         ext_px: float = 48.0, min_long: float = 16.0,
                         max_short: float = 8.0, min_ratio: float = 2.6) -> np.ndarray:
    """Seal thin dashes whose both extended endpoints hit an existing wall line within ext_px."""
    H, W = line_ink.shape
    out = np.zeros_like(line_ink)
    cand_ids = np.where((areas >= 20) & (areas <= 2500) & (max_dim >= min_long) & (max_dim <= 220))[0]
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


def _bridge_dashes(lbl: np.ndarray, stats: np.ndarray, areas: np.ndarray,
                   max_dim: np.ndarray, H: int, W: int, ext_px: float = 95.0,
                   min_long: float = 24.0, max_short: float = 11.0, min_ratio: float = 3.0,
                   collinear_dist_px: float = 360.0, max_perp_px: float = 12.0,
                   min_cos: float = 0.96) -> np.ndarray:
    """Bridge collinear dashed lines (match lines, dashed parcel dividers, brooks)."""
    dash_canvas = np.zeros((H, W), dtype=np.uint8)
    dash_ids = np.where((areas >= 22) & (areas <= 5000) & (max_dim >= min_long) & (max_dim <= 480))[0]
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
                if d_end <= ext_px * 2.4:
                    p1, p2 = best_pair
                    cv2.line(dash_canvas, (int(round(p1[0])), int(round(p1[1]))),
                             (int(round(p2[0])), int(round(p2[1]))), 1, thickness=2)
    return dash_canvas


# Exact inner bottom map-face row (right above the title strip / along bottom match line).
FACE_BOTTOM_Y = {
    "1": 8838,
    "2": 8866,
    "3": 8835,
    "4": 8833,
    "5": 8830,
    "6": 8840,
    "7": 8440,
    "8": 8496,
}


def vectorize_sheet(sheet: str, cal: dict, georef: dict | None = None, dbg: bool = False):
    C.ensure_dirs()
    sc = cal["sheets"][sheet]
    gray = cv2.imread(sc["rect_path"], cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(sc["rect_path"])
    H, W = gray.shape

    # Crop out the bottom title block strip cleanly
    face_h = min(H - 12, FACE_BOTTOM_Y.get(sheet, H - 800))
    face = gray[15:face_h, 15:W - 15]
    x0, y0 = 15, 15
    fh, fw = face.shape

    px_per_ft = float(georef[sheet]["px_per_ft"]) if georef and sheet in georef else float(sc["nominal_px_per_ft"])
    ft_per_px = 1.0 / px_per_ft

    ink = (face < C.INK_THRESH).astype(np.uint8)
    # Weld 1-2 px hairline dropouts in thin 1988 scanned brooks/lot-lines before CC filtering
    ink_w = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8)) if sheet in ("4", "7") else ink

    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink_w, 8)
    areas = stats[:, cv2.CC_STAT_AREA]
    bws = stats[:, cv2.CC_STAT_WIDTH]
    bhs = stats[:, cv2.CC_STAT_HEIGHT]
    max_dim = np.maximum(bws, bhs)
    min_dim = np.maximum(1, np.minimum(bws, bhs))

    # At 0.80 px/ft: lot circles/digits/dims/TG trees are < 120 px max_dim and < 1200 px area
    keep_comp = (
        (areas >= 1200)
        | (max_dim >= 120)
        | ((max_dim >= 26) & (min_dim <= 9) & (max_dim / min_dim >= 2.8))
    )
    keep_comp[0] = False
    line_ink = keep_comp[lbl].astype(np.uint8)

    dash_canvas = _bridge_dashes(lbl, stats, areas, max_dim, fh, fw, ext_px=115.0, min_long=20.0, max_short=11.0, min_ratio=2.6, collinear_dist_px=420.0, max_perp_px=14.0)
    match_canvas = _bridge_match_dashes(line_ink, lbl, stats, areas, max_dim, ext_px=56.0, min_long=14.0, max_short=9.0, min_ratio=2.4)
    combined = line_ink | dash_canvas | match_canvas

    for (ax, ay), (bx, by) in SEAM_CLOSURES.get(sheet, ()):
        cv2.line(combined, (ax - x0, ay - y0), (bx - x0, by - y0), 1, thickness=3)

    # Seal tiny 1-14 px gaps from text/circles/dimension labels sitting on lot lines
    walls = (
        cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        | cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1)))
        | cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15)))
    )
    # Seal all 4 outer sheet-face edges so parcels crossing match lines close cleanly!
    # (Blank exterior town margins are filtered/clipped against TIGER 2301901115 in clip_merge.py.)
    walls[:2, :] = 1
    walls[-2:, :] = 1
    walls[:, :2] = 1
    walls[:, -2:] = 1

    bg = (walls == 0).astype(np.uint8)
    n_bg, lbl_bg, st_bg, _ = cv2.connectedComponentsWithStats(bg, 4)

    border_ids = set(np.unique(np.concatenate([
        lbl_bg[0, :], lbl_bg[-1, :], lbl_bg[:, 0], lbl_bg[:, -1]
    ])))
    border_ids.discard(0)

    min_area_px = int(C.MIN_PARCEL_FT2 * (px_per_ft ** 2))
    max_area_px = int(0.95 * fh * fw)
    min_inradius_px = 10.0 * px_per_ft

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
        # Reject narrow double-line road strips & RR corridors while keeping small roadside lots
        if dmax_ft < 16.0 or (dmax_ft < 38.0 and compact < 0.16):
            rej["road"] += 1
            continue

        bx, by, bw, bh = cv2.boundingRect(cnts[oi])
        iy, ix = np.unravel_index(np.argmax(dt_sub), dt_sub.shape)
        polys.append({
            "id": int(i),
            "rings": rings,
            "px_area": px_area,
            "area_acres_scale": round(px_area * (ft_per_px ** 2) / 43560.0, 3),
            "centroid_px": [float(bx + bw / 2.0 + ox2 + x0), float(by + bh / 2.0 + oy2 + y0)],
            "pos_px": [float(ix + ox2 + x0), float(iy + oy2 + y0)],
            "bbox_px": [int(bx + ox2 + x0), int(by + oy2 + y0), int(bw), int(bh)],
            "n_vertices": int(len(ext)),
            "n_holes": len(holes),
            "dmax_ft": round(dmax_ft, 1),
            "compact": round(compact, 3),
        })

    # Drop outer container polygons (enclosing >= 4 other parcel centroids inside their filled interior)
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
        "image_wh": [W, H],
        "face_box_px": [x0, y0, x0 + fw, y0 + fh],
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
        rng = np.random.default_rng(42 + int(sheet))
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
                cv2.polylines(prev, [pts], True, (0, 0, 220) if ri else (0, 110, 0), 3)
            # Draw polygon id near pos_px
            px, py = int(p["pos_px"][0] - x0), int(p["pos_px"][1] - y0)
            cv2.putText(prev, str(p["id"]), (px - 20, py + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 150), 3)
        sc_img = 1900 / max(fh, fw)
        prev = cv2.resize(prev, (int(fw * sc_img), int(fh * sc_img)))
        d = os.path.join(C.QA_DIR, "vectorize")
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f"map_{sheet}.poly.png"), prev)

    return out


def main():
    cv2.setNumThreads(2)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dbg = "--dbg" in sys.argv
    sheets = args or C.ALL_SHEETS
    cal = json.load(open(CAL_JSON))
    gp = os.path.join(C.WORK_DIR, "georef.json")
    georef = json.load(open(gp)) if os.path.exists(gp) else None

    results = {}
    if len(sheets) > 1:
        import multiprocessing as mp
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(4, len(sheets)), mp_context=mp.get_context("spawn")) as ex:
            futs = {ex.submit(vectorize_sheet, s, cal, georef, dbg): s for s in sheets}
            for fut in concurrent.futures.as_completed(futs):
                s = futs[fut]
                results[s] = fut.result()
    else:
        for s in sheets:
            results[s] = vectorize_sheet(s, cal, georef, dbg=dbg)

    tot_n = tot_ac = 0.0
    for s in sheets:
        o = results[s]
        tot_n += o["n_parcels"]
        tot_ac += o["total_acres"]
        print(
            f"map_{s}: {o['n_parcels']:4d} parcels  {o['total_acres']:8.1f} ac  "
            f"px/ft={o['px_per_ft']:.4f}  rej={o['rejected']}",
            flush=True,
        )
    print(f"TOTAL: {int(tot_n)} parcels, {tot_ac:.1f} ac (TIGER town = 27,235.5 ac)", flush=True)


if __name__ == "__main__":
    main()
