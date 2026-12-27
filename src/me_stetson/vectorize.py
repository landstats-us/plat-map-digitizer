"""Stage 1-2: calibrate scale bars & neatlines and vectorize all 17 Stetson sheets
(rural 1-12 at 1"=500' and urban/lake insets 51-55 at 1"=100').

All 17 scans are pure 1-bit 9000x7170 O'Donnell 1976 sheets (same drafting family
as Waldo). Saves both clean polygon extractions and 4x walls bitmaps for chamfer
georeferencing.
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


def detect_neatline(gray: np.ndarray):
    """Return (x0, y0, x1, y1) inside the outer map frame and above the title block."""
    h, w = gray.shape
    mid_dark = (gray[:, w // 2 - 600:w // 2 + 600] < 140).mean(axis=1)
    hlines = np.where(mid_dark > 0.78)[0]
    top_c = hlines[hlines < int(h * 0.06)]
    bot_c = hlines[(hlines > int(h * 0.85)) & (hlines < int(h * 0.94))]
    if not len(bot_c):
        band_dark = (gray[:, w // 2 - 200:w // 2 + 200] < 140).mean(axis=1)
        bh = np.where(band_dark > 0.65)[0]
        bot_c = bh[(bh > int(h * 0.85)) & (bh < int(h * 0.94))]
    # Include the printed neatline frame lines themselves (with slight outer margin)
    # so parcels drawn flush against the frame stay sealed instead of leaking into
    # border_ids (fixes map_2/3/7/10/55 edge cuts!).
    y0 = max(0, int(top_c.min()) - 14) if len(top_c) else 100
    y1 = min(h, int(bot_c.min()) + 24) if len(bot_c) else 6580

    vdark = (gray[int(h * 0.15):int(h * 0.80), :] < 140).mean(axis=0)
    vlines = np.where(vdark > 0.65)[0]
    left_c = vlines[(vlines > int(w * 0.04)) & (vlines < int(w * 0.10))]
    right_c = vlines[vlines > int(w * 0.95)]
    x0 = max(0, int(left_c.max()) - 14) if len(left_c) else 540
    x1 = min(w, int(right_c.min()) + 14) if len(right_c) else 8815
    return x0, y0, x1, y1


def measure_scale_bar(gray: np.ndarray, sheet: str):
    """Measure the printed scale bar (0-1000 ft on 1-12; 0-200 ft on 51-55)."""
    bar_ft = C.SHEETS[sheet]["scale_bar_ft"]
    nominal = C.NOMINAL_URBAN_PX_PER_FT if C.SHEETS[sheet]["kind"] == "urban" else C.NOMINAL_RURAL_PX_PER_FT
    crop = gray[6700:6880, 7100:7920]
    dark = (crop < 140).astype(np.uint8)
    best_len, best_y, best_xa, best_xb = 0, None, None, None
    for ry in range(dark.shape[0]):
        xs = np.where(dark[ry] > 0)[0]
        if len(xs) < 450:
            continue
        for seg in np.split(xs, np.where(np.diff(xs) > 5)[0] + 1):
            span = int(seg[-1] - seg[0])
            if 570 < span < 640 and span > best_len:
                best_len = span
                best_y = 6700 + ry
                best_xa = 7100 + int(seg[0])
                best_xb = 7100 + int(seg[-1])
    if best_y is None:
        return nominal, None
    band = dark[
        max(0, best_y - 6700 - 20):min(dark.shape[0], best_y - 6700 + 20),
        max(0, best_xa - 7100 - 15):min(dark.shape[1], best_xb - 7100 + 15),
    ]
    tcols = np.where(band.sum(axis=0) > 18)[0]
    ticks = []
    if len(tcols):
        ticks = [
            int(round(g.mean())) + max(0, best_xa - 15)
            for g in np.split(tcols, np.where(np.diff(tcols) > 5)[0] + 1)
        ]
    span = (ticks[-1] - ticks[0]) if len(ticks) >= 2 and 580 <= (ticks[-1] - ticks[0]) <= 630 else best_len
    px_per_ft = span / bar_ft
    if not (0.90 * nominal <= px_per_ft <= 1.12 * nominal):
        px_per_ft = nominal
    return float(px_per_ft), {"y": best_y, "x": [best_xa, best_xb], "ticks": ticks, "span_px": int(span), "bar_ft": bar_ft}


def vectorize_sheet(sheet: str, dbg: bool = False):
    C.ensure_dirs()
    is_urban = C.SHEETS[sheet]["kind"] == "urban"
    path = C.raw_image_path(sheet)
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)

    x0, y0, x1, y1 = detect_neatline(gray)
    px_per_ft, bar_info = measure_scale_bar(gray, sheet)
    ft_per_px = 1.0 / px_per_ft

    face = gray[y0:y1, x0:x1]
    H, W = face.shape
    ink = (face < C.INK_THRESH).astype(np.uint8)

    # Filter dust & tiny isolated digits/tufts while preserving thin lot/road dashes.
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    areas = stats[:, cv2.CC_STAT_AREA]
    bws = stats[:, cv2.CC_STAT_WIDTH]
    bhs = stats[:, cv2.CC_STAT_HEIGHT]
    max_dim = np.maximum(bws, bhs)
    min_dim = np.maximum(1, np.minimum(bws, bhs))
    min_comp_area = 1200 if is_urban else 1800
    keep_comp = (areas >= min_comp_area) | (max_dim >= 120) | ((max_dim >= 36) & (max_dim / min_dim >= 3.0))
    keep_comp[0] = False
    line_ink = keep_comp[lbl].astype(np.uint8)

    # Bridge thick town-boundary dashes (rural sheets: 14-26 px wide).
    thick_closed = np.zeros_like(line_ink)
    if not is_urban:
        thick_raw = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        nt, lbl_t, st_t, _ = cv2.connectedComponentsWithStats(thick_raw, 8)
        t_areas = st_t[:, cv2.CC_STAT_AREA]
        t_max = np.maximum(st_t[:, cv2.CC_STAT_WIDTH], st_t[:, cv2.CC_STAT_HEIGHT])
        keep_t = (t_max >= 50) & (t_areas >= 400)
        keep_t[0] = False
        thick_only = keep_t[lbl_t].astype(np.uint8)
        t_ds = cv2.resize(thick_only * 255, (max(1, W // 4), max(1, H // 4)), interpolation=cv2.INTER_AREA)
        t_ds = (t_ds > 15).astype(np.uint8)
        t_ds = cv2.morphologyEx(t_ds, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
        thick_closed = (cv2.resize(t_ds * 255, (W, H), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)

    # Bridge thin dashed match lines (M.L.) and dashed roads/streams via tangent extension.
    dash_canvas = np.zeros_like(line_ink)
    ext_px = 125.0 if is_urban else 100.0
    dash_ids = np.where((areas >= 40) & (areas <= 6500) & (max_dim >= 22) & (max_dim <= 520))[0]
    for cid in dash_ids:
        if cid == 0:
            continue
        bx_c = int(stats[cid, cv2.CC_STAT_LEFT])
        by_c = int(stats[cid, cv2.CC_STAT_TOP])
        bw_c = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[cid, cv2.CC_STAT_HEIGHT])
        sub_c = (lbl[by_c:by_c + bh_c, bx_c:bx_c + bw_c] == cid)
        ys, xs = np.where(sub_c)
        if len(xs) < 15:
            continue
        pts = np.column_stack([xs, ys]).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        long_s, short_s = max(rw, rh), max(1.0, min(rw, rh))
        if long_s < 28 or short_s > 22 or long_s / short_s < 2.6:
            continue
        mean = pts.mean(axis=0)
        centered = pts - mean
        cov = np.cov(centered.T)
        _, evecs = np.linalg.eigh(cov)
        u = evecs[:, -1]
        proj = centered @ u
        pmin, pmax = float(proj.min()), float(proj.max())
        dash_canvas[by_c:by_c + bh_c, bx_c:bx_c + bw_c][sub_c] = 1
        pa = mean + u * (pmin - ext_px) + np.array([bx_c, by_c])
        pb = mean + u * (pmax + ext_px) + np.array([bx_c, by_c])
        cv2.line(dash_canvas, (int(round(pa[0])), int(round(pa[1]))),
                 (int(round(pb[0])), int(round(pb[1]))), 1, thickness=3)

    closed = cv2.morphologyEx(line_ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    combined = closed | dash_canvas | thick_closed
    walls = (
        cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        | cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (21, 1)))
        | cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 21)))
    )

    ds_h, ds_w = max(1, H // 4), max(1, W // 4)
    walls_ds = cv2.resize(walls * 255, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(C.WORK_DIR, f"map_{sheet}.walls4x.png"), walls_ds)

    bg = (walls == 0).astype(np.uint8)
    n_bg, lbl_bg, st_bg, _ = cv2.connectedComponentsWithStats(bg, 4)

    border_ids = set(np.unique(np.concatenate([
        lbl_bg[0, :], lbl_bg[-1, :], lbl_bg[:, 0], lbl_bg[:, -1]
    ])))
    border_ids.discard(0)

    min_ft2 = C.MIN_PARCEL_FT2_URBAN if is_urban else C.MIN_PARCEL_FT2_RURAL
    min_area_px = int(min_ft2 * (px_per_ft ** 2))
    max_area_px = int(0.45 * H * W)
    min_inradius_px = (5.0 if is_urban else 6.0) * px_per_ft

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
            eps = max(1.2, 0.0012 * cv2.arcLength(c, True))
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
        sliver_hw = 10.0 if is_urban else C.ROAD_SLIVER_HALFWIDTH_FT
        narrow_hw = 22.0 if is_urban else C.ROAD_NARROW_HALFWIDTH_FT
        if dmax_ft < sliver_hw or (dmax_ft < narrow_hw and compact < C.ROAD_NARROW_COMPACT):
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
        "scale_bar": bar_info,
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
            for h_ring in p["rings"][1:]:
                cv2.fillPoly(overlay, [np.array(h_ring, np.int32) - np.array([x0, y0])], (255, 255, 255))
        prev = cv2.addWeighted(overlay, 0.45, prev, 0.55, 0)
        for p in polys:
            for ri, ring in enumerate(p["rings"]):
                pts = np.array(ring, np.int32) - np.array([x0, y0])
                cv2.polylines(prev, [pts], True, (0, 0, 220) if ri else (0, 110, 0), 2)
        sc = 1800 / max(H, W)
        prev = cv2.resize(prev, (int(W * sc), int(H * sc)))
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
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(8, len(sheets))) as ex:
            futs = {ex.submit(vectorize_sheet, s, dbg): s for s in sheets}
            for fut in concurrent.futures.as_completed(futs):
                s = futs[fut]
                results[s] = fut.result()
    else:
        for s in sheets:
            results[s] = vectorize_sheet(s, dbg=dbg)
    tot_n, tot_ac = 0, 0.0
    for s in sheets:
        o = results[s]
        tot_n += o["n_parcels"]
        tot_ac += o["total_acres"]
        print(
            f"map_{s:2s} ({o['kind']:5s}): {o['n_parcels']:4d} parcels  {o['total_acres']:8.1f} ac  "
            f"px/ft={o['px_per_ft']:.4f}  neatline={o['neatline_px']}  rej={o['rejected']}",
            flush=True,
        )
    print(f"TOTAL: {tot_n} parcels, {tot_ac:.1f} ac (Stetson ALAND=22,407.7 ac, AWATER=1,045.9 ac)", flush=True)


if __name__ == "__main__":
    main()
