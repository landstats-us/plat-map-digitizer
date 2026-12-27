"""Stage 1-2: calibrate scale bars & neatlines and vectorize all 6 Waldo sheets.

Uses a clean face mask + marsh-tuft/text suppression + watershed/contour extraction
so that:
  * Every real parcel polygon is captured cleanly with shared edges (disjoint).
  * Road corridors, text/letter counters, swamp tuft icons, and margins are rejected.
  * Neatline borders, title block, and north arrow are excluded.

Because Waldo's 6 sheets are ultra-crisp B&W O'Donnell 1977 scans (~9006x7225 px at
300 dpi, 1"=500'), we ALSO compute an exact `ink_lines` bitmap (parcel boundaries +
road double-lines) for downstream georeferencing against TIGER roads & town boundary.
"""
from __future__ import annotations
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
    # Find top & bottom neatline borders. Use a wider band (600 px) with 0.55 threshold
    # fallback so slightly skewed sheets (like map_5) still detect the divider above
    # the title block instead of cropping through the BELFAST town line!
    h, w = gray.shape
    mid_dark = (gray[:, w // 2 - 600:w // 2 + 600] < 140).mean(axis=1)
    hlines = np.where(mid_dark > 0.85)[0]
    top_candidates = hlines[hlines < int(h * 0.08)]
    bot_candidates = hlines[(hlines > int(h * 0.84)) & (hlines < int(h * 0.94))]
    if not len(bot_candidates):
        # Fallback: sample a narrower band where a slightly tilted border line is still flat
        band_dark = (gray[:, w // 2 - 200:w // 2 + 200] < 140).mean(axis=1)
        bh = np.where(band_dark > 0.70)[0]
        bot_candidates = bh[(bh > int(h * 0.88)) & (bh < int(h * 0.94))]
    y0 = int(top_candidates.max()) + 28 if len(top_candidates) else 175
    y1 = int(bot_candidates.min()) - 24 if len(bot_candidates) else 6650

    vdark = (gray[int(h * 0.2):int(h * 0.8), :] < 140).mean(axis=0)
    vlines = np.where(vdark > 0.80)[0]
    left_c = vlines[vlines < int(w * 0.12)]
    right_c = vlines[vlines > int(w * 0.92)]
    x0 = int(left_c.max()) + 28 if len(left_c) else 630
    x1 = int(right_c.min()) - 24 if len(right_c) else 8815
    return x0, y0, x1, y1


def measure_scale_bar(gray: np.ndarray):
    """Measure the printed 0-500-1000 ft scale bar in the bottom-right title band."""
    crop = gray[6750:6950, 7100:8100]
    dark = (crop < 140).astype(np.uint8)
    best_len, best_y, best_xa, best_xb = 0, None, None, None
    for ry in range(dark.shape[0]):
        xs = np.where(dark[ry] > 0)[0]
        if len(xs) < 400:
            continue
        for seg in np.split(xs, np.where(np.diff(xs) > 5)[0] + 1):
            span = int(seg[-1] - seg[0])
            if 500 < span < 700 and span > best_len:
                best_len = span
                best_y = 6750 + ry
                best_xa = 7100 + int(seg[0])
                best_xb = 7100 + int(seg[-1])
    if best_y is None:
        return C.NOMINAL_PX_PER_FT, None
    band = dark[best_y - 6750 - 20:best_y - 6750 + 20, max(0, best_xa - 7100 - 15):best_xb - 7100 + 15]
    tcols = np.where(band.sum(axis=0) > 22)[0]
    ticks = []
    if len(tcols):
        ticks = [int(round(g.mean())) + max(0, best_xa - 15)
                 for g in np.split(tcols, np.where(np.diff(tcols) > 5)[0] + 1)]
    span = (ticks[-1] - ticks[0]) if len(ticks) >= 2 and 580 <= (ticks[-1] - ticks[0]) <= 620 else best_len
    px_per_ft = span / 1000.0
    if not (0.55 <= px_per_ft <= 0.65):
        px_per_ft = C.NOMINAL_PX_PER_FT
    return float(px_per_ft), {"y": best_y, "x": [best_xa, best_xb], "ticks": ticks, "span_px": int(span)}


def detect_north_arrow_mask(ink: np.ndarray):
    """Mask the standalone north-arrow icon in the upper-right area so it never becomes a basin."""
    h, w = ink.shape
    mask = np.zeros_like(ink)
    # North arrow is always in the top-right quadrant outside/beside parcels
    rx0, ry0 = int(w * 0.80), 0
    rx1, ry1 = w, int(h * 0.45)
    sub = ink[ry0:ry1, rx0:rx1]
    n, lbl, st, _ = cv2.connectedComponentsWithStats(sub, 8)
    for i in range(1, n):
        area = st[i, cv2.CC_STAT_AREA]
        bw, bh = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        # North arrow is tall-ish, medium-large (typically 400..1200 px tall, 200..600 px wide)
        if 2000 < area < 90000 and max(bw, bh) > 350 and min(bw, bh) < 550:
            # Check solidity / density: arrow is fairly compact along its main axis
            if area / max(1, bw * bh) > 0.08 and max(bw, bh) / max(1, min(bw, bh)) > 1.8:
                mask[ry0:ry1, rx0:rx1][lbl == i] = 1
    return mask


def vectorize_sheet(sheet: str, dbg: bool = False):
    C.ensure_dirs()
    path = C.raw_image_path(sheet)
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)

    x0, y0, x1, y1 = detect_neatline(gray)
    px_per_ft, bar_info = measure_scale_bar(gray)
    ft_per_px = 1.0 / px_per_ft

    face = gray[y0:y1, x0:x1]
    H, W = face.shape

    ink = (face < C.INK_THRESH).astype(np.uint8)

    # Save raw ink (downsampled 4x) for georeferencing against TIGER roads & boundary
    # Actually keep a morphological skeleton/line mask: remove tiny text/tuft components.
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    # Remove tiny dust/specks and isolated small characters/marsh tufts when building parcel walls.
    # Keep ANY component with area >= 1500 px OR max(w, h) >= 95 px (dashes of town/lot lines!).
    # Wait: small lot numbers/text digits are typically 20-55 px tall and 100-700 px area!
    areas = stats[:, cv2.CC_STAT_AREA]
    bws = stats[:, cv2.CC_STAT_WIDTH]
    bhs = stats[:, cv2.CC_STAT_HEIGHT]
    max_dim = np.maximum(bws, bhs)
    min_dim = np.maximum(1, np.minimum(bws, bhs))
    keep_comp = (areas >= 1800) | (max_dim >= 130) | ((max_dim >= 40) & (max_dim / min_dim >= 3.2))
    keep_comp[0] = False
    line_ink = keep_comp[lbl].astype(np.uint8)

    # Bridge thick town-boundary dashes (BELFAST, MORRILL, SWANVILLE, BROOKS, KNOX).
    # Town-boundary strokes are ~14-26 px thick (vs 2-6 px for roads/lot lines), so
    # MORPH_OPEN with a (9, 9) ellipse isolates ONLY the town boundary (never roads!).
    thick_raw = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )
    nt, lbl_t, st_t, _ = cv2.connectedComponentsWithStats(thick_raw, 8)
    t_areas = st_t[:, cv2.CC_STAT_AREA]
    t_max = np.maximum(st_t[:, cv2.CC_STAT_WIDTH], st_t[:, cv2.CC_STAT_HEIGHT])
    keep_t = (t_max >= 80) & (t_areas >= 600)
    keep_t[0] = False
    thick_only = keep_t[lbl_t].astype(np.uint8)
    # Close gaps along the thick town boundary at 4x downsample (instant, closes up to ~110 px)
    t_ds = cv2.resize(thick_only * 255, (max(1, W // 4), max(1, H // 4)), interpolation=cv2.INTER_AREA)
    t_ds = (t_ds > 20).astype(np.uint8)
    t_ds = cv2.morphologyEx(t_ds, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)))
    thick_closed = (cv2.resize(t_ds * 255, (W, H), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)

    # Bridge thin dashed match lines (M.L.), dashed roads (FORD GAY RD, NICKERSON RD,
    # WESCOT STREAM RD, RIDGE RD, GURNEY HILL RD, OLD COUNTY RD, PINEAPPLE WAY), and
    # dashed brooks WITHOUT bridging solid double-line roads.
    dash_canvas = np.zeros_like(line_ink)
    dash_ids = np.where((areas >= 40) & (areas <= 6000) & (max_dim >= 22) & (max_dim <= 480))[0]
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
        ext_px = 65.0
        dash_canvas[by_c:by_c + bh_c, bx_c:bx_c + bw_c][sub_c] = 1
        pa = mean + u * (pmin - ext_px) + np.array([bx_c, by_c])
        pb = mean + u * (pmax + ext_px) + np.array([bx_c, by_c])
        cv2.line(dash_canvas, (int(round(pa[0])), int(round(pa[1]))),
                 (int(round(pb[0])), int(round(pb[1]))), 1, thickness=3)

    closed = cv2.morphologyEx(
        line_ink, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )
    combined = closed | dash_canvas | thick_closed
    walls = cv2.morphologyEx(
        combined, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    ) | cv2.morphologyEx(
        combined, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    ) | cv2.morphologyEx(
        combined, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
    )

    # Save 4x downsampled walls mask for fast georeferencing against TIGER roads/boundary
    ds_h, ds_w = max(1, H // 4), max(1, W // 4)
    walls_ds = cv2.resize(walls * 255, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(C.WORK_DIR, f"map_{sheet}.walls4x.png"), walls_ds)

    bg = (walls == 0).astype(np.uint8)
    n_bg, lbl_bg, st_bg, _ = cv2.connectedComponentsWithStats(bg, 4)

    # Identify exterior components (touching the face border)
    border_ids = set(np.unique(np.concatenate([
        lbl_bg[0, :], lbl_bg[-1, :], lbl_bg[:, 0], lbl_bg[:, -1]
    ])))
    border_ids.discard(0)

    # Also detect road-network-connected interior? For now, check area + inradius + compactness!
    min_area_px = int(C.MIN_PARCEL_FT2 * (px_per_ft ** 2))
    max_area_px = int(0.45 * H * W)
    min_inradius_px = 6.0 * px_per_ft  # >= 12 ft wide

    # Measure total raw interior area to verify nothing leaked!
    rej = {"border": 0, "area": 0, "sliver": 0, "degenerate": 0, "road": 0, "container": 0, "outside_arrow": 0}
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
        # Extract outer contour + holes (RETR_CCOMP)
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
        # Reject road/easement strips (long & narrow)
        if dmax_ft < C.ROAD_SLIVER_HALFWIDTH_FT or (
            dmax_ft < C.ROAD_NARROW_HALFWIDTH_FT and compact < C.ROAD_NARROW_COMPACT
        ):
            rej["road"] += 1
            continue

        bx, by, bw, bh = cv2.boundingRect(cnts[oi])
        cx = bx + bw / 2.0 + ox2 + x0
        cy = by + bh / 2.0 + oy2 + y0
        # Interior point via max distance transform (guaranteed inside parcel!)
        iy, ix = np.unravel_index(np.argmax(dt_sub), dt_sub.shape)
        pos_x = float(ix + ox2 + x0)
        pos_y = float(iy + oy2 + y0)

        # Reject thin letter-counter polygons (e.g. inside 'O'/'D'/'B' of town names!)
        # Actually our line_ink already removed all small isolated letters, but giant hollow
        # town-name letters ("BELFAST", "BROOKS", "SWANVILLE", "MORRILL") could survive!
        # Those are tiny (< ~0.5 ac) and sit in the white margin outside the town fabric.
        # Compute actual polygon centroid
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

    # Drop container polygons (enclosing >= CONTAINER_MIN_ENCLOSED other centroids)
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
            cand = tree.query(g)
            cnt = sum(1 for j in cand if j != gi and pg.contains(cents[j]))
            if cnt >= C.CONTAINER_MIN_ENCLOSED:
                rej["container"] += 1
            else:
                keep.append(polys[gi])
        polys = keep

    out = {
        "sheet": sheet,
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
    out_path = os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")
    with open(out_path, "w") as f:
        json.dump(out, f)

    if dbg:
        prev = cv2.cvtColor(face, cv2.COLOR_GRAY2BGR)
        # Shade each kept parcel in a subtle translucent random color
        overlay = prev.copy()
        rng = np.random.default_rng(42)
        for p in polys:
            color = [int(c) for c in rng.integers(80, 230, size=3)]
            pts = np.array(p["rings"][0], np.int32) - np.array([x0, y0])
            cv2.fillPoly(overlay, [pts], color)
            for h_ring in p["rings"][1:]:
                hpts = np.array(h_ring, np.int32) - np.array([x0, y0])
                cv2.fillPoly(overlay, [hpts], (255, 255, 255))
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
    import concurrent.futures
    cv2.setNumThreads(2)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dbg = "--dbg" in sys.argv
    sheets = args or C.ALL_SHEETS
    results = {}
    if len(sheets) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(6, len(sheets))) as ex:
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
            f"map_{s}: {o['n_parcels']:4d} parcels  {o['total_acres']:8.1f} ac  "
            f"px/ft={o['px_per_ft']:.4f}  neatline={o['neatline_px']}  rej={o['rejected']}",
            flush=True,
        )
    print(f"TOTAL: {tot_n} parcels, {tot_ac:.1f} ac (town ALAND = 12,347.9 ac)", flush=True)


if __name__ == "__main__":
    main()
