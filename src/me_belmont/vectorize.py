"""Stage 2: vectorize a Belmont, ME 300 DPI color tax-map sheet into clean,
disjoint parcel polygons in pixel coordinates.

Key advantages of Belmont's 2026 ArcMap GeoPDF renders:
  * Color separation removes 100% of blue swamp hatching, blue streams, and
    Tilden Pond shoreline before wall extraction.
  * Exact Index_2026 'Map' sheet polygon (in georeferenced pixel coords) masks
    out neighboring gray sheets, title block, legend, north arrow, scale bar,
    and town-name lettering.
  * GeoPDF affine transform gives exact per-sheet px_per_ft (~0.6002 px/ft).

Outputs:
  * data/belmont/work/map_<sheet>.polys.json
  * qa/belmont/vectorize/map_<sheet>.poly.png  (when --dbg)
"""
from __future__ import annotations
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


def extract_neutral_ink(bgr: np.ndarray, gray_thresh: int = 185) -> tuple[np.ndarray, np.ndarray]:
    """Return (ink, is_blue) binary masks. Neutral dark ink captures thin
    0.48 pt anti-aliased ArcMap parcel lines & town lines while excluding blue
    swamp/streams and light-gray masked neighboring sheets (~228-235)."""
    b, g, r = cv2.split(bgr)
    b16, g16, r16 = b.astype(np.int16), g.astype(np.int16), r.astype(np.int16)
    sat = np.maximum(np.maximum(b16, g16), r16) - np.minimum(np.minimum(b16, g16), r16)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    is_blue = (b16 - r16 > 18) & (sat > 20)
    ink = ((gray < gray_thresh) & (~is_blue) & (sat < 45)) | (gray < 50)
    return ink.astype(np.uint8), is_blue.astype(np.uint8)


def build_sheet_mask(shape_hw: tuple[int, int], exterior_px: list[list[float]], buffer_px: int = 55) -> np.ndarray:
    H, W = shape_hw
    mask = np.zeros((H, W), dtype=np.uint8)
    pts = np.round(np.asarray(exterior_px, dtype=np.float64)).astype(np.int32)
    cv2.fillPoly(mask, [pts], 1)
    if buffer_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (buffer_px * 2 + 1, buffer_px * 2 + 1))
        mask = cv2.dilate(mask, k)
    return mask


def vectorize_sheet(sheet: str, dbg: bool = False) -> dict:
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    sheet_polys = json.load(open(os.path.join(C.WORK_DIR, "sheet_polys.json")))
    tr = georef[sheet]
    px_per_ft = float(tr["px_per_ft"])
    ft_per_px = float(tr["ft_per_px"])

    img_path = C.rendered_image_path(sheet)
    bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(img_path)
    H, W = bgr.shape[:2]

    # Exact sheet mask (slightly buffered so outer boundary ink stays inside)
    sheet_mask = build_sheet_mask((H, W), sheet_polys[sheet]["exterior_px"], buffer_px=55)
    # Tight sheet bbox for fast processing
    ys_m, xs_m = np.where(sheet_mask > 0)
    y0, y1 = max(0, int(ys_m.min()) - 10), min(H, int(ys_m.max()) + 10)
    x0, x1 = max(0, int(xs_m.min()) - 10), min(W, int(xs_m.max()) + 10)

    sub_bgr = bgr[y0:y1, x0:x1]
    sub_mask = sheet_mask[y0:y1, x0:x1]
    sH, sW = sub_mask.shape

    ink, is_blue = extract_neutral_ink(sub_bgr, gray_thresh=185)
    ink = ink & sub_mask
    is_blue = is_blue & sub_mask

    # Filter out isolated small text digits / specks while keeping parcel lines & dashes
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    areas = stats[:, cv2.CC_STAT_AREA]
    bws = stats[:, cv2.CC_STAT_WIDTH]
    bhs = stats[:, cv2.CC_STAT_HEIGHT]
    max_dim = np.maximum(bws, bhs)
    min_dim = np.maximum(1, np.minimum(bws, bhs))
    keep_comp = (areas >= 1200) | (max_dim >= 100) | ((max_dim >= 32) & (max_dim / min_dim >= 3.2))
    keep_comp[0] = False
    line_ink = keep_comp[lbl].astype(np.uint8)

    # Also draw the exact sheet boundary ring (tight, slightly outside) to guarantee
    # outer parcels along Tilden Pond / town limit / map-sheet edges stay sealed!
    ring_pts = np.round(np.asarray(sheet_polys[sheet]["exterior_px"], dtype=np.float64)).astype(np.int32)
    ring_pts_sub = ring_pts - np.array([x0, y0])
    sheet_edge = np.zeros((sH, sW), dtype=np.uint8)
    cv2.polylines(sheet_edge, [ring_pts_sub], True, 1, thickness=4)

    # ArcMap draws blue streams/swamp hatching ON TOP of black parcel lines, punching
    # 2-15 px holes. Repair strictly where blue ink overlaps existing walls.
    blue_bridge = (
        cv2.morphologyEx(line_ink | sheet_edge, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        & cv2.dilate(is_blue, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        & cv2.dilate(line_ink | sheet_edge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    )
    line_ink = line_ink | blue_bridge

    # Also detect blue Tilden Pond shoreline as a barrier? Actually wait: parcels on the
    # shore of Tilden Pond have black property lines AND the Index sheet_poly already
    # traces Tilden Pond's exact shoreline! So sheet_edge seals Tilden Pond too!

    # Bridge tiny gaps in dashed lines (ROWs, match lines, old deed lines)
    dash_canvas = np.zeros_like(line_ink)
    dash_ids = np.where((areas >= 25) & (areas <= 5000) & (max_dim >= 18) & (max_dim <= 420))[0]
    for cid in dash_ids:
        if cid == 0:
            continue
        bx_c = int(stats[cid, cv2.CC_STAT_LEFT])
        by_c = int(stats[cid, cv2.CC_STAT_TOP])
        bw_c = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[cid, cv2.CC_STAT_HEIGHT])
        sub_c = (lbl[by_c:by_c + bh_c, bx_c:bx_c + bw_c] == cid)
        ys, xs = np.where(sub_c)
        if len(xs) < 12:
            continue
        pts = np.column_stack([xs, ys]).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        long_s, short_s = max(rw, rh), max(1.0, min(rw, rh))
        if long_s < 22 or short_s > 18 or long_s / short_s < 2.8:
            continue
        mean = pts.mean(axis=0)
        centered = pts - mean
        cov = np.cov(centered.T)
        _, evecs = np.linalg.eigh(cov)
        u = evecs[:, -1]
        proj = centered @ u
        pmin, pmax = float(proj.min()), float(proj.max())
        ext_px = 45.0
        pa = mean + u * (pmin - ext_px) + np.array([bx_c, by_c])
        pb = mean + u * (pmax + ext_px) + np.array([bx_c, by_c])
        cv2.line(
            dash_canvas,
            (int(round(pa[0])), int(round(pa[1]))),
            (int(round(pb[0])), int(round(pb[1]))),
            1,
            thickness=2,
        )

    # Slight morphological closing to seal anti-aliased line breaks without merging tiny lots
    closed = cv2.morphologyEx(
        line_ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    combined = closed | dash_canvas | sheet_edge
    walls = cv2.morphologyEx(
        combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )

    bg = (walls == 0).astype(np.uint8)
    # Keep only interior of sheet_mask (tighter: buffer 12 px) so exterior white margin
    # can't leak through
    inner_mask = build_sheet_mask((H, W), sheet_polys[sheet]["exterior_px"], buffer_px=12)[y0:y1, x0:x1]
    bg = bg & inner_mask

    n_bg, lbl_bg, st_bg, _ = cv2.connectedComponentsWithStats(bg, 4)

    border_ids = set(np.unique(np.concatenate([
        lbl_bg[0, :], lbl_bg[-1, :], lbl_bg[:, 0], lbl_bg[:, -1]
    ])))
    border_ids.discard(0)

    min_area_px = int(C.MIN_PARCEL_FT2 * (px_per_ft ** 2))
    max_area_px = int(0.55 * sH * sW)
    min_inradius_px = 5.0 * px_per_ft  # >= 10 ft wide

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
        # Reject connected road networks (wide at intersections, ultra-low compactness)
        # and narrow road/easement strips, while preserving compact tiny lots.
        is_compact_tiny = compact >= 0.35 and dmax_ft >= 12.0
        if (compact < 0.025 and dmax_ft < 100.0) or (
            not is_compact_tiny
            and (
                dmax_ft < C.ROAD_SLIVER_HALFWIDTH_FT
                or (dmax_ft < C.ROAD_NARROW_HALFWIDTH_FT and compact < C.ROAD_NARROW_COMPACT)
            )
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
        "image_wh": [W, H],
        "crop_xyxy": [x0, y0, x1, y1],
        "px_per_ft": px_per_ft,
        "ft_per_px": ft_per_px,
        "n_parcels": len(polys),
        "total_acres": round(sum(p["area_acres_scale"] for p in polys), 1),
        "sheet_acres": sheet_polys[sheet]["area_acres"],
        "rejected": rej,
        "parcels": polys,
    }
    out_path = os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")
    with open(out_path, "w") as f:
        json.dump(out, f)

    if dbg:
        prev = sub_bgr.copy()
        overlay = prev.copy()
        rng = np.random.default_rng(42 + int(sheet))
        for p in polys:
            color = [int(c) for c in rng.integers(80, 235, size=3)]
            pts = np.array(p["rings"][0], np.int32) - np.array([x0, y0])
            cv2.fillPoly(overlay, [pts], color)
            for h_ring in p["rings"][1:]:
                hpts = np.array(h_ring, np.int32) - np.array([x0, y0])
                cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        prev = cv2.addWeighted(overlay, 0.45, prev, 0.55, 0)
        for p in polys:
            for ri, ring in enumerate(p["rings"]):
                pts = np.array(ring, np.int32) - np.array([x0, y0])
                cv2.polylines(prev, [pts], True, (0, 0, 220) if ri else (0, 120, 0), 2)
            px_c, py_c = int(p["pos_px"][0] - x0), int(p["pos_px"][1] - y0)
            cv2.putText(prev, str(p["id"]), (px_c - 10, py_c + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 0, 0), 2)
        sc = 2200 / max(sH, sW)
        prev = cv2.resize(prev, (int(sW * sc), int(sH * sc)))
        d = os.path.join(C.QA_DIR, "vectorize")
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f"map_{sheet}.poly.png"), prev)

    print(
        f"map_{sheet}: {out['n_parcels']:3d} parcels  {out['total_acres']:7.1f} / {out['sheet_acres']:.1f} ac "
        f"({100 * out['total_acres'] / out['sheet_acres']:.1f}%)  rej={rej}",
        flush=True,
    )
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dbg = "--dbg" in sys.argv
    sheets = args or C.ALL_SHEETS
    for s in sheets:
        vectorize_sheet(s, dbg=dbg)


if __name__ == "__main__":
    main()
