"""Stage 2: Vectorize Garland, ME 300 DPI color tax-map sheets into clean,
disjoint parcel polygons in pixel coordinates.

Each sheet (1..13) is a razor-sharp LatLong Logic digital-export raster:
  * Neutral dark ink = property lines, road casings, neatline, lot labels.
  * Light blue = hydrology (Garland Pond, West Garland Pond, Allen Stream).
  * Official sheet polygon from legend_north.png masks out neighboring P/O
    sheet parcels, title block, legend, north arrow, scale bar, and borders.

Outputs:
  * data/garland/work/map_<sheet>.polys.json
  * qa/garland/vectorize/map_<sheet>.poly.png  (when --dbg)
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


def extract_neutral_ink(bgr: np.ndarray, gray_thresh: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Color-separate Garland's LatLong Logic 300 DPI maps:
      * Property lines & pond shorelines = DEEP BLUE (b - r > 28, b - g > 6)
      * Road casings = BLACK / NEUTRAL DARK (gray < 200, sat < 60) — catches blue/black blend pixels!
      * Lot numbers = RED (r - b > 22, r - g > 18) -> EXCLUDED from walls!
    Returns (wall_ink, light_blue_water_mask).
    """
    b, g, r = cv2.split(bgr)
    b16, g16, r16 = b.astype(np.int16), g.astype(np.int16), r.astype(np.int16)
    sat = np.maximum(np.maximum(b16, g16), r16) - np.minimum(np.minimum(b16, g16), r16)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    is_red = (r16 - b16 > 22) & (r16 - g16 > 18)
    is_blue_line = (b16 - r16 > 28) & (b16 - g16 > 6)
    is_black_line = (gray < gray_thresh) & (sat < 60) & (~is_red)
    ink = (is_blue_line | is_black_line) & (~is_red)
    # Pale cyan water tint (if any) separate from deep-blue parcel lines
    is_pale_water = (b16 - r16 > 8) & (gray > 195) & (~is_blue_line)
    return ink.astype(np.uint8), is_pale_water.astype(np.uint8)


def build_sheet_mask(shape_hw: tuple[int, int], exterior_px: list[list[float]], buffer_px: int = 40) -> np.ndarray:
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
    fx0, fy0, fx1, fy1 = tr["frame_xyxy"]

    img_path = C.sheet_image_path(sheet)
    bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(img_path)
    H, W = bgr.shape[:2]

    # Build mask intersected with sheet map frame (never bleed into sidebar!)
    frame_mask = np.zeros((H, W), dtype=np.uint8)
    frame_mask[fy0:fy1, fx0:fx1] = 1
    if sheet == "13":
        # Map 13 includes village lots 13-1, 13-2, 13-2-1, 13-2-2, 13-3 on the south shore
        # of Garland Pond, which sit slightly outside legend_north's bold Sheet 13 polygon.
        # Keep the full map frame and exclude P/O neighbor parcels during clip_merge!
        sheet_mask = frame_mask.copy()
        inner_mask_full = frame_mask.copy()
    else:
        buf_px = 28
        inner_buf = 8
        sheet_mask = build_sheet_mask((H, W), sheet_polys[sheet]["exterior_px"], buffer_px=buf_px) & frame_mask
        inner_mask_full = build_sheet_mask((H, W), sheet_polys[sheet]["exterior_px"], buffer_px=inner_buf) & frame_mask

    ys_m, xs_m = np.where(sheet_mask > 0)
    if len(xs_m) == 0:
        raise RuntimeError(f"Empty sheet mask for map_{sheet}")
    y0, y1 = max(0, int(ys_m.min()) - 8), min(H, int(ys_m.max()) + 8)
    x0, x1 = max(0, int(xs_m.min()) - 8), min(W, int(xs_m.max()) + 8)

    sub_bgr = bgr[y0:y1, x0:x1]
    sub_mask = sheet_mask[y0:y1, x0:x1]
    sH, sW = sub_mask.shape

    ink, is_blue = extract_neutral_ink(sub_bgr, gray_thresh=200)
    ink = ink & sub_mask
    is_blue = is_blue & sub_mask

    # Filter out isolated small black text (acreages/dimensions/road names) while keeping
    # ALL deep-blue property lines + black road casings + dashes!
    b_s, g_s, r_s = cv2.split(sub_bgr)
    is_blue_line = ((b_s.astype(np.int16) - r_s.astype(np.int16) > 28) & (b_s.astype(np.int16) - g_s.astype(np.int16) > 6) & (sub_mask > 0))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    areas = stats[:, cv2.CC_STAT_AREA]
    bws = stats[:, cv2.CC_STAT_WIDTH]
    bhs = stats[:, cv2.CC_STAT_HEIGHT]
    max_dim = np.maximum(bws, bhs)
    min_dim = np.maximum(1, np.minimum(bws, bhs))
    if sheet == "13":
        keep_comp = (areas >= 900) | (max_dim >= 95) | ((max_dim >= 38) & (max_dim / min_dim >= 4.2))
    else:
        keep_comp = (areas >= 320) | (max_dim >= 58) | ((max_dim >= 28) & (max_dim / min_dim >= 4.0))
    keep_comp[0] = False
    # Always preserve deep-blue property lines even for tiny lots (remove only specks < 12 px!)
    nb_l, lbl_bl, st_bl, _ = cv2.connectedComponentsWithStats(is_blue_line.astype(np.uint8), 8)
    keep_bl = (st_bl[:, cv2.CC_STAT_AREA] >= 12) & (np.maximum(st_bl[:, cv2.CC_STAT_WIDTH], st_bl[:, cv2.CC_STAT_HEIGHT]) >= 8)
    keep_bl[0] = False
    bl_mask = keep_bl[lbl_bl].astype(np.uint8)
    # Dilate blue lines slightly ONLY into nearby dark/black pixels? No: 1px close bridges anti-aliasing knockout gaps!
    line_ink = (keep_comp[lbl] | bl_mask).astype(np.uint8)

    # Seal exact sheet boundary ring (on Map 13, seal the map frame edge instead so south-of-pond lots stay open)
    sheet_edge = np.zeros((sH, sW), dtype=np.uint8)
    if sheet == "13":
        sheet_edge[:3, :] = 1
        sheet_edge[-3:, :] = 1
        sheet_edge[:, :3] = 1
        sheet_edge[:, -3:] = 1
    else:
        ring_pts = np.round(np.asarray(sheet_polys[sheet]["exterior_px"], dtype=np.float64)).astype(np.int32)
        ring_pts_sub = ring_pts - np.array([x0, y0])
        cv2.polylines(sheet_edge, [ring_pts_sub], True, 1, thickness=3)

    # Repair blue hydrology overprints (streams/pond shorelines drawn over black lines)
    blue_bridge = (
        cv2.morphologyEx(line_ink | sheet_edge, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        & cv2.dilate(is_blue, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        & cv2.dilate(line_ink | sheet_edge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    )
    line_ink = line_ink | blue_bridge

    # Bridge short gaps in dashed lines (historic/subdivision/ROW lines) — require high aspect so digits never bridge
    dash_canvas = np.zeros_like(line_ink)
    min_d_area = 28 if sheet == "13" else 16
    min_d_len = 28 if sheet == "13" else 20
    ext_px = 38.0 if sheet == "13" else 18.0
    dash_ids = np.where((areas >= min_d_area) & (areas <= 3500) & (max_dim >= min_d_len) & (max_dim <= 350))[0]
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
        if long_s < min_d_len or short_s > 8 or long_s / short_s < 4.5:
            continue
        mean = pts.mean(axis=0)
        centered = pts - mean
        cov = np.cov(centered.T)
        _, evecs = np.linalg.eigh(cov)
        u = evecs[:, -1]
        proj = centered @ u
        pmin, pmax = float(proj.min()), float(proj.max())
        pa = mean + u * (pmin - ext_px) + np.array([bx_c, by_c])
        pb = mean + u * (pmax + ext_px) + np.array([bx_c, by_c])
        cv2.line(dash_canvas, (int(round(pa[0])), int(round(pa[1]))),
                 (int(round(pb[0])), int(round(pb[1]))), 1, thickness=2)

    # Also treat large blue water bodies (Garland Pond, West Garland Pond) as excluded walls
    # so pond interiors do not become fake parcel polygons!
    n_bl, lbl_bl, st_bl, _ = cv2.connectedComponentsWithStats(is_blue, 8)
    big_pond_px = 4000 if sheet == "13" else 600
    pond_wall = np.zeros_like(line_ink)
    for bi in range(1, n_bl):
        if st_bl[bi, cv2.CC_STAT_AREA] >= big_pond_px:
            pond_wall[lbl_bl == bi] = 1

    # Morphological closing (5x5 seals knockout gaps under text/road labels without pinching lots)
    ck = 5
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck))
    closed = cv2.morphologyEx(line_ink, cv2.MORPH_CLOSE, kernel)
    combined = closed | dash_canvas | sheet_edge | pond_wall
    walls = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

    bg = (walls == 0).astype(np.uint8)
    inner_mask = inner_mask_full[y0:y1, x0:x1]
    bg = bg & inner_mask

    n_bg, lbl_bg, st_bg, _ = cv2.connectedComponentsWithStats(bg, 4)
    border_ids = set(np.unique(np.concatenate([
        lbl_bg[0, :], lbl_bg[-1, :], lbl_bg[:, 0], lbl_bg[:, -1]
    ])))
    border_ids.discard(0)

    min_area_px = max(60, int(C.MIN_PARCEL_FT2 * (px_per_ft ** 2)))
    max_area_px = int(0.60 * sH * sW)
    min_inradius_px = max(2.8, 5.0 * px_per_ft)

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
        is_compact_tiny = compact >= 0.35 and dmax_ft >= 12.0
        if (compact < 0.032 and dmax_ft < 120.0) or (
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
                cv2.fillPoly(overlay, [np.array(h_ring, np.int32) - np.array([x0, y0])], (255, 255, 255))
        prev = cv2.addWeighted(overlay, 0.45, prev, 0.55, 0)
        for p in polys:
            for ri, ring in enumerate(p["rings"]):
                pts = np.array(ring, np.int32) - np.array([x0, y0])
                cv2.polylines(prev, [pts], True, (0, 0, 220) if ri else (0, 120, 0), 2)
            px_c, py_c = int(p["pos_px"][0] - x0), int(p["pos_px"][1] - y0)
            cv2.putText(prev, str(p["id"]), (px_c - 10, py_c + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 0, 0), 1)
        sc = min(1.0, 2200 / max(sH, sW))
        if sc < 1.0:
            prev = cv2.resize(prev, (int(sW * sc), int(sH * sc)))
        d = os.path.join(C.QA_DIR, "vectorize")
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f"map_{sheet}.poly.png"), prev)

    print(
        f"map_{sheet:2s}: {out['n_parcels']:3d} parcels  {out['total_acres']:7.1f} / {out['sheet_acres']:.1f} ac "
        f"({100 * out['total_acres'] / max(1.0, out['sheet_acres']):.1f}%)  rej={rej}",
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
