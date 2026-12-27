"""Stage 1: vectorize all 12 Vienna, ME 2026 tax-map panels (pages 2-11; Map 5
split into 5A/5B, Map 9 split into main 9 + Egypt Pond insert 9I) into clean
pixel-space polygons and 4x-downsampled wall masks for georeferencing.

Outputs per panel:
  * data/vienna/work/panel_<panel>.polys.json
  * data/vienna/work/panel_<panel>.walls4x.png
  * qa/vienna/vectorize/panel_<panel>.poly.png  (when --dbg)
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

# Exact inner neatline bounding polygons (full-page 5400x3600 pixel coords)
PANEL_MASKS: dict[str, list[tuple[int, int]]] = {
    "2":  [(118, 118), (5276, 118), (5276, 3272), (118, 3272)],
    "3":  [(118, 118), (5279, 118), (5279, 3281), (118, 3281)],
    "4":  [(120, 120), (5274, 120), (5274, 3244), (120, 3244)],
    "5A": [(120, 120), (2995, 120), (3408, 1400), (3412, 3290), (120, 3290)],
    "5B": [(3010, 120), (5280, 120), (5280, 3290), (3590, 3290), (3505, 2500), (3420, 1400)],
    "6":  [(118, 118), (5279, 118), (5279, 3309), (118, 3309)],
    "7":  [(118, 118), (5278, 118), (5278, 3302), (118, 3302)],
    "8":  [(143, 133), (5248, 133), (5248, 3458), (2905, 3458), (2905, 3145), (143, 3145)],
    "9I": [(119, 119), (2290, 119), (2200, 300), (410, 3295), (119, 3295)],
    "9":  [(2310, 119), (5279, 119), (5279, 3298), (430, 3298), (2220, 300)],
    "10": [(131, 101), (5291, 101), (5291, 3287), (131, 3287)],
    "11": [(118, 118), (5279, 118), (5279, 3303), (118, 3303)],
}

# Only erase guaranteed-exterior north arrows / scale bars (never cross a town line!)
ERASE_RECTS: dict[str, list[tuple[int, int, int, int]]] = {
    "2":  [(240, 150, 1020, 335), (4930, 170, 5260, 1000)],
    "3":  [(4280, 1340, 5150, 1510), (4640, 180, 5120, 1000)],
    "4":  [(4280, 900, 5120, 1070), (3240, 400, 4520, 815)],
    "5A": [(1920, 640, 2630, 890), (2380, 2940, 3180, 3140)],
    "5B": [(4570, 470, 5100, 1100)],
    "6":  [(4440, 180, 5270, 470), (4820, 1570, 5180, 2280)],
    "7":  [(4320, 1890, 5200, 2050), (1580, 570, 2270, 990)],
    "8":  [(4380, 1000, 5200, 1190), (4380, 570, 5100, 940)],
    "9I": [(400, 540, 810, 1030)],
    "9":  [(3470, 2880, 4380, 3050), (730, 2720, 1530, 2970)],
    "10": [(1320, 3040, 2180, 3240), (4950, 220, 5280, 1000)],
    "11": [(160, 1420, 930, 1590), (4730, 1100, 5130, 1840)],
}

# Measured scale bar widths (1600 ft = ~601 px on 36x24" Arch D at 1"=400', 150 dpi)
SCALE_PX_PER_FT: dict[str, float] = {
    "2":  601.0 / 1600.0,
    "3":  602.0 / 1600.0,
    "4":  599.0 / 1600.0,
    "5A": 603.0 / 1600.0,
    "5B": 603.0 / 1600.0,
    "6":  601.0 / 1600.0,
    "7":  601.0 / 1600.0,
    "8":  601.0 / 1600.0,
    "9I": 602.0 / 1600.0,
    "9":  602.0 / 1600.0,
    "10": 603.0 / 1600.0,
    "11": 601.0 / 1600.0,
}

# Optional straight closing lines (full-page pixel coords) where a sheet's outer
# match-line border is left open or broken by "MATCH SHEET" lettering.
# Keep these strictly along actual drawn match lines / open sheet borders.
CLOSING_LINES: dict[str, list[tuple[tuple[int, int], tuple[int, int]]]] = {
    "2": [
        ((480, 395), (4695, 395)),     # NEW SHARON town line
        ((4695, 395), (4695, 3055)),   # MATCH SHEET 3 edge (lots 33, 32, 38, 45)
        ((480, 3055), (4695, 3055)),   # bottom match line (p/o 5A/39, 9-1-5, 45, 46)
    ],
    "3": [
        ((395, 412), (4415, 412)),     # NEW SHARON town line
        ((395, 412), (395, 3110)),     # MATCH SHEET TWO left edge
        ((395, 3110), (1500, 3110)),   # MATCH SHEET SIX bottom-left
        ((1500, 2675), (3640, 2675)),  # MATCH SHEET SEVEN bottom
        ((4165, 412), (3640, 2675)),   # PLYMOUTH LINE / MATCH SHEET FOUR
    ],
    "4": [
        ((425, 320), (620, 340)),       # top-left bridge
        ((425, 320), (425, 1650)),      # MATCH SHEET 8
        ((425, 1650), (240, 2000)),     # jog left
        ((240, 2000), (444, 2240)),     # McGaffey Mtn jog back
        ((444, 2240), (444, 3160)),     # bottom-left vertical
        ((444, 3160), (3210, 3160)),    # bottom horizontal
        ((3210, 3160), (3210, 2440)),   # ROME vertical
        ((3210, 2440), (5109, 3160)),   # ROME diagonal
        ((5109, 3160), (5109, 1730)),   # ROME east
        ((5109, 1730), (3845, 1245)),   # NEW SHARON / ROME
        ((3845, 1245), (3845, 937)),    # NE step
        ((3845, 937), (2065, 615)),     # MATCH SHEET 3
        ((2065, 615), (2035, 765)),     # step
        ((2035, 765), (620, 340)),      # MATCH SHEET 7
        # Split 4-6 (south) from 4-1 (Kennebec Highlands / north) along Mountain Rd
        ((920, 1450), (1490, 1790)),
        ((1490, 1790), (2000, 1940)),
        ((2000, 1940), (2420, 2170)),
        ((2420, 2170), (2950, 2490)),
        ((2950, 2490), (3210, 2550)),
    ],
    "5A": [
        ((3395, 1410), (3395, 2700)),   # MATCH SHEET TWO right edge (lots 5-3, 39)
    ],
    "5B": [
        ((3095, 540), (3720, 300)),     # MATCH SHEET 6 top dashed edge (lot 42)
        ((3095, 540), (3200, 650)),     # lot 42 west corner close
    ],
    "6": [
        ((560, 405), (4320, 405)),      # MATCH SHEET TWO / THREE top edge
        ((2000, 3115), (3100, 3115)),   # MATCH SHEET TEN bottom-center (lots 40, 70)
        ((4695, 1900), (4695, 2550)),   # lot 65 east edge gap
        ((4690, 2545), (4950, 2545)),   # lot 65 bottom step
        ((4950, 2545), (4950, 3018)),   # lot 65 right edge
        ((4420, 3018), (4950, 3018)),   # lot 65 bottom edge (past Z-tick)
        ((3800, 3140), (4310, 3140)),   # lot 66 bottom edge
        ((4310, 3018), (4310, 3140)),   # lot 66 corner step
    ],
    "7": [
        ((3795, 840), (4310, 2865)),    # MATCH SHEET THREE right edge
        ((2880, 2875), (3890, 2875)),   # MATCH SHEET 4 bottom
        ((3890, 2875), (3890, 2910)),
        ((3890, 2910), (4310, 2910)),
        ((200, 2950), (2800, 2740)),    # PLYMOUTH LINE bottom-left
    ],
    "8": [
        ((1480, 200), (2700, 235)),     # MATCH SHEET 10 / PLYMOUTH LINE
        ((2700, 235), (4165, 295)),     # MATCH SHEET SEVEN
        ((4165, 295), (4460, 2180)),    # MATCH SHEET FOUR
        ((4460, 2180), (4690, 3360)),   # ROME east
        ((4690, 3360), (3240, 3440)),   # ROME south
        ((3240, 3440), (3150, 2845)),   # step
        ((3150, 2845), (1440, 2850)),   # MOUNT VERNON south
        ((1440, 2850), (1390, 2475)),   # step
        ((1390, 2475), (995, 2510)),
        ((995, 2510), (960, 2310)),
        ((960, 2310), (410, 2360)),
        ((245, 580), (410, 2360)),      # MOUNT VERNON west
    ],
    "9I": [
        ((2190, 330), (455, 3290)),     # CHESTERVILLE dashed border (lot 2)
        ((310, 1570), (705, 2765)),     # lot 2 dashed west edge
        ((705, 2765), (960, 2475)),     # lot 2 south corner to Chesterville line
    ],
    "9": [
        ((2250, 310), (4700, 310)),     # MATCH INSERT top
        ((2250, 310), (610, 3260)),     # CHESTERVILLE left
        ((1015, 2240), (1615, 3180)),   # MATCH SHEET 11 bottom-left
    ],
    "10": [
        ((185, 320), (4980, 320)),      # MATCH SHEET SIX / SEVEN full top
        ((4390, 300), (4990, 300)),     # lot 75 top bridge
        ((4990, 260), (4840, 1100)),    # PLYMOUTH LINE / MATCH SHEET EIGHT (lots 75, 78)
        ((4770, 1280), (5210, 2100)),   # SEE MAP 8
        ((2450, 2000), (2650, 2930)),   # Klir Beck Rd dashed bridge (lots 16, 6, 15, 20)
        ((1165, 2925), (3600, 2925)),   # MATCH SHEET ELEVEN bottom
        ((800, 2925), (1165, 2925)),    # bottom-left bridge to Bean Farm Rd
    ],
    "11": [
        ((1215, 580), (1615, 650)),     # lot 78 top-left
        ((1615, 650), (3100, 550)),     # MATCH SHEET TEN top-left
        ((3100, 550), (4415, 410)),     # MATCH SHEET TEN top-right
        ((470, 2520), (1440, 3260)),    # Lane Brook dashed town line (lot 23)
    ],
}


def extract_neutral_ink(bgr: np.ndarray, gray_thresh: int = 200) -> np.ndarray:
    """Keep neutral dark ink (parcel walls, roads, boundaries) and drop colored
    annotations such as purple conservation-easement arrows."""
    b, g, r = cv2.split(bgr.astype(np.int16))
    sat = np.maximum(np.maximum(b, g), r) - np.minimum(np.minimum(b, g), r)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ink = (gray < gray_thresh) & (sat < 35)
    return ink.astype(np.uint8)


def build_panel_mask(shape_hw: tuple[int, int], panel: str) -> np.ndarray:
    H, W = shape_hw
    mask = np.zeros((H, W), dtype=np.uint8)
    pts = np.asarray(PANEL_MASKS[panel], dtype=np.int32)
    cv2.fillPoly(mask, [pts], 1)
    for x0, y0, x1, y1 in ERASE_RECTS.get(panel, []):
        cv2.rectangle(mask, (x0, y0), (x1, y1), 0, thickness=-1)
    return mask


def vectorize_panel(panel: str, dbg: bool = False) -> dict:
    C.ensure_dirs()
    img_path = C.panel_image_path(panel)
    bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(img_path)
    H, W = bgr.shape[:2]
    px_per_ft = SCALE_PX_PER_FT[panel]
    ft_per_px = 1.0 / px_per_ft

    panel_mask = build_panel_mask((H, W), panel)
    ys_m, xs_m = np.where(panel_mask > 0)
    y0, y1 = max(0, int(ys_m.min()) - 4), min(H, int(ys_m.max()) + 4)
    x0, x1 = max(0, int(xs_m.min()) - 4), min(W, int(xs_m.max()) + 4)

    sub_bgr = bgr[y0:y1, x0:x1]
    sub_mask = panel_mask[y0:y1, x0:x1]
    sH, sW = sub_mask.shape

    ink = extract_neutral_ink(sub_bgr, gray_thresh=225) & sub_mask

    # Filter out small text digits & specks while preserving parcel lines & dashes
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    areas = stats[:, cv2.CC_STAT_AREA]
    bws = stats[:, cv2.CC_STAT_WIDTH]
    bhs = stats[:, cv2.CC_STAT_HEIGHT]
    max_dim = np.maximum(bws, bhs)
    min_dim = np.maximum(1, np.minimum(bws, bhs))
    keep_comp = (areas >= 400) | (max_dim >= 48) | ((max_dim >= 15) & (max_dim / min_dim >= 2.8))
    keep_comp[0] = False
    line_ink = keep_comp[lbl].astype(np.uint8)

    # Save 4x downsampled wall mask (before dash extension) for chamfer georeferencing
    w4 = cv2.resize(
        (line_ink * 255).astype(np.uint8),
        (max(1, sW // 4), max(1, sH // 4)),
        interpolation=cv2.INTER_AREA,
    )
    _, w4 = cv2.threshold(w4, 25, 255, cv2.THRESH_BINARY)
    cv2.imwrite(os.path.join(C.WORK_DIR, f"panel_{panel}.walls4x.png"), w4)

    # Bridge gaps in dashed private roads, discontinued roads, match lines, and town borders.
    dash_canvas = np.zeros_like(line_ink)
    dash_ids = np.where((areas >= 16) & (areas <= 2800) & (max_dim >= 14) & (max_dim <= 260))[0]
    for cid in dash_ids:
        if cid == 0:
            continue
        bx_c = int(stats[cid, cv2.CC_STAT_LEFT])
        by_c = int(stats[cid, cv2.CC_STAT_TOP])
        bw_c = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[cid, cv2.CC_STAT_HEIGHT])
        sub_c = lbl[by_c:by_c + bh_c, bx_c:bx_c + bw_c] == cid
        ys, xs = np.where(sub_c)
        if len(xs) < 10:
            continue
        step = max(1, len(xs) // 80)
        pts = np.column_stack([xs[::step], ys[::step]]).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        long_s, short_s = max(rw, rh), max(1.0, min(rw, rh))
        if long_s < 15 or short_s > 16 or long_s / short_s < 2.8:
            continue
        mean = pts.mean(axis=0)
        centered = pts - mean
        cov = np.cov(centered.T)
        _, evecs = np.linalg.eigh(cov)
        u = evecs[:, -1]
        proj = centered @ u
        pmin, pmax = float(proj.min()), float(proj.max())
        ext_px = 60.0
        pa = mean + u * (pmin - ext_px) + np.array([bx_c, by_c])
        pb = mean + u * (pmax + ext_px) + np.array([bx_c, by_c])
        cv2.line(
            dash_canvas,
            (int(round(pa[0])), int(round(pa[1]))),
            (int(round(pb[0])), int(round(pb[1]))),
            1,
            thickness=2,
        )

    for (ax, ay), (bx, by) in CLOSING_LINES.get(panel, []):
        cv2.line(dash_canvas, (ax - x0, ay - y0), (bx - x0, by - y0), 1, thickness=4)

    closed = cv2.morphologyEx(
        line_ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    walls = cv2.morphologyEx(
        closed | dash_canvas,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )

    bg = (walls == 0).astype(np.uint8)
    n_bg, lbl_bg, st_bg, _ = cv2.connectedComponentsWithStats(bg, 4)

    border_ids = set(
        np.unique(
            np.concatenate([lbl_bg[0, :], lbl_bg[-1, :], lbl_bg[:, 0], lbl_bg[:, -1]])
        )
    )
    border_ids.discard(0)
    edge_band = cv2.dilate((sub_mask == 0).astype(np.uint8), np.ones((5, 5), np.uint8))
    outside_touch = set(np.unique(lbl_bg[edge_band > 0]))
    outside_touch.discard(0)
    border_ids |= outside_touch

    min_area_px = int(1500.0 * (px_per_ft ** 2))
    max_area_px = int(0.85 * sH * sW)
    min_inradius_px = 3.0 * px_per_ft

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
        px_area = float(cv2.contourArea(ext)) - sum(
            cv2.contourArea(np.array(h)) for h in holes
        )
        if px_area < min_area_px:
            rej["area"] += 1
            continue

        perim = sum(cv2.arcLength(np.array(r, np.int32), True) for r in rings)
        compact = float(4 * np.pi * px_area / (perim ** 2)) if perim > 0 else 0.0
        dmax_ft = dmax * ft_per_px
        is_compact_tiny = compact >= 0.30 and dmax_ft >= 8.0
        if (compact < 0.02 and dmax_ft < 80.0) or (
            not is_compact_tiny
            and (dmax_ft < 18.0 or (dmax_ft < 40.0 and compact < 0.16))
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
            "panel": panel,
            "map": C.PANELS[panel]["map"],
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
            cand = tree.query(g)
            cnt = sum(1 for j in cand if j != gi and pg.contains(cents[j]))
            if cnt >= C.CONTAINER_MIN_ENCLOSED:
                rej["container"] += 1
            else:
                keep.append(polys[gi])
        polys = keep

    out = {
        "panel": panel,
        "map": C.PANELS[panel]["map"],
        "page": C.PANELS[panel]["page"],
        "image_wh": [W, H],
        "crop_xyxy": [x0, y0, x1, y1],
        "px_per_ft": px_per_ft,
        "ft_per_px": ft_per_px,
        "n_parcels": len(polys),
        "total_acres": round(sum(p["area_acres_scale"] for p in polys), 1),
        "rejected": rej,
        "parcels": polys,
    }
    out_path = os.path.join(C.WORK_DIR, f"panel_{panel}.polys.json")
    with open(out_path, "w") as f:
        json.dump(out, f)

    if dbg:
        prev = sub_bgr.copy()
        overlay = prev.copy()
        rng = np.random.default_rng(abs(hash(panel)) % 10000)
        for p in polys:
            color = [int(c) for c in rng.integers(80, 235, size=3)]
            pts = np.array(p["rings"][0], np.int32) - np.array([x0, y0])
            cv2.fillPoly(overlay, [pts], color)
            for hr in p["rings"][1:]:
                hpts = np.array(hr, np.int32) - np.array([x0, y0])
                cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        prev = cv2.addWeighted(overlay, 0.45, prev, 0.55, 0)
        for p in polys:
            for ri, ring in enumerate(p["rings"]):
                pts = np.array(ring, np.int32) - np.array([x0, y0])
                cv2.polylines(prev, [pts], True, (0, 0, 220) if ri else (0, 120, 0), 2)
            px_c, py_c = int(p["pos_px"][0] - x0), int(p["pos_px"][1] - y0)
            cv2.putText(prev, str(p["id"]), (px_c - 10, py_c + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 0, 0), 1)
        sc = 1800 / max(sH, sW)
        prev = cv2.resize(prev, (int(sW * sc), int(sH * sc)))
        d = os.path.join(C.QA_DIR, "vectorize")
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f"panel_{panel}.poly.png"), prev)

    print(
        f"panel_{panel:3s}: {out['n_parcels']:3d} polys  {out['total_acres']:7.1f} ac  rej={rej}",
        flush=True,
    )
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dbg = "--dbg" in sys.argv
    panels = args or C.ALL_PANELS
    if len(panels) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(4, len(panels))) as ex:
            futs = [ex.submit(vectorize_panel, p, dbg) for p in panels]
            for fut in futs:
                fut.result()
    else:
        vectorize_panel(panels[0], dbg=dbg)


if __name__ == "__main__":
    main()
