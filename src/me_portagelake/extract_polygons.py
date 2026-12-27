"""Stage 3: Vectorize all 26 Portage Lake tax-map sheets (1-9, 1A, 4A, 10-24) into
clean, disjoint pixel-space parcel polygons.

Uses connected-component filtering to remove crisp 1-bit text labels & swamp tufts
while preserving parcel lines, shoreline curves, and road ROWs. On base sheets (1-9),
collinearly bridges dash-dot town/match lines; on inset sheets (10-24), preserves
un-bridged shoreline setback dashes and keeps tiny compact garage lots (Map 22).

Outputs:
  data/portagelake/work/map_<sheet>.polys.json
  qa/portagelake/vectorize/map_<sheet>.poly.png  (with --dbg)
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


def load_georef(sheet: str) -> dict:
    fname = "georef_base.json" if sheet in C.BASE_SHEETS else "georef_insets.json"
    return json.load(open(os.path.join(C.WORK_DIR, fname)))[sheet]


def mask_sheet_chrome(bw: np.ndarray, sheet: str) -> np.ndarray:
    """Zero out title block, sheet margins, scan stripes, scale bars, and inset legends."""
    H, W = bw.shape
    bw[:, 4240:] = 0
    bw[:50, :] = 0
    bw[3225:, :] = 0
    if sheet in ("17", "18", "19", "20", "21", "22", "23"):
        bw[:, :350] = 0
    else:
        bw[:, :40] = 0
    # Scale bar / total-lots corner
    if sheet == "15":
        bw[2650:, 3250:] = 0
    else:
        bw[2950:, 3450:] = 0
    # Sheet-specific non-map legends
    if sheet == "5":
        bw[:1700, 3680:] = 0  # lot-name / 911 table on right
    elif sheet == "17":
        bw[2600:, :650] = 0   # legend lower-left
    elif sheet == "22":
        bw[:650, :1000] = 0   # owner list upper-left
    return bw


def connect_collinear_gaps(walls: np.ndarray, max_gap: float = 120.0, max_ang_deg: float = 15.0) -> np.ndarray:
    """Seal white-out/erased gaps (e.g. 911 house numbers erased from road lines on Map 24)
    by finding straight-line endpoints and joining pairs that face each other collinearly."""
    # Skeletonize lightly? Fast pure-OpenCV approach: find thin straight segment endpoints via
    # morphological thinning? Even faster: cv2.HoughLinesP finds straight segments >= 40 px!
    lines = cv2.HoughLinesP(walls, 1, np.pi / 360, threshold=35, minLineLength=45, maxLineGap=10)
    if lines is None:
        return np.zeros_like(walls)
    segs = []
    for x1, y1, x2, y2 in lines[:, 0]:
        dx, dy = float(x2 - x1), float(y2 - y1)
        L = float(np.hypot(dx, dy))
        if L < 45.0:
            continue
        ux, uy = dx / L, dy / L
        # Store both endpoints with outward unit direction
        segs.append((float(x1), float(y1), -ux, -uy))
        segs.append((float(x2), float(y2), ux, uy))
    if not segs:
        return np.zeros_like(walls)
    # Build KD-tree on endpoints (ignore endpoints that already continue in ink!)
    from scipy.spatial import cKDTree
    arr = np.array(segs, dtype=np.float64)
    H, W = walls.shape
    # Keep only TRUE dangling endpoints (no ink 12-22 px ahead along outward dir)
    probe_x = np.clip(np.round(arr[:, 0] + 14.0 * arr[:, 2]).astype(np.int32), 0, W - 1)
    probe_y = np.clip(np.round(arr[:, 1] + 14.0 * arr[:, 3]).astype(np.int32), 0, H - 1)
    # Check 5x5 neighborhood around probe
    dil = cv2.dilate(walls, np.ones((7, 7), np.uint8))
    dangling = dil[probe_y, probe_x] == 0
    arr = arr[dangling]
    if len(arr) < 2:
        return np.zeros_like(walls)

    cos_thr = float(np.cos(np.radians(max_ang_deg)))
    tree = cKDTree(arr[:, :2])
    pairs = tree.query_pairs(r=max_gap)
    canvas = np.zeros_like(walls)
    for i, j in pairs:
        x1, y1, u1x, u1y = arr[i]
        x2, y2, u2x, u2y = arr[j]
        vx, vy = x2 - x1, y2 - y1
        d = float(np.hypot(vx, vy))
        if d < 5.0:
            continue
        vx /= d; vy /= d
        # Both outward tangents must point directly toward each other!
        if (u1x * vx + u1y * vy) >= cos_thr and (u2x * (-vx) + u2y * (-vy)) >= cos_thr:
            cv2.line(canvas, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), 1, thickness=3)
    return canvas


def bridge_dashes(ink: np.ndarray, lbl: np.ndarray, stats: np.ndarray, ext_px: float = 55.0) -> np.ndarray:
    """Extend elongated straight dashes (match lines & dash-dot town boundaries) on base sheets."""
    canvas = np.zeros_like(ink)
    areas = stats[:, cv2.CC_STAT_AREA]
    bws = stats[:, cv2.CC_STAT_WIDTH]
    bhs = stats[:, cv2.CC_STAT_HEIGHT]
    max_dim = np.maximum(bws, bhs)
    dash_ids = np.where((areas >= 20) & (areas <= 5000) & (max_dim >= 22) & (max_dim <= 450))[0]
    for cid in dash_ids:
        if cid == 0:
            continue
        bx = int(stats[cid, cv2.CC_STAT_LEFT])
        by = int(stats[cid, cv2.CC_STAT_TOP])
        bw_c = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[cid, cv2.CC_STAT_HEIGHT])
        ys, xs = np.where(lbl[by:by + bh_c, bx:bx + bw_c] == cid)
        if len(xs) < 12:
            continue
        pts = np.column_stack([xs, ys]).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        long_s, short_s = max(rw, rh), max(1.0, min(rw, rh))
        if long_s < 24 or short_s > 16 or long_s / short_s < 3.5:
            continue
        mean = pts.mean(axis=0)
        centered = pts - mean
        _, evecs = np.linalg.eigh(np.cov(centered.T))
        u = evecs[:, -1]
        proj = centered @ u
        pa = mean + u * (float(proj.min()) - ext_px) + np.array([bx, by])
        pb = mean + u * (float(proj.max()) + ext_px) + np.array([bx, by])
        cv2.line(
            canvas,
            (int(round(pa[0])), int(round(pa[1]))),
            (int(round(pb[0])), int(round(pb[1]))),
            1,
            thickness=2,
        )
    return canvas


def vectorize_sheet(sheet: str, dbg: bool = False) -> dict:
    C.ensure_dirs()
    is_base = sheet in C.BASE_SHEETS
    tr = load_georef(sheet)
    px_per_ft = float(tr["px_per_ft"])
    ft_per_px = 1.0 / px_per_ft

    img = cv2.imread(C.rendered_image_path(sheet), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(C.rendered_image_path(sheet))
    H, W = img.shape

    bw = (img < 170).astype(np.uint8)
    bw = mask_sheet_chrome(bw, sheet)

    n, lbl, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    bws = stats[:, cv2.CC_STAT_WIDTH]
    bhs = stats[:, cv2.CC_STAT_HEIGHT]
    max_dim = np.maximum(bws, bhs)
    min_dim = np.maximum(1, np.minimum(bws, bhs))
    # Keep structural linework (drops letters, bold-italic 911 numbers, swamp tufts, noise)
    # Slightly lower threshold so short border segments along roads/shorelines stay intact.
    keep = (areas >= 450) | (max_dim >= 65) | ((max_dim >= 22) & (max_dim / min_dim >= 3.0))
    keep[0] = False
    walls = keep[lbl].astype(np.uint8)

    if is_base:
        # Seal dash-dot town/match lines (Maps 1, 3, 4, 6, 7, 9, etc.)
        dashes = bridge_dashes(walls, lbl, stats, ext_px=110.0)
        walls = walls | dashes
        # Also stamp the georeferenced town boundary onto walls so outer rural lots never leak!
        import geo_utils as G
        M = tr["matrix"]
        a, b, c = M[0]
        d, e, f = M[1]
        det = a * e - b * d
        cu = G.load_cousub_utm()
        bnd_pts = []
        for x, y in cu.exterior.coords:
            dx, dy = x - c, y - f
            px = (e * dx - b * dy) / det
            py = (-d * dx + a * dy) / det
            bnd_pts.append([int(round(px)), int(round(py))])
        cv2.polylines(walls, [np.array(bnd_pts, dtype=np.int32)], True, 1, thickness=4)

    # Seal collinear white-out/911-number gaps on ALL sheets (huge win on Map 24, 10-23, and base maps!)
    col_gaps = connect_collinear_gaps(walls, max_gap=260.0, max_ang_deg=14.0)
    walls = walls | col_gaps

    # Map 1 has tiny sheet-edge gaps where West Rd / town border meet the top/right match line
    if sheet == "1":
        cv2.line(walls, (235, 228), (2990, 256), 1, thickness=4)
        cv2.line(walls, (3770, 2235), (3795, 2270), 1, thickness=4)
        cv2.line(walls, (3770, 2255), (3620, 2230), 1, thickness=3)
        cv2.line(walls, (250, 228), (145, 3040), 1, thickness=4)
        cv2.line(walls, (145, 3036), (3775, 3062), 1, thickness=4)
        cv2.line(walls, (3770, 2590), (3775, 3062), 1, thickness=4)

    # Close anti-aliasing / scan breaks
    walls = cv2.morphologyEx(walls, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    bg = (walls == 0).astype(np.uint8)
    n_bg, lbl_bg, st_bg, _ = cv2.connectedComponentsWithStats(bg, connectivity=4)

    border_ids = set(np.unique(np.concatenate([
        lbl_bg[0, :], lbl_bg[-1, :], lbl_bg[:, 0], lbl_bg[:, -1]
    ])))
    border_ids.discard(0)

    # Size thresholds tuned separately for base (1"=600') vs inset (1"=100'/150'/50')
    min_area_ft2 = 2000.0 if is_base else (220.0 if sheet == "22" else 600.0)
    min_area_px = max(80, int(min_area_ft2 * (px_per_ft ** 2)))
    max_area_px = int(0.85 * H * W)
    min_inradius_ft = 4.0 if sheet == "22" else 6.0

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
        dmax_ft = dmax * ft_per_px
        if dmax_ft < min_inradius_ft:
            rej["sliver"] += 1
            continue

        cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            rej["degenerate"] += 1
            continue
        hier = hier[0]
        oy, ox = sl[0].start, sl[1].start

        def simp(c):
            eps = max(1.0, 0.0012 * cv2.arcLength(c, True))
            return cv2.approxPolyDP(c, eps, True).reshape(-1, 2) + [ox, oy]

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
                hp = simp(cnts[m])
                if len(hp) >= 3:
                    holes.append(hp.tolist())
            m = hier[m][0]

        rings = [ext.tolist()] + holes
        px_area = float(cv2.contourArea(ext)) - sum(cv2.contourArea(np.array(h)) for h in holes)
        if px_area < min_area_px:
            rej["area"] += 1
            continue

        perim = sum(cv2.arcLength(np.array(r, np.int32), True) for r in rings)
        compact = float(4 * np.pi * px_area / (perim ** 2)) if perim > 0 else 0.0

        # Reject narrow road corridors / ROW strips while preserving compact garage lots
        is_compact_small = compact >= 0.35 and dmax_ft >= 4.0
        if (compact < 0.03 and dmax_ft < 90.0) or (
            not is_compact_small and (
                dmax_ft < 14.0 or (dmax_ft < 30.0 and compact < 0.16)
            )
        ):
            rej["road"] += 1
            continue

        bx, by, bw_p, bh_p = cv2.boundingRect(cnts[oi])
        iy, ix = np.unravel_index(np.argmax(dt_sub), dt_sub.shape)
        pos_x, pos_y = float(ix + ox), float(iy + oy)

        polys.append({
            "id": int(i),
            "rings": rings,
            "px_area": px_area,
            "area_acres_scale": round(px_area * (ft_per_px ** 2) / 43560.0, 3),
            "pos_px": [pos_x, pos_y],
            "bbox_px": [int(bx + ox), int(by + oy), int(bw_p), int(bh_p)],
            "dmax_ft": round(dmax_ft, 1),
            "compact": round(compact, 3),
        })

    # Drop obvious container polygons enclosing >= 6 other polygon poles
    if len(polys) > 6:
        geoms, poles = [], []
        for p in polys:
            try:
                g = Polygon(p["rings"][0], p["rings"][1:])
                if not g.is_valid:
                    g = g.buffer(0)
            except Exception:
                g = None
            geoms.append(g)
            poles.append(Point(p["pos_px"]))
        tree = STRtree(poles)
        keep_p = []
        for gi, g in enumerate(geoms):
            if g is None or g.is_empty:
                keep_p.append(polys[gi])
                continue
            pg = prep(g)
            cnt = sum(1 for j in tree.query(g) if j != gi and pg.contains(poles[j]))
            if cnt >= 6:
                rej["container"] += 1
            else:
                keep_p.append(polys[gi])
        polys = keep_p

    out = {
        "sheet": sheet,
        "image_wh": [W, H],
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
        vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        ov = vis.copy()
        rng = np.random.default_rng(100 + hash(sheet) % 1000)
        for p in polys:
            col = [int(c) for c in rng.integers(80, 235, size=3)]
            cv2.fillPoly(ov, [np.array(p["rings"][0], np.int32)], col)
            for hr in p["rings"][1:]:
                cv2.fillPoly(ov, [np.array(hr, np.int32)], (255, 255, 255))
        vis = cv2.addWeighted(ov, 0.45, vis, 0.55, 0)
        for p in polys:
            for ri, ring in enumerate(p["rings"]):
                cv2.polylines(vis, [np.array(ring, np.int32)], True, (0, 0, 220) if ri else (0, 120, 0), 2)
            px_c, py_c = int(p["pos_px"][0]), int(p["pos_px"][1])
            cv2.putText(vis, str(p["id"]), (px_c - 10, py_c + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (140, 0, 0), 2)
        d = os.path.join(C.QA_DIR, "vectorize")
        os.makedirs(d, exist_ok=True)
        sc = 1800 / max(H, W)
        cv2.imwrite(os.path.join(d, f"map_{sheet}.poly.png"), cv2.resize(vis, (int(W * sc), int(H * sc))))

    print(
        f"map_{sheet:>3}: {out['n_parcels']:3d} polys  {out['total_acres']:8.1f} ac  rej={rej}",
        flush=True,
    )
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dbg = "--dbg" in sys.argv
    sheets = args or [s for s in C.ALL_SHEETS if s != "22G"]
    for s in sheets:
        vectorize_sheet(s, dbg=dbg)


if __name__ == "__main__":
    main()
