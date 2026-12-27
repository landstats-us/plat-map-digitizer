"""Stage 2: Fast parallel vectorization of Cornville, ME 300 DPI 1-bit scanned sheets
(MAP_1..MAP_12) into clean, disjoint parcel polygons in full-res pixel coordinates.

Cornville's 1999 L. Amazeen sheets are pure black-on-white (zero stipple/hatching),
so 2x min-pooling preserves every 1-px line at 1.016 m/px (3.333 ft/px) while cutting
runtime ~15x.

Outputs:
  * data/cornville/work/map_<sheet>.polys.json
  * data/cornville/work/map_<sheet>.lines4x.png  (for direct TIGER georeferencing)
  * qa/cornville/vectorize/map_<sheet>.poly.png  (when --dbg)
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


def detect_sheet_frame(img: np.ndarray) -> tuple[int, int, int, int]:
    """Locate the interior plot frame [x0, y0, x1, y1] inside the outer thick border
    and strictly above the bottom title block."""
    H, W = img.shape
    ds = 4
    sm = cv2.resize(img, (W // ds, H // ds), interpolation=cv2.INTER_AREA)
    dark = (sm < 150).astype(np.uint8)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (180, 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 180))
    hl = cv2.morphologyEx(dark, cv2.MORPH_OPEN, hk)
    vl = cv2.morphologyEx(dark, cv2.MORPH_OPEN, vk)

    # Bottom title bar sits below the main horizontal divider line around y ~ 0.91*H..0.95*H
    h_frac = hl.sum(axis=1) / hl.shape[1]
    v_frac = vl.sum(axis=0) / vl.shape[0]
    sh, sw = sm.shape

    top_cands = np.where(h_frac[:int(sh * 0.08)] > 0.55)[0]
    bot_cands = np.where(h_frac[int(sh * 0.87):int(sh * 0.96)] > 0.55)[0] + int(sh * 0.87)
    lft_cands = np.where(v_frac[:int(sw * 0.12)] > 0.55)[0]
    rgt_cands = np.where(v_frac[int(sw * 0.88):] > 0.55)[0] + int(sw * 0.88)

    y0 = max(0, (int(top_cands[-1]) - 8) * ds) if len(top_cands) else int(H * 0.02)
    # Use the highest strong horizontal bar in the 0.87..0.95 band (title bar top divider)
    y1 = min(H, (int(bot_cands[0]) + 8) * ds) if len(bot_cands) else int(H * 0.93)
    x0 = max(0, (int(lft_cands[-1]) - 8) * ds) if len(lft_cands) else int(W * 0.08)
    x1 = min(W, (int(rgt_cands[0]) + 8) * ds) if len(rgt_cands) else int(W * 0.93)

    # Sanity guard in case of weird border
    if y1 - y0 < int(H * 0.70):
        y0, y1 = int(H * 0.03), int(H * 0.92)
    if x1 - x0 < int(W * 0.70):
        x0, x1 = int(W * 0.09), int(W * 0.92)
    return int(x0), int(y0), int(x1), int(y1)


def pool_binary_min(sub: np.ndarray, ds: int = 2) -> np.ndarray:
    """Block-OR ink (img < 128) into ds x ds cells so 1-px thin lines never vanish."""
    H, W = sub.shape
    h2 = (H // ds) * ds
    w2 = (W // ds) * ds
    ink = (sub[:h2, :w2] < 128).reshape(h2 // ds, ds, w2 // ds, ds)
    return ink.any(axis=(1, 3)).astype(np.uint8)


# Surgical closure segments (full-res pixel coords) for faint/open match-line gaps
# verified directly on raw 300 DPI sheets (keeps parcel walls exact).
MANUAL_CLOSURES = {
    "8": [
        ((7250, 6695), (7500, 6695)),  # close Wesserunsett Stream exit at bottom of lot 7
        ((6060, 6500), (6180, 6520)),  # close tip of P/O Map 8-15 to stream bank
        ((7800, 2620), (8310, 2620)),  # bottom of lot 10
        ((8200, 1480), (8310, 2640)),  # faint East Ridge Rd west edge of lot 10
        ((7750, 1495), (8240, 1495)),  # top of lot 10
    ],
    "6": [
        ((740, 2940), (740, 3140)),    # left edge closing lot 38/63 corridor on Map 6
    ],
}


def bridge_dashed_lines(raw_ink: np.ndarray, areas, st, lbl, ext_px: float = 14.0) -> np.ndarray:
    """Bridge short gaps in dashed lines (match lines, town lines, ROWs)."""
    bws = st[:, cv2.CC_STAT_WIDTH]
    bhs = st[:, cv2.CC_STAT_HEIGHT]
    max_dim = np.maximum(bws, bhs)
    dash_canvas = np.zeros_like(raw_ink)
    dash_ids = np.where((areas >= 10) & (areas <= 1200) & (max_dim >= 12) & (max_dim <= 180))[0]
    for cid in dash_ids:
        if cid == 0:
            continue
        bx_c = int(st[cid, cv2.CC_STAT_LEFT])
        by_c = int(st[cid, cv2.CC_STAT_TOP])
        bw_c = int(st[cid, cv2.CC_STAT_WIDTH])
        bh_c = int(st[cid, cv2.CC_STAT_HEIGHT])
        if max(bw_c, bh_c) / max(1, min(bw_c, bh_c)) < 3.0:
            continue
        ys, xs = np.where(lbl[by_c:by_c + bh_c, bx_c:bx_c + bw_c] == cid)
        if len(xs) < 8:
            continue
        pts = np.column_stack([xs, ys]).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        long_s, short_s = max(rw, rh), max(1.0, min(rw, rh))
        if long_s < 14 or short_s > 6 or long_s / short_s < 3.8:
            continue
        mean = pts.mean(axis=0)
        centered = pts - mean
        _, evecs = np.linalg.eigh(np.cov(centered.T))
        u = evecs[:, -1]
        proj = centered @ u
        pa = mean + u * (float(proj.min()) - ext_px) + np.array([bx_c, by_c])
        pb = mean + u * (float(proj.max()) + ext_px) + np.array([bx_c, by_c])
        cv2.line(dash_canvas, (int(round(pa[0])), int(round(pa[1]))), (int(round(pb[0])), int(round(pb[1]))), 1, 1)
    return dash_canvas


def vectorize_sheet(sheet: str, dbg: bool = False, ds: int = 2) -> dict:
    C.ensure_dirs()
    img = cv2.imread(C.image_path(sheet), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(C.image_path(sheet))
    H, W = img.shape
    x0, y0, x1, y1 = detect_sheet_frame(img)
    sub = img[y0:y1, x0:x1]
    raw_ink = pool_binary_min(sub, ds=ds)
    sH, sW = raw_ink.shape

    # Save 4x downsampled linework mask (relative to neatline frame) for fast TIGER georef
    l4 = cv2.resize(raw_ink * 255, (sW // 2, sH // 2), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(C.WORK_DIR, f"map_{sheet}.lines4x.png"), l4)

    # Filter out isolated printed lot numbers / dimensions / letters / north arrow tips
    n, lbl, st, _ = cv2.connectedComponentsWithStats(raw_ink, 8)
    areas = st[:, cv2.CC_STAT_AREA]
    bws = st[:, cv2.CC_STAT_WIDTH]
    bhs = st[:, cv2.CC_STAT_HEIGHT]
    max_dim = np.maximum(bws, bhs)
    min_dim = np.maximum(1, np.minimum(bws, bhs))
    keep_comp = (
        (areas >= 300)
        | (max_dim >= 55)
        | ((max_dim >= 20) & (max_dim / min_dim >= 3.5))
    )
    keep_comp[0] = False
    line_ink = keep_comp[lbl].astype(np.uint8)

    # Bridge dashed lines & close scan/label gaps cleanly without distorting straight walls
    dash_canvas = bridge_dashed_lines(raw_ink, areas, st, lbl, ext_px=30.0)

    # Keep line_ink + bridged dashes; close up to ~10 px axis-aligned gaps/corners (11x11 rect)
    walls = cv2.morphologyEx(
        line_ink | dash_canvas,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)),
    )
    for (ax, ay), (bx, by) in MANUAL_CLOSURES.get(sheet, []):
        pa = (int(round((ax - x0) / ds)), int(round((ay - y0) / ds)))
        pb = (int(round((bx - x0) / ds)), int(round((by - y0) / ds)))
        cv2.line(walls, pa, pb, 1, thickness=2)
    # Add outer frame edge so white margin outside parcel block is one connected component touching border
    border_pad = walls.copy()
    bg = (border_pad == 0).astype(np.uint8)
    n_bg, lbl_bg, st_bg, _ = cv2.connectedComponentsWithStats(bg, 4)

    # Identify exterior background component(s) touching the frame border
    border_labels = set(np.unique(lbl_bg[0, :])) | set(np.unique(lbl_bg[-1, :])) | set(np.unique(lbl_bg[:, 0])) | set(np.unique(lbl_bg[:, -1]))
    border_labels.discard(0)

    # Nominal scale: 1"=500' at 300 dpi -> 1.6667 ft/px -> at ds=2, 3.3333 ft/px (0.300 px/ft)
    nom_ft_per_px_full = 500.0 / 300.0
    ft_per_px = nom_ft_per_px_full * ds
    px_per_ft = 1.0 / ft_per_px
    min_area_px = max(20, int(1500.0 * (px_per_ft ** 2)))  # ~0.034 ac (keeps small 100x100 house lots!)
    min_inradius_px = 4.5 * px_per_ft  # >= 9 ft wide

    rej = {"border": 0, "area": 0, "sliver": 0, "degenerate": 0, "road": 0, "container": 0}
    polys = []
    boxes = ndimage.find_objects(lbl_bg)
    for i in range(1, n_bg):
        if i in border_labels:
            rej["border"] += 1
            continue
        a = int(st_bg[i, cv2.CC_STAT_AREA])
        if a < min_area_px:
            rej["area"] += 1
            continue
        sl = boxes[i - 1]
        sub_c = (lbl_bg[sl] == i).astype(np.uint8)
        dt_sub = cv2.distanceTransform(sub_c, cv2.DIST_L2, 3)
        dmax = float(dt_sub.max())
        if dmax < min_inradius_px:
            rej["sliver"] += 1
            continue

        cnts, hier = cv2.findContours(sub_c, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            rej["degenerate"] += 1
            continue
        hier = hier[0]
        oy2, ox2 = sl[0].start, sl[1].start

        def simp(c):
            eps = max(0.7, 0.0008 * cv2.arcLength(c, True))
            return (cv2.approxPolyDP(c, eps, True).reshape(-1, 2) + [ox2, oy2]) * ds + [x0, y0]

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
        px_area_s = float(cv2.contourArea(cnts[oi])) - sum(
            cv2.contourArea(cnts[hm]) for hm in range(len(cnts))
            if hier[hm][3] == oi and cv2.contourArea(cnts[hm]) > 0.5 * min_area_px
        )
        if px_area_s < min_area_px:
            rej["area"] += 1
            continue

        perim_s = cv2.arcLength(cnts[oi], True)
        compact = float(4 * np.pi * px_area_s / (perim_s ** 2)) if perim_s > 0 else 0.0
        dmax_ft = dmax * ft_per_px
        is_compact_tiny = compact >= 0.30 and dmax_ft >= 12.0
        if (compact < 0.020 and dmax_ft < 80.0) or (
            not is_compact_tiny
            and (dmax_ft < 16.0 or (dmax_ft < 30.0 and compact < 0.12))
        ):
            rej["road"] += 1
            continue

        bx_s, by_s, bw_s, bh_s = cv2.boundingRect(cnts[oi])
        iy, ix = np.unravel_index(np.argmax(dt_sub), dt_sub.shape)
        pos_x = float((ix + ox2) * ds + x0)
        pos_y = float((iy + oy2) * ds + y0)

        polys.append({
            "id": int(i),
            "rings": rings,
            "px_area": round(px_area_s * (ds ** 2), 1),
            "area_acres_nom": round(px_area_s * (ft_per_px ** 2) / 43560.0, 3),
            "pos_px": [pos_x, pos_y],
            "bbox_px": [int((bx_s + ox2) * ds + x0), int((by_s + oy2) * ds + y0), int(bw_s * ds), int(bh_s * ds)],
            "n_holes": len(holes),
            "dmax_ft": round(dmax_ft, 1),
            "compact": round(compact, 3),
        })

    # Drop container polygons (enclosing >= 4 other interior points — e.g. outer margin rings)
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
            if cnt >= 3 or (polys[gi]["area_acres_nom"] > 1200.0):
                rej["container"] += 1
            else:
                keep.append(polys[gi])
        polys = keep

    out = {
        "sheet": sheet,
        "image_wh": [W, H],
        "neatline_px": [x0, y0, x1, y1],
        "nom_px_per_ft": 300.0 / 500.0,
        "n_parcels": len(polys),
        "total_acres_nom": round(sum(p["area_acres_nom"] for p in polys), 1),
        "rejected": rej,
        "parcels": polys,
    }
    with open(os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json"), "w") as f:
        json.dump(out, f)

    if dbg:
        sm_gray = cv2.resize(sub, (sW, sH), interpolation=cv2.INTER_AREA)
        prev = cv2.cvtColor(sm_gray, cv2.COLOR_GRAY2BGR)
        overlay = prev.copy()
        rng = np.random.default_rng(100 + int(sheet))
        for p in polys:
            color = [int(c) for c in rng.integers(80, 235, size=3)]
            pts = np.round((np.array(p["rings"][0]) - np.array([x0, y0])) / ds).astype(np.int32)
            cv2.fillPoly(overlay, [pts], color)
            for h_ring in p["rings"][1:]:
                hpts = np.round((np.array(h_ring) - np.array([x0, y0])) / ds).astype(np.int32)
                cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        prev = cv2.addWeighted(overlay, 0.42, prev, 0.58, 0)
        for p in polys:
            for ri, ring in enumerate(p["rings"]):
                pts = np.round((np.array(ring) - np.array([x0, y0])) / ds).astype(np.int32)
                cv2.polylines(prev, [pts], True, (0, 0, 220) if ri else (0, 120, 0), 1)
            px_c = int((p["pos_px"][0] - x0) / ds)
            py_c = int((p["pos_px"][1] - y0) / ds)
            cv2.putText(prev, str(p["id"]), (px_c - 10, py_c + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 0, 0), 2)
        sc = 2200 / max(sH, sW)
        prev = cv2.resize(prev, (int(sW * sc), int(sH * sc)))
        d = os.path.join(C.QA_DIR, "vectorize")
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f"map_{sheet}.poly.png"), prev)

    print(
        f"map_{sheet:2s}: {out['n_parcels']:3d} polys  {out['total_acres_nom']:7.1f} nom ac  frame=({x0},{y0})-({x1},{y1})  rej={rej}",
        flush=True,
    )
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dbg = "--dbg" in sys.argv
    sheets = args or C.ALL_SHEETS
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(8, len(sheets))) as ex:
        list(ex.map(vectorize_sheet, sheets, [dbg] * len(sheets)))


if __name__ == "__main__":
    main()
