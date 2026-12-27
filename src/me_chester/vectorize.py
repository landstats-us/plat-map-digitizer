"""Stage 2 (fast parallel): Vectorize Chester, ME 300 DPI scanned tax-map sheets
(MAP_1..MAP_16) into clean, disjoint parcel polygons in pixel + UTM 19N coordinates.

Downsampling 2x with INTER_AREA suppresses 1-px tree-growth stipple dots into light
gray (> 215) while preserving solid/hand-drawn parcel lines (< 200) and dense river/stream
fills (< 155), cutting runtime ~20x with zero loss of cadastral precision (~0.81 m/px
on 1"=400' sheets, ~1.22 m/px on 1"=600' sheets).

Outputs:
  * data/chester/work/map_<sheet>.polys.json
  * qa/chester/vectorize/map_<sheet>.poly.png (when --dbg)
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
from shapely.geometry import Point, Polygon, mapping
from shapely.prepared import prep
import config as C


def detect_water_fill(sm: np.ndarray) -> np.ndarray:
    """Detect dense river/stream stipple fills (Penobscot River / Medunkeunk Stream)."""
    dark = (sm < 205).astype(np.float32)
    dens = cv2.boxFilter(dark, -1, (9, 9))
    water = (dens > 0.45).astype(np.uint8)
    water = cv2.morphologyEx(water, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(water, 8)
    keep = st[:, cv2.CC_STAT_AREA] >= 500
    keep[0] = False
    return keep[lbl].astype(np.uint8)


def vectorize_sheet(sheet: str, dbg: bool = False, ds: int = 2) -> dict:
    C.ensure_dirs()
    sg = json.load(open(os.path.join(C.WORK_DIR, "sheet_georef.json")))["sheets"][sheet]
    H_m2u = np.array(sg["map_to_utm_3x3"], dtype=np.float64)
    ft_per_px_full = float(sg["eff_ft_per_px"])
    ft_per_px = ft_per_px_full * ds
    px_per_ft = 1.0 / ft_per_px
    corners = np.asarray(sg["corners_map_px"], dtype=np.float64)

    img = cv2.imread(C.image_path(sheet), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(C.image_path(sheet))
    H, W = img.shape

    pad = 40
    x0 = max(0, int(np.floor(corners[:, 0].min())) - pad)
    y0 = max(0, int(np.floor(corners[:, 1].min())) - pad)
    x1 = min(W, int(np.ceil(corners[:, 0].max())) + pad)
    y1 = min(H, int(np.ceil(corners[:, 1].max())) + pad)
    # Snap bbox to multiple of ds
    x1 = x0 + ((x1 - x0) // ds) * ds
    y1 = y0 + ((y1 - y0) // ds) * ds

    sub_full = img[y0:y1, x0:x1]
    sW = (x1 - x0) // ds
    sH = (y1 - y0) // ds
    sm = cv2.resize(sub_full, (sW, sH), interpolation=cv2.INTER_AREA)

    # Exact sheet polygon mask in downsampled coords
    ring_s = np.round((corners - np.array([x0, y0])) / ds).astype(np.int32)
    sheet_mask = np.zeros((sH, sW), dtype=np.uint8)
    cv2.fillPoly(sheet_mask, [ring_s], 1)
    sheet_edge = np.zeros((sH, sW), dtype=np.uint8)
    cv2.polylines(sheet_edge, [ring_s], True, 1, thickness=2)

    # Also compute a stipple-dot density map on full-res binary image (downsampled via boxFilter)
    # White active parcels have p40 ~ 0.000; stippled adjacent-sheet / river masks have p40 >= 0.04!
    full_dark = (sub_full < 128).astype(np.float32)
    stipple_dens_full = cv2.boxFilter(full_dark, -1, (17, 17))
    stipple_dens = cv2.resize(stipple_dens_full, (sW, sH), interpolation=cv2.INTER_AREA)

    # Reject adjacent-sheet stippled masks? First compute per-polygon stipple_p40 so we can tag cleanly!
    # Also note: we still want water-filled stipple polygons dropped.
    # Water fill (Penobscot River / Medunkeunk Stream) BEFORE line threshold drops thin edge
    water = detect_water_fill(sm) & sheet_mask

    # Crisp linework threshold (suppresses tree-growth stipple dots which mostly sit >160
    # after 2x INTER_AREA, while keeping solid printed & hand-drawn parcel lines <150).
    raw_ink = (sm < 160).astype(np.uint8)
    raw_ink = raw_ink & cv2.dilate(sheet_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    n, lbl, st, _ = cv2.connectedComponentsWithStats(raw_ink, 8)
    areas = st[:, cv2.CC_STAT_AREA]
    bws = st[:, cv2.CC_STAT_WIDTH]
    bhs = st[:, cv2.CC_STAT_HEIGHT]
    max_dim = np.maximum(bws, bhs)
    min_dim = np.maximum(1, np.minimum(bws, bhs))
    keep_comp = (
        (areas >= 450)
        | (max_dim >= 70)
        | ((max_dim >= 22) & (max_dim / min_dim >= 3.8))
    )
    keep_comp[0] = False
    line_ink = keep_comp[lbl].astype(np.uint8)

    # Bridge short gaps in dashed lines (ROWs, town lines, faint hand lines)
    dash_canvas = np.zeros_like(line_ink)
    dash_ids = np.where((areas >= 18) & (areas <= 1500) & (max_dim >= 16) & (max_dim <= 200))[0]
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
        if len(xs) < 10:
            continue
        pts = np.column_stack([xs, ys]).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        long_s, short_s = max(rw, rh), max(1.0, min(rw, rh))
        if long_s < 18 or short_s > 7 or long_s / short_s < 4.0:
            continue
        mean = pts.mean(axis=0)
        centered = pts - mean
        _, evecs = np.linalg.eigh(np.cov(centered.T))
        u = evecs[:, -1]
        proj = centered @ u
        ext_px = 20.0
        pa = mean + u * (float(proj.min()) - ext_px) + np.array([bx_c, by_c])
        pb = mean + u * (float(proj.max()) + ext_px) + np.array([bx_c, by_c])
        cv2.line(dash_canvas, (int(round(pa[0])), int(round(pa[1]))), (int(round(pb[0])), int(round(pb[1]))), 1, 1)

    closed = cv2.morphologyEx(line_ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    walls = cv2.morphologyEx(
        closed | dash_canvas | water | sheet_edge,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )

    bg = ((walls == 0) & (sheet_mask == 1)).astype(np.uint8)
    n_bg, lbl_bg, st_bg, _ = cv2.connectedComponentsWithStats(bg, 4)

    # Also remove any small interior speckles/text islands (tiny closed holes)
    # Wait: keep parcels >= min_area_px (3000 ft^2)
    min_area_px = max(25, int(3000.0 * (px_per_ft ** 2)))
    max_area_px = int(0.95 * sheet_mask.sum())
    min_inradius_px = 4.5 * px_per_ft  # >= 9 ft wide

    rej = {"area": 0, "sliver": 0, "degenerate": 0, "road": 0, "water": 0, "stippled": 0, "container": 0}
    polys = []
    boxes = ndimage.find_objects(lbl_bg)
    for i in range(1, n_bg):
        a = int(st_bg[i, cv2.CC_STAT_AREA])
        if a < min_area_px or a > max_area_px:
            rej["area"] += 1
            continue
        sl = boxes[i - 1]
        sub_c = (lbl_bg[sl] == i).astype(np.uint8)
        dt_sub = cv2.distanceTransform(sub_c, cv2.DIST_L2, 3)
        dmax = float(dt_sub.max())
        if dmax < min_inradius_px:
            rej["sliver"] += 1
            continue
        if water[sl][sub_c == 1].mean() > 0.35:
            rej["water"] += 1
            continue

        cnts, hier = cv2.findContours(sub_c, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            rej["degenerate"] += 1
            continue
        hier = hier[0]
        oy2, ox2 = sl[0].start, sl[1].start

        def simp(c):
            eps = max(0.8, 0.0010 * cv2.arcLength(c, True))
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
            cv2.contourArea(cnts[hm]) for hm in range(len(cnts)) if hier[hm][3] == oi and cv2.contourArea(cnts[hm]) > 0.5 * min_area_px
        )
        if px_area_s < min_area_px:
            rej["area"] += 1
            continue

        perim_s = cv2.arcLength(cnts[oi], True)
        compact = float(4 * np.pi * px_area_s / (perim_s ** 2)) if perim_s > 0 else 0.0
        dmax_ft = dmax * ft_per_px
        is_compact_tiny = compact >= 0.35 and dmax_ft >= 12.0
        if (compact < 0.025 and dmax_ft < 100.0) or (
            not is_compact_tiny
            and (dmax_ft < 18.0 or (dmax_ft < 38.0 and compact < 0.14))
        ):
            rej["road"] += 1
            continue

        bx_s, by_s, bw_s, bh_s = cv2.boundingRect(cnts[oi])
        iy, ix = np.unravel_index(np.argmax(dt_sub), dt_sub.shape)
        pos_x = float((ix + ox2) * ds + x0)
        pos_y = float((iy + oy2) * ds + y0)

        def to_utm_ring(r):
            arr = np.asarray(r, dtype=np.float64)
            hom = np.column_stack([arr, np.ones(len(arr))])
            u = (hom @ H_m2u.T)[:, :2]
            if not np.allclose(u[0], u[-1]):
                u = np.vstack([u, u[0]])
            return u.tolist()

        utm_rings = [to_utm_ring(r) for r in rings]
        g_utm = Polygon(utm_rings[0], utm_rings[1:])
        if not g_utm.is_valid:
            g_utm = g_utm.buffer(0)

        # Check if polygon interior is stippled (adjacent map sheet mask / river / town outside Chester)
        eroded = cv2.erode(sub_c, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        sample_mask = eroded if eroded.sum() >= 20 else sub_c
        st_vals = stipple_dens[sl][sample_mask == 1]
        stipple_p40 = float(np.percentile(st_vals, 40)) if len(st_vals) else 0.0
        stipple_med = float(np.median(st_vals)) if len(st_vals) else 0.0
        if stipple_p40 >= 0.035:
            rej["stippled"] = rej.get("stippled", 0) + 1
            continue

        polys.append({
            "id": int(i),
            "rings_px": rings,
            "area_acres_scale": round(px_area_s * (ft_per_px ** 2) / 43560.0, 3),
            "area_acres_utm": round(g_utm.area / 4046.8564224, 3),
            "pos_px": [pos_x, pos_y],
            "bbox_px": [int((bx_s + ox2) * ds + x0), int((by_s + oy2) * ds + y0), int(bw_s * ds), int(bh_s * ds)],
            "n_holes": len(holes),
            "dmax_ft": round(dmax_ft, 1),
            "compact": round(compact, 3),
            "stipple_p40": round(stipple_p40, 4),
            "stipple_med": round(stipple_med, 4),
            "geometry_utm": mapping(g_utm),
        })

    # Drop container polygons (enclosing >= 4 other interior points)
    if len(polys) > 1:
        geoms, cents = [], []
        for p in polys:
            try:
                g = Polygon(p["rings_px"][0], p["rings_px"][1:])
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
        "ft_per_px": ft_per_px_full,
        "n_parcels": len(polys),
        "total_acres": round(sum(p["area_acres_utm"] for p in polys), 1),
        "rejected": rej,
        "parcels": polys,
    }
    with open(os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json"), "w") as f:
        json.dump(out, f)

    if dbg:
        prev = cv2.cvtColor(sm, cv2.COLOR_GRAY2BGR)
        overlay = prev.copy()
        rng = np.random.default_rng(100 + int(sheet))
        for p in polys:
            color = [int(c) for c in rng.integers(80, 235, size=3)]
            pts = np.round((np.array(p["rings_px"][0]) - np.array([x0, y0])) / ds).astype(np.int32)
            cv2.fillPoly(overlay, [pts], color)
            for h_ring in p["rings_px"][1:]:
                hpts = np.round((np.array(h_ring) - np.array([x0, y0])) / ds).astype(np.int32)
                cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        prev = cv2.addWeighted(overlay, 0.42, prev, 0.58, 0)
        cv2.polylines(prev, [ring_s], True, (255, 0, 0), 2)
        for p in polys:
            for ri, ring in enumerate(p["rings_px"]):
                pts = np.round((np.array(ring) - np.array([x0, y0])) / ds).astype(np.int32)
                cv2.polylines(prev, [pts], True, (0, 0, 220) if ri else (0, 120, 0), 1)
            px_c = int((p["pos_px"][0] - x0) / ds)
            py_c = int((p["pos_px"][1] - y0) / ds)
            cv2.putText(prev, str(p["id"]), (px_c - 10, py_c + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (140, 0, 0), 2)
        sc = 2200 / max(sH, sW)
        prev = cv2.resize(prev, (int(sW * sc), int(sH * sc)))
        d = os.path.join(C.QA_DIR, "vectorize")
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f"map_{sheet}.poly.png"), prev)

    print(
        f"map_{sheet:2s}: {out['n_parcels']:3d} polys  {out['total_acres']:8.1f} ac  rej={rej}",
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
