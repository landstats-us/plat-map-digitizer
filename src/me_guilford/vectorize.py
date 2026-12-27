"""Stage 3: Vectorize all 20 deskewed 400 dpi Guilford tax-map sheets.

Outputs per sheet:
  * data/guilford/work/map_<s>.polys.json
  * qa/guilford/vectorize/map_<s>.poly.png  (when --dbg)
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


def _bridge_match_dashes(line_ink: np.ndarray, lbl: np.ndarray, stats: np.ndarray,
                         areas: np.ndarray, max_dim: np.ndarray,
                         ext_px: float = 48.0, min_long: float = 16.0,
                         max_short: float = 9.0, min_ratio: float = 2.6) -> np.ndarray:
    """Seal thin dashes whose both extended endpoints hit an existing wall line within ext_px."""
    H, W = line_ink.shape
    out = np.zeros_like(line_ink)
    cand_ids = np.where((areas >= 20) & (areas <= 3000) & (max_dim >= min_long) & (max_dim <= 260))[0]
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
                   min_long: float = 24.0, max_short: float = 12.0, min_ratio: float = 3.0,
                   collinear_dist_px: float = 360.0, max_perp_px: float = 12.0,
                   min_cos: float = 0.96) -> np.ndarray:
    """Bridge collinear dashed lines (match lines, dashed parcel dividers, brooks)."""
    dash_canvas = np.zeros((H, W), dtype=np.uint8)
    dash_ids = np.where((areas >= 22) & (areas <= 6000) & (max_dim >= min_long) & (max_dim <= 500))[0]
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
        segs.append((cid, bx, by, bw, bh, sub, c_abs, u, pa, pb, long_s))

    if not segs:
        return dash_canvas

    endpoints = []
    dirs = []
    seg_idx = []
    for si, (_, _, _, _, _, _, _, u, pa, pb, _) in enumerate(segs):
        endpoints.append(pa)
        dirs.append(-u)
        seg_idx.append(si)
        endpoints.append(pb)
        dirs.append(u)
        seg_idx.append(si)
    ep = np.array(endpoints, dtype=np.float64)
    dr = np.array(dirs, dtype=np.float64)
    si_arr = np.array(seg_idx, dtype=np.int32)

    from scipy.spatial import cKDTree
    tree = cKDTree(ep)
    pairs = tree.query_pairs(r=collinear_dist_px)
    connected = set()
    for i, j in pairs:
        if si_arr[i] == si_arr[j]:
            continue
        v = ep[j] - ep[i]
        d = float(np.hypot(v[0], v[1]))
        if d < 1.0:
            continue
        vu = v / d
        c1 = float(np.dot(dr[i], vu))
        c2 = float(np.dot(dr[j], -vu))
        c3 = float(abs(np.dot(dr[i], dr[j])))
        if c1 >= min_cos and c2 >= min_cos and c3 >= min_cos:
            perp1 = abs(float(v[0] * (-dr[i, 1]) + v[1] * dr[i, 0]))
            perp2 = abs(float(v[0] * (-dr[j, 1]) + v[1] * dr[j, 0]))
            if perp1 <= max_perp_px and perp2 <= max_perp_px:
                cv2.line(
                    dash_canvas,
                    (int(round(ep[i, 0])), int(round(ep[i, 1]))),
                    (int(round(ep[j, 0])), int(round(ep[j, 1]))),
                    1,
                    thickness=2,
                )
                connected.add(si_arr[i])
                connected.add(si_arr[j])

    for si in connected:
        _, bx, by, bw, bh, sub, _, u, pa, pb, _ = segs[si]
        dash_canvas[by:by + bh, bx:bx + bw][sub] = 1
        p1 = (int(round(pa[0] - u[0] * ext_px)), int(round(pa[1] - u[1] * ext_px)))
        p2 = (int(round(pb[0] + u[0] * ext_px)), int(round(pb[1] + u[1] * ext_px)))
        cv2.line(dash_canvas, (int(round(pa[0])), int(round(pa[1]))), p1, 1, thickness=2)
        cv2.line(dash_canvas, (int(round(pb[0])), int(round(pb[1]))), p2, 1, thickness=2)
    return dash_canvas


def _find_text_only_mask(gray_face: np.ndarray, ink: np.ndarray, lbl: np.ndarray,
                         stats: np.ndarray, areas: np.ndarray, max_dim: np.ndarray):
    """Build line-only ink mask by stripping small isolated text/symbols and restoring dashes."""
    H, W = ink.shape
    keep = (areas >= 900) | (max_dim >= 155)
    keep[0] = False
    line_ink = keep[lbl].astype(np.uint8)
    # Also retain thin elongated dashes bridging into solid linework or collinear match lines
    dash_hit = _bridge_match_dashes(line_ink, lbl, stats, areas, max_dim)
    dash_col = _bridge_dashes(lbl, stats, areas, max_dim, H, W)
    line_ink = np.clip(line_ink | dash_hit | dash_col, 0, 1).astype(np.uint8)
    return line_ink


def _seal_gaps(line_ink: np.ndarray, gap_px: int = 13) -> np.ndarray:
    """Close small breaks caused by dimension text cutting a parcel line or faint scans."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap_px, gap_px))
    closed = cv2.morphologyEx(line_ink, cv2.MORPH_CLOSE, k)
    return closed


def vectorize_sheet(sheet: str, cal: dict, georef: dict | None = None, dbg: bool = False):
    info = cal[sheet]
    kind = info["kind"]
    px_per_ft = (
        georef[sheet]["px_per_ft"]
        if (georef and sheet in georef)
        else info["nominal_px_per_ft"]
    )
    ft_per_px = 1.0 / px_per_ft

    gray = cv2.imread(info["rect_path"], cv2.IMREAD_GRAYSCALE)
    H, W = gray.shape
    fx0, fy0, fx1, fy1 = info["frame_box"]
    # Crop inside neatline frame with small margin to exclude double-border noise
    pad = 8
    x0 = max(0, fx0 + pad)
    y0 = max(0, fy0 + pad)
    x1 = min(W, fx1 - pad)
    y1 = min(H, fy1 - pad)
    face = gray[y0:y1, x0:x1].copy()
    fh, fw = face.shape

    # Mask bottom title block / legend box (only the actual right/left title strips near bottom)
    # On Sewall Guilford maps, legend is bottom-left and title block is bottom-right, below title_y!
    ty_rel = max(0, min(fh, info["title_y"] - y0))
    # Mask bottom-right title block & bottom-left legend box specifically rather than full width
    # so parcels dipping low in the middle aren't clipped!
    face[ty_rel + 120:, int(fw * 0.72):] = 255  # title block (CAI + Town of Guilford)
    face[ty_rel + 250:, :int(fw * 0.25)] = 255  # legend block

    ink = (face < 160).astype(np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    areas = stats[:, cv2.CC_STAT_AREA]
    max_dim = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])

    line_ink = _find_text_only_mask(face, ink, lbl, stats, areas, max_dim)

    # Gap-seal kernel scales mildly by map type (village/pond 1"=100' lines have wider dim text gaps? actually font size on paper is constant!)
    # On 400 dpi scans, paper font height ~ 0.1"-0.15" = 40-60 px, line gaps from labels/breaks ~ 10-20 px!
    sealed = _seal_gaps(line_ink, gap_px=13)
    # Keep a thin border wall along the frame edges so edge parcels close cleanly against the sheet edge
    wall_t = 6
    sealed[:wall_t, :] = 1
    sealed[-wall_t:, :] = 1
    sealed[:, :wall_t] = 1
    sealed[:, -wall_t:] = 1

    # Free space connected components (enclosed white regions)
    free = (sealed == 0).astype(np.uint8)
    nf, flbl, fstats, _ = cv2.connectedComponentsWithStats(free, 4)

    # Minimum parcel area scales by sheet type:
    # Village 1"=100' has lots down to ~0.05 ac (~2,178 ft2 -> ~34,800 px^2)!
    # Rural 1"=500' has lots down to ~0.08 ac (~3,485 ft2 -> ~2,230 px^2)!
    min_ft2 = 1200.0 if kind in ("village", "pond_inset") else 2200.0
    min_px_area = min_ft2 * (px_per_ft ** 2)
    max_px_area = fh * fw * 0.45  # reject giant exterior background

    polys = []
    rej = {"small": 0, "huge": 0, "border_bg": 0, "road": 0, "container": 0}
    # Tolerance for approxPolyDP: ~1.5 ft on rural, ~0.8 ft on village
    dp_eps = max(1.5, min(5.0, (1.2 if kind in ("village", "pond_inset") else 2.2) * px_per_ft))

    for i in range(1, nf):
        px_area = int(fstats[i, cv2.CC_STAT_AREA])
        if px_area < min_px_area:
            rej["small"] += 1
            continue
        if px_area > max_px_area:
            rej["huge"] += 1
            continue
        bx = int(fstats[i, cv2.CC_STAT_LEFT])
        by = int(fstats[i, cv2.CC_STAT_TOP])
        bw = int(fstats[i, cv2.CC_STAT_WIDTH])
        bh = int(fstats[i, cv2.CC_STAT_HEIGHT])

        # Reject huge background regions hugging 2+ full frame sides (exterior outside town/inset)
        sides = (
            (bx <= wall_t + 2)
            + (by <= wall_t + 2)
            + (bx + bw >= fw - wall_t - 2)
            + (by + bh >= fh - wall_t - 2)
        )
        if sides >= 3 and px_area > fh * fw * 0.08:
            rej["border_bg"] += 1
            continue

        ox = max(0, bx - 4)
        oy = max(0, by - 4)
        ox1 = min(fw, bx + bw + 4)
        oy1 = min(fh, by + bh + 4)
        sub = (flbl[oy:oy1, ox:ox1] == i).astype(np.uint8)
        # Re-pad slightly to undo morphological closing erosion (~6 px radius) cleanly via distance transform or light dilate
        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        sub = cv2.dilate(sub, dil_k)

        dt = ndimage.distance_transform_edt(sub)
        dmax_px = float(dt.max())
        dmax_ft = dmax_px * ft_per_px

        cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            continue
        hier = hier[0]
        # Largest top-level contour
        outer_idxs = [ci for ci in range(len(cnts)) if hier[ci][3] == -1]
        if not outer_idxs:
            continue
        oi = max(outer_idxs, key=lambda ci: cv2.contourArea(cnts[ci]))
        area_cnt = float(cv2.contourArea(cnts[oi]))
        perim = float(cv2.arcLength(cnts[oi], True))
        compact = (4.0 * np.pi * area_cnt / (perim * perim)) if perim > 0 else 0.0

        # Reject ultra-narrow road corridors / river strips (only if really skinny!)
        if dmax_ft < 11.0 or (dmax_ft < 26.0 and compact < 0.09):
            rej["road"] += 1
            continue

        approx_ext = cv2.approxPolyDP(cnts[oi], dp_eps, True).reshape(-1, 2)
        if len(approx_ext) < 3:
            continue
        ext = [[round(float(p[0] + ox + x0), 1), round(float(p[1] + oy + y0), 1)] for p in approx_ext]
        ext.append(ext[0])
        rings = [ext]

        holes = []
        child = hier[oi][2]
        while child != -1:
            ha = float(cv2.contourArea(cnts[child]))
            # Keep only real interior holes (> 0.5x min_px_area) so tiny label artifacts don't punch holes
            if ha >= min_px_area * 0.5:
                ap = cv2.approxPolyDP(cnts[child], dp_eps, True).reshape(-1, 2)
                if len(ap) >= 3:
                    hr = [[round(float(p[0] + ox + x0), 1), round(float(p[1] + oy + y0), 1)] for p in ap]
                    hr.append(hr[0])
                    holes.append(hr)
                    rings.append(hr)
            child = hier[child][0]

        iy, ix = np.unravel_index(np.argmax(dt), dt.shape)
        polys.append({
            "id": int(i),
            "rings": rings,
            "px_area": px_area,
            "area_acres_scale": round(area_cnt * (ft_per_px ** 2) / 43560.0, 3),
            "centroid_px": [float(bx + bw / 2.0 + x0), float(by + bh / 2.0 + y0)],
            "pos_px": [float(ix + ox + x0), float(iy + oy + y0)],
            "bbox_px": [int(bx + x0), int(by + y0), int(bw), int(bh)],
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

    # Also drop blank margin frames that touch the title block or outer margin and have area > 35% of sheet
    out = {
        "sheet": sheet,
        "kind": kind,
        "image_wh": [W, H],
        "face_box_px": [x0, y0, x1, y1],
        "px_per_ft": round(px_per_ft, 5),
        "ft_per_px": round(ft_per_px, 6),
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
            px, py = int(p["pos_px"][0] - x0), int(p["pos_px"][1] - y0)
            cv2.putText(prev, str(p["id"]), (px - 20, py + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 150), 3)
        sc_img = 1800 / max(fh, fw)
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
            f"map_{int(s):02d} ({o['kind']:10s}): {o['n_parcels']:4d} polys  {o['total_acres']:8.1f} ac  "
            f"px/ft={o['px_per_ft']:.4f}  rej={o['rejected']}",
            flush=True,
        )
    print(f"TOTAL: {int(tot_n)} polys, {tot_ac:.1f} ac (TIGER town = 22,850.8 ac)", flush=True)


if __name__ == "__main__":
    main()
