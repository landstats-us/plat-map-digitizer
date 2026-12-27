"""Stage 2: Vectorize all 7 Lagrange, ME 1-bit 400 DPI raster TaxMap sheets into
clean, disjoint parcel polygons (stored in raw pixel coordinates, matching georef.json).

Processing runs in upright rotated space (same rotation as georef.py) so masks,
dashed-line bridging, and debug overlays are intuitive; output rings are mapped
back to raw pixel coordinates via the exact inverse rotation matrix.

Outputs:
  * data/lagrange/work/map_<sheet>.polys.json
  * qa/lagrange/vectorize/map_<sheet>.poly.png  (when --dbg)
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
import georef as GR

# Clean working crop box (x0, y0, x1, y1) in ROTATED upright pixel coords,
# excluding outer scan margins, title blocks, and exterior side-margin lot tables.
# Note: interior lot tables inside giant timberland/state lots (e.g. M1 State of Maine,
# M3 Woodman Tract) are automatically stripped by the line-component filter.
KEEP_BOX_ROT = {
    "1": (750, 250, 14100, 9300),
    "2": (450, 250, 6200, 13750),
    "3": (900, 250, 14050, 9200),
    "4": (500, 500, 6900, 13450),
    "5": (1050, 250, 12650, 9350),
    "6": (3350, 2400, 9100, 11850),
    "7": (1100, 2100, 13900, 9350),
}

# Explicit single-line gap seals (rot_px [(x1,y1),(x2,y2)]) where faint Mylar dashed
# tract lines or broken scan corners let two distinct large tracts merge.
EXTRA_SEALS_ROT = {
    # Map 2: double-dashed corridor separating Gardner Land Co (2-1-B&J, north) from
    # Webber Tract (2-1-H&M, south) — verified directly on qa/lagrange/m2_edges.png.
    "2": [
        [(2050, 250), (2050, 3520), (4700, 6650), (6050, 6650)],
        [(450, 850), (6100, 850)],  # M2/M4 match line ("PART OF MAP 4 LOT 1")
    ],
    # Map 1: vertical line at east side of 120-1 / 19 (11499 px) where horizontal seam crosses
    "1": [
        [(11499, 250), (11499, 4400)],
    ],
}

# Title-block exclusion rectangles (x0, y0, x1, y1) in ROTATED upright coords
TITLE_EXCL_ROT = {
    "1": [(11750, 8350, 14360, 9718)],
    "2": [(7700, 0, 9661, 2800)],
    "3": [(10100, 8350, 14392, 9645)],
    "4": [(8100, 0, 9698, 2800)],
    "5": [(10100, 8500, 14392, 9669)],
    "6": [(0, 11100, 2200, 14392)],
    "7": [(11700, 8250, 14392, 9752)],
}


def _load_rot_full(sheet: str) -> tuple[np.ndarray, int, int, int, int, int]:
    im = cv2.imread(C.raw_image_path(sheet), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(C.raw_image_path(sheet))
    rh0, rw0 = im.shape
    rot_ccw = GR.SHEET_ROT_CCW[sheet]
    if rot_ccw == 90:
        im = cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return im, rw0, rh0, rh0, rw0, rot_ccw
    if rot_ccw == -90:
        im = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
        return im, rw0, rh0, rh0, rw0, rot_ccw
    return im, rw0, rh0, rw0, rh0, rot_ccw


def _rot_to_raw_pts(pts_rot: np.ndarray, M_rot_to_raw: np.ndarray) -> np.ndarray:
    hom = np.column_stack([pts_rot, np.ones(len(pts_rot))])
    raw = (M_rot_to_raw @ hom.T).T[:, :2]
    return raw


def _bridge_dashes(ink: np.ndarray, lbl: np.ndarray, stats: np.ndarray, max_ext_px: float = 55.0) -> np.ndarray:
    areas = stats[:, cv2.CC_STAT_AREA]
    bws = stats[:, cv2.CC_STAT_WIDTH]
    bhs = stats[:, cv2.CC_STAT_HEIGHT]
    max_dim = np.maximum(bws, bhs)
    canvas = np.zeros_like(ink)
    dash_ids = np.where((areas >= 25) & (areas <= 8000) & (max_dim >= 22) & (max_dim <= 500))[0]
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
        if long_s < 28 or short_s > 20 or long_s / short_s < 3.2:
            continue
        mean = pts.mean(axis=0)
        centered = pts - mean
        cov = np.cov(centered.T)
        _, evecs = np.linalg.eigh(cov)
        u = evecs[:, -1]
        proj = centered @ u
        pmin, pmax = float(proj.min()), float(proj.max())
        pa = mean + u * (pmin - max_ext_px) + np.array([bx, by])
        pb = mean + u * (pmax + max_ext_px) + np.array([bx, by])
        cv2.line(canvas, (int(round(pa[0])), int(round(pa[1]))), (int(round(pb[0])), int(round(pb[1]))), 1, 2)
    return canvas


def _build_town_seal_rot(sheet: str, g_sheet: dict, ctr: np.ndarray, theta_deg: float, crop_xyxy: tuple[int, int, int, int]) -> np.ndarray:
    """Draw TIGER town boundary slightly outside (+25 ft) onto the sheet crop as a gentle
    backup seal only along outer town lines, preventing leaks off the Mylar edge."""
    import geo_utils as G
    x0, y0, x1, y1 = crop_xyxy
    sW, sH = x1 - x0, y1 - y0
    edge = np.zeros((sH, sW), dtype=np.uint8)
    # Build UTM -> rot_px transform
    M_raw_to_rot = GR._rot_px_to_raw_px_mat(g_sheet["raw_wh"][0], g_sheet["raw_wh"][1], g_sheet["rot_ccw_deg"])
    P = np.array(g_sheet["px_to_utm"])  # 3x2 row-vec
    M_raw_to_utm = np.vstack([P.T, [0, 0, 1]])
    M_utm_to_rot = M_raw_to_rot @ np.linalg.inv(M_raw_to_utm)
    bdy_utm = G.load_cousub_utm().buffer(40.0 * C.M_PER_FT)
    pts_utm = np.array(bdy_utm.exterior.coords)
    hom = np.column_stack([pts_utm, np.ones(len(pts_utm))])
    pts_rot = (M_utm_to_rot @ hom.T).T[:, :2]
    pts_sub = np.round(pts_rot - np.array([x0, y0])).astype(np.int32)
    cv2.polylines(edge, [pts_sub], True, 1, thickness=4)
    return edge


def vectorize_sheet(sheet: str, dbg: bool = False) -> dict:
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    g_sheet = georef["sheets"][sheet]
    ctr = np.array(georef["town_center_utm"])
    theta_deg = float(georef["theta_utm_to_town_deg"])
    ft_per_px = float(g_sheet["ft_per_px"])
    px_per_ft = 1.0 / ft_per_px

    gray, raw_w, raw_h, rw, rh, rot_ccw = _load_rot_full(sheet)
    M_rot_to_raw = np.linalg.inv(GR._rot_px_to_raw_px_mat(raw_w, raw_h, rot_ccw))

    x0, y0, x1, y1 = KEEP_BOX_ROT[sheet]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(rw, x1), min(rh, y1)
    sub = gray[y0:y1, x0:x1]
    sH, sW = sub.shape

    ink = (sub < 200).astype(np.uint8)
    for tx0, ty0, tx1, ty1 in TITLE_EXCL_ROT.get(sheet, []):
        lx0, ly0 = max(0, tx0 - x0), max(0, ty0 - y0)
        lx1, ly1 = min(sW, tx1 - x0), min(sH, ty1 - y0)
        if lx1 > lx0 and ly1 > ly0:
            ink[ly0:ly1, lx0:lx1] = 0

    # Also drop stray specks / isolated text characters before morphological closing
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    areas = stats[:, cv2.CC_STAT_AREA]
    bws = stats[:, cv2.CC_STAT_WIDTH]
    bhs = stats[:, cv2.CC_STAT_HEIGHT]
    max_dim = np.maximum(bws, bhs)
    min_dim = np.maximum(1, np.minimum(bws, bhs))
    keep_comp = (areas >= 900) | (max_dim >= 85) | ((max_dim >= 30) & (max_dim / min_dim >= 3.5))
    keep_comp[0] = False
    line_ink = keep_comp[lbl].astype(np.uint8)

    # Bridge dashed parcel/match lines
    dash_canvas = _bridge_dashes(line_ink, lbl, stats, max_ext_px=70.0)

    # Apply explicit tract-line seals if needed
    for poly_pts in EXTRA_SEALS_ROT.get(sheet, []):
        pts_sub = np.round(np.asarray(poly_pts, dtype=np.float64) - np.array([x0, y0])).astype(np.int32)
        cv2.polylines(dash_canvas, [pts_sub], False, 1, thickness=4)

    # Draw outer crop boundary seal + gentle TIGER town seal so edge parcels stay closed
    town_seal = _build_town_seal_rot(sheet, g_sheet, ctr, theta_deg, (x0, y0, x1, y1))

    # Slightly wider closing kernel heals faint Mylar scan breaks on large tracts
    close_k = 7 if sheet in ("1", "2", "4") else 5
    walls = cv2.morphologyEx(
        line_ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    )
    walls = walls | dash_canvas | town_seal
    walls = cv2.morphologyEx(
        walls, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    # Seal crop frame edges cleanly (wait: only along frame edges, we still discard border_ids unless
    # they're real interior parcels sealed by town_seal!)
    bg = (walls == 0).astype(np.uint8)

    # Also mask out pixels outside TIGER town (+40 ft) so margin white space floods immediately as border
    import geo_utils as G
    M_raw_to_rot = GR._rot_px_to_raw_px_mat(raw_w, raw_h, rot_ccw)
    P = np.array(g_sheet["px_to_utm"])
    M_utm_to_rot = M_raw_to_rot @ np.linalg.inv(np.vstack([P.T, [0, 0, 1]]))
    bdy_utm = G.load_cousub_utm().buffer(45.0 * C.M_PER_FT)
    pts_utm = np.array(bdy_utm.exterior.coords)
    pts_rot = (M_utm_to_rot @ np.column_stack([pts_utm, np.ones(len(pts_utm))]).T).T[:, :2]
    town_fill = np.zeros((sH, sW), dtype=np.uint8)
    cv2.fillPoly(town_fill, [np.round(pts_rot - np.array([x0, y0])).astype(np.int32)], 1)
    bg = bg & town_fill

    # Seal crop edge so cross-sheet edge lots (cut by KEEP_BOX_ROT on M1/M3/M5/M7/M2/M4/M6)
    # don't bleed out into border_ids! Wait — only seal the interior match-line edges, NOT exterior town edges.
    # Since `bg` is already `& town_fill`, sealing the crop frame itself only closes match-line cuts!
    cv2.rectangle(bg, (0, 0), (sW - 1, sH - 1), 0, thickness=3)

    n_bg, lbl_bg, st_bg, _ = cv2.connectedComponentsWithStats(bg, 4)

    min_area_px = int(C.MIN_PARCEL_FT2 * (px_per_ft ** 2))
    max_area_px = int(0.88 * sH * sW)
    min_inradius_px = 5.5 * px_per_ft  # >= 11 ft wide

    rej = {"area": 0, "sliver": 0, "degenerate": 0, "road": 0, "container": 0}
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
        cnts, hier = cv2.findContours(sub_c, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            rej["degenerate"] += 1
            continue
        hier = hier[0]
        oy2, ox2 = sl[0].start, sl[1].start

        def simp_rot(c):
            eps = max(1.0, 0.0008 * cv2.arcLength(c, True))
            return cv2.approxPolyDP(c, eps, True).reshape(-1, 2) + [ox2 + x0, oy2 + y0]

        outers = [m for m in range(len(cnts)) if hier[m][3] == -1]
        oi = max(outers, key=lambda m: cv2.contourArea(cnts[m]))
        ext_rot = simp_rot(cnts[oi])
        if len(ext_rot) < 3:
            rej["degenerate"] += 1
            continue
        holes_rot = []
        m = hier[oi][2]
        while m != -1:
            if cv2.contourArea(cnts[m]) > 0.5 * min_area_px:
                hr = simp_rot(cnts[m])
                if len(hr) >= 3:
                    holes_rot.append(hr)
            m = hier[m][0]

        px_area = float(cv2.contourArea(ext_rot)) - sum(cv2.contourArea(hr) for hr in holes_rot)
        if px_area < min_area_px:
            rej["area"] += 1
            continue

        perim = cv2.arcLength(ext_rot.astype(np.int32), True) + sum(cv2.arcLength(hr.astype(np.int32), True) for hr in holes_rot)
        compact = float(4 * np.pi * px_area / (perim ** 2)) if perim > 0 else 0.0
        dmax_ft = dmax * ft_per_px
        # Reject road corridors while keeping narrow village strip lots (like 49-13-1..9)
        is_compact_tiny = compact >= 0.28 and dmax_ft >= 11.0
        if (compact < 0.025 and dmax_ft < 110.0) or (
            not is_compact_tiny
            and (
                dmax_ft < 18.0
                or (dmax_ft < 48.0 and compact < 0.14)
            )
        ):
            rej["road"] += 1
            continue

        bx, by, bw, bh = cv2.boundingRect(cnts[oi])
        iy, ix = np.unravel_index(np.argmax(dt_sub), dt_sub.shape)
        pos_rot = np.array([[float(ix + ox2 + x0), float(iy + oy2 + y0)]])
        cent_rot = np.array([[bx + bw * 0.5 + ox2 + x0, by + bh * 0.5 + oy2 + y0]])

        # Map rings + centroid + pos back to RAW pixel coords
        rings_raw = [_rot_to_raw_pts(ext_rot.astype(np.float64), M_rot_to_raw).tolist()]
        for hr in holes_rot:
            rings_raw.append(_rot_to_raw_pts(hr.astype(np.float64), M_rot_to_raw).tolist())
        pos_raw = _rot_to_raw_pts(pos_rot, M_rot_to_raw)[0]
        cent_raw = _rot_to_raw_pts(cent_rot, M_rot_to_raw)[0]
        ext_raw = np.array(rings_raw[0])
        rx0, ry0 = float(ext_raw[:, 0].min()), float(ext_raw[:, 1].min())
        rx1, ry1 = float(ext_raw[:, 0].max()), float(ext_raw[:, 1].max())

        polys.append({
            "id": int(i),
            "rings": rings_raw,
            "rings_rot": [ext_rot.tolist()] + [hr.tolist() for hr in holes_rot],
            "px_area": px_area,
            "area_acres_scale": round(px_area * (ft_per_px ** 2) / 43560.0, 3),
            "centroid_px": [float(cent_raw[0]), float(cent_raw[1])],
            "pos_px": [float(pos_raw[0]), float(pos_raw[1])],
            "pos_rot": [float(pos_rot[0, 0]), float(pos_rot[0, 1])],
            "bbox_px": [int(rx0), int(ry0), int(max(1, rx1 - rx0)), int(max(1, ry1 - ry0))],
            "bbox_rot": [int(bx + ox2 + x0), int(by + oy2 + y0), int(bw), int(bh)],
            "n_vertices": int(len(ext_rot)),
            "n_holes": len(holes_rot),
            "dmax_ft": round(dmax_ft, 1),
            "compact": round(compact, 3),
        })

    # Drop container polygons enclosing >= CONTAINER_MIN_ENCLOSED other centroids
    if len(polys) > 1:
        geoms, cents = [], []
        for p in polys:
            try:
                g = Polygon(p["rings_rot"][0], p["rings_rot"][1:])
                if not g.is_valid:
                    g = g.buffer(0)
            except Exception:
                g = None
            geoms.append(g)
            cents.append(Point(p["pos_rot"]))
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

    # Drop rings_rot from saved JSON? Keep compact? Actually useful for fast OCR crops in rotated coords!
    out = {
        "sheet": sheet,
        "raw_wh": [raw_w, raw_h],
        "rot_wh": [rw, rh],
        "rot_ccw_deg": rot_ccw,
        "crop_rot_xyxy": [x0, y0, x1, y1],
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
        prev = cv2.cvtColor(sub, cv2.COLOR_GRAY2BGR)
        overlay = prev.copy()
        rng = np.random.default_rng(42 + int(sheet))
        for p in polys:
            color = [int(c) for c in rng.integers(80, 235, size=3)]
            pts = np.array(p["rings_rot"][0], np.int32) - np.array([x0, y0])
            cv2.fillPoly(overlay, [pts], color)
            for hr in p["rings_rot"][1:]:
                cv2.fillPoly(overlay, [np.array(hr, np.int32) - np.array([x0, y0])], (255, 255, 255))
        prev = cv2.addWeighted(overlay, 0.45, prev, 0.55, 0)
        for p in polys:
            for ri, ring in enumerate(p["rings_rot"]):
                pts = np.array(ring, np.int32) - np.array([x0, y0])
                cv2.polylines(prev, [pts], True, (0, 0, 220) if ri else (0, 120, 0), 2)
            px_c, py_c = int(p["pos_rot"][0] - x0), int(p["pos_rot"][1] - y0)
            cv2.putText(prev, str(p["id"]), (px_c - 12, py_c + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (140, 0, 0), 2)
        sc = 2200 / max(sH, sW)
        prev = cv2.resize(prev, (int(sW * sc), int(sH * sc)))
        d = os.path.join(C.QA_DIR, "vectorize")
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f"map_{sheet}.poly.png"), prev)

    print(
        f"map_{sheet}: {out['n_parcels']:3d} parcels  {out['total_acres']:8.1f} ac  rej={rej}",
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
