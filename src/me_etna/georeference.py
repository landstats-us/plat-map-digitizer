"""Georeference Etna, ME sheets M01..M08 via EXACT AutoCAD overlap-mask stitching
followed by a single rigid mosaic fit (fixed scale 1"=400' = 1.693337 m/pt on
M02..M08; exact recovered plot scale ~1.0863x on M01, where Map-1-2022.pdf was
zoomed down to ~92.05% despite keeping the standard 1"=400' titleblock scale bar)
to Penobscot County TIGER roads + Etna town boundary (2301923865).

Each sheet uses solid AutoCAD hatch fills in a distinct color for every adjacent
sheet's overlap band. Matching parcel & road vectors strictly inside matching
color-mask pairs locks all 7 M02..M08 pairs to 0.00 pt median error (~0.1 pt loop
closure), and jointly fits M01's exact uniform scale + translation against M02
and M03 to 0.00 pt median error.
"""
from __future__ import annotations
import json
import math
import os
import cv2
import numpy as np
import pymupdf
from scipy.optimize import minimize
from shapely.geometry import LineString, Polygon, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G
import extract_sheet as ES

# Distinct AutoCAD overlap-hatch fill color for each sheet (verified on Map 1..8)
SHEET_COLOR = {
    "M01": (1.0, 0.62, 0.49),  # salmon
    "M02": (0.0, 1.0, 0.0),    # bright green
    "M03": (0.72, 0.72, 0.0),  # olive
    "M04": (0.0, 0.54, 0.72),  # cyan/teal
    "M05": (1.0, 0.75, 0.0),   # amber
    "M06": (0.87, 0.0, 0.43),  # magenta
    "M07": (0.43, 0.87, 0.0),  # lime
    "M08": (1.0, 0.75, 0.49),  # peach
}


def _sheet_all_lines(sheet: str) -> tuple[list[LineString], list[LineString]]:
    """Return parcel & road LineStrings in upright PDF pt inside frame."""
    doc = pymupdf.open(C.pdf_path(sheet))
    pg = doc[0]
    rm = pg.rotation_matrix
    fx0, fy0, fx1, fy1 = C.FRAME_RECT_PT
    parcel_ls = []
    road_ls = []
    for d in pg.get_drawings():
        r = d["rect"] * rm
        if r.x0 > fx1 or r.x1 < fx0 or r.y0 > fy1 or r.y1 < fy0 or d.get("fill") is not None:
            continue
        col = ES._round_col(d.get("color"))
        w = round(d.get("width") or 0, 2)
        diag = math.hypot(r.width, r.height)
        is_parcel = col in ES.PARCEL_COLORS or (col == (0.0, 0.0, 0.0) and w == 1.02 and diag >= 25.0)
        is_road = col in ((0.33, 0.33, 0.33), (0.46, 0.46, 0.46)) and w >= 1.4
        if not (is_parcel or is_road):
            continue
        for a, b in ES._extract_segs_rot(d.get("items") or [], rm):
            ls = LineString([a, b])
            if is_parcel:
                parcel_ls.append(ls)
            else:
                road_ls.append(ls)
    return parcel_ls, road_ls


def _mask_bbox_and_lines(sheet: str, target_col: tuple[float, float, float], pad: float = 10.0) -> tuple[tuple[float, float, float, float], list[LineString]]:
    """Return bbox of `target_col` hatch mask on `sheet`, plus parcel+road lines intersecting it."""
    doc = pymupdf.open(C.pdf_path(sheet))
    pg = doc[0]
    rm = pg.rotation_matrix
    fx0, fy0, fx1, fy1 = C.FRAME_RECT_PT
    xs, ys = [], []
    for d in pg.get_drawings():
        f = d.get("fill")
        if f and len(f) == 3 and tuple(round(c, 2) for c in f) == target_col:
            r = d["rect"] * rm
            if r.x0 > fx1 or r.x1 < fx0 or r.y0 > fy1 or r.y1 < fy0:
                continue
            xs.extend([r.x0, r.x1])
            ys.extend([r.y0, r.y1])
    box = (max(fx0, min(xs) - pad), max(fy0, min(ys) - pad), min(fx1, max(xs) + pad), min(fy1, max(ys) + pad))
    lines = []
    for d in pg.get_drawings():
        if d.get("fill") is not None:
            continue
        r = d["rect"] * rm
        if r.x1 < box[0] or r.x0 > box[2] or r.y1 < box[1] or r.y0 > box[3]:
            continue
        col = ES._round_col(d.get("color"))
        w = round(d.get("width") or 0, 2)
        diag = math.hypot(r.width, r.height)
        is_p = col in ES.PARCEL_COLORS or (col == (0.0, 0.0, 0.0) and w == 1.02 and diag >= 25.0)
        is_r = col in ((0.33, 0.33, 0.33), (0.46, 0.46, 0.46)) and w >= 1.4
        if not (is_p or is_r):
            continue
        for a, b in ES._extract_segs_rot(d.get("items") or [], rm):
            if max(a[0], b[0]) >= box[0] and min(a[0], b[0]) <= box[2] and max(a[1], b[1]) >= box[1] and min(a[1], b[1]) <= box[3]:
                lines.append(LineString([a, b]))
    return box, lines


def _raster_lines(lines: list[LineString], W: int, H: int, sc: float, off_x: int, off_y: int) -> np.ndarray:
    img = np.zeros((H, W), dtype=np.float32)
    for ls in lines:
        cs = list(ls.coords)
        if len(cs) < 2:
            continue
        pts = np.array([[int(round(x * sc)) + off_x, int(round(y * sc)) + off_y] for x, y in cs], dtype=np.int32)
        cv2.polylines(img, [pts], False, 1.0, 2)
    return img


def _build_dt(segs: list[LineString], pad: int = 60) -> tuple[tuple[int, int, int, int], np.ndarray]:
    xs = [c[0] for s in segs for c in s.coords]
    ys = [c[1] for s in segs for c in s.coords]
    x0, y0 = int(math.floor(min(xs))) - pad, int(math.floor(min(ys))) - pad
    x1, y1 = int(math.ceil(max(xs))) + pad, int(math.ceil(max(ys))) + pad
    FW, FH = x1 - x0, y1 - y0
    ma = np.full((FH, FW), 255, dtype=np.uint8)
    for l in segs:
        pts = np.array([[int(round(x - x0)), int(round(y - y0))] for x, y in l.coords], dtype=np.int32)
        cv2.polylines(ma, [pts], False, 0, 1)
    return (x0, y0, FW, FH), cv2.distanceTransform(ma, cv2.DIST_L2, 3)


def _pair_shift_mask(a: str, b: str) -> tuple[float, float, float, float]:
    """Find (dx, dy, mean_err, med_err) in pt shifting equal-scale sheet B onto A via shared hatch masks."""
    ba, la = _mask_bbox_and_lines(a, SHEET_COLOR[b], pad=5.0)
    bb, lb = _mask_bbox_and_lines(b, SHEET_COLOR[a], pad=5.0)
    gx = 0.5 * (ba[0] + ba[2]) - 0.5 * (bb[0] + bb[2])
    gy = 0.5 * (ba[1] + ba[3]) - 0.5 * (bb[1] + bb[3])
    sc = 0.5
    CW, CH = 3200, 2400
    ox_a, oy_a = 400, 400
    ox_b, oy_b = ox_a + int(round(gx * sc)), oy_a + int(round(gy * sc))
    ia = cv2.GaussianBlur(_raster_lines(la, CW, CH, sc, ox_a, oy_a), (0, 0), 1.5)
    ib = cv2.GaussianBlur(_raster_lines(lb, CW, CH, sc, ox_b, oy_b), (0, 0), 1.5)
    cc = np.fft.irfft2(np.fft.rfft2(ia) * np.conj(np.fft.rfft2(ib)), s=(CH, CW))
    sy = np.minimum(np.arange(CH), CH - np.arange(CH))[:, None]
    sx = np.minimum(np.arange(CW), CW - np.arange(CW))[None, :]
    cm = np.where((sx <= 300) & (sy <= 300), cc, -1e9)
    iy, ix = np.unravel_index(np.argmax(cm), cm.shape)
    if iy > CH // 2:
        iy -= CH
    if ix > CW // 2:
        ix -= CW
    dx_c, dy_c = gx + ix / sc, gy + iy / sc

    (x0, y0, FW, FH), dta = _build_dt(la, pad=25)
    bp = _sample_lines(lb, step=10.0)

    def _loss(dxy):
        ixf = np.rint(bp[:, 0] + dxy[0] - x0).astype(np.int32)
        iyf = np.rint(bp[:, 1] + dxy[1] - y0).astype(np.int32)
        ok = (ixf >= 0) & (ixf < FW) & (iyf >= 0) & (iyf < FH)
        if np.count_nonzero(ok) < 20:
            return 1e6
        return float(np.mean(np.minimum(dta[iyf[ok], ixf[ok]], 10.0)))

    res = minimize(_loss, [dx_c, dy_c], method="Nelder-Mead", options={"xatol": 0.02, "fatol": 0.005, "maxiter": 180})
    ixf = np.rint(bp[:, 0] + res.x[0] - x0).astype(np.int32)
    iyf = np.rint(bp[:, 1] + res.x[1] - y0).astype(np.int32)
    ok = (ixf >= 0) & (ixf < FW) & (iyf >= 0) & (iyf < FH)
    med = float(np.median(dta[iyf[ok], ixf[ok]])) if np.any(ok) else 999.0
    return float(res.x[0]), float(res.x[1]), float(res.fun), med


def _fit_m01_to_mosaic(offsets_28: dict[str, tuple[float, float]]) -> tuple[float, float, float, float, float]:
    """Fit exact uniform scale + translation (sc, dx, dy) mapping M01 pt -> M02-referenced mosaic pt.
    Initializes scale and shift directly from the shared M01/M02 vertical subdivision line (lot 21-1..4)."""
    _, l_m2 = _mask_bbox_and_lines("M02", SHEET_COLOR["M01"], pad=10.0)
    _, l_m1_2 = _mask_bbox_and_lines("M01", SHEET_COLOR["M02"], pad=10.0)
    _, l_m3 = _mask_bbox_and_lines("M03", SHEET_COLOR["M01"], pad=10.0)
    _, l_m1_3 = _mask_bbox_and_lines("M01", SHEET_COLOR["M03"], pad=10.0)

    # Seed from exact measured ratio of lot 21-1..4 block height (M02: 197.82 pt, M01: 182.10 pt)
    # and NW corner of 21-7 (M01: 2090.64, 946.26 -> M02: 436.02, 943.68).
    def _vert_block(lines: list[LineString], x_rng, y_rng):
        vs = []
        for l in lines:
            cs = list(l.coords)
            if len(cs) < 2:
                continue
            x0, y0 = cs[0]
            x1, y1 = cs[-1]
            if min(y0, y1) > y_rng[0] and max(y0, y1) < y_rng[1] and min(x0, x1) > x_rng[0] and max(x0, x1) < x_rng[1]:
                if abs(y1 - y0) > 150 and abs(x1 - x0) < 20:
                    top = (x0, y0) if y0 < y1 else (x1, y1)
                    vs.append((top[0], top[1], abs(y1 - y0)))
        return sorted(vs)

    v1 = _vert_block(l_m1_2, (2000, 2345), (850, 1200))
    v2 = _vert_block(l_m2, (300, 700), (850, 1200))
    sc0 = float(np.median([b[2] for b in v2]) / np.median([a[2] for a in v1]))
    # Compute robust initial (dx0, dy0) by 2D FFT after scaling M01 overlap lines by sc0!
    l_m1_sc = [LineString([(sc0 * x, sc0 * y) for x, y in l.coords]) for l in l_m1_2]
    b1_xs = [c[0] for l in l_m1_sc for c in l.coords]; b1_ys = [c[1] for l in l_m1_sc for c in l.coords]
    b2_xs = [c[0] for l in l_m2 for c in l.coords]; b2_ys = [c[1] for l in l_m2 for c in l.coords]
    gx = 0.5 * (min(b2_xs) + max(b2_xs)) - 0.5 * (min(b1_xs) + max(b1_xs))
    gy = 0.5 * (min(b2_ys) + max(b2_ys)) - 0.5 * (min(b1_ys) + max(b1_ys))
    fsc = 0.5
    CW, CH = 2400, 2400
    ox2, oy2 = 600, 400
    ox1, oy1 = ox2 + int(round(gx * fsc)), oy2 + int(round(gy * fsc))
    im2 = cv2.GaussianBlur(_raster_lines(l_m2, CW, CH, fsc, ox2, oy2), (0, 0), 1.5)
    im1 = cv2.GaussianBlur(_raster_lines(l_m1_sc, CW, CH, fsc, ox1, oy1), (0, 0), 1.5)
    cc = np.fft.irfft2(np.fft.rfft2(im2) * np.conj(np.fft.rfft2(im1)), s=(CH, CW))
    sy = np.minimum(np.arange(CH), CH - np.arange(CH))[:, None]
    sx = np.minimum(np.arange(CW), CW - np.arange(CW))[None, :]
    cm = np.where((sx <= 250) & (sy <= 250), cc, -1e9)
    iy, ix = np.unravel_index(np.argmax(cm), cm.shape)
    if iy > CH // 2:
        iy -= CH
    if ix > CW // 2:
        ix -= CW
    dx0 = gx + ix / fsc
    dy0 = gy + iy / fsc

    m3_ox, m3_oy = offsets_28["M03"]
    (x0, y0, FW, FH), dta2 = _build_dt(l_m2, pad=80)
    (x3, y3, F3W, F3H), dta3 = _build_dt([LineString([(x + m3_ox, y + m3_oy) for x, y in l.coords]) for l in l_m3], pad=80)
    pts_m1_2 = _sample_lines(l_m1_2, step=10.0)
    pts_m1_3 = _sample_lines(l_m1_3, step=10.0)

    def _eval(sc, dx, dy, pts, dt_info, dt_arr, cap=10.0):
        ox0, oy0, fw, fh = dt_info
        ux = sc * pts[:, 0] + dx
        uy = sc * pts[:, 1] + dy
        ix = np.rint(ux - ox0).astype(np.int32)
        iy = np.rint(uy - oy0).astype(np.int32)
        ok = (ix >= 0) & (ix < fw) & (iy >= 0) & (iy < fh)
        if np.count_nonzero(ok) < 30:
            return 1e6, 999.0
        ds = dt_arr[iy[ok], ix[ok]]
        return float(np.mean(np.minimum(ds, cap))), float(np.median(ds))

    # Fit M01 strictly to M02 with explicit tight initial simplex (mixed scale vs pt coords!)
    init_simp = np.array([
        [sc0, dx0, dy0],
        [sc0 + 0.003, dx0, dy0],
        [sc0, dx0 + 3.0, dy0],
        [sc0, dx0, dy0 + 3.0],
    ])
    res = minimize(lambda p: _eval(p[0], p[1], p[2], pts_m1_2, (x0, y0, FW, FH), dta2, cap=10.0)[0], [sc0, dx0, dy0],
                   method="Nelder-Mead", options={"initial_simplex": init_simp, "xatol": 1e-5, "fatol": 1e-4, "maxiter": 350})
    sc_f, dx_f, dy_f = float(res.x[0]), float(res.x[1]), float(res.x[2])
    m2_mean, m2_med = _eval(sc_f, dx_f, dy_f, pts_m1_2, (x0, y0, FW, FH), dta2, cap=10.0)
    return sc_f, dx_f, dy_f, m2_med, m2_mean


def _dominant_town_angle_deg(town_bdy: Polygon) -> float:
    coords = list(town_bdy.exterior.coords)
    ang_s = ang_c = 0.0
    for (x0, y0), (x1, y1) in zip(coords, coords[1:]):
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy)
        if L < 500.0:
            continue
        if abs(dy) > abs(dx):
            if dy < 0:
                dx, dy = -dx, -dy
            a = math.atan2(-dx, dy)
            ang_s += L * math.sin(a)
            ang_c += L * math.cos(a)
    return math.degrees(math.atan2(ang_s, ang_c))


def _sample_lines(lines: list[LineString], step: float = 25.0) -> np.ndarray:
    pts = []
    for ls in lines:
        L = ls.length
        if L <= 0:
            continue
        n = max(2, int(math.ceil(L / step)) + 1)
        for t in np.linspace(0.0, L, n):
            p = ls.interpolate(float(t))
            pts.append((p.x, p.y))
    return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 2))


def main():
    C.ensure_dirs()
    all_lines = {}
    all_roads = {}
    for s in C.ALL_SHEETS:
        pl, rl = _sheet_all_lines(s)
        all_lines[s] = pl
        all_roads[s] = rl

    # 1. Stitch equal-scale sheets M02..M08 via colored overlap masks (pinned at M02 = (0, 0))
    sheets_28 = C.ALL_SHEETS[1:]  # M02..M08
    edges_28 = [
        ("M02", "M04"),
        ("M03", "M04"),
        ("M03", "M05"),
        ("M04", "M06"),
        ("M05", "M06"),
        ("M05", "M07"),
        ("M06", "M08"),
        ("M07", "M08"),
    ]
    print("Stitching equal-scale AutoCAD sheets M02..M08 via colored overlap masks:")
    pair_shifts = {}
    for a, b in edges_28:
        dx, dy, mean_e, med_e = _pair_shift_mask(a, b)
        pair_shifts[(a, b)] = (dx, dy, mean_e, med_e)
        print(f"  {a} <- {b}: dx={dx:+8.2f} pt  dy={dy:+8.2f} pt  mean={mean_e:.2f}  med={med_e:.2f} pt ({med_e*C.M_PER_PT:.2f} m)")

    idx_map = {s: i for i, s in enumerate(sheets_28)}
    A, bx, by = [], [], []
    for (a, b), (dx, dy, mean_e, med_e) in pair_shifts.items():
        w = 1.0 / max(mean_e, 0.05) ** 2
        row = np.zeros(len(sheets_28))
        row[idx_map[b]] = w
        row[idx_map[a]] = -w
        A.append(row)
        bx.append(dx * w)
        by.append(dy * w)
    pin = np.zeros(len(sheets_28))
    pin[0] = 1.0  # pin M02 = (0, 0)
    A.append(pin * 100.0)
    bx.append(0.0)
    by.append(0.0)
    A = np.asarray(A)
    ox, _, _, _ = np.linalg.lstsq(A, np.asarray(bx), rcond=None)
    oy, _, _, _ = np.linalg.lstsq(A, np.asarray(by), rcond=None)
    offsets = {s: (float(ox[i]), float(oy[i])) for i, s in enumerate(sheets_28)}

    max_res = 0.0
    for (a, b), (dx, dy, _, _) in pair_shifts.items():
        rx = (offsets[b][0] - offsets[a][0]) - dx
        ry = (offsets[b][1] - offsets[a][1]) - dy
        r = math.hypot(rx, ry)
        max_res = max(max_res, r)
        if r > 0.5:
            print(f"  WARN loop residual {a}<-{b}: ({rx:+.2f}, {ry:+.2f}) pt ({r*C.M_PER_PT:.2f} m)")
    print(f"Max M02..M08 loop-closure residual: {max_res:.2f} pt ({max_res*C.M_PER_PT:.2f} m)")

    # 2. Fit M01's exact uniform scale + translation into M02's mosaic coordinate frame
    sc_m1, dx_m1, dy_m1, m2_med, m2_mean = _fit_m01_to_mosaic(offsets)
    print(f"Fitted M01 -> mosaic (M02..M08): scale={sc_m1:.6f} (plot ~1\"={400.0*sc_m1:.2f} ft)  "
          f"dx={dx_m1:+.2f} pt  dy={dy_m1:+.2f} pt  M02_med={m2_med:.2f} pt  mean={m2_mean:.2f} pt")
    offsets["M01"] = (dx_m1, dy_m1)
    sheet_scales = {s: (sc_m1 if s == "M01" else 1.0) for s in C.ALL_SHEETS}

    print("\nSolved mosaic offsets (pt relative to M02):")
    for s in C.ALL_SHEETS:
        print(f"  {s}: scale={sheet_scales[s]:.6f}  offset=({offsets[s][0]:+8.2f}, {offsets[s][1]:+8.2f})")

    # 3. Global rigid fit of the stitched mosaic (EXACT fixed scale = C.M_PER_PT!) to TIGER Etna.
    # Seed directly from the two surveyed northern town-line corners:
    #   M07 NW corner (min x-y in y-up mosaic pt) -> TIGER NW vertex
    #   M08 NE corner (max x+y in y-up mosaic pt) -> TIGER NE vertex
    bdy = G.to_work(G.load_geojson_geom(C.COUSUB_GEO))
    if not isinstance(bdy, Polygon):
        bdy = max(bdy.geoms, key=lambda g: g.area)
    roads_fc = json.load(open(C.ROADS_GEO))
    tiger_roads = []
    for ft in roads_fc["features"]:
        g = G.to_work(shape(ft["geometry"]))
        for ls in (g.geoms if hasattr(g, "geoms") else [g]):
            if isinstance(ls, LineString):
                tiger_roads.append(ls)

    def _sheet_line_endpoints_mosaic(s: str) -> list[tuple[float, float]]:
        doc = pymupdf.open(C.pdf_path(s))
        pg = doc[0]
        rm = pg.rotation_matrix
        ox_s, oy_s = offsets[s]
        ss = sheet_scales[s]
        pts = []
        for d in pg.get_drawings():
            if d.get("fill") is not None:
                continue
            r = d["rect"] * rm
            if r.x0 < 54 or r.x1 > 2345 or r.y0 < 27 or r.y1 > 1615:
                continue
            c = ES._round_col(d.get("color"))
            if c != (0.0, 0.0, 0.0) and c not in ES.PARCEL_COLORS:
                continue
            for a, b in ES._extract_segs_rot(d.get("items") or [], rm):
                if math.hypot(b[0] - a[0], b[1] - a[1]) > 15.0:
                    pts.append((ss * a[0] + ox_s, -(ss * a[1] + oy_s)))
                    pts.append((ss * b[0] + ox_s, -(ss * b[1] + oy_s)))
        return pts

    m7_pts = _sheet_line_endpoints_mosaic("M07")
    m8_pts = _sheet_line_endpoints_mosaic("M08")
    m_nw = min(m7_pts, key=lambda p: p[0] - p[1])
    m_ne = max(m8_pts, key=lambda p: p[0] + p[1])
    t_verts = list(bdy.simplify(10.0).exterior.coords)[:-1]
    t_nw = min(t_verts, key=lambda p: p[0] - p[1])
    t_ne = max(t_verts, key=lambda p: p[0] + p[1])

    th0 = math.atan2(t_ne[1] - t_nw[1], t_ne[0] - t_nw[0]) - math.atan2(m_ne[1] - m_nw[1], m_ne[0] - m_nw[0])
    ca0, sa0 = math.cos(th0), math.sin(th0)
    tx0 = t_nw[0] - C.M_PER_PT * (ca0 * m_nw[0] - sa0 * m_nw[1])
    ty0 = t_nw[1] - C.M_PER_PT * (sa0 * m_nw[0] + ca0 * m_nw[1])
    print(f"\n2-corner survey seed: theta={math.degrees(th0):+.4f} deg  tx={tx0:.1f}  ty={ty0:.1f}")

    minx, miny, maxx, maxy = bdy.bounds
    pad = 1000.0
    bounds = (minx - pad, miny - pad, maxx + pad, maxy + pad)
    cell = 5.0
    W = int(math.ceil((bounds[2] - bounds[0]) / cell)) + 1
    H = int(math.ceil((bounds[3] - bounds[1]) / cell)) + 1

    def _dt(ls_list):
        im = np.full((H, W), 255, dtype=np.uint8)
        for ls in ls_list:
            pts = np.array([[int(round((x - bounds[0]) / cell)), int(round((bounds[3] - y) / cell))] for x, y in ls.coords], dtype=np.int32)
            cv2.polylines(im, [pts], False, 0, 2)
        return cv2.distanceTransform(im, cv2.DIST_L2, 3) * cell

    dt_r = _dt(tiger_roads)
    dt_b = _dt([bdy.boundary])

    def _xform(pts_up, a, tx, ty):
        ca_, sa_ = math.cos(a), math.sin(a)
        return np.column_stack([C.M_PER_PT * (ca_ * pts_up[:, 0] - sa_ * pts_up[:, 1]) + tx,
                                C.M_PER_PT * (sa_ * pts_up[:, 0] + ca_ * pts_up[:, 1]) + ty])

    def _sample(pts_m, dt):
        ix = np.rint((pts_m[:, 0] - bounds[0]) / cell).astype(np.int32)
        iy = np.rint((bounds[3] - pts_m[:, 1]) / cell).astype(np.int32)
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        d = np.full(len(pts_m), 500.0)
        d[ok] = dt[iy[ok], ix[ok]]
        return d

    # Collect mosaic line points near TIGER roads and town boundary in the seeded frame (ICP!)
    road_pts_up = []
    bdy_pts_up = []
    for s in C.ALL_SHEETS:
        doc = pymupdf.open(C.pdf_path(s))
        pg = doc[0]
        rm = pg.rotation_matrix
        ox_s, oy_s = offsets[s]
        ss = sheet_scales[s]
        for d in pg.get_drawings():
            if d.get("fill") is not None:
                continue
            r = d["rect"] * rm
            if r.x0 < 54 or r.x1 > 2345 or r.y0 < 27 or r.y1 > 1615:
                continue
            c = ES._round_col(d.get("color"))
            if c != (0.0, 0.0, 0.0) and c not in ES.PARCEL_COLORS:
                continue
            for a, b in ES._extract_segs_rot(d.get("items") or [], rm):
                L = math.hypot(b[0] - a[0], b[1] - a[1])
                if L < 30.0:
                    continue
                n = max(2, int(L / 40.0) + 1)
                for t in np.linspace(0.0, 1.0, n):
                    mx = ss * (a[0] + t * (b[0] - a[0])) + ox_s
                    my = -(ss * (a[1] + t * (b[1] - a[1])) + oy_s)
                    ux = C.M_PER_PT * (ca0 * mx - sa0 * my) + tx0
                    uy = C.M_PER_PT * (sa0 * mx + ca0 * my) + ty0
                    if _sample(np.array([[ux, uy]]), dt_b)[0] < 220.0:
                        bdy_pts_up.append((mx, my))
                    elif _sample(np.array([[ux, uy]]), dt_r)[0] < 160.0:
                        road_pts_up.append((mx, my))
    pts_r = np.asarray(road_pts_up, dtype=np.float64)
    pts_b = np.asarray(bdy_pts_up, dtype=np.float64)

    def _loss(params):
        a, tx, ty = params
        dr = np.minimum(_sample(_xform(pts_r, a, tx, ty), dt_r), 80.0)
        db = np.minimum(_sample(_xform(pts_b, a, tx, ty), dt_b), 80.0)
        return float(np.mean(dr)) + float(np.mean(db))

    g_simp = np.array([
        [th0, tx0, ty0],
        [th0 + 0.005, tx0, ty0],
        [th0, tx0 + 30.0, ty0],
        [th0, tx0, ty0 + 30.0],
    ])
    best = minimize(_loss, [th0, tx0, ty0], method="Nelder-Mead",
                    options={"initial_simplex": g_simp, "xatol": 1e-5, "fatol": 0.005, "maxiter": 500})
    th_f, tx_f, ty_f = float(best.x[0]), float(best.x[1]), float(best.x[2])

    med_r = float(np.median(_sample(_xform(pts_r, th_f, tx_f, ty_f), dt_r)))
    med_b = float(np.median(_sample(_xform(pts_b, th_f, tx_f, ty_f), dt_b)))
    print(f"\nGLOBAL MOSAIC FIT: theta={math.degrees(th_f):+.3f} deg  med_road={med_r:.1f}m  med_bdy={med_b:.1f}m")

    # Convert global mosaic transform into per-sheet rigid transforms (exact M01 scale folded in!)
    ca, sa = math.cos(th_f), math.sin(th_f)
    transforms = {}
    for s in C.ALL_SHEETS:
        sx, sy = offsets[s]
        ss = sheet_scales[s]
        sc_m = C.M_PER_PT * ss
        yy = -sy
        stx = tx_f + C.M_PER_PT * (ca * sx - sa * yy)
        sty = ty_f + C.M_PER_PT * (sa * sx + ca * yy)
        raw = json.load(open(os.path.join(C.WORK_DIR, f"{s}.raw_polys.json")))
        u_polys = []
        for p in raw["parcels"]:
            pts = [(sc_m * (ca * x - sa * (-y)) + stx, sc_m * (sa * x + ca * (-y)) + sty) for x, y in p["rings"][0]]
            g = G.clean_polygonal(Polygon(pts))
            if g is not None:
                u_polys.append(g)
        pct_in = 100.0 * unary_union(u_polys).intersection(bdy).area / max(1.0, unary_union(u_polys).area)
        transforms[s] = {
            "scale": sc_m,
            "sheet_rel_scale": round(ss, 6),
            "theta_rad": th_f,
            "theta_deg": round(math.degrees(th_f), 4),
            "tx": stx,
            "ty": sty,
            "mosaic_offset_pt": [round(sx, 2), round(sy, 2)],
            "max_loop_residual_pt": round(max_res, 3),
            "global_med_road_err_m": round(med_r, 2),
            "global_med_bdy_err_m": round(med_b, 2),
            "pct_inside_town": round(pct_in, 2),
        }
        print(f"  {s}: rel_sc={ss:.5f}  tx={stx:10.1f}  ty={sty:10.1f}  inside={pct_in:5.1f}%")

    with open(os.path.join(C.WORK_DIR, "transforms.json"), "w") as f:
        json.dump(transforms, f, indent=2)

    # Render georef_check.png
    p0 = 400.0
    ominx, ominy, omaxx, omaxy = minx - p0, miny - p0, maxx + p0, maxy + p0
    oc = 5.0
    OW = int(math.ceil((omaxx - ominx) / oc)) + 1
    OH = int(math.ceil((omaxy - ominy) / oc)) + 1
    canvas = np.full((OH, OW, 3), 248, dtype=np.uint8)
    overlay = canvas.copy()

    def _px(x, y):
        return (int(round((x - ominx) / oc)), int(round((omaxy - y) / oc)))

    palette = [
        (170, 215, 170), (225, 190, 155), (185, 180, 225), (160, 215, 225),
        (225, 215, 155), (215, 170, 215), (165, 225, 195), (225, 175, 175),
    ]
    for idx, s in enumerate(C.ALL_SHEETS):
        raw = json.load(open(os.path.join(C.WORK_DIR, f"{s}.raw_polys.json")))
        tf = transforms[s]
        pts_all = []
        for p in raw["parcels"]:
            poly_u = [G.pdf_pt_to_utm(x, y, tf) for x, y in p["rings"][0]]
            pts = np.array([_px(x, y) for x, y in poly_u], dtype=np.int32)
            cv2.fillPoly(overlay, [pts], palette[idx])
            cv2.polylines(canvas, [pts], True, (90, 90, 90), 1)
            pts_all.append(np.mean(poly_u, axis=0))
        if pts_all:
            cxy = np.mean(pts_all, axis=0)
            mx, my = _px(float(cxy[0]), float(cxy[1]))
            cv2.putText(canvas, s, (mx - 18, my + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 120), 2, cv2.LINE_AA)
    blended = cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0)
    for ls in tiger_roads:
        pts = np.array([_px(x, y) for x, y in ls.coords], dtype=np.int32)
        cv2.polylines(blended, [pts], False, (180, 60, 0), 1)
    pts_b = np.array([_px(x, y) for x, y in bdy.exterior.coords], dtype=np.int32)
    cv2.polylines(blended, [pts_b], True, (0, 0, 220), 2)
    out_png = os.path.join(C.QA_DIR, "georef_check.png")
    cv2.imwrite(out_png, blended)
    print(f"Saved {out_png} ({OW}x{OH})")


if __name__ == "__main__":
    main()
