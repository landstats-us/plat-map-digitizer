"""Fast TIGER-anchored placement for all 14 rural + 28 urban Livermore tax map sheets.

Registers every sheet at TRUE plot scale (1in=500ft rural, 1in=100ft urban from each
PDF's /Measure dict) using vectorized Gaussian-kernel chamfer correlation against a
6 m/px UTM reference built from:
  * TIGER 2024 roads clipped to Livermore (livermore_roads_utm19n.geojson)
  * TIGER 2024 water shorelines clipped to Livermore (livermore_water_utm19n.geojson)
  * TIGER 2024 town boundary (livermore_utm19n.geojson)

Key 2026 improvements over assemble.py/place_urban.py:
  * Uses exact per-sheet UTM priors read off the UTM-registered 2026 Index map
    (index_layout.py), NOT 2 fake village cluster points!
  * Solves per-sheet rotation across [-10, +25] deg for rural and [-45, +45] deg for
    urban (e.g. U08 north arrow leans ~30 deg left -> theta ~ -30 deg, while U04 leans
    ~10 deg right -> theta ~ +10 deg!).
  * Uses cv2.matchTemplate on the pre-rendered Gaussian score map per theta — 100x faster
    than brute-force Python loops over (cx, cy) and finds the EXACT global optimum!
"""
from __future__ import annotations
import json
import os
import sys
import numpy as np
import cv2
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import unary_union
import config as C
import geo_utils as G
import index_layout as IL

REF_RES = 4.0     # m/px (upgraded from 6.0 m/px for sharper urban/pond registration)
PAD_M = 2000.0
DT_CLIP = 80.0


def rot(td: float) -> np.ndarray:
    c, s = np.cos(np.radians(td)), np.sin(np.radians(td))
    return np.array([[c, -s], [s, c]])


def load_roads_utm():
    e911_path = os.path.join(C.REF_DIR, "e911_roads_livermore.geojson")
    if os.path.exists(e911_path):
        tf = Transformer.from_crs("EPSG:4326", "EPSG:26919", always_xy=True)
        from shapely.ops import transform as shp_transform
        d = json.load(open(e911_path))
        geoms = [shp_transform(tf.transform, shape(f["geometry"])) for f in d["features"] if f.get("geometry")]
        return unary_union(geoms)
    if not os.path.exists(C.ROADS_UTM):
        raise FileNotFoundError(f"Missing {C.ROADS_UTM}")
    d = json.load(open(C.ROADS_UTM))
    geoms = [shape(f["geometry"]) for f in d["features"] if f.get("geometry")]
    return unary_union(geoms)


def _draw_geom_lines(geom, topx, img, val=1, thickness=1):
    def draw_one(g):
        gt = g.geom_type
        if gt == "Polygon":
            cv2.polylines(img, [topx(g.exterior.coords)], True, val, thickness)
            for h in g.interiors:
                cv2.polylines(img, [topx(h.coords)], True, val, thickness)
        elif gt == "LineString":
            cv2.polylines(img, [topx(g.coords)], False, val, thickness)
        elif hasattr(g, "geoms"):
            for sub in g.geoms:
                draw_one(sub)
    draw_one(geom)


def build_tiger_ref():
    cou = G.load_cousub_utm()
    water = G.load_water_utm()
    roads = load_roads_utm()
    b = cou.bounds
    gx0, gy0, gx1, gy1 = b[0] - PAD_M, b[1] - PAD_M, b[2] + PAD_M, b[3] + PAD_M
    GW = int((gx1 - gx0) / REF_RES) + 1
    GH = int((gy1 - gy0) / REF_RES) + 1

    def topx(coords):
        a = np.asarray(coords, float)
        return np.column_stack([(a[:, 0] - gx0) / REF_RES, (gy1 - a[:, 1]) / REF_RES]).round().astype(np.int32)

    m_roads = np.zeros((GH, GW), np.uint8)
    _draw_geom_lines(roads, topx, m_roads, 1, 2)
    m_water = np.zeros((GH, GW), np.uint8)
    if not water.is_empty:
        _draw_geom_lines(water, topx, m_water, 1, 2)
    m_bdy = np.zeros((GH, GW), np.uint8)
    _draw_geom_lines(cou, topx, m_bdy, 1, 2)
    m_all = ((m_roads > 0) | (m_water > 0) | (m_bdy > 0)).astype(np.uint8)
    dt_all = np.clip(cv2.distanceTransform(1 - m_all, cv2.DIST_L2, 5) * REF_RES, 0, DT_CLIP).astype(np.float32)
    # Also separate water/bdy+roads weighted maps: roads/water/bdy are strong anchors
    return {
        "gx0": gx0, "gy0": gy0, "gy1": gy1, "GW": GW, "GH": GH,
        "dt_all": dt_all,
        "m_roads": m_roads, "m_water": m_water, "m_bdy": m_bdy,
        "m_all": m_all,
        "cou": cou, "water": water, "roads": roads,
    }


def extract_sheet_features(sheet: str, is_urban: bool = False, max_pts: int = 3000):
    meta = json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))
    gray = cv2.imread(os.path.join(C.RASTER_DIR, f"{sheet}.png"), cv2.IMREAD_GRAYSCALE)
    fr = meta["frame_px"]
    dpi = meta["dpi"]
    pad = max(3, int(dpi / 100))
    face = gray[fr[1] + pad:fr[3] - pad, fr[0] + pad:fr[2] - pad]
    H, W = face.shape
    thr = 175 if meta.get("flattened") else 135
    ink = (face < thr).astype(np.uint8)
    nC, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    Lmin = int(dpi * (0.45 if is_urban else 0.55))
    Amin = int(dpi * (0.6 if is_urban else 0.8))
    lut = np.zeros(nC, dtype=np.uint8)
    for i in range(1, nC):
        if max(st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]) >= Lmin or st[i, cv2.CC_STAT_AREA] >= Amin:
            lut[i] = 1
    keep = lut[lab]
    ys, xs = np.where(keep > 0)
    if len(xs) == 0:
        return np.zeros((0, 2)), meta, (W, H)
    cell = max(4, int(dpi / (25 if is_urban else 45)))
    step_pts = np.column_stack([xs, ys])
    q = step_pts // cell
    _, uidx = np.unique(q[:, 0] * 100000 + q[:, 1], return_index=True)
    pts = step_pts[uidx].astype(float)
    if len(pts) > max_pts:
        rng = np.random.RandomState(0)
        pts = pts[rng.choice(len(pts), max_pts, replace=False)]
    return pts, meta, (W, H)


def sheet_ftpx(sheet: str, meta: dict) -> float:
    ppi = (meta["ppi_x"] + meta["ppi_y"]) / 2.0
    return meta["scale_ft_per_in"] / ppi


def _score_vec(loc_m, cx_arr, cy_arr, th_deg, score_map, ref):
    """Vectorized score evaluation across flat grid of candidate (cx, cy)."""
    c, s = np.cos(np.radians(th_deg)), np.sin(np.radians(th_deg))
    rx = c * loc_m[:, 0] - s * loc_m[:, 1]
    ry = s * loc_m[:, 0] + c * loc_m[:, 1]
    # Base px offsets from center
    bx = (rx / REF_RES).astype(np.int32)
    by = (-ry / REF_RES).astype(np.int32)
    GW, GH = ref["GW"], ref["GH"]
    best = (-1.0, float(cx_arr[0]), float(cy_arr[0]))
    for cx in cx_arr:
        ix0 = int(round((cx - ref["gx0"]) / REF_RES))
        ix = bx + ix0
        okx = (ix >= 0) & (ix < GW)
        if okx.sum() < 40:
            continue
        ix_ok = ix[okx]
        by_ok = by[okx]
        for cy in cy_arr:
            iy0 = int(round((ref["gy1"] - cy) / REF_RES))
            iy = by_ok + iy0
            oky = (iy >= 0) & (iy < GH)
            if oky.sum() < 40:
                continue
            sc = float(score_map[iy[oky], ix_ok[oky]].sum())
            if sc > best[0]:
                best = (sc, float(cx), float(cy))
    return best[0] / max(len(loc_m), 1), best[1], best[2]


def _score_template(loc_m, prior_xy, th_deg, score_map, ref, win_m):
    """Exact global translation search via cv2.matchTemplate (FFT/SIMD) within win_m!"""
    c, s = np.cos(np.radians(th_deg)), np.sin(np.radians(th_deg))
    rx = (c * loc_m[:, 0] - s * loc_m[:, 1]) / REF_RES
    ry = -(s * loc_m[:, 0] + c * loc_m[:, 1]) / REF_RES
    minx, maxx = int(np.floor(rx.min())), int(np.ceil(rx.max()))
    miny, maxy = int(np.floor(ry.min())), int(np.ceil(ry.max()))
    tw = maxx - minx + 3
    th = maxy - miny + 3
    tmpl = np.zeros((th, tw), np.float32)
    ix = (np.round(rx) - minx + 1).astype(np.int32)
    iy = (np.round(ry) - miny + 1).astype(np.int32)
    tmpl[iy, ix] = 1.0
    # Crop search ROI in score_map around prior_xy ± win_m + template half-extents
    pcx = (prior_xy[0] - ref["gx0"]) / REF_RES
    pcy = (ref["gy1"] - prior_xy[1]) / REF_RES
    wr = int(np.ceil(win_m / REF_RES))
    rx0 = int(round(pcx)) - wr + minx - 1
    ry0 = int(round(pcy)) - wr + miny - 1
    rx1 = int(round(pcx)) + wr + maxx + 2
    ry1 = int(round(pcy)) + wr + maxy + 2
    GH, GW = score_map.shape
    cx0, cy0 = max(0, rx0), max(0, ry0)
    cx1, cy1 = min(GW, rx1), min(GH, ry1)
    if cx1 - cx0 <= tw or cy1 - cy0 <= th:
        return -1.0, prior_xy[0], prior_xy[1]
    roi = score_map[cy0:cy1, cx0:cx1]
    res = cv2.matchTemplate(roi, tmpl, cv2.TM_CCORR)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    # Convert peak top-left (max_loc[0], max_loc[1]) back to sheet center UTM
    best_px_x = cx0 + max_loc[0] - minx + 1
    best_px_y = cy0 + max_loc[1] - miny + 1
    best_cx = ref["gx0"] + best_px_x * REF_RES
    best_cy = ref["gy1"] - best_px_y * REF_RES
    return float(max_val) / max(float(tmpl.sum()), 1.0), float(best_cx), float(best_cy)


def build_rural_line_grid(placement: dict, ref: dict):
    GH, GW = ref["GH"], ref["GW"]
    M = ref["m_all"].copy()
    for s in C.RURAL_SHEETS:
        pl = placement["sheets"][s]
        pts, meta, (W, H) = extract_sheet_features(s, is_urban=False, max_pts=4000)
        if len(pts) == 0:
            continue
        ftpx = pl["ft_per_px"]
        anchor = np.array(pl["anchor_m"])
        pm = np.column_stack([pts[:, 0] * ftpx * C.M_PER_FT, (H - pts[:, 1]) * ftpx * C.M_PER_FT]) - anchor
        U = (rot(pl["theta_deg"]) @ pm.T).T + np.array(pl["center_utm"])
        ix = ((U[:, 0] - ref["gx0"]) / REF_RES).astype(np.int32)
        iy = ((ref["gy1"] - U[:, 1]) / REF_RES).astype(np.int32)
        ok = (ix >= 0) & (ix < GW) & (iy >= 0) & (iy < GH)
        M[iy[ok], ix[ok]] = 1
    return np.clip(cv2.distanceTransform(1 - M, cv2.DIST_L2, 5) * REF_RES, 0, DT_CLIP).astype(np.float32)


def place_sheet(sheet: str, prior_xy: tuple[float, float], smap_coarse, smap_fine, ref,
                th_grid, win_m: float, is_urban: bool = False):
    pts, meta, (W, H) = extract_sheet_features(sheet, is_urban=is_urban, max_pts=3000)
    ftpx = sheet_ftpx(sheet, meta)
    pp = os.path.join(C.WORK_DIR, f"{sheet}.polys.json")
    if os.path.exists(pp):
        m_poly = json.load(open(pp))
        anchor = G.parcel_anchor_m(m_poly)
    else:
        anchor = np.array([W * ftpx * C.M_PER_FT / 2.0, H * ftpx * C.M_PER_FT / 2.0])
    if len(pts) < 30:
        return {
            "center_utm": [round(float(prior_xy[0]), 1), round(float(prior_xy[1]), 1)],
            "theta_deg": 12.0, "ft_per_px": ftpx,
            "anchor_m": [round(float(anchor[0]), 2), round(float(anchor[1]), 2)],
            "kind": "urban" if is_urban else "rural", "score": 0.0, "fallback": True,
        }
    loc = np.column_stack([pts[:, 0] * ftpx * C.M_PER_FT, (H - pts[:, 1]) * ftpx * C.M_PER_FT]) - anchor
    # Coarse exact matchTemplate over every angle in th_grid!
    best = None
    for th in th_grid:
        sc, cx, cy = _score_template(loc, prior_xy, th, smap_coarse, ref, win_m)
        if best is None or sc > best[0]:
            best = (sc, cx, cy, float(th))
    # Fine matchTemplate over ±3 deg at 0.5 deg step with tighter Gaussian kernel and smaller window
    _, bx, by, bth = best
    fine_best = None
    for th in np.arange(bth - 3.0, bth + 3.01, 0.5):
        sc, cx, cy = _score_template(loc, (bx, by), th, smap_fine, ref, 120.0)
        if fine_best is None or sc > fine_best[0]:
            fine_best = (sc, cx, cy, float(th))
    return {
        "center_utm": [round(fine_best[1], 1), round(fine_best[2], 1)],
        "theta_deg": round(fine_best[3], 2),
        "ft_per_px": ftpx,
        "anchor_m": [round(float(anchor[0]), 2), round(float(anchor[1]), 2)],
        "kind": "urban" if is_urban else "rural",
        "score": round(fine_best[0], 4),
    }


def render_qa(placement: dict, ref: dict, sheets: list[str], out_path: str, zoom_box=None):
    GH, GW = ref["GH"], ref["GW"]
    vis = np.full((GH, GW, 3), 255, np.uint8)
    palette = [
        (180, 60, 60), (60, 140, 60), (60, 60, 180), (160, 110, 20),
        (140, 40, 140), (30, 140, 140), (180, 90, 40), (90, 90, 160),
    ]
    for idx, s in enumerate(sheets):
        pl = placement["sheets"].get(s)
        if not pl:
            continue
        pts, meta, (W, H) = extract_sheet_features(s, is_urban=s.startswith("U"), max_pts=4000)
        if len(pts) == 0:
            continue
        ftpx = pl["ft_per_px"]
        anchor = np.array(pl["anchor_m"])
        pm = np.column_stack([pts[:, 0] * ftpx * C.M_PER_FT, (H - pts[:, 1]) * ftpx * C.M_PER_FT]) - anchor
        U = (rot(pl["theta_deg"]) @ pm.T).T + np.array(pl["center_utm"])
        ix = ((U[:, 0] - ref["gx0"]) / REF_RES).astype(np.int32)
        iy = ((ref["gy1"] - U[:, 1]) / REF_RES).astype(np.int32)
        ok = (ix >= 0) & (ix < GW) & (iy >= 0) & (iy < GH)
        col = palette[idx % len(palette)]
        vis[iy[ok], ix[ok]] = col
        cx = int((pl["center_utm"][0] - ref["gx0"]) / REF_RES)
        cy = int((ref["gy1"] - pl["center_utm"][1]) / REF_RES)
        if 0 <= cx < GW and 0 <= cy < GH:
            cv2.putText(vis, s, (cx - 18, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3)
            cv2.putText(vis, s, (cx - 18, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    vis[ref["m_water"] > 0] = (255, 130, 0)
    vis[ref["m_roads"] > 0] = (0, 200, 200)
    vis[ref["m_bdy"] > 0] = (0, 0, 255)
    if zoom_box is not None:
        ux0, uy0, ux1, uy1 = zoom_box
        x0 = max(0, int((ux0 - ref["gx0"]) / REF_RES))
        x1 = min(GW, int((ux1 - ref["gx0"]) / REF_RES))
        y0 = max(0, int((ref["gy1"] - uy1) / REF_RES))
        y1 = min(GH, int((ref["gy1"] - uy0) / REF_RES))
        vis = vis[y0:y1, x0:x1]
    max_dim = 1800
    h, w = vis.shape[:2]
    if max(h, w) > max_dim:
        sc = max_dim / max(h, w)
        vis = cv2.resize(vis, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(out_path, vis)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    print("Building 6 m/px TIGER roads+water+boundary reference...", flush=True)
    ref = build_tiger_ref()
    dt = ref["dt_all"]
    pfile = os.path.join(C.GEOREF_DIR, "placement.json")

    if mode in ("all", "rural"):
        # Emphasize exact roads/water/boundary hits
        smap_c = np.exp(-0.5 * (dt / 45.0) ** 2).astype(np.float32)
        smap_f = np.exp(-0.5 * (dt / 18.0) ** 2).astype(np.float32)
        placement = {"frame": "UTM EPSG:26919", "method": "tiger_template_kernel", "sheets": {}}
        print("Placing 14 rural sheets via matchTemplate (theta -8..+24 deg)...", flush=True)
        thetas = []
        for s in C.RURAL_SHEETS:
            prior = IL.RURAL_PRIOR_UTM[s]
            pl = place_sheet(s, prior, smap_c, smap_f, ref, np.arange(-8.0, 24.1, 2.0), win_m=900.0, is_urban=False)
            placement["sheets"][s] = pl
            thetas.append(pl["theta_deg"])
            dx = pl["center_utm"][0] - prior[0]
            dy = pl["center_utm"][1] - prior[1]
            print(f"  {s}: score={pl['score']:.3f} theta={pl['theta_deg']:6.2f} d=({dx:+6.0f},{dy:+6.0f}) center={pl['center_utm']}", flush=True)
        placement["theta_deg"] = round(float(np.median(thetas)), 2)
        print(f"Median rural theta: {placement['theta_deg']:.2f} deg", flush=True)
        json.dump(placement, open(pfile, "w"), indent=1)
        render_qa(placement, ref, C.RURAL_SHEETS, os.path.join(C.QA_DIR, "tiger_fit_rural.png"))
        print("Wrote qa/livermore/tiger_fit_rural.png", flush=True)
    else:
        placement = json.load(open(pfile))

    if mode in ("all", "urban"):
        print("Building combined TIGER + placed-rural reference for urban sheets...", flush=True)
        dt_comb = build_rural_line_grid(placement, ref)
        dt_u = np.minimum(dt, dt_comb + 6.0)
        smap_uc = np.exp(-0.5 * (dt_u / 30.0) ** 2).astype(np.float32)
        smap_uf = np.exp(-0.5 * (dt_u / 14.0) ** 2).astype(np.float32)
        # Full rotation sweep [-45, +45] deg because urban village blow-ups vary wildly (e.g. U08 ~ -30 deg!)
        print("Placing 28 urban sheets via matchTemplate (theta -45..+45 deg)...", flush=True)
        for s in C.URBAN_SHEETS:
            prior = IL.URBAN_PRIOR_UTM[s]
            pl = place_sheet(s, prior, smap_uc, smap_uf, ref, np.arange(-45.0, 45.1, 3.0), win_m=380.0, is_urban=True)
            placement["sheets"][s] = pl
            dx = pl["center_utm"][0] - prior[0]
            dy = pl["center_utm"][1] - prior[1]
            print(f"  {s}: score={pl['score']:.3f} theta={pl['theta_deg']:6.2f} d=({dx:+6.0f},{dy:+6.0f}) center={pl['center_utm']}", flush=True)
        json.dump(placement, open(pfile, "w"), indent=1)
        render_qa(placement, ref, C.URBAN_SHEETS, os.path.join(C.QA_DIR, "tiger_fit_urban.png"))
        for cname, zbox in [
            ("south", (399600, 4912600, 401200, 4915600)),
            ("brettuns", (399400, 4914900, 401600, 4917200)),
            ("round_long", (401800, 4918600, 405000, 4922700)),
            ("ne", (404100, 4923200, 406000, 4925600)),
        ]:
            render_qa(placement, ref, C.URBAN_SHEETS, os.path.join(C.QA_DIR, f"tiger_fit_urban_{cname}.png"), zoom_box=zbox)
        print("Wrote qa/livermore/tiger_fit_urban*.png and updated placement.json", flush=True)


if __name__ == "__main__":
    main()
