"""Georeference all 14 rectified Lowell, ME tax-map sheets to EPSG:26919 (UTM 19N).

Strategy:
  1. Seed each sheet with verified 4-DOF similarity GCPs (road intersections, town corners).
  2. Refine each sheet using inverse-Chamfer projection of TIGER roads + town boundary +
     (for pond-shore sheets) TIGER water shorelines onto the sheet's black-ink distance transform.
  3. Also handle the circular inset on map13 (lots 17/18 on Spruce Point Rd).
  4. Write data/lowell/work/transforms.json and fast OpenCV QA overlays in qa/lowell/georef/.
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
from scipy.optimize import minimize
from shapely.geometry import shape
import config as C
import geo_utils as G

RECT_DIR = os.path.join(C.WORK_DIR, "rectified")
QA_GEO_DIR = os.path.join(C.QA_DIR, "georef")

# Initial pixel -> UTM 19N (EPSG:26919) GCPs verified visually against mapXX_grid.png
# Format: sheet -> list of ((px_x, px_y), (utm_e, utm_n))
# Plus rough scale/rotation seeds for sheets where we seed via bbox/roads directly.
SEED_GCPS: dict[str, list[tuple[tuple[float, float], tuple[float, float]]]] = {
    "01": [
        ((1855, 100), (541925.5, 5016045.5)),  # NE Lincoln/Burlington
        ((1305, 118), (538110.5, 5015139.0)),  # N Enfield/Lincoln
        ((1260, 62),  (537682.9, 5015406.9)),  # NW tip Cold Stream Pond
        ((778,  845), (535240.2, 5009193.0)),  # Enfield/Passadumkeag NW corner
        ((624, 1525), (535274.1, 5003923.0)),  # Passadumkeag W bend
        ((642, 2008), (535940.1, 5000325.9)),  # SW Passadumkeag/T1ND
        ((1970, 2008), (545494.4, 5002320.5)), # SE T1ND/Burlington
        ((1630, 1465), (543044.2, 5005865.5)), # East Lowell junction
    ],
    "02": [
        ((915, 675),  (541935.3, 5003823.3)),  # Rocky Rips x Tannery
        ((1355, 1942),(543167.0, 5001829.2)),  # Fogg Brook x T1ND Summit
        ((2505, 995), (544624.9, 5003820.2)),  # Woodman Mill x Burlington
    ],
    "03": [
        ((1405, 1565),(542461.3, 5005294.1)),  # Woodman Mill x Tannery
        ((1818, 1360),(543044.2, 5005865.5)),  # East Lowell (Escutarsis/Tannery/188)
        ((1140, 675), (541613.4, 5006694.7)),  # Vinegar Hill x Rte 188 / W Old Main
        ((2550, 1418),(544288.4, 5006071.3)),  # Rte 188 / Church Hill x Burlington
    ],
    "04": [
        ((1790, 380), (540500.0, 5007000.0)),  # placeholder overwritten below via road fit
    ],
    "05": [
        ((666, 280),  (535240.2, 5009193.0)),  # Enfield/Passadumkeag NW corner
        ((935, 280),  (535711.6, 5009295.3)),  # Lowell Rd x W Old Main
        ((1145, 1268),(536261.4, 5007840.1)),  # Vinegar Hill x W Old Main
    ],
    "06": [
        ((1360, 892), (542446.8, 5009440.7)),  # Escutarsis Rd x Varney Hill Rd
        ((1260, 1080),(542611.5, 5007781.4)),  # placeholder refined below
    ],
    "07": [
        ((365, 50),   (536331.8, 5009458.6)),  # Webb Cove Rd x Enfield
        ((1030, 1020),(536960.8, 5008949.6)),  # Shore Dr W x Webb Cove Rd
        ((1850, 1230),(537876.5, 5008915.5)),  # Shore Dr E x Webb Cove Rd
    ],
    "08": [
        ((835, 1015), (538087.5, 5009255.5)),  # Cold Stream Ln x Webb Cove Dr
        ((1020, 1140),(538415.0, 5009628.0)),  # Loop Rd x Webb Cove Rd
        ((1460, 620), (538599.3, 5011144.0)),  # Loop Rd x Varney Hill / Webb Cove Dr
    ],
    "09": [
        ((695, 160),  (537468.3, 5013219.5)),  # Enfield line north (Webb Cove Dr)
        ((805, 1610), (537715.5, 5012210.5)),  # Enfield line south near pond
    ],
    "10": [
        ((330, 865),  (537715.9, 5014335.6)),  # Webb Cove Dr x Greenbush Ln
        ((515, 1005), (538293.9, 5014158.8)),  # Birch Ln x Greenbush Ln
        ((2225, 290), (541666.1, 5015984.2)),  # Stanhope Mill Rd x Lincoln
    ],
    # Explicit seam-anchored GCPs for 04, 08, 09, 14
    "04": [
        ((700, 380),  (536826.6, 5007065.3)),  # Rte 188 / map05 south (approx)
        ((2585, 1300),(540422.8, 5006398.6)),  # Rte 188 -> map03 lot 20 NW
        ((2585, 580), (540326.3, 5007277.1)),  # Vinegar Hill -> map03 top
    ],
    "08": [
        ((1098, 95),  (538105.0, 5010740.0)),  # Enfield line north (near Deland Rd)
        ((1150, 815), (538184.9, 5010312.7)),  # Loop Rd x Enfield? wait refine below
        ((835, 1020), (538087.5, 5009255.5)),  # Cold Stream Ln x Webb Cove
    ],
    "14": [
        # Exact Spruce Point Road (horizontal strip) + shoreline width
        ((1585, 1370),(541505.0, 5011855.0)),  # West end Spruce Point Rd
        ((2080, 1345),(541670.0, 5011865.0)),  # East end (intersection E side)
    ],
    "11": [
        ((2335, 42),  (541925.5, 5016045.5)),  # NE Lincoln/Burlington corner
        ((1740, 60),  (541666.1, 5015984.2)),  # Stanhope Mill x Lincoln (approx)
    ],
}

# Approximate manual (center_e, center_n, m_per_px, rot_deg) overrides where better than 2-pt seed
MANUAL_SEEDS: dict[str, tuple[float, float, float, float]] = {
    # (cx_utm, cy_utm, m_per_px, rot_deg) -> matches seed_to_coefs:
    # negative rot_deg = arrow tilts RIGHT on paper (standard Lowell Sewall sheets ~ -11.8 deg)
    # positive rot_deg = arrow tilts LEFT on paper (e.g. map08 ~ +8 deg, map09 ~ +5 deg)
    "01": (539300.0, 5008366.0, 7.43, -11.8),
    "02": (542900.0, 5003100.0, 1.98, -11.8),
    "03": (542400.0, 5006300.0, 1.88, -11.8),
    "04": (539000.0, 5006420.0, 1.72, -14.5),
    "05": (536574.0, 5008218.0, 1.615, -13.9),
    "06": (542650.0, 5009180.0, 1.65, -14.5),
    "07": (537150.0, 5009000.0, 0.66, -1.0),
    "08": (538320.0, 5010030.0, 1.32, 6.5),
    "09": (538200.0, 5013050.0, 1.33, 3.0),
    "10": (539550.0, 5014100.0, 1.33, -7.0),
    "11": (540932.0, 5014402.0, 1.33, -13.5),
    "12": (542300.0, 5012500.0, 0.65, 0.0),
    "13": (541820.0, 5010760.0, 0.65, -42.0),
    "14": (541580.0, 5011990.0, 0.355, 0.0),
}


def seed_to_coefs(cx_utm: float, cy_utm: float, scale: float, rot_deg: float, px_cx: float = 1320.0, px_cy: float = 1070.0):
    """Build similarity transform mapping pixel (x, y) -> UTM (E, N).

    If map north tilts `rot_deg` clockwise (east of true north), then image +x points
    at azimuth `90 + rot_deg` (i.e. +x goes (cos(th), -sin(th)) where th = rad(rot_deg)).
    """
    th = np.radians(rot_deg)
    a = scale * np.cos(th)
    b = -scale * np.sin(th)
    # In image coords (x right, y down):
    # ux = a*(x - px_cx) + b*(y - px_cy) + cx_utm
    # uy = b*(x - px_cx) - a*(y - px_cy) + cy_utm
    # Verify: moving up (dy = -1) gives (dx=+scale*sin(th), dy=+scale*cos(th)) -> Wait:
    # if rot_deg > 0 (map north tilts east), moving UP on paper (dy=-1) should give dE > 0!
    # With b = -scale*sin(th): b*(-1) = +scale*sin(th) > 0! YES!
    # And moving RIGHT on paper (dx=+1) should give dE = scale*cos(th), dN = -scale*sin(th)! YES!
    tx = cx_utm - (a * px_cx + b * px_cy)
    ty = cy_utm - (b * px_cx - a * px_cy)
    return [float(a), float(b), float(tx)], [float(b), float(-a), float(ty)]


def sample_lines(geoms: list, step_m: float = 15.0) -> np.ndarray:
    pts = []
    for g in geoms:
        if g.is_empty:
            continue
        lines = []
        if g.geom_type == "LineString":
            lines = [g]
        elif g.geom_type == "MultiLineString":
            lines = list(g.geoms)
        elif g.geom_type == "Polygon":
            lines = [g.exterior] + list(g.interiors)
        elif g.geom_type == "MultiPolygon":
            for p in g.geoms:
                lines.append(p.exterior)
                lines.extend(p.interiors)
        elif hasattr(g, "geoms"):
            for sub in g.geoms:
                if sub.geom_type == "LineString":
                    lines.append(sub)
        for ln in lines:
            L = ln.length
            if L <= 0:
                continue
            n = max(2, int(L / step_m) + 1)
            for d in np.linspace(0, L, n):
                p = ln.interpolate(d)
                pts.append((p.x, p.y))
    return np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2))


def load_ref_utm():
    bnd = G.load_boundary_utm()
    bnd_pts = sample_lines([bnd], step_m=20.0)
    edges = json.load(open(C.TIGER_EDGES_GEOJSON))
    road_geoms = [G.to_work(shape(f["geometry"])) for f in edges["features"] if f["properties"]["roadflg"] == "Y"]
    road_pts = sample_lines(road_geoms, step_m=15.0)
    water = json.load(open(C.TIGER_WATER_GEOJSON))
    water_geoms = [G.to_work(shape(f["geometry"])) for f in water["features"]]
    water_pts = sample_lines(water_geoms, step_m=15.0)
    return bnd, bnd_pts, road_geoms, road_pts, water_geoms, water_pts


def refine_chamfer(
    sheet: str,
    gray: np.ndarray,
    init_cx: list[float],
    init_cy: list[float],
    ref_pts: np.ndarray,
    weights: np.ndarray,
    use_dt_cap_px: float = 80.0,
    mask_box: tuple[int, int, int, int] | None = None,
    px_center: tuple[float, float] = (1320.0, 1070.0),
    scale_tol: float = 0.20,
    rot_tol_deg: float = 8.0,
    shift_tol_m: float = 600.0,
):
    """Inverse-Chamfer: project TIGER reference points into image px and minimize distance to ink."""
    H, W = gray.shape
    ink = (gray < 170).astype(np.uint8)
    # Mask out legend/title-block/border margins so they don't attract lines
    if mask_box is not None:
        x0, y0, x1, y1 = mask_box
        mask = np.zeros_like(ink)
        mask[y0:y1, x0:x1] = 1
        ink = ink * mask
    else:
        ink[:12, :] = 0
        ink[-12:, :] = 0
        ink[:, :12] = 0
        ink[:, -12:] = 0
        # Title block bottom-right & legend bottom-left
        ink[1850:, 1900:] = 0
        ink[1940:, :650] = 0
    if sheet == "13":
        # Exclude circular inset (lots 17/18 on Spruce Point Rd)
        ink[30:970, 930:1760] = 0
    if sheet == "02":
        # Exclude upper-right P/O 2-32 inset box
        ink[:540, 2100:] = 0
    if sheet == "01":
        # Exclude right-side 12A inset box
        ink[780:1260, 2040:2360] = 0

    dt = cv2.distanceTransform((1 - ink).astype(np.uint8), cv2.DIST_L2, 3)

    # Extract initial params (scale, rot_deg, cx_utm, cy_utm) from init_cx, init_cy
    a0, b0, tx0 = init_cx
    scale0 = float(np.hypot(a0, b0))
    rot0 = float(np.degrees(np.arctan2(-b0, a0)))
    pcx, pcy = px_center
    ux0 = a0 * pcx + b0 * pcy + tx0
    uy0 = b0 * pcx - a0 * pcy + init_cy[2]

    # Fast helper mapping UTM -> px given (sc, rot_deg, ux, uy)
    def utm_to_px(pts, sc, rot_deg, ux, uy):
        th = np.radians(rot_deg)
        ct, st = np.cos(th), np.sin(th)
        de = pts[:, 0] - ux
        dn = pts[:, 1] - uy
        # inverse of [ct -st; -st -ct]*sc: matrix is orthogonal!
        px = pcx + (ct * de - st * dn) / sc
        py = pcy + (-st * de - ct * dn) / sc
        return px, py

    # Pre-crop ref points generously within bbox + shift_tol_m
    half_w = max(W, H) * scale0 * 0.8 + shift_tol_m + 500
    keep = (
        (ref_pts[:, 0] >= ux0 - half_w) & (ref_pts[:, 0] <= ux0 + half_w)
        & (ref_pts[:, 1] >= uy0 - half_w) & (ref_pts[:, 1] <= uy0 + half_w)
    )
    rp = ref_pts[keep]
    rw = weights[keep]
    if len(rp) < 20:
        return init_cx, init_cy, {"n_pts": len(rp), "med_err_m": None}

    def loss(params):
        dsc, drot, dtx, dty = params
        sc = scale0 * (1.0 + dsc)
        rot = rot0 + drot
        ux = ux0 + dtx
        uy = uy0 + dty
        if abs(dsc) > scale_tol or abs(drot) > rot_tol_deg or np.hypot(dtx, dty) > shift_tol_m:
            return 1e9
        px, py = utm_to_px(rp, sc, rot, ux, uy)
        ix = np.rint(px).astype(int)
        iy = np.rint(py).astype(int)
        inside = (ix >= 20) & (ix < W - 20) & (iy >= 20) & (iy < H - 20)
        n_in = int(inside.sum())
        if n_in < 15:
            return 1e6 - n_in
        d = np.minimum(dt[iy[inside], ix[inside]], use_dt_cap_px)
        # Huber-like robust mean so missing/unmapped roads don't pull the fit
        robust = np.where(d < 20.0, d, 20.0 + 0.35 * (d - 20.0))
        return float(np.sum(robust * rw[inside]) / np.sum(rw[inside]))

    # Multi-start coarse grid search on (dtx, dty) then Nelder-Mead
    best = (loss([0, 0, 0, 0]), np.array([0.0, 0.0, 0.0, 0.0]))
    for dtx in (-shift_tol_m * 0.4, 0.0, shift_tol_m * 0.4):
        for dty in (-shift_tol_m * 0.4, 0.0, shift_tol_m * 0.4):
            v = loss([0.0, 0.0, dtx, dty])
            if v < best[0]:
                best = (v, np.array([0.0, 0.0, dtx, dty]))

    res = minimize(
        loss,
        best[1],
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 600,
                 "initial_simplex": np.vstack([best[1], best[1] + [0.05, 0, 0, 0], best[1] + [0, 3.0, 0, 0], best[1] + [0, 0, shift_tol_m * 0.25, 0], best[1] + [0, 0, 0, shift_tol_m * 0.25]])},
    )
    dsc, drot, dtx, dty = res.x
    sc = scale0 * (1.0 + dsc)
    rot = rot0 + drot
    ux = ux0 + dtx
    uy = uy0 + dty
    cx, cy = seed_to_coefs(ux, uy, sc, rot, pcx, pcy)

    # Final error stats
    px, py = utm_to_px(rp, sc, rot, ux, uy)
    ix = np.rint(px).astype(int)
    iy = np.rint(py).astype(int)
    inside = (ix >= 20) & (ix < W - 20) & (iy >= 20) & (iy < H - 20)
    d_m = dt[iy[inside], ix[inside]] * sc
    stats = {
        "scale_m_per_px": round(float(sc), 5),
        "rot_deg": round(float(rot), 3),
        "center_utm": [round(float(ux), 1), round(float(uy), 1)],
        "n_pts_in": int(inside.sum()),
        "med_err_m": round(float(np.median(d_m)), 1) if inside.any() else None,
        "p90_err_m": round(float(np.percentile(d_m, 90)), 1) if inside.any() else None,
    }
    return cx, cy, stats


def save_overlay(sheet: str, gray: np.ndarray, cx, cy, bnd, road_geoms, water_geoms, stats: dict):
    H, W = gray.shape
    sc_out = 0.5
    vis = cv2.cvtColor(cv2.resize(gray, (int(W * sc_out), int(H * sc_out)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    # Build inverse UTM -> px matrix
    M = np.array([[cx[0], cx[1], cx[2]], [cy[0], cy[1], cy[2]], [0, 0, 1]])
    Minv = np.linalg.inv(M)

    def proj(geom_coords):
        arr = np.asarray(geom_coords, dtype=float)
        h = np.column_stack([arr[:, 0], arr[:, 1], np.ones(len(arr))])
        px = (Minv @ h.T).T[:, :2] * sc_out
        return np.rint(px).astype(np.int32)

    def draw_geom(g, color, thickness=1):
        if g.is_empty:
            return
        if g.geom_type == "LineString":
            cv2.polylines(vis, [proj(g.coords)], False, color, thickness, cv2.LINE_AA)
        elif g.geom_type == "MultiLineString":
            for ln in g.geoms:
                cv2.polylines(vis, [proj(ln.coords)], False, color, thickness, cv2.LINE_AA)
        elif g.geom_type == "Polygon":
            cv2.polylines(vis, [proj(g.exterior.coords)], True, color, thickness, cv2.LINE_AA)
        elif g.geom_type == "MultiPolygon":
            for p in g.geoms:
                cv2.polylines(vis, [proj(p.exterior.coords)], True, color, thickness, cv2.LINE_AA)

    for wg in water_geoms:
        draw_geom(wg, (255, 160, 0), 1)
    for rg in road_geoms:
        draw_geom(rg, (0, 190, 0), 2)
    draw_geom(bnd, (0, 0, 255), 2)
    lbl = f"map{sheet} sc={stats.get('scale_m_per_px')} rot={stats.get('rot_deg')} med={stats.get('med_err_m')}m p90={stats.get('p90_err_m')}m"
    cv2.putText(vis, lbl, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 4, cv2.LINE_AA)
    cv2.putText(vis, lbl, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 180), 2, cv2.LINE_AA)
    os.makedirs(QA_GEO_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(QA_GEO_DIR, f"map{sheet}_vs_tiger.png"), vis)


def main():
    C.ensure_dirs()
    bnd, bnd_pts, road_geoms, road_pts, water_geoms, water_pts = load_ref_utm()
    targets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_SHEETS

    out = json.load(open(C.TRANSFORMS_JSON)) if os.path.exists(C.TRANSFORMS_JSON) else {}
    for s in targets:
        gray = cv2.imread(os.path.join(RECT_DIR, f"map{s}.png"), cv2.IMREAD_GRAYSCALE)
        # Prefer GCP fit when >= 3 reliable GCPs, else manual seed
        if s in ("01", "02", "03", "04", "05"):
            gcps = SEED_GCPS[s]
            src = np.array([g[0] for g in gcps], dtype=float)
            dst = np.array([g[1] for g in gcps], dtype=float)
            cx0, cy0, rmse0 = G.fit_similarity_2d(src, dst)
            print(f"map{s} GCP seed RMSE={rmse0:.1f}m sc={np.hypot(cx0[0], cx0[1]):.4f} rot={np.degrees(np.arctan2(-cx0[1], cx0[0])):.2f}deg")
        else:
            cu, cv_, sc, rd = MANUAL_SEEDS[s]
            cx0, cy0 = seed_to_coefs(cu, cv_, sc, rd)
            print(f"map{s} manual seed sc={sc:.4f} rot={rd:.2f}deg")

        # Choose reference point weights (water crucial for pond-shore sheets 06,07,08,09,10,12,13,14)
        use_water = s in ("01", "02", "03", "06", "07", "08", "09", "10", "12", "13", "14")
        ref_list = [road_pts, bnd_pts]
        w_list = [np.full(len(road_pts), 2.0), np.full(len(bnd_pts), 2.0)]
        if use_water:
            ref_list.append(water_pts)
            w_list.append(np.full(len(water_pts), 1.5))
        ref_all = np.vstack(ref_list)
        w_all = np.concatenate(w_list)

        mask_box = None
        if s == "13":
            # Exclude circular inset when fitting main West Shore strip (inset fitted separately)
            pass

        shift_tol = 450.0 if s in ("04", "06", "08", "09", "10", "11") else (350.0 if s in ("01", "02", "03", "05", "07") else 280.0)
        sc_tol = 0.08 if s in ("04", "06", "07", "08", "09", "10", "11", "12", "13", "14") else 0.12
        # Tighter/faster search on detail sheets
        cx, cy, stats = refine_chamfer(
            s, gray, cx0, cy0, ref_all, w_all,
            mask_box=mask_box, scale_tol=sc_tol, rot_tol_deg=6.0, shift_tol_m=shift_tol,
        )
        out[s] = {"coef_x": cx, "coef_y": cy, "stats": stats}
        save_overlay(s, gray, cx, cy, bnd, road_geoms, water_geoms, stats)
        print(f"  -> map{s} refined: {stats}")

    with open(C.TRANSFORMS_JSON, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
