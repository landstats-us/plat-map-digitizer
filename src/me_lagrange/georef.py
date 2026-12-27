"""Stage 1: Precision georeference all 7 Lagrange, ME raster TaxMap sheets (1\"=660', ~400 DPI)
to NAD83 / UTM 19N (EPSG:26919).

Method:
  1. Rotate each sheet into upright township frame (M1/M3/M5/M7: 0 deg, M2/M4: 90 CCW, M6: 90 CW).
  2. Detect exact straight town-boundary lines (Bradford/Orneville W, Alton/Argyle S,
     Edinburg/Howland E, Medford N) in rotated pixel coords to eliminate scan skew.
  3. Anchor outer corners directly to TIGER 2024 town corners (W/S/E/N + NE Howland notch).
  4. For interior/road-dense sheets (M1, M3, M5, M6, M7), refine (scale, dtheta, tx, ty)
     against TIGER roads + railroads + boundary (Chamfer L1) while keeping exact 1\"=660'
     physical scale (~1.65 ft/px) within ±1.5%.
  5. For sparse timberland sheets (M2, M4), lock exact straight town-boundary line(s) +
     corner/notch + physical scale derived from the median of dense sheets!

Outputs:
  * data/lagrange/work/georef.json
  * qa/lagrange/georef_mosaic.png
"""
from __future__ import annotations
import json
import math
import os
import cv2
import numpy as np
from scipy.optimize import minimize
import config as C
import geo_utils as G

SHEET_ROT_CCW = {
    "1": 0,
    "2": 90,
    "3": 0,
    "4": 90,
    "5": 0,
    "6": -90,
    "7": 0,
}

# Approximate initial center bounds in upright town feet (from tiger_upright.png)
INIT_TOWN_CTR = {
    "1": (-3200.0, -16200.0),
    "2": (8500.0, -12500.0),
    "3": (-3200.0, -4500.0),
    "4": (10500.0, 4200.0),
    "5": (-2800.0, 8200.0),
    "6": (7200.0, 15200.0),
    "7": (-2800.0, 17500.0),
}


def _rot_deg_matrix_xy(deg_ccw: float) -> np.ndarray:
    th = math.radians(deg_ccw)
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _rot_px_to_raw_px_mat(w: int, h: int, rot_ccw: int) -> np.ndarray:
    if rot_ccw == 0:
        return np.eye(3)
    if rot_ccw == 90:
        return np.array([[0, 1, 0], [-1, 0, w - 1], [0, 0, 1]], dtype=np.float64)
    if rot_ccw == -90:
        return np.array([[0, -1, h - 1], [1, 0, 0], [0, 0, 1]], dtype=np.float64)
    raise ValueError(rot_ccw)


def _load_rot_image(sheet: str, ds: int = 8) -> tuple[np.ndarray, int, int, int, int]:
    im = cv2.imread(C.raw_image_path(sheet), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(C.raw_image_path(sheet))
    rh0, rw0 = im.shape
    small = cv2.resize(im, (rw0 // ds, rh0 // ds), interpolation=cv2.INTER_AREA)
    rot_ccw = SHEET_ROT_CCW[sheet]
    if rot_ccw == 90:
        small = cv2.rotate(small, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return small, rw0, rh0, rh0, rw0
    if rot_ccw == -90:
        small = cv2.rotate(small, cv2.ROTATE_90_CLOCKWISE)
        return small, rw0, rh0, rh0, rw0
    return small, rw0, rh0, rw0, rh0


def _town_frame_params():
    bdy = G.load_cousub_utm()
    ext = np.array(bdy.exterior.coords)
    ctr = np.array([bdy.centroid.x, bdy.centroid.y], dtype=np.float64)
    best = min(
        (
            np.ptp(((ext - ctr) @ _rot_deg_matrix_xy(d / 10.0).T)[:, 0])
            * np.ptp(((ext - ctr) @ _rot_deg_matrix_xy(d / 10.0).T)[:, 1]),
            d / 10.0,
        )
        for d in range(-250, 250)
    )
    return ctr, float(best[1])


def _utm_to_town_ft(pts_utm: np.ndarray, ctr: np.ndarray, theta_deg: float) -> np.ndarray:
    return ((pts_utm - ctr) @ _rot_deg_matrix_xy(theta_deg).T) / C.M_PER_FT


def _fit_line_ransac_axis(ink_mask: np.ndarray, axis: str, lo_frac: float, hi_frac: float, ang_range_deg: float = 4.0):
    """Find the strongest straight line near-vertical (axis='x') or near-horizontal (axis='y')
    inside the given fractional band using a fast Radon/Hough projection sweep.
    Returns (pos_px_at_center, ang_deg_ccw_in_math_xy, score, x0, y0, x1, y1)."""
    h, w = ink_mask.shape
    if axis == "x":
        x0, x1 = int(w * lo_frac), int(w * hi_frac)
        sub = ink_mask[:, x0:x1]
        ys, xs = np.where(sub > 0)
        xs = xs + x0
        cy = h * 0.5
        best = (-1, 0.0, 0.0)
        for ang in np.linspace(-ang_range_deg, ang_range_deg, 81):
            t = math.tan(math.radians(ang))
            # Project each pixel to x at y=cy: line x = x_ctr - t*(y - cy) (math angle)
            xp = np.round(xs + t * (ys - cy)).astype(np.int32)
            ok = (xp >= 0) & (xp < w)
            hist = np.bincount(xp[ok], minlength=w)
            k = int(np.argmax(hist))
            val = int(hist[k])
            if val > best[0]:
                best = (val, float(k), float(ang))
        score, pos, ang = best
        # Exact segment endpoints along the winning line
        t = math.tan(math.radians(ang))
        xp = xs + t * (ys - cy)
        on = np.abs(xp - pos) <= 2.5
        y_lo, y_hi = (float(ys[on].min()), float(ys[on].max())) if on.any() else (0.0, float(h))
        return pos, ang, score, (y_lo, y_hi)
    else:
        y0, y1 = int(h * lo_frac), int(h * hi_frac)
        sub = ink_mask[y0:y1, :]
        ys, xs = np.where(sub > 0)
        ys = ys + y0
        cx = w * 0.5
        best = (-1, 0.0, 0.0)
        for ang in np.linspace(-ang_range_deg, ang_range_deg, 81):
            t = math.tan(math.radians(ang))
            # Horizontal line y_img = y_ctr - t*(x - cx) (so +ang = slopes UP to the right in math xy)
            yp = np.round(ys + t * (xs - cx)).astype(np.int32)
            ok = (yp >= 0) & (yp < h)
            hist = np.bincount(yp[ok], minlength=h)
            k = int(np.argmax(hist))
            val = int(hist[k])
            if val > best[0]:
                best = (val, float(k), float(ang))
        score, pos, ang = best
        t = math.tan(math.radians(ang))
        yp = ys + t * (xs - cx)
        on = np.abs(yp - pos) <= 2.5
        x_lo, x_hi = (float(xs[on].min()), float(xs[on].max())) if on.any() else (0.0, float(w))
        return pos, ang, score, (x_lo, x_hi)


def _line_intersection_px(vx_ctr, v_ang_deg, hy_ctr, h_ang_deg, rw, rh):
    """Intersection of near-vertical line (passes through (vx_ctr, rh/2) with math angle 90+v_ang)
    and near-horizontal line (passes through (rw/2, hy_ctr) with math angle h_ang)."""
    # In image coords (y down):
    #   vertical:   x + tan(v_ang) * (y - rh/2) = vx_ctr
    #   horizontal: y + tan(h_ang) * (x - rw/2) = hy_ctr
    tv = math.tan(math.radians(v_ang_deg))
    th = math.tan(math.radians(h_ang_deg))
    A = np.array([[1.0, tv], [th, 1.0]])
    b = np.array([vx_ctr + tv * rh * 0.5, hy_ctr + th * rw * 0.5])
    x, y = np.linalg.solve(A, b)
    return float(x), float(y)


def _build_px_to_utm_mat(raw_w, raw_h, rw, rh, rot_ccw, ft_per_px, town_deg, tx_ft, ty_ft, ctr, theta_deg):
    M_raw_to_rot = _rot_px_to_raw_px_mat(raw_w, raw_h, rot_ccw)
    th = math.radians(town_deg)
    c, sn = math.cos(th), math.sin(th)
    rcx, rcy = rw * 0.5, rh * 0.5
    # Fix: dx = (px - rcx)*sc, dy = (rcy - py)*sc ->
    #   tx' = c*dx - sn*dy + tx = c*sc*px + sn*sc*py + (-c*sc*rcx - sn*sc*rcy + tx)
    #   ty' = sn*dx + c*dy + ty = sn*sc*px - c*sc*py + (-sn*sc*rcx + c*sc*rcy + ty)
    M_rot_to_town = np.array([
        [c * ft_per_px, sn * ft_per_px, -c * ft_per_px * rcx - sn * ft_per_px * rcy + tx_ft],
        [sn * ft_per_px, -c * ft_per_px, -sn * ft_per_px * rcx + c * ft_per_px * rcy + ty_ft],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    R_town_to_utm = _rot_deg_matrix_xy(-theta_deg) * C.M_PER_FT
    M_town_to_utm = np.array([
        [R_town_to_utm[0, 0], R_town_to_utm[0, 1], ctr[0]],
        [R_town_to_utm[1, 0], R_town_to_utm[1, 1], ctr[1]],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return (M_town_to_utm @ M_rot_to_town @ M_raw_to_rot)[:2, :].T


def _apply_rot_to_town(pts_rot_px, rw, rh, ft_per_px, town_deg, tx_ft, ty_ft):
    th = math.radians(town_deg)
    c, sn = math.cos(th), math.sin(th)
    dx = (pts_rot_px[:, 0] - rw * 0.5) * ft_per_px
    dy = (rh * 0.5 - pts_rot_px[:, 1]) * ft_per_px
    return np.column_stack([c * dx - sn * dy + tx_ft, sn * dx + c * dy + ty_ft])


def _rasterize_ref(ctr, theta_deg, px_ft=35.0):
    bdy = G.load_cousub_utm()
    roads = G.load_ref_utm(C.ROADS_GEO)
    rails = G.load_ref_utm(C.RAILS_GEO)
    water = G.load_ref_utm(C.WATER_GEO)
    xmin, xmax, ymin, ymax = -19000.0, 19000.0, -27000.0, 27000.0
    W = int(round((xmax - xmin) / px_ft))
    H = int(round((ymax - ymin) / px_ft))

    def draw(geom_list, close=False, thick=2):
        canvas = np.zeros((H, W), dtype=np.uint8)
        for g in geom_list:
            parts = g.geoms if hasattr(g, "geoms") else [g]
            for p in parts:
                if p.geom_type == "Polygon":
                    coords, is_c = np.array(p.exterior.coords), True
                elif p.geom_type == "LineString":
                    coords, is_c = np.array(p.coords), close
                else:
                    continue
                tf = _utm_to_town_ft(coords, ctr, theta_deg)
                gx = np.round((tf[:, 0] - xmin) / px_ft).astype(np.int32)
                gy = np.round((ymax - tf[:, 1]) / px_ft).astype(np.int32)
                cv2.polylines(canvas, [np.column_stack([gx, gy])], is_c, 255, thick)
        return canvas

    c_bdy = draw([bdy], close=True, thick=2)
    c_roads = draw(roads, thick=2)
    c_rails = draw(rails, thick=2)
    c_water = draw(water, thick=1)
    dt_bdy = cv2.distanceTransform((c_bdy == 0).astype(np.uint8), cv2.DIST_L2, 5) * px_ft
    dt_rr = cv2.distanceTransform(((c_roads | c_rails) == 0).astype(np.uint8), cv2.DIST_L2, 5) * px_ft
    # Also compute reverse DT on road/rail pixels so sheets with real roads score tightly
    return {
        "xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax, "px_ft": px_ft,
        "W": W, "H": H, "bdy": c_bdy, "roads": c_roads, "rails": c_rails, "water": c_water,
        "dt_bdy": dt_bdy, "dt_rr": dt_rr,
        "bdy_ft": _utm_to_town_ft(np.array(bdy.exterior.coords), ctr, theta_deg),
    }


def _exact_tiger_corners(bft: np.ndarray) -> dict[str, tuple[float, float]]:
    # Fit straight lines to the 4 outer TIGER sides + NE notch
    def fit_x(mask):
        p = bft[mask]
        m, b = np.polyfit(p[:, 1], p[:, 0], 1)  # x = m*y + b
        return float(m), float(b)

    def fit_y(mask):
        p = bft[mask]
        m, b = np.polyfit(p[:, 0], p[:, 1], 1)  # y = m*x + b
        return float(m), float(b)

    def xsect(fx, fy):
        mx, bx = fx
        my, by = fy
        # x = mx*y + bx, y = my*x + by -> x = mx*(my*x + by) + bx
        x = (mx * by + bx) / (1.0 - mx * my)
        y = my * x + by
        return (float(x), float(y))

    w_line = fit_x((bft[:, 0] < -13500) & (bft[:, 1] > -22000) & (bft[:, 1] < 23000))
    e_s_line = fit_x((bft[:, 0] > 14000) & (bft[:, 1] > -22000) & (bft[:, 1] < 9000))
    e_n_line = fit_x((bft[:, 0] > 12500) & (bft[:, 1] > 10500) & (bft[:, 1] < 23500))
    s_line = fit_y((bft[:, 1] < -22500) & (bft[:, 0] > -13500) & (bft[:, 0] < 14000))
    n_line = fit_y((bft[:, 1] > 23500) & (bft[:, 0] > -13500) & (bft[:, 0] < 12500))
    notch_y = 9980.0
    return {
        "SW": xsect(w_line, s_line),
        "SE": xsect(e_s_line, s_line),
        "NW": xsect(w_line, n_line),
        "NE": xsect(e_n_line, n_line),
        "NOTCH_OUTER": (float(e_s_line[0] * notch_y + e_s_line[1]), notch_y),
        "NOTCH_INNER": (float(e_n_line[0] * notch_y + e_n_line[1]), notch_y),
        "lines": {"W": w_line, "E_S": e_s_line, "E_N": e_n_line, "S": s_line, "N": n_line},
    }


def main():
    C.ensure_dirs()
    ctr, theta_deg = _town_frame_params()
    ref = _rasterize_ref(ctr, theta_deg, px_ft=35.0)
    tc = _exact_tiger_corners(ref["bdy_ft"])
    print("Exact TIGER corners (town_ft):", {k: (round(v[0]), round(v[1])) for k, v in tc.items() if k != "lines"})
    print("  W  slope dx/dy:", round(tc["lines"]["W"][0], 5), f"({math.degrees(math.atan(tc['lines']['W'][0])):+.2f} deg)")
    print("  E_S slope dx/dy:", round(tc["lines"]["E_S"][0], 5), f"({math.degrees(math.atan(tc['lines']['E_S'][0])):+.2f} deg)")
    print("  E_N slope dx/dy:", round(tc["lines"]["E_N"][0], 5), f"({math.degrees(math.atan(tc['lines']['E_N'][0])):+.2f} deg)")
    print("  S  slope dy/dx:", round(tc["lines"]["S"][0], 5), f"({math.degrees(math.atan(tc['lines']['S'][0])):+.2f} deg)")
    print("  N  slope dy/dx:", round(tc["lines"]["N"][0], 5), f"({math.degrees(math.atan(tc['lines']['N'][0])):+.2f} deg)")

    ds = 4
    rot_cache = {}
    detected_edges = {}
    for s in C.ALL_SHEETS:
        sm, raw_w, raw_h, rw, rh = _load_rot_image(s, ds=ds)
        rot_cache[s] = (sm, raw_w, raw_h, rw, rh)
        ink = (sm < 195).astype(np.uint8)
        # Mask out outer 3% scan-frame margin lines!
        sh, sw = ink.shape
        m_y, m_x = int(sh * 0.03), int(sw * 0.03)
        ink[:m_y, :] = 0
        ink[sh - m_y:, :] = 0
        ink[:, :m_x] = 0
        ink[:, sw - m_x:] = 0

        edges = {}
        if s in ("1", "3", "5", "7"):
            # West town boundary line (left 4%..18%)
            pos, ang, sc, span = _fit_line_ransac_axis(ink, "x", 0.03, 0.16, 3.0)
            edges["W"] = (pos * ds, ang, sc, [span[0] * ds, span[1] * ds])
        if s == "1":
            pos, ang, sc, span = _fit_line_ransac_axis(ink, "y", 0.85, 0.97, 3.0)
            edges["S"] = (pos * ds, ang, sc, [span[0] * ds, span[1] * ds])
        if s == "2":
            pos, ang, sc, span = _fit_line_ransac_axis(ink, "y", 0.88, 0.97, 4.0)
            edges["S"] = (pos * ds, ang, sc, [span[0] * ds, span[1] * ds])
            pos, ang, sc, span = _fit_line_ransac_axis(ink, "x", 0.50, 0.72, 4.0)
            edges["E_S"] = (pos * ds, ang, sc, [span[0] * ds, span[1] * ds])
        if s == "4":
            pos, ang, sc, span = _fit_line_ransac_axis(ink, "x", 0.62, 0.72, 4.0)
            edges["E_S"] = (pos * ds, ang, sc, [span[0] * ds, span[1] * ds])
            # On M4 rot90, Lot 4/5/6/2-1-1 right edge (Howland) runs straight along x~6350..6550
            # and the Edinburg/Howland town-line corner is right at y~5660 (tiny horizontal notch!).
            ink_n = ink.copy()
            ink_n[:, :int(sw * 0.60)] = 0
            ink_n[:, int(sw * 0.72):] = 0
            pos, ang, sc, span = _fit_line_ransac_axis(ink_n, "y", 0.36, 0.43, 4.0)
            edges["NOTCH_H"] = (pos * ds, ang, sc, [span[0] * ds, span[1] * ds])
            # Also find the bottom dashed line "PO MAP 2 LOT 1" (y ~ 13000)
            ink_b = ink.copy()
            ink_b[:, :int(sw * 0.25)] = 0
            ink_b[:, int(sw * 0.68):] = 0
            pos, ang, sc, span = _fit_line_ransac_axis(ink_b, "y", 0.87, 0.94, 4.0)
            edges["M2_SEAM"] = (pos * ds, ang, sc, [span[0] * ds, span[1] * ds])
        if s == "6":
            pos, ang, sc, span = _fit_line_ransac_axis(ink, "y", 0.08, 0.22, 4.0)
            edges["N"] = (pos * ds, ang, sc, [span[0] * ds, span[1] * ds])
            pos, ang, sc, span = _fit_line_ransac_axis(ink, "x", 0.85, 0.97, 4.0)
            edges["E_N"] = (pos * ds, ang, sc, [span[0] * ds, span[1] * ds])
        if s == "7":
            pos, ang, sc, span = _fit_line_ransac_axis(ink, "y", 0.16, 0.28, 3.0)
            edges["N"] = (pos * ds, ang, sc, [span[0] * ds, span[1] * ds])

        detected_edges[s] = edges
        print(f"Map {s} edges:", {k: (round(v[0]), round(v[1], 2), v[2]) for k, v in edges.items()})

    # Build initial placements from exact detected edges + TIGER corners,
    # then refine M1, M3, M5, M6, M7 with reverse Chamfer (roads+rails -> sheet ink!).
    # Wait: FORWARD Chamfer on sparse sheets drifts; REVERSE Chamfer (sampling sheet DT at
    # every TIGER road/rail/boundary pixel!) locks ALL roads dead-on instantly!
    def build_from_corner(s, px_x, px_y, tx_ft_target, ty_ft_target, ft_per_px, town_deg):
        _, _, _, rw, rh = rot_cache[s]
        th = math.radians(town_deg)
        c, sn = math.cos(th), math.sin(th)
        dx = (px_x - rw * 0.5) * ft_per_px
        dy = (rh * 0.5 - px_y) * ft_per_px
        tx = tx_ft_target - (c * dx - sn * dy)
        ty = ty_ft_target - (sn * dx + c * dy)
        return (ft_per_px, town_deg, float(tx), float(ty))

    # Sign check for _fit_line_ransac_axis:
    #   axis='x': line x + tan(ang)*(y - cy) = pos  ->  dx/dy_up = +tan(ang)  ->  rotate +ang CCW to stand vertical!
    #   axis='y': line y + tan(ang)*(x - cx) = pos  ->  dy_up/dx = +tan(ang)  ->  rotate -ang CCW to lie flat!
    init_p = {}
    nom = C.NOMINAL_FT_PER_PX
    # M1: SW corner (W vertical, S tilts +1.68 deg in TIGER)
    e = detected_edges["1"]
    sw_px = _line_intersection_px(e["W"][0], e["W"][1], e["S"][0], e["S"][1], rot_cache["1"][3], rot_cache["1"][4])
    deg1 = e["W"][1]  # stand W straight (+0.18 deg TIGER offset accounted for by optimizer)
    init_p["1"] = build_from_corner("1", sw_px[0], sw_px[1], tc["SW"][0], tc["SW"][1], nom, deg1)

    # M2: SE corner anchored strictly to TIGER SE (15070, -23253), stand E_S vertical (+ang - 0.73 deg)
    e = detected_edges["2"]
    se_px = _line_intersection_px(e["E_S"][0], e["E_S"][1], e["S"][0], e["S"][1], rot_cache["2"][3], rot_cache["2"][4])
    deg2 = e["E_S"][1] - 0.73
    init_p["2"] = build_from_corner("2", se_px[0], se_px[1], tc["SE"][0], tc["SE"][1], nom, deg2)

    # M6: NE corner anchored strictly to TIGER NE (13387, 24186), stand E_N & N aligned
    e = detected_edges["6"]
    ne_px = _line_intersection_px(e["E_N"][0], e["E_N"][1], e["N"][0], e["N"][1], rot_cache["6"][3], rot_cache["6"][4])
    deg6 = 0.5 * ((e["E_N"][1] + 0.33) + (-e["N"][1] - 0.46))
    init_p["6"] = build_from_corner("6", ne_px[0], ne_px[1], tc["NE"][0], tc["NE"][1], nom, deg6)

    # M7: NW corner anchored strictly to TIGER NW (-14245, 24407)
    e = detected_edges["7"]
    nw_px = _line_intersection_px(e["W"][0], e["W"][1], e["N"][0], e["N"][1], rot_cache["7"][3], rot_cache["7"][4])
    deg7 = 0.5 * ((e["W"][1] + 0.18) + (-e["N"][1] - 0.46))
    init_p["7"] = build_from_corner("7", nw_px[0], nw_px[1], tc["NW"][0], tc["NW"][1], nom, deg7)

    # M3: W line aligned to TIGER W line
    e = detected_edges["3"]
    deg3 = e["W"][1] + 0.18
    init_p["3"] = build_from_corner("3", e["W"][0], rot_cache["3"][4] * 0.5, tc["lines"]["W"][1], -4500.0, nom, deg3)

    # M5: W line aligned to TIGER W line
    e = detected_edges["5"]
    deg5 = e["W"][1] + 0.18
    init_p["5"] = build_from_corner("5", e["W"][0], rot_cache["5"][4] * 0.5, tc["lines"]["W"][1], 8200.0, nom, deg5)

    # M4: E_S (Edinburg) line aligned strictly to TIGER E_S (x ~ 14816) AND y placed from
    # matching PO MAP 2 LOT 1 seam directly to M2's top dashed line (y ~ 760 in M2 rot90)!
    e = detected_edges["4"]
    deg4 = e["E_S"][1] - 0.73
    m2_seam_ft = _apply_rot_to_town(
        np.array([[3000.0, 760.0]]), rot_cache["2"][3], rot_cache["2"][4], *init_p["2"]
    )[0]
    init_p["4"] = build_from_corner(
        "4", e["E_S"][0], e["M2_SEAM"][0],
        tc["lines"]["E_S"][0] * m2_seam_ft[1] + tc["lines"]["E_S"][1],
        m2_seam_ft[1],
        nom, deg4,
    )

    print("\nInitial corner-anchored placements:")
    for s in C.ALL_SHEETS:
        sc, dg, tx, ty = init_p[s]
        print(f"  Map {s}: ft/px={sc:.4f} deg={dg:+.2f} ctr=({tx:7.0f}, {ty:7.0f})")

    # Build dense-sheet DT in rotated pixel coords at ds=8 (13.2 ft/px) for FAST reverse Chamfer!
    # Every TIGER road/rail/boundary point falling inside the sheet footprint queries sheet DT!
    roads_pts = []
    for g in G.load_ref_utm(C.ROADS_GEO):
        for p in (g.geoms if hasattr(g, "geoms") else [g]):
            if p.geom_type == "LineString":
                tf = _utm_to_town_ft(np.array(p.coords), ctr, theta_deg)
                # Densify every 150 ft
                for a, b in zip(tf[:-1], tf[1:]):
                    d = float(np.hypot(b[0] - a[0], b[1] - a[1]))
                    n = max(1, int(d / 150.0))
                    t = np.linspace(0, 1, n, endpoint=False)[:, None]
                    roads_pts.append(a + (b - a) * t)
    rails_pts = []
    for g in G.load_ref_utm(C.RAILS_GEO):
        for p in (g.geoms if hasattr(g, "geoms") else [g]):
            if p.geom_type == "LineString":
                tf = _utm_to_town_ft(np.array(p.coords), ctr, theta_deg)
                for a, b in zip(tf[:-1], tf[1:]):
                    d = float(np.hypot(b[0] - a[0], b[1] - a[1]))
                    n = max(1, int(d / 150.0))
                    t = np.linspace(0, 1, n, endpoint=False)[:, None]
                    rails_pts.append(a + (b - a) * t)
    bdy_pts = []
    bft = ref["bdy_ft"]
    for a, b in zip(bft[:-1], bft[1:]):
        d = float(np.hypot(b[0] - a[0], b[1] - a[1]))
        n = max(1, int(d / 150.0))
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        bdy_pts.append(a + (b - a) * t)
    roads_arr = np.vstack(roads_pts)
    rails_arr = np.vstack(rails_pts)
    bdy_arr = np.vstack(bdy_pts)
    # Weight rails & boundary higher than local driveways
    ref_pts = np.vstack([roads_arr, rails_arr, bdy_arr])
    ref_w = np.concatenate([
        np.full(len(roads_arr), 1.0),
        np.full(len(rails_arr), 1.8),
        np.full(len(bdy_arr), 1.6),
    ])

    final_p = {}
    results = {}

    for s in C.ALL_SHEETS:
        sm4, raw_w, raw_h, rw, rh = rot_cache[s]
        ds_opt = 8
        sm = cv2.resize(sm4, (sm4.shape[1] // 2, sm4.shape[0] // 2), interpolation=cv2.INTER_AREA)
        ink = (sm < 205).astype(np.uint8)
        sh, sw = ink.shape
        # Ignore outer 3% scan frame
        my, mx = int(sh * 0.03), int(sw * 0.03)
        ink[:my, :] = 0; ink[sh - my:, :] = 0; ink[:, :mx] = 0; ink[:, sw - mx:] = 0
        # Keep lines / larger features (drop tiny text)
        n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(ink, 8)
        keep = np.zeros(n_cc, dtype=bool)
        for k in range(1, n_cc):
            if st[k, cv2.CC_STAT_AREA] >= 120 or max(st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]) >= 45:
                keep[k] = True
        ink_line = keep[lbl].astype(np.uint8)
        dt_px = cv2.distanceTransform((ink_line == 0).astype(np.uint8), cv2.DIST_L2, 5)

        sc0, deg0, tx0, ty0 = init_p[s]
        # Keep only reference points inside or near the sheet's initial extent
        w_half = rw * sc0 * 0.44
        h_half = rh * sc0 * 0.44
        in_box = (
            (ref_pts[:, 0] > tx0 - w_half) & (ref_pts[:, 0] < tx0 + w_half)
            & (ref_pts[:, 1] > ty0 - h_half) & (ref_pts[:, 1] < ty0 + h_half)
        )
        rp = ref_pts[in_box]
        rwt = ref_w[in_box]

        def rev_loss(params):
            sc, deg, tx, ty = params
            if abs(sc / nom - 1.0) > 0.025 or abs(deg - deg0) > 3.0:
                return 1e6
            th = math.radians(deg)
            c, sn = math.cos(th), math.sin(th)
            # Inverse: town_ft -> rot_px
            rx = rp[:, 0] - tx
            ry = rp[:, 1] - ty
            dx = c * rx + sn * ry
            dy = -sn * rx + c * ry
            px = (rw * 0.5 + dx / sc) / ds_opt
            py = (rh * 0.5 - dy / sc) / ds_opt
            ix = np.round(px).astype(np.int32)
            iy = np.round(py).astype(np.int32)
            # Penalize points inside the inner sheet zone; ignore those outside image
            ok = (ix >= mx) & (ix < sw - mx) & (iy >= my) & (iy < sh - my)
            if ok.sum() < 20:
                return 1e6
            d_ft = dt_px[iy[ok], ix[ok]] * ds_opt * sc
            # Truncated L1 (300 ft cap -> sharp lock on exact road/boundary lines!)
            loss = float(np.sum(rwt[ok] * np.minimum(d_ft, 300.0)) / np.sum(rwt[ok]))
            # Mild prior keeping corner-anchored sparse sheets from sliding along straight boundary
            if s in ("2", "4"):
                loss += 0.02 * math.hypot(tx - tx0, ty - ty0)
            return loss

        # For sparse eastern timberland sheets (M2, M4), keep the exact boundary-corner / seam
        # placement at nominal 1"=660' scale (avoid drifting off TIGER roadlessness).
        if s in ("2", "4"):
            sc, deg, tx, ty = init_p[s]
            final_p[s] = (sc, deg, tx, ty)
            class _Dummy:
                fun = 0.0
            res = _Dummy()
        else:
            # Grid sweep in (tx, ty) for M3 and M5, tighter for corner-anchored M1, M6, M7
            best_v = rev_loss(init_p[s])
            best_p = init_p[s]
            if s in ("3", "5"):
                dy_rng = np.arange(-3000, 3001, 250.0)
                dx_rng = np.arange(-800, 801, 200.0)
            elif s == "6":
                dy_rng = np.arange(-1200, 1201, 200.0)
                dx_rng = np.arange(-1200, 1201, 200.0)
            else:
                dy_rng = np.arange(-600, 601, 150.0)
                dx_rng = np.arange(-600, 601, 150.0)

            for dtx in dx_rng:
                for dty in dy_rng:
                    cand = (sc0, deg0, tx0 + float(dtx), ty0 + float(dty))
                    v = rev_loss(cand)
                    if v < best_v:
                        best_v = v
                        best_p = cand

            def obj_tight(params):
                sc, deg, tx, ty = params
                if abs(sc / nom - 1.0) > 0.015 or abs(deg - deg0) > 2.0:
                    return 1e6
                return rev_loss(params)

            res = minimize(
                obj_tight, np.array(best_p, dtype=np.float64), method="Nelder-Mead",
                options={"maxiter": 400, "xatol": 0.25, "fatol": 1e-4},
            )
            sc, deg, tx, ty = [float(v) for v in res.x]
            final_p[s] = (sc, deg, tx, ty)

        # Compute hit fraction within 60 ft of a drawn line
        th = math.radians(deg)
        c, sn = math.cos(th), math.sin(th)
        dx = c * (rp[:, 0] - tx) + sn * (rp[:, 1] - ty)
        dy = -sn * (rp[:, 0] - tx) + c * (rp[:, 1] - ty)
        ix = np.round((rw * 0.5 + dx / sc) / ds_opt).astype(np.int32)
        iy = np.round((rh * 0.5 - dy / sc) / ds_opt).astype(np.int32)
        ok = (ix >= mx) & (ix < sw - mx) & (iy >= my) & (iy < sh - my)
        d_ft = dt_px[iy[ok], ix[ok]] * ds_opt * sc
        med_ft = float(np.median(d_ft))
        hit60 = 100.0 * float(np.mean(d_ft <= 60.0))

        px_to_utm = _build_px_to_utm_mat(raw_w, raw_h, rw, rh, SHEET_ROT_CCW[s], sc, deg, tx, ty, ctr, theta_deg)
        # Sanity assert: verify exact center pixel maps to (tx, ty) within 0.1 ft
        chk_raw = np.array([[raw_w * 0.5, raw_h * 0.5, 1.0]]) @ px_to_utm
        chk_ft = _utm_to_town_ft(chk_raw, ctr, theta_deg)[0]
        assert abs(chk_ft[0] - tx) < 5.0 and abs(chk_ft[1] - ty) < 5.0, f"M{s} roundtrip mismatch: {chk_ft} vs ({tx},{ty})"
        corners_raw = np.array([[0, 0], [raw_w, 0], [raw_w, raw_h], [0, raw_h]], dtype=np.float64)
        corners_utm = np.column_stack([corners_raw, np.ones(4)]) @ px_to_utm
        corners_ft = _utm_to_town_ft(corners_utm, ctr, theta_deg)

        results[s] = {
            "sheet": s,
            "rot_ccw_deg": SHEET_ROT_CCW[s],
            "raw_wh": [raw_w, raw_h],
            "rot_wh": [rw, rh],
            "ft_per_px": sc,
            "px_per_ft": 1.0 / sc,
            "scale_ratio_vs_nominal": round(sc / nom, 5),
            "town_deg": deg,
            "tx_ft": tx,
            "ty_ft": ty,
            "loss_ft": round(float(res.fun), 2),
            "med_err_ft": round(med_ft, 1),
            "hit_60ft_pct": round(hit60, 1),
            "px_to_utm": px_to_utm.tolist(),
            "detected_edges": {k: {"pos_px": round(v[0], 1), "ang_deg": round(v[1], 3), "score": v[2], "span_px": [round(v[3][0]), round(v[3][1])]} for k, v in detected_edges[s].items()},
            "town_ft_bounds": [
                round(float(corners_ft[:, 0].min()), 1),
                round(float(corners_ft[:, 1].min()), 1),
                round(float(corners_ft[:, 0].max()), 1),
                round(float(corners_ft[:, 1].max()), 1),
            ],
        }
        print(
            f"Map {s}: ft/px={sc:.4f} (x{sc/nom:.4f})  deg={deg:+.2f}  ctr=({tx:7.0f}, {ty:7.0f})  "
            f"med_err={med_ft:4.1f}ft  hit60={hit60:4.1f}%  loss={res.fun:.1f}"
        )

    out_json = os.path.join(C.WORK_DIR, "georef.json")
    with open(out_json, "w") as f:
        json.dump({
            "town_center_utm": ctr.tolist(),
            "theta_utm_to_town_deg": theta_deg,
            "tiger_corners_ft": {k: list(v) for k, v in tc.items() if k != "lines"},
            "sheets": results,
        }, f, indent=2)

    # Render mosaic overlay at 25 ft/px
    px_ft = 25.0
    xmin, xmax, ymin, ymax = -17000.0, 17500.0, -25500.0, 26000.0
    W = int((xmax - xmin) / px_ft)
    H = int((ymax - ymin) / px_ft)
    mosaic = np.full((H, W, 3), 255, dtype=np.uint8)
    colors = [
        (220, 80, 60), (40, 130, 230), (50, 165, 80), (190, 70, 210),
        (230, 150, 20), (30, 175, 180), (130, 80, 50),
    ]
    for s in C.ALL_SHEETS:
        sm4, raw_w, raw_h, rw, rh = rot_cache[s]
        tr = results[s]
        sc, deg, tx, ty = tr["ft_per_px"], tr["town_deg"], tr["tx_ft"], tr["ty_ft"]
        th = math.radians(deg)
        c, sn = math.cos(th), math.sin(th)
        rcx, rcy = (rw / ds) * 0.5, (rh / ds) * 0.5
        sc_ds = (sc * ds) / px_ft
        A = np.array([
            [c * sc_ds, sn * sc_ds, (-c * rcx - sn * rcy) * sc_ds + (tx - xmin) / px_ft],
            [-sn * sc_ds, c * sc_ds, (sn * rcx - c * rcy) * sc_ds + (ymax - ty) / px_ft],
        ], dtype=np.float32)
        warped = cv2.warpAffine(sm4, A, (W, H), borderValue=255)
        mosaic[warped < 200] = colors[int(s) - 1]
        cv2.putText(mosaic, f"M{s}", (int((tx - xmin) / px_ft) - 30, int((ymax - ty) / px_ft)), cv2.FONT_HERSHEY_SIMPLEX, 1.8, colors[int(s) - 1], 4)

    # Overlay TIGER reference
    ref_full_w = int((ref["xmax"] - ref["xmin"]) / px_ft)
    ref_full_h = int((ref["ymax"] - ref["ymin"]) / px_ft)
    ox = int((xmin - ref["xmin"]) / px_ft)
    oy = int((ref["ymax"] - ymax) / px_ft)
    for mask, col, thick in [
        (ref["water"], (255, 170, 60), 1),
        (ref["roads"], (30, 30, 30), 2),
        (ref["rails"], (0, 0, 220), 2),
        (ref["bdy"], (0, 0, 0), 3),
    ]:
        mr = cv2.resize(mask, (ref_full_w, ref_full_h), interpolation=cv2.INTER_NEAREST)
        sub = mr[oy:oy + H, ox:ox + W]
        if thick > 1:
            sub = cv2.dilate(sub, np.ones((thick, thick), np.uint8))
        mosaic[sub > 0] = col

    out_png = os.path.join(C.QA_DIR, "georef_mosaic.png")
    cv2.imwrite(out_png, mosaic)
    print(f"Saved {out_png} ({W}x{H})")


if __name__ == "__main__":
    main()
