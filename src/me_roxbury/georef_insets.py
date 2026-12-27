"""Stage 1b: Georeference inset sheets 5-13 (1"=100' except Map 12 at 1"=400')
to EPSG:26919 using each sheet's exact measured printed scale bar (1.5 in bar),
OSM road intersections / town triple-points / base-sheet cutout anchors, and
tightly bounded ref->ink distance-transform refinement.
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
from shapely.geometry import Point, Polygon
import config as C
import geo_utils as G
from georef import (
    apply_M,
    fit_similarity,
    invert_M,
    M_stats,
    refine_ref_to_ink,
    sample_lines,
)

# Measured directly from each sheet's 1.5-inch printed scale bar (px -> m/px)
SCALE_BAR_M_PER_PX = {
    "5": 0.2738,
    "6": 0.2840,
    "7": 0.2912,
    "8": 0.2788,
    "9": 0.2788,
    "10": 0.3028,
    "11": 0.2771,
    "12": 1.1220,
    "13": 0.2805,
}


def seed_with_scale(px_pts, utm_pts, m_per_px: float) -> np.ndarray:
    """Fit rotation + translation keeping scale locked to printed scale bar."""
    M0 = fit_similarity(np.array(px_pts, float), np.array(utm_pts, float))
    rot = np.arctan2(M0[1, 0], M0[0, 0])
    a = m_per_px * np.cos(rot)
    b = m_per_px * np.sin(rot)
    # Anchor centroid of GCPs
    px_c = np.mean(px_pts, axis=0)
    utm_c = np.mean(utm_pts, axis=0)
    tx = utm_c[0] - (a * px_c[0] + b * px_c[1])
    ty = utm_c[1] - (b * px_c[0] - a * px_c[1])
    return np.array([[a, b, tx], [b, -a, ty]], dtype=np.float64)


def main():
    C.ensure_dirs()
    base = json.load(open(os.path.join(C.WORK_DIR, "georef_base.json")))
    M3 = np.array(base["3"]["M"], float)
    def p3(x, y):
        return (M3[0, 0] * x + M3[0, 1] * y + M3[0, 2], M3[1, 0] * x + M3[1, 1] * y + M3[1, 2])

    rox = G.load_cousub_utm()
    roads = G.load_osm_roads_utm()
    ww = G.load_osm_waterways_utm()
    water = G.load_tiger_water_utm()

    rt120_main = (366928.9, 4944796.5)
    main_west_shore = (367569.4, 4945262.7)
    main_marchard = (367827.0, 4945439.0)
    main_north_ave = (367894.9, 4945502.4)
    main_chapel = (367955.6, 4945548.5)
    main_tent_city = (368368.2, 4946200.8)
    tent_city_old_country = (368768.1, 4946218.5)
    main_merrill = (368378.3, 4946251.0)
    merrill_old_country = (368671.4, 4946383.2)
    main_sunset_cove = (368102.1, 4947368.7)
    main_garland_byron = (367860.0, 4947650.8)
    v4_mexico_rumford = (373664.4, 4941528.8)
    rt120_frye_xover = (374169.2, 4941878.5)
    rt17_frye_xover = (374621.9, 4942163.1)
    rt17_canwell = (373675.7, 4947478.2)
    canwell_rr = (373710.3, 4947549.2)
    canwell_hill = (373733.8, 4947598.0)

    # For Map 5, compute exact midpoint of M5 cutout on M3 (Route 120 center at y=1610 -> x=825 on M3)
    # On Map 5 sheet, Rt 120 center runs from (1055, 360) to (1975, 2320) -> mid (1515, 1340).
    # Note M5's real length on Route 120 is ~1960 px * 0.274 m/px = 537 m (matches M3 cutout!)
    m5_mid_utm = p3(825, 1615)
    m5_n_utm = p3(792, 1465)
    m5_s_utm = p3(870, 1755)

    # Note: Map 8 Meadow Brook Rd / Marchard Ln / North Ave / Chapel St sit 100% locked to scale bar!
    # Map 7 West Shore Rd: anchor to main_west_shore at South Shore Rd corner (2285, 2115) & M3 north angle
    insets = {
        "5": {
            "crop": (920, 280, 2220, 2400),
            "px": [[1055, 360], [1975, 2320]],
            "utm": [m5_n_utm, m5_s_utm],
            "anchor_px": [1515, 1340], "anchor_utm": m5_mid_utm,
            "max_shift": 180.0, "max_rot": 5.0, "max_scale": 0.03,
            "use_water": False, "use_boundary": False, "spacing": 15.0,
        },
        "6": {
            "crop": (20, 400, 3000, 2480),
            "px": [[455, 860], [2920, 540]],
            "utm": [rt120_main, main_west_shore],
            "max_shift": 140.0, "max_rot": 6.0, "max_scale": 0.04,
            "use_water": False, "use_boundary": False, "spacing": 15.0,
        },
        "7": {
            "crop": (750, 20, 2650, 2250),
            "px": [[2285, 2115], [1100, 150]],
            "utm": [main_west_shore, p3(855, 1075)],
            "anchor_px": [2285, 2115], "anchor_utm": main_west_shore,
            "max_shift": 140.0, "max_rot": 6.0, "max_scale": 0.04,
            "use_water": True, "use_boundary": False, "spacing": 12.0,
        },
        "8": {
            "crop": (150, 280, 3360, 2320),
            "px": [[275, 1430], [1340, 1390], [1595, 1350], [1810, 1300]],
            "utm": [main_west_shore, main_marchard, main_north_ave, main_chapel],
            "max_shift": 120.0, "max_rot": 5.0, "max_scale": 0.04,
            "use_water": True, "use_boundary": False, "spacing": 10.0,
        },
        "9": {
            "crop": (30, 500, 3260, 2050),
            "px": [[1180, 795], [2445, 1280]],
            "utm": [main_tent_city, tent_city_old_country],
            "max_shift": 120.0, "max_rot": 6.0, "max_scale": 0.04,
            "use_water": True, "use_boundary": False, "spacing": 12.0,
        },
        "10": {
            "crop": (300, 20, 3150, 2400),
            "px": [[535, 2245], [690, 2080], [1740, 2085]],
            "utm": [main_tent_city, main_merrill, merrill_old_country],
            "max_shift": 100.0, "max_rot": 5.0, "max_scale": 0.05,
            "use_water": True, "use_boundary": False, "spacing": 10.0,
        },
        "11": {
            "crop": (750, 250, 2550, 2320),
            "px": [[2245, 1620], [2080, 410]],
            "utm": [main_sunset_cove, main_garland_byron],
            "max_shift": 100.0, "max_rot": 5.0, "max_scale": 0.04,
            "use_water": True, "use_boundary": True, "spacing": 10.0,
        },
        "12": {
            "crop": (20, 10, 3300, 2500),
            "px": [[734, 1618], [1235, 1365], [1582, 1208]],
            "utm": [v4_mexico_rumford, rt120_frye_xover, rt17_frye_xover],
            "max_shift": 120.0, "max_rot": 4.0, "max_scale": 0.03,
            "use_water": False, "use_boundary": True, "spacing": 20.0,
        },
        "13": {
            "crop": (200, 40, 2700, 2380),
            "px": [[1740, 1225], [1835, 1020], [1925, 880]],
            "utm": [rt17_canwell, canwell_rr, canwell_hill],
            "max_shift": 100.0, "max_rot": 6.0, "max_scale": 0.04,
            "use_water": False, "use_boundary": False, "spacing": 10.0,
        },
    }

    all_roads = [
        ls for nm, hwy, ls in roads
        if hwy not in ("track", "path", "footway", "service")
        and "snowmobile" not in nm.lower()
    ]
    ellis = [g for nm, g in water if nm == "Ellis Pond"]
    swift = [ls for nm, wt, ls in ww if "swift river" in nm.lower()]

    merged = dict(base)
    for s in C.INSET_SHEETS:
        info = insets[s]
        s_bar = SCALE_BAR_M_PER_PX[s]
        M0 = seed_with_scale(info["px"], info["utm"], s_bar)
        if "anchor_px" in info:
            cur = apply_M(M0, np.array([info["anchor_px"]], float))[0]
            M0[0, 2] += info["anchor_utm"][0] - cur[0]
            M0[1, 2] += info["anchor_utm"][1] - cur[1]
        st0 = M_stats(M0)
        cb = info["crop"]
        corners = apply_M(M0, np.array([[cb[0], cb[1]], [cb[2], cb[1]], [cb[2], cb[3]], [cb[0], cb[3]]], float))
        poly = Polygon(corners).buffer(160.0)
        ref_geoms = [ls for ls in all_roads if ls.intersects(poly)]
        if info["use_water"]:
            ref_geoms += [g for g in ellis if g.intersects(poly)]
        if info["use_boundary"]:
            b_clip = rox.boundary.intersection(poly)
            if not b_clip.is_empty:
                ref_geoms.append(b_clip)
        if s in ("12", "13"):
            ref_geoms += [ls for ls in swift if ls.intersects(poly)]

        pts_raw = sample_lines(ref_geoms, spacing_m=info["spacing"])
        pts_in = pts_raw[[poly.contains(Point(p)) for p in pts_raw]] if len(pts_raw) else pts_raw
        if len(pts_in) >= 20:
            M1, diag = refine_ref_to_ink(
                M0, s, cb, pts_in,
                d_clip_px=65.0, min_comp_dim=40,
                max_shift_m=info["max_shift"],
                max_rot_deg=info["max_rot"],
                max_scale_frac=info["max_scale"],
            )
        else:
            M1, diag = M0, {"note": "no_refine"}
        st1 = M_stats(M1)
        print(f"Sheet {s:2s} (bar={s_bar:.4f}): m/px={st1['m_per_px']:.4f} rot={st1['rot_deg']:.2f} med={diag.get('median_err_m')}m p90={diag.get('p90_err_m')}m shift={diag.get('shift_m')} ds={diag.get('dscale_pct')}%")
        merged[s] = {
            "M": M1.tolist(),
            "Minv": invert_M(M1).tolist(),
            "stats": st1,
            "scale_bar_m_per_px": s_bar,
            "diag": diag,
            "crop": list(cb),
        }

        # Render QA overlay
        im = cv2.imread(C.sheet_image_path(s))
        Mi = invert_M(M1)
        def utm_to_px_arr(coords):
            return np.round(apply_M(Mi, np.asarray(coords, float))).astype(np.int32)
        for g in ellis:
            if g.intersects(poly):
                cv2.polylines(im, [utm_to_px_arr(g.exterior.coords)], True, (255, 140, 0), 4)
        for ls in swift:
            if ls.intersects(poly):
                cv2.polylines(im, [utm_to_px_arr(ls.coords)], False, (255, 180, 0), 4)
        for ls in all_roads:
            if ls.intersects(poly):
                cv2.polylines(im, [utm_to_px_arr(ls.coords)], False, (0, 0, 255), 3)
        if rox.boundary.intersects(poly):
            cv2.polylines(im, [utm_to_px_arr(rox.exterior.coords)], True, (0, 180, 0), 5)
        out_p = os.path.join(C.QA_DIR, "georef", f"map_{s}_vs_osm.jpg")
        small = cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA)
        cv2.imwrite(out_p, small, [cv2.IMWRITE_JPEG_QUALITY, 85])

    out_json = os.path.join(C.WORK_DIR, "georef.json")
    with open(out_json, "w") as f:
        json.dump(merged, f, indent=2)
    print(f"Wrote {out_json} ({len(merged)} sheets)")


if __name__ == "__main__":
    main()
