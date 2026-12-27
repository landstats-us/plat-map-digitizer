"""Refine georeferencing for:
  * M9, M12 (tight Bancroft-boundary + Peekaboo Mtn Rd priors between M15 and M6, west of M10)
  * M8, M11 (matched directly to M14 south edge + M10/M7 edges + TIGER)
  * M13A (refined onto M13/M15/M16 Harris Hill Rd + Faulkner Lake)
  * M17 (locked directly onto M4 + M7 Davenport Cove parcel edges)
  * M18 (locked directly onto M10 Brackett Lake west shore parcel edges)
  * M19 (locked directly onto M13 Longfellow Lake shore + Route 1)
  * 6 insets (10_i1, 11_i1, 14_i1, 19_i1, 19_i2, 19_i3) locked onto their parent cutouts at 1"=200'

Saves updated data/weston/work/georef.json and renders qa/weston/georef_full.png + detail zooms.
"""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
from shapely.geometry import Polygon
import config as C
import geo_utils as G
import tiger_control as T
import georeference as GR


def _build_sheet_dt(sheets_to_draw: list[str], georef: dict, bounds, res: float = 2.0):
    minx, miny, maxx, maxy = bounds
    ox, oy = minx, maxy
    W = int(np.ceil((maxx - minx) / res))
    H = int(np.ceil((maxy - miny) / res))
    mask = np.zeros((H, W), dtype=np.uint8)
    for s in sheets_to_draw:
        data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        tr = georef[s]
        for p in data["parcels"]:
            for ring in p["rings"]:
                e, n = GR.transform_pts(np.asarray(ring, float), tr["cx_px"], tr["cy_px"],
                                        tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
                pts = np.column_stack([
                    np.round((e - ox) / res).astype(np.int32),
                    np.round((oy - n) / res).astype(np.int32),
                ])
                cv2.polylines(mask, [pts], True, 1, thickness=1)
    dt = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 3) * res
    return ox, oy, res, dt


def _lock_to_dt(sheet: str, poly_data: dict, dt_tuple, prior_en, theta0,
                sr=800, step=50, dth_max=6.0, dth_step=1.0, max_pts=6000, kind_override=None,
                use_line_img: bool = True):
    ox, oy, res, dt = dt_tuple
    parcels = poly_data["parcels"]
    neatline = poly_data["neatline_px"]
    scale_m = (1.0 / poly_data["px_per_ft"]) * C.M_PER_FT
    if parcels:
        pts_c = np.array([p["pos_px"] for p in parcels], float)
        wts = np.array([max(1.0, p["px_area"]) for p in parcels], float)
        cx = float((pts_c[:, 0] * wts).sum() / wts.sum())
        cy = float((pts_c[:, 1] * wts).sum() / wts.sum())
    else:
        cx, cy = 0.5 * (neatline[0] + neatline[2]), 0.5 * (neatline[1] + neatline[3])

    if use_line_img and os.path.exists(os.path.join(C.WORK_DIR, f"map_{sheet}.lines4x.png")):
        lpts = GR._sheet_line_points(sheet, neatline, max_pts=max_pts)
    else:
        # Sample parcel polygon rings directly
        arrs = []
        for p in parcels:
            for r in p["rings"]:
                arrs.append(np.asarray(r, float))
        lpts = np.vstack(arrs) if arrs else np.zeros((0, 2))
        if len(lpts) > max_pts:
            rng = np.random.default_rng(42)
            lpts = lpts[rng.choice(len(lpts), max_pts, replace=False)]

    pe, pn = prior_en

    def score(th, e0, n0, sig):
        e, n = GR.transform_pts(lpts, cx, cy, scale_m, th, e0, n0)
        d = GR._sample_dt(dt, ox, oy, res, e, n)
        return float(np.mean(np.exp(-((d / sig) ** 2))))

    bth, be, bn = theta0, pe, pn
    bsc = -1.0
    for dth in np.arange(-dth_max, dth_max + 1e-6, dth_step):
        th = theta0 + float(dth)
        for de in range(-sr, sr + 1, step):
            for dn in range(-sr, sr + 1, step):
                sc = score(th, pe + de, pn + dn, 45.0)
                if sc > bsc:
                    bsc, bth, be, bn = sc, th, pe + float(de), pn + float(dn)

    tm, em, nm = bth, be, bn
    bsc = -1.0
    for dth in np.arange(-1.6, 1.61, 0.25):
        th = tm + float(dth)
        for de in range(-90, 91, 12):
            for dn in range(-90, 91, 12):
                sc = score(th, em + de, nm + dn, 20.0)
                if sc > bsc:
                    bsc, bth, be, bn = sc, th, em + float(de), nm + float(dn)

    tf, ef, nf = bth, be, bn
    bsc = -1.0
    for dth in np.arange(-0.4, 0.41, 0.08):
        th = tf + float(dth)
        for de in range(-20, 21, 2):
            for dn in range(-20, 21, 2):
                sc = score(th, ef + de, nf + dn, 10.0)
                if sc > bsc:
                    bsc, bth, be, bn = sc, th, ef + float(de), nf + float(dn)

    e, n = GR.transform_pts(lpts, cx, cy, scale_m, bth, be, bn)
    d = GR._sample_dt(dt, ox, oy, res, e, n)
    d_in = d[d < 40.0]
    med = round(float(np.median(d_in)), 2) if len(d_in) else None
    print(f"lock {sheet:>5s}: th={bth:.2f}° (dth={bth-theta0:+.2f}°) shift=({be-pe:+.0f},{bn-pn:+.0f})m sc={bsc:.3f} med={med}m (inlier={len(d_in)}/{len(d)})", flush=True)
    return {
        "sheet": sheet,
        "kind": kind_override or C.SHEETS.get(sheet, {}).get("kind", "detail"),
        "cx_px": cx,
        "cy_px": cy,
        "scale_m_per_px": scale_m,
        "px_per_ft": poly_data["px_per_ft"],
        "theta_ccw_deg": round(bth, 4),
        "theta0_deg": round(theta0, 4),
        "e0": round(be, 2),
        "n0": round(bn, 2),
        "score": round(bsc, 4),
        "med_m": med,
    }


def _sheet_centroid_utm(sheet: str, georef: dict):
    tr = georef[sheet]
    return (tr["e0"], tr["n0"])


def _parent_pt_to_utm(parent: str, px: float, py: float, georef: dict):
    tr = georef[parent]
    e, n = GR.transform_pts(np.array([[px, py]], float), tr["cx_px"], tr["cy_px"],
                            tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
    return (float(e[0]), float(n[0]))


def main():
    cal = json.load(open(os.path.join(C.WORK_DIR, "calibration.json")))
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    cousub = G.load_cousub_utm()
    minx, miny, maxx, maxy = cousub.bounds
    ref_grid = T.build_reference_grid(resolution_m=3.0, pad_m=1500.0)

    # 1. Re-lock M12 directly between M15 and M9 (south of M15, touching Bancroft line on west!)
    m15_e, m15_n = _sheet_centroid_utm("15", georef)
    m6_e, m6_n = _sheet_centroid_utm("6", georef)
    m10_e, m10_n = _sheet_centroid_utm("10", georef)
    m13_e, m13_n = _sheet_centroid_utm("13", georef)
    m14_e, m14_n = _sheet_centroid_utm("14", georef)

    # M12 center: ~2450m south of M15, ~600m east of M15 (matches Bancroft line slope ~+15°!)
    p12 = (m15_e + 550.0, m15_n - 2050.0)
    georef["12"] = GR._refine_sheet(
        "12", json.load(open(os.path.join(C.WORK_DIR, "map_12.polys.json"))),
        cal["sheets"]["12"], p12, ref_grid,
        override_theta0=15.0, search_r=900, search_step=75, dth_max=2.5,
        use_bdy=True, dt_mode="rh",
    )

    # 2. Re-lock M9 directly between M12 and M6, west of M10!
    m12_e, m12_n = _sheet_centroid_utm("12", georef)
    p9 = (m10_e - 2550.0, m10_n - 250.0)
    georef["9"] = GR._refine_sheet(
        "9", json.load(open(os.path.join(C.WORK_DIR, "map_9.polys.json"))),
        cal["sheets"]["9"], p9, ref_grid,
        override_theta0=15.0, search_r=1100, search_step=80, dth_max=2.5,
        use_bdy=True, dt_mode="rh",
    )

    # 3. Re-lock M11 right between M14 (north) and M7/M10 (west), theta ~15°!
    p11 = (m14_e + 550.0, m14_n - 2700.0)
    georef["11"] = GR._refine_sheet(
        "11", json.load(open(os.path.join(C.WORK_DIR, "map_11.polys.json"))),
        cal["sheets"]["11"], p11, ref_grid,
        override_theta0=15.0, search_r=1200, search_step=80, dth_max=3.0,
        use_bdy=False, dt_mode="rh",
    )

    # 4. Re-lock M8 (Norway Point) directly south of M11's east shore + east of M7!
    m11_e, m11_n = _sheet_centroid_utm("11", georef)
    m7_e, m7_n = _sheet_centroid_utm("7", georef)
    p8 = (m11_e + 300.0, m7_n - 100.0)
    # Lock M8 onto M11's south parcel edge + TIGER Grand Lake? Actually M11's south border touches M8!
    dt_m8 = _build_sheet_dt(["11", "7", "10"], georef, (m7_e - 1000, m7_n - 2600, m11_e + 3500, m11_n + 1500), res=3.0)
    georef["8"] = _lock_to_dt(
        "8", json.load(open(os.path.join(C.WORK_DIR, "map_8.polys.json"))),
        dt_m8, (m11_e + 200.0, m7_n + 200.0), theta0=14.8, sr=1100, step=80, dth_max=2.5, dth_step=0.5,
        kind_override="rural",
    )

    # 5. Lock M17 onto M4 + M7 Davenport Cove shoreline!
    m4_e, m4_n = _sheet_centroid_utm("4", georef)
    davenport_pt = _parent_pt_to_utm("4", 5450.0, 2100.0, georef)
    dt_17 = _build_sheet_dt(["4", "7"], georef, (davenport_pt[0] - 2000, davenport_pt[1] - 2000, davenport_pt[0] + 2000, davenport_pt[1] + 2000), res=2.0)
    georef["17"] = _lock_to_dt(
        "17", json.load(open(os.path.join(C.WORK_DIR, "map_17.polys.json"))),
        dt_17, davenport_pt, theta0=43.23, sr=750, step=50, dth_max=5.0, dth_step=1.0,
    )

    # 6. Lock M18 onto M10 Brackett Lake west shore!
    brackett_pt = _parent_pt_to_utm("10", 4350.0, 3800.0, georef)
    dt_18 = _build_sheet_dt(["10"], georef, (brackett_pt[0] - 1800, brackett_pt[1] - 2000, brackett_pt[0] + 1800, brackett_pt[1] + 2000), res=2.0)
    georef["18"] = _lock_to_dt(
        "18", json.load(open(os.path.join(C.WORK_DIR, "map_18.polys.json"))),
        dt_18, brackett_pt, theta0=15.5, sr=700, step=40, dth_max=4.0, dth_step=0.8,
    )

    # 7. Lock M19 onto M13 Longfellow Lake west shore + Route 1!
    longf_pt = _parent_pt_to_utm("13", 8050.0, 2600.0, georef)
    dt_19 = _build_sheet_dt(["13"], georef, (longf_pt[0] - 1600, longf_pt[1] - 1800, longf_pt[0] + 1600, longf_pt[1] + 1800), res=2.0)
    georef["19"] = _lock_to_dt(
        "19", json.load(open(os.path.join(C.WORK_DIR, "map_19.polys.json"))),
        dt_19, longf_pt, theta0=14.3, sr=600, step=40, dth_max=4.0, dth_step=0.8,
    )

    # 8. Lock 6 inset sub-sheets onto their parent sheet cutout zones!
    # 10_i1: Foss Cemetery Sub Div -> east shore of Brackett Lake on M10 around (8000, 1200) -> wait: south of 10-34?
    # Look at grid_10.png! Cutout road says 'TO FOSS CEMETERY SUB DIV' going down-right at (8050, 1300) into P/O 11-1!
    # Wait: the actual shoreline of Brackett Lake SE is on M10 around (7350, 3000) going SW-NE!
    foss_pt = _parent_pt_to_utm("10", 7200.0, 3600.0, georef)
    dt_10i1 = _build_sheet_dt(["10"], georef, (foss_pt[0] - 1800, foss_pt[1] - 2000, foss_pt[0] + 1800, foss_pt[1] + 2000), res=2.0)
    georef["10_i1"] = _lock_to_dt(
        "10_i1", json.load(open(os.path.join(C.WORK_DIR, "map_10_i1.polys.json"))),
        dt_10i1, foss_pt, theta0=15.0, sr=1100, step=60, dth_max=8.0, dth_step=1.5, kind_override="detail",
    )

    # 11_i1: Little River Cove -> M11 cutout box around (2550, 5400)!
    lrc_pt = _parent_pt_to_utm("11", 2550.0, 5400.0, georef)
    dt_11i1 = _build_sheet_dt(["11"], georef, (lrc_pt[0] - 1600, lrc_pt[1] - 1800, lrc_pt[0] + 1600, lrc_pt[1] + 1800), res=2.0)
    georef["11_i1"] = _lock_to_dt(
        "11_i1", json.load(open(os.path.join(C.WORK_DIR, "map_11_i1.polys.json"))),
        dt_11i1, lrc_pt, theta0=15.0, sr=750, step=45, dth_max=8.0, dth_step=1.5, kind_override="detail",
    )

    # 14_i1: G.P. Cedar Point Sub Div -> M14 cutout box around (8850, 3550)!
    cp_pt = _parent_pt_to_utm("14", 8850.0, 3550.0, georef)
    dt_14i1 = _build_sheet_dt(["14"], georef, (cp_pt[0] - 1200, cp_pt[1] - 1200, cp_pt[0] + 1200, cp_pt[1] + 1200), res=2.0)
    georef["14_i1"] = _lock_to_dt(
        "14_i1", json.load(open(os.path.join(C.WORK_DIR, "map_14_i1.polys.json"))),
        dt_14i1, cp_pt, theta0=15.5, sr=550, step=35, dth_max=8.0, dth_step=1.5, kind_override="detail",
    )

    # 19_i1: G.P. Deering Lake Sub Div (lots 21-29) -> M13 east shore cutout 'SEE INSET #1 MAP 19' around (8900, 4800)!
    dl1_pt = _parent_pt_to_utm("13", 8950.0, 4700.0, georef)
    dt_19i1 = _build_sheet_dt(["13"], georef, (dl1_pt[0] - 1200, dl1_pt[1] - 1200, dl1_pt[0] + 1200, dl1_pt[1] + 1200), res=2.0)
    georef["19_i1"] = _lock_to_dt(
        "19_i1", json.load(open(os.path.join(C.WORK_DIR, "map_19_i1.polys.json"))),
        dt_19i1, dl1_pt, theta0=14.3, sr=600, step=35, dth_max=10.0, dth_step=2.0, kind_override="detail",
    )

    # 19_i2: Lakeville Shores (lots 30-36) -> M13 NE shore 'SEE INSET #2 MAP 19' around (7800, 2600)!
    dl2_pt = _parent_pt_to_utm("13", 7800.0, 2600.0, georef)
    dt_19i2 = _build_sheet_dt(["13"], georef, (dl2_pt[0] - 1200, dl2_pt[1] - 1200, dl2_pt[0] + 1200, dl2_pt[1] + 1200), res=2.0)
    georef["19_i2"] = _lock_to_dt(
        "19_i2", json.load(open(os.path.join(C.WORK_DIR, "map_19_i2.polys.json"))),
        dt_19i2, dl2_pt, theta0=14.3, sr=750, step=40, dth_max=10.0, dth_step=2.0, kind_override="detail",
    )

    # 19_i3: Deering Lake Acres (P/O 13-25A/B/C lots 1-8) -> M13 SE 'SEE INSET #3 MAP 19' around (8750, 5600)!
    dl3_pt = _parent_pt_to_utm("13", 8750.0, 5500.0, georef)
    dt_19i3 = _build_sheet_dt(["13"], georef, (dl3_pt[0] - 1200, dl3_pt[1] - 1200, dl3_pt[0] + 1200, dl3_pt[1] + 1200), res=2.0)
    georef["19_i3"] = _lock_to_dt(
        "19_i3", json.load(open(os.path.join(C.WORK_DIR, "map_19_i3.polys.json"))),
        dt_19i3, dl3_pt, theta0=14.3, sr=600, step=35, dth_max=10.0, dth_step=2.0, kind_override="detail",
    )

    out_path = os.path.join(C.WORK_DIR, "georef.json")
    with open(out_path, "w") as f:
        json.dump(georef, f, indent=2)
    print(f"Saved {out_path}")

    # Render full QA overlay including all 6 insets!
    roads = G.load_edges_utm("road")
    hydro = G.load_edges_utm("hydro")
    pad = 450.0
    bminx, bminy, bmaxx, bmaxy = minx - pad, miny - pad, maxx + pad, maxy + pad
    width = 2400
    sc = width / (bmaxx - bminx)
    height = int(round((bmaxy - bminy) * sc))
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    def to_px(xy):
        arr = np.asarray(xy, dtype=np.float64)
        px = np.round((arr[:, 0] - bminx) * sc).astype(np.int32)
        py = np.round((bmaxy - arr[:, 1]) * sc).astype(np.int32)
        return np.column_stack([px, py])

    all_s = C.ALL_SHEETS + ["10_i1", "11_i1", "14_i1", "19_i1", "19_i2", "19_i3"]
    palette = [
        (215, 165, 165), (165, 215, 165), (165, 185, 230), (230, 210, 150),
        (215, 170, 220), (155, 215, 215), (235, 185, 155), (185, 225, 190),
        (195, 185, 225), (230, 230, 160), (180, 210, 235), (225, 195, 195),
        (195, 235, 205), (235, 205, 215), (180, 215, 240), (225, 220, 180),
        (80, 235, 255), (80, 180, 255), (100, 250, 175), (250, 165, 255),
        (0, 165, 255), (0, 200, 255), (255, 120, 0), (255, 0, 180), (180, 0, 255), (0, 220, 120),
    ]
    for i, s in enumerate(all_s):
        if s not in georef:
            continue
        data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        tr = georef[s]
        col = palette[i % len(palette)]
        for p in data["parcels"]:
            e, n = GR.transform_pts(np.asarray(p["rings"][0], float), tr["cx_px"], tr["cy_px"],
                                    tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
            pts = to_px(np.column_stack([e, n]))
            cv2.fillPoly(canvas, [pts], col)
            for hr in p["rings"][1:]:
                he, hn = GR.transform_pts(np.asarray(hr, float), tr["cx_px"], tr["cy_px"],
                                        tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
                cv2.fillPoly(canvas, [to_px(np.column_stack([he, hn]))], (255, 255, 255))
            cv2.polylines(canvas, [pts], True, (60, 60, 60), 1)
    for _, ln in roads:
        for part in (ln.geoms if hasattr(ln, "geoms") else [ln]):
            cv2.polylines(canvas, [to_px(part.coords)], False, (220, 50, 20), 2)
    for _, ln in hydro:
        for part in (ln.geoms if hasattr(ln, "geoms") else [ln]):
            cv2.polylines(canvas, [to_px(part.coords)], False, (200, 150, 0), 1)
    cv2.polylines(canvas, [to_px(cousub.exterior.coords)], True, (0, 0, 230), 3)
    for s in C.ALL_SHEETS:
        if s in georef:
            p = to_px([[georef[s]["e0"], georef[s]["n0"]]])[0]
            cv2.putText(canvas, f"M{s}", (int(p[0]) - 22, int(p[1]) + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 4)
            cv2.putText(canvas, f"M{s}", (int(p[0]) - 22, int(p[1]) + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    cv2.imwrite(os.path.join(C.QA_DIR, "georef_full.png"), canvas)
    print("Saved updated qa/weston/georef_full.png")


if __name__ == "__main__":
    main()
