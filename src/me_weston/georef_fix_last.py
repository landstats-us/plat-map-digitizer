"""Final surgical georef lock for M9, M18, 10_i1, 19_i1, 19_i2, 19_i3,
plus visual detail zooms (qa/weston/georef_details.png) and updated qa/weston/georef_full.png.
"""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
import config as C
import geo_utils as G
import georeference as GR
import georef_refine as GF


def main():
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    cousub = G.load_cousub_utm()
    minx, miny, maxx, maxy = cousub.bounds

    # 1. M9: lock directly onto M6 + M10 + M12 parcel lines!
    # Look at M9's right-side P/O 10-12/11/10/7/4/1A and bottom P/O 6-10:
    # M10 west edge sits at M10 px=(1600, 3500) -> M9 right edge (9100, 4200)!
    m10_w = GF._parent_pt_to_utm("10", 2000.0, 3600.0, georef)
    m6_n = GF._parent_pt_to_utm("6", 5200.0, 1200.0, georef)
    # Place M9 center (~1050m west of M10 west edge, ~700m north of M6 north edge)
    p9 = (m10_w[0] - 900.0, m6_n[1] + 900.0)
    dt_9 = GF._build_sheet_dt(["6", "10", "12"], georef, (minx - 300, miny, maxx, maxy), res=3.0)
    georef["9"] = GF._lock_to_dt(
        "9", json.load(open(os.path.join(C.WORK_DIR, "map_9.polys.json"))),
        dt_9, p9, theta0=15.2, sr=900, step=60, dth_max=2.0, dth_step=0.5, kind_override="rural",
    )

    # 2. M18: lock tightly onto M10's Brackett Lake west shoreline (px ~ 4400, 4400)
    m10_shore = GF._parent_pt_to_utm("10", 4350.0, 4500.0, georef)
    dt_18 = GF._build_sheet_dt(["10"], georef, (m10_shore[0] - 1200, m10_shore[1] - 1500, m10_shore[0] + 1200, m10_shore[1] + 1500), res=2.0)
    georef["18"] = GF._lock_to_dt(
        "18", json.load(open(os.path.join(C.WORK_DIR, "map_18.polys.json"))),
        dt_18, (m10_shore[0] - 150.0, m10_shore[1] + 100.0), theta0=15.5, sr=360, step=30, dth_max=2.5, dth_step=0.5,
    )

    # 3. 10_i1 (Foss Cemetery Sub Div, lots 35-50): M13 callout says 'SEE INSET #1 MAP 10 FOSS CEM SUB DIV' at M13 (8150, 6250)
    m13_foss = GF._parent_pt_to_utm("13", 8150.0, 6250.0, georef)
    dt_10i1 = GF._build_sheet_dt(["10", "13"], georef, (m13_foss[0] - 1200, m13_foss[1] - 1200, m13_foss[0] + 1200, m13_foss[1] + 1200), res=2.0)
    georef["10_i1"] = GF._lock_to_dt(
        "10_i1", json.load(open(os.path.join(C.WORK_DIR, "map_10_i1.polys.json"))),
        dt_10i1, m13_foss, theta0=15.0, sr=480, step=30, dth_max=4.0, dth_step=1.0, kind_override="detail",
    )

    # 4. 19_i2 (Lakeville Shores, lots 30-36, #64-#126 Little River Cove): M13 (8200, 3450)
    m13_i2 = GF._parent_pt_to_utm("13", 8150.0, 3400.0, georef)
    dt_13 = GF._build_sheet_dt(["13", "19"], georef, (m13_i2[0] - 1200, m13_i2[1] - 1800, m13_i2[0] + 1500, m13_i2[1] + 1500), res=2.0)
    georef["19_i2"] = GF._lock_to_dt(
        "19_i2", json.load(open(os.path.join(C.WORK_DIR, "map_19_i2.polys.json"))),
        dt_13, m13_i2, theta0=14.3, sr=350, step=25, dth_max=4.0, dth_step=1.0, kind_override="detail",
    )

    # 5. 19_i1 (G.P. Deering Lake Sub Div, lots 21-29, #132-#198 Little River Cove): just south of 19_i2 along M13 (8500, 4150)
    m13_i1 = GF._parent_pt_to_utm("13", 8500.0, 4150.0, georef)
    georef["19_i1"] = GF._lock_to_dt(
        "19_i1", json.load(open(os.path.join(C.WORK_DIR, "map_19_i1.polys.json"))),
        dt_13, m13_i1, theta0=14.3, sr=400, step=25, dth_max=4.0, dth_step=1.0, kind_override="detail",
    )

    # 6. 19_i3 (Deering Lake Acres, P/O 13-25A/B/C lots 1-8, #212+ Little River Cove): M13 (8850, 4950)
    m13_i3 = GF._parent_pt_to_utm("13", 8850.0, 4950.0, georef)
    georef["19_i3"] = GF._lock_to_dt(
        "19_i3", json.load(open(os.path.join(C.WORK_DIR, "map_19_i3.polys.json"))),
        dt_13, m13_i3, theta0=14.3, sr=420, step=25, dth_max=4.0, dth_step=1.0, kind_override="detail",
    )

    out_path = os.path.join(C.WORK_DIR, "georef.json")
    with open(out_path, "w") as f:
        json.dump(georef, f, indent=2)

    # Render full + detail 2x2 QA zoom!
    roads = G.load_edges_utm("road")
    hydro = G.load_edges_utm("hydro")
    all_s = C.ALL_SHEETS + ["10_i1", "11_i1", "14_i1", "19_i1", "19_i2", "19_i3"]
    palette = [
        (215, 165, 165), (165, 215, 165), (165, 185, 230), (230, 210, 150),
        (215, 170, 220), (155, 215, 215), (235, 185, 155), (185, 225, 190),
        (195, 185, 225), (230, 230, 160), (180, 210, 235), (225, 195, 195),
        (195, 235, 205), (235, 205, 215), (180, 215, 240), (225, 220, 180),
        (80, 235, 255), (80, 180, 255), (100, 250, 175), (250, 165, 255),
        (0, 165, 255), (0, 200, 255), (255, 120, 0), (255, 0, 180), (180, 0, 255), (0, 220, 120),
    ]

    def draw(bounds, width=2400, title=None):
        bminx, bminy, bmaxx, bmaxy = bounds
        sc = width / (bmaxx - bminx)
        height = int(round((bmaxy - bminy) * sc))
        canvas = np.full((height, width, 3), 255, dtype=np.uint8)

        def to_px(xy):
            arr = np.asarray(xy, dtype=np.float64)
            return np.column_stack([
                np.round((arr[:, 0] - bminx) * sc).astype(np.int32),
                np.round((bmaxy - arr[:, 1]) * sc).astype(np.int32),
            ])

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
        for s in (C.ALL_SHEETS if title is None else all_s):
            if s in georef:
                p = to_px([[georef[s]["e0"], georef[s]["n0"]]])[0]
                if 0 <= p[0] < width and 0 <= p[1] < height:
                    cv2.putText(canvas, s, (int(p[0]) - 22, int(p[1]) + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 4)
                    cv2.putText(canvas, s, (int(p[0]) - 22, int(p[1]) + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
        if title:
            cv2.rectangle(canvas, (0, 0), (360, 42), (255, 255, 255), -1)
            cv2.putText(canvas, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 220), 2)
        return canvas

    pad = 450.0
    cv2.imwrite(os.path.join(C.QA_DIR, "georef_full.png"), draw((minx - pad, miny - pad, maxx + pad, maxy + pad), 2400))

    # Detail zoom panels
    e13, n13 = m13_i1
    e18, n18 = m10_shore
    d17 = GF._parent_pt_to_utm("4", 5450.0, 2100.0, georef)
    e13a, n13a = georef["13A"]["e0"], georef["13A"]["n0"]
    panels = [
        draw((e13 - 1000, n13 - 1200, e13 + 1200, n13 + 1200), 900, "M13/M19/Insets"),
        draw((e18 - 1000, n18 - 1100, e18 + 1200, n18 + 1100), 900, "M10/M18 Brackett"),
        draw((d17[0] - 1000, d17[1] - 1000, d17[0] + 1000, d17[1] + 1000), 900, "M4/M7/M17 Davenport"),
        draw((e13a - 1100, n13a - 1000, e13a + 1100, n13a + 1000), 900, "M13A Faulkner"),
    ]
    panels = [cv2.resize(p, (900, 900)) for p in panels]
    grid = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
    cv2.imwrite(os.path.join(C.QA_DIR, "georef_details.png"), grid)
    print("Saved qa/weston/georef_full.png and qa/weston/georef_details.png")


if __name__ == "__main__":
    main()
