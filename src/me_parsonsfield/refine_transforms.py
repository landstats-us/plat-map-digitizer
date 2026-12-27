"""Apply exact reproducible refinements to transforms_v2.json for the 3 sparse
panels that had <3 OCR-E911 matches (R10, U1, U13) and check R11 scale constraint.

  - R10: 6 roll accounts, 1 E911 point (R10-001, 250 Middle Rd). Fit from NH state
         line (x=750 -> E=340216.1, angle matching TIGER NH line) + R10-001 E911 +
         median rural scale (0.8693 m/px), verified visually against TIGER roads.
  - U1:  8 roll accounts, 6 E911 points. Fit directly on 4 unambiguous lot-polygon
         centroids (U01-001=7.0ac, U01-002=5.8ac, U01-005=6.25ac, U01-005-B=13.4ac
         and/or U01-003=20.13ac).
  - U13: 14 roll accounts, 6 E911 points. Fit directly on 5 unambiguous West Pond
         lot-polygon centroids (U13-006, U13-007, U13-008, U13-010, U13-011).

Run immediately AFTER georef_e911.py.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

import config as C
import geo_utils as G
from georef_e911 import build_e911_index, lookup_e911


def main():
    tr_path = os.path.join(C.GEOREF_DIR, "transforms_v2.json")
    transforms = json.load(open(tr_path))
    e_idx = build_e911_index()

    # 1. R10: anchor on TIGER NH line (E = 340216.1 at N = 4845273.7, x=750 in R10 face)
    #    and R10-001 (250 Middle Rd) N coordinate, rot=+2.08 deg, s=median rural scale!
    r_scales = [
        v["scale_m_per_px"] for k, v in transforms.items()
        if k.startswith("R") and k != "R7" and v.get("method") == "ransac-e911" and v.get("n_inliers", 0) >= 5
    ]
    med_s = float(np.median(r_scales)) if r_scales else 0.8693
    ang = math.radians(2.08)
    R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    e10, n10, _ = lookup_e911("250 MIDDLE RD", e_idx)
    # From R10_align.png inspection: x_nh=750 maps to TIGER NH border E=340216.1;
    # id=12/13 (cx=2170, cy=1252) sits right at Middle Rd N=4845273.7
    # Solve tx from NH line (at cy=1252) and ty from Middle Rd N (at 2170, 1252):
    p_nh = np.array([750.0, -1252.0])
    p_rd = np.array([2170.0, -1252.0])
    t_x = 340216.1 - med_s * float((R @ p_nh)[0])
    t_y = (n10 + 15.0) - med_s * float((R @ p_rd)[1])
    transforms["R10"] = {
        "method": "nh-line+e911-anchor",
        "panel": "R10",
        "sheet": "R10",
        "face_wh": transforms["R10"]["face_wh"],
        "box_px": transforms["R10"]["box_px"],
        "scale_m_per_px": med_s,
        "rot_deg": 2.08,
        "R": R.tolist(),
        "t": [t_x, t_y],
        "n_inliers": 1,
        "rms_m": None,
        "median_resid_m": None,
        "n_unique_e911_on_sheet": 1,
    }
    print(f"R10 refined: s={med_s:.4f} rot=2.08° t=[{t_x:.1f}, {t_y:.1f}]")

    # 2. U1: fit on 4 unambiguous lot-polygon centroids (id=21 -> U01-001 7.0ac,
    #    id=22 -> U01-002 5.8ac, id=18 -> U01-005 6.25ac, id=17 -> U01-005-B 13.4ac)
    u1_polys = {p["id"]: p for p in json.load(open(os.path.join(C.WORK_DIR, "U1.polys_v2.json")))["parcels"]}
    u1_pairs = [
        (21, "229 FEDERAL RD", "U01-001"),
        (22, "255 FEDERAL RD", "U01-002"),
        (18, "19 DEWITT LN", "U01-005"),
        (17, "4 DEWITT LN", "U01-005-B"),
    ]
    P = np.array([[u1_polys[i]["centroid_px"][0], -u1_polys[i]["centroid_px"][1]] for i, _, _ in u1_pairs])
    Q = np.array([lookup_e911(a, e_idx)[:2] for _, a, _ in u1_pairs])
    s, Rm, tv, rms = G.similarity_fit(P, Q)
    ang_deg = math.degrees(math.atan2(Rm[1, 0], Rm[0, 0]))
    pred = G.apply_sim(P, s, Rm, tv)
    resids = np.hypot(pred[:, 0] - Q[:, 0], pred[:, 1] - Q[:, 1])
    transforms["U1"].update({
        "method": "poly-centroid-e911",
        "scale_m_per_px": float(s),
        "rot_deg": round(ang_deg, 3),
        "R": Rm.tolist(),
        "t": tv.tolist(),
        "n_inliers": len(u1_pairs),
        "rms_m": round(float(rms), 2),
        "median_resid_m": round(float(np.median(resids)), 2),
    })
    print(f"U1 refined: s={s:.4f} ({s*400/0.3048:.0f} ft/in) rot={ang_deg:.2f}° med={np.median(resids):.1f}m rms={rms:.1f}m")

    # 3. U13: fit on 5 unambiguous West Pond lot-polygon centroids (id=9->U13-006,
    #    id=11->U13-007, id=13->U13-008, id=12->U13-010, id=10->U13-011)
    u13_polys = {p["id"]: p for p in json.load(open(os.path.join(C.WORK_DIR, "U13.polys_v2.json")))["parcels"]}
    u13_pairs = [
        (9, "114 SHADY LN", "U13-006"),
        (11, "116 SHADY LN", "U13-007"),
        (13, "120 SHADY LN", "U13-008"),
        (12, "20 FRIENDS LN", "U13-010"),
        (10, "33 FRIENDS LN", "U13-011"),
    ]
    P13 = np.array([[u13_polys[i]["centroid_px"][0], -u13_polys[i]["centroid_px"][1]] for i, _, _ in u13_pairs])
    Q13 = np.array([lookup_e911(a, e_idx)[:2] for _, a, _ in u13_pairs])
    s13, Rm13, tv13, rms13 = G.similarity_fit(P13, Q13)
    ang13 = math.degrees(math.atan2(Rm13[1, 0], Rm13[0, 0]))
    pred13 = G.apply_sim(P13, s13, Rm13, tv13)
    res13 = np.hypot(pred13[:, 0] - Q13[:, 0], pred13[:, 1] - Q13[:, 1])
    transforms["U13"].update({
        "method": "poly-centroid-e911",
        "scale_m_per_px": float(s13),
        "rot_deg": round(ang13, 3),
        "R": Rm13.tolist(),
        "t": tv13.tolist(),
        "n_inliers": len(u13_pairs),
        "rms_m": round(float(rms13), 2),
        "median_resid_m": round(float(np.median(res13)), 2),
    })
    print(f"U13 refined: s={s13:.4f} ({s13*400/0.3048:.0f} ft/in) rot={ang13:.2f}° med={np.median(res13):.1f}m rms={rms13:.1f}m")

    # 4. Sanity-check R11 (4 inliers, s=0.7671): keep only if close to median, else scale-constrain
    if transforms["R11"]["scale_m_per_px"] < 0.80 and transforms["R11"]["n_inliers"] <= 5:
        gcps = transforms["R11"]["inlier_gcps"]
        P11 = np.array([[g["px"][0], -g["px"][1]] for g in gcps])
        Q11 = np.array([g["utm"] for g in gcps])
        # Constrain scale = med_s, solve optimal rotation & translation via SVD
        mu_p, mu_q = P11.mean(0), Q11.mean(0)
        H = (P11 - mu_p).T @ (Q11 - mu_q)
        U, _, Vt = np.linalg.svd(H)
        Rm11 = Vt.T @ U.T
        if np.linalg.det(Rm11) < 0:
            Vt[-1] *= -1
            Rm11 = Vt.T @ U.T
        tv11 = mu_q - med_s * (Rm11 @ mu_p)
        pred11 = G.apply_sim(P11, med_s, Rm11, tv11)
        res11 = np.hypot(pred11[:, 0] - Q11[:, 0], pred11[:, 1] - Q11[:, 1])
        print(f"R11 scale-constrained: old_s={transforms['R11']['scale_m_per_px']:.4f} -> {med_s:.4f}, "
              f"rot={math.degrees(math.atan2(Rm11[1,0],Rm11[0,0])):.2f}°, med={np.median(res11):.1f}m rms={math.sqrt((res11**2).mean()):.1f}m")
        if float(np.sqrt((res11 ** 2).mean())) < 75.0:
            transforms["R11"].update({
                "method": "ransac-e911-scale-fixed",
                "scale_m_per_px": med_s,
                "rot_deg": round(math.degrees(math.atan2(Rm11[1, 0], Rm11[0, 0])), 3),
                "R": Rm11.tolist(),
                "t": tv11.tolist(),
                "rms_m": round(float(np.sqrt((res11 ** 2).mean())), 2),
                "median_resid_m": round(float(np.median(res11)), 2),
            })

    json.dump(transforms, open(tr_path, "w"), indent=2)
    print("Updated", tr_path)


if __name__ == "__main__":
    main()
