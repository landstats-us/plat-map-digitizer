"""Fast re-fit of edge/outlier sheets (1, 2, 3, 4, 5, 7, 10, 14) strictly against
TIGER features INSIDE cousub.buffer(120 m) and bounded tightly to their Sewall
grid predictions derived from the locked anchor sheets (6, 8, 9, 11, 12, 13, 15).
Also updates fit.json and qa/leeds/georef_fit.png.
"""
from __future__ import annotations
import json, os
import numpy as np
import cv2
cv2.setNumThreads(1)
from shapely.geometry import Point
import config as C
import georeference as GR
import sheet_layout as L

KEEP_LOCKED = {"6", "8", "9", "11", "12", "13", "15"}


def filter_tiger_in_town(tiger, pad_m=150.0):
    cou_buf = tiger["cou"].buffer(pad_m)
    from shapely.prepared import prep
    pc = prep(cou_buf)
    wx, wy, wt = tiger["wx"], tiger["wy"], tiger["wt"]
    # Fast bbox check then prepared contains
    keep = np.array([pc.contains(Point(x, y)) for x, y in zip(wx, wy)], dtype=bool)
    out = dict(tiger)
    out["wx"] = wx[keep]
    out["wy"] = wy[keep]
    out["wt"] = wt[keep]
    out["wx_c"] = out["wx"][::4]
    out["wy_c"] = out["wy"][::4]
    out["wt_c"] = out["wt"][::4]
    out["wx_m"] = out["wx"][::2]
    out["wy_m"] = out["wy"][::2]
    out["wt_m"] = out["wt"][::2]
    print(f"Filtered TIGER points inside cousub+{pad_m:.0f}m: {len(out['wx'])}/{len(wx)}", flush=True)
    return out


def refine_bounded(sh_data, tiger_in, prior_xy, g_sp=1.000, g_th=-0.5, search_xy=650, step_c=100):
    px0, py0 = float(prior_xy[0]), float(prior_xy[1])
    best = (999.0,)
    # Coarse pass — widened theta [-3.2, +2.0] (M10 true rot is -2.06 deg!) and
    # unbiased nominal scale prior 1.000 (M10 is 0.987, M14 is ~1.001, NOT 1.015!).
    for th in [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0]:
        for s in [0.97, 0.99, 1.00, 1.015, 1.03]:
            for dx in range(-search_xy, search_xy + 1, step_c):
                for dy in range(-search_xy, search_xy + 1, step_c):
                    md, hr, n, _ = GR._eval_sheet(sh_data, tiger_in, px0 + dx, py0 + dy, s, th, tier="coarse")
                    if n < 30:
                        continue
                    # gentle prior toward grid prediction & nominal scale/theta
                    val = md + 1.2 * abs(th - g_th) + 90.0 * abs(s - g_sp) + 0.008 * np.hypot(dx, dy)
                    if val < best[0]:
                        best = (val, md, px0 + dx, py0 + dy, s, th, hr, n)
    _, _, bcx, bcy, bs, bth, _, _ = best
    # Medium pass
    best = (999.0,)
    for th in np.arange(bth - 0.8, bth + 0.81, 0.4):
        for s in np.arange(max(0.97, bs - 0.025), min(1.03, bs + 0.026), 0.01):
            for dx in range(-120, 121, 30):
                for dy in range(-120, 121, 30):
                    md, hr, n, _ = GR._eval_sheet(sh_data, tiger_in, bcx + dx, bcy + dy, s, th, tier="mid")
                    val = md + 1.2 * abs(th - g_th) + 90.0 * abs(s - g_sp)
                    if val < best[0]:
                        best = (val, md, bcx + dx, bcy + dy, s, th, hr, n)
    _, _, bcx, bcy, bs, bth, _, _ = best
    # Fine pass (full TIGER points in town)
    best = (999.0,)
    for th in np.arange(bth - 0.4, bth + 0.41, 0.2):
        for s in np.arange(max(0.97, bs - 0.01), min(1.03, bs + 0.011), 0.005):
            for dx in range(-30, 31, 10):
                for dy in range(-30, 31, 10):
                    md, hr, n, _ = GR._eval_sheet(sh_data, tiger_in, bcx + dx, bcy + dy, s, th, tier="full")
                    val = md + 1.0 * abs(th - g_th) + 80.0 * abs(s - g_sp)
                    if val < best[0]:
                        best = (val, md, bcx + dx, bcy + dy, s, th, hr, n)
    _, md, cx, cy, s, th, hr, n = best
    tr = GR._make_transform(sh_data, cx, cy, s, th)
    tr["mean_d_m"] = round(md, 2)
    tr["hit_30m_pct"] = round(hr * 100, 1)
    tr["n_tiger_pts"] = int(n)
    print(f"  REFINED Sheet {sh_data['sheet']:>2}: mean_d={md:5.1f}m  hit@30m={hr*100:4.1f}%  "
          f"center=({cx:.0f},{cy:.0f}) (prior {px0:.0f},{py0:.0f}, d={cx-px0:+.0f},{cy-py0:+.0f})  "
          f"s={s:.3f}  th={th:+.2f}deg  n={n}", flush=True)
    return tr


def main():
    fit_path = os.path.join(C.GEOREF_DIR, "fit.json")
    fit = json.load(open(fit_path))
    transforms = dict(fit["sheets"])

    tiger = GR._load_tiger_ref()
    tiger_in = filter_tiger_in_town(tiger, pad_m=150.0)
    sheets_data = {s: GR._sheet_ink_dt(s) for s in C.SHEETS}

    # Estimate exact grid basis from locked base sheets
    locked_base = ["6", "8", "11", "12", "13"]
    A = np.array([[L.col_row(s)[0], L.col_row(s)[1], 1.0] for s in locked_base])
    B = np.array([transforms[s]["center_utm"] for s in locked_base])
    coef, _, _, _ = np.linalg.lstsq(A, B, rcond=None)

    # Explicit priors from grid basis (and visually verified town-edge constraints)
    priors = {}
    for s in C.BASE_SHEETS:
        c, r = L.col_row(s)
        priors[s] = (np.array([c, r, 1.0]) @ coef).tolist()

    # Tweak Sheet 10 slightly west so the Wayne line & south shore of lake are centered inside town
    # (east edge of 10 sits on Monmouth/Wayne ~414293; half-width ~2200 -> center ~413000, y ~4905900)
    priors["10"] = [413100.0, 4905900.0]
    # Sheet 4 & 7: east edge sits on Monmouth line (~414293 -> center ~413200-413800)
    # Sheet 14: north edge sits on Livermore Falls (~4913746 -> center ~4912300)
    priors["14"] = [410600.0, 4912350.0]
    # Sheet 1: south tip triangle (Wales/Greene/Monmouth) — center inside town ~ (411900, 4897000)
    priors["1"] = [411900.0, 4897000.0]
    # Sheet 2: SW corner along Androscoggin River (~405600, 4899900)
    priors["2"] = [405800.0, 4899800.0]
    # Sheet 5: W edge along Androscoggin River between 2 and 8 (~405850, 4902900)
    priors["5"] = [405850.0, 4902950.0]
    # Sheet 7: E edge along Monmouth between 4 and 10 (~413600, 4903100)
    priors["7"] = [413600.0, 4903100.0]

    for s in ["1", "2", "3", "4", "5", "7", "10", "14"]:
        transforms[s] = refine_bounded(sheets_data[s], tiger_in, priors[s], g_sp=1.000, g_th=-0.5, search_xy=650, step_c=130)

    # Re-evaluate locked sheets against IN-TOWN TIGER for clean reporting
    for s in sorted(KEEP_LOCKED, key=int):
        tr = transforms[s]
        md, hr, n, _ = GR._eval_sheet(sheets_data[s], tiger_in, tr["center_utm"][0], tr["center_utm"][1],
                                      tr["scale"], tr["theta_deg"], tier="full")
        tr["mean_d_m"] = round(md, 2)
        tr["hit_30m_pct"] = round(hr * 100, 1)
        tr["n_tiger_pts"] = int(n)
        print(f"  LOCKED  Sheet {s:>2}: mean_d={md:5.1f}m  hit@30m={hr*100:4.1f}%  center=({tr['center_utm'][0]:.0f},{tr['center_utm'][1]:.0f})  s={tr['scale']:.3f}  th={tr['theta_deg']:+.2f}deg", flush=True)

    ds = [tr["mean_d_m"] for tr in transforms.values()]
    hrs = [tr["hit_30m_pct"] for tr in transforms.values()]
    fit["method"] = "tiger_in_town_chamfer_grid_plus_map15_inset"
    fit["scale_parcel"] = round(float(np.median([transforms[s]["scale"] for s in C.BASE_SHEETS])), 5)
    fit["scale_ft_per_in"] = round(float(np.median([transforms[s]["scale_ft_per_in"] for s in C.BASE_SHEETS])), 1)
    fit["theta_deg"] = round(float(np.median([transforms[s]["theta_deg"] for s in C.BASE_SHEETS])), 2)
    fit["mean_chamfer_m"] = round(float(np.mean(ds)), 1)
    fit["median_chamfer_m"] = round(float(np.median(ds)), 1)
    fit["mean_hit_30m_pct"] = round(float(np.mean(hrs)), 1)
    fit["centers_utm"] = {s: transforms[s]["center_utm"] for s in C.SHEETS}
    fit["sheets"] = transforms
    json.dump(fit, open(fit_path, "w"), indent=2)
    GR.render_qa(sheets_data, transforms, tiger)
    print(f"DONE refined georef: median chamfer={fit['median_chamfer_m']}m, mean hit@30m={fit['mean_hit_30m_pct']}%", flush=True)


if __name__ == "__main__":
    main()
