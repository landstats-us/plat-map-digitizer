"""Stage 5: place every rural sheet in one georeferenced (UTM) frame.

No GCPs and no coordinate ticks on these O'Donnell sheets, so placement is:
  1. PRIOR layout - each R sheet's centre = its Index-label position (index_layout.py)
     expressed in the town's axis-aligned UTM bbox. Sheets sit N-up at their TRUE plot
     scale (1in=500ft from /Measure -> ft_per_px), so intra-sheet geometry / areas are
     correct.
  2. GLOBAL POSE - a single rotation theta (the compilation's skew from UTM grid north)
     + translation, solved by maximising the count of SETTLED lots (<= FIT_MAX_LOT_AC)
     whose centroids land inside the cousub LAND mask. This is robust to the lopsided
     neighbour-town content each sheet draws past the town line (an overlap/IoU
     objective would be fooled by it; a settled-lot inside-count is not).

Output: data/livermore/georef/placement.json  (per-sheet center_utm, theta_deg,
ft_per_px, anchor_m) + qa/livermore/georef_fit.png.
"""
from __future__ import annotations
import json, os
import numpy as np
import cv2
import config as C
import geo_utils as G
import index_layout as IL

FIT_RES_M = 30.0
FIT_MAX_LOT_AC = 150.0                 # "settled" lot ceiling for the inside-count
TH_RANGE = np.arange(-28.0, 12.01, 1.0)
T_RANGE = np.arange(-1500, 1501, 250)


def _polys(s):
    return json.load(open(os.path.join(C.WORK_DIR, f"{s}.polys.json")))


def rot(td):
    c, s = np.cos(np.radians(td)), np.sin(np.radians(td))
    return np.array([[c, -s], [s, c]])


def land_mask(land, res=FIT_RES_M, pad=2500.0):
    minx, miny, maxx, maxy = land.bounds
    minx -= pad; miny -= pad; maxx += pad; maxy += pad
    W = int((maxx - minx) / res) + 1
    H = int((maxy - miny) / res) + 1
    m = np.zeros((H, W), np.uint8)

    def topx(coords):
        a = np.asarray(coords, float)
        return np.column_stack([(a[:, 0] - minx) / res, (maxy - a[:, 1]) / res]).astype(np.int32)
    for pg in (land.geoms if land.geom_type == "MultiPolygon" else [land]):
        if pg.geom_type != "Polygon":
            continue
        cv2.fillPoly(m, [topx(pg.exterior.coords)], 1)
        for h in pg.interiors:
            cv2.fillPoly(m, [topx(h.coords)], 0)
    return m, (minx, miny, maxx, maxy, res, W, H)


def prior_centre(s, bbox):
    fx, fy = IL.INDEX_LABEL_FRAC[s]
    return np.array([bbox[0] + fx * (bbox[2] - bbox[0]),
                     bbox[3] - fy * (bbox[3] - bbox[1])])


def townframe_points(sheets, bbox):
    """All settled-lot centroids in the axis-aligned town frame (N-up), plus the layout
    centroid used as the rotation pivot."""
    P, sid = [], []
    centres = {}
    for s in sheets:
        m = _polys(s); H = m["face_wh"][1]; ftpx = m["ft_per_px"]
        c0 = prior_centre(s, bbox); centres[s] = c0
        anchor = G.parcel_anchor_m(m)
        for p in m["parcels"]:
            if p["area_acres_scale"] > FIT_MAX_LOT_AC:
                continue
            cx, cy = p["centroid_px"]
            pm = np.array([cx * ftpx * C.M_PER_FT, (H - cy) * ftpx * C.M_PER_FT])
            P.append((pm - anchor) + c0); sid.append(s)
    return np.asarray(P, float), sid, centres


def inside_count(U, mask, mg):
    minx, miny, maxx, maxy, res, W, H = mg
    xs = ((U[:, 0] - minx) / res).astype(np.int32)
    ys = ((maxy - U[:, 1]) / res).astype(np.int32)
    ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    c = np.zeros(len(U), bool)
    c[ok] = mask[ys[ok], xs[ok]] > 0
    return int(c.sum())


def fit_pose(P, pivot, mask, mg):
    best = None
    for td in TH_RANGE:
        R = rot(td)
        base = (R @ (P - pivot).T).T + pivot
        for dx in T_RANGE:
            for dy in T_RANGE:
                U = base + [dx, dy]
                ic = inside_count(U, mask, mg)
                if best is None or ic > best[0]:
                    best = (ic, td, np.array([dx, dy], float))
    # refine translation at finer step around the best
    ic0, td, t0 = best
    R = rot(td); base = (R @ (P - pivot).T).T + pivot
    for dx in np.arange(t0[0] - 250, t0[0] + 251, 60):
        for dy in np.arange(t0[1] - 250, t0[1] + 251, 60):
            U = base + [dx, dy]
            ic = inside_count(U, mask, mg)
            if ic > best[0]:
                best = (ic, td, np.array([dx, dy], float))
    return best


def build(write=True):
    cou = G.load_cousub_utm()
    water = G.load_water_utm()
    land = cou.difference(water.buffer(0)) if not water.is_empty else cou
    if not land.is_valid:
        land = land.buffer(0)
    bbox = cou.bounds
    mask, mg = land_mask(land)

    sheets = C.RURAL_SHEETS
    P, sid, centres = townframe_points(sheets, bbox)
    pivot = np.mean(list(centres.values()), axis=0)
    ic, td, t = fit_pose(P, pivot, mask, mg)
    R = rot(td)
    print(f"global pose: theta={td:.1f}deg  t=({t[0]:.0f},{t[1]:.0f})  "
          f"settled-inside={ic}/{len(P)} ({100*ic/max(len(P),1):.1f}%)")

    placement = {"frame": "UTM EPSG:26919", "theta_deg": float(td),
                 "pivot": [round(float(pivot[0]), 1), round(float(pivot[1]), 1)],
                 "t": [round(float(t[0]), 1), round(float(t[1]), 1)],
                 "settled_inside": ic, "settled_total": int(len(P)), "sheets": {}}
    for s in sheets:
        m = _polys(s)
        c0 = centres[s]
        cu = (R @ (c0 - pivot)) + pivot + t
        anchor = G.parcel_anchor_m(m)
        placement["sheets"][s] = {
            "center_utm": [round(float(cu[0]), 1), round(float(cu[1]), 1)],
            "theta_deg": round(float(td), 3), "ft_per_px": m["ft_per_px"],
            "anchor_m": [round(float(anchor[0]), 2), round(float(anchor[1]), 2)],
            "kind": "rural"}
    if write:
        json.dump(placement, open(os.path.join(C.GEOREF_DIR, "placement.json"), "w"), indent=1)
        overlay(placement, land, cou)
    return placement


def overlay(placement, land, cou):
    mask, mg = land_mask(land)
    H, W = mask.shape
    minx, miny, maxx, maxy, res, _, _ = mg
    im = np.full((H, W, 3), 255, np.uint8)
    im[mask > 0] = (235, 245, 235)

    def topx(coords):
        a = np.asarray(coords, float)
        return np.column_stack([(a[:, 0] - minx) / res, (maxy - a[:, 1]) / res]).astype(np.int32)
    td = placement["theta_deg"]; R = rot(td)
    pivot = np.array(placement["pivot"]); t = np.array(placement["t"])
    acc = np.zeros((H, W), np.uint8)
    for s, pl in placement["sheets"].items():
        m = _polys(s); Hf = m["face_wh"][1]; ftpx = m["ft_per_px"]
        anchor = np.array(pl["anchor_m"]); cu = np.array(pl["center_utm"])
        for p in m["parcels"]:
            ring = np.asarray(p["ring_px"], float)
            pm = np.column_stack([ring[:, 0] * ftpx * C.M_PER_FT,
                                  (Hf - ring[:, 1]) * ftpx * C.M_PER_FT])
            U = (R @ (pm - anchor).T).T + cu   # NOTE: center already posed; see georef for full form
            cv2.fillPoly(acc, [topx(U)], 1)
    im[(acc > 0) & (mask > 0)] = (170, 110, 0)
    im[(acc > 0) & (mask == 0)] = (0, 0, 220)
    for pg in (cou.geoms if cou.geom_type == "MultiPolygon" else [cou]):
        cv2.polylines(im, [topx(pg.exterior.coords).reshape(-1, 1, 2)], True, (0, 150, 0), 2)
    os.makedirs(C.QA_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(C.QA_DIR, "georef_fit.png"), im)


def main():
    build()
    print("wrote data/livermore/georef/placement.json + qa/livermore/georef_fit.png")


if __name__ == "__main__":
    main()
