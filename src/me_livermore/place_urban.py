"""Stage 5b: place the 28 urban (1in=100ft) blow-up sheets.

Each U sheet is a 5x enlargement of a village sub-region already drawn (coarsely, often
dashed) on a rural sheet. They carry the same roads / shorelines / major boundaries, so
we place each U sheet by CHAMFER-matching its long-line network to a UTM reference grid
built from ALL the placed rural sheets' long-line networks (a dense, already-
georeferenced reference). The global compilation rotation is shared, so only a small
(dx, dy, dtheta) search around the sheet's village-cluster prior is needed.

Writes the urban poses (kind="urban") into data/livermore/georef/placement.json next to
the rural ones; georeference.py composites U parcels with priority over R in the village
footprints.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import cv2
from scipy import ndimage
import config as C
import geo_utils as G
import index_layout as IL

GRID_RES = 6.0          # m/px for the rural line-reference grid
DT_CLIP = 40.0          # m
GRID_CACHE = os.path.join(C.GEOREF_DIR, "rural_line_grid.npz")


def rot(td):
    c, s = np.cos(np.radians(td)), np.sin(np.radians(td))
    return np.array([[c, -s], [s, c]])


def long_lines_px(sheet, min_len_frac=0.55, min_area_frac=0.8):
    """Long/large ink structures (roads, shores, major bounds) of a sheet's cropped
    face, as Nx2 face-pixel coords. Drops text + ticks by component size."""
    meta = json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))
    gray = cv2.imread(os.path.join(C.RASTER_DIR, f"{sheet}.png"), cv2.IMREAD_GRAYSCALE)
    fr = meta["frame_px"]; dpi = meta["dpi"]; pad = max(3, int(dpi / 100))
    face = gray[fr[1] + pad:fr[3] - pad, fr[0] + pad:fr[2] - pad]
    thr = 165 if meta.get("flattened") else 135
    ink = (face < thr).astype(np.uint8)
    nC, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    keep = np.zeros_like(ink)
    Lmin = int(dpi * min_len_frac); Amin = int(dpi * min_area_frac)
    for i in range(1, nC):
        w, h, a = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT], st[i, cv2.CC_STAT_AREA]
        if max(w, h) >= Lmin or a >= Amin:
            keep[lab == i] = 1
    ys, xs = np.where(keep > 0)
    return np.column_stack([xs, ys]).astype(float), face.shape


def sheet_meters(pts_px, H, ftpx, anchor):
    pm = np.column_stack([pts_px[:, 0] * ftpx * C.M_PER_FT, (H - pts_px[:, 1]) * ftpx * C.M_PER_FT])
    return pm - anchor


def build_rural_grid(placement):
    cou = G.load_cousub_utm(); b = cou.bounds; pad = 2500
    gx0, gy0, gx1, gy1 = b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad
    GW = int((gx1 - gx0) / GRID_RES); GH = int((gy1 - gy0) / GRID_RES)
    M = np.zeros((GH, GW), np.uint8)
    th = placement["theta_deg"]; R = rot(th)
    for s in C.RURAL_SHEETS:
        pl = placement["sheets"][s]
        m = json.load(open(os.path.join(C.WORK_DIR, f"{s}.polys.json")))
        H = m["face_wh"][1]; ftpx = m["ft_per_px"]
        pts, _ = long_lines_px(s)
        if len(pts) > 30000:
            pts = pts[np.random.RandomState(0).choice(len(pts), 30000, replace=False)]
        anchor = np.array(pl["anchor_m"])
        loc = sheet_meters(pts, H, ftpx, anchor)
        U = (R @ loc.T).T + np.array(pl["center_utm"])
        ix = ((U[:, 0] - gx0) / GRID_RES).astype(int)
        iy = (GH - 1 - (U[:, 1] - gy0) / GRID_RES).astype(int)
        ok = (ix >= 0) & (ix < GW) & (iy >= 0) & (iy < GH)
        M[iy[ok], ix[ok]] = 1
    M = cv2.dilate(M, np.ones((2, 2), np.uint8))
    DT = np.clip(cv2.distanceTransform(1 - M, cv2.DIST_L2, 5) * GRID_RES, 0, DT_CLIP).astype(np.float32)
    grid = {"DT": DT, "gx0": float(gx0), "gy0": float(gy0), "GW": GW, "GH": GH}
    np.savez_compressed(GRID_CACHE, DT=DT, gx0=gx0, gy0=gy0, GW=GW, GH=GH)
    return grid


def load_grid(placement):
    if os.path.exists(GRID_CACHE):
        z = np.load(GRID_CACHE)
        return {"DT": z["DT"], "gx0": float(z["gx0"]), "gy0": float(z["gy0"]),
                "GW": int(z["GW"]), "GH": int(z["GH"])}
    return build_rural_grid(placement)


def chamfer(loc, cx, cy, th, grid, keep=0.6):
    c, s = np.cos(np.radians(th)), np.sin(np.radians(th))
    q = loc @ np.array([[c, s], [-s, c]])
    ux = q[:, 0] + cx; uy = q[:, 1] + cy
    ix = ((ux - grid["gx0"]) / GRID_RES).astype(np.int32)
    iy = (grid["GH"] - 1 - (uy - grid["gy0"]) / GRID_RES).astype(np.int32)
    m = (ix >= 0) & (ix < grid["GW"]) & (iy >= 0) & (iy < grid["GH"])
    if m.sum() < len(loc) * 0.5:
        return 1e9
    d = np.sort(grid["DT"][iy[m], ix[m]])
    k = max(1, int(len(d) * keep))
    return float(d[:k].mean()) + (len(loc) - m.sum()) / len(loc) * 10.0


def place_u(sheet, grid, prior, th0, win=800, step=100):
    m = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.polys.json")))
    H = m["face_wh"][1]; ftpx = m["ft_per_px"]
    anchor = G.parcel_anchor_m(m)
    pts, _ = long_lines_px(sheet)
    if len(pts) < 50:
        return None
    if len(pts) > 2500:
        pts = pts[np.random.RandomState(0).choice(len(pts), 2500, replace=False)]
    loc = sheet_meters(pts, H, ftpx, anchor)
    best = None
    for dth in (-3, 0, 3):
        th = th0 + dth
        for cx in np.arange(prior[0] - win, prior[0] + win, step):
            for cy in np.arange(prior[1] - win, prior[1] + win, step):
                c = chamfer(loc, cx, cy, th, grid)
                if best is None or c < best[0]:
                    best = (c, cx, cy, th)
    # refine translation + theta around best
    c0 = best
    for dth in np.arange(best[3] - 2, best[3] + 2.01, 1.0):
        for cx in np.arange(best[1] - step, best[1] + step, 25):
            for cy in np.arange(best[2] - step, best[2] + step, 25):
                c = chamfer(loc, cx, cy, dth, grid)
                if c < c0[0]:
                    c0 = (c, cx, cy, dth)
    return {"center_utm": [round(float(c0[1]), 1), round(float(c0[2]), 1)],
            "theta_deg": round(float(c0[3]), 3), "ft_per_px": ftpx,
            "anchor_m": [round(float(anchor[0]), 2), round(float(anchor[1]), 2)],
            "kind": "urban", "cost": round(float(c0[0]), 2)}


def main():
    placement = json.load(open(os.path.join(C.GEOREF_DIR, "placement.json")))
    cou = G.load_cousub_utm(); bbox = cou.bounds
    th0 = placement["theta_deg"]
    args = sys.argv[1:]
    if args and args[0] == "grid":
        print("building rural line-reference grid ...", flush=True)
        build_rural_grid(placement); print("cached", GRID_CACHE); return
    grid = load_grid(placement)
    sheets = args or C.URBAN_SHEETS

    def frac_to_utm(fr):
        return (bbox[0] + fr[0] * (bbox[2] - bbox[0]), bbox[3] - fr[1] * (bbox[3] - bbox[1]))

    poses = {}
    for s in sheets:
        cluster = IL.URBAN_MEMBERSHIP[s]
        prior = frac_to_utm(IL.URBAN_CLUSTER_FRAC[cluster])
        pl = place_u(s, grid, prior, th0)
        if pl is None:
            print(f"  {s}: no lines, skipped", flush=True); continue
        poses[s] = pl
        print(f"  {s}: cost={pl['cost']:.2f} center={pl['center_utm']} theta={pl['theta_deg']} [{cluster}]", flush=True)
    full = not args   # no explicit subset -> this is the whole urban set
    if full:
        for s, pl in poses.items():
            placement["sheets"][s] = pl
        json.dump(placement, open(os.path.join(C.GEOREF_DIR, "placement.json"), "w"), indent=1)
        print(f"placed + merged {len(poses)} urban poses into placement.json")
    else:
        # batch run: write a side file; merge_poses() folds the batches in
        tag = sheets[0]
        json.dump(poses, open(os.path.join(C.GEOREF_DIR, f"urban_poses_{tag}.json"), "w"), indent=1)
        print(f"wrote {len(poses)} urban poses -> urban_poses_{tag}.json")


def merge_poses():
    """Fold all urban_poses_*.json batches into placement.json."""
    import glob
    placement = json.load(open(os.path.join(C.GEOREF_DIR, "placement.json")))
    n = 0
    for f in glob.glob(os.path.join(C.GEOREF_DIR, "urban_poses_*.json")):
        for s, pl in json.load(open(f)).items():
            placement["sheets"][s] = pl; n += 1
    json.dump(placement, open(os.path.join(C.GEOREF_DIR, "placement.json"), "w"), indent=1)
    print(f"merged {n} urban poses into placement.json")


if __name__ == "__main__":
    main()
