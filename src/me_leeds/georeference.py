"""Stage 5: georeference the 15-sheet mosaic to the Census cousub.

No GCPs, no index sheet. Placement = (1) a RELATIVE prior from the reconstructed
match-line GRID (sheet_layout.py), then (2) a GLOBAL SIMILARITY fit town-frame ->
UTM solving uniform scale s, rotation theta, translation t.

The scale is DERIVED from geometry, not the title block: Sewall printed "1 INCH =
500 +/- FEET", but that is the (photo-reduced) nominal. The town is unambiguously 6
sheet-rows tall (the match-line adjacency is certain), so the true ground scale is
pinned by requiring the 6 rows to span the cousub's oriented-bbox LONG axis:
    s = cousub_long_dim / (6 * face_height_nominal)  (~0.916 => ~458 ft/in).
This mirrors the Windsor/Farmingdale lesson that the printed legend scale is
unreliable; trust the fit to the authoritative boundary. (An IoU-to-land objective
is NOT used to set scale -- it collapses, because every Sewall sheet legitimately
draws content into its neighbours, which an overlap penalty wrongly punishes.)

With scale pinned, the pose is solved by translating the grid's GEOMETRIC centre
(unbiased by the lopsided exterior content) to the cousub centroid, then a small
bounded rotation + translation refine that maximises the count of SETTLED lots
(<= FIT_MAX_LOT_AC) inside the cousub. The recovered rotation is the compilation's
skew from UTM grid north (~ -10 deg).

Output: data/leeds/georef/fit.json + qa/leeds/georef_fit.png
"""
from __future__ import annotations
import json, os
import numpy as np
import cv2
import config as C
import geo_utils as G
import sheet_layout as L

FIT_RES_M = 35.0
N_ROWS = 6                 # the reconstructed grid is 6 sheet-rows tall (sheet_layout)
FIT_MAX_LOT_AC = 120.0     # "settled" lot ceiling for the pose-refine inside-count
TH_RANGE = np.arange(-13.0, -7.99, 0.5)


def _polys(s):
    return json.load(open(os.path.join(C.WORK_DIR, f"{s}.polys.json")))


def cell_size():
    ws, hs = [], []
    for s in C.SHEETS:
        m = _polys(s); W, H = m["face_wh"]; ftpx = m["ft_per_px"]
        ws.append(W * ftpx * C.M_PER_FT); hs.append(H * ftpx * C.M_PER_FT)
    return float(np.median(ws)), float(np.median(hs))


def rot(td):
    c, s = np.cos(np.radians(td)), np.sin(np.radians(td))
    return np.array([[c, -s], [s, c]])


def land_mask(land, res=FIT_RES_M, pad=2200.0):
    minx, miny, maxx, maxy = land.bounds
    minx -= pad; miny -= pad; maxx += pad; maxy += pad
    W = int((maxx - minx) / res) + 1
    H = int((maxy - miny) / res) + 1
    m = np.zeros((H, W), np.uint8)

    def topx(coords):
        a = np.asarray(coords, float)
        return np.column_stack([(a[:, 0] - minx) / res, (maxy - a[:, 1]) / res]).astype(np.int32)
    for pg in (land.geoms if land.geom_type == "MultiPolygon" else [land]):
        cv2.fillPoly(m, [topx(pg.exterior.coords)], 1)
        for h in pg.interiors:
            cv2.fillPoly(m, [topx(h.coords)], 0)
    return m, (minx, miny, maxx, maxy, res, W, H)


def townframe_xy(px, py, m, col, row, cw, ch, sl, sp):
    """Full-image pixel -> town-frame metres, DECOUPLED scales: inter-sheet SPACING
    uses s_layout (sl) so the 6x3 grid fits the cousub, while intra-sheet parcel
    coords use s_parcel (sp, from the printed dimensions) so AREAS are correct.
    sl<sp => adjacent sheets overlap in the match-line strip (cut at the cell midline
    in clip.py)."""
    ox, oy = m["face_origin_px"]; W, H = m["face_wh"]; ftpx = m["ft_per_px"]
    a = np.asarray([px, py], float)
    x = col * cw * sl + (a[0] - ox) * ftpx * C.M_PER_FT * sp
    y = row * ch * sl + (H - (a[1] - oy)) * ftpx * C.M_PER_FT * sp
    return x, y


def settled_centroids(cw, ch, sl, sp):
    P, sid = [], []
    for s in C.SHEETS:
        m = _polys(s); col, row = L.col_row(s)
        for p in m["parcels"]:
            if p["area_acres_scale"] > FIT_MAX_LOT_AC:
                continue
            x, y = townframe_xy(p["centroid_px"][0], p["centroid_px"][1], m, col, row, cw, ch, sl, sp)
            P.append([x, y]); sid.append(s)
    return np.array(P, float), sid


def inside_count(U, mask, mg):
    minx, miny, maxx, maxy, res, W, H = mg
    xs = ((U[:, 0] - minx) / res).astype(np.int32)
    ys = ((maxy - U[:, 1]) / res).astype(np.int32)
    ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    c = np.zeros(len(U), bool)
    c[ok] = mask[ys[ok], xs[ok]] > 0
    return int(c.sum())


def scale_from_geometry(ch):
    """Fallback pin: 6 sheet-rows span the cousub oriented-bbox long axis (~0.92)."""
    cou = G.load_cousub_utm()
    rect = cv2.minAreaRect(np.array(cou.exterior.coords, np.float32))
    long_dim = max(rect[1])
    return long_dim / (N_ROWS * ch)


def _seg_point_dist(ax, ay, bx, by, px, py):
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    if L2 <= 0:
        return np.hypot(px - ax, py - ay)
    tt = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / L2))
    return np.hypot(px - (ax + tt * vx), py - (ay + tt * vy))


def scale_from_dimensions(ch):
    """Calibrate the ground scale from the maps' OWN printed frontage dimensions
    (feet): for each dimension label, find the nearest drawn parcel edge whose length
    at the nominal scale best matches it, and take ratio = printed_ft / edge_ft. The
    median ratio rescales the nominal scale. Placement-independent (pixel space only),
    so it is the authoritative scale signal; clamped to +/-12% of the printed 500ft/in
    and falls back to geometry if too few labels match."""
    import json as _json
    ratios = []
    for sh in C.SHEETS:
        lp = os.path.join(C.WORK_DIR, f"{sh}.labels.json")
        if not os.path.exists(lp):
            continue
        m = _polys(sh)
        ftpx = m["ft_per_px"]
        segs = []  # (ax,ay,bx,by,len_px)
        for p in m["parcels"]:
            r = np.asarray(p["rings"][0], float)
            for i in range(len(r) - 1):
                Lp = np.hypot(*(r[i + 1] - r[i]))
                if Lp > 5:
                    segs.append((r[i][0], r[i][1], r[i + 1][0], r[i + 1][1], Lp))
        if not segs:
            continue
        segs = np.array(segs)
        for tk in _json.load(open(lp)).get("tokens", []):
            if tk["kind"] != "dimension" or not (100 <= tk["val"] <= 3000):
                continue
            px, py = tk["x"], tk["y"]
            # candidate edges near the label whose NOMINAL length ~ printed dim
            d = np.array([_seg_point_dist(*s[:4], px, py) for s in segs])
            near = np.where(d < 90)[0]
            if not len(near):
                continue
            nomft = segs[near, 4] * ftpx
            j = near[int(np.argmin(np.abs(nomft - tk["val"])))]
            edge_ft = segs[j, 4] * ftpx
            ratio = tk["val"] / edge_ft           # printed / nominal-digitized
            if 0.6 <= ratio <= 1.7 and segs[j, 4] > 8:
                ratios.append(ratio)
    if len(ratios) < 40:
        return scale_from_geometry(ch), "geometry-fallback", len(ratios)
    s = float(np.median(ratios))
    s = max(0.88, min(1.12, s))                   # clamp near the printed 1in=500ft
    return s, "dimensions", len(ratios)


def fit_pose(P, mask, mg, grid_center_tf, cou_centroid):
    """Scales baked into P (town-frame). Translate grid geometric centre -> cousub
    centroid; bounded rotation + translation refine maximising settled inside-count."""
    best = None
    for td in TH_RANGE:
        R = rot(td)
        t0 = cou_centroid - (R @ grid_center_tf)
        for dx in np.arange(-1200, 1201, 300):
            for dy in np.arange(-1200, 1201, 300):
                t = t0 + [dx, dy]
                U = (R @ P.T).T + t
                ic = inside_count(U, mask, mg)
                if best is None or ic > best[0]:
                    best = (ic, td, t.copy())
    return best


def build(write=True):
    cw, ch = cell_size()
    if os.environ.get("LEEDS_SCALE"):
        sp, ssrc, sn = float(os.environ["LEEDS_SCALE"]), "override", 0
    else:
        sp, ssrc, sn = scale_from_dimensions(ch)     # parcel-size scale (areas)
    sl = scale_from_geometry(ch)                       # layout-spacing scale (grid fits cousub)
    cou = G.load_cousub_utm(); water = G.load_water_utm()
    land = cou.difference(water.buffer(0)) if not water.is_empty else cou
    if not land.is_valid:
        land = land.buffer(0)
    cou_m, mg = land_mask(cou)
    cou_c = np.array(cou.centroid.coords[0])

    P, sid = settled_centroids(cw, ch, sl, sp)
    grid_center_tf = np.average(
        np.array([list(townframe_xy(_polys(s)["face_origin_px"][0] + _polys(s)["face_wh"][0] / 2,
                                    _polys(s)["face_origin_px"][1] + _polys(s)["face_wh"][1] / 2,
                                    _polys(s), *L.col_row(s), cw, ch, sl, sp)) for s in C.SHEETS]), axis=0)
    ic, td, t = fit_pose(P, cou_m, mg, grid_center_tf, cou_c)
    R = rot(td)

    def center_tf(sh):
        m = _polys(sh); W, H = m["face_wh"]; col, row = L.col_row(sh)
        return np.array(townframe_xy(m["face_origin_px"][0] + W / 2, m["face_origin_px"][1] + H / 2,
                                     m, col, row, cw, ch, sl, sp))
    centers_utm = {sh: ((R @ center_tf(sh)) + t).tolist() for sh in C.SHEETS}

    out = {"scale_parcel": float(sp), "scale_layout": float(sl),
           "scale_ft_per_in": round(500.0 * sp, 1), "scale_source": ssrc, "scale_n_dims": sn,
           "theta_deg": float(td), "R": R.tolist(), "t": t.tolist(),
           "cell_w_m": cw, "cell_h_m": ch,
           "settled_inside": ic, "settled_total": len(P),
           "centers_utm": {sh: [round(v, 1) for v in c] for sh, c in centers_utm.items()}}
    if write:
        json.dump(out, open(os.path.join(C.GEOREF_DIR, "fit.json"), "w"), indent=1)
        overlay(cw, ch, sl, sp, R, t, land, cou)
    return out


def overlay(cw, ch, sl, sp, R, t, land, cou):
    land_m, mg = land_mask(land)
    H, W = land_m.shape
    acc = np.zeros((H, W), np.uint8)
    minx, miny, maxx, maxy, res, _, _ = mg

    def topx(coords):
        a = np.asarray(coords, float)
        return np.column_stack([(a[:, 0] - minx) / res, (maxy - a[:, 1]) / res]).astype(np.int32)
    for sh in C.SHEETS:
        m = _polys(sh); col, row = L.col_row(sh)
        ox, oy = m["face_origin_px"]; Wf, Hf = m["face_wh"]; ftpx = m["ft_per_px"]
        for p in m["parcels"]:
            ring = np.asarray(p["rings"][0], float)
            tfx = col * cw * sl + (ring[:, 0] - ox) * ftpx * C.M_PER_FT * sp
            tfy = row * ch * sl + (Hf - (ring[:, 1] - oy)) * ftpx * C.M_PER_FT * sp
            U = (R @ np.column_stack([tfx, tfy]).T).T + t
            cv2.fillPoly(acc, [topx(U)], 1)
    im = np.full((H, W, 3), 255, np.uint8)
    im[land_m > 0] = (235, 245, 235)
    im[(acc > 0) & (land_m > 0)] = (170, 110, 0)
    im[(acc > 0) & (land_m == 0)] = (0, 0, 220)
    for pg in (cou.geoms if cou.geom_type == "MultiPolygon" else [cou]):
        cv2.polylines(im, [topx(pg.exterior.coords).reshape(-1, 1, 2)], True, (0, 150, 0), 1)
    cv2.imwrite(os.path.join(C.QA_DIR, "georef_fit.png"), im)


def main():
    out = build()
    print(f"Leeds georef fit: parcel_scale={out['scale_parcel']:.3f} (~{out['scale_ft_per_in']:.0f} ft/in, "
          f"src={out['scale_source']} n={out['scale_n_dims']})  layout_scale={out['scale_layout']:.3f}  "
          f"theta={out['theta_deg']:.2f}deg  settled inside={out['settled_inside']}/{out['settled_total']}")
    print("  -> wrote georef/fit.json + qa/leeds/georef_fit.png")


if __name__ == "__main__":
    main()
