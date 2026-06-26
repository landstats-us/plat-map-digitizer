"""Stage 5: georeference the 9-sheet rural mosaic to the Census cousub.

No GCPs, no index sheet, and (the key Temple quirk) the sheets are drawn at DIFFERENT
scales and OVERLAP heavily in ground coverage: the 1in=800' sheets (R4,R5,R8) each draw
~11,000 ac of in-town content -- more than the whole town is divided by three -- so they
are NOT equal-area tiles. Trying to size 3x3 cells from the drawn extents fails (the big
sheets blow the grid up to ~20 km wide).

What IS reliable: (1) the 3x3 adjacency TOPOLOGY (sheet_layout, high-confidence), (2) each
sheet's TRUE ground scale (its title block), so parcels convert to correct ground metres
and correct AREAS, and (3) the maps are NORTH-UP, so the match-line grid runs true N-S /
E-W and the cousub UTM frame is ~north-up too.

So placement is a TRUE-SCALE GRID ASSIGNMENT:
  * convert each sheet's parcels to ground metres at its own scale (areas correct);
  * anchor each sheet's in-town content (area-weighted centroid of its OCR-labelled
    parcels -- robust, ignores off-town margin basins) to the centre of its third of the
    cousub's axis-aligned bbox (col c, row r -> the (c,r) third);
  * a cheap global rotation theta + shift refine maximises the count of labelled parcel
    centroids inside the cousub.
Each sheet is then clipped (clip.py) to its bbox-third cell ∩ land: the overlapping big
sheets are cut at the straight third-lines so the fabric is disjoint and seams are
straight match lines, and gap-fill closes interior holes. Areas stay at true scale and
are cross-checked against the maps' printed acreages in validate.py.

Output: data/temple/georef/fit.json + qa/temple/georef_fit.png
"""
from __future__ import annotations
import json, os
import numpy as np
import cv2
from shapely.geometry import Polygon, Point, box
from shapely.strtree import STRtree
import config as C
import geo_utils as G
import sheet_layout as L

FIT_RES_M = 30.0
PHI_COARSE = np.arange(-88.0, 89.0, 4.0)   # town survey orientation (maps are page-axis-aligned to it)
PHI_FINE = np.arange(-5.0, 5.01, 1.0)
SHIFT = np.arange(-700, 701, 175)
M_PER_FT = C.M_PER_FT
N = 3


def _polys(s):
    return json.load(open(os.path.join(C.WORK_DIR, f"{s}.polys.json")))


def _labels(s):
    p = os.path.join(C.WORK_DIR, f"{s}.labels.json")
    return json.load(open(p)) if os.path.exists(p) else {"tokens": []}


def local_m(m, px, py):
    """Full-image pixel -> sheet-local metres (y-up), at the sheet's own ground scale."""
    ox, oy = m["face_origin_px"]; H = m["face_wh"][1]; ftpx = m["ft_per_px"]
    x = (np.asarray(px, float) - ox) * ftpx * M_PER_FT
    y = (H - (np.asarray(py, float) - oy)) * ftpx * M_PER_FT
    return x, y


def labelled_parcels(s):
    """Indices of parcels that contain a lot-id or acreage token (in-town lots)."""
    m = _polys(s); toks = _labels(s)["tokens"]
    if not toks:
        return set()
    geoms, idx = [], []
    for i, p in enumerate(m["parcels"]):
        try:
            g = Polygon(p["rings"][0])
            if not g.is_valid:
                g = g.buffer(0)
        except Exception:
            continue
        if not g.is_empty:
            geoms.append(g); idx.append(i)
    if not geoms:
        return set()
    tree = STRtree(geoms)
    hit = set()
    for tk in toks:
        if tk["kind"] not in ("lot", "acreage"):
            continue
        pt = Point(tk["x"], tk["y"])
        for j in tree.query(pt):
            if geoms[int(j)].contains(pt):
                hit.add(idx[int(j)]); break
    return hit


def content_centroid(s, lab):
    """Area-weighted centroid (local metres) of a sheet's in-town content = its LABELLED
    parcels (falls back to all parcels if too few labels)."""
    m = _polys(s)
    use = lab if len(lab) >= 3 else set(range(len(m["parcels"])))
    P, W = [], []
    for i in use:
        if i >= len(m["parcels"]):
            continue
        p = m["parcels"][i]; cx, cy = p["centroid_px"]
        x, y = local_m(m, cx, cy)
        P.append([float(x), float(y)]); W.append(p["px_area"])
    P = np.asarray(P); W = np.asarray(W)
    return (P * W[:, None]).sum(0) / W.sum()


def rot(td):
    c, s = np.cos(np.radians(td)), np.sin(np.radians(td))
    return np.array([[c, -s], [s, c]])


def _sheet_centroids_local():
    """Per sheet: array of labelled-parcel centroids (local metres, page frame)."""
    out = {}
    for s in C.GRID_SHEETS:
        m = _polys(s); lab = set(_LAB[s]) or set(range(len(m["parcels"])))
        P = []
        for i in lab:
            if i >= len(m["parcels"]):
                continue
            cx, cy = m["parcels"][i]["centroid_px"]
            x, y = local_m(m, cx, cy)
            P.append([float(x), float(y)])
        out[s] = np.asarray(P) if P else np.zeros((0, 2))
    return out


def oriented_anchors(cou, phi):
    """Project the cousub onto the survey axes (u along phi, v along phi+90), take the
    oriented bbox, divide into 3x3, and return per-sheet b (UTM offset s.t. UTM =
    R(phi)*local + b places the sheet's content centroid at its oriented-third centre),
    plus the oriented-bbox params for cell polygons."""
    R = rot(phi)
    uh = np.array([np.cos(np.radians(phi)), np.sin(np.radians(phi))])
    vh = np.array([-np.sin(np.radians(phi)), np.cos(np.radians(phi))])
    pts = np.asarray(cou.exterior.coords)
    u = pts @ uh; v = pts @ vh
    umin, umax, vmin, vmax = u.min(), u.max(), v.min(), v.max()
    Wu, Hv = umax - umin, vmax - vmin
    b = {}
    for s in C.GRID_SHEETS:
        c, r = L.col_row(s)
        uc = umin + (c + 0.5) / N * Wu
        vc = vmax - (r + 0.5) / N * Hv
        center_utm = uc * uh + vc * vh
        cen = content_centroid(s, set(_LAB[s]))
        b[s] = center_utm - R @ cen
    return R, b, (uh, vh, umin, umax, vmin, vmax)


def labelled_centroids_utm(cents_local, R, b, shift):
    P = []
    for s in C.GRID_SHEETS:
        if len(cents_local[s]) == 0:
            continue
        U = (R @ cents_local[s].T).T + b[s] + shift
        P.append(U)
    return np.vstack(P) if P else np.zeros((0, 2))


def cou_mask(cou, res=FIT_RES_M, pad=1200.0):
    minx, miny, maxx, maxy = cou.bounds
    minx -= pad; miny -= pad; maxx += pad; maxy += pad
    W = int((maxx - minx) / res) + 1
    H = int((maxy - miny) / res) + 1
    m = np.zeros((H, W), np.uint8)

    def topx(coords):
        a = np.asarray(coords, float)
        return np.column_stack([(a[:, 0] - minx) / res, (maxy - a[:, 1]) / res]).astype(np.int32)
    for pg in (cou.geoms if cou.geom_type == "MultiPolygon" else [cou]):
        cv2.fillPoly(m, [topx(pg.exterior.coords)], 1)
        for h in pg.interiors:
            cv2.fillPoly(m, [topx(h.coords)], 0)
    return m, (minx, miny, maxx, maxy, res, W, H)


def inside_count(U, mask, mg):
    minx, miny, maxx, maxy, res, W, H = mg
    xs = ((U[:, 0] - minx) / res).astype(np.int32)
    ys = ((maxy - U[:, 1]) / res).astype(np.int32)
    ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    c = np.zeros(len(U), bool)
    c[ok] = mask[ys[ok], xs[ok]] > 0
    return int(c.sum())


_LAB = {}


def _search(cou, cents_local, phis):
    mask, mg = cou_mask(cou)
    best = None
    for phi in phis:
        R, b, ob = oriented_anchors(cou, phi)
        for sx in SHIFT:
            for sy in SHIFT:
                shift = np.array([sx, sy], float)
                U = labelled_centroids_utm(cents_local, R, b, shift)
                ic = inside_count(U, mask, mg)
                if best is None or ic > best[0]:
                    best = (ic, phi, shift.copy())
    return best


def build(write=True):
    global _LAB
    cou = G.load_cousub_utm()
    _LAB = {s: sorted(labelled_parcels(s)) for s in C.GRID_SHEETS}
    cents = _sheet_centroids_local()

    ic, phi, shift = _search(cou, cents, PHI_COARSE)
    ic, phi, shift = _search(cou, cents, phi + PHI_FINE)   # refine around the coarse best
    R, b, ob = oriented_anchors(cou, phi)
    uh, vh, umin, umax, vmin, vmax = ob
    btot = {s: (b[s] + shift) for s in b}                  # bake the shift into per-sheet offset
    ntot = int(len(labelled_centroids_utm(cents, R, b, shift)))

    out = {"phi_deg": float(phi), "R": R.tolist(),
           "uh": uh.tolist(), "vh": vh.tolist(),
           "umin": float(umin), "umax": float(umax), "vmin": float(vmin), "vmax": float(vmax),
           "N": N, "shift": shift.tolist(),
           "b": {s: [round(v, 3) for v in btot[s]] for s in btot},
           "labset": {s: _LAB[s] for s in _LAB},
           "inside_labelled": int(ic), "total_labelled": ntot}
    if write:
        json.dump(out, open(os.path.join(C.GEOREF_DIR, "fit.json"), "w"), indent=1)
        overlay(out, cou)
    return out


def sheet_to_utm_fn(fit, s):
    """local pixels -> UTM for a sheet: UTM = R(phi) * local_metres + b_s."""
    R = np.array(fit["R"]); b = np.array(fit["b"][s])
    m = _polys(s)

    def to_utm(px, py):
        x, y = local_m(m, np.asarray(px), np.asarray(py))
        P = np.column_stack([x, y])
        return (R @ P.T).T + b
    return to_utm, m


def cell_polygon(fit, s, clip_geom=None):
    """The sheet's oriented-third cell (UTM), optionally intersected with clip_geom."""
    uh = np.array(fit["uh"]); vh = np.array(fit["vh"]); shift = np.array(fit["shift"])
    umin, umax, vmin, vmax = fit["umin"], fit["umax"], fit["vmin"], fit["vmax"]
    Wu, Hv = umax - umin, vmax - vmin
    c, r = L.col_row(s)
    u0 = umin + c / N * Wu; u1 = umin + (c + 1) / N * Wu
    v1 = vmax - r / N * Hv; v0 = vmax - (r + 1) / N * Hv
    corners = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    rc = [tuple(u * uh + v * vh + shift) for (u, v) in corners]
    cell = Polygon(rc)
    if not cell.is_valid:
        cell = cell.buffer(0)
    if clip_geom is not None:
        cell = cell.intersection(clip_geom)
    return cell


def overlay(fit, cou):
    mask, mg = cou_mask(cou)
    minx, miny, maxx, maxy, res, W, H = mg
    im = np.full((H, W, 3), 255, np.uint8)
    im[mask > 0] = (235, 245, 235)

    def topx(U):
        return np.column_stack([(U[:, 0] - minx) / res, (maxy - U[:, 1]) / res]).astype(np.int32)
    colors = {0: (200, 120, 0), 1: (0, 140, 0), 2: (0, 0, 220)}
    for s in C.GRID_SHEETS:
        to_utm, m = sheet_to_utm_fn(fit, s)
        c, r = L.col_row(s)
        cell = cell_polygon(fit, s)
        cv2.polylines(im, [topx(np.asarray(cell.exterior.coords))], True, (180, 180, 180), 1)
        for p in m["parcels"]:
            ring = np.asarray(p["rings"][0], float)
            U = to_utm(ring[:, 0], ring[:, 1])
            cv2.polylines(im, [topx(U)], True, colors[(c + r) % 3], 1)
    for pg in (cou.geoms if cou.geom_type == "MultiPolygon" else [cou]):
        cv2.polylines(im, [topx(np.asarray(pg.exterior.coords))], True, (0, 0, 0), 2)
    cv2.imwrite(os.path.join(C.QA_DIR, "georef_fit.png"), im)


def main():
    out = build()
    print(f"Temple georef fit: phi={out['phi_deg']:.1f}deg  "
          f"inside labelled={out['inside_labelled']}/{out['total_labelled']}")
    print("  -> wrote georef/fit.json + qa/temple/georef_fit.png")


if __name__ == "__main__":
    main()
