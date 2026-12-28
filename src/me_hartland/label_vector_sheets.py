"""Register all 18 born-digital AutoCAD vector tax-map sheets onto the
georeferenced Map 0 Index CAD fabric (EPSG:26919), extract every selectable
lot-number label, assign labels to CAD polygons, and flag any missing/split
faces (e.g., shoreline gaps such as Map 27 lots 1-4).

Registration:
  Each vector sheet has a known printed scale (1"=500'/520'/1000'/200'/100'
  at 24"x36" = 1728x2592 pt).  Its rotation relative to Map 0 Index is
  identical (~0 deg in CAD space, i.e. +main_rot in UTM!).  So registration
  reduces to a FAST, GLOBAL 2D translation search (FFT / distance-transform
  Chamfer match) using the sheet's linework against the CAD town boundary/edges!
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict

import cv2
import numpy as np
import pymupdf
from pyproj import Transformer
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.affinity import affine_transform
from shapely.geometry import LineString, Point, shape
from shapely.ops import transform as shp_transform

import config as C

_LOT_RE = re.compile(r"^\d{1,3}(?:-\d{1,2}(?:-\d{1,2})?)?$")
_MAP_PREFIX_RE = re.compile(r"^MAP\s*(\d+)$", re.I)


def _compose(m2: list[float], m1: list[float]) -> list[float]:
    a1, b1, d1, e1, x1, y1 = m1
    a2, b2, d2, e2, x2, y2 = m2
    return [
        a2 * a1 + b2 * d1,
        a2 * b1 + b2 * e1,
        d2 * a1 + e2 * d1,
        d2 * b1 + e2 * e1,
        a2 * x1 + b2 * y1 + x2,
        d2 * x1 + e2 * y1 + y2,
    ]


CENTER_HINTS_UTM: dict[str, tuple[float, float]] = {
    "1":  (460518, 4964214), "3":  (462647, 4966965), "5":  (456245, 4969359),
    "7":  (462686, 4969892), "9":  (457008, 4972060), "11": (458938, 4973920),
    "12": (461565, 4975722), "13": (459125, 4964331), "14": (458430, 4964905),
    "15": (459309, 4965306), "16": (459248, 4965682), "17": (463995, 4969761),
    "21": (464397, 4970986), "22": (463407, 4970739), "26": (460883, 4974108),
    "27": (458283, 4973727), "28": (457673, 4972726), "29": (455947, 4973304),
}


def _extract_sheet_lines(page: pymupdf.Page, scale_ft_in: float, map_num: str = "") -> np.ndarray:
    """Sample line points in rotated display pt coords, excluding legend/title border
    and (for Map 12) the overview & Chickadee Ln inset boxes."""
    M = page.rotation_matrix
    W, H = page.rect.width, page.rect.height
    # Exclude far-right title block / legend (x > 0.80*W) and outer frame margins
    x_max = 0.81 * W
    if map_num == "12":
        x_max = 1970.0  # exclude right-side Chickadee Ln inset during registration
    pts = []
    # Prefer solid parcel/boundary strokes (w >= 0.45, black/dark, no fill, solid or long dashes)
    for d in page.get_drawings():
        col = d.get("color")
        if col is None or d.get("fill") is not None:
            continue
        if max(col) > 0.35:
            continue
        w = float(d.get("width") or 0.0)
        if w < 0.40 or w > 4.0:
            continue
        for it in d["items"]:
            if it[0] == "l":
                a, b = it[1] * M, it[2] * M
                if a.x > x_max or b.x > x_max or a.x < 35 or b.x < 35 or a.y < 35 or b.y < 35 or a.y > H - 35 or b.y > H - 35:
                    continue
                if map_num == "12" and a.x < 700 and a.y > 1050:
                    continue  # overview map inset
                L = math.hypot(b.x - a.x, b.y - a.y)
                if L < 8.0:  # skip tiny tick marks, swamp tufts, glyphs
                    continue
                n = max(2, min(40, int(L / 25.0) + 1))
                for k in range(n):
                    t = k / (n - 1)
                    pts.append((a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)))
    return np.asarray(pts, dtype=np.float64) if pts else np.empty((0, 2))


def _extract_lot_labels(page: pymupdf.Page, map_num: str) -> list[dict]:
    """Extract lot-number text labels + detect neighbor 'MAP X' callouts to skip."""
    M = page.rotation_matrix
    W, H = page.rect.width, page.rect.height
    x_max = 0.81 * W

    spans_all = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l.get("spans", []):
                txt = s["text"].strip()
                if not txt:
                    continue
                # Transform bbox corners through rotation matrix (dict coords are already
                # in unrotated vs rotated? Check: PyMuPDF get_text('dict') returns display coords!)
                bb = s["bbox"]
                p_disp = pymupdf.Point(0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])) * M
                cx, cy = p_disp.x, p_disp.y
                if cx > x_max or cx < 30 or cy < 30 or cy > H - 30:
                    continue
                spans_all.append({
                    "text": txt,
                    "font": s["font"],
                    "size": float(s["size"]),
                    "cx": cx,
                    "cy": cy,
                    "bbox": bb,
                })

    # Find "MAP X" neighbor annotations (e.g. "MAP 2" right above "25-1")
    # Also note bare "MAP" followed by integer.
    map_tags = []
    for sp in spans_all:
        m = _MAP_PREFIX_RE.match(sp["text"])
        if m and m.group(1) != map_num:
            map_tags.append((sp["cx"], sp["cy"], m.group(1)))
        elif sp["text"].upper() == "MAP":
            # Look right/nearby for neighbor digit
            for sp2 in spans_all:
                if sp2["text"].isdigit() and sp2["text"] != map_num:
                    if 0 < sp2["cx"] - sp["cx"] < 40 and abs(sp2["cy"] - sp["cy"]) < 10:
                        map_tags.append((0.5 * (sp["cx"] + sp2["cx"]), sp["cy"], sp2["text"]))

    labels = []
    for sp in spans_all:
        t = sp["text"]
        if not _LOT_RE.match(t):
            continue
        font_l = sp["font"].lower()
        # Exclude circled adjacent-map numbers (Stencil 20-22 pt) and sheet title (ArialMT 42 pt)
        if "stencil" in font_l or sp["size"] > 15.5 or sp["size"] < 9.5:
            continue
        # Check if right beside/below a neighbor "MAP X" callout
        is_neighbor = False
        for mx, my, mn in map_tags:
            if abs(sp["cx"] - mx) < 42 and -6 <= sp["cy"] - my <= 34:
                is_neighbor = True
                break
        if is_neighbor:
            continue
        # Also skip small route shields (SansSerif 9.9 near Route text / lone "23","43","151","152")
        if sp["size"] < 10.2 and t in ("23", "43", "151", "152"):
            continue
        # Normalize leading zeros if any
        parts = [str(int(p)) if p.isdigit() else p for p in t.split("-")]
        norm = "-".join(parts)
        labels.append({
            "lot": norm,
            "parcelid": f"{map_num}-{norm}",
            "raw": t,
            "x": sp["cx"],
            "y": sp["cy"],
            "size": round(sp["size"], 1),
        })
    return labels


def _build_edge_dt(polys_utm: list, res_m: float = 10.0, pad_m: float = 200.0):
    """Rasterize ALL CAD polygon boundary lines and compute Euclidean distance transform."""
    union_b = [p.bounds for p in polys_utm]
    x0 = min(b[0] for b in union_b) - pad_m
    y0 = min(b[1] for b in union_b) - pad_m
    x1 = max(b[2] for b in union_b) + pad_m
    y1 = max(b[3] for b in union_b) + pad_m
    W = int((x1 - x0) / res_m) + 2
    H = int((y1 - y0) / res_m) + 2
    img = np.zeros((H, W), dtype=np.uint8)
    for g in polys_utm:
        ps = [g] if g.geom_type == "Polygon" else list(g.geoms)
        for p in ps:
            arr = np.asarray(p.exterior.coords, dtype=np.float64)
            px = np.column_stack([(arr[:, 0] - x0) / res_m, (y1 - arr[:, 1]) / res_m]).round().astype(np.int32)
            cv2.polylines(img, [px], True, 1, 1)
            for hr in p.interiors:
                ha = np.asarray(hr.coords, dtype=np.float64)
                hx = np.column_stack([(ha[:, 0] - x0) / res_m, (y1 - ha[:, 1]) / res_m]).round().astype(np.int32)
                cv2.polylines(img, [hx], True, 1, 1)
    # Distance to nearest edge pixel (in meters)
    dt = cv2.distanceTransform(1 - img, cv2.DIST_L2, 5).astype(np.float32) * res_m
    return dt, x0, y1, res_m


def _register_sheet(
    sheet_pts_pdf: np.ndarray,
    scale_ft_in: float,
    main_rot_rad: float,
    dt: np.ndarray,
    x0: float,
    y1: float,
    res_m: float,
    fine_tree: cKDTree,
    center_hint_utm: tuple[float, float] | None = None,
    hint_radius_m: float = 12000.0,
) -> tuple[list[float], dict]:
    """Global 2D FFT/correlation-like Chamfer search at known scale + CAD rotation,
    followed by fine KDTree refinement (allowing +/-1% scale & +/-1 deg rot)."""
    H, W = dt.shape
    sc0 = (scale_ft_in / 72.0) * C.M_PER_FT
    # Build sheet template mask centered on sheet bbox center (with main_rot_rad applied!)
    sc_c = sheet_pts_pdf.mean(axis=0)
    vx = sheet_pts_pdf[:, 0] - sc_c[0]
    vy = -(sheet_pts_pdf[:, 1] - sc_c[1])  # flip PDF y -> UTM north
    c, s = math.cos(main_rot_rad), math.sin(main_rot_rad)
    ux = sc0 * (c * vx - s * vy)
    uy = sc0 * (s * vx + c * vy)

    # Deduplicate points at `res_m` resolution for crisp template matching!
    rx0, rx1 = ux.min(), ux.max()
    ry0, ry1 = uy.min(), uy.max()
    tw = max(3, int((rx1 - rx0) / res_m) + 3)
    th = max(3, int((ry1 - ry0) / res_m) + 3)
    tmpl = np.zeros((th, tw), dtype=np.float32)
    ix = ((ux - rx0) / res_m).round().astype(np.int32)
    iy = ((ry1 - uy) / res_m).round().astype(np.int32)
    tmpl[np.clip(iy, 0, th - 1), np.clip(ix, 0, tw - 1)] = 1.0
    # Score map: low dt (edges within 25 m) -> high affinity
    score_map = np.exp(-0.5 * (dt / 25.0) ** 2).astype(np.float32)
    # Use matchTemplate(TM_CCORR) for instant exact global 2D translation search!
    # Mask outside hint radius if given
    corr = cv2.matchTemplate(score_map, tmpl, cv2.TM_CCORR)
    # corr[py, px] puts tmpl top-left (rx0, ry1) at (x0 + px*res_m, y1 - py*res_m)
    ch, cw = corr.shape
    # Center of template in corr indices:
    cx_off = -rx0
    cy_off = ry1
    if center_hint_utm is not None:
        hx, hy = center_hint_utm
        # Expected px, py
        epx = int(round((hx - cx_off - x0) / res_m))
        epy = int(round((y1 - (hy + cy_off)) / res_m))
        rad = int(hint_radius_m / res_m)
        mask = np.zeros_like(corr, dtype=np.uint8)
        cv2.circle(mask, (epx, epy), rad, 1, -1)
        corr_m = np.where(mask > 0, corr, -1.0)
        _, max_val, _, max_loc = cv2.minMaxLoc(corr_m)
    else:
        _, max_val, _, max_loc = cv2.minMaxLoc(corr)

    px, py = max_loc
    tx0 = x0 + px * res_m - rx0
    ty0 = y1 - py * res_m - ry1

    # Fine KDTree refinement (scale +-1.5%, angle +-1.5 deg, tx/ty)
    idx_sub = np.arange(0, len(vx), max(1, len(vx) // 1000))
    vsx, vsy = vx[idx_sub], vy[idx_sub]

    def xf(sc, th_r, tx, ty):
        cc, ss = math.cos(th_r), math.sin(th_r)
        return np.column_stack([sc * (cc * vsx - ss * vsy) + tx, sc * (ss * vsx + cc * vsy) + ty])

    def loss(params):
        sc, th_r, tx, ty = params
        if not (sc0 * 0.96 <= sc <= sc0 * 1.04) or abs(th_r - main_rot_rad) > math.radians(3.0):
            return 1e12
        d, _ = fine_tree.query(xf(sc, th_r, tx, ty))
        return float(np.mean(np.minimum(d, 40.0) ** 2))

    res = minimize(loss, [sc0, main_rot_rad, tx0, ty0], method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 1200})
    sc, th_r, tx, ty = res.x
    pts_fit = xf(sc, th_r, tx, ty)
    dists, _ = fine_tree.query(pts_fit)
    hit_10 = float(np.mean(dists <= 10.0))
    hit_20 = float(np.mean(dists <= 20.0))

    cc, ss = math.cos(th_r), math.sin(th_r)
    a, b = sc * cc, sc * ss
    d, e = sc * ss, -sc * cc
    xoff = tx - a * sc_c[0] - b * sc_c[1]
    yoff = ty - d * sc_c[0] - e * sc_c[1]
    return [float(a), float(b), float(d), float(e), float(xoff), float(yoff)], {
        "scale_pct_diff": round(100.0 * (sc - sc0) / sc0, 3),
        "rot_deg": round(math.degrees(th_r), 3),
        "median_m": round(float(np.median(dists)), 2),
        "p90_m": round(float(np.quantile(dists, 0.90)), 2),
        "hit_10m": round(100.0 * hit_10, 1),
        "hit_20m": round(100.0 * hit_20, 1),
        "ccorr_norm": round(float(max_val / max(1.0, float(tmpl.sum()))), 3),
    }


def _sample_poly_edges(polys_utm: list, step_m: float = 8.0) -> np.ndarray:
    pts = []
    for g in polys_utm:
        ps = [g] if g.geom_type == "Polygon" else list(g.geoms)
        for p in ps:
            for ring in [p.exterior] + list(p.interiors):
                L = ring.length
                n = max(4, int(math.ceil(L / step_m)))
                for k in range(n):
                    pts.append(ring.interpolate(L * k / n).coords[0])
    return np.asarray(pts, dtype=np.float64)


def main():
    with open(C.GEOREF_JSON) as f:
        georef = json.load(f)
    main_rot_rad = math.radians(georef["main_fit"]["rotation_deg"])

    to_utm = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True).transform
    with open(C.CAD_POLYS_GEOJSON) as f:
        fc = json.load(f)
    fids = [ft["properties"]["fid"] for ft in fc["features"]]
    polys_utm = [shp_transform(to_utm, shape(ft["geometry"])) for ft in fc["features"]]
    st = STRtree(polys_utm)

    with open(C.TAX_ROLL_JSON) as f:
        roll = json.load(f)
    roll_by_pid = {r["parcelid"]: r for r in roll}
    roll_by_map = defaultdict(dict)
    for r in roll:
        roll_by_map[r["map"]][r["parcelid"]] = r

    print("Building edge distance transforms (15m coarse + 4m fine for 1\"=100'/200' sheets)...")
    dt_coarse, cx0, cy1, cres = _build_edge_dt(polys_utm, res_m=15.0)
    dt_med, mx0, my1, mres = _build_edge_dt(polys_utm, res_m=5.0)
    fine_pts = _sample_poly_edges(polys_utm, step_m=8.0)
    fine_tree = cKDTree(fine_pts)

    results = {}
    fid_to_labels = defaultdict(list)

    for map_num, meta in sorted(C.VECTOR_SHEETS.items(), key=lambda kv: int(kv[0])):
        pdf_path = os.path.join(C.DATA_DIR, meta["file"])
        sc_ft = meta["scale_ft_in"]
        if map_num == "3":
            sc_ft = 500.0  # title says 520' but CAD plot is 500'
        elif map_num == "12":
            sc_ft = 142.0  # main panel scale (1000' label belongs to overview inset!)
        with pymupdf.open(pdf_path) as doc:
            pg = doc[0]
            spts = _extract_sheet_lines(pg, sc_ft, map_num)
            labels = _extract_lot_labels(pg, map_num)

        hint = CENTER_HINTS_UTM.get(map_num)
        hrad = 2000.0 if sc_ft >= 400 else 1000.0
        if map_num == "12":
            hrad = 1400.0
        if sc_ft >= 400:
            mat, stats = _register_sheet(spts, sc_ft, main_rot_rad, dt_coarse, cx0, cy1, cres, fine_tree,
                                         center_hint_utm=hint, hint_radius_m=hrad)
        else:
            mat, stats = _register_sheet(spts, sc_ft, main_rot_rad, dt_med, mx0, my1, mres, fine_tree,
                                         center_hint_utm=hint, hint_radius_m=hrad)

        # Assign each label to its containing CAD polygon
        matched_roll = 0
        in_poly = 0
        out_labels = []
        for lb in labels:
            pt = affine_transform(Point(lb["x"], lb["y"]), mat)
            hits = [fids[j] for j in st.query(pt) if polys_utm[j].contains(pt)]
            fid = hits[0] if hits else None
            if fid is not None:
                in_poly += 1
                fid_to_labels[str(fid)].append({
                    "parcelid": lb["parcelid"],
                    "map": map_num,
                    "lot": lb["lot"],
                    "x": pt.x,
                    "y": pt.y,
                    "in_roll": lb["parcelid"] in roll_by_pid,
                })
            in_roll = lb["parcelid"] in roll_by_pid
            if in_roll:
                matched_roll += 1
            out_labels.append({**lb, "utm_x": round(pt.x, 1), "utm_y": round(pt.y, 1), "fid": fid, "in_roll": in_roll})

        # Compare against 2027 roll area ratios for matched 1:1 faces
        ratios = []
        for lb in out_labels:
            if lb["fid"] is not None and lb["in_roll"]:
                r_ac = roll_by_pid[lb["parcelid"]]["taxacres"]
                p_ac = polys_utm[fids.index(lb["fid"])].area * C.ACRES_PER_M2
                if r_ac and r_ac > 0.05:
                    ratios.append(p_ac / r_ac)
        med_ratio = round(float(np.median(ratios)), 3) if ratios else None
        n_roll_map = len(roll_by_map[map_num])
        print(
            f"Map {map_num:>2s} (1\"={int(sc_ft):>4d}'): "
            f"hit10={stats['hit_10m']:5.1f}% med={stats['median_m']:4.1f}m sc={stats['scale_pct_diff']:+5.2f}% "
            f"| lbls={len(labels):3d} in_poly={in_poly:3d} in_roll={matched_roll:3d}/{n_roll_map:3d} medAcRatio={med_ratio}"
        )
        results[map_num] = {
            "transform": mat,
            "fit": stats,
            "n_labels": len(labels),
            "n_in_poly": in_poly,
            "n_in_roll": matched_roll,
            "n_roll_map": n_roll_map,
            "med_area_ratio": med_ratio,
            "labels": out_labels,
        }

    with open(C.VECTOR_LABELS_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {C.VECTOR_LABELS_JSON}")
    tot_in_roll = sum(v["n_in_roll"] for v in results.values())
    tot_roll = sum(v["n_roll_map"] for v in results.values())
    print(f"Vector sheets total: {tot_in_roll}/{tot_roll} roll accounts found in PDF text ({100*tot_in_roll/tot_roll:.1f}%)")


if __name__ == "__main__":
    main()
