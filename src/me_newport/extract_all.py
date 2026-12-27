"""Stage 1-3 for Newport, ME:
  1. Fit Index_Map.pdf (2,245 vector green parcel polygons + water) to TIGER
     2301949065 (newport_boundary.geojson) via normalized similarity optimization.
  2. For each of Map_1..Map_32.pdf (QGIS Qt 5.15.2 pure-vector PDFs):
       * Extract active closed parcel polygons (excluding gray neighbor sheets
         and blue water).
       * Lock sheet onto the georeferenced Index_Map parcel fabric by matching
         scale + pure 2D translation over shared parcel shapes (IoU verification).
       * Render each isolated dark-red vector lot-number glyph drawing
         (fill ~(0.66, 0.08, 0.08)) black-on-white and read via local glm-ocr.
       * Assign each OCR'd lot label to its containing active vector polygon.

Outputs:
  * data/newport/work/georef.json
  * data/newport/work/map_<i>.polys.json (i=1..32)
  * qa/newport/georef_sheets_vs_tiger.png
"""
from __future__ import annotations
import base64
import concurrent.futures
import json
import os
import re
import sys
import urllib.request
import cv2
import numpy as np
import pymupdf
from scipy.optimize import minimize
from shapely import STRtree
from shapely.geometry import MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import polygonize, transform as shp_transform, unary_union
import shapely
import config as C
import geo_utils as G
from parse_tax_roll import TAX_ROLL_JSON, canonical_map_lot, normalize_lot_label

OCR_URL = os.environ.get("OCR_URL", "http://localhost:8000/v1/chat/completions")
OCR_MODEL = os.environ.get("OCR_MODEL", "glm-ocr")
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_ACRES_PER_M2 = 1.0 / 4046.8564224


def _is_col(c, tgt, tol=0.05) -> bool:
    return c is not None and len(c) == 3 and all(abs(c[i] - tgt[i]) <= tol for i in range(3))


def _drawing_to_poly(d: dict, min_area: float = 0.05) -> Polygon | None:
    pts = []
    for it in d["items"]:
        op = it[0]
        if op == "l":
            if not pts:
                pts.append((it[1].x, it[1].y))
            pts.append((it[2].x, it[2].y))
        elif op == "re":
            r = it[1]
            pts = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1), (r.x0, r.y0)]
        elif op == "qu":
            q = it[1]
            pts = [(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y), (q.ul.x, q.ul.y)]
        elif op == "c":
            p0, p1, p2, p3 = it[1], it[2], it[3], it[4]
            for t in np.linspace(0.0, 1.0, 6):
                mt = 1.0 - t
                x = mt ** 3 * p0.x + 3 * mt ** 2 * t * p1.x + 3 * mt * t ** 2 * p2.x + t ** 3 * p3.x
                y = mt ** 3 * p0.y + 3 * mt ** 2 * t * p1.y + 3 * mt * t ** 2 * p2.y + t ** 3 * p3.y
                pts.append((x, y))
    if len(pts) < 4:
        return None
    if np.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) > 1.0:
        return None
    try:
        g = Polygon(pts).buffer(0)
    except Exception:
        return None
    if g.is_empty:
        return None
    if isinstance(g, MultiPolygon):
        g = max(g.geoms, key=lambda x: x.area)
    return g if g.area >= min_area else None


def _drawing_to_paths_pt(d: dict) -> list[list[tuple[float, float]]]:
    paths: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []
    for it in d["items"]:
        op = it[0]
        if op == "l":
            p1, p2 = it[1], it[2]
            if cur and np.hypot(p1.x - cur[-1][0], p1.y - cur[-1][1]) > 0.5:
                if len(cur) >= 3:
                    paths.append(cur)
                cur = []
            if not cur:
                cur.append((p1.x, p1.y))
            cur.append((p2.x, p2.y))
        elif op == "re":
            if len(cur) >= 3:
                paths.append(cur)
                cur = []
            r = it[1]
            paths.append([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1), (r.x0, r.y0)])
        elif op == "qu":
            if len(cur) >= 3:
                paths.append(cur)
                cur = []
            q = it[1]
            paths.append([(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y), (q.ul.x, q.ul.y)])
        elif op == "c":
            p0, p1, p2, p3 = it[1], it[2], it[3], it[4]
            if cur and np.hypot(p0.x - cur[-1][0], p0.y - cur[-1][1]) > 0.5:
                if len(cur) >= 3:
                    paths.append(cur)
                cur = []
            for t in np.linspace(0.0, 1.0, 6):
                mt = 1.0 - t
                cur.append((
                    mt ** 3 * p0.x + 3 * mt ** 2 * t * p1.x + 3 * mt * t ** 2 * p2.x + t ** 3 * p3.x,
                    mt ** 3 * p0.y + 3 * mt ** 2 * t * p1.y + 3 * mt * t ** 2 * p2.y + t ** 3 * p3.y,
                ))
    if len(cur) >= 3:
        paths.append(cur)
    return paths


def _extract_poly_with_holes(d: dict, min_area: float = 0.05) -> Polygon | None:
    """Build polygon from a multi-subpath PDF drawing preserving interior rings."""
    sub_polys = []
    for sp in _drawing_to_paths_pt(d):
        if len(sp) < 4:
            continue
        if np.hypot(sp[0][0] - sp[-1][0], sp[0][1] - sp[-1][1]) > 1.5:
            continue
        try:
            g = Polygon(sp).buffer(0)
        except Exception:
            continue
        if g.is_empty:
            continue
        if isinstance(g, MultiPolygon):
            sub_polys.extend([p for p in g.geoms if p.area >= min_area])
        elif g.area >= min_area:
            sub_polys.append(g)
    if not sub_polys:
        return None
    sub_polys.sort(key=lambda x: -x.area)
    outer = sub_polys[0]
    holes = [list(h.exterior.coords) for h in sub_polys[1:] if outer.contains(h.representative_point())]
    try:
        res = Polygon(list(outer.exterior.coords), holes).buffer(0)
    except Exception:
        res = outer
    if isinstance(res, MultiPolygon):
        res = max(res.geoms, key=lambda x: x.area)
    return res if res.area >= min_area else None


def georeference_index() -> tuple[dict, list[Polygon]]:
    """Extract all green parcel polygons from Index_Map.pdf and fit similarity
    transform to TIGER newport_boundary.geojson (2301949065)."""
    doc = pymupdf.open(C.INDEX_PDF)
    pg = doc[0]
    greens_pt: list[Polygon] = []
    blues_pt: list[Polygon] = []
    for d in pg.get_drawings():
        f = d.get("fill")
        if _is_col(f, (0.73, 0.94, 0.58), 0.04):
            g = _extract_poly_with_holes(d, min_area=0.1)
            if g:
                greens_pt.append(g)
        elif _is_col(f, (0.43, 0.71, 0.91), 0.08) or _is_col(f, (0.72, 0.86, 0.99), 0.08):
            g = _extract_poly_with_holes(d, min_area=0.5)
            if g:
                blues_pt.append(g)

    ug = unary_union(greens_pt)
    gx0, gy0, gx1, gy1 = ug.bounds
    blues_pt = [
        b for b in blues_pt
        if gx0 - 20 <= b.centroid.x <= gx1 + 20 and gy0 - 20 <= b.centroid.y <= gy1 + 20
    ]
    town_idx = unary_union(greens_pt + blues_pt).buffer(0)
    town_hull = (
        MultiPolygon([Polygon(p.exterior) for p in town_idx.geoms])
        if town_idx.geom_type == "MultiPolygon"
        else Polygon(town_idx.exterior)
    ).buffer(2.0).buffer(-2.0)

    cousub_utm = G.load_cousub_utm()
    ic = town_hull.centroid
    tc = cousub_utm.centroid
    idx_s = town_hull.simplify(2.0)
    tig_s = cousub_utm.simplify(10.0)
    s_nom = 1500.0 * C.M_PER_FT / 72.0  # 6.350013 m/pt

    def tx_geom(geom, s, th_deg, dx, dy):
        th = np.radians(th_deg)
        c, sn = np.cos(th), np.sin(th)
        def fn(x, y, z=None):
            xr = (x - ic.x) * s
            yr = (ic.y - y) * s
            return (c * xr - sn * yr + tc.x + dx, sn * xr + c * yr + tc.y + dy)
        return shp_transform(fn, geom)

    best = (0.0, 0.0)
    for th in np.linspace(-15.0, 25.0, 41):
        g = tx_geom(idx_s, s_nom, th, 0.0, 0.0)
        iou = g.intersection(tig_s).area / g.union(tig_s).area
        if iou > best[0]:
            best = (iou, float(th))

    res = minimize(
        lambda u: -(
            (g := tx_geom(idx_s, s_nom * (1.0 + u[3] * 0.01), u[0] * 5.0, u[1] * 50.0, u[2] * 50.0))
            .intersection(tig_s).area / g.union(tig_s).area
        ),
        [best[1] / 5.0, 0.0, 0.0, 0.0],
        method="Nelder-Mead",
        options={"maxiter": 400},
    )
    th_deg = float(res.x[0] * 5.0)
    dx = float(res.x[1] * 50.0)
    dy = float(res.x[2] * 50.0)
    scale_m_pt = float(s_nom * (1.0 + res.x[3] * 0.01))
    iou = float(-res.fun)

    # Also build exact unrotated grid -> UTM matrix (theta applies to Index_Map -> UTM,
    # and every Map_i uses the same QGIS north orientation theta!)
    th = np.radians(th_deg)
    c, sn = np.cos(th), np.sin(th)
    # e = c * (x - ic.x)*s - sn * (ic.y - y)*s + tc.x + dx
    # n = sn * (x - ic.x)*s + c * (ic.y - y)*s + tc.y + dy
    pt_to_utm = np.array([
        [c * scale_m_pt, sn * scale_m_pt],
        [sn * scale_m_pt, -c * scale_m_pt],
        [
            -c * scale_m_pt * ic.x - sn * scale_m_pt * ic.y + tc.x + dx,
            -sn * scale_m_pt * ic.x + c * scale_m_pt * ic.y + tc.y + dy,
        ],
    ], dtype=np.float64)

    def to_utm_fast(geom):
        def fn(x, y, z=None):
            e = x * pt_to_utm[0, 0] + y * pt_to_utm[1, 0] + pt_to_utm[2, 0]
            n = x * pt_to_utm[0, 1] + y * pt_to_utm[1, 1] + pt_to_utm[2, 1]
            return (e, n)
        return shp_transform(fn, geom)

    greens_utm = [to_utm_fast(g) for g in greens_pt]
    info = {
        "n_green_polys": len(greens_utm),
        "iou_vs_tiger": round(iou, 5),
        "scale_m_per_pt": scale_m_pt,
        "ft_per_in": round(scale_m_pt * 72.0 / C.M_PER_FT, 2),
        "theta_ccw_deg": round(th_deg, 4),
        "dx_m": round(dx, 2),
        "dy_m": round(dy, 2),
        "pt_to_utm": pt_to_utm.tolist(),
    }
    print(
        f"Index_Map georef: {len(greens_utm)} polys, IoU={iou:.5f}, "
        f"1\"={info['ft_per_in']:.2f}ft, theta={th_deg:.3f} deg, dx={dx:.1f}m, dy={dy:.1f}m",
        flush=True,
    )
    return info, greens_utm


def _extract_sheet_vectors(pdf_path: str):
    """Return (active_polys_pt, gray_polys_pt, red_drawings, water_polys_pt).

    QGIS exports some parcel blocks as closed paths and others (e.g. Pine/Spruce/
    Oak St on Map_32 and dense blocks on Maps 15/16/18) as open line segments,
    so we node & polygonize ALL dark parcel lines (closed + open) to recover
    100% of parcel faces cleanly.
    """
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    ds = pg.get_drawings()
    # Map frame clip rect (exclude right-hand title/legend panel x > ~2350)
    max_x = 2360.0
    from shapely.geometry import LineString
    dark_lines: list[LineString] = []
    closed_raw: list[Polygon] = []
    gray_polys: list[Polygon] = []
    water_polys: list[Polygon] = []
    red_drawings: list[dict] = []

    for d in ds:
        r = d.get("rect")
        if r is None or r.x0 > max_x:
            continue
        c = d.get("color")
        f = d.get("fill")
        w = d.get("width") or 0.0
        dashes = str(d.get("dashes") or "").strip()
        is_dashed = dashes not in ("", "[]", "[] 0")

        if _is_col(f, (0.66, 0.08, 0.08), 0.08) and c is None:
            red_drawings.append(d)
            continue
        if _is_col(f, (0.89, 0.89, 0.89), 0.04) and r.width > 5 and r.height > 5:
            g = _extract_poly_with_holes(d, min_area=10.0)
            if g:
                gray_polys.append(g)
            continue
        if (_is_col(f, (0.74, 0.84, 0.91), 0.07) or _is_col(f, (0.43, 0.71, 0.91), 0.08) or _is_col(f, (0.72, 0.86, 0.99), 0.08)) and r.width > 5:
            g = _extract_poly_with_holes(d, min_area=10.0)
            if g:
                water_polys.append(g)
            continue
        if _is_col(c, (0.14, 0.14, 0.14), 0.04) and f is None and 1.1 <= w <= 1.7 and not is_dashed:
            if r.width > 2150 and r.height > 1550:
                continue
            g = _extract_poly_with_holes(d, min_area=8.0)
            if g:
                closed_raw.append(g)
            for sp in _drawing_to_paths_pt(d):
                if len(sp) >= 2:
                    ls = LineString(sp)
                    if ls.length >= 0.5:
                        dark_lines.append(ls)
            # Also collect 2-point single 'l' segments missed by len(cur)>=3 in _drawing_to_paths_pt
            # and every 'qu' / 're' closed ring (QGIS emits 1,774 parcel quads as 'qu').
            for it in d["items"]:
                op = it[0]
                if op == "l":
                    p1, p2 = it[1], it[2]
                    if np.hypot(p2.x - p1.x, p2.y - p1.y) >= 0.5:
                        dark_lines.append(LineString([(p1.x, p1.y), (p2.x, p2.y)]))
                elif op == "qu":
                    q = it[1]
                    ring = [(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y), (q.ul.x, q.ul.y)]
                    dark_lines.append(LineString(ring))
                elif op == "re":
                    rr = it[1]
                    ring = [(rr.x0, rr.y0), (rr.x1, rr.y0), (rr.x1, rr.y1), (rr.x0, rr.y1), (rr.x0, rr.y0)]
                    dark_lines.append(LineString(ring))

    # Polygonize the noded dark line network (snapped at 0.15 pt to close micro-gaps)
    snapped = [shapely.set_precision(ls, 0.15) for ls in dark_lines]
    faces = list(polygonize(unary_union(snapped))) if snapped else []
    # Also include any closed polygon whose interior wasn't produced by polygonize
    poly_out_raw: list[Polygon] = [f for f in faces if f.area >= 8.0]
    if not poly_out_raw:
        poly_out_raw = closed_raw
    elif closed_raw:
        face_tree = STRtree(poly_out_raw)
        for cg in closed_raw:
            rp = cg.representative_point()
            if not any(poly_out_raw[int(i)].covers(rp) and abs(poly_out_raw[int(i)].area - cg.area) / max(1.0, cg.area) < 0.25 for i in face_tree.query(rp)):
                if cg.area >= 8.0:
                    poly_out_raw.append(cg)

    # Exclude polygons mostly covered by gray neighbor-sheet fills or water (unless red-labeled!)
    gray_u = unary_union(gray_polys).buffer(0) if gray_polys else None
    water_u = unary_union(water_polys).buffer(0) if water_polys else None
    red_pts = [Point(0.5 * (d["rect"].x0 + d["rect"].x1), 0.5 * (d["rect"].y0 + d["rect"].y1)) for d in red_drawings]
    red_tree = STRtree(red_pts) if red_pts else None

    active_polys: list[Polygon] = []
    for g in poly_out_raw:
        has_red = bool(red_tree is not None and any(g.covers(red_pts[i]) for i in red_tree.query(g)))
        if gray_u is not None and not has_red:
            try:
                if g.intersection(gray_u).area / max(1e-6, g.area) > 0.50:
                    continue
            except Exception:
                pass
        if water_u is not None and not has_red:
            try:
                if g.intersection(water_u).area / max(1e-6, g.area) > 0.65:
                    continue
            except Exception:
                pass
        active_polys.append(g)

    return active_polys, gray_polys, red_drawings, water_polys


def _solve_rotated_lock(
    a_cx: np.ndarray,
    a_cy: np.ndarray,
    a_areas: np.ndarray,
    a_comp: np.ndarray,
    idx_cents: np.ndarray,
    idx_areas: np.ndarray,
    idx_compact: np.ndarray,
    s_m_pt: float,
) -> tuple[float, float, float, int, float] | None:
    """Solve rigid 2D (theta_ccw_deg, tx, ty) at fixed scale s_m_pt by matching
    pairs of anchor polygons to congruent Index_Map polygon pairs."""
    a_scale = s_m_pt * s_m_pt
    n_a = len(a_areas)
    # Build per-anchor candidate matches in Index_Map (keep most distinctive anchors first)
    cands: list[tuple[int, np.ndarray]] = []
    for ai in np.argsort(-a_areas):
        ea = a_areas[ai] * a_scale
        if ea < 60.0:
            continue
        m = (np.abs(idx_areas - ea) / ea < 0.05) & (np.abs(idx_compact - a_comp[ai]) < 0.06)
        hits = np.where(m)[0]
        if 0 < len(hits) <= 25:
            cands.append((int(ai), hits))
    cands.sort(key=lambda x: len(x[1]))
    cands = cands[:min(35, len(cands))]
    if len(cands) < 2:
        return None

    # Vote on (theta_bin=2 deg, tx_bin=25 m, ty_bin=25 m) over polygon pairs
    bins: dict[tuple[int, int, int], list[tuple[float, float, float]]] = {}
    for p in range(len(cands)):
        ai, ahits = cands[p]
        for q in range(p + 1, len(cands)):
            aj, bhits = cands[q]
            dx_a = (a_cx[aj] - a_cx[ai]) * s_m_pt
            dy_a = -(a_cy[aj] - a_cy[ai]) * s_m_pt  # math +y up
            da = float(np.hypot(dx_a, dy_a))
            if da < 25.0:
                continue
            ang_a = float(np.arctan2(dy_a, dx_a))
            # Vectorized pairwise distance check
            bx = idx_cents[bhits, 0][None, :] - idx_cents[ahits, 0][:, None]
            by = idx_cents[bhits, 1][None, :] - idx_cents[ahits, 1][:, None]
            db = np.hypot(bx, by)
            tol = max(4.0, 0.025 * da)
            ii, jj = np.where(np.abs(db - da) <= tol)
            for u, v in zip(ii, jj):
                bi, bj = int(ahits[u]), int(bhits[v])
                th = np.degrees(np.arctan2(idx_cents[bj, 1] - idx_cents[bi, 1], idx_cents[bj, 0] - idx_cents[bi, 0]) - ang_a)
                th = (th + 180.0) % 360.0 - 180.0
                r = np.radians(th)
                c_r, s_r = np.cos(r), np.sin(r)
                tx = float(idx_cents[bi, 0] - (c_r * a_cx[ai] + s_r * a_cy[ai]) * s_m_pt)
                ty = float(idx_cents[bi, 1] - (s_r * a_cx[ai] - c_r * a_cy[ai]) * s_m_pt)
                kth = int(round(th / 2.0))
                ktx = int(round(tx / 25.0))
                kty = int(round(ty / 25.0))
                bins.setdefault((kth, ktx, kty), []).append((th, tx, ty))

    if not bins:
        return None
    # Rank top peaks including neighboring theta/translation bins
    scored = []
    for k, vals in bins.items():
        kth, ktx, kty = k
        tot = 0
        for dt in (-1, 0, 1):
            tk = ((kth + dt + 90) % 180) - 90
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    tot += len(bins.get((tk, ktx + dx, kty + dy), ()))
        scored.append((tot, k))
    scored.sort(key=lambda x: -x[0])

    # Evaluate top 8 candidate peaks against all anchors using exact inlier scoring
    best = None
    seen_peaks = set()
    for _, (kth, ktx, kty) in scored[:40]:
        if any(abs(kth - pk[0]) <= 2 and abs(ktx - pk[1]) <= 2 and abs(kty - pk[2]) <= 2 for pk in seen_peaks):
            continue
        seen_peaks.add((kth, ktx, kty))
        if len(seen_peaks) > 8:
            break
        pts = []
        for dt in (-1, 0, 1):
            tk = ((kth + dt + 90) % 180) - 90
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    pts.extend(bins.get((tk, ktx + dx, kty + dy), ()))
        angs = np.radians([p[0] for p in pts])
        th_est = float(np.degrees(np.arctan2(np.median(np.sin(angs)), np.median(np.cos(angs)))))
        tx_est = float(np.median([p[1] for p in pts]))
        ty_est = float(np.median([p[2] for p in pts]))

        # Iterative Procrustes refinement (3 passes: 12m -> 6m -> 3m)
        th_cur, tx_cur, ty_cur = th_est, tx_est, ty_est
        inl_cnt, med_err = 0, 999.0
        for gate in (12.0, 6.0, 3.0):
            r = np.radians(th_cur)
            c_r, s_r = np.cos(r), np.sin(r)
            src_pts = []
            dst_pts = []
            errs = []
            for ai in range(n_a):
                ea = a_areas[ai] * a_scale
                if ea < 25.0:
                    continue
                px = (c_r * a_cx[ai] + s_r * a_cy[ai]) * s_m_pt + tx_cur
                py = (s_r * a_cx[ai] - c_r * a_cy[ai]) * s_m_pt + ty_cur
                d = np.hypot(idx_cents[:, 0] - px, idx_cents[:, 1] - py)
                j = int(np.argmin(d))
                if d[j] < gate and abs(idx_areas[j] - ea) / max(1.0, ea) < 0.08:
                    src_pts.append([a_cx[ai] * s_m_pt, -a_cy[ai] * s_m_pt])
                    dst_pts.append([idx_cents[j, 0], idx_cents[j, 1]])
                    errs.append(float(d[j]))
            inl_cnt = len(errs)
            if inl_cnt >= 3:
                S = np.asarray(src_pts)
                D = np.asarray(dst_pts)
                sc = S.mean(axis=0)
                dc = D.mean(axis=0)
                H = (S - sc).T @ (D - dc)
                U, _, Vt = np.linalg.svd(H)
                R = Vt.T @ U.T
                if np.linalg.det(R) < 0:
                    Vt[-1, :] *= -1
                    R = Vt.T @ U.T
                th_cur = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
                rr = np.radians(th_cur)
                cr, sr = np.cos(rr), np.sin(rr)
                t_vec = dc - np.array([[cr, -sr], [sr, cr]]) @ sc
                tx_cur, ty_cur = float(t_vec[0]), float(t_vec[1])
                med_err = float(np.median(errs))
            elif inl_cnt >= 1:
                med_err = float(np.median(errs))
                break
            else:
                break
        cand = (inl_cnt, -med_err, th_cur, tx_cur, ty_cur, med_err)
        if best is None or cand[:2] > best[:2]:
            best = cand
    if best is None or best[0] < 3:
        return None
    return (best[2], best[3], best[4], best[0], best[5])


def _lock_sheet_to_index(
    active_polys: list[Polygon],
    gray_polys: list[Polygon],
    idx_polys_utm: list[Polygon],
    idx_info: dict,
    sheet: str,
) -> dict:
    """Lock a sheet's vector polygons to the georeferenced Index_Map parcel
    fabric. Fast path uses Index_Map's north-up theta; sheets with rotated
    compass roses (Maps 25-29) automatically fall back to rigid 2D pair
    matching over (theta, tx, ty)."""
    anchors = sorted(active_polys + gray_polys, key=lambda g: -g.area)
    u_anchors = []
    seen = set()
    for g in anchors:
        k = (round(g.centroid.x, 1), round(g.centroid.y, 1), round(g.area, 1))
        if k not in seen:
            seen.add(k)
            u_anchors.append(g)
    u_anchors = u_anchors[:180]

    th_deg = float(idx_info["theta_ccw_deg"])
    th = np.radians(th_deg)
    c_th, s_th = np.cos(th), np.sin(th)
    idx_scale = idx_info["scale_m_per_pt"]
    idx_areas = np.array([g.area for g in idx_polys_utm])
    idx_cents = np.array([[g.centroid.x, g.centroid.y] for g in idx_polys_utm])
    idx_compact = np.array([4.0 * np.pi * g.area / max(1e-6, g.length ** 2) for g in idx_polys_utm])

    cand_ft_in = [500.0] if int(sheet) <= 12 else [100.0]

    a_areas = np.array([g.area for g in u_anchors])
    a_comp = np.array([4.0 * np.pi * g.area / max(1e-6, g.length ** 2) for g in u_anchors])
    a_cx = np.array([g.centroid.x for g in u_anchors])
    a_cy = np.array([g.centroid.y for g in u_anchors])
    a_rx = c_th * a_cx + s_th * a_cy
    a_ry = s_th * a_cx - c_th * a_cy

    pick_idx = np.argsort(-a_areas)[:min(80, len(u_anchors))]

    best_score = -1.0
    best_cfg = None
    for ft_in in cand_ft_in:
        s_m_pt = (ft_in / idx_info["ft_per_in"]) * idx_scale
        a_scale = s_m_pt * s_m_pt
        votes = []
        for ai in pick_idx:
            ea = a_areas[ai] * a_scale
            if ea < 30.0:
                continue
            m = (np.abs(idx_areas - ea) / ea < 0.04) & (np.abs(idx_compact - a_comp[ai]) < 0.06)
            hits = np.where(m)[0]
            if 0 < len(hits) <= 40:
                px = a_rx[ai] * s_m_pt
                py = a_ry[ai] * s_m_pt
                for hi in hits:
                    votes.append((idx_cents[hi, 0] - px, idx_cents[hi, 1] - py))
        if len(votes) < 2:
            continue
        V = np.array(votes)
        bx = np.round(V[:, 0] / 12.0).astype(np.int64)
        by = np.round(V[:, 1] / 12.0).astype(np.int64)
        bins: dict[tuple[int, int], list[int]] = {}
        for vi, (ix, iy) in enumerate(zip(bx, by)):
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    bins.setdefault((int(ix + ox), int(iy + oy)), []).append(vi)
        top_key, top_ids = max(bins.items(), key=lambda kv: len(kv[1]))
        tx_est = float(np.median(V[top_ids, 0]))
        ty_est = float(np.median(V[top_ids, 1]))
        inliers = []
        for ai in range(min(80, len(u_anchors))):
            ea = a_areas[ai] * a_scale
            cx_u = a_rx[ai] * s_m_pt + tx_est
            cy_u = a_ry[ai] * s_m_pt + ty_est
            d = np.hypot(idx_cents[:, 0] - cx_u, idx_cents[:, 1] - cy_u)
            j = int(np.argmin(d))
            if d[j] < 12.0 and abs(idx_areas[j] - ea) / max(1.0, ea) < 0.08:
                inliers.append((idx_cents[j, 0] - a_rx[ai] * s_m_pt, idx_cents[j, 1] - a_ry[ai] * s_m_pt, d[j]))
        score = len(inliers) + 0.01 * len(top_ids)
        if score > best_score:
            if inliers:
                tx_ref = float(np.median([x[0] for x in inliers]))
                ty_ref = float(np.median([x[1] for x in inliers]))
                med_err = float(np.median([x[2] for x in inliers]))
            else:
                tx_ref, ty_ref, med_err = tx_est, ty_est, 999.0
            best_score = score
            best_cfg = (ft_in, s_m_pt, th_deg, tx_ref, ty_ref, len(inliers), med_err)

    # Fall back to rotated rigid 2D pair matching if north-up lock is weak
    min_inl = max(5, int(0.25 * min(80, len(u_anchors))))
    if best_cfg is None or best_cfg[5] < min_inl or best_cfg[6] > 3.0:
        ft_in = cand_ft_in[0]
        s_m_pt = (ft_in / idx_info["ft_per_in"]) * idx_scale
        rot = _solve_rotated_lock(a_cx, a_cy, a_areas, a_comp, idx_cents, idx_areas, idx_compact, s_m_pt)
        if rot is not None:
            r_th, r_tx, r_ty, r_inl, r_err = rot
            if best_cfg is None or r_inl > best_cfg[5] or (r_inl == best_cfg[5] and r_err < best_cfg[6]):
                best_cfg = (ft_in, s_m_pt, r_th, r_tx, r_ty, r_inl, r_err)

    if best_cfg is None:
        raise RuntimeError(f"Map_{sheet}: failed to lock onto Index_Map")
    ft_in, s_m_pt, th_final, tx, ty, n_inl, med_err = best_cfg
    rr = np.radians(th_final)
    c_f, s_f = np.cos(rr), np.sin(rr)
    pt_to_utm = np.array([
        [c_f * s_m_pt, s_f * s_m_pt],
        [s_f * s_m_pt, -c_f * s_m_pt],
        [tx, ty],
    ], dtype=np.float64)

    return {
        "ft_per_in": ft_in,
        "scale_m_per_pt": float(s_m_pt),
        "theta_ccw_deg": round(float(th_final), 4),
        "tx_m": tx,
        "ty_m": ty,
        "n_inliers": n_inl,
        "n_anchors": len(u_anchors),
        "med_centroid_err_m": round(med_err, 2),
        "pt_to_utm": pt_to_utm.tolist(),
    }


def _render_red_png(d: dict, target_h: int = 72) -> bytes:
    r = d["rect"]
    scale = max(4.0, min(14.0, target_h / max(4.0, r.height)))
    pad = 4.0
    n_doc = pymupdf.open()
    n_pg = n_doc.new_page(width=max(6.0, r.width + 2 * pad), height=max(6.0, r.height + 2 * pad))
    ox, oy = r.x0 - pad, r.y0 - pad
    sh = n_pg.new_shape()
    for it in d["items"]:
        op = it[0]
        if op == "l":
            sh.draw_line((it[1].x - ox, it[1].y - oy), (it[2].x - ox, it[2].y - oy))
        elif op == "c":
            sh.draw_bezier(
                (it[1].x - ox, it[1].y - oy), (it[2].x - ox, it[2].y - oy),
                (it[3].x - ox, it[3].y - oy), (it[4].x - ox, it[4].y - oy),
            )
        elif op == "re":
            rr = it[1]
            sh.draw_rect(pymupdf.Rect(rr.x0 - ox, rr.y0 - oy, rr.x1 - ox, rr.y1 - oy))
    sh.finish(fill=(0, 0, 0), color=None, even_odd=bool(d.get("even_odd", True)))
    sh.commit()
    pix = n_pg.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
    return pix.tobytes("png")


def _ocr_png(png_bytes: bytes) -> str:
    b64 = base64.b64encode(png_bytes).decode()
    body = json.dumps({
        "model": OCR_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Text Recognition:\nPreserve spaces and line breaks."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]}],
        "max_tokens": 24,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(OCR_URL, data=body, headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with _OPENER.open(req, timeout=30) as resp:
                return json.loads(resp.read())["choices"][0]["message"]["content"].strip()
        except Exception:
            if attempt == 2:
                return ""
    return ""


def _clean_lot_text(raw: str) -> str | None:
    s = re.sub(r"[^0-9A-Za-z\-]", "", (raw or "").upper())
    s = s.strip("-")
    if not s or not any(ch.isdigit() for ch in s):
        return None
    # Strip leading '?' or stray single-letter noise
    return normalize_lot_label(s)


def _apply_matrix(geom, m):
    def fn(x, y, z=None):
        e = x * m[0, 0] + y * m[1, 0] + m[2, 0]
        n = x * m[0, 1] + y * m[1, 1] + m[2, 1]
        return (e, n)
    return shp_transform(fn, geom)


def process_sheet(sheet: str, idx_polys_utm: list[Polygon], idx_info: dict, expected_keys: set[str], ocr_workers: int = 12, ocr_cache: dict | None = None):
    if ocr_cache is None:
        ocr_cache = {}
    pdf_path = C.raw_pdf_path(sheet)
    active_pt, gray_pt, red_drws, water_pt = _extract_sheet_vectors(pdf_path)
    tr = _lock_sheet_to_index(active_pt, gray_pt, idx_polys_utm, idx_info, sheet)
    M = np.array(tr["pt_to_utm"], dtype=np.float64)

    polys_utm = [_apply_matrix(g, M) for g in active_pt]
    # Remove exact duplicates after transform
    dedup_utm = []
    seen = set()
    for g in polys_utm:
        k = (round(g.centroid.x, 1), round(g.centroid.y, 1), round(g.area, 1))
        if k not in seen:
            seen.add(k)
            dedup_utm.append(g)
    polys_utm = dedup_utm

    # OCR isolated red vector labels concurrently
    def work_red(args):
        ri, d = args
        r = d["rect"]
        ck = f"{sheet}:{r.x0:.1f},{r.y0:.1f},{r.x1:.1f},{r.y1:.1f}"
        if ck in ocr_cache:
            raw = ocr_cache[ck]
        else:
            png = _render_red_png(d)
            raw = _ocr_png(png)
            ocr_cache[ck] = raw
        lot = _clean_lot_text(raw)
        cx, cy = 0.5 * (r.x0 + r.x1), 0.5 * (r.y0 + r.y1)
        e = cx * M[0, 0] + cy * M[1, 0] + M[2, 0]
        n = cx * M[0, 1] + cy * M[1, 1] + M[2, 1]
        return {"idx": ri, "raw": raw, "lot": lot, "x": float(e), "y": float(n)}

    red_labels = []
    if red_drws:
        with concurrent.futures.ThreadPoolExecutor(max_workers=ocr_workers) as ex:
            red_labels = list(ex.map(work_red, enumerate(red_drws)))

    # Assign labels to containing polygons (smallest containing polygon first!)
    face_lbs = {i: [] for i in range(len(polys_utm))}
    unplaced = []
    tree = STRtree(polys_utm) if polys_utm else None
    for lb in red_labels:
        if not lb["lot"] or tree is None:
            unplaced.append(lb)
            continue
        pt = Point(lb["x"], lb["y"])
        hits = [int(i) for i in tree.query(pt) if polys_utm[int(i)].covers(pt)]
        if hits:
            hits.sort(key=lambda i: polys_utm[i].area)
            face_lbs[hits[0]].append(lb)
        else:
            # Try nearest unlabeled polygon within 35 m
            buf = pt.buffer(35.0)
            cands = [(int(i), polys_utm[int(i)].distance(pt)) for i in tree.query(buf) if not face_lbs[int(i)]]
            cands = [c for c in cands if c[1] <= 30.0]
            if cands:
                cands.sort(key=lambda x: x[1])
                face_lbs[cands[0][0]].append({**lb, "snapped_m": round(cands[0][1], 1)})
            else:
                unplaced.append(lb)

    # Keep all labeled polygons (and check unlabeled ones > 0.05 ac so we don't drop Z-hooked parts!)
    polys_out = []
    for i, g in enumerate(polys_utm):
        lbs = face_lbs[i]
        if not lbs and g.area < 200.0:
            continue
        # Drop nested duplicate container outlines enclosing >= 4 labeled centroids
        if not lbs:
            enclosed = sum(
                1 for j in tree.query(g)
                if j != i and face_lbs[int(j)] and g.contains(polys_utm[int(j)].representative_point())
            )
            if enclosed >= 4:
                continue
        chosen = None
        if len(lbs) == 1:
            chosen = lbs[0]
        elif len(lbs) > 1:
            rp = g.representative_point()
            chosen = sorted(lbs, key=lambda x: np.hypot(x["x"] - rp.x, x["y"] - rp.y))[0]
        polys_out.append({
            "id": i,
            "geometry_utm": mapping(g),
            "area_m2": round(g.area, 2),
            "area_acres": round(g.area * _ACRES_PER_M2, 3),
            "lot": chosen["lot"] if chosen else None,
            "label_raw": chosen["raw"] if chosen else "",
            "all_labels": [x["raw"] for x in lbs],
            "snapped_m": chosen.get("snapped_m", 0.0) if chosen else None,
        })

    found = set(canonical_map_lot(sheet, p["lot"]) for p in polys_out if p["lot"])
    matched = found & expected_keys
    n_multi = sum(1 for p in polys_out if len(p["all_labels"]) > 1)
    n_unlbl = sum(1 for p in polys_out if not p["lot"])
    tot_ac = sum(p["area_acres"] for p in polys_out)

    out = {
        "sheet": sheet,
        "georef": tr,
        "n_polys": len(polys_out),
        "n_red_labels": len(red_labels),
        "n_expected_roll": len(expected_keys),
        "n_matched_roll": len(matched),
        "n_multi_label": n_multi,
        "n_unlabeled": n_unlbl,
        "n_unplaced": len(unplaced),
        "total_acres": round(tot_ac, 2),
        "missing_roll_keys": sorted(expected_keys - found),
        "extra_map_keys": sorted(found - expected_keys),
        "unplaced_labels": unplaced,
        "polys": polys_out,
    }
    with open(os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json"), "w") as f:
        json.dump(out, f)

    print(
        f"Map_{sheet:2s}: 1\"={tr['ft_per_in']:3.0f}' th={tr['theta_ccw_deg']:6.2f} inl={tr['n_inliers']:3d}/{tr['n_anchors']:3d} "
        f"err={tr['med_centroid_err_m']:4.2f}m  polys={len(polys_out):3d} ({tot_ac:6.1f} ac)  "
        f"red={len(red_labels):3d}  roll={len(matched):3d}/{len(expected_keys):3d}  "
        f"multi={n_multi:2d}  unlbl={n_unlbl:3d}  unpl={len(unplaced):2d}",
        flush=True,
    )
    return tr, out


def plot_overview(all_out: dict[str, dict]):
    cousub_utm = G.load_cousub_utm()
    minx, miny, maxx, maxy = cousub_utm.bounds
    pad = 300.0
    minx -= pad; miny -= pad; maxx += pad; maxy += pad
    W = 1800
    scale = W / (maxx - minx)
    H = int(round((maxy - miny) * scale))
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)

    def to_img(coords):
        arr = np.asarray(coords, dtype=np.float64)[:, :2]
        return np.column_stack([(arr[:, 0] - minx) * scale, H - (arr[:, 1] - miny) * scale]).astype(np.int32)

    rng = np.random.default_rng(7)
    colors = {str(i): [int(c) for c in rng.integers(120, 238, size=3)] for i in range(1, 33)}
    for s, out in all_out.items():
        for p in out["polys"]:
            if not p["lot"]:
                continue
            g = shape(p["geometry_utm"])
            ext = to_img(list(g.exterior.coords))
            cv2.fillPoly(canvas, [ext], colors[s])
            for hr in g.interiors:
                cv2.fillPoly(canvas, [to_img(list(hr.coords))], (255, 255, 255))
            cv2.polylines(canvas, [ext], True, (50, 50, 50), 1)
    cv2.polylines(canvas, [to_img(list(cousub_utm.exterior.coords))], True, (0, 0, 220), 2)
    path = os.path.join(C.QA_DIR, "georef_sheets_vs_tiger.png")
    cv2.imwrite(path, canvas)
    print(f"Wrote QA overview: {path}", flush=True)


def main():
    C.ensure_dirs()
    idx_info, idx_polys_utm = georeference_index()
    georef = {"index": idx_info}
    tax_roll = json.load(open(TAX_ROLL_JSON))
    keys_by_map: dict[str, set[str]] = {s: set() for s in C.ALL_SHEETS}
    for r in tax_roll["records"]:
        for ml in r["map_lots"]:
            keys_by_map[ml["map"]].add(ml["canonical_key"])

    cache_path = os.path.join(C.WORK_DIR, "ocr_cache.json")
    ocr_cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    all_out = {}
    tot_m, tot_e = 0, 0
    for s in C.ALL_SHEETS:
        tr, out = process_sheet(s, idx_polys_utm, idx_info, keys_by_map[s], ocr_workers=12, ocr_cache=ocr_cache)
        georef[s] = tr
        all_out[s] = out
        tot_m += out["n_matched_roll"]
        tot_e += out["n_expected_roll"]
    with open(cache_path, "w") as f:
        json.dump(ocr_cache, f)

    with open(os.path.join(C.WORK_DIR, "georef.json"), "w") as f:
        json.dump(georef, f, indent=2)
    plot_overview(all_out)
    print(f"TOTAL FIRST PASS: {tot_m}/{tot_e} ({100*tot_m/max(1,tot_e):.1f}%) distinct tax-roll keys matched!", flush=True)


if __name__ == "__main__":
    main()
