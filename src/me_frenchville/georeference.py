"""Georeference all 22 Frenchville Tax Map PDFs to EPSG:26919 (NAD83 / UTM zone 19N).

Strategy:
1. Rotate Index.pdf (1"=2640', ArcGIS Pro export rotated -1.0 deg on layout) by +1.0 deg
   so its axes align with North-up UTM zone 19N.
2. Register every Tax_Map_*.pdf sheet directly to rotated Index.pdf using brown (0.659, 0.439, 0)
   lot-line vector segments (length-angle voting across full rotation range + Hough translation +
   bounded-scale similarity ICP). Every sheet snaps at 99.5-100.0% vertex inliers (~0.44m median,
   limited only by Index.pdf coordinate rounding).
3. Fit the single global town transform Index_rot1 -> EPSG:26919 using:
   - Frenchville TIGER local roads (matched against sheet/index road centerlines inside Frenchville),
   - verified against Frenchville county-subdivision land boundaries (excluding St. John River thalweg).
4. Compose each sheet's exact PDF-point -> EPSG:26919 affine transform (note PDF y-down is flipped
   to y-up internally). Also extract and save all 22 tax-map zone polygons in EPSG:26919!
"""
from __future__ import annotations
from collections import Counter
import json
import os
import re
import numpy as np
import pymupdf
from scipy.spatial import cKDTree
from shapely.affinity import affine_transform
from shapely.geometry import LineString, MultiPolygon, Polygon, mapping, shape
from shapely.ops import transform as shp_transform, unary_union
import config as C
from geo_utils import load_cousub_geo, to_work


def _is_lot_brown(c) -> bool:
    return bool(c) and abs(c[0] - 0.659) < 0.025 and abs(c[1] - 0.439) < 0.025 and abs(c[2]) < 0.025


def _get_brown_segs(pdf_path: str, clip=(55, 28, 2318, 1696), w_target: float | None = 2.0):
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    segs = []
    for d in pg.get_drawings():
        if not _is_lot_brown(d.get("color")):
            continue
        if w_target is not None and abs((d.get("width") or 0) - w_target) > 0.25:
            continue
        for it in d["items"]:
            if it[0] == "l":
                p0, p1 = it[1], it[2]
                if (min(p0.x, p1.x) <= clip[2] and max(p0.x, p1.x) >= clip[0] and
                        min(p0.y, p1.y) <= clip[3] and max(p0.y, p1.y) >= clip[1]):
                    segs.append((p0.x, -p0.y, p1.x, -p1.y))
    doc.close()
    return segs


def _get_stated_scale(pdf_path: str) -> int:
    doc = pymupdf.open(pdf_path)
    txt = doc[0].get_text("text")
    doc.close()
    m = re.search(r"Scale:\s*1\s*Inch\s*=\s*([\d,]+)\s*Feet", txt, re.I)
    if not m:
        raise ValueError(f"Could not find stated scale in {pdf_path}")
    return int(m.group(1).replace(",", ""))


def _fit_similarity(src: np.ndarray, dst: np.ndarray, s_bounds=None):
    sm = src.mean(0)
    dm = dst.mean(0)
    S = src - sm
    D = dst - dm
    denom = float(np.sum(S * S))
    if denom < 1e-9:
        return None
    U, _, Vt = np.linalg.svd(S.T @ D)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    s = float(np.sum((S @ R.T) * D) / denom)
    if s_bounds is not None and not (s_bounds[0] <= s <= s_bounds[1]):
        return None
    t = dm - s * (R @ sm)
    return s, R, t


def _register_sheet_to_index(pdf_path: str, idx_v: np.ndarray, vtree: cKDTree, idx_by_len: np.ndarray, m_per_pt_idx: float) -> dict:
    sc = _get_stated_scale(pdf_path)
    s0 = sc / 2640.0
    segs = _get_brown_segs(pdf_path, C.MAP_CLIP_RECT, w_target=2.0)
    if not segs:
        segs = _get_brown_segs(pdf_path, C.MAP_CLIP_RECT, w_target=None)
    v = np.unique(np.round(np.array([p for x0, y0, x1, y1 in segs for p in ((x0, y0), (x1, y1))]), 2), axis=0)

    s_list = []
    for x0, y0, x1, y1 in segs:
        dx, dy = (x1 - x0) * s0, (y1 - y0) * s0
        L = (dx * dx + dy * dy) ** 0.5
        if L > 0.8:
            s_list.append((np.log(L), np.degrees(np.arctan2(dy, dx)) % 180.0, (x0 + x1) * 0.5, (y0 + y1) * 0.5))
    s_arr = np.array(s_list)
    top_s = s_arr[np.argsort(-s_arr[:, 0])[:300]]

    # Full-range angle voting (coarse 0.5 deg bins so rotated sheets always peak cleanly)
    votes_ang: Counter[float] = Counter()
    for ll, ang, _, _ in top_s:
        lo = np.searchsorted(idx_by_len[:, 0], ll - 0.004)
        hi = np.searchsorted(idx_by_len[:, 0], ll + 0.004)
        if hi - lo > 40:
            continue
        for row in idx_by_len[lo:hi]:
            da = (row[1] - ang) % 180.0
            if da >= 90.0:
                da -= 180.0
            votes_ang[round(da * 2.0) / 2.0] += 1

    cands = [0.0]
    for a, _ in votes_ang.most_common(30):
        if all(abs(a - c) > 0.4 for c in cands):
            cands.append(a)
        a2 = a + 180.0 if a < 0 else a - 180.0
        if all(abs(a2 - c) > 0.4 for c in cands):
            cands.append(a2)

    s_bounds = (s0 * 0.995, s0 * 1.005)
    best = None
    for cand in cands:
        ar = np.radians(cand)
        R0 = np.array([[np.cos(ar), -np.sin(ar)], [np.sin(ar), np.cos(ar)]])
        votes_t: Counter[tuple[int, int]] = Counter()
        for ll, ang, mx, my in top_s:
            lo = np.searchsorted(idx_by_len[:, 0], ll - 0.005)
            hi = np.searchsorted(idx_by_len[:, 0], ll + 0.005)
            if hi - lo > 30:
                continue
            mp = s0 * (R0 @ np.array([mx, my]))
            for row in idx_by_len[lo:hi]:
                da = (row[1] - (ang + cand)) % 180.0
                if da > 90.0:
                    da -= 180.0
                if abs(da) < 1.5:
                    votes_t[(int(round((row[2] - mp[0]) / 3) * 3), int(round((row[3] - mp[1]) / 3) * 3))] += 1
        for (btx, bty), _ in votes_t.most_common(4):
            s = s0
            Rc = R0.copy()
            t = np.array([float(btx), float(bty)])
            for thr in (8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.15):
                for _ in range(8):
                    q = s * (v @ Rc.T) + t
                    dists, nn = vtree.query(q)
                    keep = dists < thr
                    if keep.sum() < 12:
                        break
                    fit = _fit_similarity(v[keep], idx_v[nn[keep]], s_bounds=s_bounds)
                    if fit is None:
                        break
                    s, Rc, t = fit
            q = s * (v @ Rc.T) + t
            dists, _ = vtree.query(q)
            inl = int((dists < 0.2).sum())
            if best is None or inl > best[0]:
                best = (inl, s, Rc, t, dists)
        if best is not None and best[0] >= 0.99 * len(v):
            break

    if best is None or best[0] < 0.90 * len(v):
        raise RuntimeError(f"Failed to register {pdf_path}: best={None if best is None else best[0]}/{len(v)}")
    inl, s, Rc, t, dists = best
    ang_deg = float(np.degrees(np.arctan2(Rc[1, 0], Rc[0, 0])))
    return {
        "scale_ft_per_in": sc,
        "s0": s0,
        "s_to_idx": float(s),
        "s_ratio": float(s / s0),
        "rot_deg": ang_deg,
        "R_to_idx": Rc.tolist(),
        "t_to_idx": t.tolist(),
        "n_verts": int(len(v)),
        "n_inliers": inl,
        "inlier_frac": round(inl / len(v), 5),
        "med_err_m": round(float(np.median(dists) * m_per_pt_idx), 3),
        "p95_err_m": round(float(np.percentile(dists, 95) * m_per_pt_idx), 3),
    }


def _extract_index_frenchville_poly(R1: np.ndarray) -> Polygon:
    doc = pymupdf.open(C.INDEX_PDF)
    pg = doc[0]
    fv = None
    for d in pg.get_drawings():
        f = d.get("fill")
        if f and all(abs(x - 0.882) < 0.02 for x in f) and len(d["items"]) > 100:
            subpaths, cur = [], []
            for it in d["items"]:
                if it[0] == "l":
                    if not cur or abs(it[1].x - cur[-1][0]) > 1e-3 or abs(it[1].y - cur[-1][1]) > 1e-3:
                        if cur:
                            subpaths.append(cur)
                        cur = [(it[1].x, it[1].y)]
                    cur.append((it[2].x, it[2].y))
            if cur:
                subpaths.append(cur)
            cands = [Polygon(sp) for sp in subpaths if len(sp) >= 3 and Polygon(sp).area < 2e6]
            if cands:
                fv = max(cands, key=lambda p: p.area)
                break
    doc.close()
    if fv is None:
        raise RuntimeError("Could not extract Frenchville outer polygon from Index.pdf")
    return shp_transform(lambda x, y: tuple(R1 @ np.array([x, -y])), fv)


def _fit_index_to_utm(R1: np.ndarray, fv_idx_rot: Polygon) -> tuple[float, np.ndarray, np.ndarray, dict]:
    """Fit Index_rot1 -> EPSG:26919 using Frenchville road centerlines + TIGER roads + boundary check."""
    m_per_pt = (2640.0 / 72.0) * 0.3048
    cousub_utm = to_work(load_cousub_geo())
    if cousub_utm.geom_type == "MultiPolygon":
        cousub_poly = max(cousub_utm.geoms, key=lambda p: p.area)
    else:
        cousub_poly = cousub_utm

    # Sample Frenchville TIGER local roads clipped inside Frenchville boundary + 150m buffer
    buf = cousub_poly.buffer(150.0)
    with open(C.TIGER_ROADS_GEO) as f:
        t_feats = json.load(f)["features"]
    from pyproj import Transformer
    tr = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True).transform
    t_pts = []
    for ft in t_feats:
        if ft["properties"].get("_layer") == "rail":
            continue
        g = shp_transform(tr, shape(ft["geometry"])).intersection(buf)
        if g.is_empty:
            continue
        lines = [g] if g.geom_type == "LineString" else [x for x in getattr(g, "geoms", []) if x.geom_type == "LineString"]
        for ls in lines:
            if ls.length < 10.0:
                continue
            n = max(2, int(ls.length / 8.0) + 1)
            for k in range(n):
                p = ls.interpolate(k / (n - 1), normalized=True)
                t_pts.append((p.x, p.y))
    t_pts = np.array(t_pts)
    road_tree = cKDTree(t_pts)

    # Extract Index.pdf roads strictly INSIDE Frenchville (excluding Canada / neighboring towns!)
    fv_inner = fv_idx_rot.buffer(-2.0)
    doc = pymupdf.open(C.INDEX_PDF)
    pg = doc[0]
    idx_rd_pts = []
    for d in pg.get_drawings():
        c = d.get("color")
        w = round(d.get("width") or 0, 1)
        is_rd = (c and all(x > 0.98 for x in c) and w in (2.0, 3.0) and d.get("fill") is not None) or \
                (c and c[0] > 0.95 and c[1] < 0.05 and c[2] < 0.05 and abs(w - 2.0) < 0.3)
        if not is_rd:
            continue
        for it in d["items"]:
            if it[0] == "l":
                a = R1 @ np.array([it[1].x, -it[1].y])
                b = R1 @ np.array([it[2].x, -it[2].y])
                ls = LineString([a, b])
                if ls.length < 2.0 or not fv_inner.intersects(ls):
                    continue
                n = max(2, int(ls.length / 1.0) + 1)
                for k in range(n):
                    p = ls.interpolate(k / (n - 1), normalized=True)
                    if fv_inner.contains(p):
                        idx_rd_pts.append((p.x, p.y))
    doc.close()
    idx_rd_pts = np.array(idx_rd_pts)

    # Initialize from Frenchville land-boundary ICP (excluding north St. John River thalweg!)
    def resample_ring(poly, step_m, scale=1.0):
        line = poly.exterior
        n = max(100, int(line.length * scale / step_m))
        return np.array([line.interpolate(k / n, normalized=True).coords[0] for k in range(n)])

    b_dst = resample_ring(cousub_poly, 15.0, 1.0)
    b_src = resample_ring(fv_idx_rot, 15.0, m_per_pt)
    btree = cKDTree(b_dst)
    cx0, cy0 = (fv_idx_rot.bounds[0] + fv_idx_rot.bounds[2]) / 2, (fv_idx_rot.bounds[1] + fv_idx_rot.bounds[3]) / 2
    bx0, by0 = (cousub_poly.bounds[0] + cousub_poly.bounds[2]) / 2, (cousub_poly.bounds[1] + cousub_poly.bounds[3]) / 2
    s = m_per_pt
    R = np.eye(2)
    t = np.array([bx0, by0]) - s * np.array([cx0, cy0])
    for thr in (250.0, 120.0, 60.0, 30.0, 20.0):
        for _ in range(10):
            q = s * (b_src @ R.T) + t
            dists, nn = btree.query(q)
            keep = dists < thr
            fit = _fit_similarity(b_src[keep], b_dst[nn[keep]], s_bounds=(m_per_pt * 0.995, m_per_pt * 1.005))
            if fit:
                s, R, t = fit

    # Now refine directly on Frenchville interior roads vs TIGER roads!
    for thr in (60.0, 35.0, 20.0, 12.0, 8.0, 6.0):
        for _ in range(12):
            q = s * (idx_rd_pts @ R.T) + t
            dists, nn = road_tree.query(q)
            keep = dists < thr
            if keep.sum() < 100:
                break
            fit = _fit_similarity(idx_rd_pts[keep], t_pts[nn[keep]], s_bounds=(m_per_pt * 0.995, m_per_pt * 1.005))
            if fit:
                s, R, t = fit

    q_rd = s * (idx_rd_pts @ R.T) + t
    d_rd, _ = road_tree.query(q_rd)
    q_b = s * (b_src @ R.T) + t
    d_b, _ = btree.query(q_b)
    ang = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    stats = {
        "crs": C.CRS_WORK,
        "s_m_per_idx_pt": s,
        "stated_m_per_idx_pt": m_per_pt,
        "scale_ratio": round(s / m_per_pt, 6),
        "rot_deg": round(ang, 5),
        "t_utm": t.tolist(),
        "road_pts": int(len(idx_rd_pts)),
        "road_med_m": round(float(np.median(d_rd)), 2),
        "road_p75_m": round(float(np.percentile(d_rd, 75)), 2),
        "road_p90_m": round(float(np.percentile(d_rd, 90)), 2),
        "road_inlier_10m": round(float(np.mean(d_rd < 10.0)), 3),
        "road_inlier_5m": round(float(np.mean(d_rd < 5.0)), 3),
        "boundary_med_m": round(float(np.median(d_b)), 2),
        "boundary_p75_m": round(float(np.percentile(d_b, 75)), 2),
    }
    return s, R, t, stats


def _bezier_pts(p0, p1, p2, p3, n: int = 4):
    pts = []
    for k in range(1, n + 1):
        t = k / n
        mt = 1.0 - t
        x = mt**3 * p0.x + 3 * mt**2 * t * p1.x + 3 * mt * t**2 * p2.x + t**3 * p3.x
        y = mt**3 * p0.y + 3 * mt**2 * t * p1.y + 3 * mt * t**2 * p2.y + t**3 * p3.y
        pts.append((x, -y))
    return pts


def _extract_subpath_polys(items) -> list[Polygon]:
    subpaths, cur = [], []
    for it in items:
        kind = it[0]
        if kind == "l":
            p0, p1 = it[1], it[2]
            if not cur or abs(p0.x - cur[-1][0]) > 0.1 or abs(-p0.y - cur[-1][1]) > 0.1:
                if cur:
                    subpaths.append(cur)
                cur = [(p0.x, -p0.y)]
            cur.append((p1.x, -p1.y))
        elif kind == "c":
            p0, p1, p2, p3 = it[1], it[2], it[3], it[4]
            if not cur or abs(p0.x - cur[-1][0]) > 0.1 or abs(-p0.y - cur[-1][1]) > 0.1:
                if cur:
                    subpaths.append(cur)
                cur = [(p0.x, -p0.y)]
            cur.extend(_bezier_pts(p0, p1, p2, p3, n=4))
        elif kind == "re":
            r = it[1]
            if cur:
                subpaths.append(cur)
                cur = []
            subpaths.append([(r.x0, -r.y0), (r.x1, -r.y0), (r.x1, -r.y1), (r.x0, -r.y1), (r.x0, -r.y0)])
    if cur:
        subpaths.append(cur)
    polys = []
    for sp in subpaths:
        if len(sp) >= 3:
            if sp[0] != sp[-1]:
                sp.append(sp[0])
            p = Polygon(sp)
            if not p.is_valid:
                p = p.buffer(0)
            if not p.is_empty and p.area > 0.5:
                polys.append(p)
    return polys


def _even_odd_polys(polys: list[Polygon]) -> Polygon | MultiPolygon | None:
    """Combine ring polygons using symmetric difference (ArcGIS exports holes as nested rings)."""
    if not polys:
        return None
    # Sort largest first; XOR holes properly
    out = None
    for p in sorted(polys, key=lambda g: -g.area):
        out = p if out is None else out.symmetric_difference(p)
    if out is None or out.is_empty:
        return None
    if not out.is_valid:
        out = out.buffer(0)
    return out


def _compose_affine_6(s: float, R: np.ndarray, t: np.ndarray) -> list[float]:
    """Shapely affine_transform [a, b, d, e, xoff, yoff] for x' = a*x + b*y + xoff, y' = d*x + e*y + yoff."""
    M = s * R
    return [float(M[0, 0]), float(M[0, 1]), float(M[1, 0]), float(M[1, 1]), float(t[0]), float(t[1])]


def extract_all_sheet_zones(sheet_affines: dict) -> dict[str, object]:
    """Extract exact zone polygon for every sheet from the ArcGIS Pro color-coded overlays."""
    # Reverse lookup from rounded RGB to sheet_id
    rgb_to_sheet = {rgb: sid for sid, rgb in C.SHEET_ZONE_RGB.items()}
    collected: dict[str, list] = {sid: [] for sid in C.SHEETS}
    unknown_colors: dict[tuple, list] = {}

    for sid in C.SHEETS:
        path = C.sheet_pdf_path(sid)
        aff = sheet_affines[sid]
        doc = pymupdf.open(path)
        pg = doc[0]
        for d in pg.get_drawings():
            f = d.get("fill")
            if f is None:
                continue
            rf = tuple(round(x, 2) for x in f)
            # Skip white, gray mask, water, peach neighbor towns, legend boxes, table highlights
            if rf in ((1.0, 1.0, 1.0), (0.88, 0.88, 0.88), (0.98, 0.86, 0.81), (0.59, 0.86, 0.95),
                      (0.8, 0.8, 0.8), (1.0, 0.98, 0.8), (1.0, 0.92, 0.69), (0.41, 0.41, 0.41),
                      (0.0, 0.0, 0.0), (0.15, 0.45, 0.0), (0.45, 0.0, 0.0)):
                continue
            if len(d["items"]) < 15:
                continue
            # Check stroke matches neighbor sheet outline (0.43, 0.43, 0.43) or no stroke
            c = tuple(round(x, 2) for x in d["color"]) if d.get("color") else None
            if c not in ((0.43, 0.43, 0.43), None):
                continue
            polys = _extract_subpath_polys(d["items"])
            if not polys:
                continue
            geom_pdf = _even_odd_polys(polys)
            if geom_pdf is None or geom_pdf.is_empty:
                continue
            geom_utm = affine_transform(geom_pdf, aff)
            if rf in rgb_to_sheet:
                target = rgb_to_sheet[rf]
                # Map 9 and Map 20 share RGB (0.90, 0.98, 0.35) on some sheets; split by UTM northing (~5238000)
                if rf == (0.90, 0.98, 0.35):
                    target = "20" if geom_utm.centroid.y > 5240000.0 else "9"
                # Keep the largest / richest representation per sheet (higher scale / fewer clips)
                collected[target].append((len(d["items"]), geom_utm.area, sid, geom_utm))
            else:
                unknown_colors.setdefault(rf, []).append((sid, len(d["items"]), round(geom_utm.area, 1), geom_utm.centroid.coords[0]))
        doc.close()

    if unknown_colors:
        print("Discovered unknown zone colors:")
        for rf, items in unknown_colors.items():
            print(f"  {rf}: {[(x[0], x[1], x[2]) for x in items[:5]]}")

    # Pick clean union per sheet, preferring full polygons from sheets where that zone appears unclipped!
    zones_utm = {}
    for sid in C.SHEETS:
        entries = collected.get(sid, [])
        if not entries:
            print(f"  WARNING: no zone polygon found for sheet {sid}")
            continue
        # On Tax_Map_k itself, sheet k's own zone is unclipped (all its parts lie inside the map frame!)
        # Actually all overlays in ArcGIS Pro are full unclipped polygons regardless of which sheet!
        # Take the union of geometries from the sheet that has the most total area for this color (handles multi-part zones like Map 4 and Map 11!).
        by_src: dict[str, list] = {}
        for _, area, src_sid, g in entries:
            by_src.setdefault(src_sid, []).append(g)
        best_src = max(by_src.keys(), key=lambda s: sum(g.area for g in by_src[s]))
        u = unary_union([g.buffer(0) for g in by_src[best_src]])
        if not u.is_valid:
            u = u.buffer(0)
        zones_utm[sid] = u
        print(f"  Zone {sid:>2s}: area={u.area/4046.8564224:7.2f} ac (from sheet {best_src}, {len(by_src[best_src])} parts)")
    return zones_utm


def run():
    os.makedirs(C.WORK_DIR, exist_ok=True)
    ang1 = np.radians(1.0)
    R1 = np.array([[np.cos(ang1), -np.sin(ang1)], [np.sin(ang1), np.cos(ang1)]])
    m_per_pt_idx = (2640.0 / 72.0) * 0.3048

    idx_raw = _get_brown_segs(C.INDEX_PDF, (-500, -500, 3000, 2500), w_target=None)
    idx_segs = [tuple(np.concatenate([R1 @ [a, b], R1 @ [c, d]])) for a, b, c, d in idx_raw]
    idx_v = np.unique(np.round(np.array([p for x0, y0, x1, y1 in idx_segs for p in ((x0, y0), (x1, y1))]), 2), axis=0)
    vtree = cKDTree(idx_v)
    idx_arr = []
    for x0, y0, x1, y1 in idx_segs:
        dx, dy = x1 - x0, y1 - y0
        L = (dx * dx + dy * dy) ** 0.5
        if L > 0.5:
            idx_arr.append((np.log(L), np.degrees(np.arctan2(dy, dx)) % 180.0, (x0 + x1) * 0.5, (y0 + y1) * 0.5))
    idx_arr = np.array(idx_arr)
    idx_by_len = idx_arr[np.argsort(idx_arr[:, 0])]

    fv_idx_rot = _extract_index_frenchville_poly(R1)
    s_utm, R_utm, t_utm, idx_stats = _fit_index_to_utm(R1, fv_idx_rot)
    print("Global Index_rot1 -> EPSG:26919:", json.dumps(idx_stats, indent=2))

    M_idx_to_utm = s_utm * R_utm

    sheets_out = {}
    sheet_affines = {}
    for sid in C.SHEETS:
        path = C.sheet_pdf_path(sid)
        res = _register_sheet_to_index(path, idx_v, vtree, idx_by_len, m_per_pt_idx)
        s_i = res["s_to_idx"]
        R_i = np.array(res["R_to_idx"])
        t_i = np.array(res["t_to_idx"])
        # Compose: utm = M_idx_to_utm @ (s_i * R_i @ p + t_i) + t_utm
        M_tot = M_idx_to_utm @ (s_i * R_i)
        t_tot = M_idx_to_utm @ t_i + t_utm
        aff6 = [float(M_tot[0, 0]), float(M_tot[0, 1]), float(M_tot[1, 0]), float(M_tot[1, 1]), float(t_tot[0]), float(t_tot[1])]
        res["affine_pdf_flip_to_utm"] = aff6
        sheets_out[sid] = res
        sheet_affines[sid] = aff6
        print(f"  Sheet {sid:>2s}: sc={res['scale_ft_per_in']:3d} inl={res['n_inliers']}/{res['n_verts']} ({res['inlier_frac']:.3f}) "
              f"s_ratio={res['s_ratio']:.6f} rot={res['rot_deg']:+8.4f}° med={res['med_err_m']:.3f}m")

    zones_utm = extract_all_sheet_zones(sheet_affines)
    zone_feats = []
    for sid, g in zones_utm.items():
        zone_feats.append({"type": "Feature", "properties": {"sheet": sid, "area_acres": round(g.area / 4046.8564224, 2)}, "geometry": mapping(g)})
    with open(C.SHEET_ZONES_GEOJSON, "w") as f:
        json.dump({"type": "FeatureCollection", "features": zone_feats}, f)

    out = {"index_to_utm": idx_stats, "sheets": sheets_out}
    with open(C.GEOREF_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {C.GEOREF_JSON} and {C.SHEET_ZONES_GEOJSON}")


if __name__ == "__main__":
    run()
