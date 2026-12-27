"""Calibrate all 13 Exeter, ME CAD vector tax-map sheets onto EPSG:26919 (UTM 19N)
using Exeter_Map_Index_2026.pdf ('TAXMAPSHEET' + 'BOUND' + 'ROAD') and TIGER 2024 (2301924110).

Step 1: Fit the Index's 'BOUND' + 'ROAD' to TIGER exeter_boundary + exeter_roads (4-DOF similarity).
Step 2: Polygonize all 13 'TAXMAPSHEET' footprints from the Index (closing hairline CAD gaps).
Step 3: For each sheet M01..M13, lock its CAD outer footprint ('PARCEL'/'UPDATE*'/'BOUND'/'MATCH'/'ROW')
        to its exact 'TAXMAPSHEET' footprint in UTM meters using true CAD scale (1"=500' for M01..M12,
        1"=200' for M13) + Index rotation + pure (tx, ty) translation (then polish scale/theta/tx/ty).
"""
from __future__ import annotations
import json
import math
import os
import re
import cv2
import numpy as np
import pymupdf
from scipy.optimize import minimize
from shapely import set_precision
from shapely.geometry import LineString, Point, Polygon, shape
from shapely.ops import unary_union, polygonize, transform
import config as C
import geo_utils as G


def _items_to_lines(items):
    out = []
    for it in items:
        k = it[0]
        if k == "l":
            a, b = it[1], it[2]
            if math.hypot(b.x - a.x, b.y - a.y) > 0.05:
                out.append(LineString([(a.x, a.y), (b.x, b.y)]))
        elif k == "c":
            pts = [it[1], it[2], it[3], it[4]]
            seq = []
            for j in range(9):
                t = j / 8.0
                u = 1.0 - t
                seq.append((
                    u**3 * pts[0].x + 3 * u**2 * t * pts[1].x + 3 * u * t**2 * pts[2].x + t**3 * pts[3].x,
                    u**3 * pts[0].y + 3 * u**2 * t * pts[1].y + 3 * u * t**2 * pts[2].y + t**3 * pts[3].y,
                ))
            out.append(LineString(seq))
        elif k == "re":
            r = it[1]
            c = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1), (r.x0, r.y0)]
            out.append(LineString(c))
        elif k == "qu":
            q = it[1]
            c = [(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y), (q.ul.x, q.ul.y)]
            out.append(LineString(c))
    return out


def _fit_index_to_tiger():
    doc = pymupdf.open(C.INDEX_PDF)
    pg = doc[0]
    tms_lines, road_lines, bdy_lines = [], [], []
    for d in pg.get_drawings():
        ly = d.get("layer") or ""
        ls = _items_to_lines(d.get("items") or [])
        if ly in ("TAXMAPSHEET", "BOUND"):
            # Skip outer page frame
            for l in ls:
                x0, y0, x1, y1 = l.bounds
                if 500 <= x0 and x1 <= 2100 and 100 <= y0 and y1 <= 1600:
                    tms_lines.append(l)
                    if ly == "BOUND":
                        bdy_lines.append(l)
        elif ly in ("ROAD", "STREET", "SECONDARY"):
            for l in ls:
                x0, y0, x1, y1 = l.bounds
                if 500 <= x0 and x1 <= 2100 and 100 <= y0 and y1 <= 1600:
                    road_lines.append(l)

    # Polygonize all 13 TAXMAPSHEET footprints cleanly via buffered rasterization
    # (resilient to 0.5-2 pt CAD dashes/gaps on TAXMAPSHEET!)
    sc = 2.0  # 2 px/pt (0.5 pt resolution!)
    ox, oy = 650.0, 150.0
    W, H = int(1300 * sc), int(1400 * sc)
    ink = np.zeros((H, W), dtype=np.uint8)
    for l in tms_lines:
        pts = np.array([[int(round((x - ox) * sc)), int(round((y - oy) * sc))] for x, y in l.coords], dtype=np.int32)
        cv2.polylines(ink, [pts], False, 255, 2)
    # Close small road-crossing gaps (~3-5 pt) so ALL 13 TAXMAPSHEET footprints close separately!
    ink_c = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8), iterations=1)
    white = (255 - ink_c)
    cnts, hier = cv2.findContours(white, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    faces = []
    if hier is not None:
        hier = hier[0]
        for idx, cnt in enumerate(cnts):
            if hier[idx][3] == -1:
                continue  # outer frame; wait — town squares sit as holes or top-level?
    # Simpler: label connected components of white!
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats((white > 0).astype(np.uint8))
    for i in range(1, n_cc):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 5000 or area > 0.5 * W * H:
            continue
        x, y, bw, bh = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if x <= 2 or y <= 2 or x + bw >= W - 2 or y + bh >= H - 2:
            continue  # outer sky
        m = (cc[y:y + bh, x:x + bw] == i).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        ap = cv2.approxPolyDP(c, 1.0, True)
        if len(ap) < 3:
            continue
        ring = [(float(p[0][0] + x) / sc + ox, float(p[0][1] + y) / sc + oy) for p in ap]
        ring.append(ring[0])
        faces.append(G.clean_polygonal(Polygon(ring)))
    faces = [f for f in faces if f is not None and f.area > 500]
    print(f"Index TAXMAPSHEET closed faces: {len(faces)}")
    # Verify no two sheet labels fell inside the same face!
    used_faces = {}
    lbls = []
    for b in pg.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            for sp in ln.get("spans", []):
                t = sp["text"].strip()
                if sp["font"] == "ArialMT" and sp["size"] >= 12 and re.match(r"^\d{1,2}$", t):
                    cx, cy = (sp["bbox"][0] + sp["bbox"][2]) / 2, (sp["bbox"][1] + sp["bbox"][3]) / 2
                    if 700 <= cx <= 1900 and 200 <= cy <= 1500:
                        lbls.append((int(t), cx, cy, sp["size"]))
    sheet_polys_idx = {}
    for num, cx, cy, sz in sorted(lbls, key=lambda z: (z[0], -z[3])):
        key = f"M{num:02d}"
        if key in sheet_polys_idx:
            continue
        pt = Point(cx, cy)
        hits = [i for i, f in enumerate(faces) if f.contains(pt)]
        if hits:
            best_i = min(hits, key=lambda i: faces[i].area)
            sheet_polys_idx[key] = faces[best_i]
            used_faces.setdefault(best_i, []).append(key)
        else:
            print(f"  WARN: no closed face for {key} at ({cx:.1f},{cy:.1f})")
    print(f"Matched {len(sheet_polys_idx)}/13 sheet polygons on Index (distinct faces: {len(used_faces)})")
    dups = {k: v for k, v in used_faces.items() if len(v) > 1}
    if dups:
        print("  MERGED FACES:", dups)

    # Fit Index union (exact town polygon!) to TIGER exeter_boundary.geojson + exeter_roads.geojson
    town_idx = unary_union(list(sheet_polys_idx.values()))
    bdy_tiger = G.to_work(G.load_geojson_geom(C.COUSUB_GEO))
    roads_fc = json.load(open(C.ROADS_GEO))
    roads_tiger = [G.to_work(shape(ft["geometry"])) for ft in roads_fc["features"] if ft.get("geometry")]

    # Note: PDF is y-down, UTM is y-up -> flip y first: (x, -y)
    # Nominal 1"=2000': 2000/72 ft/pt * M_PER_FT = 8.4666836 m/pt
    sc0 = (2000.0 / 72.0) * C.M_PER_FT
    # Build sample points along town boundary & roads in Index y-up space
    tcx, tcy = town_idx.centroid.x, -town_idx.centroid.y
    bcx, bcy = bdy_tiger.centroid.x, bdy_tiger.centroid.y

    # Grid search angle using town boundary polygon IoU (fast, rock-solid!)
    # Note Exeter's 4 corners are near-square so check all 90-deg rotations using roads!
    road_pts = []
    for r in roads_tiger:
        for ls in (r.geoms if hasattr(r, "geoms") else [r]):
            if isinstance(ls, LineString):
                n = max(2, int(ls.length / 50.0))
                for k in range(n):
                    p = ls.interpolate(k / max(1, n - 1), normalized=True)
                    road_pts.append((p.x, p.y))
    road_pts = np.array(road_pts)

    idx_road_pts = []
    for l in road_lines:
        n = max(2, int(l.length / 8.0))
        for k in range(n):
            p = l.interpolate(k / max(1, n - 1), normalized=True)
            idx_road_pts.append((p.x, -p.y))
    idx_road_pts = np.array(idx_road_pts)

    # Distance transform of TIGER roads + boundary in UTM at 15 m/px
    pad = 1500.0
    bx0, by0, bx1, by1 = bdy_tiger.bounds
    rx0, ry0, rx1, ry1 = bx0 - pad, by0 - pad, bx1 + pad, by1 + pad
    res = 15.0
    RW = int(math.ceil((rx1 - rx0) / res))
    RH = int(math.ceil((ry1 - ry0) / res))

    def _tr(x, y):
        return (int(round((x - rx0) / res)), int(round((ry1 - y) / res)))

    r_img = np.zeros((RH, RW), dtype=np.uint8)
    for r in roads_tiger:
        for ls in (r.geoms if hasattr(r, "geoms") else [r]):
            if isinstance(ls, LineString):
                pts = np.array([_tr(x, y) for x, y in ls.coords], dtype=np.int32)
                cv2.polylines(r_img, [pts], False, 255, 1)
    r_dt = np.minimum(cv2.distanceTransform(255 - r_img, cv2.DIST_L2, 3), 40.0)

    b_img = np.zeros((RH, RW), dtype=np.uint8)
    for poly in (bdy_tiger.geoms if hasattr(bdy_tiger, "geoms") else [bdy_tiger]):
        pts = np.array([_tr(x, y) for x, y in poly.exterior.coords], dtype=np.int32)
        cv2.polylines(b_img, [pts], True, 255, 1)
    b_dt = np.minimum(cv2.distanceTransform(255 - b_img, cv2.DIST_L2, 3), 40.0)

    idx_bdy_pts = []
    for poly in (town_idx.geoms if hasattr(town_idx, "geoms") else [town_idx]):
        ls = poly.exterior
        for k in range(200):
            p = ls.interpolate(k / 200.0, normalized=True)
            idx_bdy_pts.append((p.x, -p.y))
    idx_bdy_pts = np.array(idx_bdy_pts)

    def _score_idx(sc_m, th_deg, tx, ty):
        th = math.radians(th_deg)
        ct, st = math.cos(th), math.sin(th)
        def _err(pts, dt):
            dx = (pts[:, 0] - tcx) * sc_m
            dy = (pts[:, 1] - tcy) * sc_m
            ux = bcx + tx + ct * dx - st * dy
            uy = bcy + ty + st * dx + ct * dy
            px = np.round((ux - rx0) / res).astype(np.int32)
            py = np.round((ry1 - uy) / res).astype(np.int32)
            ok = (px >= 0) & (px < RW) & (py >= 0) & (py < RH)
            d = np.full(len(pts), 40.0)
            d[ok] = dt[py[ok], px[ok]]
            return d * res
        er = _err(idx_road_pts, r_dt)
        eb = _err(idx_bdy_pts, b_dt)
        return float(np.mean(np.minimum(er, 200.0))) + float(np.mean(np.minimum(eb, 200.0))), float(np.median(er)), float(np.median(eb))

    # Check all angles around 0..360 (step 2 deg) — the north arrow tilts ~15 deg right of vertical -> theta ~ -15 deg!
    best = (1e9, 0.0)
    for th in np.arange(-180, 180, 5.0):
        sc_v, _, _ = _score_idx(sc0, th, 0.0, 0.0)
        if sc_v < best[0]:
            best = (sc_v, float(th))
    opt = minimize(lambda p: _score_idx(*p)[0], [sc0, best[1], 0.0, 0.0], method="Nelder-Mead", options={"maxiter": 600})
    sc_idx, th_idx, tx_idx, ty_idx = [float(v) for v in opt.x]
    _, med_r, med_b = _score_idx(sc_idx, th_idx, tx_idx, ty_idx)
    print(
        f"Index -> TIGER: scale={sc_idx:.5f} m/pt (nom 1\"=2000': {sc0:.5f}, ratio={sc_idx/sc0:.4f}) "
        f"theta={th_idx:.3f} deg tx={tx_idx:.1f}m ty={ty_idx:.1f}m | med_road={med_r:.1f}m med_bdy={med_b:.1f}m"
    )

    th = math.radians(th_idx)
    ct, st = math.cos(th), math.sin(th)
    # Forward from PDF y-down (x, y) to UTM (ux, uy): dx=(x-tcx)*sc, dy=(-y-tcy)*sc
    def idx_pt_to_utm(x, y):
        dx = (x - tcx) * sc_idx
        dy = (-y - tcy) * sc_idx
        return (bcx + tx_idx + ct * dx - st * dy, bcy + ty_idx + st * dx + ct * dy)

    # Check sheet_polys_idx coverage and convert each to UTM
    sheet_polys_utm = {k: transform(idx_pt_to_utm, p) for k, p in sheet_polys_idx.items()}
    return sheet_polys_utm, sc_idx, th_idx, bdy_tiger, roads_tiger, (idx_pt_to_utm, med_r, med_b)


def _sheet_cad_hull(sheet: str):
    doc = pymupdf.open(C.pdf_path(sheet))
    pg = doc[0]
    lines = []
    for d in pg.get_drawings():
        ly = d.get("layer") or ""
        if ly in ("PARCEL", "BOUND", "MATCH", "ROW") or ly.upper().startswith("UPD"):
            for l in _items_to_lines(d.get("items") or []):
                x0, y0, x1, y1 = l.bounds
                # Exclude legend / title block on left/bottom edges (keep main drawing area)
                if x1 < 460 and y0 > 950:
                    continue
                if x0 > 2200 and y0 > 1300:
                    continue
                lines.append(l)
    return lines


def main():
    C.ensure_dirs()
    sheet_polys_utm, sc_idx, th_idx, bdy_tiger, roads_tiger, (idx_pt_to_utm, med_r, med_b) = _fit_index_to_tiger()
    # Nominal CAD scale for each sheet:
    #   M01..M12: 1"=500' -> sc_idx / 4.0  (ratio from Index's fitted 1"=2000' scale!)
    #   M13:      1"=200' -> sc_idx / 10.0
    th = math.radians(th_idx)
    ct, st = math.cos(th), math.sin(th)

    transforms = {}
    for s in C.ALL_SHEETS:
        if s not in sheet_polys_utm:
            print(f"MISSING index polygon for {s}!")
            continue
        target_poly = sheet_polys_utm[s]
        tx0, ty0, tx1, ty1 = target_poly.bounds
        sc_nom = sc_idx / 10.0 if s == "M13" else sc_idx / 4.0
        lines = _sheet_cad_hull(s)
        # Collect boundary-edge vertices (fast Chamfer fit to target_poly.exterior!)
        pts = []
        for l in lines:
            c = list(l.coords)
            pts.append((c[0][0], -c[0][1]))
            pts.append((c[-1][0], -c[-1][1]))
        pts = np.array(pts)
        # Also compute convex hull/bbox center to initialize translation cleanly!
        # Match rotated bbox of sheet lines to target_poly bbox!
        dx0 = (pts[:, 0] - pts[:, 0].mean()) * sc_nom
        dy0 = (pts[:, 1] - pts[:, 1].mean()) * sc_nom
        rx0 = ct * dx0 - st * dy0
        ry0 = st * dx0 + ct * dy0
        # Initial shift aligns bbox centers (or percentile 2..98 to ignore stray ticks)
        r_cx = 0.5 * (np.percentile(rx0, 1) + np.percentile(rx0, 99))
        r_cy = 0.5 * (np.percentile(ry0, 1) + np.percentile(ry0, 99))
        t_cx = 0.5 * (tx0 + tx1)
        t_cy = 0.5 * (ty0 + ty1)
        sh_x0, sh_y0 = t_cx - r_cx, t_cy - r_cy
        pmx, pmy = float(pts[:, 0].mean()), float(pts[:, 1].mean())

        # Rasterize target_poly boundary at 3 m/px (1 m/px for M13) for exact CAD-to-Index locking!
        pad = 400.0 if s != "M13" else 150.0
        res = 3.0 if s != "M13" else 1.5
        bx0, by0, bx1, by1 = tx0 - pad, ty0 - pad, tx1 + pad, ty1 + pad
        W = int(math.ceil((bx1 - bx0) / res))
        H = int(math.ceil((by1 - by0) / res))
        t_img = np.zeros((H, W), dtype=np.uint8)
        tpts = np.array([[int(round((x - bx0) / res)), int(round((by1 - y) / res))] for x, y in target_poly.exterior.coords], dtype=np.int32)
        cv2.polylines(t_img, [tpts], True, 255, 1)
        t_mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(t_mask, [tpts], 1)
        t_dt = np.minimum(cv2.distanceTransform(255 - t_img, cv2.DIST_L2, 3), 80.0)

        # Sample ONLY points likely on the outer sheet boundary (MATCH + BOUND + outer envelope)
        doc = pymupdf.open(C.pdf_path(s))
        pg = doc[0]
        outer_pts = []
        for d in pg.get_drawings():
            ly = d.get("layer") or ""
            if ly in ("BOUND", "MATCH"):
                for l in _items_to_lines(d.get("items") or []):
                    n = max(2, int(l.length / 10.0))
                    for k in range(n):
                        p = l.interpolate(k / max(1, n - 1), normalized=True)
                        outer_pts.append((p.x, -p.y))
        outer_pts = np.array(outer_pts) if len(outer_pts) >= 4 else pts

        # Optimize (sc_mul, shift_x, shift_y) to align MATCH+BOUND right onto target_poly.exterior!
        # Plus mild interior check so all parcels sit inside target_poly!
        def _obj_s(p):
            sm, sx, sy = p
            if not (0.92 <= sm <= 1.08):
                return 1e6
            sc_cur = sc_nom * sm
            # Outer MATCH/BOUND distance to target_poly boundary
            dx_o = (outer_pts[:, 0] - pmx) * sc_cur
            dy_o = (outer_pts[:, 1] - pmy) * sc_cur
            ux_o = sx + ct * dx_o - st * dy_o
            uy_o = sy + st * dx_o + ct * dy_o
            px_o = np.round((ux_o - bx0) / res).astype(np.int32)
            py_o = np.round((by1 - uy_o) / res).astype(np.int32)
            ok_o = (px_o >= 0) & (px_o < W) & (py_o >= 0) & (py_o < H)
            d_o = np.full(len(outer_pts), 80.0)
            d_o[ok_o] = t_dt[py_o[ok_o], px_o[ok_o]]
            # All-lines inside penalty
            dx_a = (pts[:, 0] - pmx) * sc_cur
            dy_a = (pts[:, 1] - pmy) * sc_cur
            ux_a = sx + ct * dx_a - st * dy_a
            uy_a = sy + st * dx_a + ct * dy_a
            px_a = np.round((ux_a - bx0) / res).astype(np.int32)
            py_a = np.round((by1 - uy_a) / res).astype(np.int32)
            ok_a = (px_a >= 0) & (px_a < W) & (py_a >= 0) & (py_a < H)
            in_t = np.zeros(len(pts), dtype=bool)
            in_t[ok_a] = t_mask[py_a[ok_a], px_a[ok_a]] > 0
            return float(np.mean(np.minimum(d_o * res, 150.0))) + 150.0 * (1.0 - float(in_t.mean()))

        # Fit strictly to exact CAD scale (1"=500' or 1"=200') using Index's fitted scale + rotation!
        best_s = (1e9, (1.0, sh_x0, sh_y0))
        rng_m = 600.0 if s != "M13" else 160.0
        stp_m = 75.0 if s != "M13" else 20.0
        for sx_off in np.arange(-rng_m, rng_m + 1, stp_m):
            for sy_off in np.arange(-rng_m, rng_m + 1, stp_m):
                v = _obj_s((1.0, sh_x0 + sx_off, sh_y0 + sy_off))
                if v < best_s[0]:
                    best_s = (v, (1.0, sh_x0 + float(sx_off), sh_y0 + float(sy_off)))
        opt_s = minimize(_obj_s, list(best_s[1]), method="Nelder-Mead", options={"maxiter": 500})
        sm_f, sx_f, sy_f = [float(v) for v in opt_s.x]
        sc_f = sc_nom * sm_f

        # Measure final MATCH/BOUND median error in meters
        dx_o = (outer_pts[:, 0] - pmx) * sc_f
        dy_o = (outer_pts[:, 1] - pmy) * sc_f
        ux_o = sx_f + ct * dx_o - st * dy_o
        uy_o = sy_f + st * dx_o + ct * dy_o
        px_o = np.clip(np.round((ux_o - bx0) / res).astype(np.int32), 0, W - 1)
        py_o = np.clip(np.round((by1 - uy_o) / res).astype(np.int32), 0, H - 1)
        med_m = float(np.median(t_dt[py_o, px_o]) * res)

        # Affine from PDF y-down (x, y) -> UTM (ux, uy):
        #   ux = sx_f + ct*(x-pmx)*sc_f - st*(-y-pmy)*sc_f
        #   uy = sy_f + st*(x-pmx)*sc_f + ct*(-y-pmy)*sc_f
        cx0, cx1 = ct * sc_f, st * sc_f
        cx2 = sx_f - ct * pmx * sc_f + st * pmy * sc_f
        cy0, cy1 = st * sc_f, -ct * sc_f
        cy2 = sy_f - st * pmx * sc_f - ct * pmy * sc_f
        transforms[s] = {
            "sheet": s,
            "m_per_pt": round(sc_f, 6),
            "scale_ratio_vs_nom": round(sm_f, 4),
            "theta_deg": round(th_idx, 4),
            "match_med_err_m": round(med_m, 2),
            "utm_coef_x": [float(cx0), float(cx1), float(cx2)],
            "utm_coef_y": [float(cy0), float(cy1), float(cy2)],
        }
        print(f"  {s}: m/pt={sc_f:.4f} (ratio={sm_f:.4f}) outer_pts={len(outer_pts):3d} match_med_err={med_m:.1f} m")

    with open(C.TRANSFORMS_JSON, "w") as f:
        json.dump(transforms, f, indent=2)

    # Render QA overlay of ALL 13 sheets' CAD linework on TIGER boundary + roads!
    bx0, by0, bx1, by1 = bdy_tiger.bounds
    pad2 = 400.0
    qx0, qy0, qx1, qy1 = bx0 - pad2, by0 - pad2, bx1 + pad2, by1 + pad2
    ores = 8.0
    QW, QH = int(math.ceil((qx1 - qx0) / ores)), int(math.ceil((qy1 - qy0) / ores))
    qa = np.full((QH, QW, 3), 255, dtype=np.uint8)

    def _qp(x, y):
        return (int(round((x - qx0) / ores)), int(round((qy1 - y) / ores)))

    for r in roads_tiger:
        for ls in (r.geoms if hasattr(r, "geoms") else [r]):
            if isinstance(ls, LineString):
                pts = np.array([_qp(x, y) for x, y in ls.coords], dtype=np.int32)
                cv2.polylines(qa, [pts], False, (255, 190, 120), 2)
    palette = [
        (140, 60, 60), (60, 140, 60), (60, 60, 170), (140, 140, 40),
        (140, 40, 140), (40, 140, 140), (90, 90, 90), (200, 100, 40),
        (40, 100, 200), (160, 80, 120), (80, 160, 100), (100, 80, 180), (0, 0, 220),
    ]
    for i, s in enumerate(C.ALL_SHEETS):
        tf = transforms[s]
        doc = pymupdf.open(C.pdf_path(s))
        pg = doc[0]
        col = palette[i % len(palette)]
        for d in pg.get_drawings():
            ly = d.get("layer") or ""
            if ly in ("PARCEL", "BOUND", "MATCH", "ROW") or ly.upper().startswith("UPD"):
                for l in _items_to_lines(d.get("items") or []):
                    pts = np.array([_qp(*G.pdf_pt_to_utm(x, y, tf)) for x, y in l.coords], dtype=np.int32)
                    cv2.polylines(qa, [pts], False, col, 1)
        tp = sheet_polys_utm[s]
        c = tp.centroid
        cv2.putText(qa, s, _qp(c.x, c.y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
    for poly in (bdy_tiger.geoms if hasattr(bdy_tiger, "geoms") else [bdy_tiger]):
        pts = np.array([_qp(x, y) for x, y in poly.exterior.coords], dtype=np.int32)
        cv2.polylines(qa, [pts], True, (0, 0, 220), 2)
    out = os.path.join(C.QA_DIR, "calibration_check.png")
    cv2.imwrite(out, qa)
    print(f"Saved {out} ({QW}x{QH})")


if __name__ == "__main__":
    main()
