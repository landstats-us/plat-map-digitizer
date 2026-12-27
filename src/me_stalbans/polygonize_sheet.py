"""Polygonize St. Albans, ME extracted CAD vector layers into clean parcel polygons per sheet.

Includes bridged lw=0.72 dash-dot-dot shorelines alongside lw=0.48 parcel boundaries,
roads (lw=0.72, or lw=0.96 on sheets 02/05), and dashed town boundaries (lw=1.08),
so lakefront lots on Big Indian Lake, Little Indian Pond, and Great Moose Lake seal cleanly.

Output per sheet: data/stalbans/work/sheets/<SS>_polys.json
QA preview:       qa/stalbans/sheets/MAP-<SS>_polys.png
"""
from __future__ import annotations
import json
import math
import os
import sys
from shapely import STRtree
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import polygonize, unary_union
import config as C
import geo_utils as G


def _clean_line(pts, min_len=0.25):
    if len(pts) < 2:
        return None
    ls = LineString(pts)
    if ls.length < min_len or not ls.is_valid:
        return None
    return ls


def _bridge_dangles(lines: list[LineString], max_snap_pt: float = 0.85, max_ray_pt: float = 6.5) -> list[LineString]:
    if not lines:
        return []
    tree = STRtree(lines)
    n_counts = {}
    def _key(xy):
        return (round(xy[0], 1), round(xy[1], 1))
    for ls in lines:
        c = ls.coords
        for p in (c[0], c[-1]):
            k = _key(p)
            n_counts[k] = n_counts.get(k, 0) + 1

    bridges = []
    for i, ls in enumerate(lines):
        if ls.length < 6.0:
            continue
        c = list(ls.coords)
        for end_idx in (0, -1):
            p = c[end_idx]
            if n_counts.get(_key(p), 0) > 1:
                continue
            pt = Point(p)
            # Pass A: unconditional tight snap
            best_d = max_snap_pt
            best_q = None
            for j in tree.query(pt.buffer(max_snap_pt)):
                if j == i:
                    continue
                other = lines[j]
                if other.length < 2.0:
                    continue
                d = other.distance(pt)
                if 0.001 < d <= best_d:
                    best_d = d
                    best_q = other.interpolate(other.project(pt))
            if best_q is not None:
                bridges.append(LineString([p, (best_q.x, best_q.y)]))
                continue
            # Pass B: forward ray extension (closes trim gaps & dashed shoreline breaks)
            if max_ray_pt > 0 and ls.length >= 10.0:
                prev = c[1] if end_idx == 0 else c[-2]
                dx, dy = p[0] - prev[0], p[1] - prev[1]
                ln = math.hypot(dx, dy)
                if ln >= 0.4:
                    ux, uy = dx / ln, dy / ln
                    bd, bq = max_ray_pt, None
                    for j in tree.query(pt.buffer(max_ray_pt)):
                        if j == i:
                            continue
                        other = lines[j]
                        if other.length < 5.0:
                            continue
                        d = other.distance(pt)
                        if 0.001 < d <= bd:
                            q = other.interpolate(other.project(pt))
                            vx, vy = q.x - p[0], q.y - p[1]
                            vl = math.hypot(vx, vy)
                            if vl > 0 and (vx * ux + vy * uy) / vl > 0.35:
                                bd, bq = d, q
                    if bq is not None:
                        bridges.append(LineString([p, (bq.x, bq.y)]))

    # Pass C: collinear dangling-endpoint-to-endpoint bridges (<= 18 pt, dot > 0.90)
    # Seals parcel lines split by subdivision diamonds (<6>) or dimension labels!
    eps = []
    for i, ls in enumerate(lines):
        if ls.length < 8.0:
            continue
        c = list(ls.coords)
        for end_idx in (0, -1):
            p = c[end_idx]
            if n_counts.get(_key(p), 0) > 1:
                continue
            prev = c[1] if end_idx == 0 else c[-2]
            dx, dy = p[0] - prev[0], p[1] - prev[1]
            ln = math.hypot(dx, dy)
            if ln >= 0.5:
                eps.append((p[0], p[1], i, dx / ln, dy / ln))
    if eps:
        ep_pts = [Point(e[0], e[1]) for e in eps]
        ep_tree = STRtree(ep_pts)
        used = set()
        for a, (ax, ay, ai, aux, auy) in enumerate(eps):
            if a in used:
                continue
            best, best_d = None, 18.0
            for b in ep_tree.query(Point(ax, ay).buffer(18.0)):
                if b <= a or b in used:
                    continue
                bx, by, bi, bux, buy = eps[b]
                if bi == ai:
                    continue
                d = math.hypot(bx - ax, by - ay)
                if d < 0.2 or d > best_d:
                    continue
                vx, vy = (bx - ax) / d, (by - ay) / d
                if (aux * vx + auy * vy) > 0.90 and (bux * (-vx) + buy * (-vy)) > 0.90:
                    best_d = d
                    best = b
            if best is not None:
                used.add(a)
                used.add(best)
                bridges.append(LineString([(ax, ay), (eps[best][0], eps[best][1])]))
    return bridges


def _strip_small_holes(poly: Polygon, min_hole_m2: float = 200.0, min_hole_compact: float = 0.25) -> Polygon:
    if not poly.interiors:
        return poly
    kept = []
    for ring in poly.interiors:
        hp = Polygon(ring)
        a = hp.area
        p = hp.length
        comp = (4.0 * math.pi * a / (p * p)) if (a > 0 and p > 0) else 0.0
        if a < min_hole_m2 or comp < min_hole_compact:
            continue
        kept.append(ring)
    return Polygon(poly.exterior, kept)


def _road_perim_fraction(poly: Polygon, road_union_buf) -> float:
    if road_union_buf is None or poly.length <= 0:
        return 0.0
    inter = poly.boundary.intersection(road_union_buf)
    return float(inter.length / poly.length) if not inter.is_empty else 0.0


def _is_tiny_glyph_loop(pts: list) -> bool:
    if len(pts) < 4:
        return False
    if math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) > 0.45:
        return False
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return max(max(xs) - min(xs), max(ys) - min(ys)) <= 8.5


def polygonize_sheet(sheet: str, water_utm=None) -> dict:
    raw = json.load(open(os.path.join(C.WORK_DIR, "sheets", f"{sheet}_raw.json")))
    tf = json.load(open(C.TRANSFORMS_JSON))["sheets"][sheet]
    m_per_pt = tf["m_per_pt"]
    scale_m2_per_pt2 = m_per_pt * m_per_pt

    b_lines = [ls for p in raw["boundary_048"] if not _is_tiny_glyph_loop(p) and (ls := _clean_line(p, 0.25)) is not None]
    r_lines = [ls for p in raw["roads"] if (ls := _clean_line(p, 0.25)) is not None]
    s_lines = [ls for p in raw.get("shoreline", []) if (ls := _clean_line(p, 0.25)) is not None]
    t_lines = [ls for p in raw["town_bdy"] if (ls := _clean_line(p, 0.5)) is not None]

    # Slightly larger snap/ray on inset sheets with dash-dot-dot shorelines
    max_ray = 11.0 if sheet in C.INSET_SHEETS else 8.0
    all_net = b_lines + r_lines + s_lines + t_lines
    bridges = _bridge_dangles(all_net, max_snap_pt=0.85, max_ray_pt=max_ray)
    u = unary_union(all_net + bridges)
    raw_polys = list(polygonize(u))

    road_buf = unary_union(r_lines).buffer(0.85) if r_lines else None

    cx, cy, th, tx, ty = tf["cx"], tf["cy"], tf["theta_rad"], tf["tx"], tf["ty"]
    ca, sa = math.cos(th), math.sin(th)
    def pdf_to_utm(x, y):
        lx = (x - cx) * m_per_pt
        ly = -(y - cy) * m_per_pt
        return (lx * ca - ly * sa + tx, lx * sa + ly * ca + ty)

    water_u = unary_union(water_utm) if water_utm else None

    candidates = []
    dropped_roads = 0
    dropped_water = 0
    dropped_tiny = 0
    for p in raw_polys:
        a_m2 = p.area * scale_m2_per_pt2
        if a_m2 < 180.0:
            dropped_tiny += 1
            continue
        rfrac = _road_perim_fraction(p, road_buf)
        half_w_m = (p.area * scale_m2_per_pt2) / max(1e-6, p.length * m_per_pt / 2.0)
        if rfrac >= 0.55 and half_w_m <= 16.0:
            dropped_roads += 1
            continue
        if rfrac >= 0.70 and half_w_m <= 22.0:
            dropped_roads += 1
            continue
        ext_utm = [pdf_to_utm(x, y) for x, y in p.exterior.coords]
        ints_utm = [[pdf_to_utm(x, y) for x, y in r.coords] for r in p.interiors]
        pu = Polygon(ext_utm, ints_utm).buffer(0)
        if not pu.is_valid or pu.is_empty:
            continue
        if isinstance(pu, MultiPolygon):
            pu = max(pu.geoms, key=lambda g: g.area)
        if water_u is not None and not water_u.is_empty and pu.area > 500.0:
            w_cov = pu.intersection(water_u).area / pu.area
            if w_cov >= 0.70:
                dropped_water += 1
                continue
        if a_m2 < 8000.0 and half_w_m < 6.0 and rfrac < 0.2:
            dropped_tiny += 1
            continue
        candidates.append((p, a_m2, rfrac))

    min_hole_pt2 = 200.0 / scale_m2_per_pt2
    final_polys = []
    for p, _, _ in candidates:
        p2 = _strip_small_holes(p, min_hole_m2=min_hole_pt2, min_hole_compact=0.25)
        a_m2 = p2.area * scale_m2_per_pt2
        rfrac = _road_perim_fraction(p2, road_buf)
        if a_m2 < 400.0 and rfrac >= 0.75:
            dropped_roads += 1
            continue
        final_polys.append(p2)

    # Isolate floating lw=0.48 parcel-number glyph strokes
    raw_048 = raw.get("raw_048", raw["boundary_048"] + raw["label_glyphs_048"])
    b_edges = []
    for p in final_polys:
        b_edges.append(p.exterior)
        for r in p.interiors:
            b_edges.append(r)
    b_edges.extend(r_lines)
    b_edges.extend(s_lines)
    b_edges.extend(t_lines)
    b_buf = unary_union(b_edges).buffer(0.45) if b_edges else None

    label_strokes = []
    for pts in raw_048:
        ls = _clean_line(pts, 0.12)
        if ls is None:
            continue
        xs = [pt[0] for pt in pts]
        ys = [pt[1] for pt in pts]
        max_dim = max(max(xs) - min(xs), max(ys) - min(ys))
        if max_dim > 22.0 or ls.length > 60.0:
            continue
        if b_buf is not None:
            outside = ls.difference(b_buf)
            if outside.is_empty or outside.length < 0.70 * ls.length:
                continue
        label_strokes.append(pts)

    polys_out = []
    for idx, p in enumerate(final_polys):
        ext = [[round(x, 3), round(y, 3)] for x, y in p.exterior.coords]
        ints = [[[round(x, 3), round(y, 3)] for x, y in r.coords] for r in p.interiors]
        rp = p.representative_point()
        polys_out.append({
            "poly_idx": idx,
            "area_m2_est": round(p.area * scale_m2_per_pt2, 1),
            "area_ac_est": round(p.area * scale_m2_per_pt2 / G.SQM_PER_ACRE, 3),
            "rep_pt": [round(rp.x, 3), round(rp.y, 3)],
            "exterior_pt": ext,
            "interiors_pt": ints,
        })

    out = {
        "sheet": sheet,
        "n_polys": len(polys_out),
        "dropped_tiny": dropped_tiny,
        "dropped_roads": dropped_roads,
        "dropped_water": dropped_water,
        "total_ac_est": round(sum(x["area_ac_est"] for x in polys_out), 1),
        "n_label_strokes": len(label_strokes),
        "label_strokes_pt": label_strokes,
        "polygons": polys_out,
    }
    out_path = os.path.join(C.WORK_DIR, "sheets", f"{sheet}_polys.json")
    with open(out_path, "w") as f:
        json.dump(out, f)

    render_polys_qa(sheet, raw, out, os.path.join(C.QA_DIR, "sheets", f"MAP-{sheet}_polys.png"))
    return out


def render_polys_qa(sheet: str, raw: dict, pdata: dict, out_png: str):
    from PIL import Image, ImageDraw
    s = 1.6
    im = Image.new("RGB", (int(raw["width_pt"] * s), int(raw["height_pt"] * s)), "white")
    dr = ImageDraw.Draw(im, "RGBA")
    cmap = [
        (100, 160, 230, 85), (120, 210, 140, 85), (240, 180, 100, 85),
        (210, 130, 210, 85), (140, 210, 210, 85), (240, 140, 140, 85),
    ]
    for i, poly in enumerate(pdata["polygons"]):
        ext = [(x * s, y * s) for x, y in poly["exterior_pt"]]
        dr.polygon(ext, fill=cmap[i % len(cmap)], outline=(20, 60, 140, 220))
        for r in poly["interiors_pt"]:
            dr.polygon([(x * s, y * s) for x, y in r], fill=(255, 255, 255, 255), outline=(20, 60, 140, 220))
    for p in raw["roads"]:
        if len(p) >= 2:
            dr.line([(x * s, y * s) for x, y in p], fill=(80, 80, 80, 170), width=1)
    for p in raw.get("shoreline", []):
        if len(p) >= 2:
            dr.line([(x * s, y * s) for x, y in p], fill=(0, 150, 200, 190), width=2)
    for p in pdata["label_strokes_pt"]:
        if len(p) >= 2:
            dr.line([(x * s, y * s) for x, y in p], fill=(220, 0, 0, 255), width=2)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    im.save(out_png)


def main():
    C.ensure_dirs()
    from georeference import load_tiger_context
    ctx = load_tiger_context()
    args = sys.argv[1:]
    sheets = C.ALL_SHEETS if (not args or "--all" in args) else [a.upper() if a.upper().startswith("30") else a.zfill(2) for a in args if not a.startswith("-")]
    tot_p = 0
    tot_ac = 0.0
    for s in sheets:
        out = polygonize_sheet(s, water_utm=ctx["water"])
        tot_p += out["n_polys"]
        tot_ac += out["total_ac_est"]
        print(
            f"MAP-{s:3s}: polys={out['n_polys']:3d}  ac={out['total_ac_est']:7.1f}  "
            f"drop(tiny={out['dropped_tiny']:3d}, rd={out['dropped_roads']:2d}, w={out['dropped_water']})  "
            f"lbl_strokes={out['n_label_strokes']:3d}",
            flush=True,
        )
    print(f"TOTAL: {tot_p} polys, {tot_ac:.1f} ac")


if __name__ == "__main__":
    main()
