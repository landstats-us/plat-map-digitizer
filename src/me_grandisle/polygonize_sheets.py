"""Polygonize Grand Isle, ME clean AutoCAD vector layers into closed parcel candidates.

Two-tier architecture:
  1. Rural unified network (Maps 1-6 + Map 7 SW fill) noded in EPSG:26919 against
     grandisle_boundary.geojson so multi-sheet parcels (e.g., 28/1 Allagash Timberlands)
     stay single unbroken polygons.
  2. Village insets (Maps 8, 9, 10, 11, 12) polygonized independently in native
     CAD PDF space (1"=100') for ultra-crisp small-lot geometry, then transformed to
     EPSG:26919.

Also renders visual QA diagnostics:
  - qa/grandisle/poly_rural_check.png
  - qa/grandisle/poly_insets_check.png
"""
from __future__ import annotations
import json
import math
import os
import random
import numpy as np
from shapely.geometry import LineString, MultiLineString, Point, Polygon, mapping
from shapely.ops import linemerge, polygonize, snap, unary_union
from shapely.strtree import STRtree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPoly
from matplotlib.collections import PatchCollection, LineCollection

import config as C
import geo_utils as G


def load_vectors(sheet: str) -> dict:
    with open(C.sheet_vectors_path(sheet)) as f:
        return json.load(f)


def is_stamp_seg(sheet: str, sg) -> bool:
    """Filter out tiny 'Revised Jan. 31, 2018' / 'Grand Isle ME' stamp inside the road layer."""
    (x1, y1), (x2, y2) = sg
    if sheet in ("8", "9", "10", "11", "12"):
        # On 1"=100' insets, the title stamp sits around x=660..1020, y=30..135
        if 640 < min(x1, x2) and max(x1, x2) < 1030 and max(y1, y2) < 140:
            if math.hypot(x2 - x1, y2 - y1) < 18.0:
                return True
    elif sheet != "7" and max(x1, x2) > 740 and min(y1, y2) < 170:
        if math.hypot(x2 - x1, y2 - y1) < 25.0:
            return True
    return False


def chain_and_filter_segments(segs: list, min_len: float = 0.0, drop_stamp_sheet: str | None = None) -> list[LineString]:
    out = []
    for sg in segs:
        if drop_stamp_sheet is not None and is_stamp_seg(drop_stamp_sheet, sg):
            continue
        (x1, y1), (x2, y2) = sg
        if (x2 - x1) ** 2 + (y2 - y1) ** 2 < min_len * min_len:
            continue
        out.append(LineString([(x1, y1), (x2, y2)]))
    return out


def extend_dangles(lines: list[LineString], max_snap: float = 6.0, max_extend: float = 12.0) -> list[LineString]:
    """Close tiny CAD endpoint gaps by extending degree-1 endpoints to nearest line."""
    # Build endpoint degree map rounded to 0.1 unit
    def key(pt):
        return (round(pt[0], 1), round(pt[1], 1))

    # First node everything cleanly so T-junctions are split
    merged = unary_union(lines)
    if merged.is_empty:
        return []
    geoms = [merged] if merged.geom_type == "LineString" else list(merged.geoms)
    deg: dict[tuple[float, float], int] = {}
    for ls in geoms:
        c = list(ls.coords)
        deg[key(c[0])] = deg.get(key(c[0]), 0) + 1
        deg[key(c[-1])] = deg.get(key(c[-1]), 0) + 1

    tree = STRtree(geoms)
    connectors = []
    for idx, ls in enumerate(geoms):
        c = list(ls.coords)
        for end_i, prev_i in ((0, 1), (-1, -2)):
            p = c[end_i]
            if deg.get(key(p), 0) != 1:
                continue
            pt = Point(p)
            # Search nearest other segment within max_extend
            best_d = max_extend
            best_q = None
            # Prefer ray-aligned extensions along tangent vector
            vx, vy = p[0] - c[prev_i][0], p[1] - c[prev_i][1]
            vn = math.hypot(vx, vy)
            for j in tree.query(pt.buffer(max_extend)):
                if j == idx:
                    continue
                other = geoms[j]
                d = pt.distance(other)
                if d < 1e-4 or d > max_extend:
                    continue
                # Nearest point on other
                q = other.interpolate(other.project(pt))
                if d <= max_snap:
                    if d < best_d:
                        best_d = d
                        best_q = (q.x, q.y)
                elif vn > 1e-6:
                    wx, wy = q.x - p[0], q.y - p[1]
                    wn = math.hypot(wx, wy)
                    if wn > 1e-6 and (vx * wx + vy * wy) / (vn * wn) > 0.7:
                        if d < best_d:
                            best_d = d
                            best_q = (q.x, q.y)
            if best_q is not None:
                connectors.append(LineString([p, best_q]))

    return geoms + connectors


def merge_collinear_dashes(segs: list, max_gap: float = 12.0, angle_tol_deg: float = 8.0) -> list[LineString]:
    """Bridge short collinear dashed segments (e.g., dashed_gray lot lines) into solid lines."""
    if not segs:
        return []
    ls_list = []
    for sg in segs:
        (x1, y1), (x2, y2) = sg
        L = math.hypot(x2 - x1, y2 - y1)
        if L >= 0.3:
            ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
            ls_list.append((LineString([(x1, y1), (x2, y2)]), ang))
    if not ls_list:
        return []
    geoms = [x[0] for x in ls_list]
    tree = STRtree(geoms)
    bridges = []
    for i, (ls, ang) in enumerate(ls_list):
        for p in (ls.coords[0], ls.coords[-1]):
            pt = Point(p)
            for j in tree.query(pt.buffer(max_gap)):
                if j <= i:
                    continue
                ang2 = ls_list[j][1]
                da = abs(ang - ang2)
                da = min(da, 180.0 - da)
                if da > angle_tol_deg:
                    continue
                other = geoms[j]
                q = other.interpolate(other.project(pt))
                d = pt.distance(q)
                if 0.05 < d <= max_gap:
                    # Check alignment of bridge vector with segment angle
                    bx, by = q.x - p[0], q.y - p[1]
                    ba = math.degrees(math.atan2(by, bx)) % 180.0
                    db = abs(ba - ang)
                    db = min(db, 180.0 - db)
                    if db <= angle_tol_deg + 4.0:
                        bridges.append(LineString([p, (q.x, q.y)]))
    return geoms + bridges


def classify_inset_poly(poly: Polygon, road_u, rail_u, river_u, neat_box) -> str:
    """Classify polygonized face on a 1"=100' village inset."""
    a = poly.area
    if a < 15.0:
        return "sliver"
    # Check outer river / border margin (outside neatline or touching border heavily)
    bx0, by0, bx1, by1 = neat_box
    c = poly.centroid
    # Fraction of perimeter near road / rail / river
    b = poly.boundary
    L = max(b.length, 1e-6)
    f_road = b.intersection(road_u.buffer(1.2)).length / L if not road_u.is_empty else 0.0
    f_rail = b.intersection(rail_u.buffer(1.2)).length / L if not rail_u.is_empty else 0.0
    f_river = b.intersection(river_u.buffer(1.2)).length / L if not river_u.is_empty else 0.0
    # Narrow elongated strip mostly bounded by road R.O.W. lines -> road corridor!
    isoper = 4.0 * math.pi * a / (L * L)
    if f_road > 0.60 and isoper < 0.35:
        return "road"
    if f_road > 0.78:
        return "road"
    if f_rail > 0.60 and isoper < 0.35:
        return "rail"
    if f_rail > 0.78:
        return "rail"
    # Check if this polygon lies OUTSIDE (north of) the blue river shoreline
    if f_river > 0.25 and c.y > (by0 + by1) * 0.50 and f_road < 0.25 and f_rail < 0.25:
        return "water"
    return "parcel"


def polygonize_inset(sheet: str, M_utm: np.ndarray) -> tuple[list[dict], list[dict]]:
    """Polygonize a 1"=100' village inset (8..12) in native PDF pts via linemerge + dangle-extend + watertight wall."""
    import shapely
    from shapely.geometry import box

    v = load_vectors(sheet)
    L = v["layers"]

    parcel_ls = chain_and_filter_segments(L.get("parcel", []), min_len=0.1)
    road_ls = chain_and_filter_segments(L.get("road", []), min_len=0.1, drop_stamp_sheet=sheet)
    rail_ls = chain_and_filter_segments(L.get("rail", []), min_len=0.1)
    river_ls = chain_and_filter_segments(L.get("river", []), min_len=0.1)
    if sheet == "8":
        # On Map 8, Rue Pine and 52/9-5 rear/side boundaries are dashed_gray
        parcel_ls = parcel_ls + merge_collinear_dashes(L.get("dashed_gray", []), max_gap=18.0, angle_tol_deg=8.0)

    pu = shapely.union_all(parcel_ls)
    pb = pu.bounds
    # Clip 6 pt inside outermost parcel lines so edge parcels close tightly against neat box
    neat = box(pb[0] + 6.0, pb[1] + 6.0, pb[2] - 6.0, pb[3] - 6.0)
    by0, by1 = pb[1] + 6.0, pb[3] - 6.0

    def clip_list(lst):
        out = []
        for ls in lst:
            g = ls.intersection(neat)
            if g.is_empty:
                continue
            if g.geom_type == "LineString" and g.length > 0.05:
                out.append(g)
            elif hasattr(g, "geoms"):
                out.extend([x for x in g.geoms if x.geom_type == "LineString" and x.length > 0.05])
        return out

    core = clip_list(parcel_ls + road_ls + rail_ls + river_ls) + [neat.boundary]
    # Node & linemerge first so short curve segments become continuous chains before dangle extension!
    merged = linemerge(unary_union(core))
    geoms = [merged] if merged.geom_type == "LineString" else list(merged.geoms)
    noded = extend_dangles(geoms, max_snap=4.0, max_extend=16.0)
    merged2 = linemerge(unary_union(noded))
    geoms2 = [merged2] if merged2.geom_type == "LineString" else list(merged2.geoms)

    # Watertight wall: buffer lines by 0.65 pt, extract interior rings, expand back +0.65 pt
    walls = shapely.union_all([ls.simplify(0.05).buffer(0.65, cap_style=1, join_style=2, quad_segs=2) for ls in geoms2])
    wgs = [walls] if walls.geom_type == "Polygon" else list(walls.geoms)
    holes = []
    for wg in wgs:
        for ring in wg.interiors:
            p = Polygon(ring).buffer(0.65, join_style=2, quad_segs=2).buffer(0)
            if p.is_empty or p.area < 40.0:
                continue
            if p.geom_type == "Polygon":
                holes.append(p)
            elif hasattr(p, "geoms"):
                holes.extend([q for q in p.geoms if q.geom_type == "Polygon" and q.area >= 40.0])

    road_u = shapely.union_all(road_ls) if road_ls else LineString()
    rail_u = shapely.union_all(rail_ls) if rail_ls else LineString()
    river_u = shapely.union_all(river_ls) if river_ls else LineString()

    kept, dropped = [], []
    for p in holes:
        b = p.boundary
        LL = max(b.length, 1e-6)
        fr = b.intersection(road_u.buffer(1.8)).length / LL if not road_u.is_empty else 0.0
        fl = b.intersection(rail_u.buffer(1.8)).length / LL if not rail_u.is_empty else 0.0
        fv = b.intersection(river_u.buffer(1.8)).length / LL if not river_u.is_empty else 0.0
        iso = 4.0 * math.pi * p.area / (LL * LL)
        # Road corridor: mostly road R.O.W.
        if (fr > 0.60 and iso < 0.35) or fr > 0.78:
            dropped.append((p, "road"))
            continue
        # Rail corridor: mostly Eastern Maine Railway R.O.W.
        if (fl > 0.60 and iso < 0.35) or fl > 0.78:
            dropped.append((p, "rail"))
            continue
        # River water: strictly NORTH of river shoreline (does NOT touch rail or road!)
        if fv > 0.15 and fl < 0.05 and fr < 0.05 and p.centroid.y > (by0 + by1) * 0.50:
            dropped.append((p, "water"))
            continue
        pb_i = p.bounds
        edge = (abs(pb_i[0] - (pb[0]+6)) < 2 or abs(pb_i[1] - (pb[1]+6)) < 2 or
                abs(pb_i[2] - (pb[2]-6)) < 2 or abs(pb_i[3] - (pb[3]-6)) < 2)
        kept.append((p, edge))

    out_pdf = [{"geom": p, "edge": e} for p, e in kept]
    print(f"Inset {sheet:>2s}: holes={len(holes)} kept_parcels={len(kept)} "
          f"(edge={sum(1 for _,e in kept if e)}) dropped={len(dropped)} "
          f"road={sum(1 for _,c in dropped if c=='road')} rail={sum(1 for _,c in dropped if c=='rail')} "
          f"water={sum(1 for _,c in dropped if c=='water')}")
    return out_pdf, dropped


def polygonize_rural(transforms: dict, town_utm: Polygon) -> tuple[list[Polygon], dict]:
    """Polygonize unified Maps 1-6 + Map 7 (SW fill) in EPSG:26919."""
    parcel_lines, road_lines, rail_lines, river_lines = [], [], [], []
    # For Map 7, collect only segments whose midpoint is NOT within 60 m of any Map 1-6 parcel/road/rail/river
    # (avoids slight 1-2m double lines while seamlessly filling SW lots 1-3, 7-9, 13-15, 19-21, 25-27, 28/1!)
    r16_lines = []
    for s in C.RURAL_SHEETS:
        v = load_vectors(s)
        M = np.array(transforms[s]["matrix"])
        L = v["layers"]
        for k, dst in (("parcel", parcel_lines), ("road", road_lines), ("rail", rail_lines), ("river", river_lines)):
            for sg in L.get(k, []):
                if k == "road" and is_stamp_seg(s, sg):
                    continue
                if math.hypot(sg[1][0] - sg[0][0], sg[1][1] - sg[0][1]) < (1.5 if k == "road" else 0.4):
                    continue
                u = G.apply_matrix_xy(M, np.array(sg))
                ls = LineString([tuple(u[0]), tuple(u[1])])
                if town_utm.buffer(80.0).intersects(ls):
                    dst.append(ls)
                    r16_lines.append(ls)

    # Map 7 fill: check against convex/buffered envelope of Maps 1-6 coverage (or per-segment distance to r16)
    r16_u = unary_union(r16_lines)
    v7 = load_vectors("7")
    M7 = np.array(transforms["7"]["matrix"])
    # Create a mask representing Maps 1-6 sheet interiors in UTM so Map 7 adds ONLY truly missing area!
    sheet_polys = []
    for s in C.RURAL_SHEETS:
        M = np.array(transforms[s]["matrix"])
        box = Polygon([(70, 18), (1155, 18), (1155, 772), (70, 772)])
        # Shrink slightly to allow overlap seam lines to connect cleanly
        sheet_polys.append(G.apply_matrix_geom(M, box))
    cov_16 = unary_union(sheet_polys).buffer(-15.0)
    added7 = 0
    for k, dst in (("parcel", parcel_lines), ("rail", rail_lines), ("river", river_lines)):
        for sg in v7["layers"].get(k, []):
            if math.hypot(sg[1][0] - sg[0][0], sg[1][1] - sg[0][1]) < 0.4:
                continue
            u = G.apply_matrix_xy(M7, np.array(sg))
            ls = LineString([tuple(u[0]), tuple(u[1])])
            if not town_utm.buffer(80.0).intersects(ls):
                continue
            if not cov_16.contains(ls):
                dst.append(ls.difference(cov_16.buffer(-30.0)))
                added7 += 1
    print(f"Rural segments: parcel={len(parcel_lines)} road={len(road_lines)} rail={len(rail_lines)} river={len(river_lines)} (added7={added7})")

    # Flatten any MultiLineStrings from difference
    def flat_ls(lst):
        out = []
        for g in lst:
            if g.is_empty: continue
            if g.geom_type == "LineString": out.append(g)
            elif hasattr(g, "geoms"):
                out.extend([x for x in g.geoms if x.geom_type == "LineString" and x.length > 0.2])
        return out

    parcel_lines = flat_ls(parcel_lines)
    road_lines = flat_ls(road_lines)
    rail_lines = flat_ls(rail_lines)
    river_lines = flat_ls(river_lines)

    # Also add town boundary so Madawaska / Van Buren / T18R3 / river edge close every parcel!
    all_raw = parcel_lines + road_lines + rail_lines + river_lines + [town_utm.boundary]
    # Node & snap small cross-sheet seam gaps (up to 6 m ~ 1.3 pt at 1"=500'!)
    noded = extend_dangles(all_raw, max_snap=10.0, max_extend=25.0)
    raw_polys = list(polygonize(unary_union(noded)))

    road_u = unary_union(road_lines)
    rail_u = unary_union(rail_lines)
    river_u = unary_union(river_lines)

    kept, dropped = [], []
    for p in raw_polys:
        p = p.buffer(0)
        if p.is_empty:
            continue
        # Clip to exact town boundary!
        pc = p.intersection(town_utm).buffer(0)
        if pc.is_empty or pc.area < 200.0:  # < 0.05 acre sliver
            continue
        # Unpack Polygon / MultiPolygon
        parts = [pc] if pc.geom_type == "Polygon" else [g for g in pc.geoms if g.geom_type == "Polygon" and g.area >= 200.0]
        for sub in parts:
            a = sub.area
            b = sub.boundary
            L = max(b.length, 1e-6)
            isoper = 4.0 * math.pi * a / (L * L)
            f_road = b.intersection(road_u.buffer(4.0)).length / L
            f_rail = b.intersection(rail_u.buffer(4.0)).length / L
            if (f_road > 0.65 and isoper < 0.30) or (f_road > 0.85 and a < 250000):
                dropped.append((sub, "road"))
            elif (f_rail > 0.65 and isoper < 0.30) or (f_rail > 0.85 and a < 250000):
                dropped.append((sub, "rail"))
            else:
                kept.append(sub)

    tot_ac = sum(G.area_acres(g) for g in kept)
    print(f"Rural polygons: raw={len(raw_polys)} kept={len(kept)} dropped={len(dropped)} "
          f"(road={sum(1 for _,c in dropped if c=='road')} rail={sum(1 for _,c in dropped if c=='rail')}) "
          f"sum_acres={tot_ac:.1f} (town={G.area_acres(town_utm):.1f}, pct={100*tot_ac/G.area_acres(town_utm):.1f}%)")
    return kept, {"dropped": dropped, "road": road_lines, "rail": rail_lines, "river": river_lines, "parcel": parcel_lines}


def save_rural_qa(kept, info, town_utm):
    fig, ax = plt.subplots(figsize=(12, 16))
    rng = random.Random(42)
    patches, colors = [], []
    for p in kept:
        patches.append(MplPoly(list(p.exterior.coords), closed=True))
        colors.append((rng.uniform(0.35, 0.95), rng.uniform(0.35, 0.95), rng.uniform(0.35, 0.95), 0.72))
    ax.add_collection(PatchCollection(patches, facecolors=colors, edgecolors="#222222", linewidths=0.35))
    # Road / rail dropped in gray/brown
    r_p = [MplPoly(list(p.exterior.coords), closed=True) for p, c in info["dropped"] if c == "road"]
    rl_p = [MplPoly(list(p.exterior.coords), closed=True) for p, c in info["dropped"] if c == "rail"]
    if r_p: ax.add_collection(PatchCollection(r_p, facecolors="#dddddd", edgecolors="none", alpha=0.9))
    if rl_p: ax.add_collection(PatchCollection(rl_p, facecolors="#aa7744", edgecolors="none", alpha=0.7))
    tx, ty = town_utm.exterior.xy
    ax.plot(tx, ty, "k-", lw=1.6)
    ax.set_aspect("equal")
    b = town_utm.bounds
    ax.set_xlim(b[0]-200, b[2]+200); ax.set_ylim(b[1]-200, b[3]+200)
    ax.set_title(f"Grand Isle Rural Polygonization (Maps 1-6 + 7): {len(kept)} polygons, {sum(G.area_acres(p) for p in kept):.1f} ac")
    plt.tight_layout()
    out = os.path.join(C.QA_DIR, "poly_rural_check.png")
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print("Saved", out)


def save_insets_qa(inset_results):
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    rng = random.Random(7)
    for ax, s in zip(axes.flat, C.INSET_SHEETS):
        kept, dropped = inset_results[s]
        v = load_vectors(s)
        patches, colors = [], []
        for item in kept:
            p = item["geom"]
            patches.append(MplPoly(list(p.exterior.coords), closed=True))
            colors.append((rng.uniform(0.35, 0.95), rng.uniform(0.35, 0.95), rng.uniform(0.35, 0.95), 0.72))
        ax.add_collection(PatchCollection(patches, facecolors=colors, edgecolors="k", linewidths=0.4))
        for p, c in dropped:
            if c == "road":
                ax.add_patch(MplPoly(list(p.exterior.coords), closed=True, facecolor="#eeeeee", edgecolor="none", alpha=0.8))
            elif c == "rail":
                ax.add_patch(MplPoly(list(p.exterior.coords), closed=True, facecolor="#ccaa88", edgecolor="none", alpha=0.6))
        # Overlay raw lines
        for k, col in (("parcel", "green"), ("road", "black"), ("rail", "brown"), ("river", "blue")):
            segs = v["layers"].get(k, [])
            if segs:
                ax.add_collection(LineCollection(segs, colors=col, linewidths=0.35, alpha=0.5))
        ax.autoscale(); ax.set_aspect("equal")
        ax.set_title(f"Inset Map {s}: {len(kept)} parcel faces")
    axes.flat[-1].axis("off")
    plt.tight_layout()
    out = os.path.join(C.QA_DIR, "poly_insets_check.png")
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print("Saved", out)


def main():
    import sys
    insets_only = "--insets-only" in sys.argv
    C.ensure_dirs()
    with open(C.TRANSFORMS_JSON) as f:
        transforms = json.load(f)
    town_utm = G.load_town_boundary_utm()

    if not insets_only:
        rural_polys, r_info = polygonize_rural(transforms, town_utm)
        save_rural_qa(rural_polys, r_info, town_utm)
        rural_feats = [G.feature_from_utm(p, {"tier": "rural", "calcacres": round(G.area_acres(p), 4)}) for p in rural_polys]
        G.write_geojsonl(os.path.join(C.WORK_DIR, "raw_rural.geojsonl"), rural_feats)

    inset_results = {}
    for s in C.INSET_SHEETS:
        M = np.array(transforms[s]["matrix"])
        kept_pdf, dropped = polygonize_inset(s, M)
        inset_results[s] = (kept_pdf, dropped)
        feats = []
        for idx, item in enumerate(kept_pdf):
            g_pdf = item["geom"]
            g_utm = G.apply_matrix_geom(M, g_pdf).buffer(0)
            feats.append(G.feature_from_utm(g_utm, {
                "tier": "inset",
                "sheet": s,
                "idx": idx,
                "edge": bool(item["edge"]),
                "pdf_wkt": g_pdf.wkt,
                "calcacres": round(G.area_acres(g_utm), 4),
            }))
        G.write_geojsonl(os.path.join(C.WORK_DIR, f"raw_inset_{s}.geojsonl"), feats)
    save_insets_qa(inset_results)
    print("Saved intermediate raw candidate polygons.")


if __name__ == "__main__":
    main()
