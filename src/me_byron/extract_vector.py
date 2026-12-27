"""Stage 2: Extract & polygonize all parcels from Byron2023-Index.pdf.

Byron2023-Index.pdf is an AutoCAD Map 3D 2023 vector PDF containing town-wide
parcel boundaries (magenta RGB 1,0,1), town road ROWs (brown RGB 0.45,0.22,0.28),
Route 17 highway ROWs (yellow RGB 1,1,0 and pink RGB 1,0.5,0.62), and hydrography
(blue RGB 0,0,1).

Key fixes learned from visual QA:
  1. Z-shaped property hooks are 1-5 short magenta segments (max seg < 45 m, total
     length < 130 m, no closed loop) isolated from all OTHER magenta components —
     even when they straddle a road, brook, or river! Drop them strictly using
     magenta-only connectivity (tol=2.0 m) so none create bogus ~0.045 ac triangles.
  2. Blue hydrography: iteratively prune dangling interior brook branches so only
     waterbody loops (Garland Pond, Roxbury Pond) and Swift River bank segments
     where magenta lot lines terminate remain (prevents mountain brooks like
     Garland Brook / York Brook / Phelps Brook from splitting timber tracts).
  3. Quantized PDF T-junctions (~0.3-0.6 m) are bridged within 4.0 m nearest-point;
     remaining parcel-line dangles (>= 8 m) extend strictly forward along their own
     bearing up to 45 m to hit a road, shoreline, parcel line, or town boundary.
  4. Polygonize in EPSG:26919, classify water bodies & road ROW corridors, and
     save data/byron/work/raw_parcels.geojsonl + diagnostic plot.
"""
from __future__ import annotations
import json
import os
from collections import Counter, defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pymupdf
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, polygonize, unary_union
import config as C
import geo_utils as G


def load_georef() -> dict:
    return json.load(open(C.GEOREF_JSON))


def _apply_M(M: np.ndarray, x: float, y: float) -> tuple[float, float]:
    return (float(M[0, 0] * x + M[0, 1] * y + M[0, 2]), float(M[1, 0] * x + M[1, 1] * y + M[1, 2]))


def _extract_index_segments(M: np.ndarray, georef: dict):
    doc = pymupdf.open(C.INDEX_PDF)
    page = doc[0]
    mag, road, blue = [], [], []
    for d in page.get_drawings():
        r = d["rect"]
        if r.y1 > 2320 or r.x0 < 80:
            continue
        c = tuple(round(x, 2) for x in d["color"]) if d.get("color") else None
        w = d.get("width") or 0.0
        target = None
        if c == (1.0, 0.0, 1.0) and w >= 0.5:
            target = mag
        elif c in ((0.45, 0.22, 0.28), (1.0, 1.0, 0.0), (1.0, 0.5, 0.62)) and w >= 0.5:
            target = road
        elif c == (0.0, 0.0, 1.0) and w >= 0.3:
            target = blue
        if target is None:
            continue
        for it in d["items"]:
            if it[0] == "l":
                a = _apply_M(M, it[1].x, it[1].y)
                b = _apply_M(M, it[2].x, it[2].y)
                if a != b:
                    target.append(LineString([a, b]))
            elif it[0] == "qu":
                q = it[1]
                pts = [_apply_M(M, q.ul.x, q.ul.y), _apply_M(M, q.ur.x, q.ur.y),
                       _apply_M(M, q.lr.x, q.lr.y), _apply_M(M, q.ll.x, q.ll.y)]
                for i in range(4):
                    if pts[i] != pts[(i + 1) % 4]:
                        target.append(LineString([pts[i], pts[(i + 1) % 4]]))
    pc = georef["pdf_corners_raw"]
    order = ["NW", "NE", "SE", "SW"]
    bnd_pts = [_apply_M(M, *pc[k]) for k in order]
    bnd_segs = [LineString([bnd_pts[i], bnd_pts[(i + 1) % 4]]) for i in range(4)]
    bnd_poly = Polygon(bnd_pts)
    return mag, road, blue, bnd_segs, bnd_poly


def _connected_components(segs: list[LineString], tol: float = 2.0) -> list[list[int]]:
    tree = STRtree(segs)
    n = len(segs)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i, s in enumerate(segs):
        for j in tree.query(s.buffer(tol)):
            if j > i and s.distance(segs[j]) <= tol:
                union(i, j)
    comps = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)
    return list(comps.values())


def _drop_z_hooks(mag_segs: list[LineString]) -> tuple[list[LineString], int]:
    """Drop magenta Z-hook glyphs purely by magenta-only connectivity.

    A Z-hook is a 1-5 segment zigzag (total length < 130 m, max single segment < 45 m,
    no closed loop) disconnected from all real magenta lot lines — even if drawn right
    across a road, river, or brook.
    """
    comps = _connected_components(mag_segs, tol=2.0)
    kept = []
    dropped = 0
    for idxs in comps:
        tot = sum(mag_segs[i].length for i in idxs)
        max_l = max(mag_segs[i].length for i in idxs)
        if len(idxs) <= 5 and tot < 130.0 and max_l < 45.0:
            u = unary_union([mag_segs[i] for i in idxs])
            if not list(polygonize(u)):
                dropped += len(idxs)
                continue
        for i in idxs:
            kept.append(mag_segs[i])
    return kept, dropped


def _prune_blue_brooks(blue_segs: list[LineString], mag_segs: list[LineString], bnd_segs: list[LineString]) -> list[LineString]:
    """Keep blue pond loops (Garland Pond, Roxbury Pond) and Swift River banks touched by
    magenta parcel lines; remove dangling interior mountain brooks."""
    # Iteratively prune degree-1 blue endpoints that are NOT within 6 m of a magenta line
    # or the town boundary! Note: we also track endpoints rounded to 3 m buckets (since blue
    # polylines are dense vertices).
    # First keep only blue segments in the main connected component(s) touching >= 2 magenta lines
    # OR forming a closed pond loop!
    # Simplest exact topological approach: union blue into clean linestrings, keep components
    # containing a polygon (Garland Pond, Swift River islands) OR touching >= 4 magenta lines,
    # then drop dangling twigs that end far (> 25 m) from magenta & town boundary.
    mtree = STRtree(mag_segs)
    bt = STRtree(bnd_segs)
    # Build adjacency by 3.0 m endpoint proximity
    pts = []
    for s in blue_segs:
        pts.append((round(s.coords[0][0] / 2.0), round(s.coords[0][1] / 2.0)))
        pts.append((round(s.coords[-1][0] / 2.0), round(s.coords[-1][1] / 2.0)))

    # Mark segments that are close to magenta (parcel shorelines!) or town boundary
    alive = [True] * len(blue_segs)
    pinned = [False] * len(blue_segs)
    for i, s in enumerate(blue_segs):
        for j in mtree.query(s.buffer(6.0)):
            if s.distance(mag_segs[j]) <= 6.0:
                pinned[i] = True
                break
        if not pinned[i]:
            for j in bt.query(s.buffer(6.0)):
                if s.distance(bnd_segs[j]) <= 6.0:
                    pinned[i] = True
                    break

    # Build vertex -> segment-index map (using 2 m grid + neighbor cells)
    adj_v = defaultdict(list)
    end_keys = []
    for i, s in enumerate(blue_segs):
        k0 = (round(s.coords[0][0] / 3.0), round(s.coords[0][1] / 3.0))
        k1 = (round(s.coords[-1][0] / 3.0), round(s.coords[-1][1] / 3.0))
        end_keys.append((k0, k1))
        adj_v[k0].append(i)
        adj_v[k1].append(i)

    def alive_deg(k):
        cnt = 0
        dx_r = (-1, 0, 1)
        seen = set()
        for dx in dx_r:
            for dy in dx_r:
                for j in adj_v.get((k[0] + dx, k[1] + dy), ()):
                    if alive[j]:
                        seen.add(j)
        return len(seen)

    # Iteratively prune unpinned leaf segments (removes mountain brooks cleanly while preserving
    # Garland Pond, Roxbury Pond, Swift River loops, and shoreline segments between lot lines!)
    for _ in range(300):
        changed = False
        for i in range(len(blue_segs)):
            if not alive[i] or pinned[i]:
                continue
            if alive_deg(end_keys[i][0]) <= 1 or alive_deg(end_keys[i][1]) <= 1:
                alive[i] = False
                changed = True
        if not changed:
            break

    pruned = [s for s, a in zip(blue_segs, alive) if a]
    # Also drop tiny isolated pinned blue brook stubs (single short component < 200 m touching only 1 magenta line)
    comps = _connected_components(pruned, tol=3.0)
    final_blue = []
    for idxs in comps:
        tot = sum(pruned[i].length for i in idxs)
        if tot < 250.0:
            touches = 0
            for i in idxs:
                for j in mtree.query(pruned[i].buffer(6.0)):
                    if pruned[i].distance(mag_segs[j]) <= 6.0:
                        touches += 1
            if touches < 2:
                continue
        for i in idxs:
            final_blue.append(pruned[i])
    return final_blue


def _bridge_dangles(
    target_segs: list[LineString],
    ref_segs: list[LineString],
    bnd_segs: list[LineString],
    near_snap_m: float = 4.0,
    ray_extend_m: float = 45.0,
) -> tuple[list[LineString], int, int]:
    all_lines = target_segs + ref_segs + bnd_segs
    tree = STRtree(all_lines)
    connectors = []
    n_near = 0
    n_ray = 0
    for i, s in enumerate(target_segs):
        coords = list(s.coords)
        if len(coords) < 2:
            continue
        for end_idx in (0, -1):
            pt = coords[end_idx]
            prev = coords[1] if end_idx == 0 else coords[-2]
            P = Point(pt)
            cands = tree.query(P.buffer(near_snap_m))
            touches = False
            best_d = near_snap_m
            best_q = None
            for j in cands:
                if j == i:
                    continue
                d = P.distance(all_lines[j])
                if d < 0.05:
                    touches = True
                    break
                if d < best_d:
                    best_d = d
                    best_q = nearest_points(P, all_lines[j])[1]
            if touches:
                continue
            if best_q is not None:
                connectors.append(LineString([pt, (best_q.x, best_q.y)]))
                n_near += 1
                continue
            dx, dy = pt[0] - prev[0], pt[1] - prev[1]
            seg_len = np.hypot(dx, dy)
            if seg_len < 8.0:
                continue
            ux, uy = dx / seg_len, dy / seg_len
            ray = LineString([pt, (pt[0] + ux * ray_extend_m, pt[1] + uy * ray_extend_m)])
            best_rd = ray_extend_m + 1.0
            best_rq = None
            for j in tree.query(ray):
                if j == i:
                    continue
                inter = ray.intersection(all_lines[j])
                if inter.is_empty:
                    continue
                if inter.geom_type == "Point":
                    pts = [inter]
                elif hasattr(inter, "geoms"):
                    pts = [g for g in inter.geoms if g.geom_type == "Point"]
                else:
                    continue
                for iq in pts:
                    d = P.distance(iq)
                    if 0.05 < d < best_rd:
                        best_rd = d
                        best_rq = iq
            if best_rq is not None:
                connectors.append(LineString([pt, (best_rq.x, best_rq.y)]))
                n_ray += 1
    return connectors, n_near, n_ray


def _assign_sheet_from_labels(polys_utm: list[Polygon], M: np.ndarray) -> list[str]:
    doc = pymupdf.open(C.INDEX_PDF)
    page = doc[0]
    sheet_pts = {}
    for b in page.get_text("blocks"):
        txt = b[4].strip()
        if txt in set(C.ALL_SHEETS):
            cx = (b[0] + b[2]) * 0.5
            cy = (b[1] + b[3]) * 0.5
            if cy > 2300:
                continue
            ux, uy = _apply_M(M, cx, cy)
            area_b = (b[2] - b[0]) * (b[3] - b[1])
            if txt not in sheet_pts or area_b > sheet_pts[txt][2]:
                sheet_pts[txt] = (ux, uy, area_b)
    pts = [(k, v[0], v[1]) for k, v in sheet_pts.items()]
    out = []
    for g in polys_utm:
        rp = g.representative_point()
        out.append(min(pts, key=lambda t: (rp.x - t[1]) ** 2 + (rp.y - t[2]) ** 2)[0])
    return out


def _classify_face(g: Polygon, road_tree: STRtree, road_segs: list[LineString], blue_tree: STRtree, blue_segs: list[LineString]) -> str:
    area_m2 = g.area
    perim = max(g.length, 1.0)
    aw = 2.0 * area_m2 / perim
    comp = 4.0 * np.pi * area_m2 / (perim * perim)
    rp = g.representative_point()

    # Garland Pond open water (true basin ~293 ac, bounded overwhelmingly by blue shoreline)
    if 367200 <= rp.x <= 368350 and 4950500 <= rp.y <= 4952600 and area_m2 > 150000:
        b_len = sum(g.boundary.intersection(blue_segs[j]).length for j in blue_tree.query(g.boundary.buffer(1.0)))
        if b_len / perim > 0.70:
            return "water"
    # Roxbury Pond sliver inside SW corner (Map 6)
    if 364000 <= rp.x <= 365600 and 4946000 <= rp.y <= 4948000 and area_m2 > 30000:
        b_len = sum(g.boundary.intersection(blue_segs[j]).length for j in blue_tree.query(g.boundary.buffer(1.0)))
        if b_len / perim > 0.55:
            return "water"
    # Road ROW corridors
    if aw < 22.0 and comp < 0.12:
        r_len = sum(g.boundary.intersection(road_segs[j]).length for j in road_tree.query(g.boundary.buffer(1.0)))
        if r_len / perim > 0.40:
            return "road_corridor"
    # Swift River channel faces
    if aw < 35.0 and comp < 0.12:
        b_len = sum(g.boundary.intersection(blue_segs[j]).length for j in blue_tree.query(g.boundary.buffer(1.0)))
        if b_len / perim > 0.45:
            return "water"
    return "parcel"


def main():
    C.ensure_dirs()
    georef = load_georef()
    M = np.array(georef["affine_raw_to_utm"], dtype=np.float64)

    mag_raw, road_raw, blue_raw, bnd_segs, bnd_poly = _extract_index_segments(M, georef)
    print(f"Raw Index segments: magenta={len(mag_raw)}, road={len(road_raw)}, blue={len(blue_raw)}")

    mag_clean, n_hooks = _drop_z_hooks(mag_raw)
    print(f"Z-hooks dropped (magenta-only connectivity): {n_hooks} -> {len(mag_clean)} magenta segments remain")

    blue_shore = _prune_blue_brooks(blue_raw, mag_clean, bnd_segs)
    print(f"Blue segments after brook pruning: {len(blue_shore)} / {len(blue_raw)}")

    cm, nm_near, nm_ray = _bridge_dangles(mag_clean, road_raw + blue_shore, bnd_segs, near_snap_m=4.0, ray_extend_m=45.0)
    cr, nr_near, nr_ray = _bridge_dangles(road_raw, mag_clean + blue_shore, bnd_segs, near_snap_m=4.0, ray_extend_m=45.0)
    print(f"Bridged magenta: near={nm_near}, ray={nm_ray} | road: near={nr_near}, ray={nr_ray}")

    all_lines = mag_clean + road_raw + blue_shore + bnd_segs + cm + cr
    u = unary_union(all_lines)
    raw_polys = [g for g in polygonize(u) if g.is_valid and g.area > 10.0]
    raw_polys.sort(key=lambda g: -g.area)
    print(f"Polygonized: {len(raw_polys)} faces, total={sum(g.area for g in raw_polys)/4046.8564224:.1f} ac")

    road_tree = STRtree(road_raw)
    blue_tree = STRtree(blue_shore)
    classes = [_classify_face(g, road_tree, road_raw, blue_tree, blue_shore) for g in raw_polys]
    cnt = Counter(classes)
    print("Face classification:", dict(cnt))
    tiny = [g for g, c in zip(raw_polys, classes) if c == "parcel" and g.area / 4046.8564224 < 0.05]
    print(f"Parcel faces < 0.05 ac: {len(tiny)}")
    print("Water faces:")
    for g, c in zip(raw_polys, classes):
        if c == "water":
            print(f"  {g.area/4046.8564224:7.2f} ac  aw={2*g.area/g.length:5.1f} m  comp={4*np.pi*g.area/g.length**2:.3f}")

    # Save diagnostic plot
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    color_map = {"parcel": "#9ed2ae", "water": "#99c2ff", "road_corridor": "#e0e0e0"}
    for g, cls in zip(raw_polys, classes):
        x, y = g.exterior.xy
        axes[0].fill(x, y, facecolor=color_map[cls], edgecolor="#333333", lw=0.25)
    bx, by = bnd_poly.exterior.xy
    axes[0].plot(bx, by, "r-", lw=1.0)
    axes[0].set_aspect("equal")
    axes[0].set_title(f"Byron v4: {cnt['parcel']} parcels, {cnt['water']} water, {cnt['road_corridor']} road (<0.05ac: {len(tiny)})")

    for ax, (x0, x1, y0, y1), ttl in [
        (axes[1], (367000, 368500, 4950100, 4953000), "Garland Pond"),
        (axes[2], (370200, 371400, 4952500, 4954000), "Byron Village"),
    ]:
        for g, cls in zip(raw_polys, classes):
            gx0, gy0, gx1, gy1 = g.bounds
            if gx1 >= x0 and gx0 <= x1 and gy1 >= y0 and gy0 <= y1:
                x, y = g.exterior.xy
                ax.fill(x, y, facecolor=color_map[cls], edgecolor="#222222", lw=0.5)
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.set_title(ttl)
    fig.savefig(os.path.join(C.QA_DIR, "debug_extracted_v4.png"), dpi=160, bbox_inches="tight")

    sheet_ids = _assign_sheet_from_labels(raw_polys, M)
    feats = []
    for i, (g, s, cls) in enumerate(zip(raw_polys, sheet_ids, classes), 1):
        perim = max(g.length, 1.0)
        gg = G.clean_wgs84(G.to_geo(g))
        mp = G.to_multipolygon(gg)
        if mp is None:
            continue
        feats.append({
            "type": "Feature",
            "properties": {
                "raw_id": i,
                "sheet_est": s,
                "face_class": cls,
                "area_ac": round(g.area / 4046.8564224, 3),
                "avg_width_m": round(2.0 * g.area / perim, 2),
                "compactness": round(4.0 * np.pi * g.area / (perim * perim), 4),
            },
            "geometry": mp.__geo_interface__,
        })
    G.write_geojsonl(feats, C.RAW_PARCELS_GEOJSONL)
    print(f"Saved {len(feats)} faces to {C.RAW_PARCELS_GEOJSONL}")


if __name__ == "__main__":
    main()
