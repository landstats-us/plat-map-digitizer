"""Stage 3: Planarized polygonization of Sebec CAD vectors (in CAD y-flipped space).

Bridges tiny CAD drafting gaps (< 0.8 pt) and colinear dashed-line gaps before polygonizing
L-PARCEL + L-ROAD + WATER + SECTION LINE + TOWN LINE + outer perimeter MATCH LINEs.
Interior MATCH LINEs are intentionally excluded so cross-sheet parcels stay whole!

Outputs:
  * data/sebec/intermediate/cad_faces.json
  * qa/sebec/polygonize_overview.png
  * qa/sebec/polygonize_zoom_village.png
  * qa/sebec/polygonize_zoom_lake_west.png
  * qa/sebec/polygonize_zoom_map7_10.png
"""
from __future__ import annotations
import json
import math
import os
from collections import Counter, defaultdict
import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, Polygon, Point, mapping
from shapely.ops import unary_union, polygonize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection
import config as C

FACES_JSON = os.path.join(C.WORK_DIR, "cad_faces.json")


def seg_angle(s):
    return math.atan2(s[3] - s[1], s[2] - s[0])


def angle_diff_pi(a: float, b: float) -> float:
    d = abs(a - b) % math.pi
    return min(d, math.pi - d)


def find_dangles(segs: list[list[float]], tol: float = 0.15):
    """Return list of (seg_idx, end_idx 0|1, x, y, ux, uy) for degree-1 endpoints."""
    # Quantize to 0.15 pt grid for fast adjacency
    pts = []
    for i, (x1, y1, x2, y2) in enumerate(segs):
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 1e-4:
            continue
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        pts.append((i, 0, x1, y1, -ux, -uy))  # outward unit vector
        pts.append((i, 1, x2, y2, ux, uy))
    arr = np.array([(p[2], p[3]) for p in pts])
    from scipy.spatial import cKDTree
    tree = cKDTree(arr)
    nbrs = tree.query_ball_point(arr, r=tol)
    dangles = []
    for idx, nb in enumerate(nbrs):
        # Count distinct segments touching this endpoint
        seg_ids = {pts[j][0] for j in nb}
        if len(seg_ids) == 1:
            dangles.append(pts[idx])
    return dangles


def bridge_gaps(segs_by_grp: dict[str, list[list[float]]]):
    """Create bridging segments for (a) tiny drafting gaps and (b) colinear dashes."""
    # Include ALL MATCH LINEs (with colinear dash bridging) so sheet borders close cleanly;
    # cross-sheet P/O parts will be dissolved back into their parent lot during labeling!
    match_segs = list(segs_by_grp.get("match", []))

    base_segs = []
    base_grp = []
    for grp in ("parcel", "road", "section", "town", "water", "match"):
        for s in segs_by_grp.get(grp, []):
            base_segs.append(s)
            base_grp.append(grp)

    # Find dangles among non-water segments (AND micro-snap water curve endpoints separately!)
    nw_segs = []
    for grp in ("parcel", "road", "section", "town", "match"):
        nw_segs.extend(segs_by_grp.get(grp, []))
    water_segs = list(segs_by_grp.get("water", []))

    all_lines = [LineString([(s[0], s[1]), (s[2], s[3])]) for s in base_segs]
    tree = STRtree(all_lines)

    # Also snap water curve endpoints that stop slightly short (<= 0.8 pt) of another curve/lot line
    # (closes Sebec Lake & Sebec Village shoreline gaps where Bézier curves meet lot lines!)
    water_snaps = []
    from shapely.ops import nearest_points
    # Fast degree check on water endpoints using exact quantized coords first
    w_deg = Counter()
    for x1, y1, x2, y2 in water_segs:
        w_deg[(round(x1, 3), round(y1, 3))] += 1
        w_deg[(round(x2, 3), round(y2, 3))] += 1
    for x1, y1, x2, y2 in water_segs:
        for px, py in ((x1, y1), (x2, y2)):
            if w_deg[(round(px, 3), round(py, 3))] > 1:
                continue
            pt = Point(px, py)
            hits = tree.query(pt.buffer(0.8))
            best = None
            for h in hits:
                hs = base_segs[h]
                if (
                    abs(hs[0] - x1) < 1e-3 and abs(hs[1] - y1) < 1e-3
                    and abs(hs[2] - x2) < 1e-3 and abs(hs[3] - y2) < 1e-3
                ):
                    continue
                d = all_lines[h].distance(pt)
                if d <= 1e-4:
                    best = None
                    break
                if d <= 0.8 and (best is None or d < best[0]):
                    np_pt = nearest_points(pt, all_lines[h])[1]
                    best = (d, np_pt.x, np_pt.y)
            if best is not None:
                water_snaps.append([px, py, best[1], best[2]])
    print(f"Water curve micro-snaps: {len(water_snaps)}")

    # Only exact junctions (<= 1e-4 pt) count as already touching in GEOS polygonize!
    bridges_snap = []
    bridges_dash = []
    true_dangles = []

    for i, s in enumerate(nw_segs):
        x1, y1, x2, y2 = s
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 1e-4:
            continue
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        for end_idx, px, py, ox, oy in ((0, x1, y1, -ux, -uy), (1, x2, y2, ux, uy)):
            pt = Point(px, py)
            hits = tree.query(pt.buffer(0.005))
            touching_other = False
            for h in hits:
                hs = base_segs[h]
                if (
                    abs(hs[0] - x1) < 1e-3 and abs(hs[1] - y1) < 1e-3
                    and abs(hs[2] - x2) < 1e-3 and abs(hs[3] - y2) < 1e-3
                ):
                    continue
                if all_lines[h].distance(pt) <= 1e-4:
                    touching_other = True
                    break
            if not touching_other:
                true_dangles.append((px, py, ox, oy, L))

    print(f"Non-water segments: {len(nw_segs)}, match: {len(match_segs)}, true dangles: {len(true_dangles)}")

    # (a) First snap micro-gaps (<= 0.35 pt) directly onto nearest other segment — closes ALL
    #     AutoCAD/BricsCAD PDF coordinate-rounding gaps cleanly without changing topology!
    from scipy.spatial import cKDTree
    from shapely.ops import nearest_points
    used_dash = set()
    if true_dangles:
        for i, (px, py, ox, oy, L) in enumerate(true_dangles):
            pt = Point(px, py)
            hits = tree.query(pt.buffer(0.35))
            best = None
            for h in hits:
                seg = base_segs[h]
                if (min(math.hypot(seg[0] - px, seg[1] - py), math.hypot(seg[2] - px, seg[3] - py)) < 1e-3
                        and abs((seg[2] - seg[0]) * oy - (seg[3] - seg[1]) * ox) < 1e-2):
                    continue
                d = all_lines[h].distance(pt)
                if 1e-5 < d <= 0.35:
                    np_pt = nearest_points(pt, all_lines[h])[1]
                    if best is None or d < best[0]:
                        best = (d, np_pt.x, np_pt.y)
            if best is not None:
                bridges_snap.append([px, py, best[1], best[2]])
                used_dash.add(i)

        # (b) Bridge colinear dashed pairs (gap <= 10.5 pt, angle <= 12 deg, perp <= 0.5 pt)
        rem_idx = [i for i in range(len(true_dangles)) if i not in used_dash]
        if rem_idx:
            d_xy = np.array([(true_dangles[i][0], true_dangles[i][1]) for i in rem_idx])
            d_tree = cKDTree(d_xy)
            dash_paired = set()
            for a_pos, i in enumerate(rem_idx):
                px, py, ox, oy, L = true_dangles[i]
                best = None
                for b_pos in d_tree.query_ball_point([px, py], r=10.5):
                    if b_pos <= a_pos:
                        continue
                    j = rem_idx[b_pos]
                    qx, qy, qox, qoy, Lq = true_dangles[j]
                    vx, vy = qx - px, qy - py
                    dist = math.hypot(vx, vy)
                    if dist < 0.30 or dist > 10.5:
                        continue
                    dot1 = (ox * vx + oy * vy) / dist
                    dot2 = (qox * (-vx) + qoy * (-vy)) / dist
                    if dot1 < 0.96 or dot2 < 0.96:
                        continue
                    perp = abs(ox * vy - oy * vx)
                    if perp > 0.5:
                        continue
                    if best is None or dist < best[0]:
                        best = (dist, j, qx, qy)
                if best is not None:
                    _, j, qx, qy = best
                    bridges_dash.append([px, py, qx, qy])
                    dash_paired.add(i)
                    dash_paired.add(j)
            used_dash |= dash_paired

        # (c) Snap remaining dangles to nearest segment within 1.8 pt (or ray hit within 6.0 pt)
        for i, (px, py, ox, oy, L) in enumerate(true_dangles):
            if i in used_dash:
                continue
            pt = Point(px, py)
            hits = tree.query(pt.buffer(1.8))
            best = None
            for h in hits:
                seg = base_segs[h]
                if (min(math.hypot(seg[0] - px, seg[1] - py), math.hypot(seg[2] - px, seg[3] - py)) < 1e-3
                        and abs((seg[2] - seg[0]) * oy - (seg[3] - seg[1]) * ox) < 1e-2):
                    continue
                ln = all_lines[h]
                d = ln.distance(pt)
                if 0.05 < d <= 1.8:
                    np_pt = nearest_points(pt, ln)[1]
                    if best is None or d < best[0]:
                        best = (d, np_pt.x, np_pt.y)
            if best is not None:
                bridges_snap.append([px, py, best[1], best[2]])
            else:
                ray = LineString([(px + 0.05 * ox, py + 0.05 * oy), (px + 6.0 * ox, py + 6.0 * oy)])
                rhits = tree.query(ray)
                rbest = None
                for h in rhits:
                    ln = all_lines[h]
                    inter = ray.intersection(ln)
                    if inter.is_empty:
                        continue
                    pts_i = [inter] if inter.geom_type == "Point" else (
                        list(inter.geoms) if hasattr(inter, "geoms") else []
                    )
                    for pi in pts_i:
                        if pi.geom_type != "Point":
                            continue
                        d = math.hypot(pi.x - px, pi.y - py)
                        if 0.1 < d <= 6.0:
                            if rbest is None or d < rbest[0]:
                                rbest = (d, pi.x, pi.y)
                if rbest is not None:
                    bridges_snap.append([px, py, rbest[1], rbest[2]])

    print(f"Bridges: dash={len(bridges_dash)}, snap/ray={len(bridges_snap)}, water={len(water_snaps)}")
    return base_segs, base_grp, bridges_dash, bridges_snap + water_snaps


def border_fraction(boundary, tree: STRtree, lines: list[LineString], buf: float = 0.08) -> float:
    blen = boundary.length
    if blen <= 1e-6:
        return 0.0
    hits = tree.query(boundary.buffer(buf))
    if len(hits) == 0:
        return 0.0
    cov = boundary.intersection(unary_union([lines[h].buffer(buf) for h in hits])).length
    return min(1.0, cov / blen)


def plot_faces(faces, labels, out_path, xlim=None, ylim=None, title=""):
    fig, ax = plt.subplots(figsize=(12, 12) if xlim is None else (11, 9))
    rng = np.random.default_rng(7)
    patches, colors = [], []
    for f in faces:
        poly = Polygon(f["ring"], f["holes"])
        if xlim and (poly.bounds[2] < xlim[0] or poly.bounds[0] > xlim[1]):
            continue
        if ylim and (poly.bounds[3] < ylim[0] or poly.bounds[1] > ylim[1]):
            continue
        if f["kind"] == "road":
            c = (0.95, 0.35, 0.35, 0.55)
        elif f["kind"] == "water":
            c = (0.25, 0.55, 0.95, 0.55)
        elif f["kind"] == "tiny":
            c = (0.7, 0.7, 0.7, 0.35)
        else:
            c = (*rng.uniform(0.35, 0.92, 3), 0.55)
        patches.append(MplPolygon(f["ring"], closed=True))
        colors.append(c)
    pc = PatchCollection(patches, facecolors=colors, edgecolors="k", linewidths=0.35 if xlim is None else 0.7)
    ax.add_collection(pc)
    if xlim and ylim:
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        for lb in labels:
            if xlim[0] <= lb["x"] <= xlim[1] and ylim[0] <= lb["y"] <= ylim[1] and lb["size"] < 8:
                ax.text(lb["x"], lb["y"], lb["text"], fontsize=5, ha="center", va="center", color="black")
    else:
        ax.autoscale()
    ax.set_aspect("equal")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    cad = json.load(open(os.path.join(C.WORK_DIR, "cad_segments.json")))
    lbl_data = json.load(open(os.path.join(C.WORK_DIR, "cad_labels.json")))
    H = cad["height"]
    groups = cad["groups"]

    base_segs, base_grp, bridges_dash, bridges_snap = bridge_gaps(groups)

    # Build layer-specific line trees for classifying faces
    grp_lines: dict[str, list[LineString]] = defaultdict(list)
    for s, g in zip(base_segs, base_grp):
        grp_lines[g].append(LineString([(s[0], s[1]), (s[2], s[3])]))
    grp_trees = {g: STRtree(v) for g, v in grp_lines.items()}

    # Combine all linework and polygonize!
    all_lines = [LineString([(s[0], s[1]), (s[2], s[3])]) for s in base_segs]
    all_lines.extend(LineString([(s[0], s[1]), (s[2], s[3])]) for s in bridges_dash)
    all_lines.extend(LineString([(s[0], s[1]), (s[2], s[3])]) for s in bridges_snap)

    print(f"Noding {len(all_lines)} segments ...")
    import shapely
    noded = shapely.union_all(all_lines, grid_size=0.005)
    raw_polys = list(polygonize(noded))
    print(f"Polygonized {len(raw_polys)} raw faces")

    faces = []
    kind_counts = Counter()
    for i, poly in enumerate(raw_polys):
        if poly.is_empty or poly.area < 0.05:
            continue
        bnd = poly.boundary
        a = poly.area
        p = poly.length
        compact = (4.0 * math.pi * a / (p * p)) if p > 0 else 0.0
        # Approx avg half-width = area / perim (in pt; 1 pt ~ 6.45 m)
        w_eff = a / p if p > 0 else 0.0

        f_road = border_fraction(bnd, grp_trees["road"], grp_lines["road"], buf=0.12)
        f_water = border_fraction(bnd, grp_trees["water"], grp_lines["water"], buf=0.12)
        f_parcel = border_fraction(bnd, grp_trees["parcel"], grp_lines["parcel"], buf=0.12)
        f_section = border_fraction(bnd, grp_trees["section"], grp_lines["section"], buf=0.12)

        rp = poly.representative_point()
        sheet = C.sheet_from_cad_xy(rp.x, rp.y)

        # Classify face
        if a < 1.2:
            kind = "tiny"
        elif f_water >= 0.72 and f_parcel < 0.35:
            kind = "water"
        elif f_road >= 0.60 and (w_eff < 2.8 or compact < 0.12):
            kind = "road"
        elif f_road >= 0.85 and a < 120.0:
            kind = "road"
        else:
            kind = "parcel"

        kind_counts[kind] += 1
        faces.append({
            "fid": i,
            "kind": kind,
            "sheet": sheet,
            "area_cad": round(a, 3),
            "perim_cad": round(p, 3),
            "w_eff": round(w_eff, 3),
            "compact": round(compact, 4),
            "f_road": round(f_road, 3),
            "f_water": round(f_water, 3),
            "f_parcel": round(f_parcel, 3),
            "f_section": round(f_section, 3),
            "rep": [round(rp.x, 3), round(rp.y, 3)],
            "ring": [[round(x, 3), round(y, 3)] for x, y in poly.exterior.coords],
            "holes": [[[round(x, 3), round(y, 3)] for x, y in r.coords] for r in poly.interiors],
        })

    print("Face classification:", dict(kind_counts))
    parcel_area = sum(f["area_cad"] for f in faces if f["kind"] == "parcel")
    water_area = sum(f["area_cad"] for f in faces if f["kind"] == "water")
    road_area = sum(f["area_cad"] for f in faces if f["kind"] == "road")
    print(f"Area (CAD pt^2): parcel={parcel_area:,.0f}, water={water_area:,.0f}, road={road_area:,.0f}")
    # Rough acres estimate using ~6.4 m/pt -> 98.8 pt^2/ac
    print(f"Rough acres (@ 6.40 m/pt): parcel={parcel_area*40.96/4046.86:,.0f} ac, water={water_area*40.96/4046.86:,.0f} ac, road={road_area*40.96/4046.86:,.0f} ac")

    with open(FACES_JSON, "w") as f:
        json.dump({"height": H, "faces": faces}, f)
    print(f"Wrote {FACES_JSON}")

    labels = lbl_data["labels"]
    plot_faces(faces, labels, os.path.join(C.QA_DIR, "polygonize_overview.png"),
               title=f"Sebec CAD polygonize: parcel={kind_counts['parcel']}, road={kind_counts['road']}, water={kind_counts['water']}, tiny={kind_counts['tiny']}")
    # Zooms (y-flipped coords: H - y_raw)
    plot_faces(faces, labels, os.path.join(C.QA_DIR, "polygonize_zoom_village.png"),
               xlim=(1080, 1460), ylim=(H - 460, H - 180), title="Polygonize Zoom: Village")
    plot_faces(faces, labels, os.path.join(C.QA_DIR, "polygonize_zoom_lake_west.png"),
               xlim=(500, 920), ylim=(H - 440, H - 180), title="Polygonize Zoom: Lake West")
    plot_faces(faces, labels, os.path.join(C.QA_DIR, "polygonize_zoom_map7_10.png"),
               xlim=(1680, 2040), ylim=(H - 1240, H - 860), title="Polygonize Zoom: Map 7/10")
    print("Saved polygonize QA PNGs")


if __name__ == "__main__":
    main()
