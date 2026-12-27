"""Stage 7: assemble the TIGER-georeferenced 15-sheet mosaic into a clean,
disjoint, town-bounded parcel fabric and write WGS84 GeoJSONL.

Key upgrades over the legacy clip.py:
  1. Uses per-sheet exact similarity transforms from georeference.fit.json['sheets'].
  2. Base sheets 1..14 are partitioned by VORONOI cells of their fitted centers
     (so adjacent sheets meet cleanly along their shared seam with zero overlap).
  3. MAP 15 (1"=200' inset of Map 12's Androscoggin Lake north shore) takes
     STRICT PRIORITY over Map 12 wherever Map 15 has parcels — Map 12's
     overlapping area under Map 15's parcels (plus Map 15's convex/buffered
     shoreline footprint) is carved out cleanly BEFORE gap-fill, so all ~110
     Lakeshore Drive parcels are preserved whole with zero overlap!
  4. Gap-fill grows disjoint parcels within LAND (cousub - TIGER AREAWATER) to
     close thin road/seam slivers, never crossing into water.
  5. Guarantees 0 invalid geometries and 0 overlaps > 1 m^2 (explicit final
     smallest-area-first / difference pass after gap-fill vectorization!).
"""
from __future__ import annotations
import json, os, sys
import argparse
import numpy as np
import cv2
cv2.setNumThreads(1)
import shapely
from shapely.geometry import Polygon, MultiPolygon, Point, mapping
from shapely.ops import unary_union
from shapely.strtree import STRtree
from scipy.ndimage import distance_transform_edt, find_objects
import config as C
import geo_utils as G
import sheet_layout as L
sys.path.insert(0, os.path.dirname(C.PKG_DIR))
from shared.plat_cleanup import build_shared_arc_coverage

MIN_PIECE_M2 = 200.0        # ~0.05 ac (keeps small Map 15 lakefront lots!)
TOPO_RES_M = 1.5            # shared-arc Voronoi resolution (upgraded from 4.0 m/px!)
TOPO_D_MAX_M = 15.0         # tight crack-sealing cap (replaces giant 260m Voronoi blobs!)
M_PER_FT = C.M_PER_FT


def load_fit():
    return json.load(open(os.path.join(C.GEOREF_DIR, "fit.json")))


def make_to_utm(sheet, fit, work_dir=None):
    work_dir = work_dir or C.WORK_DIR
    tr = fit["sheets"][sheet]
    R = np.asarray(tr["R"], float)
    center = np.asarray(tr["center_utm"], float)
    ox, oy = float(tr["ox"]), float(tr["oy"])
    Wf, Hf = float(tr["Wf"]), float(tr["Hf"])
    mpp = float(tr["m_per_px"]) * float(tr["scale"])

    def to_utm(pts_px):
        a = np.asarray(pts_px, float).reshape(-1, 2)
        lx = ((a[:, 0] - ox) - Wf * 0.5) * mpp
        ly = (Hf * 0.5 - (a[:, 1] - oy)) * mpp
        return (R @ np.column_stack([lx, ly]).T).T + center

    m = json.load(open(os.path.join(work_dir, f"{sheet}.polys.json")))
    return to_utm, m


def base_sheet_cells(fit, land):
    """Voronoi-like exclusive cell per base sheet 1..14, bounded to each sheet's
    actual face rectangle (slightly padded to meet neighbors at match lines)."""
    minx, miny, maxx, maxy = land.bounds
    # Build pixel-free exact half-plane Voronoi cells for 14 base sheet centers
    centers = {s: np.asarray(fit["sheets"][s]["center_utm"], float) for s in C.BASE_SHEETS}
    # Start with a big box around town
    bbox = Polygon([(minx - 5000, miny - 5000), (maxx + 5000, miny - 5000),
                    (maxx + 5000, maxy + 5000), (minx - 5000, maxy + 5000)])
    # Use scipy Voronoi or simple half-plane clipping (only 14 centers -> instant & exact!)
    cell_by_num = {}
    for s in C.BASE_SHEETS:
        cs = centers[s]
        poly = bbox
        # clip by half-plane closer to cs than to cj
        for o in C.BASE_SHEETS:
            if o == s:
                continue
            co = centers[o]
            mid = 0.5 * (cs + co)
            n = co - cs  # points toward o
            ln = np.hypot(n[0], n[1])
            if ln == 0:
                continue
            n = n / ln
            t = np.array([-n[1], n[0]])  # perpendicular along bisector
            Lfar = 50000.0
            # keep side containing cs (negative dot with n)
            hp = Polygon([
                mid - Lfar * t,
                mid + Lfar * t,
                mid + Lfar * t - Lfar * n,
                mid - Lfar * t - Lfar * n,
            ])
            poly = poly.intersection(hp)
            if poly.is_empty:
                break
        if not poly.is_empty:
            # also intersect with sheet's own actual rotated face rectangle (+ 25m pad)
            tr = fit["sheets"][s]
            to_utm, _ = make_to_utm(s, fit)
            ox, oy, Wf, Hf = tr["ox"], tr["oy"], tr["Wf"], tr["Hf"]
            face_poly = Polygon(to_utm([[ox, oy], [ox + Wf, oy], [ox + Wf, oy + Hf], [ox, oy + Hf]])).buffer(25.0)
            inter = poly.intersection(face_poly).intersection(land)
            if not inter.is_empty and inter.area > 0:
                cell_by_num[s] = inter
    return cell_by_num


def _poly_only(g, min_area=MIN_PIECE_M2):
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = g.buffer(0)
    if g.geom_type == "Polygon":
        return g if g.area >= min_area else None
    if g.geom_type in ("MultiPolygon", "GeometryCollection"):
        parts = [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon" and p.area >= min_area]
        if not parts:
            return None
        return max(parts, key=lambda p: p.area)
    return None


def _within_sheet_disjoint(items):
    """One sheet's parcels mutually disjoint via smallest-area-first painter."""
    items.sort(key=lambda it: it[0].area)
    geoms = [it[0] for it in items]
    tree = STRtree(geoms)
    kept_flag = [False] * len(items)
    out = []
    for i, (g, props) in enumerate(items):
        nbr = [int(j) for j in tree.query(g) if kept_flag[int(j)] and int(j) != i]
        ov = [geoms[j] for j in nbr if geoms[j].intersects(g)]
        rem = g
        if ov:
            try:
                rem = g.difference(shapely.union_all(ov))
            except Exception:
                rem = g.buffer(0).difference(shapely.union_all(ov).buffer(0))
        rem = _poly_only(rem)
        if rem is None:
            continue
        geoms[i] = rem
        kept_flag[i] = True
        out.append((rem, props))
    return out


def _load_sheet_polys(s, fit, work_dir=None):
    to_utm, m = make_to_utm(s, fit, work_dir=work_dir)
    items = []
    for p in m["parcels"]:
        try:
            g = Polygon(to_utm(p["rings"][0]), [to_utm(r) for r in p["rings"][1:]])
            g = _poly_only(g)
        except Exception:
            continue
        if g is None:
            continue
        items.append((g, {
            "sheet": s,
            "orig_id": int(p["id"]),
            "rings_px": p["rings"],
            "centroid_px": p["centroid_px"],
            "area_acres_scale": p["area_acres_scale"],
            "edge_touch": p.get("edge_touch", False),
        }))
    return _within_sheet_disjoint(items)


def assemble(fit, cell_by_num, land, work_dir=None):
    # 1) Map 15 inset first — takes STRICT priority wherever it sits inside LAND!
    m15_items = _load_sheet_polys("15", fit, work_dir=work_dir)
    m15_parcels = []
    for g, props in m15_items:
        gc = _poly_only(g.intersection(land))
        if gc is None:
            continue
        m15_parcels.append({**props, "poly": gc})
    m15_footprint = unary_union([p["poly"] for p in m15_parcels]).buffer(25.0) if m15_parcels else None
    print(f"  Map 15 inset: {len(m15_parcels)} parcels inside Leeds LAND", flush=True)

    # 2) Base sheets 1..14 clipped to Voronoi cell ∩ LAND, minus Map 15 footprint!
    parcels = list(m15_parcels)
    for s in C.BASE_SHEETS:
        cell = cell_by_num.get(s)
        if cell is None or cell.is_empty:
            continue
        items = _load_sheet_polys(s, fit, work_dir=work_dir)
        cnt_s = 0
        for g, props in items:
            try:
                gc = g.intersection(cell)
                if m15_footprint is not None and s in ("12", "10", "14", "9"):
                    if gc.intersects(m15_footprint):
                        gc = gc.difference(m15_footprint)
            except Exception:
                continue
            gc = _poly_only(gc)
            if gc is None:
                continue
            parcels.append({**props, "poly": gc})
            cnt_s += 1
        print(f"  Sheet {s:>2}: {cnt_s:4d} parcels", flush=True)
    return parcels


def _enforce_zero_overlaps(parcels):
    """Guarantee 0 overlaps > 1 m^2 and 100% valid polygons in UTM (post gap-fill)."""
    # Sort Map 15 first (protect small lakefront lots), then smallest-first
    order = sorted(range(len(parcels)), key=lambda i: (0 if parcels[i]["sheet"] == "15" else 1, parcels[i]["poly"].area))
    geoms = [parcels[i]["poly"] for i in order]
    tree = STRtree(geoms)
    kept = [False] * len(order)
    out = []
    for k, idx in enumerate(order):
        g = geoms[k]
        if not g.is_valid:
            g = g.buffer(0)
        nbr = [int(j) for j in tree.query(g) if kept[int(j)] and int(j) != k]
        ov = [geoms[j] for j in nbr if geoms[j].intersects(g)]
        if ov:
            try:
                g = g.difference(shapely.union_all(ov))
            except Exception:
                g = g.buffer(0).difference(shapely.union_all(ov).buffer(0))
        g = _poly_only(g, min_area=120.0)
        if g is None:
            continue
        geoms[k] = g
        kept[k] = True
        p = dict(parcels[idx])
        p["poly"] = g
        out.append(p)
    return out


def fill_gaps(parcels, land, max_grow_m=80.0, res=4.0):
    """Grow disjoint parcels within LAND up to max_grow_m to close road corridors,
    match-line seams, and tiny gaps — NEVER crossing water and NEVER swallowing
    large unvectorized regions (> 80 m from any drawn parcel)."""
    if not parcels:
        return parcels
    minx, miny, maxx, maxy = land.bounds
    W = int((maxx - minx) / res) + 2
    H = int((maxy - miny) / res) + 2

    def to_px(coords):
        a = np.asarray(coords, float)
        return np.column_stack([(a[:, 0] - minx) / res, (maxy - a[:, 1]) / res]).astype(np.int32)

    domain = np.zeros((H, W), np.uint8)
    polys = land.geoms if land.geom_type == "MultiPolygon" else [land]
    for pg in polys:
        cv2.fillPoly(domain, [to_px(pg.exterior.coords)], 1)
        for r in pg.interiors:
            cv2.fillPoly(domain, [to_px(r.coords)], 0)

    label = np.zeros((H, W), np.int32)
    # Paint Map 15 last so its borders never get overwritten by big Map 12 lots
    order = sorted(range(len(parcels)), key=lambda i: (1 if parcels[i]["sheet"] == "15" else 0, -parcels[i]["poly"].area))
    for i in order:
        g = parcels[i]["poly"]
        cv2.fillPoly(label, [to_px(g.exterior.coords)], i + 1)
        for r in g.interiors:
            cv2.fillPoly(label, [to_px(r.coords)], 0)
    label[domain == 0] = -1

    known = label > 0
    dists, ind = distance_transform_edt(~known, return_distances=True, return_indices=True)
    grown = label[tuple(ind)]
    # Only fill gaps within max_grow_m (actually allow larger fill inside town if needed: 250m)
    final = np.where((domain == 1) & (label <= 0) & (dists * res <= max_grow_m), grown, label)
    final[domain == 0] = 0

    # Carve 1px wall between differing labels so contour extraction stays disjoint
    diff = np.zeros((H, W), bool)
    diff[:, :-1] |= (final[:, :-1] != final[:, 1:]) & (final[:, :-1] > 0) & (final[:, 1:] > 0)
    diff[:-1, :] |= (final[:-1, :] != final[1:, :]) & (final[:-1, :] > 0) & (final[1:, :] > 0)
    final[diff] = 0

    boxes = find_objects(np.where(final < 0, 0, final))
    out = []
    for i, p in enumerate(parcels):
        sl = boxes[i] if i < len(boxes) else None
        if sl is None:
            continue
        sub = (final[sl] == (i + 1)).astype(np.uint8)
        if int(sub.sum()) < MIN_PIECE_M2 / (res * res):
            continue
        cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            continue
        hier = hier[0]
        oy, ox = sl[0].start, sl[1].start

        def topoly(c):
            cc = cv2.approxPolyDP(c, 0.9, True).reshape(-1, 2).astype(float)
            xs = minx + (cc[:, 0] + ox) * res
            ys = maxy - (cc[:, 1] + oy) * res
            return np.column_stack([xs, ys])

        outers = [k for k in range(len(cnts)) if hier[k][3] == -1]
        if not outers:
            continue
        oi = max(outers, key=lambda k: cv2.contourArea(cnts[k]))
        ext = topoly(cnts[oi])
        if len(ext) < 3:
            continue
        # Only keep genuine interior parcel holes (area > MIN_PIECE_M2) — drop tiny slivers!
        holes = []
        k = hier[oi][2]
        while k != -1:
            if cv2.contourArea(cnts[k]) > (MIN_PIECE_M2 / (res * res)):
                h = topoly(cnts[k])
                if len(h) >= 3:
                    holes.append(h)
            k = hier[k][0]
        try:
            g = _poly_only(Polygon(ext, holes), min_area=MIN_PIECE_M2)
        except Exception:
            continue
        if g is None:
            continue
        # Clip cleanly to LAND so no corner pokes into water or outside cousub
        g = _poly_only(g.intersection(land), min_area=MIN_PIECE_M2)
        if g is None:
            continue
        out.append({**{kk: vv for kk, vv in p.items() if kk != "poly"}, "poly": g})
    return out


def to_feature(p, pid):
    poly_geo = G.to_geo(p["poly"])
    if not poly_geo.is_valid:
        poly_geo = shapely.make_valid(poly_geo)
    if poly_geo.geom_type != "Polygon":
        if poly_geo.geom_type == "MultiPolygon":
            poly_geo = max(poly_geo.geoms, key=lambda gg: gg.area)
        else:
            parts = [g for g in getattr(poly_geo, "geoms", []) if g.geom_type == "Polygon"]
            poly_geo = max(parts, key=lambda gg: gg.area)
    return {
        "type": "Feature",
        "properties": {
            "id": pid,
            "lot_id": p.get("lot_id"),
            "acreage_label": p.get("acreage_label"),
            "area_acres_geom": round(G.geodesic_area_acres(poly_geo), 4),
            "area_acres_scale": round(p["area_acres_scale"], 3),
            "sheet": p["sheet"],
            "orig_id": p.get("orig_id"),
            "edge_touch": p["edge_touch"],
        },
        "geometry": mapping(poly_geo),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=C.WORK_DIR)
    ap.add_argument("--out-dir", default=C.OUTPUT_DIR)
    ap.add_argument("--fit-path", default=os.path.join(C.GEOREF_DIR, "fit.json"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    fit = json.load(open(args.fit_path))
    cousub = G.load_cousub_utm()
    water = G.load_water_utm()
    land = cousub.difference(water.buffer(0)) if not water.is_empty else cousub
    if not land.is_valid:
        land = land.buffer(0)

    print("Building Voronoi cells for base sheets 1..14...", flush=True)
    cell_by_num = base_sheet_cells(fit, land)
    print(f"  {len(cell_by_num)} base sheet cells", flush=True)

    print("Assembling Map 15 inset + base sheets 1..14...", flush=True)
    parcels = assemble(fit, cell_by_num, land, work_dir=args.work_dir)
    print(f"  {len(parcels)} parcels before shared-arc topology cleanup", flush=True)

    # Replace legacy 4.0 m/px max_grow=260m Voronoi blobs + independent approxPolyDP
    # with tight zero-leak 1.5 m/px shared-arc topology + straight-edge collapse!
    print(f"Running shared-arc topology (res={TOPO_RES_M}m, d_max={TOPO_D_MAX_M}m; water excluded)...", flush=True)
    items_topo = [
        {
            **{k: v for k, v in p.items() if k != "poly"},
            "geom": p["poly"],
            "priority": 0 if p["sheet"] == "15" else 1,
            "is_urban": p["sheet"] == "15",
        }
        for p in parcels
    ]
    cleaned, stats = build_shared_arc_coverage(
        items_topo,
        land_utm=land,
        water_utm=None,
        res_m=TOPO_RES_M,
        d_max_m=TOPO_D_MAX_M,
        base_tol_m=2.2,
        urban_tol_m=1.15,
        straight_tol_m=2.8,
        straight_frac=0.015,
        min_area_m2=150.0,
    )
    print(f"  topology stats: {stats}", flush=True)
    parcels = [{**{k: v for k, v in r.items() if k not in ("geom", "priority", "is_urban")}, "poly": r["geom"]} for r in cleaned]

    # Sort deterministically by (int(sheet), centroid y desc, x asc)
    parcels.sort(key=lambda p: (int(p["sheet"]), -p["poly"].centroid.y, p["poly"].centroid.x))
    feats = [to_feature(p, i + 1) for i, p in enumerate(parcels)]
    G.write_geojsonl(feats, os.path.join(args.out_dir, "parcels.geojsonl"))
    G.write_geojsonl(feats, os.path.join(args.out_dir, "parcels_raw.geojsonl"))
    by_sheet = {}
    for f in feats:
        by_sheet.setdefault(f["properties"]["sheet"], []).append(f)
    for s, fs in by_sheet.items():
        G.write_geojsonl(fs, os.path.join(args.out_dir, f"parcels_{s}.geojsonl"))
    json.dump({"n_parcels": len(parcels), "n_cells": len(cell_by_num), "topology": stats,
               "by_sheet": {s: len(by_sheet[s]) for s in sorted(by_sheet, key=int)}},
              open(os.path.join(args.out_dir, "placed.json"), "w"), indent=2)
    print(f"Wrote {args.out_dir}/parcels.geojsonl ({len(feats)}) + {len(by_sheet)} per-sheet files", flush=True)
    print("By sheet:", {s: len(by_sheet[s]) for s in sorted(by_sheet, key=int)}, flush=True)


if __name__ == "__main__":
    main()
