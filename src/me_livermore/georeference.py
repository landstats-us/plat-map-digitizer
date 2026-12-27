"""Stage 6 (2026 upgrade): build the seamless georeferenced parcel fabric.

Key 2026 upgrades:
  * RES = 2.5 m/px (sharper urban/waterfront camp lots)
  * Drops blank sheet-collar polygons (edge_touch > 20 ac urban unless real CAMA lot;
    edge_touch > 180 ac rural unless real CAMA lot; unconditional > 350 ac cap) so
    no giant pale-yellow collar rectangle ever overwrites neighboring rural/urban lots!
  * Two-pass sheet compositing: Voronoi claim first, then claim any still-empty pixel
    (prevents clipping real lots against blank neighboring sheet space).
  * Tight urban footprint (12 m dilate around real non-collar U parcels only; never
    leaves uncovered holes where ufill==0).
  * Protects labeled parcels in dissolve_slivers() and drops interior-hole slivers <50 m^2.
  * Planar partition (0 overlaps > 1 m^2) + set_precision(1e-7) + make_valid (0 invalid).
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import numpy as np
import cv2
from scipy import ndimage
import shapely
from shapely.geometry import Polygon, mapping
from shapely.strtree import STRtree
from shapely.validation import make_valid
import config as C
import geo_utils as G
sys.path.insert(0, os.path.dirname(C.PKG_DIR))
from shared.plat_cleanup import build_shared_arc_coverage

RES = 1.5                 # m/px shared-arc topology grid (replaces 2.5 m/px dilate+revectorize!)
D_MAX_M = 12.0            # tight crack-sealing distance (never smears blobs across ponds!)
PAD = 60.0                # m pad around the cousub bbox
MIN_PARCEL_M2 = 160.0     # drop fabric fragments below ~0.04 ac
MAX_SEED_ACRES = 350.0    # largest real Livermore CAMA lot is 309 ac (R04-011)


def rot(td):
    c, s = np.cos(np.radians(td)), np.sin(np.radians(td))
    return np.array([[c, -s], [s, c]])


def sheet_world_fn(pl):
    R = rot(pl["theta_deg"])
    anchor = np.array(pl["anchor_m"])
    cu = np.array(pl["center_utm"])

    def fn(ring_px, H, ftpx):
        r = np.asarray(ring_px, float)
        pm = np.column_stack([r[:, 0] * ftpx * C.M_PER_FT, (H - r[:, 1]) * ftpx * C.M_PER_FT])
        return (R @ (pm - anchor).T).T + cu
    return fn


def _load_cama_acres():
    if not os.path.exists(C.TAX_ROLL_JSON):
        return {}
    tr = json.load(open(C.TAX_ROLL_JSON))
    out = {}
    for a in tr["accounts"]:
        sh = a["sheet"]
        d = out.setdefault(sh, {})
        ta = float(a.get("taxacres") or 0.0)
        d[a["lot_norm"]] = max(d.get(a["lot_norm"], 0.0), ta)
        for al in a["lot_aliases"]:
            d[al] = max(d.get(al, 0.0), ta)
    return out


def _is_collar(sheet: str, kind: str, p: dict, cama_ac: dict) -> bool:
    ac = float(p["area_acres_scale"])
    edge = bool(p.get("edge_touch", False))
    lid = p.get("lot_id")
    real_ta = cama_ac.get(sheet, {}).get(lid, 0.0) if lid else 0.0
    if ac > MAX_SEED_ACRES:
        return True
    if kind == "urban":
        # Blank urban sheet collars are huge edge-touching polygons (24-128 ac!)
        if edge and ac > 15.0:
            if not (real_ta >= 8.0 and 0.4 <= ac / real_ta <= 2.5):
                return True
        if ac > 35.0 and real_ta < 15.0:
            return True
    else:
        # Rural blank outer margins touch the neatline and exceed ~160 ac without a matching CAMA lot
        if edge and ac > 160.0:
            if not (real_ta >= 80.0 and 0.4 <= ac / real_ta <= 2.5):
                return True
    return False


def load_placed(placement, work_dir=None):
    work_dir = work_dir or C.WORK_DIR
    cama_ac = _load_cama_acres()
    parcels = []
    sheets = list(placement["sheets"].keys())
    sidx = {s: i for i, s in enumerate(sheets)}
    n_collar = 0
    for s in sheets:
        pl = placement["sheets"][s]
        m = json.load(open(os.path.join(work_dir, f"{s}.polys.json")))
        H = m["face_wh"][1]
        ftpx = m["ft_per_px"]
        fn = sheet_world_fn(pl)
        kind = pl.get("kind", "rural")
        for p in m["parcels"]:
            if _is_collar(s, kind, p, cama_ac):
                n_collar += 1
                continue
            try:
                ext = fn(p["rings"][0], H, ftpx)
                holes = [fn(h, H, ftpx) for h in p["rings"][1:]]
                g = Polygon(ext, holes)
                if not g.is_valid:
                    g = g.buffer(0)
                if g.is_empty or g.geom_type != "Polygon" or g.area <= 0:
                    continue
            except Exception:
                continue
            parcels.append({
                "si": sidx[s], "sheet": s, "kind": kind, "poly": g,
                "area_acres_scale": p["area_acres_scale"],
                "lot_id": p.get("lot_id"), "acreage_label": p.get("acreage_label"),
                "lot_candidates": p.get("lot_candidates") or [],
                "ocr_src": p.get("ocr_src"),
                "glm_text": p.get("glm_text"),
                "edge_touch": bool(p.get("edge_touch", False)),
                "has_cama_lot": bool(p.get("lot_id") and p.get("lot_id") in cama_ac.get(s, {})),
            })
    print(f"  skipped {n_collar} blank sheet-collar / oversized polygons")
    return parcels, sheets


def _topx_fn(grid):
    gx0, gy1 = grid["gx0"], grid["gy1"]

    def topx(coords):
        a = np.asarray(coords, float)
        return np.column_stack([(a[:, 0] - gx0) / RES, (gy1 - a[:, 1]) / RES]).round().astype(np.int32)
    return topx


def _rasterize(geom, topx, val, out):
    polys = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
    for pg in polys:
        if pg.geom_type != "Polygon" or pg.is_empty:
            continue
        cv2.fillPoly(out, [topx(pg.exterior.coords)], val)
        for h in pg.interiors:
            cv2.fillPoly(out, [topx(h.coords)], 0)


def _voronoi(centres, GH, GW, grid):
    seed = np.zeros((GH, GW), np.int32)
    gx0, gy1 = grid["gx0"], grid["gy1"]
    for lab, cu in centres:
        ix = int((cu[0] - gx0) / RES)
        iy = int((gy1 - cu[1]) / RES)
        if 0 <= ix < GW and 0 <= iy < GH:
            seed[iy, ix] = lab
    _, (yi, xi) = ndimage.distance_transform_edt(seed == 0, return_indices=True)
    return seed[yi, xi]


def _paint_parcels(idxs, parcels, vor, cou_mask, topx, GH, GW):
    """Two-pass painting:
    Pass 1: claim pixels within own sheet's Voronoi cell (matched CAMA lots win ties).
    Pass 2: claim still-empty pixels outside own Voronoi cell where neighbor has blank space!
    """
    label = np.zeros((GH, GW), np.int32)
    tmp = np.zeros((GH, GW), np.uint8)
    # Paint unmatched first, then matched CAMA lots so real lots win border overlaps
    ordered = sorted(idxs, key=lambda gi: (1 if parcels[gi]["has_cama_lot"] else 0, -parcels[gi]["area_acres_scale"]))
    for gi in ordered:
        p = parcels[gi]
        tmp[:] = 0
        _rasterize(p["poly"], topx, 1, tmp)
        sel = (tmp > 0) & (vor == p["si"] + 1) & (cou_mask > 0)
        label[sel] = gi + 1
    # Pass 2: fill empty space where neighboring sheet didn't draw anything
    for gi in ordered:
        p = parcels[gi]
        if not p["has_cama_lot"]:
            continue
        tmp[:] = 0
        _rasterize(p["poly"], topx, 1, tmp)
        sel = (tmp > 0) & (label == 0) & (cou_mask > 0)
        label[sel] = gi + 1
    return label


def build(work_dir=None, out_dir=None, placement_path=None):
    work_dir = work_dir or C.WORK_DIR
    out_dir = out_dir or C.OUTPUT_DIR
    placement_path = placement_path or os.path.join(C.GEOREF_DIR, "placement.json")
    os.makedirs(out_dir, exist_ok=True)

    placement = json.load(open(placement_path))
    cou = G.load_cousub_utm()
    if not cou.is_valid:
        cou = cou.buffer(0)
    water = G.load_water_utm()

    parcels, sheets = load_placed(placement, work_dir=work_dir)
    R_parc = [p for p in parcels if p["kind"] == "rural"]
    U_parc = [p for p in parcels if p["kind"] == "urban"]
    print(f"  {len(parcels)} placed real parcels  ({len(R_parc)} rural, {len(U_parc)} urban)")

    # Replace legacy 2.5 m/px rasterize -> cv2.dilate(3x3) -> independent simplify(1.2)
    # -> resolve_overlaps (which caused jagged wavy borders & Brettuns/Round Pond blobs!)
    # with tight 1.5 m/px shared-arc topology + straight-edge collapse!
    items_topo = [
        {
            **{k: v for k, v in p.items() if k != "poly"},
            "geom": p["poly"],
            "priority": 0 if p["kind"] == "urban" else 1,
            "is_urban": p["kind"] == "urban",
        }
        for p in parcels
    ]
    kept, stats = build_shared_arc_coverage(
        items_topo,
        land_utm=cou,
        water_utm=water if not water.is_empty else None,
        res_m=RES,
        d_max_m=D_MAX_M,
        base_tol_m=2.2,
        urban_tol_m=1.15,
        straight_tol_m=2.8,
        straight_frac=0.015,
        min_area_m2=MIN_PARCEL_M2,
        min_hole_m2=50.0,
    )
    print(f"  shared-arc topology: {stats}")

    out = []
    for p in sorted(kept, key=lambda z: -z["geom"].area):
        g = p["geom"]
        for gg in (g.geoms if g.geom_type in ("MultiPolygon", "GeometryCollection") else [g]):
            if gg.geom_type != "Polygon" or gg.area < MIN_PARCEL_M2:
                continue
            geo = G.to_geo(gg)
            try:
                geo = make_valid(geo) if not geo.is_valid else geo
                geo = make_valid(shapely.set_precision(geo, 1e-7))
            except Exception:
                try:
                    geo = make_valid(geo.buffer(0))
                except Exception:
                    continue
            for gp in (geo.geoms if geo.geom_type in ("MultiPolygon", "GeometryCollection") else [geo]):
                if getattr(gp, "geom_type", "") != "Polygon" or gp.is_empty or gp.area <= 0:
                    continue
                if G.geodesic_area_m2(gp) < MIN_PARCEL_M2:
                    continue
                out.append({"type": "Feature", "properties": {
                    "id": len(out), "sheet": p["sheet"], "kind": p["kind"], "lot_id": p.get("lot_id"),
                    "acreage_label": p.get("acreage_label"),
                    "lot_candidates": p.get("lot_candidates") or [],
                    "ocr_src": p.get("ocr_src"),
                    "glm_text": p.get("glm_text"),
                    "area_acres_geom": round(G.geodesic_area_acres(gp), 3),
                    "area_acres_scale": round(p["area_acres_scale"], 3),
                    "edge_touch": bool(p["edge_touch"])}, "geometry": mapping(gp)})

    G.write_geojsonl(out, os.path.join(out_dir, "parcels.geojsonl"))
    G.write_geojsonl(out, os.path.join(out_dir, "parcels_raw.geojsonl"))
    by_sheet = {}
    for f in out:
        by_sheet.setdefault(f["properties"]["sheet"], []).append(f)
    for s, fs in by_sheet.items():
        G.write_geojsonl(fs, os.path.join(out_dir, f"parcels_{s}.geojsonl"))
    json.dump({
        "theta_deg": placement.get("theta_deg"), "res_m": RES, "d_max_m": D_MAX_M,
        "n_placed": len(parcels), "n_rural": len(R_parc), "n_urban": len(U_parc),
        "n_parcels": len(out), "topology": stats,
    }, open(os.path.join(out_dir, "transforms.json"), "w"), indent=1)
    print(f"Wrote {out_dir}/parcels.geojsonl ({len(out)} parcels)")
    return out


def _short_aspect(poly):
    try:
        mrr = poly.minimum_rotated_rectangle
        xs, ys = mrr.exterior.coords.xy
        import math
        e = [math.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i]) for i in range(4)]
        short = min(e[0], e[1])
        long = max(e[0], e[1])
        return short, (long / short if short > 0 else 999.0)
    except Exception:
        return 999.0, 1.0


def dissolve_slivers(kept):
    geoms = [k["poly"] for k in kept]
    is_sliver = []
    for k, g in zip(kept, geoms):
        # Never swallow a parcel with a valid matched CAMA lot!
        if k.get("has_cama_lot") and g.area >= MIN_PARCEL_M2:
            is_sliver.append(False)
            continue
        short, asp = _short_aspect(g)
        smin = SLIVER_SHORT_M_URBAN if k.get("kind") == "urban" else SLIVER_SHORT_M_RURAL
        is_sliver.append(short < smin or (asp > SLIVER_ASPECT and short < SLIVER_ASPECT_SHORT_M))
    if not any(is_sliver):
        return kept
    tree = STRtree(geoms)
    alive = [True] * len(kept)
    order = sorted([i for i, s in enumerate(is_sliver) if s], key=lambda i: geoms[i].area)
    for i in order:
        if not alive[i]:
            continue
        g = kept[i]["poly"]
        best, best_len = None, 0.0
        for j in tree.query(g):
            j = int(j)
            if j == i or not alive[j] or is_sliver[j]:
                continue
            inter = g.boundary.intersection(kept[j]["poly"].boundary)
            ln = inter.length if not inter.is_empty else 0.0
            if ln > best_len:
                best_len, best = ln, j
        if best is None:
            for j in tree.query(g):
                j = int(j)
                if j == i or not alive[j]:
                    continue
                ln = g.boundary.intersection(kept[j]["poly"].boundary).length
                if ln > best_len:
                    best_len, best = ln, j
        if best is None:
            continue
        try:
            u = kept[best]["poly"].union(g)
            if u.geom_type == "MultiPolygon":
                u = max(u.geoms, key=lambda z: z.area)
            kept[best]["poly"] = u
        except Exception:
            continue
        alive[i] = False
    return [k for k, a in zip(kept, alive) if a]


def revectorize(label, parcels, grid):
    gx0, gy1, GW, GH = grid["gx0"], grid["gy1"], grid["GW"], grid["GH"]
    slices = ndimage.find_objects(label)
    feats = []
    for gi, sl in enumerate(slices):
        if sl is None:
            continue
        p = parcels[gi]
        ys, xs = sl
        oy = max(ys.start - 2, 0)
        ox = max(xs.start - 2, 0)
        oy1 = min(ys.stop + 2, GH)
        ox1 = min(xs.stop + 2, GW)
        sub = (label[oy:oy1, ox:ox1] == gi + 1).astype(np.uint8)
        sub = cv2.dilate(sub, np.ones((3, 3), np.uint8))
        cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            continue
        hier = hier[0]
        for i in range(len(cnts)):
            if hier[i][3] != -1:
                continue
            if cv2.contourArea(cnts[i]) * RES * RES < MIN_PARCEL_M2:
                continue
            ext = cnts[i].reshape(-1, 2).astype(float)
            ext_utm = np.column_stack([gx0 + (ext[:, 0] + ox) * RES, gy1 - (ext[:, 1] + oy) * RES])
            holes = []
            ch = hier[i][2]
            while ch != -1:
                if cv2.contourArea(cnts[ch]) * RES * RES > 60.0:
                    h = cnts[ch].reshape(-1, 2).astype(float)
                    holes.append(np.column_stack([gx0 + (h[:, 0] + ox) * RES, gy1 - (h[:, 1] + oy) * RES]))
                ch = hier[ch][0]
            try:
                g = Polygon(ext_utm, holes)
                if not g.is_valid:
                    g = g.buffer(0)
                g = g.simplify(SIMPLIFY_M)
                if g.is_empty or g.area < MIN_PARCEL_M2:
                    continue
            except Exception:
                continue
            for gg in (g.geoms if g.geom_type == "MultiPolygon" else [g]):
                if gg.area >= MIN_PARCEL_M2:
                    feats.append({**{k: p[k] for k in ("sheet", "kind", "area_acres_scale",
                                                       "lot_id", "acreage_label", "lot_candidates",
                                                       "ocr_src", "glm_text", "edge_touch", "has_cama_lot")},
                                  "poly": gg})
    return feats


def resolve_overlaps(feats, min_area_m2=MIN_PARCEL_M2):
    geoms = [f["poly"] for f in feats]
    tree = STRtree(geoms)
    order = sorted(range(len(feats)), key=lambda i: geoms[i].area)
    final = [None] * len(feats)
    kept = []
    for i in order:
        g = feats[i]["poly"]
        for j in tree.query(g):
            j = int(j)
            if j == i or final[j] is None:
                continue
            if final[j].intersects(g):
                try:
                    g = g.difference(final[j])
                except Exception:
                    g = g.buffer(0).difference(final[j].buffer(0))
                if g.is_empty:
                    break
        if g.is_empty:
            continue
        ps = [x for x in (g.geoms if g.geom_type in ("MultiPolygon", "GeometryCollection") else [g])
              if getattr(x, "geom_type", "") == "Polygon" and x.area > 0]
        if not ps:
            continue
        g = max(ps, key=lambda z: z.area)
        if g.area < min_area_m2:
            continue
        final[i] = g
        kept.append({**feats[i], "poly": g})
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=C.WORK_DIR)
    ap.add_argument("--out-dir", default=C.OUTPUT_DIR)
    ap.add_argument("--placement", default=os.path.join(C.GEOREF_DIR, "placement.json"))
    args = ap.parse_args()
    build(work_dir=args.work_dir, out_dir=args.out_dir, placement_path=args.placement)


if __name__ == "__main__":
    main()
