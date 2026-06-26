"""Stage 6: apply the per-sheet placement (assemble.py) to the vectorized parcels,
resolve cross-sheet overlaps with a first-wins planar partition, attach lot id /
acreage, and emit newline-delimited GeoJSON.

Two placement options exist for this map series (no GCPs, hard-cut sheets):
  * THIS module (default) uses assemble.py's Overall-fit + Index-prior chamfer
    placement -- each sheet is placed at its TRUE plot scale where its road network
    best matches the georeferenced Overall sheet. Parcel positions and areas are
    faithful; coverage is limited by the sparsely-drawn large lots that the raster
    simply does not enclose (open boundaries), which leave honest gaps.
  * The alternative grid fit (Parsonsfield-style anisotropic bbox tiling) reaches a
    higher coverage NUMBER but by stretching each sheet to fill a uniform cell and
    sealing the uncaptured centre with a giant fabricated parcel -- less faithful,
    so it is not the default here. (See git history / the README "limitations".)

Transform (mirrors assemble.detail_lines): a parcel point at cropped-face pixel
(x,y) -> p_m = [x, Hface-y]*ft_per_px*0.3048 (m, y-up); world = Rot(theta) @
(p_m - anchor_m) + centre_utm. Then UTM 19N -> WGS84; areas are GEODESIC.

Outputs: output/cornish/parcels.geojsonl (+ _raw, per-sheet), georef/transforms.json
"""
from __future__ import annotations
import json, os
import numpy as np
from shapely.geometry import Polygon, Point, mapping
from shapely.strtree import STRtree
import config as C
import geo_utils as G

M_PER_FT = C.M_PER_FT


def _polys_of(geom):
    t = geom.geom_type
    if t == "Polygon":
        return [geom] if geom.area > 0 else []
    if t in ("MultiPolygon", "GeometryCollection"):
        out = []
        for g in geom.geoms:
            out.extend(_polys_of(g))
        return out
    return []


def sheet_to_utm_fn(sheet, place):
    poly = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.polys.json")))
    W, H = poly["face_wh"]; ftpx = poly["ft_per_px"]
    cu = np.array(place["center_utm"], float)
    th = np.radians(place["theta_deg"]); c, s = np.cos(th), np.sin(th)
    Rm = np.array([[c, s], [-s, c]])
    anchor_m = np.asarray(place.get("anchor_m") or G.parcel_anchor_m(poly), float)

    def fn(pts_px):
        p = np.asarray(pts_px, float)
        pm = np.column_stack([p[:, 0], (H - p[:, 1])]) * ftpx * M_PER_FT
        return (pm - anchor_m) @ Rm + cu
    return fn, poly, ftpx


def load_parcels(placement):
    parcels = []
    for sheet, place in placement["sheets"].items():
        fn, poly, ftpx = sheet_to_utm_fn(sheet, place)
        for p in poly["parcels"]:
            try:
                g = Polygon(fn(p["ring_px"]))
                if not g.is_valid:
                    g = g.buffer(0)
                if g.is_empty or g.geom_type != "Polygon" or g.area <= 0:
                    continue
            except Exception:
                continue
            parcels.append({"sheet": sheet, "poly": g, "cent": g.centroid,
                            "area_acres_scale": p["area_acres_scale"],
                            "lot_id": p.get("lot_id"), "acreage_label": p.get("acreage_label"),
                            "edge_touch": p.get("edge_touch", False)})
    return parcels


def resolve_overlaps(parcels, placement, min_area_m2=120.0):
    """First-wins planar partition -> disjoint fabric (0 overlaps), union preserved.
    Priority: complete parcels (not clipped at a sheet edge) and parcels nearer their
    sheet's placement centre win the overlap (most reliably placed / most atomic)."""
    centers = {s: np.array(p["center_utm"], float) for s, p in placement["sheets"].items()}
    for p in parcels:
        c = centers.get(p["sheet"])
        p["pr"] = (1 if p["edge_touch"] else 0,
                   float(np.hypot(p["cent"].x - c[0], p["cent"].y - c[1])) if c is not None else 0.0)
    geoms = [p["poly"] for p in parcels]
    tree = STRtree(geoms)
    cand = [[int(j) for j in tree.query(g) if int(j) != i] for i, g in enumerate(geoms)]
    order = sorted(range(len(parcels)), key=lambda i: parcels[i]["pr"])
    final = [None] * len(parcels)
    kept = []
    for i in order:
        g = parcels[i]["poly"]
        for j in cand[i]:
            if final[j] is not None and final[j].intersects(g):
                try:
                    g = g.difference(final[j])
                except Exception:
                    g = g.buffer(0).difference(final[j].buffer(0))
                if g.is_empty:
                    break
        if g.is_empty:
            continue
        ps = _polys_of(g)
        if not ps:
            continue
        g = max(ps, key=lambda gg: gg.area)
        if g.area < min_area_m2:
            continue
        p = dict(parcels[i]); p["poly"] = g
        final[i] = g; kept.append(p)
    return kept


def to_feature(p, pid):
    poly_geo = G.to_geo(p["poly"])
    props = {"id": pid, "lot_id": p.get("lot_id"), "acreage_label": p.get("acreage_label"),
             "area_acres_geom": round(G.geodesic_area_acres(poly_geo), 3),
             "area_acres_scale": round(p["area_acres_scale"], 3),
             "sheet": p["sheet"], "edge_touch": bool(p["edge_touch"])}
    return {"type": "Feature", "properties": props, "geometry": mapping(poly_geo)}


def main():
    placement = json.load(open(os.path.join(C.GEOREF_DIR, "placement.json")))
    print("Transforming parcels to UTM (chamfer placement)...")
    parcels = load_parcels(placement)
    print(f"  {len(parcels)} raw placed parcels")
    print("Resolving overlaps (first-wins planar partition)...")
    kept = resolve_overlaps(parcels, placement)
    print(f"  {len(parcels)} -> {len(kept)} disjoint parcels")
    nlot = sum(1 for p in kept if p.get("lot_id")); nac = sum(1 for p in kept if p.get("acreage_label"))
    print(f"  {nlot} with lot id, {nac} with labeled acreage")
    feats = [to_feature(p, i) for i, p in enumerate(kept)]
    G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, "parcels_raw.geojsonl"))
    by_sheet = {}
    for f in feats:
        by_sheet.setdefault(f["properties"]["sheet"], []).append(f)
    for s, fs in by_sheet.items():
        G.write_geojsonl(fs, os.path.join(C.OUTPUT_DIR, f"parcels_{s}.geojsonl"))
    json.dump({"placement": placement["overall_fit"], "n_raw": len(parcels), "n_unique": len(kept)},
              open(os.path.join(C.GEOREF_DIR, "transforms.json"), "w"), indent=1)
    print(f"Wrote output/cornish/parcels.geojsonl ({len(feats)} parcels) + {len(by_sheet)} per-sheet")


if __name__ == "__main__":
    main()
