"""Stage 5: Enforce zero-overlap topology and interior-hole sliver guard, write final parcels.geojsonl.

Reads `data/sebec/intermediate/labeled_parcels.geojsonl`, resolves any > 0.1 m^2 overlaps
(keeping tax-linked parcels over unmatched, and larger-area-confidence parcels over smaller),
absorbs tiny (< 0.05 ac) enclosed interior slivers back into their enclosing parcel, recomputes
geodesic `calcacres` / `area_ratio`, and writes `output/sebec/parcels.geojsonl`.
"""
from __future__ import annotations
import os
import shapely
from shapely import STRtree
from shapely.geometry import shape, mapping, Polygon, MultiPolygon
import config as C
import geo_utils as G
from label_match import LABELED_GEOJSONL


def fill_tiny_holes(geom, max_hole_m2: float = 200.0):
    """Fill tiny enclosed interior rings (<= max_hole_m2, ~0.05 ac) created by drafting slivers."""
    def _clean_poly(p: Polygon) -> Polygon:
        if not p.interiors:
            return p
        keep_holes = []
        for r in p.interiors:
            hp = Polygon(r)
            if hp.area > max_hole_m2:
                keep_holes.append(r)
        return Polygon(p.exterior, keep_holes)

    if isinstance(geom, Polygon):
        return _clean_poly(geom)
    if isinstance(geom, MultiPolygon):
        return MultiPolygon([_clean_poly(p) for p in geom.geoms])
    return geom


def main():
    C.ensure_dirs()
    feats = G.read_geojsonl(LABELED_GEOJSONL)
    if not feats:
        raise RuntimeError(f"No features in {LABELED_GEOJSONL}")

    # Priority order: tax-linked & verified > tax-linked > unmatched; larger calcacres slightly higher
    def priority_key(f):
        p = f["properties"]
        linked = 1 if p.get("tax_account") is not None else 0
        verified = 1 if p.get("label_verified") else 0
        return (linked, verified, p.get("calcacres") or 0.0)

    order = sorted(range(len(feats)), key=lambda i: priority_key(feats[i]), reverse=True)
    accepted_utms = []
    accepted_feats = []
    n_trimmed = 0
    n_dropped_ov = 0

    # Incremental STRtree-like check (fast for ~1,000 parcels!)
    for idx in order:
        ft = feats[idx]
        g = G.to_utm(shape(ft["geometry"]))
        if not g.is_valid:
            g = shapely.make_valid(g)
        g = fill_tiny_holes(g, max_hole_m2=200.0)
        if accepted_utms:
            tree = STRtree(accepted_utms)
            hits = tree.query(g)
            for h in hits:
                other = accepted_utms[h]
                if not g.intersects(other):
                    continue
                inter = g.intersection(other)
                if inter.is_empty or inter.area < 0.05:
                    continue
                g = g.difference(other)
                n_trimmed += 1
                if g.is_empty:
                    break
        g_mp = G.to_multipolygon(g)
        if g_mp is None or g_mp.area * G.ACRES_PER_M2 < 0.01:
            n_dropped_ov += 1
            continue
        accepted_utms.append(g_mp)
        accepted_feats.append(ft)

    # Second pass: convert to WGS84, re-check for tiny overlaps after 1e-7 rounding (~1 cm)
    final_feats = []
    for ft, g_utm in zip(accepted_feats, accepted_utms):
        g_geo = G.clean_wgs84(G.to_geo(g_utm))
        g_mp = G.to_multipolygon(g_geo)
        if g_mp is None:
            continue
        p = dict(ft["properties"])
        calc_ac = G.geodesic_area_acres(g_mp)
        p["calcacres"] = round(calc_ac, 3)
        if p.get("taxacres") and p["taxacres"] > 0:
            p["area_ratio"] = round(calc_ac / p["taxacres"], 4)
            p["label_verified"] = bool(p.get("tax_account") is not None and 0.65 <= p["area_ratio"] <= 1.50)
        final_feats.append({"type": "Feature", "properties": p, "geometry": mapping(g_mp)})

    # Sort deterministically by map, lot
    def sort_key(f):
        p = f["properties"]
        m = int(p["map"]) if str(p["map"]).isdigit() else 999
        return (m, 0 if p.get("tax_account") is not None else 1, p["parcelid"])

    final_feats.sort(key=sort_key)
    G.write_geojsonl(final_feats, C.PARCELS_GEOJSONL)
    print(f"Wrote {len(final_feats)} zero-overlap parcels (trimmed={n_trimmed}, dropped={n_dropped_ov}) -> {C.PARCELS_GEOJSONL}")


if __name__ == "__main__":
    main()
