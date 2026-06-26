"""Clip the digitized parcel fabric to the Windsor municipal (cousub) boundary.

Each tax-map sheet deliberately draws past the town line into the neighboring
towns (Whitefield / Jefferson / China / Vassalboro / Somerville / Augusta) for
matchline context. Those are not Windsor parcels, and boundary parcels can spill
slightly across the line under the approximate sheet placement. To produce a
clean town-bounded layer:

  * parcels essentially outside the town are dropped (neighbor-town content);
  * boundary-straddling parcels are clipped to the cousub polygon;
  * fully-interior parcels are left untouched.

This guarantees ~100% of retained parcel area lies inside the cousub. The
unclipped fabric is preserved as output/parcels_raw.geojson, and the original
per-parcel area is kept in `area_acres_full` so area reconciliation is unaffected.

Outputs: rewrites output/parcels.geojson (+ per-sheet) clipped; writes
output/parcels_raw.geojson.
"""
from __future__ import annotations
import json, os
from shapely.geometry import shape, mapping
import src.me_windsor.config as C
import src.me_windsor.geo_utils as G

AC = 4046.8564224
DROP_FRACTION = 0.12     # <12% of the parcel inside town => neighbor-town parcel, drop
MIN_PIECE_AC = 0.005     # drop only true clipping slivers (~218 sq ft); keep real small lots


def main():
    in_path = os.path.join(C.OUTPUT_DIR, "parcels.geojsonl")
    features = G.read_geojsonl(in_path)
    # preserve the unclipped fabric
    G.write_geojsonl(features, os.path.join(C.OUTPUT_DIR, "parcels_raw.geojsonl"))

    cousub = G.load_cousub_utm()
    kept, dropped, clipped_n = [], 0, 0
    by_sheet = {}
    for feat in features:
        g = shape(feat["geometry"])
        gu = G.to_utm(g)
        if not gu.is_valid:
            gu = gu.buffer(0)
        if gu.is_empty or gu.area <= 0:
            dropped += 1
            continue
        inter = gu.intersection(cousub)
        if inter.is_empty:
            dropped += 1
            continue
        frac = inter.area / gu.area            # planar ratio (projection cancels)
        inter_geo = G.to_geo(inter)
        inter_acres = G.geodesic_area_acres(inter_geo)   # ellipsoidal area
        if frac < DROP_FRACTION or inter_acres < MIN_PIECE_AC:
            dropped += 1
            continue
        p = dict(feat["properties"])
        p["area_acres_full"] = p.get("area_acres_geom")     # pre-clip full-parcel area
        if frac < 0.999:
            geom = inter_geo
            p["area_acres_geom"] = round(inter_acres, 3)
            p["clipped"] = True
            clipped_n += 1
        else:
            geom = g
            p["clipped"] = False
        nf = {"type": "Feature", "geometry": mapping(geom), "properties": p}
        kept.append(nf)
        by_sheet.setdefault(p["sheet"], []).append(nf)

    G.write_geojsonl(kept, in_path)        # clipped town-bounded fabric
    for sheet, feats in by_sheet.items():
        G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, f"parcels_{sheet}.geojsonl"))

    print(f"clip to cousub: kept {len(kept)}  clipped {clipped_n}  dropped {dropped} "
          f"(neighbor-town / spillover)")
    return len(kept), clipped_n, dropped


if __name__ == "__main__":
    main()
