"""Stage 7: clip the digitized parcel fabric to the Newfield municipal (cousub)
boundary. Each sheet draws past the town line into the neighbours (Parsonsfield N,
Limerick E, Waterboro SE, Shapleigh S, Acton W, Wakefield NH W) for matchline
context; those are not Newfield parcels, and boundary parcels can spill across the
line under the approximate sheet placement. To produce a clean town-bounded layer:

  * parcels essentially outside town are dropped (neighbour-town content);
  * boundary-straddling parcels are clipped to the cousub polygon;
  * fully-interior parcels are left untouched.

The deduped unclipped fabric is preserved as parcels_unclipped.geojsonl; the
per-parcel pre-clip area is kept in `area_acres_full` so area reconciliation is
unaffected. All areas are GEODESIC (GRS80). Rewrites parcels.geojsonl + per-sheet.
"""
from __future__ import annotations
import os
from shapely.geometry import shape, mapping
import config as C
import geo_utils as G

DROP_FRACTION = 0.12     # <12% of the parcel inside town => neighbour-town parcel
MIN_PIECE_AC = 0.01      # drop true clipping slivers; keep real small lots


def main():
    in_path = os.path.join(C.OUTPUT_DIR, "parcels.geojsonl")
    features = G.read_geojsonl(in_path)
    G.write_geojsonl(features, os.path.join(C.OUTPUT_DIR, "parcels_unclipped.geojsonl"))

    cousub = G.load_cousub_utm()
    kept, dropped, clipped_n = [], 0, 0
    by_sheet = {}
    for feat in features:
        g = shape(feat["geometry"])
        gu = G.to_utm(g)
        if not gu.is_valid:
            gu = gu.buffer(0)
        if gu.is_empty or gu.area <= 0:
            dropped += 1; continue
        inter = gu.intersection(cousub)
        if inter.is_empty:
            dropped += 1; continue
        frac = inter.area / gu.area                     # planar ratio (projection cancels)
        inter_geo = G.to_geo(inter)
        inter_acres = G.geodesic_area_acres(inter_geo)
        if frac < DROP_FRACTION or inter_acres < MIN_PIECE_AC:
            dropped += 1; continue
        p = dict(feat["properties"])
        p["area_acres_full"] = p.get("area_acres_geom")
        if frac < 0.999:
            geom = inter_geo
            p["area_acres_geom"] = round(inter_acres, 3)
            p["clipped"] = True; clipped_n += 1
        else:
            geom = g; p["clipped"] = False
        nf = {"type": "Feature", "geometry": mapping(geom), "properties": p}
        kept.append(nf)
        by_sheet.setdefault(p["sheet"], []).append(nf)

    G.write_geojsonl(kept, in_path)
    for sheet, feats in by_sheet.items():
        G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, f"parcels_{sheet}.geojsonl"))
    print(f"clip to cousub: kept {len(kept)}  clipped {clipped_n}  dropped {dropped} "
          f"(neighbour-town / spillover)")
    return len(kept), clipped_n, dropped


if __name__ == "__main__":
    main()
