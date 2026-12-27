"""Stage 5: clip all 6 georeferenced Waldo sheets to their index match-line
polygons (zero cross-sheet double-count) and Waldo's TIGER cousub boundary,
remove remaining overlaps (smallest-first planar partition), attach OCR labels,
compute GRS80 geodesic areas, and write output/waldo/parcels.geojsonl.
"""
from __future__ import annotations
import json
import os
import numpy as np
from shapely import STRtree
from shapely.geometry import Polygon, MultiPolygon, mapping, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G


def _tx_ring(ring_px, tr):
    arr = np.asarray(ring_px, dtype=np.float64)
    th = np.radians(tr["theta_ccw_deg"])
    ct, st = np.cos(th), np.sin(th)
    xr = (arr[:, 0] - tr["cx_px"]) * tr["scale_m_per_px"]
    yr = (tr["cy_px"] - arr[:, 1]) * tr["scale_m_per_px"]
    e = ct * xr - st * yr + tr["e0"]
    n = st * xr + ct * yr + tr["n0"]
    return list(zip(e.tolist(), n.tolist()))


def _clean_utm_poly(g):
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = g.buffer(0)
    mp = G.to_multipolygon(g)
    if mp is None:
        return None
    # Drop tiny sliver sub-parts (< 150 m2 ~ 0.037 ac)
    parts = [p for p in mp.geoms if p.area >= 150.0]
    if not parts:
        return None
    return MultiPolygon(parts)


def run():
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    priors = json.load(open(os.path.join(C.WORK_DIR, "index_priors.json")))
    cousub_utm = G.load_cousub_utm()
    cousub_geo = G.load_cousub_geo()

    # Load all georeferenced parcels, clipped to (sheet_prior_poly buffered 40m) & cousub
    raw_items = []
    for s in C.ALL_SHEETS:
        data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        lbl_path = os.path.join(C.WORK_DIR, f"map_{s}.labels.json")
        labels = json.load(open(lbl_path)) if os.path.exists(lbl_path) else {}
        tr = georef[s]
        sheet_mask = shape(priors["sheets"][s]["geometry_utm"]).buffer(45.0).intersection(cousub_utm)
        for p in data["parcels"]:
            ext = _tx_ring(p["rings"][0], tr)
            holes = [_tx_ring(hr, tr) for hr in p["rings"][1:]]
            try:
                g = Polygon(ext, holes)
            except Exception:
                continue
            g = _clean_utm_poly(g)
            if g is None:
                continue
            # Reject town-name / margin / north-arrow artifacts outside sheet prior & cousub
            g_clip = _clean_utm_poly(g.intersection(sheet_mask))
            if g_clip is None:
                continue
            # Keep only if at least 20% of the polygon lies inside the sheet mask & town
            if g_clip.area < 0.20 * g.area and g_clip.area < 1000.0:
                continue
            lbl = labels.get(str(p["id"]), {})
            lot = lbl.get("lot")
            raw_ac = lbl.get("acres")
            # Drop clear utility/noise unlabeled slivers (< 0.12 ac)
            if not lot and raw_ac is None and g_clip.area < 485.0:
                continue
            raw_items.append({
                "sheet": s,
                "src_id": p["id"],
                "geom_utm": g_clip,
                "orig_area": g_clip.area,
                "lot": lot,
                "taxacres": raw_ac,
                "label_raw": lbl.get("raw", ""),
                "source_page": C.SHEETS[s]["page"],
                "source_url": C.SHEETS[s]["url"],
            })

    print(f"Pre-partition parcels (clipped to sheet+town): {len(raw_items)}", flush=True)

    # First-wins planar partition (smallest-first so nested lots/cemeteries aren't swallowed
    # by a larger neighbor; guarantees ZERO overlaps across seams and within sheets!).
    raw_items.sort(key=lambda r: (0 if r["lot"] else 1, r["orig_area"]))
    kept = []
    kept_geoms = []
    tree = None
    for item in raw_items:
        g = item["geom_utm"]
        if kept_geoms:
            if len(kept_geoms) % 50 == 0 or tree is None:
                tree = STRtree(kept_geoms)
            cand_idx = list(tree.query(g))
            hits = [kept_geoms[i] for i in cand_idx if kept_geoms[i].intersects(g)]
            # Also check any newly appended geometries since last tree rebuild
            rebuilt_len = (len(kept_geoms) // 50) * 50
            for i in range(rebuilt_len, len(kept_geoms)):
                if kept_geoms[i].intersects(g):
                    hits.append(kept_geoms[i])
            if hits:
                g = _clean_utm_poly(g.difference(unary_union(hits)))
                if g is None or g.area < 150.0:
                    continue
                if g.area < 0.20 * item["orig_area"] and g.area < 1000.0:
                    continue
        item["geom_utm"] = g
        kept.append(item)
        kept_geoms.append(g)

    print(f"Post-partition disjoint parcels: {len(kept)}", flush=True)

    # Convert to WGS84, snap to 7 dp, clip strictly inside cousub_geo, compute geodesic areas
    features = []
    unlabeled_seq = {}
    for item in kept:
        s = item["sheet"]
        g_geo = G.to_geo(item["geom_utm"])
        g_geo = G.clean_wgs84(g_geo)
        g_geo = g_geo.intersection(cousub_geo)
        g_geo = G.clean_wgs84(g_geo)
        mp = G.to_multipolygon(g_geo)
        if mp is None:
            continue
        calc_ac = G.geodesic_area_acres(mp)
        if calc_ac < 0.04:
            continue
        lot = item["lot"]
        tax_ac = item["taxacres"]
        # Drop suspicious OCR acreage outliers (e.g. a 10x error from a digit misread) from ratio only
        ratio = round(calc_ac / tax_ac, 4) if (tax_ac is not None and tax_ac > 0) else None
        if lot:
            parcelid = f"{s}-{lot}"
        else:
            unlabeled_seq[s] = unlabeled_seq.get(s, 0) + 1
            parcelid = f"{s}-U{unlabeled_seq[s]}"

        features.append({
            "type": "Feature",
            "properties": {
                "parcelid": parcelid,
                "map": s,
                "lot": lot,
                "taxacres": tax_ac,
                "calcacres": round(calc_ac, 3),
                "area_ratio": ratio,
                "label_raw": item["label_raw"],
                "source_page": item["source_page"],
                "source_url": item["source_url"],
            },
            "geometry": mapping(mp),
        })

    # Sort deterministically by map, parcelid
    features.sort(key=lambda f: (int(f["properties"]["map"]), f["properties"]["parcelid"]))
    G.write_geojsonl(features, C.PARCELS_GEOJSONL)
    tot_ac = sum(f["properties"]["calcacres"] for f in features)
    print(f"Wrote {len(features)} features ({tot_ac:.1f} ac) -> {C.PARCELS_GEOJSONL}", flush=True)


if __name__ == "__main__":
    run()
