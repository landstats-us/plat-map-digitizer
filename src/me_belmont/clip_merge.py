"""Stage 5: project all 5 digitized Belmont sheets to UTM 19N using exact Esri
GeoPDF affine transforms, clip to each sheet's official Index_2026 polygon
(zero cross-sheet double-count; keeps NW corner parcels intact where Maine GIS
differs slightly from TIGER 2024), resolve any sliver overlaps (labeled-first,
smallest-first planar partition), dissolve genuine multi-part lots (Z-hook /
road-split parcels sharing a lot label) into single MultiPolygon features,
join 2026 Real Estate Tax Commitment attributes, compute GRS80 geodesic areas,
and write output/belmont/parcels.geojsonl + per-sheet GeoJSONLs.
"""
from __future__ import annotations
import json
import math
import os
import sys
import numpy as np
from shapely import STRtree
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G
from parse_tax_roll import TAX_ROLL_JSON, canonical_map_lot, loose_lot_key


def _tx_ring_px_to_utm(ring_px, tr):
    arr = np.asarray(ring_px, dtype=np.float64)[:, :2]
    hom = np.column_stack([arr, np.ones(len(arr))])
    utm = hom @ np.array(tr["px_to_utm"], dtype=np.float64)
    return utm.tolist()


def _clean_utm_poly(g):
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = g.buffer(0)
    mp = G.to_multipolygon(g)
    if mp is None:
        return None
    parts = [p for p in mp.geoms if p.area >= 80.0]  # ~0.02 ac
    return MultiPolygon(parts) if parts else None


def _build_tax_roll_index(tax_roll: dict):
    exact_idx: dict[str, list[dict]] = {}
    loose_idx: dict[str, list[dict]] = {}
    for rec in tax_roll["records"]:
        ck = rec.get("canonical_key")
        lk = rec.get("loose_key")
        if ck:
            exact_idx.setdefault(ck, []).append(rec)
        if lk:
            loose_idx.setdefault(lk, []).append(rec)

    def sort_key(r):
        is_sec = 1 if r.get("is_unit_only") else 0
        has_land = 0 if (r.get("land_value") or 0) > 0 else 1
        has_ac = 0 if r.get("taxacres") is not None else 1
        return (is_sec, has_land, has_ac, -(r.get("total_value") or 0), r["account"])

    for d in (exact_idx, loose_idx):
        for k in d:
            d[k].sort(key=sort_key)
    return exact_idx, loose_idx


def _lookup_tax_roll(map_s: str, lot: str | None, exact_idx: dict, loose_idx: dict):
    if not lot:
        return "unmatched", []
    ck = canonical_map_lot(map_s, lot)
    if ck and ck in exact_idx:
        return "exact", exact_idx[ck]
    lk = loose_lot_key(map_s, lot)
    if lk and lk in loose_idx:
        return "loose", loose_idx[lk]
    return "unmatched", []


def run(clip_to_cousub: bool = False):
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    sheet_polys = json.load(open(os.path.join(C.WORK_DIR, "sheet_polys.json")))
    tax_roll = json.load(open(TAX_ROLL_JSON))
    exact_idx, loose_idx = _build_tax_roll_index(tax_roll)
    cousub_utm = G.load_cousub_utm() if clip_to_cousub else None
    cousub_geo = G.load_cousub_geo() if clip_to_cousub else None

    raw_items = []
    for s in C.ALL_SHEETS:
        poly_path = os.path.join(C.WORK_DIR, f"map_{s}.polys.json")
        data = json.load(open(poly_path))
        lbl_path = os.path.join(C.WORK_DIR, f"map_{s}.labels.json")
        labels = json.load(open(lbl_path)) if os.path.exists(lbl_path) else {}
        tr = georef[s]
        sheet_poly = shape(sheet_polys[s]["geometry_utm"]).buffer(10.0)
        sheet_mask = sheet_poly.intersection(cousub_utm) if clip_to_cousub else sheet_poly

        for p in data["parcels"]:
            ext = _tx_ring_px_to_utm(p["rings"][0], tr)
            holes = [_tx_ring_px_to_utm(hr, tr) for hr in p["rings"][1:]]
            try:
                g = Polygon(ext, holes)
            except Exception:
                continue
            g = _clean_utm_poly(g)
            if g is None:
                continue
            g_clip = _clean_utm_poly(g.intersection(sheet_mask))
            if g_clip is None:
                continue
            if g_clip.area < 0.15 * g.area and g_clip.area < 600.0:
                continue
            lbl = labels.get(str(p["id"]), {})
            lot = lbl.get("lot")
            map_ac = lbl.get("acres")
            if not lot and map_ac is None and g_clip.area < 300.0:
                continue
            raw_items.append({
                "sheet": s,
                "src_id": p["id"],
                "geom_utm": g_clip,
                "orig_area": g_clip.area,
                "lot": lot,
                "map_acres": map_ac,
                "label_raw": lbl.get("raw", ""),
                "label_verified": bool(lbl.get("verified", False)),
                "source_page": C.SHEETS[s]["page"],
                "source_url": C.SHEETS[s]["url"],
            })

    print(f"Pre-partition polygons: {len(raw_items)}", flush=True)

    # Disjoint partition: labeled-first, smallest-first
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
            rebuilt_len = (len(kept_geoms) // 50) * 50
            for i in range(rebuilt_len, len(kept_geoms)):
                if kept_geoms[i].intersects(g):
                    hits.append(kept_geoms[i])
            if hits:
                g = _clean_utm_poly(g.difference(unary_union(hits)))
                if g is None or g.area < 80.0:
                    continue
                if g.area < 0.20 * item["orig_area"] and g.area < 600.0:
                    continue
        item["geom_utm"] = g
        kept.append(item)
        kept_geoms.append(g)

    print(f"Post-partition disjoint polygons: {len(kept)}", flush=True)

    # Dissolve genuine multi-part lots sharing the same (sheet, lot) key into 1 MultiPolygon
    grouped: dict[tuple[str, str], list[dict]] = {}
    unlabeled_items: list[dict] = []
    for item in kept:
        if item["lot"]:
            key = (item["sheet"], item["lot"])
            grouped.setdefault(key, []).append(item)
        else:
            unlabeled_items.append(item)

    merged_items: list[dict] = []
    n_dissolved = 0
    for (s, lot), items in grouped.items():
        if len(items) > 1:
            n_dissolved += 1
            geom = _clean_utm_poly(unary_union([it["geom_utm"] for it in items]))
            if geom is None:
                continue
            # Prefer a non-None map_acres from the largest piece
            items_by_area = sorted(items, key=lambda x: -x["geom_utm"].area)
            map_ac = next((it["map_acres"] for it in items_by_area if it["map_acres"] is not None), None)
            merged_items.append({
                "sheet": s,
                "lot": lot,
                "geom_utm": geom,
                "map_acres": map_ac,
                "label_raw": " | ".join(dict.fromkeys(it["label_raw"] for it in items_by_area if it["label_raw"])),
                "label_verified": any(it["label_verified"] for it in items),
                "n_parts": len(items),
                "source_page": items_by_area[0]["source_page"],
                "source_url": items_by_area[0]["source_url"],
            })
        else:
            it = items[0]
            merged_items.append({**it, "n_parts": 1})

    for it in unlabeled_items:
        merged_items.append({**it, "n_parts": 1})

    print(f"After dissolving {n_dissolved} multi-part lots: {len(merged_items)} parcel features", flush=True)

    # Remove spurious interior holes caused by closed text-digit counters ('0','6','8','9')
    # or map symbols — keeping only holes that actually contain another parcel polygon.
    all_u = [it["geom_utm"] for it in merged_items]
    u_tree = STRtree(all_u)
    holes_removed = 0
    for idx, it in enumerate(merged_items):
        g = it["geom_utm"]
        new_parts = []
        changed = False
        for p in g.geoms:
            if not p.interiors:
                new_parts.append(p)
                continue
            keep_h = []
            for h in p.interiors:
                hp = Polygon(h)
                has_parcel = any(
                    j != idx and hp.buffer(-0.5).intersects(all_u[j])
                    for j in u_tree.query(hp)
                )
                comp = (4.0 * math.pi * hp.area / (hp.length ** 2)) if hp.length > 0 else 0.0
                if has_parcel or (hp.area >= 2000.0 and comp >= 0.15):
                    keep_h.append(h)
                else:
                    holes_removed += 1
                    changed = True
            new_parts.append(Polygon(p.exterior, keep_h))
        if changed:
            it["geom_utm"] = _clean_utm_poly(MultiPolygon(new_parts)) or g
    print(f"Removed {holes_removed} non-parcel interior holes (text counters/symbols)", flush=True)

    features = []
    unlabeled_seq: dict[str, int] = {}
    matched_accounts = set()
    by_sheet: dict[str, list[dict]] = {s: [] for s in C.ALL_SHEETS}

    for item in merged_items:
        s = item["sheet"]
        g_geo = G.clean_wgs84(G.to_geo(item["geom_utm"]))
        if clip_to_cousub:
            g_geo = G.clean_wgs84(g_geo.intersection(cousub_geo))
        mp = G.to_multipolygon(g_geo)
        if mp is None:
            continue
        calc_ac = G.geodesic_area_acres(mp)
        if calc_ac < 0.025:
            continue
        lot = item["lot"]
        map_ac = item["map_acres"]

        match_kind, recs = _lookup_tax_roll(s, lot, exact_idx, loose_idx)
        primary = recs[0] if recs else None
        secondary = []
        for r in recs[1:]:
            secondary.append({
                "account": r["account"],
                "owner": r["owner"],
                "map_lot_raw": r["map_lot_raw"],
                "unit": r.get("unit"),
                "land_value": r["land_value"],
                "building_value": r["building_value"],
                "exempt_value": r["exempt_value"],
                "total_value": r["total_value"],
                "tax_amount": r["tax_amount"],
                "taxacres": r["taxacres"],
                "deed_ref": r["deed_ref"],
            })
        for r in recs:
            matched_accounts.add(r["account"])

        book_ac = primary["taxacres"] if primary else None
        tax_ac = book_ac if book_ac is not None else map_ac
        ratio = round(calc_ac / tax_ac, 4) if (tax_ac is not None and tax_ac > 0) else None

        if lot:
            parcelid = f"{s}-{lot}"
        else:
            unlabeled_seq[s] = unlabeled_seq.get(s, 0) + 1
            parcelid = f"{s}-U{unlabeled_seq[s]}"

        props = {
            "parcelid": parcelid,
            "map": s,
            "lot": lot,
            "taxacres": tax_ac,
            "map_acres": map_ac,
            "calcacres": round(calc_ac, 3),
            "area_ratio": ratio,
            "tax_roll_match": match_kind,
            "tax_account": primary["account"] if primary else None,
            "map_lot_raw": primary["map_lot_raw"] if primary else None,
            "owner": primary["owner"] if primary else None,
            "mailing_addr": primary["mailing_addr"] if primary else None,
            "situs_addr": primary["situs_addr"] if primary else None,
            "land_value": primary["land_value"] if primary else None,
            "building_value": primary["building_value"] if primary else None,
            "exempt_value": primary["exempt_value"] if primary else None,
            "total_value": primary["total_value"] if primary else None,
            "tax_amount": primary["tax_amount"] if primary else None,
            "exemptions": primary["exemptions"] if primary else None,
            "deed_ref": primary["deed_ref"] if primary else None,
            "secondary_accounts": secondary if secondary else None,
            "label_raw": item["label_raw"],
            "label_verified": item["label_verified"],
            "source_page": item["source_page"],
            "source_url": item["source_url"],
            "tax_roll_url": tax_roll["source_url"],
        }
        feat = {
            "type": "Feature",
            "properties": props,
            "geometry": mapping(mp),
        }
        features.append(feat)
        by_sheet[s].append(feat)

    features.sort(key=lambda f: (int(f["properties"]["map"]), f["properties"]["parcelid"]))
    G.write_geojsonl(features, C.PARCELS_GEOJSONL)
    for s, sfeats in by_sheet.items():
        sfeats.sort(key=lambda f: f["properties"]["parcelid"])
        G.write_geojsonl(sfeats, os.path.join(C.PARCELS_BY_SHEET_DIR, f"map_{s}.geojsonl"))

    tot_ac = sum(f["properties"]["calcacres"] for f in features)
    n_linked = sum(1 for f in features if f["properties"]["tax_account"] is not None)
    print(
        f"Wrote {len(features)} features ({tot_ac:.1f} ac) -> {C.PARCELS_GEOJSONL} | "
        f"tax-roll linked: {n_linked} parcels, {len(matched_accounts)}/{tax_roll['n_accounts']} accounts",
        flush=True,
    )


if __name__ == "__main__":
    run(clip_to_cousub="--clip-cousub" in sys.argv)
