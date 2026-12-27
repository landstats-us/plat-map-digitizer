"""Stage 5: clip all 6 georeferenced 2026 Waldo sheets to their index match-line
polygons (zero cross-sheet double-count) and Waldo's TIGER cousub boundary,
remove remaining overlaps (smallest-first planar partition), attach verified
OCR labels + 2026 tax-commitment-book attributes, compute GRS80 geodesic areas,
and write output/waldo/parcels.geojsonl.
"""
from __future__ import annotations
import json
import os
import re
import numpy as np
from shapely import STRtree
from shapely.geometry import Polygon, MultiPolygon, mapping, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G
from parse_tax_roll import TAX_ROLL_JSON, canonical_map_lot, loose_lot_key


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


def _parent_lot_key(ck: str | None) -> str | None:
    """Strip non-land/building/mobile-home suffixes (-NL, -NL1, -NL2, -NL-2, -MH1)
    to link sub-accounts onto their parent land parcel."""
    if not ck:
        return None
    m = re.match(r"^(\d+-[0-9A-Za-z.]+?)(?:-NL(?:-\d+|\d+)?|-MH\d+)$", ck, re.I)
    return m.group(1) if m else None


def _build_tax_roll_index(tax_roll: dict):
    """Build exact and loose lookup tables from canonical/loose map-lot keys to
    sorted lists of commitment-book records (primary land account first), including
    -NL / -MH sub-accounts folded onto their parent land lot."""
    exact_idx: dict[str, list[dict]] = {}
    loose_idx: dict[str, list[dict]] = {}
    for rec in tax_roll["records"]:
        for ml in rec.get("map_lots", []):
            ck = ml["canonical_key"]
            lk = ml["loose_key"]
            is_nl = bool(ml.get("unit")) or bool(_parent_lot_key(ck))
            entry = {**rec, "_unit": ml.get("unit"), "_is_sub": is_nl}
            exact_idx.setdefault(ck, []).append(entry)
            loose_idx.setdefault(lk, []).append(entry)
            pck = _parent_lot_key(ck)
            if pck:
                plk = _parent_lot_key(lk) or pck
                sub_tag = re.sub(rf"^{re.escape(pck)}-", "", ck, flags=re.I)
                sub_entry = {**rec, "_unit": ml.get("unit") or sub_tag, "_is_sub": True}
                exact_idx.setdefault(pck, []).append(sub_entry)
                loose_idx.setdefault(plk, []).append(sub_entry)

    def sort_key(r):
        is_sub = 1 if r.get("_is_sub") else 0
        has_land = 0 if (r.get("land_value") or 0) > 0 else 1
        has_ac = 0 if r.get("taxacres") is not None else 1
        return (is_sub, has_land, has_ac, -(r.get("total_value") or 0), r["account"])

    for d in (exact_idx, loose_idx):
        for k in d:
            # Deduplicate accounts while keeping best sort order
            seen = set()
            deduped = []
            for item in sorted(d[k], key=sort_key):
                if item["account"] not in seen:
                    seen.add(item["account"])
                    deduped.append(item)
            d[k] = deduped
    return exact_idx, loose_idx


def _lookup_tax_roll(map_s: str, lot: str | None, exact_idx: dict, loose_idx: dict):
    """Match (map, lot) against exact then loose normalized keys. Returns (match_kind, records)."""
    if not lot:
        return "unmatched", []
    ck = canonical_map_lot(map_s, lot)
    if ck and ck in exact_idx:
        return "exact", exact_idx[ck]
    lk = loose_lot_key(map_s, lot)
    if lk and lk in loose_idx:
        return "loose", loose_idx[lk]
    return "unmatched", []


def run():
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    priors = json.load(open(os.path.join(C.WORK_DIR, "index_priors.json")))
    tax_roll = json.load(open(TAX_ROLL_JSON))
    exact_idx, loose_idx = _build_tax_roll_index(tax_roll)
    cousub_utm = G.load_cousub_utm()
    cousub_geo = G.load_cousub_geo()

    # Load all georeferenced parcels, clipped to (sheet_prior_poly buffered 45m) & cousub
    raw_items = []
    for s in C.ALL_SHEETS:
        data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        lbl_path = os.path.join(C.WORK_DIR, f"map_{s}.labels.json")
        labels = json.load(open(lbl_path)) if os.path.exists(lbl_path) else {}
        tr = georef[s]
        sheet_mask = Polygon(priors["sheets"][s]["polygon_epsg26919"]).buffer(45.0).intersection(cousub_utm)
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
            if g_clip.area < 0.20 * g.area and g_clip.area < 1000.0:
                continue
            lbl = labels.get(str(p["id"]), {})
            lot = lbl.get("lot")
            map_ac = lbl.get("acres")
            # Drop clear utility/noise unlabeled slivers (< 0.12 ac)
            if not lot and map_ac is None and g_clip.area < 485.0:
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

    print(f"Pre-partition parcels (clipped to sheet+town): {len(raw_items)}", flush=True)

    # First-wins planar partition (smallest-first, labeled-first so nested lots/cemeteries
    # aren't swallowed by a larger neighbor; guarantees ZERO overlaps!).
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
                if g is None or g.area < 150.0:
                    continue
                if g.area < 0.20 * item["orig_area"] and g.area < 1000.0:
                    continue
        item["geom_utm"] = g
        kept.append(item)
        kept_geoms.append(g)

    print(f"Post-partition disjoint polygons: {len(kept)}", flush=True)

    # Dissolve multi-polygon lots that share the same (map, lot) into one MultiPolygon
    # per parcel so every parcel matches the 2026 tax roll 1:1 with no duplicate accounts.
    dissolved = []
    by_lot: dict[tuple[str, str], list[dict]] = {}
    for item in kept:
        if item["lot"]:
            by_lot.setdefault((item["sheet"], item["lot"]), []).append(item)
        else:
            dissolved.append(item)
    for (s, lot), group in by_lot.items():
        if len(group) == 1:
            dissolved.append(group[0])
        else:
            u = _clean_utm_poly(unary_union([x["geom_utm"] for x in group]))
            if u is None:
                continue
            # Pick representative metadata (prefer largest polygon with non-null map_acres)
            rep = max(group, key=lambda x: (1 if x["map_acres"] is not None else 0, x["geom_utm"].area))
            raws = " | ".join(dict.fromkeys(x["label_raw"] for x in group if x["label_raw"]))
            dissolved.append({
                **rep,
                "geom_utm": u,
                "orig_area": u.area,
                "label_raw": raws,
                "label_verified": any(x["label_verified"] for x in group),
            })

    print(f"Post-dissolve unique parcels: {len(dissolved)}", flush=True)

    # Convert to WGS84, snap to 7 dp, clip strictly inside cousub_geo, attach tax roll
    features = []
    unlabeled_seq = {}
    matched_accounts = set()
    for item in dissolved:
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
        map_ac = item["map_acres"]

        match_kind, recs = _lookup_tax_roll(s, lot, exact_idx, loose_idx)
        primary = recs[0] if recs else None
        secondary = []
        for r in recs[1:]:
            secondary.append({
                "account": r["account"],
                "owner": r["owner"],
                "map_lot_raw": r["map_lot_raw"],
                "unit": r.get("_unit"),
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

        # Authoritative taxacres: 2026 commitment book when matched (non-multi-lot,
        # or always store book_acres separately too), else map OCR acreage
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
            "is_multi_lot": bool(primary["is_multi_lot"]) if primary else False,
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
        features.append({
            "type": "Feature",
            "properties": props,
            "geometry": mapping(mp),
        })

    # Sort deterministically by map, parcelid
    features.sort(key=lambda f: (int(f["properties"]["map"]), f["properties"]["parcelid"]))
    G.write_geojsonl(features, C.PARCELS_GEOJSONL)
    tot_ac = sum(f["properties"]["calcacres"] for f in features)
    n_linked = sum(1 for f in features if f["properties"]["tax_account"] is not None)
    print(
        f"Wrote {len(features)} features ({tot_ac:.1f} ac) -> {C.PARCELS_GEOJSONL} | "
        f"tax-roll linked: {n_linked} parcels, {len(matched_accounts)}/{tax_roll['n_accounts']} accounts",
        flush=True,
    )


if __name__ == "__main__":
    run()
