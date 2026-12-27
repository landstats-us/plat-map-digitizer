"""Merge, resolve priority overlays, dissolve cross-sheet P/O parcels, enforce strict
zero-overlap + interior-hole sliver guard, and link Harmony, ME 2026 Valuation Book accounts.

Priority order (highest wins in overlap regions):
  1. map_18 (village 1"=220') over map_9's "VILLAGE AREA SEE MAP 18" cutout
  2. map_10_inset (1"=220') over map_10 peninsula
  3. map_17_inset (shoreline detail) over map_17 Great Moose Lake shore
  4. All rural sheets sorted by map number

Outputs:
  * output/harmony/parcels.geojsonl
  * output/harmony/sheets/map_*.geojsonl
"""
from __future__ import annotations
import json
import os
import re
from collections import defaultdict
import shapely
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
from geo_utils import (
    clean_wgs84, geodesic_area_acres, load_cousub_utm,
    to_geo, to_multipolygon, write_geojsonl,
)


def _strip_small_holes(geom, max_hole_m2: float = 50.0):
    """Fill tiny interior polygon slivers (< 50 m^2) without swallowing real lakes/roads."""
    if geom is None or geom.is_empty:
        return geom
    if isinstance(geom, Polygon):
        keep = [r for r in geom.interiors if Polygon(r).area >= max_hole_m2]
        return Polygon(geom.exterior, keep)
    if isinstance(geom, MultiPolygon):
        return MultiPolygon([_strip_small_holes(p, max_hole_m2) for p in geom.geoms])
    return geom


def _norm_lot(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip().upper()
    if s in ("NONE", "P/O", "UNLABELED", ""):
        return None
    # Remove leading "LOT" / spaces
    s = re.sub(r"\s+", "", s)
    parts = s.split("-")
    out = []
    for p in parts:
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        if m:
            out.append(f"{int(m.group(1))}{m.group(2)}")
        else:
            out.append(p)
    return "-".join(out)


def _load_roll():
    roll = json.load(open(C.TAX_ROLL_JSON))
    by_key: dict[str, dict] = {}
    sub_accts: dict[str, list[dict]] = defaultdict(list)
    for r in roll["records"]:
        if r.get("is_personal_only"):
            continue
        by_key[r["canonical_key"]] = r
        # Sub-accounts ending in -97/-98/-99 (mobile homes / leased buildings / solar / towers)
        # attach to parent lot if parent lot exists!
        parts = r["lot"].split("-")
        if len(parts) >= 2 and parts[-1] in ("97", "98", "99"):
            parent_key = f"{r['map']}-{'-'.join(parts[:-1])}"
            sub_accts[parent_key].append(r)
    return roll, by_key, sub_accts


def main():
    C.ensure_dirs()
    roll, by_key, sub_accts = _load_roll()
    b_utm = load_cousub_utm()
    overrides = json.load(open(C.LABEL_OVERRIDES_JSON)) if os.path.exists(C.LABEL_OVERRIDES_JSON) else {}
    drops = overrides.get("drop", {})       # {sheet_id: [poly_id, ...]}
    relbls = overrides.get("labels", {})    # {sheet_id: {str(poly_id): "lot" or "map:lot"}}
    # Priority order: insets & village first, then rural sheets
    priority = [
        "18", "10_inset", "17_inset",
        "1", "2", "3", "4", "5", "6", "8", "9", "10", "11", "12", "13", "14", "16", "17",
    ]

    raw_items = []
    for sid in priority:
        vec_path = os.path.join(C.VEC_DIR, f"map_{sid}.json")
        if not os.path.exists(vec_path):
            continue
        vec = json.load(open(vec_path))
        ocr_path = os.path.join(C.OCR_DIR, f"map_{sid}.json")
        ocr = json.load(open(ocr_path))["results"] if os.path.exists(ocr_path) else {}
        drop_set = set(int(x) for x in drops.get(sid, []))
        lbl_ovr = relbls.get(sid, {})
        for poly in vec["polygons"]:
            pid_i = int(poly["poly_id"])
            if pid_i in drop_set:
                continue
            ov = lbl_ovr.get(str(pid_i))
            if ov is not None:
                if ":" in ov:
                    mp, lot = ov.split(":", 1)
                else:
                    mp, lot = poly["map"], ov
                lbl_raw = ov
                verified = True
            else:
                ores = ocr.get(str(pid_i), {})
                mp = poly["map"]
                lot = ores.get("label")
                lbl_raw = ores.get("raw")
                verified = bool(ores.get("on_roll"))
            lot = _norm_lot(lot)
            if lot is not None and re.match(r"^\d+-\d+$", lot) and ov is None:
                # Could be sublot "22-2" on same map — keep as is
                pass
            g = Polygon(poly["utm_ring"], poly.get("utm_holes") or [])
            if not g.is_valid:
                g = g.buffer(0)
            # Fill digit-counter holes (< 1.0 ac) BEFORE carving higher-priority/neighbor overlaps!
            g = _strip_small_holes(g, 4047.0)
            g = g.intersection(b_utm)
            g = to_multipolygon(g)
            if g is None or g.area < 20.0:
                continue
            raw_items.append({
                "sheet_id": sid,
                "poly_id": pid_i,
                "map": str(mp),
                "lot": lot,
                "label_raw": lbl_raw,
                "label_verified": verified,
                "geom": g,
            })

    # Sequential difference: higher-priority features carve out lower-priority overlaps
    claimed = None
    claimed_list = []
    kept = []
    for item in raw_items:
        g = item["geom"]
        if claimed is not None:
            # Fast check via STRtree? Using incremental list of polygons
            pass
        kept.append(item)

    # Use STRtree over already-accepted geometries for fast zero-overlap carving
    accepted = []
    acc_geoms = []
    for item in raw_items:
        g = item["geom"]
        if acc_geoms:
            tree = STRtree(acc_geoms)
            hits = tree.query(g)
            for j in hits:
                if g.intersects(acc_geoms[j]):
                    g = g.difference(acc_geoms[j])
                    if g.is_empty:
                        break
        g = to_multipolygon(g)
        if g is None or g.area < 25.0:
            continue
        g = _strip_small_holes(g, 4047.0)
        g = to_multipolygon(g)
        if g is None or g.area < 25.0:
            continue
        item["geom"] = g
        accepted.append(item)
        acc_geoms.append(g)

    # Dissolve same canonical key (map, lot) across sheet seams (e.g. P/O continuations)
    grouped: dict[str, list[dict]] = defaultdict(list)
    unlabeled = []
    for item in accepted:
        if item["lot"]:
            key = f"{item['map']}-{item['lot']}"
            # Only dissolve if key exists in tax roll (or if identical unverified? Dissolve on-roll keys only to avoid merging misreads!)
            if key in by_key:
                grouped[key].append(item)
            else:
                unlabeled.append(item)
        else:
            unlabeled.append(item)

    merged = []
    for key, items in grouped.items():
        if len(items) == 1:
            g = items[0]["geom"]
            it = items[0]
        else:
            g = to_multipolygon(unary_union([x["geom"] for x in items]))
            it = max(items, key=lambda x: x["geom"].area)
        g = _strip_small_holes(g, 4047.0)
        g = to_multipolygon(g)
        if g is None or g.area < 25.0:
            continue
        merged.append({
            "parcelid": key,
            "map": it["map"],
            "lot": it["lot"],
            "label_raw": it["label_raw"],
            "label_verified": any(x["label_verified"] for x in items),
            "sheet_id": it["sheet_id"],
            "source_page": C.MAP_PAGE_ORDER.get(it["map"], 0),
            "geom": g,
        })

    # Add unlabeled / off-roll features with unique synthetic parcelids
    used_pids = {m["parcelid"] for m in merged}
    seq_un = 0
    for it in unlabeled:
        if it["lot"]:
            cand = f"{it['map']}-{it['lot']}"
            if cand in used_pids:
                k = 2
                while f"{cand}#{k}" in used_pids:
                    k += 1
                pid = f"{cand}#{k}"
            else:
                pid = cand
        else:
            seq_un += 1
            pid = f"{it['map']}-UNL-{seq_un}"
        used_pids.add(pid)
        merged.append({
            "parcelid": pid,
            "map": it["map"],
            "lot": it["lot"],
            "label_raw": it["label_raw"],
            "label_verified": False,
            "sheet_id": it["sheet_id"],
            "source_page": C.MAP_PAGE_ORDER.get(it["map"], 0),
            "geom": it["geom"],
        })

    # Sort deterministically by (map_int, parcelid)
    merged.sort(key=lambda m: (int(m["map"]) if m["map"].isdigit() else 999, m["parcelid"]))

    # Final strict zero-overlap + WGS84 7dp precision enforcement
    # Clip again to b_utm and remove any micro-overlaps introduced by dissolve/make_valid
    final_geoms_geo = []
    final_items = []
    acc_geo = []
    b_geo = clean_wgs84(to_geo(b_utm))
    for m in merged:
        g_src = shapely.make_valid(to_geo(m["geom"]))
        try:
            g_geo = clean_wgs84(g_src.intersection(b_geo, grid_size=1e-7))
        except Exception:
            g_geo = clean_wgs84(g_src.buffer(0).intersection(b_geo.buffer(0)))
        g_geo = to_multipolygon(g_geo)
        if g_geo is None:
            continue
        if acc_geo:
            tree = STRtree(acc_geo)
            for j in tree.query(g_geo):
                if g_geo.intersects(acc_geo[j]):
                    try:
                        g_geo = clean_wgs84(shapely.difference(g_geo, acc_geo[j], grid_size=1e-7))
                    except Exception:
                        g_geo = clean_wgs84(shapely.make_valid(g_geo).difference(shapely.make_valid(acc_geo[j])))
                    if g_geo.is_empty:
                        break
        g_geo = to_multipolygon(g_geo)
        if g_geo is None or geodesic_area_acres(g_geo) * 4046.8564224 < 15.0:
            continue
        final_geoms_geo.append(g_geo)
        acc_geo.append(g_geo)
        final_items.append((m, g_geo))

    # Build final GeoJSON features linked to 2026 Valuation Book
    features = []
    by_map_feats: dict[str, list[dict]] = defaultdict(list)
    linked_keys = set()
    for m, g_geo in final_items:
        # Final post-difference hole check: ONLY strip micro-slivers (< 50 m^2) so real enclave lots are never filled over!
        parts = []
        for poly in g_geo.geoms:
            keep_rings = [r for r in poly.interiors if geodesic_area_acres(Polygon(r)) * 4046.8564224 >= 50.0]
            parts.append(Polygon(poly.exterior, keep_rings))
        g_clean = clean_wgs84(MultiPolygon(parts))
        g_clean = to_multipolygon(g_clean)
        if g_clean is None:
            continue

        ac = round(geodesic_area_acres(g_clean), 3)
        base_key = m["parcelid"].split("#")[0]
        rec = by_key.get(base_key) if "#" not in m["parcelid"] else None
        match_kind = "exact" if rec is not None else "unmatched"
        sec = []
        if rec is not None:
            linked_keys.add(rec["canonical_key"])
            for srec in sub_accts.get(rec["canonical_key"], []):
                if srec["canonical_key"] != rec["canonical_key"]:
                    sec.append({
                        "account": srec["account"],
                        "map_lot_raw": srec["map_lot_raw"],
                        "owner": srec["owner"],
                        "land_value": srec["land_value"],
                        "building_value": srec["building_value"],
                        "total_value": srec["total_value"],
                        "tax_amount": srec["tax_amount"],
                    })
        tax_ac = rec["taxacres"] if rec else None
        area_ratio = round(ac / tax_ac, 3) if (tax_ac and tax_ac > 0) else None
        props = {
            "parcelid": m["parcelid"],
            "map": m["map"],
            "lot": m["lot"],
            "taxacres": tax_ac,
            "calcacres": ac,
            "area_ratio": area_ratio,
            "tax_roll_match": match_kind,
            "tax_account": rec["account"] if rec else None,
            "map_lot_raw": rec["map_lot_raw"] if rec else None,
            "owner": rec["owner"] if rec else None,
            "mailing_addr": rec["mailing_addr"] if rec else None,
            "situs_addr": rec["situs_addr"] if rec else None,
            "land_value": rec["land_value"] if rec else None,
            "building_value": rec["building_value"] if rec else None,
            "exempt_value": rec["exempt_value"] if rec else None,
            "total_value": rec["total_value"] if rec else None,
            "tax_amount": rec["tax_amount"] if rec else None,
            "exemptions": rec["exemptions"] if rec else None,
            "deed_ref": rec["deed_ref"] if rec else None,
            "secondary_accounts": sec if sec else None,
            "label_raw": m["label_raw"],
            "label_verified": m["label_verified"],
            "source_page": m["source_page"],
            "source_url": C.MAPS_URL,
            "tax_roll_url": C.COMMITMENT_URL,
        }
        ft = {"type": "Feature", "properties": props, "geometry": mapping(g_clean)}
        features.append(ft)
        by_map_feats[m["map"]].append(ft)

    write_geojsonl(features, C.PARCELS_GEOJSONL)
    for mp, fts in sorted(by_map_feats.items()):
        write_geojsonl(fts, os.path.join(C.OUT_SHEETS_DIR, f"map_{mp}.geojsonl"))

    n_linked = sum(1 for ft in features if ft["properties"]["tax_account"] is not None)
    print(f"Merged {len(features)} parcels ({n_linked} linked exact, {sum(ft['properties']['calcacres'] for ft in features):,.1f} ac) -> {C.PARCELS_GEOJSONL}")


if __name__ == "__main__":
    main()
