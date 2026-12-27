"""Merge verified per-sheet Lowell, ME parcel polygons, enforce zero overlaps & sliver guard, and join 2026 tax roll.

Priority order for overlap trimming:
  Detail sheets (higher precision) beat overview sheets:
    14 > 12 > 13 > 7 > 8 > 9 > 10 > 11 > 5 > 6 > 4 > 3 > 2 > 1
  Within the same sheet, smaller parcels win over larger background parcels.
Multi-part parcels sharing the same parcelid (e.g. road-split or cross-sheet partials) are
dissolved into a single MultiPolygon so tax assessments are never double-counted.
"""
from __future__ import annotations
import json
import os
from collections import defaultdict
import numpy as np
from shapely.geometry import Polygon, MultiPolygon, mapping
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
import geo_utils as G
from parse_tax_roll import normalize_lot_id

SHEET_PRIORITY = {
    "14": 140,
    "12": 130,
    "13": 120,
    "07": 110,
    "08": 100,
    "09": 95,
    "10": 90,
    "11": 85,
    "05": 80,
    "06": 75,
    "04": 70,
    "03": 60,
    "02": 50,
    "01": 10,
}

SMALL_HOLE_GUARD_M2 = 120.0   # fill interior pinholes < 120 m^2 that don't enclose another parcel
MIN_PARCEL_M2 = 20.0          # drop microscopic leftover edge slivers < 20 m^2


def px_ring_to_utm(ring: list, tf: dict) -> list[tuple[float, float]]:
    arr = np.asarray(ring, dtype=float)
    pts = G.apply_affine_2d(arr, tf["coef_x"], tf["coef_y"])
    return [(float(p[0]), float(p[1])) for p in pts]


def remove_spurious_holes(geom, other_geoms_idx: list[int], all_geoms: list, tree: STRtree):
    """Fill tiny interior rings (< SMALL_HOLE_GUARD_M2) unless they enclose a real parcel."""
    g = G.clean_polygonal(geom)
    if g is None:
        return None
    polys = [g] if isinstance(g, Polygon) else list(g.geoms)
    fixed = []
    for p in polys:
        if not p.interiors:
            fixed.append(p)
            continue
        keep_holes = []
        for ring in p.interiors:
            hp = Polygon(ring)
            ha = hp.area
            if ha >= SMALL_HOLE_GUARD_M2:
                keep_holes.append(ring)
                continue
            # Check whether another real parcel sits inside this small hole
            has_child = False
            for j in tree.query(hp):
                j = int(j)
                if j in other_geoms_idx:
                    continue
                if hp.intersection(all_geoms[j]).area > 0.5 * max(1.0, ha):
                    has_child = True
                    break
            if has_child:
                keep_holes.append(ring)
        fixed.append(Polygon(p.exterior, keep_holes))
    return G.clean_polygonal(unary_union(fixed))


def load_sheet_fixed(sheet: str, tfs: dict) -> list[dict]:
    """Load data/lowell/work/<sheet>.fixed.json (list of {lot, rings, tf_key?, note?, is_partial?})."""
    path = os.path.join(C.WORK_DIR, f"{sheet}.fixed.json")
    if not os.path.exists(path):
        print(f"  [warn] missing {path}")
        return []
    data = json.load(open(path))
    items = []
    for rec in data.get("parcels", []):
        lot_raw = rec.get("lot")
        if lot_raw is None:
            continue
        lot_norm = normalize_lot_id(str(lot_raw))
        map_num = str(rec.get("map_override") or int(sheet))
        parcelid = f"{map_num}-{lot_norm}"
        tf_key = rec.get("tf_key", sheet)
        tf = tfs[tf_key]
        rings = rec["rings"]
        ext = px_ring_to_utm(rings[0], tf)
        holes = [px_ring_to_utm(h, tf) for h in rings[1:]]
        geom = G.clean_polygonal(Polygon(ext, holes))
        if geom is None or geom.area < MIN_PARCEL_M2:
            continue
        items.append({
            "sheet": sheet,
            "map_num": map_num,
            "lot": lot_norm,
            "lot_raw": str(lot_raw),
            "parcelid": parcelid,
            "is_partial": bool(rec.get("is_partial", False)),
            "map_acres": rec.get("map_acres"),
            "note": rec.get("note"),
            "geom": geom,
            "priority": SHEET_PRIORITY.get(sheet, 50),
        })
    return items


def build_roll_index(roll: dict):
    by_pid = defaultdict(list)
    also_to_pid = {}
    for rec in roll["records"]:
        ml = rec.get("map_lot")
        if not ml:
            continue
        pid = ml["parcelid"]
        by_pid[pid].append(rec)
        # Also map sub-account parent? Keep exact first; handle parent fallback cleanly
        for al in (rec.get("also_lots") or []):
            also_to_pid[al] = pid
    return by_pid, also_to_pid


def main():
    C.ensure_dirs()
    tfs = json.load(open(C.TRANSFORMS_JSON))
    roll = json.load(open(C.TAX_ROLL_JSON))
    by_pid, also_to_pid = build_roll_index(roll)

    # 1. Load all fixed sheet features
    raw_items = []
    for s in C.ALL_SHEETS:
        items = load_sheet_fixed(s, tfs)
        print(f"sheet {s}: loaded {len(items):3d} parcels")
        raw_items.extend(items)

    # 2. Group by parcelid and dissolve multi-part lots (keeping highest-priority sheet as source_sheet)
    groups = defaultdict(list)
    for it in raw_items:
        groups[it["parcelid"]].append(it)

    merged = []
    for pid, items in groups.items():
        items.sort(key=lambda x: (-x["priority"], x["geom"].area))
        top = items[0]
        g = G.clean_polygonal(unary_union([it["geom"] for it in items]))
        if g is None or g.area < MIN_PARCEL_M2:
            continue
        notes = [it["note"] for it in items if it.get("note")]
        merged.append({
            "parcelid": pid,
            "map": top["map_num"],
            "lot": top["lot"],
            "lot_raw": top["lot_raw"],
            "source_sheet": top["sheet"],
            "priority": top["priority"],
            "is_partial": any(it["is_partial"] for it in items),
            "map_acres": next((it["map_acres"] for it in items if it.get("map_acres") is not None), None),
            "note": "; ".join(dict.fromkeys(notes)) if notes else None,
            "geom": g,
        })

    # 3. Zero-overlap enforcement: higher priority first, smaller area first
    merged.sort(key=lambda x: (-x["priority"], x["geom"].area, x["parcelid"]))
    kept = []
    claimed_geoms = []
    for it in merged:
        g = it["geom"]
        if claimed_geoms:
            # Fast bbox filter via simple overlap test (n ~ 600 is instant)
            hits = [cg for cg in claimed_geoms if g.intersects(cg)]
            if hits:
                # Subtract exact claimed union
                diff = g.difference(unary_union(hits))
                g = G.clean_polygonal(diff)
                if g is None or g.area < MIN_PARCEL_M2:
                    continue
        it["geom"] = g
        kept.append(it)
        claimed_geoms.append(g)

    # 4. Interior-hole sliver guard
    geoms_all = [it["geom"] for it in kept]
    tree = STRtree(geoms_all)
    for idx, it in enumerate(kept):
        cleaned = remove_spurious_holes(it["geom"], [idx], geoms_all, tree)
        if cleaned is not None and cleaned.area >= MIN_PARCEL_M2:
            it["geom"] = cleaned

    # 4b. Post-rounding safety pass in UTM so set_precision never reintroduces > 1 m^2 sliver overlaps
    post_claimed = []
    post_kept = []
    for it in kept:
        g = it["geom"]
        g_geo = G.round_geo_geom(G.ensure_multipolygon(G.to_geo(g)), nd=7)
        if g_geo is None:
            continue
        g_u = G.clean_polygonal(G.to_work(g_geo))
        if g_u is None:
            continue
        if post_claimed:
            hits = [cg for cg in post_claimed if g_u.intersects(cg) and g_u.intersection(cg).area > 0.25]
            if hits:
                g_u = G.clean_polygonal(g_u.difference(unary_union([cg.buffer(0.05) for cg in hits])))
                if g_u is None or g_u.area < MIN_PARCEL_M2:
                    continue
        it["geom"] = g_u
        post_claimed.append(g_u)
        post_kept.append(it)
    kept = post_kept

    # 5. Reconcile against 2026 tax commitment book (exact match, no double-counting)
    used_accts = set()
    features = []
    by_sheet = defaultdict(list)

    for it in sorted(kept, key=lambda x: (int(x["map"]), x["lot"])):
        pid = it["parcelid"]
        g_geo = G.round_geo_geom(G.ensure_multipolygon(G.to_geo(it["geom"])), nd=7)
        if g_geo is None:
            continue
        calc_ac = round(G.geodesic_acres(g_geo), 3)

        accts = list(by_pid.get(pid, []))
        match_type = "unmatched"
        note = it["note"]
        if accts:
            match_type = "exact"
        elif pid in also_to_pid:
            note = (note + "; " if note else "") + f"combined with {also_to_pid[pid]}"
            match_type = "combined_ref"

        # Assign primary account + secondary_accounts (ensure no account is used twice)
        accts = [a for a in accts if a["account"] not in used_accts]
        primary = None
        secondary = []
        if accts:
            # Prefer land/non-sub account with highest total value as primary
            accts.sort(key=lambda r: (bool(r["map_lot"]["is_sub_acct"]), -(r["taxacres"] or 0.0), -r["total_value"]))
            primary = accts[0]
            used_accts.add(primary["account"])
            for srec in accts[1:]:
                used_accts.add(srec["account"])
                secondary.append({
                    "tax_account": srec["account"],
                    "map_lot_raw": srec["map_lot_raw"],
                    "owner": srec["owner"],
                    "taxacres": srec["taxacres"],
                    "land_value": srec["land_value"],
                    "building_value": srec["building_value"],
                    "exempt_value": srec["exempt_value"],
                    "total_value": srec["total_value"],
                    "tax_amount": srec["tax_amount"],
                    "situs_addr": srec["situs_addr"],
                })

        tax_ac = primary["taxacres"] if primary else None
        area_ratio = round(calc_ac / tax_ac, 3) if (tax_ac and tax_ac > 0) else None
        props = {
            "parcelid": pid,
            "map": it["map"],
            "lot": it["lot"],
            "lot_raw": it["lot_raw"],
            "is_partial": it["is_partial"],
            "calcacres": calc_ac,
            "map_acres": it["map_acres"],
            "taxacres": tax_ac,
            "area_ratio": area_ratio,
            "tax_roll_match": match_type if primary else ("combined_ref" if match_type == "combined_ref" else "unmatched"),
            "tax_account": primary["account"] if primary else None,
            "map_lot_raw": primary["map_lot_raw"] if primary else None,
            "taxyear": C.TAX_YEAR if primary else None,
            "owner": primary["owner"] if primary else None,
            "mailing_addr": primary["mailing_addr"] if primary else None,
            "owner_city": primary["owner_city"] if primary else None,
            "owner_state": primary["owner_state"] if primary else None,
            "owner_zip": primary["owner_zip"] if primary else None,
            "situs_addr": primary["situs_addr"] if primary else None,
            "land_value": primary["land_value"] if primary else None,
            "building_value": primary["building_value"] if primary else None,
            "exempt_value": primary["exempt_value"] if primary else None,
            "total_value": primary["total_value"] if primary else None,
            "tax_amount": primary["tax_amount"] if primary else None,
            "exemptions": primary["exemptions"] if primary else None,
            "deed_ref": primary["deed_ref"] if primary else None,
            "sale_date": primary["sale_date"] if primary else None,
            "secondary_accounts": secondary or None,
            "source_sheet": it["source_sheet"],
            "source_url": C.MAP_URLS.get(it["source_sheet"], C.MAPS_URL),
            "tax_roll_url": C.COMMITMENT_URL,
            "note": note,
        }
        ft = {"type": "Feature", "properties": props, "geometry": mapping(g_geo)}
        features.append(ft)
        by_sheet[it["source_sheet"]].append(ft)

    G.write_geojsonl(C.PARCELS_GEOJSONL, features)
    for s, sfts in sorted(by_sheet.items()):
        G.write_geojsonl(os.path.join(C.SHEETS_OUT_DIR, f"map_{s}.geojsonl"), sfts)

    # Reconciliation report
    unlinked = [
        {
            "account": r["account"],
            "map_lot_raw": r["map_lot_raw"],
            "parcelid": r["parcelid"],
            "owner": r["owner"],
            "taxacres": r["taxacres"],
            "total_value": r["total_value"],
            "situs_addr": r["situs_addr"],
        }
        for r in roll["records"]
        if r["account"] not in used_accts
    ]
    recon = {
        "final_features": len(features),
        "linked_features": sum(1 for f in features if f["properties"]["tax_account"] is not None),
        "linked_accounts": len(used_accts),
        "roll_total_accounts": roll["record_count"],
        "roll_ml_accounts": roll["with_map_lot"],
        "unlinked_count": len(unlinked),
        "unlinked_accounts": unlinked,
    }
    with open(C.RECON_JSON, "w") as f:
        json.dump(recon, f, indent=2)
    print(f"Wrote {len(features)} features -> {C.PARCELS_GEOJSONL}")
    print(f"Tax roll: {len(used_accts)} / {roll['with_map_lot']} map-lot accts linked ({len(unlinked)} unlinked total)")


if __name__ == "__main__":
    main()
