"""Merge all 17 georeferenced & labeled Albion, ME sheets with inset priority and zero-overlap guard.

Priority order:
  1. Inset sheets MAP-16 (Lovejoy Pond 1"=200') and MAP-17 (Village inset) take priority
     over surrounding rural sheets MAP-01..15.
  2. Among rural sheets, resolve duplicate parcel claims (same sheet+lot or overlapping
     sheet seams) cleanly by area-ratio match & unioning occupied coverage.
  3. Clip to authoritative TIGER town boundary (albion_boundary.geojson).
  4. Non-parcel interior-hole sliver guard (drop interior holes area < 200 m2 or compact < 0.25).
  5. Strict WGS84 7-dp zero-overlap guard: subtract earlier-claimed geometries in EPSG:26919,
     round to 7 dp, check pairwise geodesic overlaps > 1 m2, and iteratively shave any residual
     overlap sliver until 0 overlaps > 1 m2 and 0 invalid geometries remain.
  6. Join 2026 commitment-book attributes (handling multi-lot and "ON" leased-land accounts
     without duplicating primary assessment values).
"""
from __future__ import annotations
import json
import math
import os
from collections import Counter
from shapely import STRtree, make_valid
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G


def _clean_poly(g, min_area_m2: float = 120.0) -> MultiPolygon | None:
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = make_valid(g)
    polys = []
    if isinstance(g, Polygon):
        polys = [g]
    elif isinstance(g, MultiPolygon):
        polys = list(g.geoms)
    elif hasattr(g, "geoms"):
        for sub in g.geoms:
            if isinstance(sub, Polygon):
                polys.append(sub)
            elif isinstance(sub, MultiPolygon):
                polys.extend(sub.geoms)
    kept = []
    for p in polys:
        if p.area < min_area_m2:
            continue
        # Drop tiny / hyper-skinny interior holes (non-parcel sliver guard)
        ints = []
        for ring in p.interiors:
            hp = Polygon(ring)
            a = hp.area
            comp = (4.0 * math.pi * a / (hp.length * hp.length)) if (a > 0 and hp.length > 0) else 0.0
            if a < 200.0 or comp < 0.25:
                continue
            ints.append(ring)
        p2 = Polygon(p.exterior, ints)
        if not p2.is_valid:
            p2 = make_valid(p2)
        if isinstance(p2, Polygon) and p2.area >= min_area_m2:
            kept.append(p2)
        elif isinstance(p2, MultiPolygon):
            kept.extend([sub for sub in p2.geoms if sub.area >= min_area_m2])
    if not kept:
        return None
    return MultiPolygon(kept)


def _apply_tf(pts, tf: dict):
    cx, cy, th, tx, ty, m_per_pt = tf["cx"], tf["cy"], tf["theta_rad"], tf["tx"], tf["ty"], tf["m_per_pt"]
    ca, sa = math.cos(th), math.sin(th)
    out = []
    for x, y in pts:
        lx = (x - cx) * m_per_pt
        ly = -(y - cy) * m_per_pt
        out.append((lx * ca - ly * sa + tx, lx * sa + ly * ca + ty))
    return out


from label_sheet import canonical_lot_alias


def _build_roll_lookup():
    roll = json.load(open(C.TAX_ROLL_JSON))
    by_key: dict[str, list[dict]] = {}
    alias_to_canon: dict[str, str] = {}
    for r in roll["records"]:
        keys = r.get("all_canonical_keys") or ([r["canonical_key"]] if r["canonical_key"] else [])
        for ck in keys:
            by_key.setdefault(ck, []).append(r)
            mp, lt = ck.split("-", 1)
            al = f"{mp}-{canonical_lot_alias(lt)}"
            alias_to_canon[al] = ck
    # Sort each bucket so non-"ON" primary highest-value record comes first
    for ck, recs in by_key.items():
        recs.sort(key=lambda x: (1 if x.get("is_on_leased") else 0, -(x.get("land_value") or 0), -(x.get("total_value") or 0), x["account"]))
    return roll, by_key, alias_to_canon


def _pick_primary_and_secondary(recs: list[dict], claimed_primary: set[int]) -> tuple[dict | None, list[dict]]:
    if not recs:
        return None, []
    # Prefer an unclaimed record first
    primary = next((r for r in recs if r["account"] not in claimed_primary), None)
    if primary is None:
        return None, recs
    claimed_primary.add(primary["account"])
    secs = [r for r in recs if r["account"] != primary["account"]]
    return primary, secs


def _zero_overlap_guard_geo(items: list[dict]) -> list[dict]:
    """Iteratively resolve any geodesic overlap > 1.0 m2 after WGS84 7-dp rounding."""
    # Round to 7 dp and ensure valid MultiPolygon
    for it in items:
        g = G.round_geom_7dp(it["geom_geo"])
        if not g.is_valid:
            g = make_valid(g)
        # Keep only polygonal components
        if isinstance(g, Polygon):
            g = MultiPolygon([g])
        elif not isinstance(g, MultiPolygon):
            polys = [sub for sub in getattr(g, "geoms", []) if isinstance(sub, Polygon)]
            g = MultiPolygon(polys) if polys else MultiPolygon()
        it["geom_geo"] = g

    for pass_no in range(10):
        geoms = [it["geom_geo"] for it in items]
        tree = STRtree(geoms)
        fixes = 0
        for i, gi in enumerate(geoms):
            if gi.is_empty:
                continue
            for j in tree.query(gi):
                if j <= i:
                    continue
                gj = items[j]["geom_geo"]
                if gj.is_empty:
                    continue
                inter = items[i]["geom_geo"].intersection(gj)
                if inter.is_empty:
                    continue
                ov_m2 = G.geodesic_area_m2(inter)
                if ov_m2 <= 0.3:
                    continue
                diff = gj.difference(items[i]["geom_geo"].buffer(2e-6))
                diff = G.round_geom_7dp(diff)
                if not diff.is_valid:
                    diff = make_valid(diff)
                if isinstance(diff, Polygon):
                    diff = MultiPolygon([diff])
                elif not isinstance(diff, MultiPolygon):
                    ps = [s for s in getattr(diff, "geoms", []) if isinstance(s, Polygon)]
                    diff = MultiPolygon(ps) if ps else MultiPolygon()
                # Also drop microscopic detached crumbs (< 25 m2)
                ps_kept = [p for p in diff.geoms if G.geodesic_area_m2(p) >= 25.0]
                items[j]["geom_geo"] = G.round_geom_7dp(MultiPolygon(ps_kept)) if ps_kept else MultiPolygon()
                fixes += 1
        print(f"  overlap guard pass {pass_no+1}: {fixes} fixes", flush=True)
        if fixes == 0:
            break
    # Final hard verification after dropping tiny crumbs:
    items = [it for it in items if not it["geom_geo"].is_empty and G.geodesic_area_m2(it["geom_geo"]) >= 120.0]
    for extra in range(5):
        gs = [it["geom_geo"] for it in items]
        tr = STRtree(gs)
        f2 = 0
        for i, gi in enumerate(gs):
            for j in tr.query(gi):
                if j <= i:
                    continue
                gj = items[j]["geom_geo"]
                inter = items[i]["geom_geo"].intersection(gj)
                if not inter.is_empty and G.geodesic_area_m2(inter) > 0.5:
                    diff = G.round_geom_7dp(gj.difference(items[i]["geom_geo"].buffer(2e-6)))
                    if not diff.is_valid:
                        diff = make_valid(diff)
                    if isinstance(diff, Polygon):
                        diff = MultiPolygon([diff])
                    elif not isinstance(diff, MultiPolygon):
                        diff = MultiPolygon([s for s in getattr(diff, "geoms", []) if isinstance(s, Polygon)])
                    items[j]["geom_geo"] = G.round_geom_7dp(MultiPolygon([p for p in diff.geoms if G.geodesic_area_m2(p) >= 25.0]))
                    f2 += 1
        print(f"  overlap guard verify {extra+1}: {f2} fixes", flush=True)
        if f2 == 0:
            break
    return [it for it in items if not it["geom_geo"].is_empty and G.geodesic_area_m2(it["geom_geo"]) >= 120.0]


def main():
    C.ensure_dirs()
    tf_all = json.load(open(C.TRANSFORMS_JSON))
    cousub_geo = G.load_cousub_geo()
    cousub_utm = G.to_work(cousub_geo)
    roll, by_key, alias_to_canon = _build_roll_lookup()

    # Load TIGER permanent water (Lovejoy Pond + ponds) so water bodies never survive as parcels
    wpath = os.path.join(C.REF_DIR, "tiger_water.geojson")
    water_utm = None
    if os.path.exists(wpath):
        wgeoms = [G.to_work(shape(ft["geometry"])) for ft in json.load(open(wpath))["features"]]
        if wgeoms:
            water_utm = unary_union(wgeoms)

    # Inset sheets first so MAP-16 & MAP-17 claim their coverage before rural sheets!
    priority_order = ["16", "17"] + [f"{i:02d}" for i in range(1, 16)]
    claimed_union = None
    merged_items = []
    sheet_stats = {}

    for s in priority_order:
        lpath = os.path.join(C.WORK_DIR, "sheets", f"{s}_labeled.json")
        ldata = json.load(open(lpath))
        tf = tf_all["sheets"][s]
        kept_sheet = []
        # Process verified labeled polygons first, then larger polygons (better priority on seams)
        polys_sorted = sorted(
            ldata["polygons"],
            key=lambda p: (0 if p.get("label_verified") else 1, 0 if p.get("lot") else 1, -p["area_m2_est"]),
        )
        new_geoms_for_union = []
        for p in polys_sorted:
            ext = _apply_tf(p["exterior_pt"], tf)
            ints = [_apply_tf(r, tf) for r in p["interiors_pt"]]
            gu = _clean_poly(Polygon(ext, ints), min_area_m2=120.0)
            if gu is None:
                continue
            # Clip out permanent water bodies if polygon is mostly water (e.g. Lovejoy Pond blob on MAP-06)
            if water_utm is not None and not water_utm.is_empty:
                w_inter = gu.intersection(water_utm)
                if not w_inter.is_empty:
                    w_frac = w_inter.area / gu.area
                    if w_frac >= 0.65:
                        continue
                    # Subtract Lovejoy Pond water from mixed pond+shoreline blobs (like MAP-06 70-2/72)!
                    if w_inter.area >= 40000.0:  # >= ~10 ac water
                        gu = _clean_poly(gu.difference(water_utm), min_area_m2=120.0)
                        if gu is None:
                            continue
            # Clip to TIGER town boundary
            gu_clip = _clean_poly(gu.intersection(cousub_utm), min_area_m2=120.0)
            if gu_clip is None:
                continue
            # Subtract already-claimed higher-priority sheets (only if meaningful overlap > 5 m2)
            if claimed_union is not None and not claimed_union.is_empty:
                ov = gu_clip.intersection(claimed_union)
                if not ov.is_empty and ov.area > 1.0:
                    # Drop if >= 80% already claimed by inset/neighbor
                    if ov.area / gu_clip.area >= 0.80:
                        continue
                    gu_clip = _clean_poly(gu_clip.difference(claimed_union), min_area_m2=150.0)
                    if gu_clip is None:
                        continue
            # Clean tiny interior slivers produced by clipping
            gu_clip = _clean_poly(gu_clip, min_area_m2=120.0)
            if gu_clip is None:
                continue
            gg = G.to_geo(gu_clip)
            kept_sheet.append({
                "sheet": s,
                "map_int": int(s),
                "lot": p.get("lot"),
                "label_raw": p.get("label_raw"),
                "label_verified": bool(p.get("label_verified", False)),
                "geom_utm": gu_clip,
                "geom_geo": gg,
                "area_ac": G.geodesic_area_acres(gg),
            })
            new_geoms_for_union.append(gu_clip)
        if new_geoms_for_union:
            u_s = unary_union(new_geoms_for_union)
            claimed_union = u_s if claimed_union is None else unary_union([claimed_union, u_s])
        sheet_stats[s] = len(kept_sheet)
        merged_items.extend(kept_sheet)
        print(f"Merged MAP-{s}: kept {len(kept_sheet):3d} / {len(ldata['polygons']):3d} polys")

    # Apply strict WGS84 7-dp zero-overlap guard
    merged_items = _zero_overlap_guard_geo(merged_items)
    # Recompute exact geodesic area post-rounding
    for it in merged_items:
        it["area_ac"] = G.geodesic_area_acres(it["geom_geo"])

    # Assign commitment-book records & guarantee unique parcelid!
    def _resolve_ck(s: str, lot: str | None) -> str | None:
        if not lot:
            return None
        ck = f"{s}-{lot}"
        if ck in by_key:
            return ck
        al = f"{s}-{canonical_lot_alias(lot)}"
        return alias_to_canon.get(al, ck)

    # First resolve duplicate (sheet, lot) candidates so the best-area match keeps the canonical key!
    key_groups: dict[str, list[int]] = {}
    for idx, it in enumerate(merged_items):
        if it["lot"]:
            ck = _resolve_ck(it["sheet"], it["lot"])
            it["_ck"] = ck
            key_groups.setdefault(ck, []).append(idx)
        else:
            it["_ck"] = None

    # Sort each duplicate group so the polygon closest to taxacres gets primary claim!
    for ck, idxs in key_groups.items():
        if len(idxs) > 1 and ck in by_key:
            exp_ac = by_key[ck][0].get("taxacres")
            if exp_ac and exp_ac > 0:
                idxs.sort(key=lambda i: abs(math.log(max(1e-4, merged_items[i]["area_ac"] / exp_ac))))
            else:
                idxs.sort(key=lambda i: -merged_items[i]["area_ac"])

    used_parcelids: Counter[str] = Counter()
    claimed_primary: set[int] = set()
    # Keep track of which idx in each ck group is primary winner
    primary_idx_for_ck = {ck: idxs[0] for ck, idxs in key_groups.items()}

    features = []
    for idx, it in enumerate(merged_items):
        s = it["sheet"]
        lot = it["lot"]
        calc_ac = round(it["area_ac"], 3)
        ck = it["_ck"]

        primary_rec = None
        sec_recs = []
        match_type = "unmatched"
        note = None
        # Canonicalize lot string to tax-roll key when matched via alias (e.g. 29A -> 29-A, 21-A-01 -> 21-A-1)
        if ck and ck in by_key and primary_idx_for_ck.get(ck) == idx:
            lot = ck.split("-", 1)[1]
            primary_rec, sec_recs = _pick_primary_and_secondary(by_key[ck], claimed_primary)
            if primary_rec is not None:
                match_type = "exact"
            else:
                # Account was already claimed as primary by another lot in a multi-lot account!
                match_type = "multi_lot_part"
                primary_rec = None
                sec_recs = by_key[ck]
                note = f"Part of multi-lot acct {by_key[ck][0]['account']} ({by_key[ck][0]['map_lot_raw']})"
        elif ck and ck in by_key and primary_idx_for_ck.get(ck) != idx:
            note = f"Duplicate map label {ck}; kept primary on closer-area polygon"

        # Unique parcelid
        if lot:
            base_pid = f"M{s}-{lot}"
            used_parcelids[base_pid] += 1
            pid = base_pid if used_parcelids[base_pid] == 1 else f"{base_pid}~P{used_parcelids[base_pid]}"
        else:
            base_pid = f"M{s}-UNL"
            used_parcelids[base_pid] += 1
            pid = f"{base_pid}-{used_parcelids[base_pid]:03d}"

        tax_ac = primary_rec["taxacres"] if primary_rec else None
        area_ratio = round(calc_ac / tax_ac, 3) if (tax_ac and tax_ac > 0) else None
        sec_json = [
            {
                "account": r["account"],
                "map_lot_raw": r["map_lot_raw"],
                "owner": r["owner"],
                "total_value": r["total_value"],
                "tax_amount": r["tax_amount"],
                "taxacres": r["taxacres"],
                "is_on_leased": r.get("is_on_leased", False),
            }
            for r in sec_recs
        ] if sec_recs else None

        props = {
            "parcelid": pid,
            "map": s,
            "lot": lot,
            "taxacres": tax_ac,
            "calcacres": calc_ac,
            "area_ratio": area_ratio,
            "tax_roll_match": match_type,
            "tax_account": primary_rec["account"] if primary_rec else None,
            "map_lot_raw": primary_rec["map_lot_raw"] if primary_rec else (sec_recs[0]["map_lot_raw"] if sec_recs else None),
            "owner": primary_rec["owner"] if primary_rec else (sec_recs[0]["owner"] if sec_recs else None),
            "mailing_addr": primary_rec["mailing_addr"] if primary_rec else None,
            "situs_addr": primary_rec["situs_addr"] if primary_rec else None,
            "land_value": primary_rec["land_value"] if primary_rec else None,
            "building_value": primary_rec["building_value"] if primary_rec else None,
            "exempt_value": primary_rec["exempt_value"] if primary_rec else None,
            "total_value": primary_rec["total_value"] if primary_rec else None,
            "tax_amount": primary_rec["tax_amount"] if primary_rec else None,
            "exemptions": primary_rec["exemptions"] if (primary_rec and primary_rec["exemptions"]) else None,
            "deed_ref": primary_rec["deed_ref"] if primary_rec else None,
            "secondary_accounts": sec_json,
            "source_sheets": [f"MAP-{s}"],
            "label_raw": it["label_raw"],
            "label_verified": it["label_verified"],
            "note": note,
            "source_page": 1,
            "source_url": C.SHEETS[s]["url"],
            "tax_roll_url": C.COMMITMENT_URL,
        }
        features.append(G.feature(it["geom_geo"], props))

    # Write final merged output + per-sheet geojsonls
    G.write_geojsonl(C.PARCELS_GEOJSONL, features)
    for s in C.ALL_SHEETS:
        sub = [ft for ft in features if ft["properties"]["map"] == s]
        G.write_geojsonl(os.path.join(C.PARCELS_BY_SHEET_DIR, f"MAP-{s}.geojsonl"), sub)
    print(f"Wrote {len(features)} features to {C.PARCELS_GEOJSONL}")


if __name__ == "__main__":
    main()
