"""Merge all 32 St. Albans, ME sheets with inset priority, interior-hole guard, and zero-overlap guard.

Priority order:
  1. All 12 1"=200' inset sheets (21..29, 30A, 30B, 30C) claim first.
  2. Rural sheets 01..20 fill the remaining area.
  3. Permanent TIGER water bodies (Big Indian Lake, Great Moose Lake, Little Indian Pond, etc.)
     are excluded / subtracted from mixed shoreline blobs.
  4. Clipped to authoritative TIGER town boundary (stalbans_boundary.geojson).
  5. Non-parcel interior-hole sliver guard (drop holes area < 200 m2 or compact < 0.25).
  6. Strict WGS84 7-dp zero-overlap guard (0 overlaps > 1 m2).
  7. Joins 2026 commitment book attributes (primary + secondary_accounts JSONB).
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
from label_sheet import canonical_lot_alias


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
    return [((x - cx) * m_per_pt * ca - (-(y - cy) * m_per_pt) * sa + tx,
             (x - cx) * m_per_pt * sa + (-(y - cy) * m_per_pt) * ca + ty) for x, y in pts]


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
    for ck, recs in by_key.items():
        recs.sort(key=lambda x: (1 if x.get("is_on_leased") else 0, -(x.get("land_value") or 0), -(x.get("total_value") or 0), x["account"]))
    return roll, by_key, alias_to_canon


def _pick_primary_and_secondary(recs: list[dict], claimed_primary: set[int]) -> tuple[dict | None, list[dict]]:
    if not recs:
        return None, []
    primary = next((r for r in recs if r["account"] not in claimed_primary), None)
    if primary is None:
        return None, recs
    claimed_primary.add(primary["account"])
    secs = [r for r in recs if r["account"] != primary["account"]]
    return primary, secs


def _zero_overlap_guard_geo(items: list[dict]) -> list[dict]:
    for it in items:
        g = G.round_geom_7dp(it["geom_geo"])
        if not g.is_valid:
            g = make_valid(g)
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
                if G.geodesic_area_m2(inter) <= 0.3:
                    continue
                diff = G.round_geom_7dp(gj.difference(items[i]["geom_geo"].buffer(2e-6)))
                if not diff.is_valid:
                    diff = make_valid(diff)
                if isinstance(diff, Polygon):
                    diff = MultiPolygon([diff])
                elif not isinstance(diff, MultiPolygon):
                    diff = MultiPolygon([s for s in getattr(diff, "geoms", []) if isinstance(s, Polygon)])
                ps_kept = [p for p in diff.geoms if G.geodesic_area_m2(p) >= 25.0]
                items[j]["geom_geo"] = G.round_geom_7dp(MultiPolygon(ps_kept)) if ps_kept else MultiPolygon()
                fixes += 1
        print(f"  overlap guard pass {pass_no+1}: {fixes} fixes", flush=True)
        if fixes == 0:
            break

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

    wpath = os.path.join(C.REF_DIR, "tiger_water.geojson")
    water_utm = None
    if os.path.exists(wpath):
        wgeoms = [G.to_work(shape(ft["geometry"])) for ft in json.load(open(wpath))["features"]]
        if wgeoms:
            water_utm = unary_union(wgeoms)

    priority_order = list(C.INSET_SHEETS) + list(C.RURAL_SHEETS)
    claimed_union = None
    merged_items = []

    for s in priority_order:
        lpath = os.path.join(C.WORK_DIR, "sheets", f"{s}_labeled.json")
        ldata = json.load(open(lpath))
        tf = tf_all["sheets"][s]
        kept_sheet = []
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
            if water_utm is not None and not water_utm.is_empty:
                w_inter = gu.intersection(water_utm)
                if not w_inter.is_empty:
                    if w_inter.area / gu.area >= 0.65:
                        continue
                    if w_inter.area >= 40000.0:
                        gu = _clean_poly(gu.difference(water_utm), min_area_m2=120.0)
                        if gu is None:
                            continue
            gu_clip = _clean_poly(gu.intersection(cousub_utm), min_area_m2=120.0)
            if gu_clip is None:
                continue
            if claimed_union is not None and not claimed_union.is_empty:
                ov = gu_clip.intersection(claimed_union)
                if not ov.is_empty and ov.area > 1.0:
                    if ov.area / gu_clip.area >= 0.80:
                        continue
                    gu_clip = _clean_poly(gu_clip.difference(claimed_union), min_area_m2=150.0)
                    if gu_clip is None:
                        continue
            gu_clip = _clean_poly(gu_clip, min_area_m2=120.0)
            if gu_clip is None:
                continue
            gg = G.to_geo(gu_clip)
            kept_sheet.append({
                "sheet": s,
                "lot": p.get("lot"),
                "label_raw": p.get("label_raw"),
                "label_verified": bool(p.get("label_verified", False)),
                "geom_geo": gg,
                "area_ac": G.geodesic_area_acres(gg),
            })
            new_geoms_for_union.append(gu_clip)
        if new_geoms_for_union:
            u_s = unary_union(new_geoms_for_union)
            claimed_union = u_s if claimed_union is None else unary_union([claimed_union, u_s])
        merged_items.extend(kept_sheet)
        print(f"Merged MAP-{s:3s}: kept {len(kept_sheet):3d} / {len(ldata['polygons']):3d} polys", flush=True)

    merged_items = _zero_overlap_guard_geo(merged_items)
    for it in merged_items:
        it["area_ac"] = G.geodesic_area_acres(it["geom_geo"])

    def _resolve_ck(s: str, lot: str | None) -> str | None:
        if not lot:
            return None
        ck = f"{s}-{lot}"
        if ck in by_key:
            return ck
        al = f"{s}-{canonical_lot_alias(lot)}"
        return alias_to_canon.get(al, ck)

    key_groups: dict[str, list[int]] = {}
    for idx, it in enumerate(merged_items):
        if it["lot"]:
            ck = _resolve_ck(it["sheet"], it["lot"])
            it["_ck"] = ck
            key_groups.setdefault(ck, []).append(idx)
        else:
            it["_ck"] = None

    for ck, idxs in key_groups.items():
        if len(idxs) > 1 and ck in by_key:
            exp_ac = by_key[ck][0].get("taxacres")
            if exp_ac and exp_ac > 0:
                idxs.sort(key=lambda i: abs(math.log(max(1e-4, merged_items[i]["area_ac"] / exp_ac))))
            else:
                idxs.sort(key=lambda i: -merged_items[i]["area_ac"])

    used_parcelids: Counter[str] = Counter()
    claimed_primary: set[int] = set()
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
        if ck and ck in by_key and primary_idx_for_ck.get(ck) == idx:
            lot = ck.split("-", 1)[1]
            primary_rec, sec_recs = _pick_primary_and_secondary(by_key[ck], claimed_primary)
            if primary_rec is not None:
                match_type = "exact"
            else:
                match_type = "multi_lot_part"
                sec_recs = by_key[ck]
                note = f"Part of multi-lot acct {by_key[ck][0]['account']} ({by_key[ck][0]['map_lot_raw']})"
        elif ck and ck in by_key and primary_idx_for_ck.get(ck) != idx:
            note = f"Duplicate map label {ck}; kept primary on closer-area polygon"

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

    G.write_geojsonl(C.PARCELS_GEOJSONL, features)
    for s in C.ALL_SHEETS:
        sub = [ft for ft in features if ft["properties"]["map"] == s]
        G.write_geojsonl(os.path.join(C.PARCELS_BY_SHEET_DIR, f"MAP-{s}.geojsonl"), sub)
    print(f"Wrote {len(features)} features to {C.PARCELS_GEOJSONL}")


if __name__ == "__main__":
    main()
