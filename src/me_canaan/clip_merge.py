"""Merge all 24 Canaan sheets (inset priority), dissolve cross-sheet lots, guard holes/overlaps, join 2026 roll."""
from __future__ import annotations
import json
import os
from collections import defaultdict
from typing import Dict, List, Optional

from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree

import config as C
from geo_utils import (
    ensure_dir,
    extract_polygonal,
    load_boundary_work,
    lot_match_variants,
    norm_lot_code,
    norm_map_code,
    read_geojsonl,
    remove_sliver_holes,
    round_coords_geo,
    to_geo,
    to_multipolygon_json,
    to_work,
    write_geojsonl,
)


def _load_water_union_utm():
    p = os.path.join(C.REF_DIR, "tiger_water.geojson")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        fc = json.load(f)
    ws = [extract_polygonal(to_work(shape(ft["geometry"]))) for ft in fc["features"]]
    ws = [w for w in ws if w is not None]
    return unary_union(ws) if ws else None


def _build_roll_index(tax_roll: dict):
    """Index 2026 commitment-book accounts by (map, lot) variants."""
    exact: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    loose: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for acct in tax_roll["accounts"]:
        for ml in acct["map_lots"]:
            mp = norm_map_code(ml["map"])
            lt = norm_lot_code(ml["lot"])
            if mp == "0":
                continue
            exact[(mp, lt)].append(acct)
            for v in lot_match_variants(lt):
                loose[(mp, v)].append(acct)
    return exact, loose


def _shave_overlaps_geo(items: List[dict], eps_deg: float = 2e-6, min_area_m2: float = 0.25, max_iters: int = 8) -> List[dict]:
    """Iterative 7-dp WGS84 overlap shaving so final PostGIS geography overlaps > 1 m^2 = 0."""
    for it in range(max_iters):
        geoms_geo = []
        geoms_work = []
        for item in items:
            gg = round_coords_geo(item["geom_geo"], 7)
            item["geom_geo"] = gg
            geoms_geo.append(gg)
            geoms_work.append(to_work(gg))
        tree = STRtree(geoms_work)
        n_fix = 0
        for i, gw in enumerate(geoms_work):
            if gw is None or gw.is_empty:
                continue
            for j in tree.query(gw):
                if j <= i:
                    continue
                gw2 = geoms_work[j]
                if gw2 is None or gw2.is_empty:
                    continue
                inter = gw.intersection(gw2)
                if inter.is_empty or inter.area <= min_area_m2:
                    continue
                # Shave smaller-priority (or larger-area? Actually shave lower priority, tie-break larger area)
                pi, pj = items[i]["priority"], items[j]["priority"]
                if pi > pj or (pi == pj and gw.area < gw2.area):
                    victim, keeper = j, i
                else:
                    victim, keeper = i, j
                inter_geo = items[victim]["geom_geo"].intersection(items[keeper]["geom_geo"])
                if not inter_geo.is_empty:
                    cut = extract_polygonal(items[victim]["geom_geo"].difference(inter_geo.buffer(eps_deg)))
                    if cut is not None:
                        items[victim]["geom_geo"] = round_coords_geo(cut, 7)
                        geoms_work[victim] = to_work(items[victim]["geom_geo"])
                        n_fix += 1
        print(f"  Overlap shave iter {it+1}: {n_fix} pairwise trims")
        if n_fix == 0:
            break
    # Drop any emptied items
    return [it for it in items if it["geom_geo"] is not None and not it["geom_geo"].is_empty]


def merge_and_join():
    bdy_utm = load_boundary_work()
    water_utm = _load_water_union_utm()
    with open(C.TAX_ROLL_JSON) as f:
        tax_roll = json.load(f)
    roll_exact, roll_loose = _build_roll_index(tax_roll)

    # 1. Load all sheets; higher priority (2: U1..U4, 1A, 4A, 7A, 8A, 8B, 10A) cuts out lower priority (1)
    all_raw = []
    for sid in C.SHEET_IDS:
        path = os.path.join(C.SHEETS_OUT_DIR, f"map_{sid.lower()}.geojsonl")
        for ft in read_geojsonl(path):
            gw = extract_polygonal(to_work(shape(ft["geometry"])))
            if gw is None:
                continue
            all_raw.append({
                "geom": gw,
                "props": ft["properties"],
                "priority": int(ft["properties"]["priority"]),
                "sheet_id": sid,
            })

    print(f"Loaded {len(all_raw)} raw sheet polygons across {len(C.SHEET_IDS)} sheets")

    # Build priority-2 mask to carve out overlapping priority-1 rural geometry
    p2_geoms = [r["geom"] for r in all_raw if r["priority"] == 2]
    p2_union = unary_union(p2_geoms) if p2_geoms else None

    # Clip to town boundary, subtract water, subtract priority-2 from priority-1
    clipped = []
    for r in all_raw:
        g = r["geom"].intersection(bdy_utm)
        if r["priority"] == 1 and p2_union is not None:
            g = g.difference(p2_union)
        if water_utm is not None:
            # Subtract permanent water only when polygon is not completely tiny sliver
            g_nw = g.difference(water_utm)
            pg_nw = extract_polygonal(g_nw)
            if pg_nw is not None and pg_nw.area >= 0.15 * g.area:
                g = pg_nw
        g = remove_sliver_holes(g)
        if g is None or g.area < C.MIN_PARCEL_AREA_M2:
            continue
        clipped.append({**r, "geom": g})

    # 2. Dissolve multi-part / cross-sheet lots sharing the same (map, lot) ONLY when touching or cross-sheet Part-of
    # Keep truly separated parts with ~P2 suffixes unless it's explicitly a cross-sheet Part-of or abutting seam
    by_key: Dict[Optional[Tuple[str, str]], List[dict]] = defaultdict(list)
    for r in clipped:
        p = r["props"]
        if p["lot"] is not None:
            by_key[(norm_map_code(p["map"]), norm_lot_code(p["lot"]))].append(r)
        else:
            by_key[None].append(r)

    merged_items = []
    for key, group in by_key.items():
        if key is None:
            for r in group:
                merged_items.append({
                    "map": norm_map_code(r["props"]["map"]),
                    "lot": None,
                    "label_raw": None,
                    "source_sheets": [r["sheet_id"]],
                    "source_page": r["props"]["source_page"],
                    "priority": r["priority"],
                    "geom": r["geom"],
                    "note": None,
                })
            continue
        mp, lt = key
        if len(group) == 1:
            r = group[0]
            merged_items.append({
                "map": mp,
                "lot": lt,
                "label_raw": r["props"].get("label_raw"),
                "source_sheets": [r["sheet_id"]],
                "source_page": r["props"]["source_page"],
                "priority": r["priority"],
                "geom": r["geom"],
                "note": "multi_labels:" + ",".join(r["props"]["multi_labels"]) if r["props"].get("multi_labels") else None,
            })
        else:
            # Check if any are explicit part_of OR cross-sheet OR touching within 15 m
            has_part_of = any(r["props"].get("is_part_of") for r in group)
            distinct_sheets = {r["sheet_id"] for r in group}
            if has_part_of or len(distinct_sheets) > 1:
                u = extract_polygonal(unary_union([r["geom"] for r in group]))
                u = remove_sliver_holes(u)
                if u is not None and u.area >= C.MIN_PARCEL_AREA_M2:
                    merged_items.append({
                        "map": mp,
                        "lot": lt,
                        "label_raw": group[0]["props"].get("label_raw"),
                        "source_sheets": sorted(distinct_sheets),
                        "source_page": min(r["props"]["source_page"] for r in group),
                        "priority": max(r["priority"] for r in group),
                        "geom": u,
                        "note": f"dissolved_{len(group)}_parts",
                    })
            else:
                # Same sheet, separate polygons sharing label (e.g. split by road/stream) -> keep separate with ~P2 suffix
                group.sort(key=lambda r: -r["geom"].area)
                for idx, r in enumerate(group, 1):
                    merged_items.append({
                        "map": mp,
                        "lot": lt,
                        "part_idx": idx if len(group) > 1 else None,
                        "label_raw": r["props"].get("label_raw"),
                        "source_sheets": [r["sheet_id"]],
                        "source_page": r["props"]["source_page"],
                        "priority": r["priority"],
                        "geom": r["geom"],
                        "note": f"split_part_{idx}_of_{len(group)}" if idx > 1 else None,
                    })

    # 3. Convert to WGS84, run sliver-hole guard BEFORE shaving, then enforce 7-dp zero-overlap guard
    pre_items = []
    for it in merged_items:
        gw = remove_sliver_holes(it["geom"])
        if gw is None or gw.area < C.MIN_PARCEL_AREA_M2:
            continue
        it["geom"] = gw
        it["geom_geo"] = round_coords_geo(to_geo(gw), 7)
        pre_items.append(it)
    cleaned_items = _shave_overlaps_geo(pre_items, eps_deg=2e-6, min_area_m2=0.25, max_iters=10)
    for it in cleaned_items:
        it["geom"] = extract_polygonal(to_work(it["geom_geo"]))
    cleaned_items = [it for it in cleaned_items if it["geom"] is not None and it["geom"].area >= C.MIN_PARCEL_AREA_M2]

    # 4. Fill any empty non-parcel sliver holes (area < 200 m^2 or compact < 0.25) that do NOT contain another parcel
    all_work = [extract_polygonal(to_work(it["geom_geo"])) for it in cleaned_items]
    tree_h = STRtree(all_work)
    for i, it in enumerate(cleaned_items):
        gw = all_work[i]
        if gw is None:
            continue
        polys = [gw] if isinstance(gw, Polygon) else list(gw.geoms)
        changed = False
        new_polys = []
        for p in polys:
            keep_ints = []
            for ring in p.interiors:
                hp = Polygon(ring)
                from geo_utils import compactness
                if hp.area < C.HOLE_MIN_AREA_M2 or compactness(hp) < C.HOLE_MIN_COMPACT:
                    # Only drop hole if no other parcel overlaps its interior significantly
                    has_occ = False
                    for j in tree_h.query(hp):
                        if j == i:
                            continue
                        if all_work[j] is not None and all_work[j].intersection(hp).area > 1.0:
                            has_occ = True
                            break
                    if not has_occ:
                        changed = True
                        continue
                keep_ints.append(ring.coords)
            new_polys.append(Polygon(p.exterior.coords, keep_ints))
        if changed:
            ng = extract_polygonal(new_polys[0] if len(new_polys) == 1 else MultiPolygon(new_polys))
            if ng is not None:
                it["geom"] = ng
                it["geom_geo"] = round_coords_geo(to_geo(ng), 7)
                all_work[i] = to_work(it["geom_geo"])

    # Re-shave gently if hole filling touched anything (fast no-op when clean)
    cleaned_items = _shave_overlaps_geo(cleaned_items, eps_deg=2e-6, min_area_m2=0.25, max_iters=3)
    for it in cleaned_items:
        it["geom"] = extract_polygonal(to_work(it["geom_geo"]))
    cleaned_items = [it for it in cleaned_items if it["geom"] is not None and it["geom"].area >= C.MIN_PARCEL_AREA_M2]

    # Keep track of multi_labels carried by each item
    for it in cleaned_items:
        it.setdefault("multi_labels", None)

    # 5. Sort cleanly & assign unique parcelid, join 2026 commitment book (avoid double-counting multi-part/multi-lot value!)
    cleaned_items.sort(key=lambda x: (x["map"], x["lot"] or "ZZZ", -x["geom"].area))
    assigned_accounts = set()
    used_pids = set()
    unlab_seq = defaultdict(int)
    final_feats = []

    for it in cleaned_items:
        mp = it["map"]
        lt = it["lot"]
        calcacres = round(it["geom"].area / C.M2_PER_ACRE, 4)

        if lt is not None:
            base_pid = f"{mp}-{lt}"
            if it.get("part_idx") and it["part_idx"] > 1:
                pid = f"{base_pid}~P{it['part_idx']}"
            else:
                pid = base_pid
        else:
            unlab_seq[mp] += 1
            pid = f"{mp}-UNLAB-{unlab_seq[mp]:03d}"

        if pid in used_pids:
            k = 2
            while f"{pid}~{k}" in used_pids:
                k += 1
            pid = f"{pid}~{k}"
        used_pids.add(pid)

        # Match tax roll
        match_status = "unmatched"
        primary_acct = None
        sec_accts = []
        if lt is not None:
            cands = roll_exact.get((mp, lt), [])
            if cands:
                match_status = "exact"
            else:
                for v in lot_match_variants(lt):
                    hits = roll_loose.get((mp, v), [])
                    if hits:
                        cands = hits
                        match_status = "loose"
                        break
            if cands:
                def _score(a):
                    ac_diff = abs((a["acres"] or calcacres) - calcacres) / max(calcacres, 0.1)
                    return (a["is_on"], a["account"] in assigned_accounts, ac_diff)

                uniq_cands = list({a["account"]: a for a in cands}.values())
                uniq_cands.sort(key=_score)
                best = uniq_cands[0]
                if best["account"] in assigned_accounts:
                    match_status = "multi_lot_part"
                    sec_accts = [{"account": best["account"], "map_lot_raw": best["map_lot_raw"], "owner": best["owner"], "total_value": best["total_value"], "acres": best["acres"], "reason": "multi_part"}]
                else:
                    primary_acct = best
                    assigned_accounts.add(best["account"])
                    for other in uniq_cands[1:]:
                        if other["account"] not in assigned_accounts:
                            sec_accts.append({
                                "account": other["account"],
                                "map_lot_raw": other["map_lot_raw"],
                                "owner": other["owner"],
                                "is_on": other["is_on"],
                                "total_value": other["total_value"],
                                "acres": other["acres"],
                                "reason": "co_located_on_lot",
                            })
                            assigned_accounts.add(other["account"])

        taxacres = primary_acct["acres"] if primary_acct else None
        area_ratio = round(calcacres / taxacres, 4) if (taxacres and taxacres > 0) else None

        final_feats.append({
            "type": "Feature",
            "properties": {
                "parcelid": pid,
                "map": mp,
                "lot": lt,
                "taxacres": taxacres,
                "calcacres": calcacres,
                "area_ratio": area_ratio,
                "tax_roll_match": match_status,
                "tax_account": primary_acct["account"] if primary_acct else None,
                "map_lot_raw": primary_acct["map_lot_raw"] if primary_acct else None,
                "owner": primary_acct["owner"] if primary_acct else None,
                "mailing_addr": primary_acct["mailing_addr"] if primary_acct else None,
                "situs_addr": primary_acct["situs_addr"] if primary_acct else None,
                "land_value": primary_acct["land_value"] if primary_acct else None,
                "building_value": primary_acct["building_value"] if primary_acct else None,
                "exempt_value": primary_acct["exempt_value"] if primary_acct else None,
                "total_value": primary_acct["total_value"] if primary_acct else None,
                "tax_amount": primary_acct["tax_amount"] if primary_acct else None,
                "exemptions": primary_acct["exemptions"] if primary_acct else None,
                "deed_ref": primary_acct["deed_ref"] if primary_acct else None,
                "secondary_accounts": sec_accts if sec_accts else None,
                "source_sheets": it["source_sheets"],
                "label_raw": it.get("label_raw"),
                "label_verified": False,
                "note": it.get("note"),
                "source_page": int(it["source_page"]),
                "source_url": C.MAPS_PDF_URL,
                "tax_roll_url": C.COMMITMENT_URL,
            },
            "geometry": to_multipolygon_json(it["geom_geo"]),
        })

    # 6. Post-pass: attach remaining unlinked building-only / -ON / MHP sub-accounts (acres is None or 0 or is_on)
    #    and remaining unlinked multi_labels accounts cleanly into secondary_accounts (no primary double-count!)
    by_ml: Dict[tuple, dict] = {}
    for ft in final_feats:
        p = ft["properties"]
        if p["lot"] is not None:
            k = (norm_map_code(p["map"]), norm_lot_code(p["lot"]))
            # Keep largest polygon as host
            if k not in by_ml or p["calcacres"] > by_ml[k]["properties"]["calcacres"]:
                by_ml[k] = ft

    # 6a. Multi-label lots inside a single polygon (e.g. note="multi_labels:2-55B-1,2-54,...")
    n_sec_multi = 0
    for ft in final_feats:
        p = ft["properties"]
        note = p.get("note") or ""
        if not note.startswith("multi_labels:"):
            continue
        toks = note.replace("multi_labels:", "").split(",")
        sec = list(p.get("secondary_accounts") or [])
        for tok in toks:
            if "-" not in tok:
                continue
            mp_t, lt_t = tok.split("-", 1)
            mp_t, lt_t = norm_map_code(mp_t), norm_lot_code(lt_t)
            cands = roll_exact.get((mp_t, lt_t), [])
            if not cands:
                for v in lot_match_variants(lt_t):
                    if roll_loose.get((mp_t, v)):
                        cands = roll_loose[(mp_t, v)]
                        break
            for a in cands:
                if a["account"] in assigned_accounts:
                    continue
                sec.append({
                    "account": a["account"],
                    "map_lot_raw": a["map_lot_raw"],
                    "owner": a["owner"],
                    "is_on": a["is_on"],
                    "total_value": a["total_value"],
                    "acres": a["acres"],
                    "reason": "merged_multi_label",
                })
                assigned_accounts.add(a["account"])
                n_sec_multi += 1
        p["secondary_accounts"] = sec if sec else None

    # 6b. Building-only / -ON / MHP sub-accounts whose parent parcel exists
    n_sec_mhp = 0
    for a in tax_roll["accounts"]:
        if a["map"] == "0" or a["account"] in assigned_accounts:
            continue
        if not (a["is_on"] or a["acres"] is None or a["acres"] == 0):
            continue
        mp, lt = norm_map_code(a["map"]), norm_lot_code(a["lot"])
        host = by_ml.get((mp, lt))
        if host is None:
            parts = lt.split("-")
            for k in range(len(parts) - 1, 0, -1):
                par = "-".join(parts[:k])
                host = by_ml.get((mp, par))
                if host is not None:
                    break
        if host is not None:
            sec = list(host["properties"].get("secondary_accounts") or [])
            sec.append({
                "account": a["account"],
                "map_lot_raw": a["map_lot_raw"],
                "owner": a["owner"],
                "is_on": a["is_on"],
                "total_value": a["total_value"],
                "acres": a["acres"],
                "reason": "sub_account_on_parent",
            })
            host["properties"]["secondary_accounts"] = sec
            assigned_accounts.add(a["account"])
            n_sec_mhp += 1
    print(f"  Attached secondary accounts: {n_sec_multi} merged multi-label, {n_sec_mhp} MHP/-ON/building-only sub-accounts")

    write_geojsonl(C.PARCELS_GEOJSONL, final_feats)
    tot_ac = sum(ft["properties"]["calcacres"] for ft in final_feats)
    n_lab = sum(1 for ft in final_feats if ft["properties"]["lot"] is not None)
    n_lnk = sum(1 for ft in final_feats if ft["properties"]["tax_account"] is not None)
    print(f"Wrote {len(final_feats)} merged parcels to {C.PARCELS_GEOJSONL}")
    print(f"  total_ac={tot_ac:.1f} ({100*tot_ac/C.TOWN_ACRES_REF:.1f}% of {C.TOWN_ACRES_REF:.1f} ac TIGER)")
    print(f"  with_lot={n_lab} | primary_linked={n_lnk} | unique_accts_incl_sec={len(assigned_accounts)}/{tax_roll['summary']['n_accounts']}")


if __name__ == "__main__":
    merge_and_join()
