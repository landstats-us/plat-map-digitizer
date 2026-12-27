"""Stage 5: build zero-overlap, clipped, tax-roll-linked Medway, ME parcel layer.

Priority order (highest wins where sheets overlap):
  1. Village detail sheets (Maps 12-19, 1"=200')
  2. Rural sheets (Maps 2-11, 1"=400')
  3. Overview sheet (Map 1, ~1"=2000', fills remaining huge lots 1-1..1-8)

Guarantees:
  * Zero pairwise overlaps (> 1 m^2) via progressive coverage subtraction
  * Interior-hole sliver removal (< 50 m^2)
  * Multi-part dissolve per unique (map, lot)
  * 1:1 primary account join + secondary_accounts JSONB rollup (incl. 41 KSC-* on 9-1)
  * Clipped to full 11-part TIGER Medway boundary (2301945005)

Outputs:
  * output/medway/parcels.geojsonl
  * output/medway/sheets/map_<s>.geojsonl
  * output/medway/reconciliation_2023.json
"""
from __future__ import annotations
import json
import os
import re
from collections import defaultdict
import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import Polygon, MultiPolygon, mapping, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G
from georeference import transform_pts

OVERRIDES_PATH = os.path.join(C.PKG_DIR, "label_overrides.json")
HOLE_SLIVER_M2 = 50.0
MIN_FINAL_PARCEL_M2 = 120.0  # ~0.03 ac
MIN_PART_M2 = 30.0


def _drop_tiny_holes(geom, min_hole_m2: float = HOLE_SLIVER_M2):
    if geom is None or geom.is_empty:
        return geom
    polys = list(geom.geoms) if isinstance(geom, MultiPolygon) else ([geom] if isinstance(geom, Polygon) else [])
    cleaned = []
    for p in polys:
        if p.area < MIN_PART_M2:
            continue
        holes = [h for h in p.interiors if Polygon(h).area >= min_hole_m2]
        cleaned.append(Polygon(p.exterior, holes))
    if not cleaned:
        return None
    out = cleaned[0] if len(cleaned) == 1 else MultiPolygon(cleaned)
    return out if out.is_valid else shapely.make_valid(out)


def _norm_lot(raw: str | None) -> str | None:
    if not raw:
        return None
    s = str(raw).strip().upper()
    s = re.sub(r"^P\s*/\s*O\s*", "", s)
    s = re.sub(r"\s+", "", s)
    # Strip leading zeros in each dash-separated numeric segment
    parts = []
    for seg in s.split("-"):
        m = re.fullmatch(r"0*(\d+)([A-Z]*)", seg)
        parts.append(f"{int(m.group(1))}{m.group(2)}" if m else seg)
    out = "-".join(p for p in parts if p)
    return out or None


def _load_overrides():
    if os.path.exists(OVERRIDES_PATH):
        return json.load(open(OVERRIDES_PATH))
    return {"drop": {}, "relabel": {}, "map1_lots": {}}


def _index_tax_roll(roll: dict):
    """Build lookup tables for Medway's 2023 commitment book."""
    by_exact: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_base: dict[tuple[str, str], list[dict]] = defaultdict(list)
    ksc_accounts: list[dict] = []
    util_accounts: list[dict] = []
    unmapped_accounts: list[dict] = []

    for a in roll["accounts"]:
        m = a.get("map")
        if m == "KSC":
            ksc_accounts.append(a)
            continue
        if m == "100":
            util_accounts.append(a)
            continue
        if not m or not str(m).isdigit():
            unmapped_accounts.append(a)
            continue
        lot = _norm_lot(a.get("lot"))
        lot_full = _norm_lot(a.get("lot_full"))
        lot_base = _norm_lot(a.get("lot_base"))
        if lot:
            by_exact[(m, lot)].append(a)
        if lot_full and lot_full != lot:
            by_exact[(m, lot_full)].append(a)
        if lot_base:
            by_base[(m, lot_base)].append(a)

    return by_exact, by_base, ksc_accounts, util_accounts, unmapped_accounts


def _pick_primary_and_secondary(accts: list[dict]):
    """Pick the primary real-estate parcel account (preferring non-sub_on & largest acreage/value)."""
    seen = {}
    for a in accts:
        seen[int(a["account"])] = a
    uniq = list(seen.values())
    uniq.sort(key=lambda a: (
        1 if a.get("is_sub_on") else 0,
        0 if (a.get("acres") or 0) > 0 else 1,
        -(a.get("land_value") or 0),
        -(a.get("total_value") or 0),
        int(a["account"]),
    ))
    return uniq[0], uniq[1:]


def _transform_poly(p: dict, tr: dict):
    ext_xy = np.asarray(p["rings"][0], dtype=np.float64)
    ee, en = transform_pts(ext_xy, tr["cx_px"], tr["cy_px"], tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
    ext = list(zip(ee.tolist(), en.tolist()))
    holes = []
    for hr in p["rings"][1:]:
        hxy = np.asarray(hr, dtype=np.float64)
        he, hn = transform_pts(hxy, tr["cx_px"], tr["cy_px"], tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
        holes.append(list(zip(he.tolist(), hn.tolist())))
    try:
        g = Polygon(ext, holes)
        if not g.is_valid:
            g = shapely.make_valid(g)
        g = G.to_multipolygon(g)
        return g
    except Exception:
        return None


def build():
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    roll = json.load(open(C.TAX_ROLL_JSON))
    overrides = _load_overrides()
    drop_map = overrides.get("drop", {})
    relabel_map = overrides.get("relabel", {})
    by_exact, by_base, ksc_accounts, util_accounts, unmapped_accounts = _index_tax_roll(roll)

    cousub_utm = G.load_cousub_utm()
    # Small 10 m buffer on TIGER boundary avoids shaving real edge lots due to TIGER jitter
    town_clip = cousub_utm.buffer(10.0)

    # Order sheets from highest priority (village 12..19) -> rural (2..11) -> overview (1)
    ordered_sheets = C.VILLAGE_SHEETS + C.RURAL_SHEETS + C.OVERVIEW_SHEETS

    # Collect raw polygons per sheet with labels
    candidates = []
    for s in ordered_sheets:
        if s not in georef:
            continue
        tr = georef[s]
        pdata = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        lpath = os.path.join(C.WORK_DIR, f"map_{s}.labels.json")
        labels = json.load(open(lpath)) if os.path.exists(lpath) else {}
        drop_ids = set(str(x) for x in drop_map.get(s, []))
        relabel_s = {str(k): v for k, v in relabel_map.get(s, {}).items()}

        for p in pdata["parcels"]:
            pid_s = str(p["id"])
            if pid_s in drop_ids:
                continue
            lr = labels.get(pid_s, {})
            lot_raw = lr.get("lot")
            is_po = bool(lr.get("is_po", False))
            verified = False
            if pid_s in relabel_s:
                ov = relabel_s[pid_s]
                if isinstance(ov, dict):
                    lot_raw = ov.get("lot", lot_raw)
                    is_po = bool(ov.get("is_po", False))
                    map_override = ov.get("map")
                else:
                    lot_raw = ov
                    is_po = False
                    map_override = None
                verified = True
            else:
                map_override = None

            # Skip cross-sheet P/O duplicates on detail sheets when they belong to another map
            tgt_map = str(map_override or s)
            if lot_raw and re.match(r"^P/?O\s*(\d+)-(.+)$", str(lot_raw).strip(), re.I):
                mo = re.match(r"^P/?O\s*(\d+)-(.+)$", str(lot_raw).strip(), re.I)
                tgt_map = mo.group(1)
                lot_norm = _norm_lot(mo.group(2))
                is_po = True
            else:
                lot_norm = _norm_lot(lot_raw)

            # On Map 1 (overview), only keep explicitly verified large back-lot assignments!
            if s == "1" and pid_s not in relabel_s:
                continue

            g = _transform_poly(p, tr)
            if g is None or g.is_empty:
                continue
            # TIGER omits Hale Island (7-23, 147 ac) in the Penobscot River; keep it unclipped.
            if not (tgt_map == "7" and lot_norm == "23"):
                g = g.intersection(town_clip)
            g = _drop_tiny_holes(g)
            g = G.to_multipolygon(g)
            if g is None or g.area < MIN_FINAL_PARCEL_M2:
                continue

            candidates.append({
                "src_sheet": s,
                "src_id": int(p["id"]),
                "map": tgt_map,
                "lot": lot_norm,
                "label_raw": lr.get("raw", ""),
                "map_acres": lr.get("acres"),
                "label_verified": verified,
                "is_po": is_po,
                "geom_utm": g,
            })

    # Progressive zero-overlap placement (village -> rural -> overview)
    # Within same sheet, larger? No, keep non-overlapping by subtracting already-claimed union
    placed = []
    claimed_list = []
    claimed_tree = None

    def _rebuild_tree():
        nonlocal claimed_tree
        claimed_tree = STRtree(claimed_list) if claimed_list else None

    # Sort so village comes first, then rural, then overview; within tier, smaller area first
    tier = {s: 0 for s in C.VILLAGE_SHEETS}
    tier.update({s: 1 for s in C.RURAL_SHEETS})
    tier["1"] = 2
    candidates.sort(key=lambda c: (tier.get(c["src_sheet"], 1), 0 if c["lot"] else 1, c["geom_utm"].area))

    # Build sheet-level union coverage lazily for ultra-fast subtraction!
    claimed_union_by_tier = None
    cur_tier = -1
    for c in candidates:
        t = tier.get(c["src_sheet"], 1)
        if t != cur_tier:
            cur_tier = t
            claimed_union_by_tier = unary_union([p["geom_utm"] for p in placed]) if placed else None
            if claimed_union_by_tier is not None and not claimed_union_by_tier.is_valid:
                claimed_union_by_tier = shapely.make_valid(claimed_union_by_tier)
        g = c["geom_utm"]
        if claimed_union_by_tier is not None:
            g = g.difference(claimed_union_by_tier)
        # Also subtract any earlier parcel in this SAME tier that overlaps
        for idx in range(len(placed) - 1, -1, -1):
            if tier.get(placed[idx]["src_sheet"], 1) != t:
                break
            pg = placed[idx]["geom_utm"]
            if g.intersects(pg):
                g = g.difference(pg)
        g = G.to_multipolygon(_drop_tiny_holes(g))
        if g is None or g.area < MIN_FINAL_PARCEL_M2:
            continue
        c["geom_utm"] = g
        placed.append(c)

    # Dissolve multi-part parcels sharing exact (map, lot)
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    unlabeled: list[dict] = []
    for c in placed:
        if c["lot"]:
            grouped[(c["map"], c["lot"])].append(c)
        else:
            unlabeled.append(c)

    final_items = []
    for (m, lot), grp in grouped.items():
        g_u = G.to_multipolygon(_drop_tiny_holes(unary_union([x["geom_utm"] for x in grp])))
        if g_u is None or g_u.area < MIN_FINAL_PARCEL_M2:
            continue
        # Pick representative metadata from highest-priority source sheet
        grp.sort(key=lambda x: (tier.get(x["src_sheet"], 1), -x["geom_utm"].area))
        rep = grp[0]
        final_items.append({
            "map": m,
            "lot": lot,
            "parcelid": f"{m}-{lot}",
            "source_page": int(C.SHEETS[rep["src_sheet"]]["page"]) if rep["src_sheet"] in C.SHEETS else int(m),
            "label_raw": rep["label_raw"],
            "map_acres": rep["map_acres"],
            "label_verified": any(x["label_verified"] for x in grp),
            "is_multi_lot": len(grp) > 1,
            "geom_utm": g_u,
        })

    for idx, c in enumerate(unlabeled, 1):
        final_items.append({
            "map": c["map"],
            "lot": None,
            "parcelid": f"{c['map']}-UNL-{idx}",
            "source_page": int(C.SHEETS[c["src_sheet"]]["page"]),
            "label_raw": c["label_raw"],
            "map_acres": c["map_acres"],
            "label_verified": c["label_verified"],
            "is_multi_lot": False,
            "geom_utm": c["geom_utm"],
        })

    # Re-enforce strict zero overlap after dissolve/clean
    final_items.sort(key=lambda x: (0 if x["lot"] else 1, x["geom_utm"].area))
    acc_geoms = []
    dedup_items = []
    for it in final_items:
        g = it["geom_utm"]
        if acc_geoms:
            tree = STRtree(acc_geoms)
            for j in tree.query(g):
                if g.intersects(acc_geoms[j]):
                    g = g.difference(acc_geoms[j])
        g = G.to_multipolygon(_drop_tiny_holes(g))
        if g is None or g.area < MIN_FINAL_PARCEL_M2:
            continue
        it["geom_utm"] = g
        acc_geoms.append(g)
        dedup_items.append(it)
    final_items = dedup_items

    # Join 2023 tax commitment book (exact first, then roll up sub-accounts / KSC-*)
    used_accts: set[int] = set()
    # Sort so exact lot matches claim accounts first
    for it in final_items:
        it["match"] = "unmatched"
        it["primary"] = None
        it["secondary"] = []

    for it in final_items:
        if not it["lot"]:
            continue
        key = (it["map"], it["lot"])
        accts = [a for a in by_exact.get(key, []) if int(a["account"]) not in used_accts]
        if accts:
            prim, secs = _pick_primary_and_secondary(accts)
            it["primary"] = prim
            it["secondary"].extend(secs)
            it["match"] = "exact"
            used_accts.add(int(prim["account"]))
            for s in secs:
                used_accts.add(int(s["account"]))

    # Attach remaining base-lot / sub_on accounts (e.g., 6-15-000-001) to parent parcel
    for it in final_items:
        if not it["lot"]:
            continue
        key = (it["map"], it["lot"])
        rem = [a for a in by_base.get(key, []) if int(a["account"]) not in used_accts]
        if rem:
            if it["primary"] is None:
                prim, secs = _pick_primary_and_secondary(rem)
                it["primary"] = prim
                it["secondary"].extend(secs)
                it["match"] = "base"
                used_accts.add(int(prim["account"]))
                for s in secs:
                    used_accts.add(int(s["account"]))
            else:
                it["secondary"].extend(rem)
                for s in rem:
                    used_accts.add(int(s["account"]))

    # Attach all 41 KSC-* Katahdin Shadows Campground units to parcel 9-1
    for it in final_items:
        if it["map"] == "9" and it["lot"] == "1":
            it["secondary"].extend(ksc_accounts)
            for s in ksc_accounts:
                used_accts.add(int(s["account"]))
            break

    # Attach any remaining ON* / sub-on accounts to their parent parcel (e.g. 16-19-ON1..20 -> 16-19, 12-98-ON1..6 -> 12-98)
    for it in final_items:
        if not it["lot"]:
            continue
        m = it["map"]
        # Try matching parent by exact lot OR base lot for ON sub-accounts
        rem_on = [
            a for a in roll["accounts"]
            if int(a["account"]) not in used_accts
            and a.get("map") == m
            and a.get("is_sub_on")
            and _norm_lot(a.get("lot")) == it["lot"]
        ]
        if rem_on:
            it["secondary"].extend(rem_on)
            for s in rem_on:
                used_accts.add(int(s["account"]))

    # Post-WGS84-snap strict zero-overlap pass (eliminates 1-10 m^2 rounding overlaps from 1e-7 deg snap)
    final_items.sort(key=lambda x: (0 if x["lot"] else 1, x["geom_utm"].area))
    snap_geoms_geo = []
    snap_geoms_utm = []
    clean_items = []
    for it in final_items:
        g_geo = G.to_multipolygon(G.clean_wgs84(G.to_geo(it["geom_utm"])))
        if g_geo is None or g_geo.is_empty:
            continue
        g_u = G.to_utm(g_geo)
        if snap_geoms_utm:
            tree = STRtree(snap_geoms_utm)
            changed = False
            for j in tree.query(g_u):
                if g_u.intersects(snap_geoms_utm[j]):
                    ov = g_u.intersection(snap_geoms_utm[j]).area
                    if ov > 0.1:
                        g_u = g_u.difference(snap_geoms_utm[j])
                        changed = True
            if changed:
                g_u = G.to_multipolygon(_drop_tiny_holes(g_u))
                if g_u is None or g_u.area < MIN_FINAL_PARCEL_M2:
                    continue
                g_geo = G.to_multipolygon(G.clean_wgs84(G.to_geo(g_u)))
                if g_geo is None or g_geo.is_empty:
                    continue
                # One more micro-check directly on WGS84 geometry
                g_u = G.to_utm(g_geo)
                for j in STRtree(snap_geoms_utm).query(g_u):
                    if g_u.intersection(snap_geoms_utm[j]).area > 0.5:
                        g_geo = G.to_multipolygon(shapely.make_valid(g_geo.difference(snap_geoms_geo[j])))
                        if g_geo is None or g_geo.is_empty:
                            break
                        g_u = G.to_utm(g_geo)
                if g_geo is None or g_geo.is_empty:
                    continue
        it["geom_geo"] = g_geo
        it["geom_utm"] = g_u
        snap_geoms_geo.append(g_geo)
        snap_geoms_utm.append(g_u)
        clean_items.append(it)
    final_items = clean_items

    # Build final WGS84 GeoJSONL features
    features = []
    by_sheet_feats: dict[str, list[dict]] = defaultdict(list)
    final_items.sort(key=lambda x: (int(x["map"]) if x["map"].isdigit() else 999, x["parcelid"]))
    for it in final_items:
        g_geo = it["geom_geo"]
        if g_geo is None or g_geo.is_empty:
            continue
        calc_ac = round(G.geodesic_area_acres(g_geo), 4)
        prim = it["primary"]
        tax_ac = prim["acres"] if prim else None
        area_ratio = round(calc_ac / float(tax_ac), 3) if (tax_ac and tax_ac > 0) else None
        sec_clean = None
        if it["secondary"]:
            sec_clean = [
                {
                    "account": s["account"],
                    "map_lot_raw": s["map_lot_raw"],
                    "owner": s["owner"],
                    "total_value": s["total_value"],
                    "tax_amount": s["tax_amount"],
                    "acres": s["acres"],
                    "situs_addr": s["situs_addr"],
                }
                for s in it["secondary"]
            ]
        props = {
            "parcelid": it["parcelid"],
            "map": it["map"],
            "lot": it["lot"],
            "taxacres": tax_ac,
            "map_acres": it["map_acres"],
            "calcacres": calc_ac,
            "area_ratio": area_ratio,
            "tax_roll_match": it["match"],
            "tax_account": prim["account"] if prim else None,
            "map_lot_raw": prim["map_lot_raw"] if prim else None,
            "is_multi_lot": it["is_multi_lot"],
            "owner": prim["owner"] if prim else None,
            "mailing_addr": prim["mailing_addr"] if prim else None,
            "situs_addr": prim["situs_addr"] if prim else None,
            "land_value": prim["land_value"] if prim else None,
            "building_value": prim["building_value"] if prim else None,
            "exempt_value": prim["exempt_value"] if prim else None,
            "total_value": prim["total_value"] if prim else None,
            "tax_amount": prim["tax_amount"] if prim else None,
            "exemptions": prim["exemptions"] if prim else None,
            "deed_ref": prim["deed_ref"] if prim else None,
            "secondary_accounts": sec_clean,
            "label_raw": it["label_raw"],
            "label_verified": it["label_verified"],
            "source_page": it["source_page"],
            "source_url": C.MAPS_PDF_URL,
            "tax_roll_url": C.COMMITMENT_URL,
        }
        ft = {"type": "Feature", "properties": props, "geometry": mapping(g_geo)}
        features.append(ft)
        by_sheet_feats[it["map"]].append(ft)

    G.write_geojsonl(features, C.PARCELS_GEOJSONL)
    for m, sfeats in by_sheet_feats.items():
        G.write_geojsonl(sfeats, os.path.join(C.BY_SHEET_DIR, f"map_{m}.geojsonl"))

    # Write unlinked-account reconciliation file
    unlinked = [
        {
            "account": a["account"],
            "map": a["map"],
            "map_lot_raw": a["map_lot_raw"],
            "lot": a["lot"],
            "acres": a["acres"],
            "total_value": a["total_value"],
            "owner": a["owner"],
            "situs_addr": a["situs_addr"],
        }
        for a in roll["accounts"]
        if int(a["account"]) not in used_accts and a.get("map") != "100"
    ]
    rec_path = os.path.join(C.OUTPUT_DIR, "reconciliation_2023.json")
    with open(rec_path, "w") as f:
        json.dump({
            "n_features": len(features),
            "n_linked_accounts": len(used_accts),
            "n_utility_excluded": len(util_accounts),
            "n_unlinked_non_utility": len(unlinked),
            "utility_accounts": util_accounts,
            "unlinked_accounts": unlinked,
        }, f, indent=2)

    print(
        f"Merged {len(features)} parcels -> {C.PARCELS_GEOJSONL} | "
        f"linked {len(used_accts)}/{len(roll['accounts']) - len(util_accounts)} non-utility accts "
        f"({len(unlinked)} unlinked)"
    )


if __name__ == "__main__":
    build()
