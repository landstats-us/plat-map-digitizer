"""Stage 5: Georeference polygons to EPSG:4326, merge insets over base maps, clip to
town boundary, enforce strict zero-overlap + interior-hole sliver guard, and link to
the 2026 Portage Lake RE Tax Commitment Book.

Outputs:
  output/portagelake/parcels.geojsonl
  output/portagelake/sheets/map_<sheet>.geojsonl
"""
from __future__ import annotations
import json
import os
import re
from collections import Counter
import shapely
from shapely import STRtree
from shapely.geometry import Polygon, MultiPolygon, mapping, shape
from shapely.ops import transform as shp_transform, unary_union
import config as C
import geo_utils as G


def strip_tiny_holes(geom, min_hole_m2: float = 25.0):
    """Interior-hole sliver guard: drop degenerate hole rings < min_hole_m2."""
    mp = G.to_multipolygon(geom)
    if mp is None:
        return None
    kept = []
    for p in mp.geoms:
        holes = [h for h in p.interiors if Polygon(h).area >= min_hole_m2]
        np_ = Polygon(p.exterior, holes)
        if np_.area > 0:
            kept.append(np_)
    return G.to_multipolygon(MultiPolygon(kept)) if kept else None


def drop_tiny_parts(geom, min_part_m2: float = 20.0):
    """Drop tiny disconnected sliver fragments left by sheet-edge / inset subtraction."""
    mp = G.to_multipolygon(geom)
    if mp is None:
        return None
    parts = [p for p in mp.geoms if p.area >= min_part_m2]
    if not parts:
        # Keep largest part only if non-negligible (> 5 m2)
        best = max(mp.geoms, key=lambda p: p.area)
        return MultiPolygon([best]) if best.area >= 5.0 else None
    return MultiPolygon(parts)


def apply_matrix_to_ring(M, ring):
    a, b, c = M[0]
    d, e, f = M[1]
    return [(a * x + b * y + c, d * x + e * y + f) for x, y in ring]


def build_roll_lookups(tax_roll: dict):
    by_key = {}
    by_deed = {}
    on_lot_by_parent = {}
    for r in tax_roll["records"]:
        for k in r["canonical_keys"]:
            by_key.setdefault(k, []).append(r)
            mm = re.match(r"^(\d+[A-Z]?)-ON[- ]?0*(\d+[A-Z]?)(?:-\d+)?$", k, re.I)
            if mm:
                parent = f"{mm.group(1).upper()}-{mm.group(2).upper()}"
                on_lot_by_parent.setdefault(parent, []).append(r)
            mm2 = re.match(r"^(\d+[A-Z]?)-ON[- ]?0*(\d+)-([A-Z])$", k, re.I)
            if mm2:
                parent2 = f"{mm2.group(1).upper()}-{mm2.group(2)}{mm2.group(3).upper()}"
                on_lot_by_parent.setdefault(parent2, []).append(r)
        dr = r.get("deed_ref") or ""
        for bm, pm in re.findall(r"B(\d+)P(\d+)", dr):
            by_deed.setdefault(f"{bm}-{pm}", []).append(r)
    return by_key, by_deed, on_lot_by_parent


def main():
    C.ensure_dirs()
    georef_base = json.load(open(os.path.join(C.WORK_DIR, "georef_base.json")))
    georef_insets = json.load(open(os.path.join(C.WORK_DIR, "georef_insets.json")))
    tax_roll = json.load(open(C.TAX_ROLL_JSON))
    by_key, by_deed, on_lot_by_parent = build_roll_lookups(tax_roll)

    cousub_utm = G.load_cousub_utm()
    water_list = [g for _, g in G.load_tiger_water_utm()]
    water_u = unary_union(water_list) if water_list else None
    # Main lake polygon only (for filtering accidental lake-body polygons)
    main_lake = max(water_list, key=lambda g: g.area) if water_list else None

    # Priority order: highest-resolution insets FIRST, then base sheets!
    # 4A (1"=50') -> 10..24 (1"=100') -> 1A (1"=150') -> 1..9 (1"=600')
    ordered_sheets = (
        ["4A"]
        + ["10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24"]
        + ["1A"]
        + ["1", "2", "3", "4", "5", "6", "7", "8", "9"]
    )

    placed_geoms_utm = []
    placed_tree = None
    candidates_all = []
    water_dropped = 0
    edge_dropped = 0

    for sheet in ordered_sheets:
        is_base = sheet in C.BASE_SHEETS
        M = georef_base[sheet]["matrix"] if is_base else georef_insets[sheet]["matrix"]
        pdata = json.load(open(os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")))
        lpath = os.path.join(C.WORK_DIR, f"map_{sheet}.labels.json")
        ldata = json.load(open(lpath))["labels"] if os.path.exists(lpath) else {}

        # Sort larger-ish? Keep native area ascending within sheet so tiny garage lots win over any enclosing strip
        sheet_polys = sorted(pdata["parcels"], key=lambda p: p["px_area"])
        sheet_out = []

        for p in sheet_polys:
            pid = str(p["id"])
            lab = ldata.get(pid, {})
            lot = lab.get("lot")
            po_ref = lab.get("po_ref")
            raw_txt = lab.get("raw")
            match_via = lab.get("match_via", "none")
            verified = bool(lab.get("verified", False))

            ext_u = apply_matrix_to_ring(M, p["rings"][0])
            holes_u = [apply_matrix_to_ring(M, hr) for hr in p["rings"][1:]]
            try:
                g = Polygon(ext_u, holes_u)
                if not g.is_valid:
                    g = shapely.make_valid(g)
            except Exception:
                continue
            g = G.to_multipolygon(g)
            if g is None or g.is_empty:
                continue

            # Clip to town boundary
            g = g.intersection(cousub_utm)
            g = G.to_multipolygon(g)
            if g is None or g.is_empty or g.area < 15.0:
                edge_dropped += 1
                continue

            # Drop accidental lake-body closures (> 65% inside main Portage Lake polygon and no verified tax-roll hit)
            if main_lake is not None and g.intersects(main_lake):
                w_frac = g.intersection(main_lake).area / max(1.0, g.area)
                if w_frac > 0.65 and not (verified and match_via in ("lot_exact", "lot+house")):
                    water_dropped += 1
                    continue

            # Subtract already-placed higher-priority polygons (strict zero-overlap!)
            if placed_geoms_utm:
                hits = [placed_geoms_utm[j] for j in placed_tree.query(g) if g.intersects(placed_geoms_utm[j])]
                if hits:
                    cut = unary_union(hits)
                    g = g.difference(cut)
                    g = drop_tiny_parts(g, min_part_m2=60.0 if is_base else 15.0)
                    g = strip_tiny_holes(g, min_hole_m2=25.0)
                    if g is None or g.is_empty:
                        continue
            else:
                g = strip_tiny_holes(g, min_hole_m2=25.0)
                if g is None:
                    continue

            min_final_m2 = 200.0 if is_base else 15.0
            if g.area < min_final_m2:
                edge_dropped += 1
                continue

            # Also skip base-sheet fragments where > 90% of a coarse base lot was covered by insets
            if is_base:
                orig_m2 = p["px_area"] * (georef_base[sheet]["m_per_px"] ** 2)
                if orig_m2 > 0 and g.area / orig_m2 < 0.08 and not po_ref:
                    continue

            # Match to 2026 commitment book
            matched_accts = []
            match_type = "unmatched"
            parent_key = None
            raw_u = (raw_txt or "").upper()
            if po_ref and po_ref in by_key:
                matched_accts = list(by_key[po_ref])
                match_type = "po_ref"
                parent_key = po_ref
            elif lot and f"{sheet}-{lot}" in by_key:
                parent_key = f"{sheet}-{lot}"
                matched_accts = list(by_key[parent_key])
                match_type = "exact" if verified else "loose"
            elif sheet in ("3", "6", "9") and "6-1" in by_key and g.area > 200000:
                matched_accts = list(by_key["6-1"])
                match_type = "po_ref"
                po_ref = "6-1"
                parent_key = "6-1"
            elif sheet == "7" and "7-1" in by_key and g.area > 1500000:
                matched_accts = list(by_key["7-1"])
                match_type = "exact"
                parent_key = "7-1"
                lot = lot or "1"
            # Deed book-page fallback from printed tax-map deed annotations (e.g. '4306-282', '3152-63', '3244-117')
            if not matched_accts and raw_u:
                for dm in re.finditer(r"\b(\d{3,5})-(\d{1,4})\b", raw_u):
                    dk = f"{dm.group(1)}-{dm.group(2)}"
                    if dk in by_deed:
                        # Prefer same-map account or P/O 1-5
                        same = [a for a in by_deed[dk] if a["map"] == sheet]
                        matched_accts = same if same else list(by_deed[dk])[:1]
                        match_type = "deed_ref"
                        if matched_accts and matched_accts[0]["canonical_keys"]:
                            parent_key = matched_accts[0]["canonical_keys"][0]
                            lot = lot or parent_key.partition("-")[2]
                        break
            # Named landmark fallbacks on Map 2 where label text names owner/road without lot number
            if not matched_accts and sheet == "2" and raw_u:
                if "PORTAGE WOOD" in raw_u and "2-1B" in by_key:
                    matched_accts = list(by_key["2-1B"])
                    parent_key, lot, match_type = "2-1B", "1B", "loose"
                elif "SEVEN ISLANDS" in raw_u and "2-1A" in by_key:
                    matched_accts = list(by_key["2-1A"])
                    parent_key, lot, match_type = "2-1A", "1A", "loose"
                elif "COUNTRY CLUB" in raw_u and "2-17" in by_key and g.area > 200000:
                    matched_accts = list(by_key["2-17"])
                    parent_key, lot, match_type = "2-17", "17", "loose"
                elif "TRAILER PARK" in raw_u and "2-13" in by_key:
                    matched_accts = list(by_key["2-13"])
                    parent_key, lot, match_type = "2-13", "13", "loose"

            # Attach any 'ON <lot>' improvement/lease accounts (e.g. Maine Woods Co. on 02-1A, Portage Hills CC on 02-17)
            if parent_key and parent_key in on_lot_by_parent:
                seen_accts = {a["account"] for a in matched_accts}
                for oa in on_lot_by_parent[parent_key]:
                    if oa["account"] not in seen_accts:
                        matched_accts.append(oa)
                        seen_accts.add(oa["account"])
            # Also attach 02-ON1-A (Maine Woods Co., $4.52M) directly if deed ref B3152P63 or 2-1A matched
            if sheet == "2" and ("PORTAGE WOOD" in raw_u or "4306-282" in raw_u) and "2-1B" in on_lot_by_parent:
                seen_accts = {a["account"] for a in matched_accts}
                for oa in on_lot_by_parent["2-1B"]:
                    if oa["account"] not in seen_accts:
                        matched_accts.append(oa)
            if sheet == "2" and ("SEVEN ISLANDS" in raw_u or "3152-63" in raw_u) and "2-1A" in on_lot_by_parent:
                seen_accts = {a["account"] for a in matched_accts}
                for oa in on_lot_by_parent["2-1A"]:
                    if oa["account"] not in seen_accts:
                        matched_accts.append(oa)

            placed_geoms_utm.append(g)
            # Rebuild STRtree periodically (fast for ~700 geoms!)
            placed_tree = STRtree(placed_geoms_utm)

            rec = {
                "sheet": sheet,
                "poly_id": int(p["id"]),
                "lot": lot or (f"P/O {po_ref}" if po_ref else None),
                "po_ref": po_ref,
                "raw_txt": raw_txt,
                "match_via": match_via,
                "match_type": match_type,
                "verified": verified,
                "matched_accts": matched_accts,
                "geom_utm": g,
            }
            candidates_all.append(rec)
            sheet_out.append(rec)

        print(f"  Merged map_{sheet:>3}: kept {len(sheet_out):3d} polys ({sum(r['geom_utm'].area for r in sheet_out)/4046.8564224:7.1f} ac)", flush=True)

    # Final safety pass: enforce STRICT pairwise zero overlap (> 0.5 m2 -> subtract from larger polygon!)
    # and clean WGS84 geometry!
    n = len(candidates_all)
    geoms_utm = [r["geom_utm"] for r in candidates_all]
    tree = STRtree(geoms_utm)
    for i in range(n):
        if geoms_utm[i] is None or geoms_utm[i].is_empty:
            continue
        for j in tree.query(geoms_utm[i]):
            if j <= i or geoms_utm[j] is None or geoms_utm[j].is_empty:
                continue
            inter = geoms_utm[i].intersection(geoms_utm[j])
            if not inter.is_empty and inter.area > 0.5:
                # Subtract from the larger polygon
                if geoms_utm[i].area >= geoms_utm[j].area:
                    geoms_utm[i] = strip_tiny_holes(drop_tiny_parts(geoms_utm[i].difference(geoms_utm[j]), 10.0), 25.0)
                else:
                    geoms_utm[j] = strip_tiny_holes(drop_tiny_parts(geoms_utm[j].difference(geoms_utm[i]), 10.0), 25.0)

    # Build final WGS84 geometries first, THEN enforce strict zero overlap IN WGS84
    # (prevents 1-3 m2 overlaps introduced by EPSG:26919 -> WGS84 set_precision snapping!)
    used_pids = Counter()
    pending = []
    for idx, rec in enumerate(candidates_all):
        g_utm = geoms_utm[idx]
        if g_utm is None or g_utm.is_empty or g_utm.area < 10.0:
            continue
        g_geo = G.clean_wgs84(G.to_geo(g_utm))
        g_geo = G.to_multipolygon(g_geo)
        if g_geo is None or g_geo.is_empty:
            continue
        pending.append((rec, g_geo))

    geo_list = [g for _, g in pending]
    gtree = STRtree(geo_list)
    for i in range(len(geo_list)):
        if geo_list[i] is None or geo_list[i].is_empty:
            continue
        for j in gtree.query(geo_list[i]):
            if j <= i or geo_list[j] is None or geo_list[j].is_empty:
                continue
            inter = geo_list[i].intersection(geo_list[j])
            if not inter.is_empty and G.geodesic_area_m2(inter) > 0.1:
                if G.geodesic_area_m2(geo_list[i]) >= G.geodesic_area_m2(geo_list[j]):
                    geo_list[i] = G.to_multipolygon(G.clean_wgs84(geo_list[i].difference(geo_list[j])))
                else:
                    geo_list[j] = G.to_multipolygon(G.clean_wgs84(geo_list[j].difference(geo_list[i])))

    final_feats = []
    by_sheet_feats = {}

    for (rec, _), g_geo in zip(pending, geo_list):
        if g_geo is None or g_geo.is_empty:
            continue
        calc_ac = round(G.geodesic_area_acres(g_geo), 3)
        if calc_ac < 0.002:
            continue

        sheet = rec["sheet"]
        lot = rec["lot"]
        if lot:
            base_pid = f"{sheet}-{lot.replace(' ', '')}"
        else:
            base_pid = f"{sheet}-u{rec['poly_id']}"
        used_pids[base_pid] += 1
        pid = base_pid if used_pids[base_pid] == 1 else f"{base_pid}-p{used_pids[base_pid]}"

        accts = rec["matched_accts"]
        prim = accts[0] if accts else None
        sec = [
            {
                "account": a["account"],
                "owner": a["owner"],
                "map_lot_raw": a["map_lot_raw"],
                "total_value": a["total_value"],
                "tax_amount": a["tax_amount"],
            }
            for a in accts[1:]
        ] if len(accts) > 1 else None

        taxacres = prim["taxacres"] if prim else None
        area_ratio = round(calc_ac / taxacres, 3) if (taxacres and taxacres > 0) else None

        props = {
            "parcelid": pid,
            "map": sheet,
            "lot": lot,
            "taxacres": taxacres,
            "calcacres": calc_ac,
            "area_ratio": area_ratio,
            "tax_roll_match": rec["match_type"],
            "tax_account": prim["account"] if prim else None,
            "map_lot_raw": prim["map_lot_raw"] if prim else None,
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
            "secondary_accounts": sec,
            "label_raw": rec["raw_txt"],
            "label_verified": rec["verified"],
            "source_page": 1,
            "source_url": C.SHEETS[sheet]["url"],
            "tax_roll_url": C.COMMITMENT_URL,
        }
        ft = {"type": "Feature", "properties": props, "geometry": mapping(g_geo)}
        final_feats.append(ft)
        by_sheet_feats.setdefault(sheet, []).append(ft)

    G.write_geojsonl(final_feats, C.PARCELS_GEOJSONL, ndigits=7)
    for sheet, sfeats in by_sheet_feats.items():
        G.write_geojsonl(sfeats, os.path.join(C.PARCELS_BY_SHEET_DIR, f"map_{sheet}.geojsonl"), ndigits=7)

    tot_ac = sum(f["properties"]["calcacres"] for f in final_feats)
    linked = sum(1 for f in final_feats if f["properties"]["tax_account"] is not None)
    print(f"\nWrote {len(final_feats)} parcels ({tot_ac:.1f} ac), {linked} linked to tax roll "
          f"(dropped water={water_dropped}, edge/tiny={edge_dropped})")


if __name__ == "__main__":
    main()
