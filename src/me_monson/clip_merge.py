"""Stage 2: clean official Monson ArcGIS parcel layer + join 2025 tax commitment book.

Input:
  * data/monson/raw/monson_parcels_2024.geojson (1,126 polygon features from
    Parcels2024/FeatureServer/1, EPSG:26847 native, downloaded in EPSG:4326)
  * data/monson/work/tax_roll_2025.json (1,064 accounts, exact $ reconciliation)
  * data/monson/reference/monson_boundary.geojson (TIGER town boundary, 31,401.55 ac)

Cleaning rules (all deterministic, zero manual vertex edits):
  1. Drop non-parcel Water (20), ROW (4), and unattributed Road (4) polygons;
     retain attributed Road OID 2862 (004-004, acct 82, Weyerhaeuser Co., 35.46 ac),
     Cemetery (3), Island (6), and Unknown (1) polygons so real tracts stay represented
     without leaving false holes.
  2. Repair invalid geometry (OID 2579, 008-038 nested shell wrapping 012-001) using
     shapely.make_valid so the 9.09 ac nested shell becomes a proper interior hole for
     012-001 instead of overlapping it.
  3. Normalize 3/4-segment map-lot codes and attach 16 TRIO secondary building-on-leased-land
     accounts (`-099`/`-098`/`-097`) to their parent parcel in `secondary_accounts` JSONB.
  4. Resolve minor boundary sliver overlaps in EPSG:26919 (and post-quantization WGS84)
     by subtracting intersections from the larger-area polygon.
  5. Interior-hole sliver guard: absorb microscopic digitizing-crack interior holes (<= 25 m²)
     into the adjacent parcel with the longest shared boundary; leave ponds/roads/gaps open.
  6. Join 2025 Real Estate Commitment Book by canonical_key; preserve 2024 GIS metadata on
     exempt Town/Federal/State/Cemetery/Utility/church/club GIS-only parcels.

Output:
  * output/monson/parcels.geojsonl
  * output/monson/sheets/mo<map>.geojsonl
"""
from __future__ import annotations
import json
import os
import re
from collections import defaultdict
from shapely import STRtree, make_valid
from shapely.geometry import Polygon, mapping, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G
from parse_tax_roll import normalize_monson_map_lot


HOLE_SLIVER_MAX_M2 = 25.0  # ~0.006 ac: absorb tiny digitizing cracks only
STACK_RATIO_MIN = 0.80


def _parse_float(val) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        v = float(s.replace(",", ""))
        return v if v > 0 else None
    except ValueError:
        return None


def _parse_int(val) -> int | None:
    if val is None:
        return None
    try:
        return int(round(float(val)))
    except (ValueError, TypeError):
        return None


def _clean_text(val) -> str | None:
    if val is None:
        return None
    s = re.sub(r"\s+", " ", str(val)).strip()
    return s if s else None


def _join_gis_owner(p: dict) -> str | None:
    parts = [_clean_text(p.get("OwnerName")), _clean_text(p.get("Owner"))]
    parts = [x for x in parts if x]
    return "; ".join(parts) if parts else None


def _join_gis_mail(p: dict) -> str | None:
    street = [_clean_text(p.get("Address")), _clean_text(p.get("Addr3ess_2")), _clean_text(p.get("Address3"))]
    street = [x for x in street if x]
    city = _clean_text(p.get("City"))
    state = _clean_text(p.get("State"))
    z = _clean_text(p.get("Zip"))
    csz = " ".join(x for x in (city, state, z) if x)
    if csz:
        street.append(csz)
    return ", ".join(street) if street else None


def _join_gis_deed(p: dict) -> str | None:
    parts = [_clean_text(p.get("Reference")), _clean_text(p.get("ReferenceTwo"))]
    parts = [x for x in parts if x]
    return " ".join(parts) if parts else None


def _acct_summary(rec: dict, relation: str) -> dict:
    return {
        "account": rec["account"],
        "owner": rec["owner"],
        "map_lot_raw": rec["map_lot_raw"],
        "unit": rec.get("unit"),
        "relation": relation,
        "land_value": rec["land_value"],
        "building_value": rec["building_value"],
        "exempt_value": rec["exempt_value"],
        "total_value": rec["total_value"],
        "tax_amount": rec["tax_amount"],
        "taxacres": rec["taxacres"],
        "deed_ref": rec["deed_ref"],
    }


def _absorb_sliver_holes(items: list[dict], max_m2: float = HOLE_SLIVER_MAX_M2) -> int:
    u = unary_union([it["geom_utm"] for it in items])
    polys = [u] if u.geom_type == "Polygon" else list(u.geoms)
    sliver_holes = []
    for poly in polys:
        for ring in poly.interiors:
            hp = Polygon(ring)
            if 0.01 < hp.area <= max_m2:
                sliver_holes.append(hp)
    if not sliver_holes:
        return 0

    tree = STRtree([it["geom_utm"] for it in items])
    absorbed = 0
    for hp in sliver_holes:
        hp_buf = hp.buffer(0.05)
        best_idx = None
        best_len = -1.0
        for j in tree.query(hp_buf):
            g = items[j]["geom_utm"]
            ln = g.boundary.intersection(hp.boundary.buffer(0.1)).length
            if ln > best_len:
                best_len = ln
                best_idx = j
        if best_idx is not None and best_len > 0:
            items[best_idx]["geom_utm"] = unary_union([items[best_idx]["geom_utm"], hp])
            absorbed += 1
    return absorbed


def _resolve_partial_overlaps(items: list[dict]) -> tuple[int, float]:
    resolved = 0
    total_removed_m2 = 0.0
    for _pass in range(4):
        tree = STRtree([it["geom_utm"] for it in items])
        changed = False
        for i in range(len(items)):
            gi = items[i]["geom_utm"]
            ai = gi.area
            for j in tree.query(gi):
                if j <= i:
                    continue
                gj = items[j]["geom_utm"]
                aj = gj.area
                inter = gi.intersection(gj)
                if inter.is_empty:
                    continue
                ia = inter.area
                if ia <= 0.01:
                    continue
                if ai >= aj:
                    ng = gi.difference(gj)
                    if not ng.is_empty and ng.area > 0:
                        items[i]["geom_utm"] = ng
                        gi = ng
                        ai = gi.area
                else:
                    ng = gj.difference(gi)
                    if not ng.is_empty and ng.area > 0:
                        items[j]["geom_utm"] = ng
                resolved += 1
                total_removed_m2 += ia
                changed = True
        if not changed:
            break
    return resolved, total_removed_m2


def run():
    C.ensure_dirs()
    fc = json.load(open(C.ARCGIS_GEOJSON))
    tax_roll = json.load(open(C.TAX_ROLL_JSON))

    by_ck = defaultdict(list)
    for r in tax_roll["records"]:
        if r["canonical_key"]:
            by_ck[r["canonical_key"]].append(r)

    raw_items = []
    dropped_water = 0
    dropped_row_road = 0
    repaired_geoms = 0
    special_seq: dict[str, int] = defaultdict(int)

    for f in fc["features"]:
        p = f["properties"]
        oid = p["OBJECTID_1"]
        ftype = _clean_text(p.get("TYPE")) or "Unknown"
        ml_raw = _clean_text(p.get("MapLot"))
        gis_acct = _parse_int(p.get("Account"))

        if ftype == "Water":
            dropped_water += 1
            continue
        if ftype == "ROW":
            dropped_row_road += 1
            continue
        if ftype == "Road" and gis_acct is None:
            dropped_row_road += 1
            continue

        # Repair in UTM BEFORE clean_wgs84 so nested shells (e.g. OID 2579 wrapping 012-001)
        # become proper interior holes rather than being dropped/filled by buffer(0).
        g_raw = shape(f["geometry"])
        if not g_raw.is_valid:
            g_raw = make_valid(g_raw)
            repaired_geoms += 1
        g_utm = G.to_utm(g_raw)
        if not g_utm.is_valid:
            g_utm = make_valid(g_utm)
            repaired_geoms += 1
        g_utm = G.to_multipolygon(g_utm)
        if g_utm is None or g_utm.is_empty:
            continue

        parsed = normalize_monson_map_lot(ml_raw)
        note = None
        if ftype == "Road" and gis_acct is not None:
            note = "GIS TYPE=Road but attributed to a taxed/deeded account; retained"

        if parsed:
            pid = parsed["canonical_key"]
            map_s = parsed["map"]
            lot_s = parsed["lot"]
            ck = parsed["canonical_key"]
        else:
            # Special non-lot features: 011-CEM, 007-UNK, 007-ISL (x2), 013-ISL (x3)
            m_pref = re.match(r"^0*(\d+)-([A-Z]+)$", ml_raw or "", re.I)
            if m_pref:
                map_s = str(int(m_pref.group(1)))
                tag = m_pref.group(2).upper()
                special_seq[(map_s, tag)] += 1
                seq = special_seq[(map_s, tag)]
                pid = f"{map_s}-{tag}" if tag in ("CEM", "UNK") else f"{map_s}-{tag}-{seq}"
                lot_s = pid.split("-", 1)[1]
            else:
                raise ValueError(f"Unparseable Monson MapLot OID={oid} TYPE={ftype}: {ml_raw!r}")
            ck = None
            note = f"GIS TYPE={ftype} polygon ({ml_raw}, no account)"

        if oid == 2579:
            note = "Repaired nested-shell MultiPolygon via make_valid (9.09 ac hole corresponds to parcel 012-001)"

        raw_items.append({
            "oid": oid,
            "ftype": ftype,
            "parcelid": pid,
            "map": map_s,
            "lot": lot_s,
            "canonical_key": ck,
            "gis_acct": gis_acct,
            "gis_owner": _join_gis_owner(p),
            "gis_mail": _join_gis_mail(p),
            "gis_addr": _clean_text(p.get("Location")),
            "gis_acres": _parse_float(p.get("Acreage")),
            "gis_land": _parse_int(p.get("LastYearLand")),
            "gis_bldg": _parse_int(p.get("LastYearBuilding")),
            "gis_total": _parse_int(p.get("LastYearTotal")),
            "gis_exempt": _parse_int(p.get("Exemption")),
            "gis_deed": _join_gis_deed(p),
            "label_raw": ml_raw,
            "geom_utm": g_utm,
            "note": note,
        })

    # Make sure special_seq IDs like 7-CEM stay unique if there had been multiples
    grouped = defaultdict(list)
    for it in raw_items:
        grouped[it["parcelid"]].append(it)
    items = []
    for pid, grp in grouped.items():
        if len(grp) == 1:
            items.append(grp[0])
        else:
            base = dict(grp[0])
            base["geom_utm"] = unary_union([x["geom_utm"] for x in grp])
            items.append(base)

    # Punch strictly contained child parcels out of parent polygons (safety guard)
    punched = 0
    tree = STRtree([it["geom_utm"] for it in items])
    for i in range(len(items)):
        gi = items[i]["geom_utm"]
        ai = gi.area
        for j in tree.query(gi):
            if j == i:
                continue
            gj = items[j]["geom_utm"]
            aj = gj.area
            if aj >= ai * 0.90:
                continue
            inter = gi.intersection(gj)
            if inter.is_empty:
                continue
            if inter.area / max(1e-9, aj) >= STACK_RATIO_MIN:
                ng = gi.difference(gj)
                if not ng.is_empty and ng.area > 0:
                    items[i]["geom_utm"] = ng
                    gi = ng
                    ai = gi.area
                    punched += 1
                    msg = f"Carved out contained parcel {items[j]['parcelid']}"
                    items[i]["note"] = f"{items[i]['note']}; {msg}" if items[i]["note"] else msg

    ov_resolved, ov_area_m2 = _resolve_partial_overlaps(items)
    holes_absorbed = _absorb_sliver_holes(items, max_m2=HOLE_SLIVER_MAX_M2)

    primary_accts: set[int] = set()
    all_linked_accts: set[int] = set()
    features = []
    by_map_feats: dict[str, list[dict]] = defaultdict(list)

    for it in items:
        mp = G.clean_wgs84(G.to_geo(it["geom_utm"]), grid_size=1e-8)
        if mp is None or mp.is_empty:
            continue
        calc_ac = G.geodesic_area_acres(mp)
        ck = it["canonical_key"]
        notes = [it["note"]] if it["note"] else []

        recs = list(by_ck.get(ck, [])) if ck else []
        match_kind = "unmatched"
        primary = None
        secondary = []

        if recs:
            recs.sort(key=lambda r: (
                0 if r["is_unit_only"] else 1,
                r["taxacres"] or 0.0,
                r["total_value"] or 0,
            ), reverse=True)
            primary = recs[0]
            match_kind = "exact"
            for r in recs[1:]:
                rel = "building_on_leased_land" if r["is_unit_only"] else "same_lot_account"
                secondary.append(_acct_summary(r, rel))

        if primary is not None:
            primary_accts.add(primary["account"])
            all_linked_accts.add(primary["account"])
            for sec in secondary:
                all_linked_accts.add(sec["account"])
            tax_ac = primary["taxacres"]
            owner = primary["owner"]
            mailing_addr = primary["mailing_addr"]
            situs = primary["situs_addr"] or it["gis_addr"]
            tax_acct = primary["account"]
            map_lot_raw = primary["map_lot_raw"] or it["label_raw"]
            land_val = primary["land_value"]
            bldg_val = primary["building_value"]
            exempt_val = primary["exempt_value"]
            total_val = primary["total_value"]
            tax_amt = primary["tax_amount"]
            exemptions = primary["exemptions"] or None
            deed_ref = primary["deed_ref"]
        else:
            ft = it["ftype"]
            if ft in ("Federal", "Town", "State", "Cemetery", "Utility") or (
                it["gis_exempt"] is not None and it["gis_total"] is not None and it["gis_exempt"] >= it["gis_total"] and it["gis_total"] > 0
            ):
                match_kind = "gis_only_exempt"
                notes.append(f"Not in 2025 RE commitment book (exempt {ft} parcel; 2024 GIS attributes retained)")
            elif ft in ("Island", "Unknown"):
                match_kind = "gis_only_unattributed"
            else:
                match_kind = "gis_only_unmatched"
                if it["gis_owner"]:
                    notes.append("Not in 2025 RE commitment book (2024 GIS attributes retained)")
            tax_ac = round(it["gis_acres"], 4) if it["gis_acres"] is not None else None
            owner = it["gis_owner"]
            mailing_addr = it["gis_mail"]
            situs = it["gis_addr"]
            tax_acct = None
            map_lot_raw = it["label_raw"]
            land_val = None
            bldg_val = None
            exempt_val = None
            total_val = None
            tax_amt = None
            exemptions = None
            deed_ref = it["gis_deed"]

        ratio = round(calc_ac / tax_ac, 4) if (tax_ac is not None and tax_ac > 0) else None
        props = {
            "parcelid": it["parcelid"],
            "map": it["map"],
            "lot": it["lot"],
            "gis_type": it["ftype"],
            "taxacres": tax_ac,
            "calcacres": round(calc_ac, 3),
            "area_ratio": ratio,
            "tax_roll_match": match_kind,
            "tax_account": tax_acct,
            "gis_account": it["gis_acct"],
            "map_lot_raw": map_lot_raw,
            "owner": owner,
            "mailing_addr": mailing_addr,
            "situs_addr": situs,
            "land_value": land_val,
            "building_value": bldg_val,
            "exempt_value": exempt_val,
            "total_value": total_val,
            "tax_amount": tax_amt,
            "exemptions": exemptions,
            "deed_ref": deed_ref,
            "secondary_accounts": secondary if secondary else None,
            "source_sheets": [f"mo{it['map']}"],
            "label_raw": it["label_raw"],
            "label_verified": True,
            "note": "; ".join(notes) if notes else None,
            "source_page": int(it["map"]) if it["map"].isdigit() else 0,
            "source_url": C.SOURCE_URL,
            "tax_roll_url": C.COMMITMENT_URL,
        }
        ft_obj = {"type": "Feature", "properties": props, "geometry": mapping(mp)}
        features.append(ft_obj)
        by_map_feats[it["map"]].append(ft_obj)

    # Final exact overlap guard in WGS84 after precision snapping
    geoms_ll = [shape(ft["geometry"]) for ft in features]
    final_ov_fixed = 0
    tree_ll = STRtree(geoms_ll)
    for i in range(len(geoms_ll)):
        gi = geoms_ll[i]
        ai = G.geodesic_area_m2(gi)
        for j in tree_ll.query(gi):
            if j <= i:
                continue
            gj = geoms_ll[j]
            aj = G.geodesic_area_m2(gj)
            inter = gi.intersection(gj)
            if inter.is_empty:
                continue
            ia = G.geodesic_area_m2(inter)
            if ia <= 0.1:
                continue
            if ai >= aj:
                ng = G.to_multipolygon(gi.difference(gj))
                if ng is not None:
                    gi = ng
                    geoms_ll[i] = ng
                    ai = G.geodesic_area_m2(ng)
                    features[i]["geometry"] = mapping(ng)
                    features[i]["properties"]["calcacres"] = round(G.geodesic_area_acres(ng), 3)
                    ta = features[i]["properties"]["taxacres"]
                    features[i]["properties"]["area_ratio"] = round(features[i]["properties"]["calcacres"] / ta, 4) if (ta and ta > 0) else None
                    final_ov_fixed += 1
            else:
                ng = G.to_multipolygon(gj.difference(gi))
                if ng is not None:
                    geoms_ll[j] = ng
                    features[j]["geometry"] = mapping(ng)
                    features[j]["properties"]["calcacres"] = round(G.geodesic_area_acres(ng), 3)
                    ta = features[j]["properties"]["taxacres"]
                    features[j]["properties"]["area_ratio"] = round(features[j]["properties"]["calcacres"] / ta, 4) if (ta and ta > 0) else None
                    final_ov_fixed += 1

    features.sort(key=lambda f: (
        int(f["properties"]["map"]) if f["properties"]["map"].isdigit() else 999,
        f["properties"]["parcelid"],
    ))
    G.write_geojsonl(features, C.PARCELS_GEOJSONL, ndigits=8)
    for mkey, mfeats in by_map_feats.items():
        mfeats.sort(key=lambda f: f["properties"]["parcelid"])
        G.write_geojsonl(mfeats, os.path.join(C.PARCELS_BY_SHEET_DIR, f"mo{mkey}.geojsonl"), ndigits=8)

    tot_ac = sum(f["properties"]["calcacres"] for f in features)
    print(
        f"Wrote {len(features)} features ({tot_ac:.2f} ac) -> {C.PARCELS_GEOJSONL}\n"
        f"  dropped_water={dropped_water}, dropped_row_road={dropped_row_road}, "
        f"repaired_geoms={repaired_geoms}, punched_contained={punched}, "
        f"sliver_overlaps_resolved={ov_resolved} ({ov_area_m2:.1f} m2), "
        f"wgs84_ov_fixed={final_ov_fixed}, sliver_holes_absorbed={holes_absorbed} (<= {HOLE_SLIVER_MAX_M2:.0f} m2)\n"
        f"  primary_accts={len(primary_accts)}, total_accts={len(all_linked_accts)}/{tax_roll['n_accounts']}"
    )


if __name__ == "__main__":
    run()
