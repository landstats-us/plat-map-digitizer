"""Stage 2: clean official Enfield ArcGIS parcel layer + join 2027 tax commitment book.

Input:
  * data/enfield/raw/enfield_parcels_2026.geojson (1,465 polygon features from
    Enfield_Parcels_2025/FeatureServer/0, titled "Enfield Parcels 2026")
  * data/enfield/work/tax_roll_2027.json (1,408 accounts, exact $ reconciliation)
  * data/enfield/reference/enfield_boundary.geojson (TIGER 2020 town boundary, 21,116.44 ac)

Cleaning rules (all deterministic, zero manual vertex edits):
  1. Repair invalid geometry (OID 808, 015-055-B self-intersection) via make_valid + buffer(0).
  2. Drop the 2 non-parcel ROAD ROW polygons (OID 1463, 1464); retain the 3 CEMETERY polygons
     (OID 801, 803, 1304) as CEMETERY-1..3 so they do not leave artificial holes.
  3. Collapse stacked `-ON`/`-0N`/`ON` secondary-account polygons (22 rows) and identical
     duplicate geometries (`003-002` x4, `019-028` x4, `018-034-00B` on `018-034`,
     and misjoined `OID 1416` `009-007` stacked on `005-040-B`). Retain every secondary
     tax-roll account in `secondary_accounts` JSONB (including `009-007` acct 1123 on `5-40B`).
  4. Punch strictly contained distinct child parcels out of parent polygons (`9-1` out of `9-2`;
     `5-5-1A` out of `5-5A`) so both parcels are preserved non-overlapping.
  5. Union disjoint multi-part polygons sharing the same canonical map-lot key
     (`9-3`, `12-1`, `5-30L`, `5-30J`, `3-1C`) into single MultiPolygon features.
  6. Resolve remaining minor boundary sliver overlaps (8 pairs, 1.0–136.0 m²) in EPSG:26919
     by subtracting the intersection from the larger-area polygon.
  7. Interior-hole sliver guard: absorb microscopic digitizing-crack interior holes (<= 25 m²)
     into the adjacent parcel with the longest shared boundary; leave real gaps/ponds/roads open.
  8. Join 2027 Real Estate Commitment Book by canonical_key, with account-number fallback
     (links acct 1304 SHERMAN HEIGHTS, LLC -> 002-021-A, whose book row omits map-lot).

Output:
  * output/enfield/parcels.geojsonl
  * output/enfield/sheets/en<map>.geojsonl
"""
from __future__ import annotations
import json
import os
import re
from collections import defaultdict
from shapely import STRtree
from shapely.geometry import Polygon, mapping, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G
from parse_tax_roll import normalize_enfield_map_lot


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
    """Assign tiny interior holes in the dissolved parcel union to the longest-bordering parcel."""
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
            inter = g.boundary.intersection(hp.boundary.buffer(0.1))
            ln = inter.length
            if ln > best_len:
                best_len = ln
                best_idx = j
        if best_idx is not None and best_len > 0:
            merged = unary_union([items[best_idx]["geom_utm"], hp])
            items[best_idx]["geom_utm"] = merged
            absorbed += 1
    return absorbed


def _resolve_partial_overlaps(items: list[dict]) -> tuple[int, float]:
    """Subtract any remaining overlap > 0.01 m² from the larger-area polygon (in UTM)."""
    resolved = 0
    total_removed_m2 = 0.0
    for _pass in range(3):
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
                # Subtract overlap from the larger polygon
                if ai >= aj:
                    new_g = gi.difference(gj)
                    if not new_g.is_empty and new_g.area > 0:
                        items[i]["geom_utm"] = new_g
                        gi = new_g
                        ai = gi.area
                else:
                    new_g = gj.difference(gi)
                    if not new_g.is_empty and new_g.area > 0:
                        items[j]["geom_utm"] = new_g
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

    by_acct = {r["account"]: r for r in tax_roll["records"]}
    by_ck = defaultdict(list)
    for r in tax_roll["records"]:
        if r["canonical_key"]:
            by_ck[r["canonical_key"]].append(r)

    # Track extra secondary accounts discovered from misjoined stacked GIS rows (e.g. 009-007 on 005-040-B)
    extra_secondary_by_ck: dict[str, list[dict]] = defaultdict(list)
    extra_notes_by_ck: dict[str, list[str]] = defaultdict(list)

    raw_items = []
    dropped_roads = 0
    dropped_stacks = 0
    cem_seq = 0

    for f in fc["features"]:
        p = f["properties"]
        oid = p["OBJECTID"]
        pid_raw = _clean_text(p.get("PID"))
        ml_raw = _clean_text(p.get("Map_Lot"))
        rn_raw = _clean_text(p.get("RecordNames"))
        gis_acct = _parse_int(p.get("Account_Number"))

        # Drop ROAD ROW strips
        if not pid_raw and (rn_raw or "").upper() == "ROAD":
            dropped_roads += 1
            continue

        g_ll = shape(f["geometry"])
        if not g_ll.is_valid:
            g_ll = g_ll.buffer(0)
        g_ll = G.clean_wgs84(g_ll)
        if g_ll is None or g_ll.is_empty:
            continue
        g_utm = G.to_utm(g_ll)
        if not g_utm.is_valid:
            g_utm = g_utm.buffer(0)

        if not pid_raw and (rn_raw or "").upper() == "CEMETERY":
            cem_seq += 1
            raw_items.append({
                "oid": oid,
                "parcelid": f"CEMETERY-{cem_seq}",
                "map": "CEMETERY",
                "lot": f"CEM-{cem_seq}",
                "canonical_key": None,
                "is_unit_only": False,
                "gis_acct": gis_acct,
                "gis_owner": _clean_text(p.get("Owner_s_Name")),
                "gis_addr": _clean_text(p.get("Address")),
                "gis_acres": _parse_float(p.get("Acreage")),
                "label_raw": "CEMETERY",
                "ml_raw_gis": ml_raw,
                "geom_utm": g_utm,
                "note": "Exempt cemetery polygon (no PID in town GIS)",
            })
            continue

        parsed = normalize_enfield_map_lot(pid_raw) or normalize_enfield_map_lot(ml_raw)
        if not parsed:
            raise ValueError(f"Unparseable Enfield PID/Map_Lot on OID={oid}: {pid_raw!r} / {ml_raw!r}")

        # Drop `-ON` / `-0N` / `ON` secondary building-on-leased-land polygons;
        # their 2027 tax-roll records attach to the parent parcel via canonical_key!
        if parsed["is_unit_only"]:
            dropped_stacks += 1
            continue

        # Special known GIS stack anomaly: OID 1416 carries PID=005-040-B, Map_Lot=009-007, Acct=1123
        if oid == 1416 and parsed["canonical_key"] == "5-40B" and gis_acct == 1123:
            rec_1123 = by_acct.get(1123)
            if rec_1123:
                extra_secondary_by_ck["5-40B"].append(
                    _acct_summary(rec_1123, "misjoined_gis_stack_009-007")
                )
                extra_notes_by_ck["5-40B"].append(
                    "GIS OID 1416 stacks acct 1123 (009-007, 0.17 ac Cold Stream Pond) onto 005-040-B; attached as secondary account"
                )
            dropped_stacks += 1
            continue

        # Special known GIS stack anomaly: OID 800 carries PID=018-034-00B, Acct=1525 (retired, not in 2027 book)
        if oid == 800 and gis_acct == 1525 and 1525 not in by_acct:
            extra_notes_by_ck["18-34"].append(
                "Dropped retired duplicate GIS OID 800 (018-034-00B, acct 1525 not in 2027 book)"
            )
            dropped_stacks += 1
            continue

        raw_items.append({
            "oid": oid,
            "parcelid": parsed["canonical_key"],
            "map": parsed["map"],
            "lot": parsed["lot"],
            "canonical_key": parsed["canonical_key"],
            "is_unit_only": False,
            "gis_acct": gis_acct,
            "gis_owner": _clean_text(p.get("Owner_s_Name")),
            "gis_addr": _clean_text(p.get("Address")),
            "gis_acres": _parse_float(p.get("Acreage")),
            "label_raw": pid_raw,
            "ml_raw_gis": ml_raw,
            "geom_utm": g_utm,
            "note": None,
        })

    # Union / collapse identical canonical_key polygons:
    # - Disjoint parts (e.g. 9-3, 12-1, 5-30L, 5-30J, 3-1C) become one MultiPolygon.
    # - Exact duplicates (e.g. 3-2 x4, 19-28 x4) collapse cleanly into one Polygon.
    grouped: dict[str, list[dict]] = defaultdict(list)
    for it in raw_items:
        grouped[it["parcelid"]].append(it)

    items = []
    for pid, grp in grouped.items():
        if len(grp) == 1:
            base = dict(grp[0])
            base["source_oids"] = [grp[0]["oid"]]
            items.append(base)
            continue

        # Sort so active/larger-acreage/2027-present row supplies fallback metadata
        grp.sort(key=lambda x: (
            1 if (x["gis_acct"] in by_acct) else 0,
            x["gis_acres"] or 0.0,
            x["geom_utm"].area,
        ), reverse=True)
        base = dict(grp[0])
        base["source_oids"] = sorted(x["oid"] for x in grp)
        base["geom_utm"] = unary_union([x["geom_utm"] for x in grp]).buffer(0)
        distinct_owners = {x["gis_owner"] for x in grp if x["gis_owner"]}
        if len(distinct_owners) > 1 and pid != "19-28":
            note_extra = f"Multi-part GIS union of {len(grp)} rows; GIS owners: {'; '.join(sorted(distinct_owners))}"
            base["note"] = f"{base['note']}; {note_extra}" if base["note"] else note_extra
        elif pid in ("3-2", "19-28"):
            dropped_stacks += len(grp) - 1
            note_extra = f"Collapsed {len(grp)} identical stacked GIS polygons"
            base["note"] = f"{base['note']}; {note_extra}" if base["note"] else note_extra
        items.append(base)

    # Punch strictly contained distinct child parcels out of parent polygons
    # (e.g. 9-1 inside 9-2, 5-5-1A inside 5-5A)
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
                new_gi = gi.difference(gj)
                if not new_gi.is_empty and new_gi.area > 0:
                    items[i]["geom_utm"] = new_gi
                    gi = new_gi
                    ai = gi.area
                    punched += 1
                    msg = f"Carved out contained parcel {items[j]['parcelid']}"
                    items[i]["note"] = f"{items[i]['note']}; {msg}" if items[i]["note"] else msg

    # Resolve remaining minor sliver overlaps (1.0 - 136.0 m²)
    ov_resolved, ov_area_m2 = _resolve_partial_overlaps(items)

    # Interior-hole sliver guard: absorb microscopic digitizing cracks (<= 25 m²)
    holes_absorbed = _absorb_sliver_holes(items, max_m2=HOLE_SLIVER_MAX_M2)

    # Convert back to cleaned WGS84 MultiPolygons and attach 2027 commitment book
    primary_accts: set[int] = set()
    all_linked_accts: set[int] = set()
    features = []
    by_map_feats: dict[str, list[dict]] = defaultdict(list)

    for it in items:
        mp = G.clean_wgs84(G.to_geo(it["geom_utm"]))
        if mp is None or mp.is_empty:
            continue
        calc_ac = G.geodesic_area_acres(mp)
        ck = it["canonical_key"]
        notes = []
        if it["note"]:
            notes.append(it["note"])
        if ck and ck in extra_notes_by_ck:
            notes.extend(extra_notes_by_ck[ck])

        # Match 2027 commitment book
        recs = list(by_ck.get(ck, [])) if ck else []
        match_kind = "unmatched"
        primary = None
        secondary = []

        if recs:
            match_kind = "exact"
            # Prefer non-unit-only land record with largest acreage / highest total value
            recs.sort(key=lambda r: (
                0 if r["is_unit_only"] else 1,
                r["taxacres"] or 0.0,
                r["total_value"] or 0,
            ), reverse=True)
            primary = recs[0]
            for r in recs[1:]:
                rel = "unit_on_land" if r["is_unit_only"] else "same_lot_account"
                secondary.append(_acct_summary(r, rel))
        elif it["gis_acct"] and it["gis_acct"] in by_acct:
            rec_fb = by_acct[it["gis_acct"]]
            if not rec_fb["canonical_key"]:
                match_kind = "account_fallback"
                primary = rec_fb
                notes.append("Matched 2027 commitment book by account number (book row omits map-lot)")

        if ck and ck in extra_secondary_by_ck:
            secondary.extend(extra_secondary_by_ck[ck])

        # Helpful domain notes for known Spring-2025 -> April-2026 splits
        if ck == "5-40B":
            notes.append("2027 book splits 47 ac into 5-40B (6 ac) and 5-40B1 (41 ac, acct 1799, not yet split in Spring 2025 GIS)")
        elif ck == "9-2":
            notes.append("2027 book splits 140 ac into 9-2 (130.5 ac) and 9-2A (9.5 ac, acct 1797, not yet split in Spring 2025 GIS)")

        if primary:
            primary_accts.add(primary["account"])
            all_linked_accts.add(primary["account"])
        for sec in secondary:
            all_linked_accts.add(sec["account"])

        if primary is not None:
            tax_ac = primary["taxacres"]
            owner = primary["owner"]
            situs = primary["situs_addr"] or it["gis_addr"]
            tax_acct = primary["account"]
            map_lot_raw = primary["map_lot_raw"] or it["label_raw"]
            mailing_addr = primary["mailing_addr"]
            land_val = primary["land_value"]
            bldg_val = primary["building_value"]
            exempt_val = primary["exempt_value"]
            total_val = primary["total_value"]
            tax_amt = primary["tax_amount"]
            exemptions = primary["exemptions"] or None
            deed_ref = primary["deed_ref"]
        else:
            # Exempt / retired / cemetery GIS-only parcel
            match_kind = "gis_only_exempt" if (it["gis_owner"] or it["map"] == "CEMETERY") else "unmatched"
            if match_kind == "gis_only_exempt" and it["map"] != "CEMETERY":
                notes.append("Not in 2027 RE commitment book (exempt municipal/state/church/nonprofit parcel)")
            tax_ac = round(it["gis_acres"], 4) if it["gis_acres"] is not None else None
            owner = it["gis_owner"]
            situs = it["gis_addr"]
            tax_acct = None
            map_lot_raw = it["ml_raw_gis"] or it["label_raw"]
            mailing_addr = None
            land_val = None
            bldg_val = None
            exempt_val = None
            total_val = None
            tax_amt = None
            exemptions = None
            deed_ref = None

        ratio = round(calc_ac / tax_ac, 4) if (tax_ac is not None and tax_ac > 0) else None
        props = {
            "parcelid": it["parcelid"],
            "map": it["map"],
            "lot": it["lot"],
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
            "source_sheets": [f"en{it['map']}"],
            "label_raw": it["label_raw"],
            "label_verified": True,
            "note": "; ".join(notes) if notes else None,
            "source_page": int(it["map"]) if it["map"].isdigit() else 0,
            "source_url": C.SOURCE_URL,
            "tax_roll_url": C.COMMITMENT_URL,
        }
        ft = {"type": "Feature", "properties": props, "geometry": mapping(mp)}
        features.append(ft)
        by_map_feats[it["map"]].append(ft)

    # Final exact overlap guard in WGS84 after precision snapping (eliminates any ~1-2 m² rounding overlap)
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
                    final_ov_fixed += 1
            else:
                ng = G.to_multipolygon(gj.difference(gi))
                if ng is not None:
                    geoms_ll[j] = ng
                    features[j]["geometry"] = mapping(ng)
                    features[j]["properties"]["calcacres"] = round(G.geodesic_area_acres(ng), 3)
                    final_ov_fixed += 1

    features.sort(key=lambda f: (
        int(f["properties"]["map"]) if f["properties"]["map"].isdigit() else 999,
        f["properties"]["parcelid"],
    ))
    G.write_geojsonl(features, C.PARCELS_GEOJSONL, ndigits=8)
    for mkey, mfeats in by_map_feats.items():
        mfeats.sort(key=lambda f: f["properties"]["parcelid"])
        G.write_geojsonl(mfeats, os.path.join(C.PARCELS_BY_SHEET_DIR, f"en{mkey}.geojsonl"), ndigits=8)

    tot_ac = sum(f["properties"]["calcacres"] for f in features)
    print(
        f"Wrote {len(features)} features ({tot_ac:.2f} ac) -> {C.PARCELS_GEOJSONL}\n"
        f"  dropped_roads={dropped_roads}, collapsed_stacks={dropped_stacks}, "
        f"punched_contained={punched}, sliver_overlaps_resolved={ov_resolved} ({ov_area_m2:.1f} m2), "
        f"wgs84_ov_fixed={final_ov_fixed}, sliver_holes_absorbed={holes_absorbed} (<= {HOLE_SLIVER_MAX_M2:.0f} m2)\n"
        f"  primary_accts={len(primary_accts)}, total_accts={len(all_linked_accts)}/{tax_roll['n_accounts']}"
    )


if __name__ == "__main__":
    run()
