"""Stage 2: clean official Otis, ME ArcGIS parcel layer + reconcile 2027 commitment book.

Input:
  * data/otis/raw/otis_parcels_raw.geojson (1,101 features from
    otis_parcel_2025_Final/FeatureServer/0, titled "otis_parcel_2026_Final",
    modified 2026-11-19 by TownofOtis)
  * data/otis/work/tax_roll_2027.json (1,040 accounts, exact $ reconciliation
    against 2027 Real Estate Tax Commitment Book PDF, printed 2026-10-29)
  * data/otis/reference/otis_boundary.geojson (TIGER town boundary, 18,290.44 ac)

Cleaning & reconciliation rules (all deterministic, zero hardcoded OIDs):
  1. Drop the 1 null-geometry empty row (OID 802).
  2. Drop 29 unlabeled no-Account sliver/ROW/pond-island polygons (14 completely
     inside attributed parcels, 12 thin ROW/edge slivers, 3 tiny Burnt Pond
     islands); retain the 4 labeled `Common` polygons (`0U7-051-000`, `U05`
     COMMON x2, `U03` Common) as unmatched common-land parcels.
  3. Repair invalid raw geometries (7 polygons) via `make_valid` + `buffer(0)` in
     EPSG:26919.
  4. Resolve canonical parcel key using `MAP_BK_LOT` first when it matches a
     known 2027 tax-roll key (fixes 4 GIS table-join errors automatically:
     `0U6-008-001` -> acct 1113, `0R5-002-002` -> acct 1114, `0R5-002-007` ->
     acct 1115, and `0R3-009-000` 106-ac part -> R03-009 acct 849 instead of
     R03-003 acct 805); otherwise fall back to `Map_Lot`.
  5. Collapse the 17 alpha-suffixed stacked secondary-account polygons
     (`R06-005B`, `R10-025A`, `R10-034.2A`, `R11-001A`, `R11-003A`,
     `U01-030A/B/C`, `U01-033A`, `U02-037A`, `U02-046A/B/C/D`, `U03-007A/B`,
     `U05-005A`) onto their base parcel's `secondary_accounts` JSONB array so
     every account and tax dollar is preserved with zero stacked overlaps.
  6. Union disjoint multi-part polygons sharing the same canonical key
     (e.g., Versant Power `R11-100` x7, `U01-020` x4, `R03-009` x2, `R11-003` x2,
     `R12-013.6` x2, `U09-110` x2) into single MultiPolygon features.
  7. Retain all 14 tax-exempt GIS-only accounts (13 Town of Otis + Otis Baptist
     Church; $6,756,700 exempt value, $0 taxable) that are omitted from the
     taxable Commitment Book.
  8. Resolve all remaining overlaps > 0.01 m² in EPSG:26919 by subtracting the
     intersection from the larger-area polygon (preserves smaller subdivided
     lots inside un-updated parent tracts, e.g., `R12-013.7` and `R12-013.6`
     inside `R12-026`, `R03-001.1` inside `R03-001`, `U04-033` inside `R04-005`).
  9. Absorb microscopic interior-hole digitizing cracks (<= 25 m²) into the
     longest-bordering parcel; leave real ponds, roads, and gaps open.

Output:
  * output/otis/parcels.geojsonl
  * output/otis/sheets/<map>.geojsonl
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
from parse_tax_roll import parse_otis_map_lot

HOLE_SLIVER_MAX_M2 = 25.0


def _clean_text(val) -> str | None:
    if val is None:
        return None
    s = re.sub(r"\s+", " ", str(val)).strip()
    return s if s else None


def _parse_int(val) -> int | None:
    if val is None:
        return None
    try:
        return int(round(float(val)))
    except (ValueError, TypeError):
        return None


def _parse_float(val) -> float | None:
    if val is None:
        return None
    try:
        v = float(val)
        return v if v > 0 else None
    except (ValueError, TypeError):
        return None


def _format_gis_mailing(p: dict) -> str | None:
    parts = []
    for k in ("Address_1", "Address_2"):
        v = _clean_text(p.get(k))
        if v:
            parts.append(v)
    city = _clean_text(p.get("City"))
    state = _clean_text(p.get("State"))
    zip_v = _parse_int(p.get("Zip"))
    plus4 = _clean_text(p.get("Plus_4"))
    csz = ""
    if city:
        csz += city
    if state:
        csz += f", {state}" if csz else state
    if zip_v is not None:
        z = f"{zip_v:05d}"
        if plus4:
            z = f"{z}-{plus4}"
        csz += f" {z}" if csz else z
    if csz:
        parts.append(csz)
    return ", ".join(parts) if parts else None


def _format_gis_situs(p: dict) -> str | None:
    num = _parse_int(p.get("Number"))
    loc = _clean_text(p.get("Location"))
    if num and loc:
        return f"{num} {loc}"
    return loc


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


def _resolve_overlaps(items: list[dict], tol_m2: float = 0.01) -> tuple[int, float]:
    resolved = 0
    total_removed_m2 = 0.0
    for _pass in range(5):
        tree = STRtree([it["geom_utm"] for it in items])
        changed = False
        for i in range(len(items)):
            gi = items[i]["geom_utm"]
            if gi is None or gi.is_empty:
                continue
            ai = gi.area
            for j in tree.query(gi):
                if j <= i:
                    continue
                gj = items[j]["geom_utm"]
                if gj is None or gj.is_empty:
                    continue
                aj = gj.area
                inter = gi.intersection(gj)
                if inter.is_empty or inter.area <= tol_m2:
                    continue
                ia = inter.area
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


def run() -> None:
    C.ensure_dirs()
    fc = json.load(open(C.ARCGIS_GEOJSON))
    tax_roll = json.load(open(C.TAX_ROLL_JSON))

    by_ck: dict[str, dict] = {}
    for r in tax_roll["records"]:
        if r["canonical_key"]:
            by_ck[r["canonical_key"]] = r

    # Track stats
    dropped_null_geom = 0
    dropped_unlabeled = 0
    repaired_raw = 0
    reassigned_via_mbl = []
    stacked_alpha_features = []

    grouped_polys: dict[str, list[dict]] = defaultdict(list)
    common_items: list[dict] = []
    common_seq: dict[str, int] = defaultdict(int)

    for f in fc["features"]:
        p = f["properties"]
        oid = p["OBJECTID"]
        geom_raw = f.get("geometry")
        if not geom_raw:
            dropped_null_geom += 1
            continue

        acct_gis = _parse_int(p.get("Account"))
        mbl_raw = _clean_text(p.get("MAP_BK_LOT"))
        ml_raw = _clean_text(p.get("Map_Lot"))
        lbl_raw = _clean_text(p.get("Label"))
        map_raw = _clean_text(p.get("Map"))

        g_ll = shape(geom_raw)
        g_utm = G.to_utm(g_ll)
        if not g_utm.is_valid:
            g_utm = g_utm.buffer(0)
            repaired_raw += 1
        g_utm = G.to_multipolygon(g_utm)
        if g_utm is None or g_utm.is_empty:
            dropped_null_geom += 1
            continue

        if acct_gis is None:
            is_common = (
                (mbl_raw or "").upper() == "COMMON"
                or "COMMON" in (lbl_raw or "").upper()
            )
            if not is_common:
                dropped_unlabeled += 1
                continue
            mp_parsed = parse_otis_map_lot(mbl_raw)
            if mp_parsed:
                pid = mp_parsed["canonical_key"]
                map_s = mp_parsed["map"]
                lot_s = mp_parsed["lot"]
            else:
                ms = parse_otis_map_lot(f"{map_raw}-001")
                map_s = ms["map"] if ms else (map_raw or "UNK")
                common_seq[map_s] += 1
                pid = f"{map_s}-COMMON-{common_seq[map_s]}"
                lot_s = f"COMMON-{common_seq[map_s]}"
            common_items.append({
                "parcelid": pid,
                "map": map_s,
                "lot": lot_s,
                "geom_utm": g_utm,
                "label_raw": lbl_raw or mbl_raw,
                "mbl_raw": mbl_raw,
                "oids": [oid],
                "note": "Unassessed common-land polygon (no Account in town GIS or 2027 tax roll)",
            })
            continue

        mbl_parsed = parse_otis_map_lot(mbl_raw)
        ml_parsed = parse_otis_map_lot(ml_raw)

        # Prefer MAP_BK_LOT when it matches a 2027 commitment-book canonical key
        # (fixes GIS table-join mismatches such as 0U6-008-001, 0R5-002-002, 0R5-002-007, 0R3-009-000).
        chosen = None
        if mbl_parsed and mbl_parsed["canonical_key"] in by_ck:
            chosen = mbl_parsed
            if ml_parsed and ml_parsed["canonical_key"] != mbl_parsed["canonical_key"]:
                reassigned_via_mbl.append(
                    (oid, mbl_raw, ml_raw, acct_gis, by_ck[mbl_parsed["canonical_key"]]["account"])
                )
        elif ml_parsed:
            chosen = ml_parsed
        elif mbl_parsed:
            chosen = mbl_parsed
        else:
            raise ValueError(
                f"Unparseable Otis key on OID={oid}: MAP_BK_LOT={mbl_raw!r}, Map_Lot={ml_raw!r}"
            )

        if chosen["is_alpha_unit"]:
            stacked_alpha_features.append({
                "oid": oid,
                "base_key": chosen["base_key"],
                "canonical_key": chosen["canonical_key"],
                "gis_account": acct_gis,
                "props": p,
            })
            continue

        grouped_polys[chosen["canonical_key"]].append({
            "oid": oid,
            "parsed": chosen,
            "gis_account": acct_gis,
            "props": p,
            "geom_utm": g_utm,
            "label_raw": lbl_raw,
            "mbl_raw": mbl_raw,
        })

    # Attach stacked alpha-suffixed accounts onto base parcels
    secondary_by_ck: dict[str, list[dict]] = defaultdict(list)
    notes_by_ck: dict[str, list[str]] = defaultdict(list)
    for sf in stacked_alpha_features:
        bkey = sf["base_key"]
        ck = sf["canonical_key"]
        if bkey not in grouped_polys:
            raise RuntimeError(f"Alpha-suffix parcel {ck} (OID={sf['oid']}) has no base polygon {bkey}")
        rec = by_ck.get(ck)
        if rec:
            secondary_by_ck[bkey].append(_acct_summary(rec, "stacked_alpha_unit"))
            notes_by_ck[bkey].append(
                f"Stacked secondary account {rec['account']} ({ck}: {rec['owner']}, "
                f"${rec['total_value']:,}) attached to base polygon"
            )
        else:
            notes_by_ck[bkey].append(
                f"Stacked GIS alpha feature {ck} (OID={sf['oid']}, acct={sf['gis_account']}) had no 2027 book match"
            )

    # Also check if any non-alpha 2027 commitment-book account was not matched yet
    attached_accts = set()
    for ck in grouped_polys:
        if ck in by_ck:
            attached_accts.add(by_ck[ck]["account"])
    for bkey, secs in secondary_by_ck.items():
        for s in secs:
            attached_accts.add(s["account"])
    missing_accts = [r for r in tax_roll["records"] if r["account"] not in attached_accts]
    if missing_accts:
        print(f"WARNING: {len(missing_accts)} 2027 commitment-book accounts unattached: {missing_accts}")

    # Build unified parcel items (union multi-part polygons sharing the same canonical key)
    items: list[dict] = []
    unioned_groups = 0
    for ck, group in sorted(grouped_polys.items()):
        if len(group) > 1:
            unioned_groups += 1
            geom_u = G.to_multipolygon(unary_union([g["geom_utm"] for g in group]))
        else:
            geom_u = group[0]["geom_utm"]

        # Choose representative row (prefer matching tax-roll account, else largest area)
        pdf_rec = by_ck.get(ck)
        rep = max(
            group,
            key=lambda g: (
                1 if (pdf_rec and g["gis_account"] == pdf_rec["account"]) else 0,
                g["geom_utm"].area,
            ),
        )
        p = rep["props"]
        parsed = rep["parsed"]
        oids = sorted(g["oid"] for g in group)
        notes = list(notes_by_ck.get(ck, []))
        if len(group) > 1:
            notes.append(f"Unioned {len(group)} GIS parts (OIDs={','.join(map(str, oids))})")
        if any(r[4] == (pdf_rec["account"] if pdf_rec else -1) for r in reassigned_via_mbl):
            matched_r = [r for r in reassigned_via_mbl if r[4] == pdf_rec["account"]]
            for oid_r, mbl_r, ml_r, old_a, new_a in matched_r:
                notes.append(
                    f"Reassigned OID {oid_r} via MAP_BK_LOT={mbl_r} (GIS Map_Lot={ml_r}, acct {old_a} -> 2027 acct {new_a})"
                )

        if pdf_rec:
            # Verify whether GIS values agree with 2027 PDF (exact match expected on common accounts)
            gis_land = _parse_int(p.get("Land_Val"))
            gis_bldg = _parse_int(p.get("Bldg_Val"))
            gis_ex = _parse_int(p.get("Exempt"))
            gis_taxable = _parse_int(p.get("Taxable"))
            match_kind = "exact"
            if rep["gis_account"] != pdf_rec["account"]:
                match_kind = "map_bk_lot_reassigned"
            items.append({
                "parcelid": ck,
                "map": parsed["map"],
                "lot": parsed["lot"],
                "geom_utm": geom_u,
                "taxacres": pdf_rec["taxacres"],
                "tax_roll_match": match_kind,
                "tax_account": pdf_rec["account"],
                "gis_account": rep["gis_account"],
                "map_lot_raw": pdf_rec["map_lot_raw"],
                "owner": pdf_rec["owner"],
                "mailing_addr": pdf_rec["mailing_addr"],
                "situs_addr": pdf_rec["situs_addr"],
                "land_value": pdf_rec["land_value"],
                "building_value": pdf_rec["building_value"],
                "exempt_value": pdf_rec["exempt_value"],
                "total_value": pdf_rec["total_value"],  # taxable assessment = land + bldg - exempt
                "tax_amount": pdf_rec["tax_amount"],
                "exemptions": pdf_rec["exemptions"],
                "deed_ref": pdf_rec["deed_ref"],
                "secondary_accounts": secondary_by_ck.get(ck) or None,
                "label_raw": rep["label_raw"] or rep["mbl_raw"],
                "label_verified": True,
                "note": "; ".join(notes) if notes else None,
                "source_url": C.FEATURESERVER_URL,
                "tax_roll_url": C.COMMITMENT_URL,
                "oids": oids,
                "gis_pdf_mismatch": (
                    rep["gis_account"] == pdf_rec["account"]
                    and (
                        gis_land != pdf_rec["land_value"]
                        or gis_bldg != pdf_rec["building_value"]
                        or gis_ex != pdf_rec["exempt_value"]
                        or gis_taxable != pdf_rec["total_value"]
                    )
                ),
            })
        else:
            # Tax-exempt GIS-only account (Town of Otis / Otis Baptist Church)
            land_v = _parse_int(p.get("Land_Val")) or 0
            bldg_v = _parse_int(p.get("Bldg_Val")) or 0
            ex_v = _parse_int(p.get("Exempt")) or 0
            taxable_v = _parse_int(p.get("Taxable"))
            if taxable_v is None:
                taxable_v = max(0, land_v + bldg_v - ex_v)
            notes.append("GIS-only tax-exempt property (omitted from taxable 2027 commitment book)")
            items.append({
                "parcelid": ck,
                "map": parsed["map"],
                "lot": parsed["lot"],
                "geom_utm": geom_u,
                "taxacres": _parse_float(p.get("Acres")),
                "tax_roll_match": "exempt_gis_only",
                "tax_account": None,
                "gis_account": rep["gis_account"],
                "map_lot_raw": _clean_text(p.get("Map_Lot")) or rep["mbl_raw"],
                "owner": _clean_text(p.get("Name")),
                "mailing_addr": _format_gis_mailing(p),
                "situs_addr": _format_gis_situs(p),
                "land_value": land_v,
                "building_value": bldg_v,
                "exempt_value": ex_v,
                "total_value": taxable_v,
                "tax_amount": 0.0,
                "exemptions": ["EXEMPT (GIS-only)"] if ex_v > 0 else None,
                "deed_ref": _clean_text(p.get("Book_Page")) or _clean_text(p.get("Ref_1")),
                "secondary_accounts": secondary_by_ck.get(ck) or None,
                "label_raw": rep["label_raw"] or rep["mbl_raw"],
                "label_verified": True,
                "note": "; ".join(notes),
                "source_url": C.FEATURESERVER_URL,
                "tax_roll_url": None,
                "oids": oids,
                "gis_pdf_mismatch": False,
            })

    # Add 4 labeled common-land polygons
    for ci in common_items:
        items.append({
            "parcelid": ci["parcelid"],
            "map": ci["map"],
            "lot": ci["lot"],
            "geom_utm": ci["geom_utm"],
            "taxacres": None,
            "tax_roll_match": "unmatched",
            "tax_account": None,
            "gis_account": None,
            "map_lot_raw": ci["mbl_raw"],
            "owner": None,
            "mailing_addr": None,
            "situs_addr": None,
            "land_value": None,
            "building_value": None,
            "exempt_value": None,
            "total_value": None,
            "tax_amount": None,
            "exemptions": None,
            "deed_ref": None,
            "secondary_accounts": None,
            "label_raw": ci["label_raw"],
            "label_verified": False,
            "note": ci["note"],
            "source_url": C.FEATURESERVER_URL,
            "tax_roll_url": None,
            "oids": ci["oids"],
            "gis_pdf_mismatch": False,
        })

    # Sort deterministically by (source_page, parcelid)
    items.sort(key=lambda it: (C.sheet_page(it["map"]), it["parcelid"]))

    # Resolve overlaps > 0.01 m² and absorb tiny interior-hole cracks (<= 25 m²)
    ov_resolved, ov_area = _resolve_overlaps(items, tol_m2=0.005)
    holes_absorbed = _absorb_sliver_holes(items, max_m2=HOLE_SLIVER_MAX_M2)
    # Re-run tiny overlap cleanup after hole absorption
    ov_resolved2, ov_area2 = _resolve_overlaps(items, tol_m2=0.005)
    holes_absorbed2 = _absorb_sliver_holes(items, max_m2=HOLE_SLIVER_MAX_M2)
    holes_absorbed += holes_absorbed2
    ov_resolved3, ov_area3 = _resolve_overlaps(items, tol_m2=0.005)
    ov_resolved2 += ov_resolved3
    ov_area2 += ov_area3

    # Re-resolve any sub-centimeter edge slivers and drop degenerate micro-rings
    def _strip_slivers(g, min_area: float = 0.01):
        mp = G.to_multipolygon(g)
        if mp is None:
            return None
        parts = [p for p in mp.geoms if p.area >= min_area]
        return G.to_multipolygon(unary_union(parts)) if parts else None

    for it in items:
        it["geom_utm"] = _strip_slivers(it["geom_utm"]) or it["geom_utm"]

    # Convert back to EPSG:4326, clean precision, compute geodesic acres
    features = []
    by_sheet = defaultdict(list)
    for it in items:
        g_u = G.to_multipolygon(it["geom_utm"])
        if g_u is None or g_u.is_empty:
            continue
        if not g_u.is_valid:
            g_u = G.to_multipolygon(g_u.buffer(0))
        g_ll = G.to_geo(g_u)
        g_ll = G.clean_wgs84(g_ll)
        g_ll = G.to_multipolygon(g_ll)
        if g_ll is None or g_ll.is_empty:
            continue

        calc_ac = round(G.geodesic_area_acres(g_ll), 4)
        tax_ac = it["taxacres"]
        sec_ac = sum(
            (s.get("taxacres") or 0.0) for s in (it["secondary_accounts"] or [])
        )
        eff_tax_ac = (tax_ac or 0.0) + sec_ac if (tax_ac is not None or sec_ac > 0) else None
        area_ratio = (
            round(calc_ac / eff_tax_ac, 4)
            if (eff_tax_ac is not None and eff_tax_ac > 0)
            else None
        )

        props = {
            "parcelid": it["parcelid"],
            "map": it["map"],
            "lot": it["lot"],
            "taxacres": tax_ac,
            "calcacres": calc_ac,
            "area_ratio": area_ratio,
            "tax_roll_match": it["tax_roll_match"],
            "tax_account": it["tax_account"],
            "gis_account": it["gis_account"],
            "map_lot_raw": it["map_lot_raw"],
            "owner": it["owner"],
            "mailing_addr": it["mailing_addr"],
            "situs_addr": it["situs_addr"],
            "land_value": it["land_value"],
            "building_value": it["building_value"],
            "exempt_value": it["exempt_value"],
            "total_value": it["total_value"],
            "tax_amount": it["tax_amount"],
            "exemptions": it["exemptions"],
            "deed_ref": it["deed_ref"],
            "secondary_accounts": it["secondary_accounts"],
            "source_sheets": [it["map"]],
            "label_raw": it["label_raw"],
            "label_verified": it["label_verified"],
            "note": it["note"],
            "source_page": C.sheet_page(it["map"]),
            "source_url": it["source_url"],
            "tax_roll_url": it["tax_roll_url"],
        }
        ft = {"type": "Feature", "properties": props, "geometry": mapping(g_ll)}
        features.append(ft)
        by_sheet[it["map"]].append(ft)

    G.write_geojsonl(features, C.PARCELS_GEOJSONL, ndigits=9)
    for sheet, sfeats in sorted(by_sheet.items()):
        G.write_geojsonl(
            sfeats,
            os.path.join(C.PARCELS_BY_SHEET_DIR, f"{sheet.lower()}.geojsonl"),
            ndigits=9,
        )

    mismatches = sum(1 for it in items if it.get("gis_pdf_mismatch"))
    print(f"Raw features:           {len(fc['features'])}")
    print(f"Dropped null geom:      {dropped_null_geom}")
    print(f"Dropped unlabeled:      {dropped_unlabeled}")
    print(f"Repaired raw invalid:   {repaired_raw}")
    print(f"Reassigned MAP_BK_LOT:  {len(reassigned_via_mbl)} {reassigned_via_mbl}")
    print(f"Stacked alpha attached: {len(stacked_alpha_features)}")
    print(f"Multi-part unions:      {unioned_groups}")
    print(f"Common polygons kept:   {len(common_items)}")
    print(f"Overlaps resolved:      {ov_resolved + ov_resolved2} ({ov_area + ov_area2:.2f} m²)")
    print(f"Tiny holes absorbed:    {holes_absorbed} (<= {HOLE_SLIVER_MAX_M2} m²)")
    print(f"GIS vs PDF val diffs:   {mismatches}")
    print(f"Output features:        {len(features)} across {len(by_sheet)} sheets -> {C.PARCELS_GEOJSONL}")


if __name__ == "__main__":
    run()
