"""Build the authoritative 2026 Pittston, ME parcel layer from the Town's
official 2026.04.01 GIS GeoPackage (Parcel_Poly2026.gpkg, EPSG:26848) joined
to the FY2027 Real Estate Tax Commitment Book (Tax Date April 1, 2026;
Commitment Date August 5, 2026; 1,743 accounts; reconciled to $0.00).

Why this replaces PDF vector extraction:
  Pittston's official Google Drive publishes the exact QGIS GeoPackage that
  Eastern Mapping Services used to export the 2026.04.01 Tax Map PDFs
  (Parcel_Poly2026.gpkg last_change = 2026-09-29T13:45:33Z; PDFs printed
  2026-09-30). Using the source GeoPackage eliminates PDF stitch offsets,
  outlined-label OCR noise, and cross-sheet duplication, landing 99.99% inside
  the TIGER county subdivision boundary.

Cleaning & reconciliation steps (all verified against the FY2027 roll and
Parcel_Centroids_Acreage.gpkg / Parcel_Poly_Cleaned251118.gpkg):
  1. Filter PType == 'Parcel' (excludes 2 Road ROW, 15 Water, 11 Cemetery).
  2. Drop 4 verified GIS editing artifacts (duplicate pasted R-6/18-II-1 fid=1672,
     zero-area R-4/8 fid=1694 & R-10/39 fid=1712, 0.88 m2 sliver fid=1619).
  3. Repair 2 self-intersections (R-12/59 fid=911, U-13/17 fid=1310) with
     make_valid, retaining Polygon parts only.
  4. Disambiguate 6 duplicate MapLot polygons whose suffix letter was stale in
     the GIS (verified by acreage against FY2027 commitment book).
  5. Union 2 genuine multipart same-MapLot pairs (U-25/4, R-13/36A) and 11
     combined '&' multi-lot tax accounts so each parcel row is unique (1:1).
  6. Reconcile R-2/2-3A (38.36 ac = 2025 R-2/2-3 33.92 ac + R-2/3 4.44 ac) with
     FY2027 account R02-003 (40.0 ac).
  7. Trim 3 tiny (~1-2 m2) boundary overlap slivers on R-12/53-1 & R-12/55-*
     in EPSG:26919 so overlaps > 1 m2 == 0 and invalid geoms == 0.
  8. Join FY2027 commitment accounts (including Roman-numeral subdivisions
     R-6/18-II-* & R-6/18-III-*, and attaching MHP / '-ON' / '-SOLAR ON'
     accounts as secondary_accounts JSONB on their parent parcel).

Outputs:
  output/pittston/parcels.geojsonl
  output/pittston/area_reconciliation.csv
  qa/pittston/validation_report.json
"""
from __future__ import annotations
import csv
import json
import os
import re
from collections import defaultdict
import numpy as np
from osgeo import ogr, osr
from pyproj import Geod
from shapely import wkb
from shapely.geometry import Polygon, MultiPolygon, mapping, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely.validation import make_valid
import config as C

ogr.UseExceptions()
osr.UseExceptions()

GPKG_PATH = os.path.join(C.DATA_DIR, "gis_2026", "Parcel_Poly2026.gpkg")
ROLL_PATH = os.path.join(C.DATA_DIR, "tax_roll", "fy2027_re_accounts.json")
OUT_GEOJSONL = os.path.join(C.OUTPUT_DIR, "parcels.geojsonl")
OUT_AREA_CSV = os.path.join(C.OUTPUT_DIR, "area_reconciliation.csv")
OUT_REPORT = os.path.join(C.QA_DIR, "validation_report.json")

GIS_SOURCE_URL = "https://drive.google.com/file/d/1JlNJgDEUWemcs2maLQL1ojwOQEQ7sZPz/view?usp=drive_web"
ROLL_SOURCE_URL = "https://drive.google.com/file/d/1q_qf9VfUbuujD9fLNIwgMYBvZwtoQIg2/view?usp=drive_web"

GEOD = Geod(ellps="GRS80")
M2_PER_ACRE = 4046.8564224

# Verified GIS editing artifacts to exclude
DROP_FIDS = {
    1672: "Exact pasted duplicate of R-6/18-II-1 (fid=173 matches centroid; fid=1672 overlaps R-6/9-2A & R-6/9-2)",
    1694: "Zero-area split artifact labeled R-4/8",
    1712: "Zero-area split artifact labeled R-10/39",
    1619: "0.88 m2 unlabeled sliver artifact",
}

# Verified GIS duplicate MapLot suffix overrides (checked against FY2027 roll acreage)
FID_OVERRIDES = {
    331: ("R-7/64C", "Disambiguated from duplicate R-7/64B: 9.61 ac matches R07-064C (10.01 ac); fid=251 (39.61 ac) matches R07-064B (37.59 ac)"),
    280: ("R-7/35A", "Disambiguated from duplicate R-7/35: 1.82 ac matches R07-035A (2.00 ac); fid=277 (5.25 ac) matches R07-035 (6.50 ac)"),
    459: ("R-8/1B", "Disambiguated from duplicate R-8/1A: 91.39 ac matches R08-001B (116.40 ac); fid=397 (2.93 ac) matches R08-001A (2.58 ac)"),
    651: ("R-10/19A", "Disambiguated from duplicate R-10/19: 3.70 ac matches R10-019A (4.19 ac); fid=1674 (2.04 ac) matches R10-019 (2.01 ac)"),
    1456: ("U-21/10D", "Disambiguated from duplicate U-21/10C: 2.71 ac matches U21-010D (2.95 ac); fid=1459 (2.24 ac) matches U21-010C (2.20 ac)"),
    1659: ("R-13/14A", "Disambiguated from duplicate R-13/14: 7.66 ac matches R13-014A (7.94 ac); fid=1660 (65.30 ac) matches R13-014 (63.06 ac)"),
}

# Combined '&' multi-lot tax accounts -> member GIS MapLots to union into 1 parcel
COMBINED_ACCOUNTS = {
    "R06-004 &-020": ["R-6/4", "R-6/20"],
    "R06-011&011A": ["R-6/11", "R-6/11A"],
    "R07-028&-029": ["R-7/28", "R-7/29"],
    "R09-040-1&2": ["R-9/40-1", "R-9/40-2"],
    "R10-001&002": ["R-10/1", "R-10/2"],
    "R10-004&009": ["R-10/4", "R-10/9"],
    "R10-040&-042": ["R-10/40", "R-10/42"],
    "R11-021B&C": ["R-11/21B", "R-11/21C"],
    "R13-032&033": ["R-13/32", "R-13/33"],
    "U08-008&009": ["U-8/8", "U-8/9"],
    "U26-004&005": ["U-26/4", "U-26/5"],
}
# Partial combined account (GIS only carries R-12/14C, no base R-12/14)
COMBINED_PARTIAL = {
    "R12-014&014C": "R-12/14C",
}

# Explicit 2026 merge/rename reconciliation (verified against Cleaned251118)
EXPLICIT_ACCOUNT_TO_PARCEL = {
    "R02-003": ("R-2/2-3A", "reconciled_2026_merge",
                "2026 GIS R-2/2-3A (38.36 ac) = 2025 R-2/2-3 (33.92 ac) + R-2/3 (4.44 ac); matches FY2027 R02-003 (40.0 ac)"),
}

# Known mobile home park / parent-lot prefixes where sub-accounts are structures/units on the parent lot
MHP_PARENTS = {
    "R-7/25": "R07-025",
    "R-8/6": "R08-006",
    "R-10/25": "R10-025",
    "U-2/5": "U02-005",
    "U-2/12": "U02-012",
    "U-11/10": "U11-010",
    "U-12/4": "U12-004",
    "U-21/16": "U21-016",
}

# Town-wide utility accounts (no single parcel polygon)
UTILITY_ACCOUNTS = {"001-001", "001-002", "001-003"}


def extract_polygonal(geom):
    """Return a valid Polygon/MultiPolygon from any geometry, dropping lines/points."""
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = make_valid(geom)
    polys = []
    def collect(g):
        if g.is_empty:
            return
        if g.geom_type == "Polygon":
            if g.area > 0:
                polys.append(g)
        elif g.geom_type in ("MultiPolygon", "GeometryCollection"):
            for sub in g.geoms:
                collect(sub)
    collect(geom)
    if not polys:
        return None
    u = unary_union(polys)
    if not u.is_valid:
        u = make_valid(u)
    if u.geom_type == "Polygon":
        return MultiPolygon([u])
    if u.geom_type == "MultiPolygon":
        return u
    # GeometryCollection edge case
    return MultiPolygon([g for g in u.geoms if g.geom_type == "Polygon" and g.area > 0])


def to_multipolygon(geom):
    if geom.geom_type == "Polygon":
        return MultiPolygon([geom])
    return geom


def geodesic_m2(geom) -> float:
    return abs(GEOD.geometry_area_perimeter(geom)[0])


def canon_ml(s: str | None) -> str:
    """Canonicalize 'R01-009-001', 'R-1/9-1', 'R06-018-002-001' -> 'R-1/9-1', 'R-6/18-2-1'."""
    if not s:
        return ""
    s = s.strip().upper().replace('"', "")
    s = re.sub(r"-?SOLAR\s*ON$", "", s)
    s = re.sub(r"-ON$", "", s)
    m = re.match(r"^([RU])-?0*(\d+)[/-](.+)$", s)
    if not m:
        return re.sub(r"[^A-Z0-9]", "", s)
    pfx, mapn, lot = m.group(1), str(int(m.group(2))), m.group(3)
    # Roman numerals in R-6/18-II-*, R-6/18-III-*
    lot = re.sub(r"-III(?=-|$)", "-3", lot)
    lot = re.sub(r"-II(?=-|$)", "-2", lot)
    lot = re.sub(r"\b0+(\d+)", r"\1", lot)
    lot = re.sub(r"(?<=-)0+(\d+)", r"\1", lot)
    return f"{pfx}-{mapn}/{lot}"


def canon_tight(s: str | None) -> str:
    c = canon_ml(s)
    return re.sub(r"(\d)-([A-Z])", r"\1\2", re.sub(r"([A-Z])-(\d)", r"\1\2", c))


def split_map_lot(parcelid: str | None) -> tuple[str | None, str | None]:
    if not parcelid:
        return None, None
    if "/" in parcelid:
        m, l = parcelid.split("/", 1)
        return m, l
    return parcelid, None


def round_geom(geom, dp: int = 7):
    """Round GeoJSON coordinates to dp decimal places (~1 cm at dp=7)."""
    def _r(coords):
        if isinstance(coords[0], (int, float)):
            return [round(coords[0], dp), round(coords[1], dp)]
        return [_r(c) for c in coords]
    gj = mapping(geom)
    gj["coordinates"] = _r(gj["coordinates"])
    return gj


def load_gis_parcels():
    ds = ogr.Open(GPKG_PATH, 0)
    lyr = ds.GetLayer(0)
    srs = lyr.GetSpatialRef().Clone()
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    s26919 = osr.SpatialReference(); s26919.ImportFromEPSG(26919); s26919.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    s4326 = osr.SpatialReference(); s4326.ImportFromEPSG(4326); s4326.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    ct_utm = osr.CoordinateTransformation(srs, s26919)
    ct_geo = osr.CoordinateTransformation(srs, s4326)

    stats = {"raw_features": 0, "dropped_ptype": defaultdict(int), "dropped_artifacts": [], "repaired_invalid": [], "overrides": []}
    items = []
    for feat in lyr:
        stats["raw_features"] += 1
        fid = feat.GetFID()
        ptype = feat.GetField("PType")
        if ptype != "Parcel":
            stats["dropped_ptype"][str(ptype)] += 1
            continue
        if fid in DROP_FIDS:
            stats["dropped_artifacts"].append({"fid": fid, "map_lot": feat.GetField("MapLot"), "reason": DROP_FIDS[fid]})
            continue
        g_raw = feat.GetGeometryRef()
        g_u = g_raw.Clone(); g_u.Transform(ct_utm)
        su = wkb.loads(bytes(g_u.ExportToWkb()))
        was_inv = not su.is_valid
        su = extract_polygonal(su)
        if su is None or su.area < 1.0:
            stats["dropped_artifacts"].append({"fid": fid, "map_lot": feat.GetField("MapLot"), "reason": "Empty or < 1 m2 after repair"})
            continue
        if was_inv:
            stats["repaired_invalid"].append({"fid": fid, "map_lot": feat.GetField("MapLot")})

        raw_ml = (feat.GetField("MapLot") or "").strip() or None
        raw_trio = (feat.GetField("TRIOMapLot") or "").strip() or None
        ml = raw_ml
        note = None
        if fid in FID_OVERRIDES:
            ml, note = FID_OVERRIDES[fid]
            stats["overrides"].append({"fid": fid, "from": raw_ml, "to": ml, "reason": note})

        items.append({
            "fid": fid,
            "parcelid": ml,
            "label_raw": raw_ml,
            "trio_maplot": raw_trio,
            "map_orig": feat.GetField("Map"),
            "lot_orig": feat.GetField("Lot"),
            "utm": su,
            "note": note,
            "fids": [fid],
        })
    return items, ct_geo, stats


def merge_groups(items):
    """Merge (a) combined '&' member parcels and (b) genuine same-MapLot multiparts."""
    # Step A: rename combined '&' members to canonical combined parcelid (e.g. 'R-6/4&20')
    member_to_comb = {}
    for raw_acc, members in COMBINED_ACCOUNTS.items():
        # Clean parcelid for combined account: 'R-6/4&20' etc.
        comb_id = canon_ml(raw_acc).replace(" ", "")
        for m in members:
            member_to_comb[m] = (comb_id, raw_acc, members)

    grouped = defaultdict(list)
    unlabeled = []
    for it in items:
        pid = it["parcelid"]
        if not pid:
            unlabeled.append(it)
            continue
        if pid in member_to_comb:
            comb_id, raw_acc, members = member_to_comb[pid]
            it["parcelid"] = comb_id
            it["combined_members"] = members
            it["combined_raw_acc"] = raw_acc
            grouped[comb_id].append(it)
        else:
            grouped[pid].append(it)

    merged = []
    merge_log = []
    for pid, grp in sorted(grouped.items()):
        if len(grp) == 1:
            merged.append(grp[0])
            continue
        u = extract_polygonal(unary_union([x["utm"] for x in grp]))
        labels = sorted(set(x["label_raw"] for x in grp if x["label_raw"]))
        fids = sorted(x["fid"] for x in grp)
        notes = [x["note"] for x in grp if x["note"]]
        if "combined_raw_acc" in grp[0]:
            notes.append(f"Unioned combined tax account {grp[0]['combined_raw_acc']} from GIS lots {', '.join(labels)}")
        else:
            notes.append(f"Unioned {len(grp)} multipart polygons sharing MapLot {pid}")
        merge_log.append({"parcelid": pid, "n_parts": len(grp), "labels": labels, "fids": fids})
        merged.append({
            "fid": fids[0],
            "parcelid": pid,
            "label_raw": "; ".join(labels),
            "trio_maplot": grp[0]["trio_maplot"],
            "map_orig": grp[0]["map_orig"],
            "lot_orig": grp[0]["lot_orig"],
            "utm": u,
            "note": "; ".join(notes),
            "fids": fids,
            "combined_raw_acc": grp[0].get("combined_raw_acc"),
        })
    merged.extend(unlabeled)
    return merged, merge_log


def resolve_overlaps(parcels):
    """Trim any residual overlaps > 1 m2 in EPSG:26919 (larger parcel keeps shared sliver)."""
    # Sort descending by area so smaller parcel trims only the tiny sliver
    parcels.sort(key=lambda p: -p["utm"].area)
    geoms = [p["utm"] for p in parcels]
    tree = STRtree(geoms)
    trimmed = []
    for i in range(len(parcels)):
        for j in tree.query(geoms[i]):
            j = int(j)
            if j <= i:
                continue
            inter = geoms[i].intersection(geoms[j])
            if not inter.is_empty and inter.area > 1.0:
                ov_area = inter.area
                new_j = extract_polygonal(geoms[j].difference(geoms[i]))
                if new_j is not None:
                    geoms[j] = new_j
                    parcels[j]["utm"] = new_j
                    trimmed.append({
                        "kept": parcels[i]["parcelid"],
                        "trimmed": parcels[j]["parcelid"],
                        "overlap_m2": round(ov_area, 3),
                    })
    return parcels, trimmed


def strip_degenerate_holes(geom, min_hole_m2: float = 1.0):
    """Drop zero/degenerate (< min_hole_m2) interior rings that cause rounding self-intersections."""
    polys = []
    for poly in geom.geoms:
        keep_holes = [r for r in poly.interiors if geodesic_m2(Polygon(r)) >= min_hole_m2]
        polys.append(Polygon(poly.exterior, keep_holes))
    return MultiPolygon(polys)


def to_geo_shapely(utm_geom):
    from pyproj import Transformer
    from shapely.ops import transform
    tr = Transformer.from_crs("EPSG:26919", "EPSG:4326", always_xy=True).transform
    g = transform(tr, utm_geom)
    g = extract_polygonal(g)
    g = strip_degenerate_holes(g, min_hole_m2=1.0)
    # Re-round and verify validity AFTER coordinate rounding
    gj = round_geom(g, 7)
    gr = shape(gj)
    if not gr.is_valid:
        gr = extract_polygonal(gr)
        gr = strip_degenerate_holes(gr, min_hole_m2=1.0)
    return gr


def main():
    roll = json.load(open(ROLL_PATH))
    accounts = roll["accounts"]
    roll_summary = roll["summary"]
    assert roll_summary["reconciled"], "Commitment book JSON is not reconciled!"

    items, _, gis_stats = load_gis_parcels()
    parcels, merge_log = merge_groups(items)
    parcels, trimmed_overlaps = resolve_overlaps(parcels)

    # Sort cleanly by parcelid (unlabeled at end)
    parcels.sort(key=lambda p: (p["parcelid"] is None, p["parcelid"] or "", -p["utm"].area))

    # Build lookup maps from parcelid -> parcel index
    by_exact = {}
    by_canon = {}
    by_tight = {}
    for idx, p in enumerate(parcels):
        pid = p["parcelid"]
        if not pid:
            continue
        by_exact[pid] = idx
        by_canon[canon_ml(pid)] = idx
        by_tight[canon_tight(pid)] = idx
        if p.get("combined_raw_acc"):
            by_exact[p["combined_raw_acc"]] = idx

    # Match FY2027 accounts -> parcels
    primary_acc = {}  # idx -> (account, match_type, extra_note)
    secondary_accs = defaultdict(list)  # idx -> list of accounts
    unmatched_accounts = []

    for acc in accounts:
        raw = acc["map_lot_raw"]
        if raw in UTILITY_ACCOUNTS:
            unmatched_accounts.append({"reason": "town_wide_utility", **acc})
            continue

        # Explicit 2026 merge override
        if raw in EXPLICIT_ACCOUNT_TO_PARCEL:
            target_pid, mtype, note = EXPLICIT_ACCOUNT_TO_PARCEL[raw]
            idx = by_exact[target_pid]
            primary_acc[idx] = (acc, mtype, note)
            continue

        # Combined '&' account (full union)
        if raw in COMBINED_ACCOUNTS:
            idx = by_exact[raw]
            primary_acc[idx] = (acc, "combined_union", None)
            continue

        # Combined '&' account (partial GIS coverage)
        if raw in COMBINED_PARTIAL:
            idx = by_exact[COMBINED_PARTIAL[raw]]
            primary_acc[idx] = (acc, "combined_partial", f"GIS contains {COMBINED_PARTIAL[raw]} only for combined account {raw}")
            continue

        # Secondary '-ON' / '-SOLAR ON' accounts attached to parent parcel
        up = raw.upper()
        if up.endswith("-ON") or "SOLAR ON" in up or "-ON-" in up:
            base = re.sub(r"-?SOLAR\s*ON$", "", up)
            base = re.sub(r"-ON(?:-\d+)?$", "", base)
            c = canon_ml(base)
            ct = canon_tight(base)
            idx = by_canon.get(c)
            if idx is None:
                idx = by_tight.get(ct)
            # Special case: R06-020-SOLAR ON -> combined R-6/4&20
            if idx is None and c == "R-6/20":
                idx = by_exact.get("R06-004 &-020")
            if idx is not None:
                secondary_accs[idx].append({**acc, "link_type": "on_parcel_structure"})
                continue

        # Direct / canonical / Roman-numeral match
        c = canon_ml(raw)
        ct = canon_tight(raw)
        idx = by_canon.get(c)
        mtype = "exact"
        if idx is None:
            idx = by_tight.get(ct)
            mtype = "canonical"
        if idx is not None:
            if "II" in (parcels[idx]["parcelid"] or "") or "III" in (parcels[idx]["parcelid"] or ""):
                mtype = "roman_numeral"
            if idx not in primary_acc:
                primary_acc[idx] = (acc, mtype, None)
            else:
                secondary_accs[idx].append({**acc, "link_type": "additional_account"})
            continue

        # Mobile home park sub-units attached to verified parent parcel
        mhp_hit = None
        for mhp_pid, mhp_raw in MHP_PARENTS.items():
            if raw.startswith(mhp_raw + "-"):
                mhp_hit = by_exact.get(mhp_pid)
                break
        if mhp_hit is not None:
            secondary_accs[mhp_hit].append({**acc, "link_type": "mhp_sub_account"})
            continue

        unmatched_accounts.append({"reason": "no_2026_gis_polygon", **acc})

    # Convert to WGS84, validate, compute geodesic area, write GeoJSONL
    features = []
    geoms_geo = []
    geoms_utm = []
    area_rows = []
    invalid_final = 0
    hole_slivers = []
    total_holes = 0

    for idx, p in enumerate(parcels):
        g_utm = p["utm"]
        g_geo = to_geo_shapely(g_utm)
        if not g_geo.is_valid:
            invalid_final += 1
            g_geo = extract_polygonal(g_geo)
        # Inspect interior holes
        for poly in g_geo.geoms:
            total_holes += len(poly.interiors)
            for ring in poly.interiors:
                hm2 = geodesic_m2(Polygon(ring))
                if hm2 < 5.0:
                    hole_slivers.append({"parcelid": p["parcelid"], "hole_m2": round(hm2, 3)})

        calc_m2 = geodesic_m2(g_geo)
        calc_ac = calc_m2 / M2_PER_ACRE
        pid = p["parcelid"]
        map_s, lot_s = split_map_lot(pid)

        acc_info = primary_acc.get(idx)
        secs = secondary_accs.get(idx, [])
        note_parts = [p["note"]] if p["note"] else []

        if acc_info:
            acc, mtype, extra_note = acc_info
            if extra_note:
                note_parts.append(extra_note)
            tax_ac = acc["acres"]
            area_ratio = round(calc_ac / tax_ac, 4) if (tax_ac and tax_ac > 0) else None
            if tax_ac and tax_ac > 0:
                area_rows.append({
                    "id": idx + 1,
                    "parcelid": pid,
                    "tax_account": acc["tax_account"],
                    "map_lot_raw": acc["map_lot_raw"],
                    "taxacres": tax_ac,
                    "calcacres": round(calc_ac, 3),
                    "ratio": round(calc_ac / tax_ac, 3),
                    "abs_pct_err": round(abs(calc_ac - tax_ac) / tax_ac * 100.0, 1),
                })
            sec_json = [
                {
                    "tax_account": s["tax_account"],
                    "map_lot_raw": s["map_lot_raw"],
                    "owner": s["owner"],
                    "land_value": s["land_value"],
                    "building_value": s["building_value"],
                    "exempt_value": s["exempt_value"],
                    "total_value": s["total_value"],
                    "tax_amount": s["tax_amount"],
                    "exemptions": s["exemptions"],
                    "situs_addr": s["situs_addr"],
                    "link_type": s["link_type"],
                }
                for s in secs
            ] if secs else None

            props = {
                "id": idx + 1,
                "parcelid": pid,
                "map": map_s,
                "lot": lot_s,
                "calcacres": round(calc_ac, 4),
                "taxacres": tax_ac,
                "area_ratio": area_ratio,
                "tax_roll_match": mtype,
                "tax_account": acc["tax_account"],
                "map_lot_raw": acc["map_lot_raw"],
                "taxyear": acc["taxyear"],
                "owner": acc["owner"],
                "mailing_addr": acc["mailing_addr"],
                "situs_addr": acc["situs_addr"],
                "land_value": acc["land_value"],
                "building_value": acc["building_value"],
                "exempt_value": acc["exempt_value"],
                "total_value": acc["total_value"],
                "tax_amount": acc["tax_amount"],
                "exemptions": acc["exemptions"],
                "deed_ref": acc["deed_ref"],
                "secondary_accounts": sec_json,
                "source_sheets": [p["map_orig"]] if p["map_orig"] else None,
                "label_raw": p["label_raw"],
                "label_verified": True,
                "note": "; ".join(note_parts) or None,
                "source_page": acc["source_page"],
                "source_url": GIS_SOURCE_URL,
                "tax_roll_url": ROLL_SOURCE_URL,
            }
        else:
            mtype = "unlabeled_gis" if not pid else "gis_only_no_roll_match"
            if not pid:
                note_parts.append("Unlabeled corridor/island/gap polygon in official 2026 GIS (no MapLot)")
            props = {
                "id": idx + 1,
                "parcelid": pid,
                "map": map_s,
                "lot": lot_s,
                "calcacres": round(calc_ac, 4),
                "taxacres": None,
                "area_ratio": None,
                "tax_roll_match": mtype,
                "tax_account": None,
                "map_lot_raw": None,
                "taxyear": roll_summary["tax_year"],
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
                "source_sheets": [p["map_orig"]] if p["map_orig"] else None,
                "label_raw": p["label_raw"],
                "label_verified": bool(pid),
                "note": "; ".join(note_parts) or None,
                "source_page": None,
                "source_url": GIS_SOURCE_URL,
                "tax_roll_url": ROLL_SOURCE_URL,
            }

        feat = {"type": "Feature", "properties": props, "geometry": round_geom(g_geo, 7)}
        features.append(feat)
        geoms_geo.append(shape(feat["geometry"]))
        geoms_utm.append(g_utm)

    # Write parcels.geojsonl
    with open(OUT_GEOJSONL, "w") as f:
        for feat in features:
            f.write(json.dumps(feat) + "\n")

    # Write area_reconciliation.csv
    with open(OUT_AREA_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(area_rows[0].keys()))
        w.writeheader()
        w.writerows(area_rows)

    # Post-rounding validation in EPSG:4326 & EPSG:26919
    from pyproj import Transformer
    tr_to_utm = Transformer.from_crs("EPSG:4326", "EPSG:26919", always_xy=True).transform
    from shapely.ops import transform
    post_inv = sum(1 for g in geoms_geo if not g.is_valid)
    post_utm = [transform(tr_to_utm, g) for g in geoms_geo]
    post_utm_valid = [g if g.is_valid else make_valid(g) for g in post_utm]
    tree = STRtree(post_utm_valid)
    ov_gt_1m2 = 0
    ov_m2 = 0.0
    for i, g in enumerate(post_utm_valid):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(post_utm_valid[j])
            if not inter.is_empty and inter.area > 1.0:
                ov_gt_1m2 += 1
                ov_m2 += inter.area

    # Containment & acres vs TIGER cousub
    cou_fc = json.load(open(C.COUSUB_GEO))
    cou_g = unary_union([shape(ft["geometry"]) for ft in cou_fc["features"]])
    cou_m2 = geodesic_m2(cou_g)
    p_union = unary_union(geoms_geo)
    p_m2 = geodesic_m2(p_union)
    in_m2 = geodesic_m2(p_union.intersection(cou_g))
    sum_poly_m2 = sum(geodesic_m2(g) for g in geoms_geo)

    # Check duplicate parcelids
    pids = [f["properties"]["parcelid"] for f in features if f["properties"]["parcelid"]]
    dup_pids = [p for p in set(pids) if pids.count(p) > 1]

    # Account & value reconciliation
    n_primary = len(primary_acc)
    val_primary = sum(v[0]["total_value"] for v in primary_acc.values())
    n_secondary = sum(len(v) for v in secondary_accs.values())
    val_secondary = sum(s["total_value"] for v in secondary_accs.values() for s in v)
    n_linked_total = n_primary + n_secondary
    val_linked_total = val_primary + val_secondary
    roll_total_val = roll_summary["printed_final_totals"]["total"]
    util_val = sum(u["total_value"] for u in unmatched_accounts if u["reason"] == "town_wide_utility")
    nonutil_val = roll_total_val - util_val

    ratios = np.array([r["ratio"] for r in area_rows])
    errs = np.array([r["abs_pct_err"] for r in area_rows])

    match_counts = defaultdict(int)
    for f in features:
        match_counts[f["properties"]["tax_roll_match"]] += 1

    report = {
        "sources": {
            "maps_and_gis": "Town of Pittston Official GIS 2026.04.01 (Parcel_Poly2026.gpkg, Eastern Mapping Services, updated 2026-09-29; matches 2026.04.01 Tax Map PDFs printed 2026-09-30)",
            "gis_url": GIS_SOURCE_URL,
            "tax_roll": "FY2027 Real Estate Tax Commitment Book (Map & Lot).pdf (Tax Date 2026-04-01, Commitment 2026-08-05, Mill Rate 11.700, 302 pp)",
            "tax_roll_url": ROLL_SOURCE_URL,
        },
        "commitment_reconciliation": {
            "reconciled": roll_summary["reconciled"],
            "page_mismatches": len(roll_summary["page_mismatches"]),
            "account_count": roll_summary["account_count"],
            "printed_final_totals": roll_summary["printed_final_totals"],
            "parsed_totals": roll_summary["parsed_totals"],
            "primary_accounts_linked": n_primary,
            "primary_value_linked": val_primary,
            "secondary_accounts_linked": n_secondary,
            "secondary_value_linked": val_secondary,
            "total_accounts_linked": n_linked_total,
            "total_accounts_linked_pct": round(n_linked_total / roll_summary["account_count"] * 100, 2),
            "total_value_linked": val_linked_total,
            "total_value_linked_pct": round(val_linked_total / roll_total_val * 100, 2),
            "non_utility_accounts": roll_summary["account_count"] - 3,
            "non_utility_accounts_linked_pct": round(n_linked_total / (roll_summary["account_count"] - 3) * 100, 2),
            "non_utility_value": nonutil_val,
            "non_utility_value_linked_pct": round(val_linked_total / nonutil_val * 100, 2),
            "town_wide_utility_value": util_val,
            "unmatched_non_utility": [
                {"tax_account": u["tax_account"], "map_lot_raw": u["map_lot_raw"], "owner": u["owner"], "acres": u["acres"], "total_value": u["total_value"]}
                for u in unmatched_accounts if u["reason"] != "town_wide_utility"
            ],
        },
        "geometry_and_topology": {
            "raw_gpkg_features": gis_stats["raw_features"],
            "dropped_ptype": dict(gis_stats["dropped_ptype"]),
            "dropped_artifacts": gis_stats["dropped_artifacts"],
            "repaired_invalid_source": gis_stats["repaired_invalid"],
            "fid_label_overrides": gis_stats["overrides"],
            "merged_groups": len(merge_log),
            "trimmed_overlap_slivers": trimmed_overlaps,
            "final_parcels": len(features),
            "duplicate_parcelids": dup_pids,
            "invalid_geoms_pre_round": invalid_final,
            "invalid_geoms_post_round": post_inv,
            "overlaps_gt_1m2": ov_gt_1m2,
            "overlap_area_m2": round(ov_m2, 3),
            "total_interior_holes": total_holes,
            "interior_hole_slivers_lt_5m2": hole_slivers,
            "multipart_parcels": sum(1 for g in geoms_geo if len(g.geoms) > 1),
            "match_breakdown": dict(match_counts),
        },
        "area_reconciliation": {
            "n": len(area_rows),
            "median_ratio": round(float(np.median(ratios)), 3),
            "mean_ratio": round(float(np.mean(ratios)), 3),
            "median_abs_pct_err": round(float(np.median(errs)), 1),
            "within_10pct": int((errs <= 10).sum()),
            "within_25pct": int((errs <= 25).sum()),
            "pct_within_10": round(float((errs <= 10).mean() * 100), 1),
            "pct_within_25": round(float((errs <= 25).mean() * 100), 1),
        },
        "tiger_comparison": {
            "area_method": "geodesic (GRS80 ellipsoid)",
            "parcel_union_acres": round(p_m2 / M2_PER_ACRE, 1),
            "parcel_sum_acres": round(sum_poly_m2 / M2_PER_ACRE, 1),
            "cousub_geodesic_acres": round(cou_m2 / M2_PER_ACRE, 1),
            "cousub_ALAND_m2": C.ALAND_M2,
            "cousub_ALAND_acres": round(C.ALAND_M2 / M2_PER_ACRE, 1),
            "acres_vs_aland_pct": round(p_m2 / C.ALAND_M2 * 100, 2),
            "town_coverage_pct_incl_water": round(in_m2 / cou_m2 * 100, 2),
            "tiger_containment_pct": round(in_m2 / p_m2 * 100, 2),
            "outside_tiger_acres": round((p_m2 - in_m2) / M2_PER_ACRE, 2),
        },
    }

    with open(OUT_REPORT, "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
