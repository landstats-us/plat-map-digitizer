"""Stage 3: Merge all 15 extracted Bradford vector sheets with zero overlap, exact inset priority,
interior-hole sliver guard, and link to the reconciled 2026 Real Estate Tax Commitment Book.

Order of precedence:
  1. Inset detail maps (1"=200'): M13, M14, M15
  2. Main tax maps (1"=500'):     M1..M12

Outputs:
  * output/bradford/parcels.geojsonl
"""
from __future__ import annotations
import json
import os
import re
from collections import Counter, defaultdict
import shapely
from shapely.affinity import affine_transform
from shapely.geometry import shape, mapping, Polygon, MultiPolygon, Point
from shapely.ops import unary_union, polygonize
from shapely.strtree import STRtree
import pymupdf

import config as C
import geo_utils as G
import extract_vector as E
from parse_tax_roll import canonical_map_lot, loose_lot_key, TAX_ROLL_JSON

MIN_PART_AREA_M2 = 50.0  # drop tiny clip slivers (< ~0.012 ac)
OVERLAP_ERODE_M = 0.0    # exact subtraction ensures zero overlap (>1 m2)

# Explicit verified town commitment-book typos / tower sub-accounts:
#   009-013-0011 -> typo for 009-013-001 (9-13-1, 25.8 ac vs 29.0 ac)
#   014-002-TW   -> cell tower secondary account on 14-2 (US Cellular)
#   005-072-H    -> dwelling/sub-lot account on 5-72 (Fletcher, Donna)
BOOK_TYPO_MAP = {
    "9-13-11": "9-13-1",
    "14-2TW": "14-2",
    "5-72H": "5-72",
}


def _fill_tiny_interior_holes(geom, max_hole_m2=25.0):
    """Interior-hole sliver guard: fill tiny spurious micro-gaps (< 25 m2) inside parcel polygons."""
    if geom is None or geom.is_empty:
        return geom
    def _clean_poly(p: Polygon) -> Polygon:
        if not p.interiors:
            return p
        keep_holes = [r for r in p.interiors if Polygon(r).area > max_hole_m2]
        return Polygon(p.exterior, keep_holes)
    if isinstance(geom, Polygon):
        return _clean_poly(geom)
    if isinstance(geom, MultiPolygon):
        return MultiPolygon([_clean_poly(p) for p in geom.geoms if p.area >= MIN_PART_AREA_M2])
    return geom


def _drop_tiny_parts(geom, min_m2=MIN_PART_AREA_M2):
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return geom if geom.area >= min_m2 else None
    if isinstance(geom, MultiPolygon):
        parts = [p for p in geom.geoms if p.area >= min_m2]
        return MultiPolygon(parts) if parts else None
    if hasattr(geom, "geoms"):
        parts = []
        for g in geom.geoms:
            cg = _drop_tiny_parts(g, min_m2)
            if cg is None:
                continue
            if isinstance(cg, Polygon):
                parts.append(cg)
            else:
                parts.extend(cg.geoms)
        return MultiPolygon(parts) if parts else None
    return None


def _load_sheet_feats(sheet: str):
    p = os.path.join(C.PARCELS_BY_SHEET_DIR, f"map_{int(sheet):02d}.geojsonl")
    if not os.path.exists(p):
        return []
    return G.read_geojsonl(p)


def _build_tax_roll_index(tax_roll: dict):
    """Build exact, loose, and combined-key lookup tables for all 916 accounts."""
    by_exact = defaultdict(list)
    by_loose = defaultdict(list)
    by_extra_exact = defaultdict(list)
    by_extra_loose = defaultdict(list)

    for rec in tax_roll["records"]:
        ck = rec.get("canonical_key")
        lk = rec.get("loose_key")
        if ck in BOOK_TYPO_MAP:
            ck = BOOK_TYPO_MAP[ck]
            lk = ck.replace("-", "")
        if ck:
            by_exact[ck].append(rec)
        if lk:
            by_loose[lk].append(rec)
        for ek in rec.get("extra_keys") or []:
            by_extra_exact[ek].append(rec)
            by_extra_loose[ek.replace("-", "")].append(rec)
    return by_exact, by_loose, by_extra_exact, by_extra_loose


def _pick_primary_and_secondary(accts: list[dict]):
    """Prefer non-unit-only account with highest total_value (or largest acreage) as primary."""
    if not accts:
        return None, []
    ordered = sorted(
        accts,
        key=lambda r: (
            0 if not r.get("is_unit_only") else 1,
            -(r.get("taxacres") or 0.0),
            -(r.get("total_value") or 0),
            r["account"],
        ),
    )
    primary = ordered[0]
    secondary = [
        {
            "account": r["account"],
            "map_lot_raw": r["map_lot_raw"],
            "owner": r["owner"],
            "total_value": r["total_value"],
            "tax_amount": r["tax_amount"],
            "unit": r.get("unit"),
            "is_unit_only": bool(r.get("is_unit_only")),
        }
        for r in ordered[1:]
    ]
    return primary, secondary


def merge_sheets():
    # Inset sheets first (1"=200'), then main sheets (1"=500')
    order = ["13", "14", "15"] + [str(i) for i in range(1, 13)]
    claimed_utm = None
    claimed_list = []  # for fast spatial indexing
    merged_by_key = {}  # key -> dict with geom_list, props
    unlabeled_idx = 0

    for sheet in order:
        feats = _load_sheet_feats(sheet)
        if not feats:
            continue
        sheet_geoms = []
        for ft in feats:
            g_utm = G.to_utm(shape(ft["geometry"]))
            if not g_utm.is_valid:
                g_utm = shapely.make_valid(g_utm)
            g_utm = _drop_tiny_parts(g_utm)
            if g_utm is None:
                continue

            # Zero-overlap subtraction against already-claimed higher-priority geometry
            if claimed_list:
                # Query only intersecting claimed geometries (fast!)
                hits = [cg for cg in claimed_list if cg.intersects(g_utm)]
                if hits:
                    cut = unary_union(hits)
                    g_utm = g_utm.difference(cut)
                    g_utm = _drop_tiny_parts(g_utm)
                    if g_utm is None:
                        continue

            # Interior-hole sliver guard
            g_utm = _fill_tiny_interior_holes(g_utm, max_hole_m2=25.0)
            g_utm = _drop_tiny_parts(g_utm)
            if g_utm is None:
                continue

            p = ft["properties"]
            lot = p.get("lot")
            lots_all = p.get("lots_all") or ([lot] if lot else [])
            # Skip un-named tiny strips (< 0.15 ac) unless labeled
            if not lot and g_utm.area < 600.0:
                continue
            # Also drop pure multi-part tiny fragments of already-placed inset edge roads
            if not lot and sheet in C.INSET_SHEETS and g_utm.area < 1000.0:
                continue

            sheet_geoms.append(g_utm)

            if lot and len(lots_all) == 1:
                ck = canonical_map_lot(sheet, lot)
                key = ("lot", ck)
            elif lot and len(lots_all) > 1:
                # Keep multi-label polygon intact with its compound label so we never lose tax coverage
                # (we'll inspect and resolve remaining multi-label polygons right after first pass!)
                ck = f"{sheet}-{'/'.join(lots_all)}"
                key = ("multi", ck, unlabeled_idx)
                unlabeled_idx += 1
            else:
                ck = f"{sheet}-UNLAB-{unlabeled_idx}"
                unlabeled_idx += 1
                key = ("unlab", ck)

            if key not in merged_by_key:
                merged_by_key[key] = {
                    "parcelid": ck,
                    "map": sheet,
                    "lot": lot,
                    "lots_all": list(lots_all),
                    "multi_label": bool(len(lots_all) > 1),
                    "label_raws": [p["label_raw"]] if p.get("label_raw") else [],
                    "source_sheets": {sheet},
                    "source_url": p.get("source_url", C.SHEETS[sheet]["url"]),
                    "source_page": int(p.get("source_page", 1)),
                    "via_hook": bool(p.get("via_hook")),
                    "geoms": [g_utm],
                }
            else:
                merged_by_key[key]["geoms"].append(g_utm)
                merged_by_key[key]["source_sheets"].add(sheet)
                if p.get("label_raw") and p["label_raw"] not in merged_by_key[key]["label_raws"]:
                    merged_by_key[key]["label_raws"].append(p["label_raw"])
                if p.get("via_hook"):
                    merged_by_key[key]["via_hook"] = True

        # Add this sheet's kept polygons to claimed_list (as a single dissolved sheet union for speed)
        if sheet_geoms:
            su = unary_union(sheet_geoms)
            if not su.is_valid:
                su = shapely.make_valid(su)
            claimed_list.append(su)

    # Residual recovery for sheet-edge lots still unplaced (e.g., M11 19, M10 28-35, M6 32, M3 12/4-2, M4 26, M5 65-2):
    # Seal remaining town-interior gaps using TIGER town boundary + neighboring claimed polygon boundaries + exact CAD lines!
    diag_path = os.path.join(C.WORK_DIR, "extract_diagnostics.json")
    georef_path = C.GEOREF_JSON
    if os.path.exists(diag_path) and os.path.exists(georef_path):
        diags = json.load(open(diag_path))
        georef = json.load(open(georef_path))
        tiger_utm = G.load_cousub_utm()
        claimed_all = unary_union(claimed_list) if claimed_list else Polygon()
        if not claimed_all.is_valid:
            claimed_all = shapely.make_valid(claimed_all)
        unclaimed = tiger_utm.difference(claimed_all)
        unclaimed = _drop_tiny_parts(unclaimed, min_m2=500.0)
        if unclaimed is not None:
            # Build combined boundary of ALL unclaimed holes + ALL sheets' CAD lines
            cad_lines_utm = []
            unpl_all = []
            for s in C.ALL_SHEETS:
                ul = [lb for lb in diags.get(s, {}).get("unplaced_labels", []) if "utm_x" in lb and lb.get("lot")]
                if not ul:
                    continue
                for lb in ul:
                    unpl_all.append((s, lb))
                doc = pymupdf.open(C.raw_pdf_path(s))
                segs, _, _, _ = E._extract_lines_and_hooks(doc[0])
                doc.close()
                _, noded_pdf = E._polygonize_sheet(segs, bridge_dashes=True)
                aff = georef["sheets"][s]["affine"]
                nu = affine_transform(noded_pdf, aff)
                clipped = nu.intersection(unclaimed.buffer(25.0))
                if not clipped.is_empty:
                    cad_lines_utm.append(clipped)
            if unpl_all and cad_lines_utm:
                # Buffer lightly (4 m) only along unclaimed boundary seams? First try pure exact noding!
                all_bd = unary_union([unclaimed.boundary] + cad_lines_utm)
                cand_polys = [p for p in polygonize(all_bd) if p.area >= 400.0 and unclaimed.buffer(0.5).contains(p.representative_point())]
                # Also seal <=12m road gaps inside unclaimed holes if any label still misses
                ctree = STRtree(cand_polys) if cand_polys else None
                rec_cnt = 0
                still = []
                poly_to_lbs = defaultdict(list)
                for s, lb in unpl_all:
                    pt = Point(lb["utm_x"], lb["utm_y"])
                    hits = [int(i) for i in ctree.query(pt) if cand_polys[int(i)].contains(pt)] if ctree else []
                    if hits:
                        best_i = min(hits, key=lambda idx: cand_polys[idx].area)
                        poly_to_lbs[best_i].append((s, lb))
                    else:
                        still.append((s, lb))
                for bi, slbs in poly_to_lbs.items():
                    gp = cand_polys[bi].intersection(unclaimed)
                    gp = _drop_tiny_parts(gp, min_m2=200.0)
                    if gp is None:
                        continue
                    # Pick primary sheet label
                    s0, lb0 = slbs[0]
                    lots_u = list(dict.fromkeys(x[1]["lot"] for x in slbs if x[0] == s0))
                    if len(lots_u) == 1:
                        ck = canonical_map_lot(s0, lots_u[0])
                        key = ("lot", ck)
                    else:
                        ck = f"{s0}-{'/'.join(lots_u)}"
                        key = ("multi", ck, unlabeled_idx)
                        unlabeled_idx += 1
                    merged_by_key.setdefault(key, {
                        "parcelid": ck,
                        "map": s0,
                        "lot": lots_u[0] if len(lots_u) == 1 else "/".join(lots_u),
                        "lots_all": lots_u,
                        "multi_label": len(lots_u) > 1,
                        "label_raws": [lb0["raw"]],
                        "source_sheets": {s0},
                        "source_url": C.SHEETS[s0]["url"],
                        "source_page": 1,
                        "via_hook": False,
                        "geoms": [],
                    })["geoms"].append(gp)
                    claimed_all = unary_union([claimed_all, gp])
                    rec_cnt += 1
                # Pass 2 for `still`: try sealed unclaimed (buf 10 m) for any remaining brook-open hole
                if still:
                    uncl2 = _drop_tiny_parts(tiger_utm.difference(claimed_all), min_m2=500.0)
                    if uncl2 is not None:
                        sealed2 = unary_union(cad_lines_utm + [uncl2.boundary]).buffer(10.0, cap_style=2, join_style=2)
                        holes2 = []
                        for sp in (sealed2.geoms if hasattr(sealed2, "geoms") else [sealed2]):
                            if isinstance(sp, Polygon):
                                for ring in sp.interiors:
                                    hp = Polygon(ring)
                                    if hp.area >= 400.0:
                                        holes2.append(hp)
                        ht2 = STRtree(holes2) if holes2 else None
                        p2_lbs = defaultdict(list)
                        for s, lb in still:
                            pt = Point(lb["utm_x"], lb["utm_y"])
                            hh = [int(i) for i in ht2.query(pt) if holes2[int(i)].contains(pt)] if ht2 else []
                            if hh:
                                p2_lbs[min(hh, key=lambda idx: holes2[idx].area)].append((s, lb))
                        for hi, slbs in p2_lbs.items():
                            gp = holes2[hi].buffer(10.0, cap_style=2, join_style=2).intersection(uncl2).difference(claimed_all)
                            pt0 = Point(slbs[0][1]["utm_x"], slbs[0][1]["utm_y"])
                            parts = [p for p in (gp.geoms if hasattr(gp, "geoms") else [gp]) if isinstance(p, Polygon) and p.area >= 200.0]
                            hit_p = [p for p in parts if p.contains(pt0)]
                            chosen = hit_p[0] if hit_p else (max(parts, key=lambda p: p.area) if parts else None)
                            if chosen is None:
                                continue
                            s0, lb0 = slbs[0]
                            lots_u = list(dict.fromkeys(x[1]["lot"] for x in slbs if x[0] == s0))
                            if len(lots_u) == 1:
                                ck = canonical_map_lot(s0, lots_u[0])
                                key = ("lot", ck)
                            else:
                                ck = f"{s0}-{'/'.join(lots_u)}"
                                key = ("multi", ck, unlabeled_idx)
                                unlabeled_idx += 1
                            merged_by_key.setdefault(key, {
                                "parcelid": ck,
                                "map": s0,
                                "lot": lots_u[0] if len(lots_u) == 1 else "/".join(lots_u),
                                "lots_all": lots_u,
                                "multi_label": len(lots_u) > 1,
                                "label_raws": [lb0["raw"]],
                                "source_sheets": {s0},
                                "source_url": C.SHEETS[s0]["url"],
                                "source_page": 1,
                                "via_hook": False,
                                "geoms": [],
                            })["geoms"].append(chosen)
                            claimed_all = unary_union([claimed_all, chosen])
                            rec_cnt += 1
                print(f"Residual town-boundary recovery added {rec_cnt} parcels (from {len(unpl_all)} unplaced labels)")

    return merged_by_key


def main():
    C.ensure_dirs()
    tax_roll = json.load(open(TAX_ROLL_JSON))
    by_exact, by_loose, by_extra_exact, by_extra_loose = _build_tax_roll_index(tax_roll)

    merged_by_key = merge_sheets()

    # Pass 1: union same-lot multi-parts and link to 2026 tax roll
    # Guard against assigning the same primary account twice across multi-label & single-label features
    used_accounts = set()
    items = []
    for k, rec in merged_by_key.items():
        u = unary_union(rec["geoms"])
        if not u.is_valid:
            u = shapely.make_valid(u)
        u = _fill_tiny_interior_holes(u, max_hole_m2=25.0)
        u = _drop_tiny_parts(u)
        if u is None:
            continue
        rec["geom_utm"] = u
        items.append(rec)

    # Link single-label lots first, then multi-label polygons
    items.sort(key=lambda r: (1 if r["multi_label"] else 0, int(r["map"]), r["parcelid"]))

    # Track already-assigned account records so second halves of combined lots link cleanly as combined_part
    acct_owner_lot = {}
    features = []
    pid_seen = Counter()
    for rec in items:
        geom_utm = rec["geom_utm"]
        g_geo = G.clean_wgs84(G.to_geo(geom_utm))
        mp = G.to_multipolygon(g_geo)
        if mp is None:
            continue
        calcacres = G.geodesic_area_acres(mp)

        # Match against 2026 tax roll
        match_kind = "unmatched"
        matched_accts = []
        note_parts = []
        sheet = rec["map"]

        if not rec["multi_label"] and rec["lot"]:
            ck = canonical_map_lot(sheet, rec["lot"])
            lk = loose_lot_key(sheet, rec["lot"])
            if ck in by_exact:
                avail = [a for a in by_exact[ck] if a["account"] not in used_accounts]
                if avail:
                    matched_accts = avail
                    match_kind = "exact"
                elif by_exact[ck]:
                    match_kind = "combined_part"
                    note_parts.append(f"dup_or_combined_with:{acct_owner_lot.get(by_exact[ck][0]['account'], by_exact[ck][0]['map_lot_raw'])}")
            elif lk in by_loose:
                avail = [a for a in by_loose[lk] if a["account"] not in used_accounts]
                if avail:
                    matched_accts = avail
                    match_kind = "loose"
                elif by_loose[lk]:
                    match_kind = "combined_part"
                    note_parts.append(f"dup_or_combined_with:{acct_owner_lot.get(by_loose[lk][0]['account'], by_loose[lk][0]['map_lot_raw'])}")
            elif ck in by_extra_exact:
                avail = [a for a in by_extra_exact[ck] if a["account"] not in used_accounts]
                if avail:
                    matched_accts = avail
                    match_kind = "combined_exact"
                    note_parts.append(f"combined_lot:{matched_accts[0]['map_lot_raw']}")
                else:
                    match_kind = "combined_part"
                    ref = by_extra_exact[ck][0]
                    note_parts.append(f"combined_part_of:{acct_owner_lot.get(ref['account'], ref['map_lot_raw'])}({ref['account']})")
            elif lk in by_extra_loose:
                avail = [a for a in by_extra_loose[lk] if a["account"] not in used_accounts]
                if avail:
                    matched_accts = avail
                    match_kind = "combined_loose"
                    note_parts.append(f"combined_lot:{matched_accts[0]['map_lot_raw']}")
                else:
                    match_kind = "combined_part"
                    ref = by_extra_loose[lk][0]
                    note_parts.append(f"combined_part_of:{acct_owner_lot.get(ref['account'], ref['map_lot_raw'])}({ref['account']})")
        elif rec["multi_label"]:
            # Gather all candidate accounts matching any lot inside the compound polygon
            found = []
            seen_a = set()
            for lsub in rec["lots_all"]:
                ck = canonical_map_lot(sheet, lsub)
                lk = loose_lot_key(sheet, lsub)
                for pool in (by_exact.get(ck, []), by_loose.get(lk, []), by_extra_exact.get(ck, []), by_extra_loose.get(lk, [])):
                    for a in pool:
                        if a["account"] not in used_accounts and a["account"] not in seen_a:
                            found.append(a)
                            seen_a.add(a["account"])
            if found:
                matched_accts = found
                match_kind = "multi_label"
                note_parts.append(f"multi_label:{'/'.join(rec['lots_all'])}")

        primary, secondary = _pick_primary_and_secondary(matched_accts)
        if primary:
            used_accounts.add(primary["account"])
            acct_owner_lot[primary["account"]] = rec["parcelid"]
            for s in secondary:
                used_accounts.add(s["account"])
                acct_owner_lot[s["account"]] = rec["parcelid"]
            if match_kind == "multi_label":
                # Keep taxacres as sum only? No, keep primary or None if multi-lot polygon spans multiple owners
                pass

        taxacres = primary["taxacres"] if (primary and match_kind != "multi_label") else None
        area_ratio = round(calcacres / taxacres, 3) if (taxacres and taxacres > 0) else None

        if rec["via_hook"]:
            note_parts.append("via_hook")
        if not rec["lot"]:
            note_parts.append("unlabeled")

        pid = rec["parcelid"]
        pid_seen[pid] += 1
        if pid_seen[pid] > 1:
            pid = f"{pid}__{pid_seen[pid]}"

        features.append({
            "type": "Feature",
            "properties": {
                "parcelid": pid,
                "map": sheet,
                "lot": rec["lot"],
                "taxacres": taxacres,
                "calcacres": round(calcacres, 3),
                "area_ratio": area_ratio,
                "tax_roll_match": match_kind,
                "tax_account": primary["account"] if primary else None,
                "map_lot_raw": primary["map_lot_raw"] if primary else None,
                "owner": primary["owner"] if primary else None,
                "mailing_addr": primary["mailing_addr"] if primary else None,
                "situs_addr": primary["situs_addr"] if primary else None,
                "land_value": primary["land_value"] if primary else None,
                "building_value": primary["building_value"] if primary else None,
                "exempt_value": primary["exempt_value"] if primary else None,
                "total_value": primary["total_value"] if primary else None,
                "tax_amount": primary["tax_amount"] if primary else None,
                "exemptions": primary["exemptions"] if primary else None,
                "deed_ref": primary["deed_ref"] if primary else None,
                "secondary_accounts": secondary if secondary else None,
                "source_sheets": sorted(rec["source_sheets"], key=int),
                "label_raw": "; ".join(rec["label_raws"]) if rec["label_raws"] else None,
                "label_verified": bool(match_kind in ("exact", "loose", "combined_exact", "combined_loose")),
                "note": ";".join(note_parts) if note_parts else None,
                "source_page": rec["source_page"],
                "source_url": rec["source_url"],
                "tax_roll_url": C.COMMITMENT_URL if primary else None,
            },
            "geometry": mapping(mp),
        })

    # Two-pass zero-overlap enforcement guard (2 cm UTM buffer only on detected overlaps > 0.1 m2 -> 0 overlaps > 1 m2)
    fixed_ov = 0
    for _pass in range(2):
        geoms_chk = [shape(f["geometry"]) for f in features]
        tree_chk = STRtree(geoms_chk)
        pass_fix = 0
        for i in range(len(features)):
            gi = geoms_chk[i]
            for j in tree_chk.query(gi):
                j = int(j)
                if j <= i:
                    continue
                gj = geoms_chk[j]
                if not gi.intersects(gj):
                    continue
                inter = gi.intersection(gj)
                if not inter.is_empty and G.geodesic_area_m2(inter) > 0.1:
                    gi_u = G.to_utm(gi)
                    gj_u = G.to_utm(gj)
                    gj_cut = gj_u.difference(gi_u.buffer(0.05))
                    gj_new = G.to_multipolygon(G.clean_wgs84(G.to_geo(gj_cut)))
                    if gj_new is not None:
                        geoms_chk[j] = gj_new
                        features[j]["geometry"] = mapping(gj_new)
                        features[j]["properties"]["calcacres"] = round(G.geodesic_area_acres(gj_new), 3)
                        pass_fix += 1
        fixed_ov += pass_fix
        if pass_fix == 0:
            break

    G.write_geojsonl(features, C.PARCELS_GEOJSONL)
    match_cnt = Counter(f["properties"]["tax_roll_match"] for f in features)
    tot_ac = sum(f["properties"]["calcacres"] for f in features)
    print(f"Merged {len(features)} features ({tot_ac:.1f} ac), post-trimmed overlaps={fixed_ov}")
    print(f"Match breakdown: {dict(match_cnt)}")
    print(f"Wrote {C.PARCELS_GEOJSONL}")


if __name__ == "__main__":
    main()
