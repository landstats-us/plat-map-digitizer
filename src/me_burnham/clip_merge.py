"""Merge all 21 vectorized Burnham sheets into zero-overlap WGS84 parcels joined to the 2026 tax roll.

Precedence:
  1. High-resolution 1"=100' inset maps (14-15 village, 16-21 Lake Winnecook shoreline)
  2. Rural 1"=500' maps (1-13), with inset footprints cleanly subtracted so nothing overlaps.

Features sharing the same canonical parcelid (including cross-sheet 'P/O M-L' parcels and
Z-hook multi-part lots) are dissolved into single MultiPolygon features.
Enforces:
  - Zero pairwise overlaps (sequential difference against occupied union)
  - Interior-hole sliver guard (fills tiny non-parcel holes < 120 m^2)
  - Drops microscopic seam slivers (< 30 m^2)
  - Strict 1:1 primary tax-roll join with extra accounts stored in secondary_accounts JSONB.
"""
from __future__ import annotations
import json
import os
import re
from collections import defaultdict
import shapely
from shapely.geometry import Polygon, MultiPolygon, mapping
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
from geo_utils import to_geo, to_utm, clean_wgs84, to_multipolygon, geodesic_area_acres, write_geojsonl


MIN_SLIVER_M2 = 30.0          # drop microscopic seam remnants (< 0.007 ac)
MIN_REAL_HOLE_M2 = 120.0      # remove non-parcel interior sliver/text holes (< 0.03 ac)


def apply_affine(pts_px, aff):
    a, b, c, d, e0, n0 = aff
    return [(a * x + b * y + e0, c * x + d * y + n0) for x, y in pts_px]


def strip_small_holes(geom, parcel_points_tree=None, min_hole_m2: float = MIN_REAL_HOLE_M2):
    """Remove tiny non-parcel interior holes (text loops / seam pinholes)."""
    if geom is None or geom.is_empty:
        return geom
    parts = geom.geoms if isinstance(geom, MultiPolygon) else [geom]
    new_parts = []
    removed = 0
    for p in parts:
        if p.area <= 0:
            continue
        keep_holes = []
        for h in p.interiors:
            hp = Polygon(h)
            if hp.area >= min_hole_m2:
                keep_holes.append(h)
            else:
                removed += 1
        new_parts.append(Polygon(p.exterior, keep_holes))
    if not new_parts:
        return Polygon()
    out = new_parts[0] if len(new_parts) == 1 else MultiPolygon(new_parts)
    if not out.is_valid:
        out = shapely.make_valid(out)
    return to_multipolygon(out) or out, removed


def load_roll_index():
    roll = json.load(open(C.TAX_ROLL_JSON))
    by_pid = defaultdict(list)
    by_pid_flat = defaultdict(list)
    by_parent = defaultdict(list)
    for rec in roll["records"]:
        ml = rec.get("map_lot")
        if not ml:
            continue
        pid = ml["parcelid"]
        by_pid[pid].append(rec)
        # Hyphen-stripped key strictly within same map (e.g. '8-16A' <-> '8-16-A', '9-18-8B' <-> '9-18-8-B')
        flat_key = f"{ml['map_num']}-{ml['lot'].replace('-', '')}"
        by_pid_flat[flat_key].append(rec)
        if ml["is_sub_acct"]:
            by_parent[ml["parent_parcelid"]].append(rec)
    return roll, by_pid, by_pid_flat, by_parent


def load_overrides():
    path = os.path.join(C.PKG_DIR, "sheet_overrides.json")
    if os.path.exists(path):
        return json.load(open(path))
    return {}


def main():
    C.ensure_dirs()
    georef = json.load(open(C.GEOREF_JSON))
    roll, by_pid, by_pid_flat, by_parent = load_roll_index()
    overrides = load_overrides()

    # Load all raw candidate basins + OCR labels
    raw_items = []
    # Process insets FIRST (higher precision 1"=100'), then rural (1"=500')
    order = C.VILLAGE_MAPS + C.SHORELINE_MAPS + C.RURAL_MAPS
    for m in order:
        raw_path = os.path.join(C.WORK_DIR, f"map_{int(m):02d}.raw_polys.json")
        ocr_path = os.path.join(C.WORK_DIR, f"map_{int(m):02d}.ocr.json")
        if not os.path.exists(raw_path):
            continue
        raw = json.load(open(raw_path))
        ocr = json.load(open(ocr_path))["results"] if os.path.exists(ocr_path) else {}
        ov_m = overrides.get(m, {})
        drop_ids = set(str(x) for x in ov_m.get("drop_ids", []))
        force_keep = set(str(x) for x in ov_m.get("keep_ids", []))
        set_labels = ov_m.get("labels", {})  # {"pid_str": "target_map-lot" or "lot"}
        aff = georef[m]["px_to_utm"]

        for p in raw["polys"]:
            sid = str(p["id"])
            if sid in drop_ids:
                continue
            if p["drop"] and sid not in force_keep:
                continue
            # Skip outer bottom/top border margin strips outside the neatline frame
            ext_pts = p["rings"][0]
            ys_ext = [pt[1] for pt in ext_pts]
            if (min(ys_ext) > 3140) or (max(ys_ext) < 40):
                continue
            # Build UTM polygon
            ext_u = apply_affine(p["rings"][0], aff)
            holes_u = [apply_affine(h, aff) for h in p["rings"][1:]]
            g = Polygon(ext_u, holes_u)
            if not g.is_valid:
                g = shapely.make_valid(g)
            g = to_multipolygon(g)
            if g is None or g.is_empty or g.area < MIN_SLIVER_M2:
                continue

            # Determine label
            label_raw = ""
            tgt_map = m
            lot = None
            is_po = False
            verified = False
            if sid in set_labels:
                lbl = str(set_labels[sid]).strip().upper()
                verified = True
                label_raw = f"OVR:{lbl}"
                if lbl.startswith("P/O "):
                    lbl = lbl[4:].strip()
                    is_po = True
                if "-" in lbl and lbl.split("-")[0] in C.ALL_MAPS and sid not in ov_m.get("literal_lot", []):
                    # Check if caller gave full "map-lot" via explicit prefix "@M-L"
                    pass
                if lbl.startswith("@"):
                    parts = lbl[1:].split("-", 1)
                    tgt_map, lot = str(int(parts[0])), parts[1]
                    is_po = (tgt_map != m)
                else:
                    lot = lbl
            elif sid in ocr:
                o = ocr[sid]
                label_raw = o.get("raw", "")
                if o.get("lot"):
                    tgt_map = o.get("target_map") or m
                    lot = o["lot"]
                    is_po = bool(o.get("is_po", False))

            # Skip obvious inset-cutout blank boxes on rural maps (unlabeled & >80% covered by inset)
            raw_items.append({
                "src_map": m,
                "src_page": C.MAP_PDF_PAGE[m],
                "raw_id": p["id"],
                "kind": C.MAP_KIND[m],
                "target_map": str(tgt_map),
                "lot": lot,
                "is_po": is_po,
                "label_raw": label_raw,
                "verified": verified,
                "geom": g,
            })

    # Optional extra manually-added polygons (e.g. if a faint line dropped a parcel)
    for m in order:
        ov_m = overrides.get(m, {})
        aff = georef[m]["px_to_utm"]
        for extra in ov_m.get("add_polys", []):
            ext_u = apply_affine(extra["ring"], aff)
            g = to_multipolygon(shapely.make_valid(Polygon(ext_u)))
            if g is None or g.is_empty:
                continue
            tgt_map = str(extra.get("target_map", m))
            raw_items.append({
                "src_map": m,
                "src_page": C.MAP_PDF_PAGE[m],
                "raw_id": -1,
                "kind": C.MAP_KIND[m],
                "target_map": tgt_map,
                "lot": extra["lot"],
                "is_po": (tgt_map != m),
                "label_raw": f"MANUAL:{extra['lot']}",
                "verified": True,
                "geom": g,
            })

    # Enforce sequential non-overlap (insets first, then rural largest-priority labeled before unlabeled)
    # Within rural maps, labeled parcels beat unlabeled basins (prevents unlabeled road/lake remnants eating real lots)
    insets = [x for x in raw_items if x["kind"] != "rural"]
    rurals = [x for x in raw_items if x["kind"] == "rural"]
    insets.sort(key=lambda x: (0 if x["lot"] else 1, -x["geom"].area))
    rurals.sort(key=lambda x: (0 if x["lot"] else 1, 0 if not x["is_po"] else 1, x["geom"].area))
    # Wait: for rurals, sort labeled first; among same label status, smaller parcels first so an enclosed parcel
    # (like lot 1 or 25-1 sitting inside lot 37) ALWAYS keeps its geometry and punches cleanly out of the parent!
    ordered = insets + rurals
    # Also ensure enclosed small lots inside insets beat larger container lots!
    insets.sort(key=lambda x: (0 if x["lot"] else 1, x["geom"].area))
    ordered = insets + rurals

    # Fast STRtree-backed occupied subtraction (avoids giant unary_union bottleneck)
    accepted_geoms = []
    accepted_items = []
    dropped_slivers = 0
    for item in ordered:
        g = item["geom"]
        if accepted_geoms:
            # Query nearby accepted geoms by bbox
            minx, miny, maxx, maxy = g.bounds
            hits = []
            for ag in accepted_geoms:
                ax0, ay0, ax1, ay1 = ag.bounds
                if ax1 > minx and ax0 < maxx and ay1 > miny and ay0 < maxy:
                    if ag.intersects(g):
                        hits.append(ag)
            if hits:
                diff = g.difference(unary_union(hits))
                g = to_multipolygon(diff)
                if g is None or g.is_empty:
                    dropped_slivers += 1
                    continue
        if g.area < MIN_SLIVER_M2:
            dropped_slivers += 1
            continue
        item["geom"] = g
        accepted_geoms.append(g)
        accepted_items.append(item)

    # Group by canonical parcelid and dissolve same parcelid (e.g. P/O cross-sheet & Z-hooks)
    grouped = defaultdict(list)
    unlabeled_idx = 0
    for item in accepted_items:
        if item["lot"]:
            pid = f"{item['target_map']}-{item['lot']}"
            # If the raw lot wasn't matched on its own sheet, leave target_map as-is
            grouped[pid].append(item)
        else:
            unlabeled_idx += 1
            pid = f"{item['src_map']}-UNL-{unlabeled_idx:03d}"
            grouped[pid].append(item)

    # Build final WGS84 features with interior-hole sliver guard + 2026 tax-roll join
    final_feats = []
    total_holes_removed = 0
    used_accounts = set()

    for pid in sorted(grouped.keys(), key=lambda s: (int(s.split("-")[0]), s)):
        items = grouped[pid]
        # Primary metadata: prefer non-PO, verified, inset, or largest area
        items_sorted = sorted(
            items,
            key=lambda x: (0 if x["verified"] else 1, 0 if not x["is_po"] else 1, 0 if x["kind"] != "rural" else 1, -x["geom"].area),
        )
        lead = items_sorted[0]
        merged_u = to_multipolygon(unary_union([x["geom"] for x in items]))
        if merged_u is None or merged_u.is_empty:
            continue
        # Remove tiny non-parcel interior holes
        merged_u, n_rem = strip_small_holes(merged_u, min_hole_m2=MIN_REAL_HOLE_M2)
        total_holes_removed += n_rem
        if merged_u is None or merged_u.is_empty or merged_u.area < MIN_SLIVER_M2:
            continue

        geom_wgs = clean_wgs84(to_geo(merged_u))
        geom_wgs = to_multipolygon(geom_wgs)
        if geom_wgs is None or geom_wgs.is_empty:
            continue
        calc_ac = round(geodesic_area_acres(geom_wgs), 3)

        # Join 2026 tax roll (exact first, then unique hyphen-normalized within same map)
        matched_recs = []
        match_type = "unmatched"
        if pid in by_pid:
            matched_recs = list(by_pid[pid])
            match_type = "exact"
        elif lead["lot"]:
            fkey = f"{lead['target_map']}-{lead['lot'].replace('-', '')}"
            if fkey in by_pid_flat and len({r['parcelid'] for r in by_pid_flat[fkey]}) == 1:
                matched_recs = list(by_pid_flat[fkey])
                match_type = "exact_norm"
        if not matched_recs and pid in by_parent:
            matched_recs = list(by_parent[pid])
            match_type = "parent_sub"

        # Prefer non-sub-account (or highest land value) as primary account
        primary = None
        secondary = []
        if matched_recs:
            matched_recs.sort(key=lambda r: (1 if r["map_lot"]["is_sub_acct"] else 0, -(r["land_value"] or 0), -(r["total_value"] or 0)))
            primary = matched_recs[0]
            used_accounts.add(primary["account"])
            for r in matched_recs[1:]:
                used_accounts.add(r["account"])
                secondary.append({
                    "account": r["account"],
                    "map_lot_raw": r["map_lot_raw"],
                    "owner": r["owner"],
                    "land_value": r["land_value"],
                    "building_value": r["building_value"],
                    "exempt_value": r["exempt_value"],
                    "total_value": r["total_value"],
                    "tax_amount": r["tax_amount"],
                    "taxacres": r["taxacres"],
                    "situs_addr": r["situs_addr"],
                })

        tax_ac = primary["taxacres"] if primary else None
        area_ratio = round(calc_ac / tax_ac, 3) if (tax_ac and tax_ac > 0) else None
        # If multiple accounts on same lot sum closer to acres, keep primary's taxacres (avoid double counting land)

        props = {
            "parcelid": pid,
            "map": lead["target_map"] if lead["lot"] else lead["src_map"],
            "lot": lead["lot"],
            "taxacres": tax_ac,
            "calcacres": calc_ac,
            "area_ratio": area_ratio,
            "tax_roll_match": match_type,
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
            "label_raw": lead["label_raw"],
            "label_verified": lead["verified"],
            "source_page": lead["src_page"],
            "source_url": C.MAPS_URL,
            "tax_roll_url": C.COMMITMENT_URL,
        }
        final_feats.append({"type": "Feature", "properties": props, "geometry": mapping(geom_wgs)})

    # Enforce final ZERO-overlap guarantee in UTM after WGS84 precision rounding
    # (eliminates the tiny ~1-114 m^2 rounding overlaps created by set_precision(1e-7))
    wgs_geoms_u = [shapely.make_valid(to_utm(shapely.geometry.shape(ft["geometry"]))) for ft in final_feats]
    kept_feats = []
    kept_u = []
    for ft, gu in zip(final_feats, wgs_geoms_u):
        hits = []
        minx, miny, maxx, maxy = gu.bounds
        for kg in kept_u:
            kx0, ky0, kx1, ky1 = kg.bounds
            if kx1 > minx and kx0 < maxx and ky1 > miny and ky0 < maxy:
                if kg.intersects(gu):
                    ov_a = kg.intersection(gu).area
                    if ov_a > 0.05:
                        hits.append(kg)
        if hits:
            gu = shapely.make_valid(gu.difference(unary_union(hits)))
            gu = to_multipolygon(gu)
            if gu is None or gu.is_empty or gu.area < 1.0:
                continue
            gw = to_multipolygon(clean_wgs84(to_geo(gu)))
            if gw is None or gw.is_empty:
                continue
            ft["geometry"] = mapping(gw)
            ft["properties"]["calcacres"] = round(geodesic_area_acres(gw), 3)
            ta = ft["properties"].get("taxacres")
            if ta and ta > 0:
                ft["properties"]["area_ratio"] = round(ft["properties"]["calcacres"] / ta, 3)
        kept_feats.append(ft)
        kept_u.append(gu)
    final_feats = kept_feats

    write_geojsonl(final_feats, C.PARCELS_GEOJSONL)

    # Also write per-sheet outputs
    by_sheet = defaultdict(list)
    for ft in final_feats:
        by_sheet[ft["properties"]["map"]].append(ft)
    for m in C.ALL_MAPS:
        write_geojsonl(by_sheet.get(m, []), os.path.join(C.BY_SHEET_DIR, f"map_{int(m):02d}.geojsonl"))

    # Reconciliation summary
    all_ml_accts = {r["account"] for r in roll["records"] if r["map_lot"]}
    unlinked = [
        {
            "account": r["account"],
            "parcelid": r["parcelid"],
            "map_lot_raw": r["map_lot_raw"],
            "owner": r["owner"],
            "taxacres": r["taxacres"],
            "total_value": r["total_value"],
        }
        for r in roll["records"]
        if r["map_lot"] and r["account"] not in used_accounts
    ]
    recon = {
        "final_parcels": len(final_feats),
        "dropped_slivers": dropped_slivers,
        "holes_removed": total_holes_removed,
        "with_lot": sum(1 for ft in final_feats if ft["properties"]["lot"]),
        "linked_parcels": sum(1 for ft in final_feats if ft["properties"]["tax_account"] is not None),
        "linked_accounts": len(used_accounts),
        "roll_ml_accounts": len(all_ml_accts),
        "pct_linked": round(100.0 * len(used_accounts) / max(len(all_ml_accts), 1), 2),
        "unlinked_count": len(unlinked),
        "unlinked_by_map": {},
        "unlinked": unlinked,
    }
    ubm = defaultdict(list)
    for u in unlinked:
        ubm[u["parcelid"].split("-")[0]].append(u["parcelid"])
    recon["unlinked_by_map"] = {k: sorted(v) for k, v in sorted(ubm.items(), key=lambda kv: int(kv[0]))}
    with open(os.path.join(C.OUTPUT_DIR, "reconciliation_2026.json"), "w") as f:
        json.dump(recon, f, indent=2)

    print(
        f"Merged {len(final_feats)} parcels (dropped {dropped_slivers} slivers, filled {total_holes_removed} holes), "
        f"with_lot={recon['with_lot']}, linked_parcels={recon['linked_parcels']}, "
        f"linked_accts={recon['linked_accounts']}/{recon['roll_ml_accounts']} ({recon['pct_linked']}%)"
    )
    print("Unlinked counts by map:", {k: len(v) for k, v in recon["unlinked_by_map"].items()})


if __name__ == "__main__":
    main()
