"""Merge all 24 vectorized New Portland, ME sheets into zero-overlap WGS84 parcels joined to the 2026 tax roll.

Precedence:
  1. High-resolution 1"=100' village inset maps (1 North NP, 2 East NP, 3 West NP)
  2. Rural 1"=400' maps (4-24), with inset footprints cleanly subtracted so nothing overlaps.

Enforces:
  - Zero pairwise overlaps (sequential difference in UTM, plus final post-rounding zero-overlap pass)
  - Interior-hole sliver guard (removes tiny non-parcel holes < 120 m^2)
  - Drops microscopic seam slivers (< 30 m^2)
  - Tax-roll join including multi-lot commitment accounts (extra_lots mapped without double-counting)
"""
from __future__ import annotations
import json
import os
from collections import defaultdict
import shapely
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.ops import unary_union
import config as C
from geo_utils import clean_wgs84, geodesic_area_acres, to_geo, to_multipolygon, to_utm, write_geojsonl

MIN_SLIVER_M2 = 30.0
MIN_REAL_HOLE_M2 = 120.0


def apply_affine(pts_px, aff):
    a, b, c, d, e0, n0 = aff
    return [(a * x + b * y + e0, c * x + d * y + n0) for x, y in pts_px]


def strip_small_holes(geom, min_hole_m2: float = MIN_REAL_HOLE_M2):
    if geom is None or geom.is_empty:
        return geom, 0
    parts = geom.geoms if isinstance(geom, MultiPolygon) else [geom]
    new_parts = []
    removed = 0
    for p in parts:
        if p.area <= 0:
            continue
        keep_holes = []
        for h in p.interiors:
            if Polygon(h).area >= min_hole_m2:
                keep_holes.append(h)
            else:
                removed += 1
        new_parts.append(Polygon(p.exterior, keep_holes))
    if not new_parts:
        return Polygon(), removed
    out = new_parts[0] if len(new_parts) == 1 else MultiPolygon(new_parts)
    if not out.is_valid:
        out = shapely.make_valid(out)
    return to_multipolygon(out) or out, removed


def load_roll_index():
    roll = json.load(open(C.TAX_ROLL_JSON))
    by_pid = defaultdict(list)
    by_pid_flat = defaultdict(list)
    for rec in roll["records"]:
        ml = rec.get("map_lot")
        if not ml or ml.get("is_utility"):
            continue
        all_lots = [ml] + (rec.get("extra_lots") or [])
        for idx, lot_d in enumerate(all_lots):
            pid = lot_d["parcelid"]
            entry = {**rec, "_is_extra_lot": idx > 0}
            by_pid[pid].append(entry)
            flat_key = f"{lot_d['map_num']}-{lot_d['lot'].replace('-', '')}"
            by_pid_flat[flat_key].append(entry)
    return roll, by_pid, by_pid_flat


def load_overrides():
    path = os.path.join(C.PKG_DIR, "sheet_overrides.json")
    if os.path.exists(path):
        return json.load(open(path))
    return {}


def main():
    C.ensure_dirs()
    georef = json.load(open(C.GEOREF_JSON))
    roll, by_pid, by_pid_flat = load_roll_index()
    overrides = load_overrides()
    from geo_utils import load_cousub_utm
    bdy_u = load_cousub_utm()
    bdy_clip = bdy_u.buffer(25.0)

    raw_items = []
    dropped_oot = 0
    order = C.INSET_MAPS + C.RURAL_MAPS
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
        set_labels = ov_m.get("labels", {})
        aff = georef[m]["px_to_utm"]

        for p in raw["polys"]:
            sid = str(p["id"])
            if sid in drop_ids:
                continue
            if p["drop"] and sid not in force_keep:
                continue
            ext_u = apply_affine(p["rings"][0], aff)
            holes_u = [apply_affine(h, aff) for h in p["rings"][1:]]
            g = Polygon(ext_u, holes_u)
            if not g.is_valid:
                g = shapely.make_valid(g)
            g = to_multipolygon(g)
            if g is None or g.is_empty or g.area < MIN_SLIVER_M2:
                continue

            # Drop out-of-town neighbor margins (Kingfield, Lexington, Freeman, Embden, Anson, New Vineyard)
            in_frac = g.intersection(bdy_u).area / max(g.area, 1.0)
            if in_frac < 0.05:
                dropped_oot += 1
                continue

            label_raw = ""
            tgt_map = m
            lot = None
            is_po = False
            verified = False
            if sid in set_labels:
                lbl = str(set_labels[sid]).strip().upper()
                verified = True
                label_raw = f"OVR:{lbl}"
                if lbl.startswith("@"):
                    parts = lbl[1:].split("-", 1)
                    tgt_map, lot = str(int(parts[0])), parts[1]
                    is_po = (tgt_map != m)
                elif lbl.startswith("P/O "):
                    parts = lbl[4:].strip().split("-", 1)
                    tgt_map, lot = str(int(parts[0])), parts[1]
                    is_po = True
                else:
                    lot = lbl
            elif sid in ocr:
                o = ocr[sid]
                label_raw = o.get("raw", "")
                if o.get("lot"):
                    tgt_map = o.get("target_map") or m
                    lot = o["lot"]
                    is_po = bool(o.get("is_po", False))

            # Drop unlabeled neighbor-town margin strips straddling the town line
            if not lot and in_frac < 0.45:
                dropped_oot += 1
                continue

            # Clip to town boundary (+25 m tolerance for TIGER vs tax-map linework offset)
            if not bdy_clip.contains(g):
                g = to_multipolygon(shapely.make_valid(g.intersection(bdy_clip)))
                if g is None or g.is_empty or g.area < MIN_SLIVER_M2:
                    dropped_oot += 1
                    continue

            raw_items.append({
                "src_map": m,
                "src_page": C.sheet_pdf_page(m),
                "raw_id": p["id"],
                "kind": C.MAP_KIND[m],
                "target_map": str(tgt_map),
                "lot": lot,
                "is_po": is_po,
                "label_raw": label_raw,
                "verified": verified,
                "geom": g,
            })

    insets = [x for x in raw_items if x["kind"] != "rural"]
    rurals = [x for x in raw_items if x["kind"] == "rural"]
    insets.sort(key=lambda x: (0 if x["lot"] else 1, x["geom"].area))
    rurals.sort(key=lambda x: (0 if x["lot"] else 1, 0 if not x["is_po"] else 1, x["geom"].area))
    ordered = insets + rurals

    accepted_geoms = []
    accepted_items = []
    dropped_slivers = 0
    for item in ordered:
        g = item["geom"]
        if accepted_geoms:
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

    grouped = defaultdict(list)
    unlabeled_idx = 0
    for item in accepted_items:
        if item["lot"]:
            pid = f"{item['target_map']}-{item['lot']}"
            grouped[pid].append(item)
        else:
            unlabeled_idx += 1
            pid = f"{item['src_map']}-UNL-{unlabeled_idx:03d}"
            grouped[pid].append(item)

    final_feats = []
    total_holes_removed = 0
    used_accounts = set()

    for pid in sorted(grouped.keys(), key=lambda s: (int(s.split("-")[0]), s)):
        items = grouped[pid]
        items_sorted = sorted(
            items,
            key=lambda x: (0 if x["verified"] else 1, 0 if not x["is_po"] else 1, 0 if x["kind"] != "rural" else 1, -x["geom"].area),
        )
        lead = items_sorted[0]
        merged_u = to_multipolygon(unary_union([x["geom"] for x in items]))
        if merged_u is None or merged_u.is_empty:
            continue
        merged_u, n_rem = strip_small_holes(merged_u, min_hole_m2=MIN_REAL_HOLE_M2)
        total_holes_removed += n_rem
        if merged_u is None or merged_u.is_empty or merged_u.area < MIN_SLIVER_M2:
            continue

        geom_wgs = to_multipolygon(clean_wgs84(to_geo(merged_u)))
        if geom_wgs is None or geom_wgs.is_empty:
            continue
        calc_ac = round(geodesic_area_acres(geom_wgs), 3)

        matched_recs = []
        match_type = "unmatched"
        if pid in by_pid:
            matched_recs = list(by_pid[pid])
            match_type = "exact"
        elif lead["lot"]:
            fkey = f"{lead['target_map']}-{lead['lot'].replace('-', '')}"
            if fkey in by_pid_flat and len({r["parcelid"] for r in by_pid_flat[fkey]}) == 1:
                matched_recs = list(by_pid_flat[fkey])
                match_type = "exact_norm"

        primary = None
        secondary = []
        if matched_recs:
            matched_recs.sort(key=lambda r: (1 if r["_is_extra_lot"] else 0, -(r["land_value"] or 0), -(r["total_value"] or 0)))
            primary = matched_recs[0]
            if primary["_is_extra_lot"] and match_type == "exact":
                match_type = "multi_lot_extra"
            used_accounts.add(primary["account"])
            seen_sec = {primary["account"]}
            for r in matched_recs[1:]:
                if r["account"] in seen_sec:
                    continue
                seen_sec.add(r["account"])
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

    # Final ZERO-overlap + interior-hole sliver guard in UTM after WGS84 precision rounding
    wgs_geoms_u = [shapely.make_valid(to_utm(shape(ft["geometry"]))) for ft in final_feats]
    kept_feats = []
    kept_u = []
    for ft, gu in zip(final_feats, wgs_geoms_u):
        hits = []
        minx, miny, maxx, maxy = gu.bounds
        for kg in kept_u:
            kx0, ky0, kx1, ky1 = kg.bounds
            if kx1 > minx and kx0 < maxx and ky1 > miny and ky0 < maxy:
                if kg.intersects(gu) and kg.intersection(gu).area > 0.005:
                    hits.append(kg)
        if hits:
            gu = to_multipolygon(shapely.make_valid(gu.difference(unary_union([h.buffer(0.03) for h in hits]))))
            if gu is None or gu.is_empty or gu.area < 1.0:
                continue
            gu, n_rem2 = strip_small_holes(gu, min_hole_m2=MIN_REAL_HOLE_M2)
            total_holes_removed += n_rem2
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
            gu = shapely.make_valid(to_utm(gw))
        kept_feats.append(ft)
        kept_u.append(gu)
    final_feats = kept_feats

    write_geojsonl(final_feats, C.PARCELS_GEOJSONL)
    by_sheet = defaultdict(list)
    for ft in final_feats:
        by_sheet[ft["properties"]["map"]].append(ft)
    for m in C.ALL_MAPS:
        write_geojsonl(by_sheet.get(m, []), os.path.join(C.BY_SHEET_DIR, f"map_{int(m):02d}.geojsonl"))

    all_ml_accts = {r["account"] for r in roll["records"] if r["map_lot"] and not r["map_lot"].get("is_utility")}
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
        if r["account"] in all_ml_accts and r["account"] not in used_accounts
    ]
    ubm = defaultdict(list)
    for u in unlinked:
        ubm[u["parcelid"].split("-")[0]].append(u["parcelid"])
    recon = {
        "final_parcels": len(final_feats),
        "dropped_slivers": dropped_slivers,
        "holes_removed": total_holes_removed,
        "with_lot": sum(1 for ft in final_feats if ft["properties"]["lot"]),
        "linked_parcels": sum(1 for ft in final_feats if ft["properties"]["tax_account"] is not None),
        "linked_accounts": len(used_accounts & all_ml_accts),
        "roll_ml_accounts": len(all_ml_accts),
        "pct_linked": round(100.0 * len(used_accounts & all_ml_accts) / max(len(all_ml_accts), 1), 2),
        "unlinked_count": len(unlinked),
        "unlinked_by_map": {k: sorted(v) for k, v in sorted(ubm.items(), key=lambda kv: int(kv[0]))},
        "unlinked": unlinked,
    }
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
