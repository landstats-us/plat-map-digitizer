"""Stage 5: merge all 13 georeferenced, labeled Wellington, ME tax-map sheets into a
strict zero-overlap, boundary-clipped, 2026-roll-enriched parcel layer.

Outputs:
  * output/wellington/parcels.geojsonl
  * output/wellington/reconciliation_2026.json
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict

from shapely import STRtree
from shapely.geometry import MultiPolygon, Polygon, mapping
from shapely.ops import transform, unary_union

import config as C
import geo_utils as G
import georeference as GR


def load_overrides() -> dict:
    if os.path.exists(C.OVERRIDES_JSON):
        with open(C.OVERRIDES_JSON) as f:
            return json.load(f)
    return {}


def canon_lot(lot: str | None) -> str | None:
    if not lot:
        return None
    lot = lot.strip().upper().replace("–", "-").replace("—", "-")
    parts = [p.strip() for p in lot.split("-") if p.strip()]
    if not parts:
        return None
    norm = []
    for p in parts:
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        norm.append(f"{int(m.group(1))}{m.group(2)}" if m else p)
    return "-".join(norm)


def build_roll_index(roll: dict):
    by_key = {}
    leased_by_parent = defaultdict(list)
    by_map_prefix = defaultdict(list)
    for r in roll["records"]:
        by_key[r["canonical_key"]] = r
        if r.get("is_leased_sub") and r.get("parent_key"):
            leased_by_parent[r["parent_key"]].append(r)
        by_map_prefix[r["map"]].append(r)
    return by_key, leased_by_parent, by_map_prefix


def main() -> None:
    C.ensure_dirs()
    georef = json.load(open(C.GEOREF_JSON))
    roll = json.load(open(C.TAX_ROLL_JSON))
    overrides = load_overrides()
    by_key, leased_by_parent, _ = build_roll_index(roll)

    cousub_utm = G.load_cousub_geo(C.UTM_EPSG)

    # Collect raw candidate polygons in EPSG:26919
    candidates = []
    for s in sorted(C.SHEETS, key=lambda k: int(k)):
        lpath = os.path.join(C.WORK_DIR, f"map_{s}.labeled.json")
        if not os.path.exists(lpath):
            print(f"WARN: missing {lpath}", flush=True)
            continue
        ldata = json.load(open(lpath))
        gr = georef[s]
        ov = overrides.get(s, {})
        drop_ids = {int(i) for i in ov.get("drop_ids", [])}
        label_map = {int(k): v for k, v in ov.get("label_map", {}).items()}
        map_ov = {int(k): str(v) for k, v in ov.get("map_override", {}).items()}
        extra_secs = {int(k): v for k, v in ov.get("secondary_keys", {}).items()}

        tier = 0 if C.SHEETS[s]["kind"] == "village" else 1
        for p in ldata["parcels"]:
            pid_raw = int(p["id"])
            if pid_raw in drop_ids:
                continue
            # Build UTM Polygon
            ext_xy = p["rings"][0]
            e, n = GR.img_to_utm(
                __import__("numpy").asarray(ext_xy, dtype=float),
                gr["cx_px"], gr["cy_px"], gr["scale_m_per_px"], gr["theta_deg"], gr["e0"], gr["n0"],
            )
            ext_utm = list(zip(e.tolist(), n.tolist()))
            holes_utm = []
            for hr in p["rings"][1:]:
                he, hn = GR.img_to_utm(
                    __import__("numpy").asarray(hr, dtype=float),
                    gr["cx_px"], gr["cy_px"], gr["scale_m_per_px"], gr["theta_deg"], gr["e0"], gr["n0"],
                )
                holes_utm.append(list(zip(he.tolist(), hn.tolist())))
            try:
                g = Polygon(ext_utm, holes_utm)
                if not g.is_valid:
                    g = g.buffer(0)
            except Exception:
                continue
            # Clip to town boundary
            g = g.intersection(cousub_utm)
            g = G.to_multipolygon(g)
            if g is None or g.area < 120.0:
                continue

            lot = label_map.get(pid_raw, p.get("lot_label"))
            lot = canon_lot(lot)
            eff_map = map_ov.get(pid_raw, s)
            canon_key = f"{eff_map}-{lot}" if lot else None

            candidates.append({
                "sheet": s,
                "raw_id": pid_raw,
                "tier": tier,
                "eff_map": eff_map,
                "lot": lot,
                "canon_key": canon_key,
                "has_label": lot is not None,
                "in_roll": canon_key in by_key if canon_key else False,
                "extra_sec_keys": extra_secs.get(pid_raw, []),
                "geom": g,
                "orig_area": g.area,
            })

    # Sort: Map 13 village first, then roll-matched labeled, then other labeled, then unlabeled; smallest first
    candidates.sort(key=lambda c: (c["tier"], 0 if c["in_roll"] else (1 if c["has_label"] else 2), c["orig_area"]))

    # Progressive disjoint subtraction in EPSG:26919
    placed = []
    placed_geoms = []
    holes_dropped_utm = 0
    for c in candidates:
        g = c["geom"]
        if placed_geoms:
            # Fast bbox overlap filter using STRtree
            tree = STRtree(placed_geoms) if len(placed_geoms) % 50 == 0 or True else None
            hits = tree.query(g)
            occ = [placed_geoms[j] for j in hits if placed_geoms[j].intersects(g)]
            if occ:
                g = g.difference(unary_union(occ))
        g = G.to_multipolygon(g)
        if g is None:
            continue
        min_keep = 120.0 if c["has_label"] else 2000.0
        if g.area < min_keep:
            continue
        g, hd = G.drop_sliver_holes(g, min_area_m2=50.0, min_compact=0.08)
        holes_dropped_utm += hd
        if g is None or g.area < min_keep:
            continue
        c["geom"] = g
        placed.append(c)
        placed_geoms.append(g)

    print(f"Disjoint placed pieces: {len(placed)} (dropped {holes_dropped_utm} UTM sliver holes)")

    # Group by canon_key (dissolve multi-part & cross-sheet continuations)
    grouped: dict[str, list[dict]] = defaultdict(list)
    unlabeled_idx = 0
    for c in placed:
        if c["canon_key"]:
            grouped[c["canon_key"]].append(c)
        else:
            unlabeled_idx += 1
            grouped[f"UNL-{c['sheet']}-{unlabeled_idx:03d}"].append(c)

    merged = []
    matched_accounts: set[int] = set()
    for key in sorted(grouped):
        items = grouped[key]
        is_unl = key.startswith("UNL-")
        g = G.to_multipolygon(unary_union([it["geom"] for it in items]))
        if g is None:
            continue
        g, hd = G.drop_sliver_holes(g, min_area_m2=50.0, min_compact=0.08)
        holes_dropped_utm += hd
        if g is None:
            continue
        sheets_src = sorted({it["sheet"] for it in items}, key=lambda x: int(x))
        primary_sheet = items[0]["sheet"]
        eff_map = items[0]["eff_map"] if not is_unl else primary_sheet
        lot = items[0]["lot"] if not is_unl else None

        # Join 2026 Valuation Book
        rec = by_key.get(key) if not is_unl else None
        sec_recs = []
        if not is_unl:
            for sr in leased_by_parent.get(key, []):
                sec_recs.append(sr)
            extra_keys = []
            for it in items:
                extra_keys.extend(it["extra_sec_keys"])
            for ek in dict.fromkeys(extra_keys):
                if ek in by_key and ek != key:
                    sec_recs.append(by_key[ek])
        # Deduplicate sec_recs by account
        seen_accts = {rec["account"]} if rec else set()
        sec_clean = []
        for sr in sec_recs:
            if sr["account"] not in seen_accts:
                seen_accts.add(sr["account"])
                sec_clean.append({
                    "account": sr["account"],
                    "map_lot_raw": sr["map_lot_raw"],
                    "canonical_key": sr["canonical_key"],
                    "owner": sr["owner"],
                    "total_value": sr["total_value"],
                    "tax_amount": sr["tax_amount"],
                    "is_leased_sub": sr["is_leased_sub"],
                })
        if rec:
            matched_accounts.add(rec["account"])
        for sr in sec_clean:
            matched_accounts.add(sr["account"])

        # Synthetic parcelid for unlabeled pieces
        parcelid = key if not is_unl else f"M{primary_sheet}-UNK{items[0]['raw_id']:03d}"

        merged.append({
            "parcelid": parcelid,
            "map": eff_map,
            "lot": lot,
            "source_sheets": ",".join(sheets_src),
            "parts_dissolved": len(items),
            "geom_utm": g,
            "rec": rec,
            "secondary_accounts": sec_clean,
        })

    # Ensure unique parcelids
    pid_counts = Counter(m["parcelid"] for m in merged)
    seen_pid = Counter()
    for m in merged:
        p = m["parcelid"]
        if pid_counts[p] > 1:
            seen_pid[p] += 1
            m["parcelid"] = f"{p}~P{seen_pid[p]}"

    # Project to WGS84, round to 7 decimals, enforce strict zero-overlap after rounding
    wgs_geoms = []
    for m in merged:
        gw = transform(G.UTM_TO_WGS.transform, m["geom_utm"])
        gw = G.round_coords_wgs84(gw, 7)
        gw = G.to_multipolygon(gw)
        wgs_geoms.append(gw)

    # Iterative post-WGS84 overlap shaving (> 0.25 m^2)
    shaved = 0
    for it_pass in range(5):
        tree = STRtree(wgs_geoms)
        n_ov = 0
        for i in range(len(wgs_geoms)):
            gi = wgs_geoms[i]
            if gi is None or gi.is_empty:
                continue
            for j in tree.query(gi):
                if j <= i:
                    continue
                gj = wgs_geoms[j]
                if gj is None or gj.is_empty or not gi.intersects(gj):
                    continue
                inter = gi.intersection(gj)
                if inter.is_empty:
                    continue
                ov_ac = G.geodesic_acres(inter)
                ov_m2 = ov_ac * C.SQ_M_PER_ACRE
                if ov_m2 > 0.25:
                    n_ov += 1
                    shaved += 1
                    # Shave from the larger polygon so tiny village lots keep exact edges
                    if gi.area >= gj.area:
                        ni = G.to_multipolygon(gi.difference(gj.buffer(2e-6)))
                        if ni is not None:
                            gi = G.round_coords_wgs84(ni, 7)
                            wgs_geoms[i] = gi
                    else:
                        nj = G.to_multipolygon(gj.difference(gi.buffer(2e-6)))
                        if nj is not None:
                            wgs_geoms[j] = G.round_coords_wgs84(nj, 7)
        if n_ov == 0:
            break

    # Final sliver-hole guard in UTM round-trip & clip to WGS84 boundary
    cousub_wgs = G.load_cousub_geo("EPSG:4326")
    final_geoms = []
    final_meta = []
    for m, gw in zip(merged, wgs_geoms):
        if gw is None or gw.is_empty:
            continue
        gw = G.to_multipolygon(gw.intersection(cousub_wgs))
        if gw is None or gw.is_empty:
            continue
        gu = transform(G.WGS_TO_UTM.transform, gw)
        gu2, _ = G.drop_sliver_holes(gu, min_area_m2=50.0, min_compact=0.08)
        if gu2 is None:
            continue
        gw = G.round_coords_wgs84(G.to_multipolygon(transform(G.UTM_TO_WGS.transform, gu2)), 7)
        if gw is None or gw.is_empty:
            continue
        final_geoms.append(gw)
        final_meta.append(m)

    # Final strict UTM zero-overlap check (> 0.25 m^2) after round-trip rounding
    for _pass in range(5):
        utms = [transform(G.WGS_TO_UTM.transform, g) for g in final_geoms]
        tree = STRtree(utms)
        n_ov = 0
        for i in range(len(utms)):
            gi = utms[i]
            for j in tree.query(gi):
                if j <= i:
                    continue
                gj = utms[j]
                if not gi.intersects(gj):
                    continue
                inter = gi.intersection(gj)
                if inter.area > 0.25:
                    n_ov += 1
                    shaved += 1
                    if gi.area >= gj.area:
                        ni = G.to_multipolygon(gi.difference(gj.buffer(0.25)))
                        if ni is not None:
                            utms[i] = ni
                            gi = ni
                            final_geoms[i] = G.round_coords_wgs84(G.to_multipolygon(transform(G.UTM_TO_WGS.transform, ni)), 7)
                    else:
                        nj = G.to_multipolygon(gj.difference(gi.buffer(0.25)))
                        if nj is not None:
                            utms[j] = nj
                            final_geoms[j] = G.round_coords_wgs84(G.to_multipolygon(transform(G.UTM_TO_WGS.transform, nj)), 7)
        if n_ov == 0:
            break

    features = []
    for m, gw in zip(final_meta, final_geoms):
        if gw is None or gw.is_empty:
            continue
        calc_ac = round(G.geodesic_acres(gw), 4)
        if calc_ac < 0.01:
            continue

        rec = m["rec"]
        props = {
            "parcelid": m["parcelid"],
            "map": m["map"],
            "lot": m["lot"],
            "map_lot_raw": rec["map_lot_raw"] if rec else None,
            "tax_account": rec["account"] if rec else None,
            "owner": rec["owner"] if rec else None,
            "mailing_addr": rec["mailing_addr"] if rec else None,
            "situs_addr": rec["situs_addr"] if rec else None,
            "calcacres": calc_ac,
            "land_value": rec["land_value"] if rec else None,
            "building_value": rec["building_value"] if rec else None,
            "exempt_value": rec["exempt_value"] if rec else None,
            "net_value": rec["net_value"] if rec else None,
            "total_value": rec["total_value"] if rec else None,
            "tax_2026": rec["tax_amount"] if rec else None,
            "exemptions": ",".join(rec["exemptions"]) if (rec and rec.get("exemptions")) else None,
            "deed_ref": rec["deed_ref"] if rec else None,
            "book": rec["book"] if rec else None,
            "page": rec["page_ref"] if rec else None,
            "softwood_acres": rec["softwood_acres"] if rec else None,
            "hardwood_acres": rec["hardwood_acres"] if rec else None,
            "mixedwood_acres": rec["mixedwood_acres"] if rec else None,
            "tg_total_acres": rec["tg_total_acres"] if rec else None,
            "source_sheets": m["source_sheets"],
            "parts_dissolved": m["parts_dissolved"],
            "roll_matched": rec is not None,
            "secondary_accounts": m["secondary_accounts"] if m["secondary_accounts"] else None,
            "n_secondary_accounts": len(m["secondary_accounts"]),
            "source_url": C.MAP_URLS.get(m["map"], C.PORTAL_URL),
            "portal_url": C.PORTAL_URL,
        }
        features.append({"type": "Feature", "properties": props, "geometry": mapping(gw)})

    with open(C.PARCELS_GEOJSONL, "w") as f:
        for ft in features:
            f.write(json.dumps(ft) + "\n")

    # Reconciliation summary
    re_accts = [r for r in roll["records"] if not r["is_utility_or_blank"] and not r["is_personal_only"]]
    # Flag town-wide utility corridor account 01-99-00-00 (CENTRAL MAINE POWER, $1,133,396, no polygon on SLF maps)
    re_parcelable = [r for r in re_accts if r["canonical_key"] != "1-99"]
    matched_re = [r for r in re_accts if r["account"] in matched_accounts]
    unmatched_re = [r for r in re_accts if r["account"] not in matched_accounts]
    val_total = round(sum(r["total_value"] for r in re_accts), 2)
    val_parcelable = round(sum(r["total_value"] for r in re_parcelable), 2)
    val_matched = round(sum(r["total_value"] for r in matched_re), 2)

    recon = {
        "tax_year": C.TAX_YEAR,
        "n_roll_total": len(roll["records"]),
        "n_roll_real_estate": len(re_accts),
        "n_roll_parcelable": len(re_parcelable),
        "n_matched_real_estate": len(matched_re),
        "pct_matched_real_estate": round(100.0 * len(matched_re) / max(1, len(re_accts)), 2),
        "pct_matched_parcelable": round(100.0 * len(matched_re) / max(1, len(re_parcelable)), 2),
        "value_roll_real_estate": val_total,
        "value_roll_parcelable": val_parcelable,
        "value_matched_real_estate": val_matched,
        "pct_value_matched": round(100.0 * val_matched / max(1.0, val_total), 2),
        "pct_value_matched_parcelable": round(100.0 * val_matched / max(1.0, val_parcelable), 2),
        "n_parcels_out": len(features),
        "n_labeled_out": sum(1 for ft in features if ft["properties"]["lot"] is not None),
        "n_roll_linked_polys": sum(1 for ft in features if ft["properties"]["roll_matched"]),
        "total_calcacres": round(sum(ft["properties"]["calcacres"] for ft in features), 2),
        "post_wgs84_shaves": shaved,
        "unmatched_accounts": [
            {
                "account": r["account"],
                "map_lot_raw": r["map_lot_raw"],
                "canonical_key": r["canonical_key"],
                "owner": r["owner"],
                "total_value": r["total_value"],
                "situs_addr": r["situs_addr"],
                "is_leased_sub": r["is_leased_sub"],
            }
            for r in unmatched_re
        ],
    }
    with open(C.RECON_JSON, "w") as f:
        json.dump(recon, f, indent=2)

    print(
        f"Merged {len(features)} parcels ({recon['n_labeled_out']} labeled, {recon['n_roll_linked_polys']} roll-linked, "
        f"{recon['total_calcacres']:,.1f} ac / {C.TOWN_ACRES_REF:,.1f} ac = {100*recon['total_calcacres']/C.TOWN_ACRES_REF:.2f}%)"
    )
    print(
        f"RE accounts linked: {len(matched_re)}/{len(re_accts)} ({recon['pct_matched_real_estate']:.2f}%; "
        f"{recon['pct_matched_parcelable']:.2f}% excl. 1-99 CMP) | "
        f"value: ${val_matched:,.0f}/${val_total:,.0f} ({recon['pct_value_matched']:.2f}%; "
        f"{recon['pct_value_matched_parcelable']:.2f}% excl. CMP) | shaves={shaved}"
    )
    print(f"Unmatched RE accounts: {len(unmatched_re)}")


if __name__ == "__main__":
    main()
