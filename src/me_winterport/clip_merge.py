"""Transform, stitch, clip, deduplicate, and join all 19 verified Winterport, ME sheets
to BOTH the 2023-2024 commitment book (primary reconciliation against April 1, 2023 maps)
and the 2027 commitment book (07/16/2026, latest official owner/assessment/deed enrichment).

Priority order: Urban sheets (U01..U06, 1"=100') first, then Rural sheets (R01..R13, 1"=400').
Overlaps between adjacent sheets are resolved cleanly (difference against accepted union).
Same-(map_code, lot_canon) straddling polygons are dissolved into a single MultiPolygon.
All geometries are clipped to the authoritative TIGER Winterport boundary (2302786760).
"""
from __future__ import annotations
import json
import math
import os
import re
from collections import Counter, defaultdict
from shapely import STRtree
from shapely.geometry import Polygon, MultiPolygon, shape, mapping
from shapely.ops import unary_union
import config as C
import geo_utils as G


DEED_BP_RE = re.compile(r"\bB(\d+)P(\d+)\b", re.I)


def _apply_rigid(x: float, y: float, tf: dict) -> tuple[float, float]:
    th = math.radians(tf["theta_ccw_deg"])
    lx = (x - tf["cx"]) * tf["m_per_pt"]
    ly = -(y - tf["cy"]) * tf["m_per_pt"]
    ca, sa = math.cos(th), math.sin(th)
    return (lx * ca - ly * sa + tf["tx"], lx * sa + ly * ca + tf["ty"])


def _index_roll(roll_json: dict) -> tuple[dict, dict, dict]:
    """Return (by_pid, by_map_lot_alt, by_acct)."""
    by_pid = defaultdict(list)
    by_alt = defaultdict(list)
    by_acct = {}
    for rec in roll_json["records"]:
        by_acct[rec["account"]] = rec
        ml = rec.get("map_lot")
        if not ml:
            continue
        pid = rec["parcelid"].upper()
        by_pid[pid].append(rec)
        # Also index alternate forms (dot sublot, comma-separated secondary lots)
        mcode = ml["map_code"]
        if ml.get("dot_lot"):
            by_alt[f"{mcode}-{ml['dot_lot'].upper()}"].append(rec)
        raw = rec.get("map_lot_raw") or ""
        if "," in raw:
            parts = [p.strip() for p in raw.split(",")]
            for p in parts[1:]:
                p_clean = p.upper().replace(".", "-")
                if re.match(r"^[RU]0?\d{1,2}-", p_clean):
                    m = re.match(r"^([RU])0?(\d{1,2})-(.+)$", p_clean)
                    if m:
                        by_alt[f"{m.group(1)}{int(m.group(2)):02d}-{m.group(3)}"].append(rec)
                else:
                    # strip leading zeros
                    m = re.match(r"^0*(\d+)(.*)$", p_clean)
                    if m:
                        by_alt[f"{mcode}-{m.group(1)}{m.group(2)}"].append(rec)
    return by_pid, by_alt, by_acct


def _lookup_roll(map_code: str, lot_canon: str | None, by_pid: dict, by_alt: dict):
    if not lot_canon:
        return [], "unlabeled"
    lc = lot_canon.upper().strip()
    pid = f"{map_code}-{lc}"
    if pid in by_pid:
        return by_pid[pid], "exact"
    dash = f"{map_code}-{lc.replace('.', '-')}"
    if dash in by_pid:
        return by_pid[dash], "exact"
    if pid in by_alt:
        return by_alt[pid], "alt"
    if dash in by_alt:
        return by_alt[dash], "alt"
    # Strip trailing -0 or leading zeros inside parts
    norm_parts = []
    for part in lc.replace(".", "-").split("-"):
        m = re.match(r"^0*(\d+)([A-Z]*)$", part)
        norm_parts.append(f"{m.group(1)}{m.group(2)}" if m else part)
    npid = f"{map_code}-{'-'.join(norm_parts)}"
    if npid in by_pid:
        return by_pid[npid], "norm"
    # Try matching base lot if exact sublot not found? ONLY when unique base-lot exists?
    # No — never guess across distinct sublots!
    return [], "unmatched"


def _parse_book_page(deed_ref: str | None) -> tuple[str | None, str | None]:
    if not deed_ref:
        return None, None
    m = DEED_BP_RE.search(deed_ref)
    if not m:
        return None, None
    return m.group(1), m.group(2)


def _pick_primary(recs: list[dict]) -> tuple[dict, list[dict]]:
    """Choose primary account when multiple accounts share a map-lot (e.g., land + leased bldg ON)."""
    ranked = sorted(
        recs,
        key=lambda r: (
            1 if (r.get("taxacres") or 0) > 0 else 0,
            1 if (r.get("land_value") or 0) > 0 else 0,
            r.get("total_value") or 0,
        ),
        reverse=True,
    )
    return ranked[0], ranked[1:]


def main():
    C.ensure_dirs()
    transforms = json.load(open(os.path.join(C.WORK_DIR, "transforms.json")))
    roll23 = json.load(open(C.TAX_ROLL_2023_JSON))
    roll27 = json.load(open(C.TAX_ROLL_2027_JSON))
    by_pid23, by_alt23, by_acct23 = _index_roll(roll23)
    by_pid27, by_alt27, by_acct27 = _index_roll(roll27)

    town_bdy_geo = G.load_geojson_geom(C.COUSUB_GEO)
    town_bdy = G.to_work(town_bdy_geo)

    # Process Urban sheets FIRST (1"=100' precision), then Rural sheets (1"=400')
    order = list(C.URBAN_SHEETS) + list(C.RURAL_SHEETS)
    raw_items = []
    sheet_stats = {}

    for s in order:
        vp = os.path.join(C.WORK_DIR, f"{s}.verified.json")
        if not os.path.exists(vp):
            raise FileNotFoundError(f"Missing verified sheet: {vp}")
        sd = json.load(open(vp))
        tf = transforms[s]
        for p in sd["parcels"]:
            rings_pdf = p.get("rings") or []
            if not rings_pdf or len(rings_pdf[0]) < 3:
                continue
            ext = [_apply_rigid(x, y, tf) for x, y in rings_pdf[0]]
            holes = [[_apply_rigid(x, y, tf) for x, y in h] for h in rings_pdf[1:] if len(h) >= 3]
            poly = G.clean_polygonal(Polygon(ext, holes))
            if poly is None or poly.area < 20.0:
                continue
            # Clip to town boundary
            clipped = G.clean_polygonal(poly.intersection(town_bdy))
            if clipped is None or clipped.area < 20.0:
                continue
            raw_items.append({
                "sheet": s,
                "map_code": sd["map_code"],
                "kind": sd["kind"],
                "lot_canon": p.get("lot_canon"),
                "lot_raw": p.get("lot_raw"),
                "is_partial": bool(p.get("is_partial", False)),
                "note": p.get("note", ""),
                "geom": clipped,
            })

    # Dissolve same-(map_code, lot_canon) partials when they live on different sheets or same sheet
    # Wait: keep distinct sheet precedence so Urban wins over Rural
    grouped = []
    seen_key_geoms = defaultdict(list)
    unlabeled_items = []
    for it in raw_items:
        lc = it["lot_canon"]
        if lc:
            seen_key_geoms[(it["map_code"], lc.upper())].append(it)
        else:
            unlabeled_items.append(it)

    for (mcode, lc), items in seen_key_geoms.items():
        # Prefer urban over rural if same parcelid appears in both (rare)
        urban = [x for x in items if x["kind"] == "urban"]
        use = urban if urban else items
        base = dict(use[0])
        if len(use) > 1:
            base["geom"] = G.clean_polygonal(unary_union([x["geom"] for x in use]))
            base["is_partial"] = False
            base["note"] = "; ".join(sorted({x["note"] for x in use if x["note"]}))
        if base["geom"] is not None:
            grouped.append(base)
    grouped.extend(unlabeled_items)

    # Sort: Urban first, then Rural, then labeled before unlabeled, then smaller area first
    grouped.sort(key=lambda x: (0 if x["kind"] == "urban" else 1, 0 if x["lot_canon"] else 1, x["geom"].area))

    # Remove overlaps cleanly (first-in wins; subtract accepted union).
    # Check both the periodic STRtree AND the unindexed tail so overlaps = 0!
    accepted_geoms = []
    accepted_items = []
    tree_rebuild_every = 200
    tree = None
    tree_len = 0
    for idx, it in enumerate(grouped):
        g = it["geom"]
        if accepted_geoms:
            if tree is None or (len(accepted_geoms) - tree_len) >= tree_rebuild_every:
                tree = STRtree(accepted_geoms)
                tree_len = len(accepted_geoms)
            hit_idxs = [int(h) for h in tree.query(g)]
            hit_idxs.extend(range(tree_len, len(accepted_geoms)))
            overlappers = [accepted_geoms[h] for h in hit_idxs if accepted_geoms[h].intersects(g)]
            if overlappers:
                cand_u = unary_union(overlappers)
                if not cand_u.is_empty:
                    g = G.clean_polygonal(g.difference(cand_u))
            if g is None or g.area < 20.0:
                continue
        it["geom"] = g
        accepted_geoms.append(g)
        accepted_items.append(it)

    # Assign unique parcelids & join 2023-2024 + 2027 commitment books
    unlab_seq = Counter()
    final_features = []
    per_sheet_feats = defaultdict(list)
    linked_accts_23 = set()
    linked_accts_27 = set()

    for it in accepted_items:
        mcode = it["map_code"]
        lc = it["lot_canon"]
        if lc:
            pid = f"{mcode}-{lc.upper()}"
        else:
            unlab_seq[mcode] += 1
            pid = f"{mcode}-UNK-{unlab_seq[mcode]:03d}"

        recs23, match23 = _lookup_roll(mcode, lc, by_pid23, by_alt23)
        recs27, match27 = _lookup_roll(mcode, lc, by_pid27, by_alt27)

        # GeoJSON WGS84 geometry (re-snapped and re-validated in 4326!)
        g_geo = G.round_geo_geom(G.to_geo(it["geom"]), nd=7)
        g_geo = G.ensure_multipolygon(g_geo)
        if g_geo is None or g_geo.is_empty:
            continue
        calc_ac = round(G.geodesic_acres(g_geo), 4)

        p23, sec23 = _pick_primary(recs23) if recs23 else (None, [])
        p27, sec27 = _pick_primary(recs27) if recs27 else (None, [])

        if p23:
            linked_accts_23.add(p23["account"])
            for srec in sec23:
                linked_accts_23.add(srec["account"])
        if p27:
            linked_accts_27.add(p27["account"])
            for srec in sec27:
                linked_accts_27.add(srec["account"])

        # Prefer 2027 (07/16/2026) roll values for current fields, keeping 2023-2024 verbatim for audit!
        cur_rec = p27 or p23
        cur_taxyear = 2026 if p27 else (2023 if p23 else None)
        book, page = _parse_book_page(cur_rec["deed_ref"] if cur_rec else None)

        tac = p23["taxacres"] if (p23 and p23.get("taxacres") is not None) else (p27["taxacres"] if p27 else None)
        area_ratio = round(calc_ac / tac, 3) if (tac and tac > 0) else None

        props = {
            "parcelid": pid,
            "map": mcode,
            "lot": lc.upper() if lc else None,
            "lot_raw": it.get("lot_raw"),
            "kind": it["kind"],
            "is_partial": it["is_partial"],
            "calcacres": calc_ac,
            "taxacres": tac,
            "area_ratio": area_ratio,
            # Reconciliation status vs 2023-2024 book (user's link) & 2027 book
            "tax_roll_match_2023": match23,
            "tax_roll_match_2027": match27,
            "tax_account": cur_rec["account"] if cur_rec else None,
            "tax_account_2023": p23["account"] if p23 else None,
            "tax_account_2027": p27["account"] if p27 else None,
            "map_lot_raw_2023": p23["map_lot_raw"] if p23 else None,
            "map_lot_raw_2027": p27["map_lot_raw"] if p27 else None,
            "taxyear": cur_taxyear,
            # Current best owner/address/assessment/deed
            "owner": cur_rec["owner"] if cur_rec else None,
            "mailing_addr": cur_rec["mailing_addr"] if cur_rec else None,
            "owner_city": cur_rec["owner_city"] if cur_rec else None,
            "owner_state": cur_rec["owner_state"] if cur_rec else None,
            "owner_zip": cur_rec["owner_zip"] if cur_rec else None,
            "situs_addr": cur_rec["situs_addr"] if cur_rec else None,
            "land_value": cur_rec["land_value"] if cur_rec else None,
            "building_value": cur_rec["building_value"] if cur_rec else None,
            "exempt_value": cur_rec["exempt_value"] if cur_rec else None,
            "total_value": cur_rec["total_value"] if cur_rec else None,
            "tax_amount": cur_rec["tax_amount"] if cur_rec else None,
            "exemptions": cur_rec["exemptions"] if cur_rec else None,
            "deed_ref": cur_rec["deed_ref"] if cur_rec else None,
            "book": book,
            "page": page,
            "sale_date": cur_rec["sale_date"] if cur_rec else None,
            # Explicit 2023-2024 snapshot fields for audit reconciliation
            "owner_2023": p23["owner"] if p23 else None,
            "land_value_2023": p23["land_value"] if p23 else None,
            "building_value_2023": p23["building_value"] if p23 else None,
            "exempt_value_2023": p23["exempt_value"] if p23 else None,
            "total_value_2023": p23["total_value"] if p23 else None,
            "tax_amount_2023": p23["tax_amount"] if p23 else None,
            "secondary_accounts_2023": [
                {"account": r["account"], "map_lot_raw": r["map_lot_raw"], "owner": r["owner"], "total_value": r["total_value"]}
                for r in sec23
            ] if sec23 else None,
            "secondary_accounts_2027": [
                {"account": r["account"], "map_lot_raw": r["map_lot_raw"], "owner": r["owner"], "total_value": r["total_value"]}
                for r in sec27
            ] if sec27 else None,
            "source_sheet": it["sheet"],
            "source_url": C.SHEETS[it["sheet"]]["url"],
            "tax_roll_2023_url": C.COMMITMENT_2023_URL,
            "tax_roll_2027_url": C.COMMITMENT_2027_URL,
            "note": it.get("note") or None,
        }
        ft = {"type": "Feature", "properties": props, "geometry": mapping(g_geo)}
        final_features.append(ft)
        per_sheet_feats[it["sheet"]].append(ft)

    G.write_geojsonl(C.PARCELS_GEOJSONL, final_features)
    for s, fts in per_sheet_feats.items():
        G.write_geojsonl(os.path.join(C.BY_SHEET_DIR, f"{s}.geojsonl"), fts)

    # Write detailed 2023-2024 reconciliation report
    ml_accts_23 = [r for r in roll23["records"] if r.get("map_lot")]
    unlinked_23 = [
        {"account": r["account"], "map_lot_raw": r["map_lot_raw"], "parcelid": r["parcelid"],
         "owner": r["owner"], "taxacres": r["taxacres"], "total_value": r["total_value"]}
        for r in ml_accts_23 if r["account"] not in linked_accts_23
    ]
    val_linked_23 = sum(by_acct23[a]["total_value"] for a in linked_accts_23 if a in by_acct23)
    val_total_23 = roll23["final_totals"]["total"]
    val_linked_27 = sum(by_acct27[a]["total_value"] for a in linked_accts_27 if a in by_acct27)
    val_total_27 = roll27["final_totals"]["total"]

    recon = {
        "total_parcels": len(final_features),
        "with_lot_label": sum(1 for f in final_features if f["properties"]["lot"]),
        "linked_2023_parcels": sum(1 for f in final_features if f["properties"]["tax_account_2023"] is not None),
        "linked_2023_accounts": len(linked_accts_23),
        "roll_2023_with_ml_accounts": len(ml_accts_23),
        "roll_2023_total_accounts": roll23["record_count"],
        "roll_2023_value_linked": val_linked_23,
        "roll_2023_value_total": val_total_23,
        "roll_2023_value_pct": round(100.0 * val_linked_23 / max(1, val_total_23), 2),
        "linked_2027_parcels": sum(1 for f in final_features if f["properties"]["tax_account_2027"] is not None),
        "linked_2027_accounts": len(linked_accts_27),
        "roll_2027_value_linked": val_linked_27,
        "roll_2027_value_total": val_total_27,
        "roll_2027_value_pct": round(100.0 * val_linked_27 / max(1, val_total_27), 2),
        "unlinked_2023_ml_accounts": unlinked_23,
    }
    recon_path = os.path.join(C.OUTPUT_DIR, "reconciliation_2023_2024.json")
    with open(recon_path, "w") as f:
        json.dump(recon, f, indent=2)

    print(
        f"Wrote {len(final_features)} parcels to {C.PARCELS_GEOJSONL}\n"
        f"  2023-2024 roll: {recon['linked_2023_accounts']}/{recon['roll_2023_with_ml_accounts']} ml-accts "
        f"(${val_linked_23:,} / ${val_total_23:,} = {recon['roll_2023_value_pct']:.2f}%)\n"
        f"  2027 roll:      {recon['linked_2027_accounts']}/{roll27['with_map_lot']} ml-accts "
        f"(${val_linked_27:,} / ${val_total_27:,} = {recon['roll_2027_value_pct']:.2f}%)"
    )


if __name__ == "__main__":
    main()
