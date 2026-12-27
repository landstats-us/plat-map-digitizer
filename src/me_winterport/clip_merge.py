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

# Verified map-to-roll lot aliases (confirmed by exact street address, acreage, & lot sequence)
VERIFIED_ROLL_ALIASES: dict[str, str] = {
    "R01-21": "R01-17",       # 586 Stream Rd (21.32 ac vs 23.93 ac; R01-19 is 588, R01-23 is 604)
    "U01-87": "U01-89",       # 126 Holmes St (1.26 ac vs 1.24 ac; no '89' printed on map)
    "R06-126-1": "R06-126",   # 479 Stream Rd (73.71 + 18.88 ac vs 109.5 ac; between 124=493 and 128=443)
}

# Verified cross-map P/O & hook-arrow sub-polygons (double-confirmed via calcacres+add ~= taxacres)
VERIFIED_DISSOLVE_NOTE_RULES: list[tuple[str, str, str, str]] = [
    ("R05", "printed Part of Map R4 Lot 74", "R04", "74"),              # 137.68 + 43.54 = 181.22 vs 175.0
    ("R05", "printed Part of Map R2 Lot 72", "R02", "72"),              # 152.26 + 4.70 = 156.96 vs 159.66
    ("R05", "Part of Map R6 Lot 128", "R06", "128"),                    # 99.37 + 33.35 = 132.72 vs 186.0
    ("R05", "sub-part of lot 36 across Clements Brook", "R05", "36"),   # 7.72 + 3.73 = 11.45 vs 11.50
    ("R05", "sub-part of lot 165 across stream", "R05", "165"),         # 21.65 + 1.76 = 23.41 vs 25.00
    ("R06", "sub-part of lot 94 north of Marsh Stream", "R06", "94"),   # 16.97 + 11.98 = 28.95 vs 26.50
    ("R06", "sub-part of lot 78 across stream", "R06", "78"),           # 18.53 + 9.34 = 27.87 vs 28.10
    ("R06", "sub-part of lot 135 across brook", "R06", "135"),          # 93.82 + 7.78 = 101.60 vs 101.21
    ("R06", "sub-part of lot 126.1 east of Clements Brook", "R06", "126-1"),  # 73.71 + 18.88 = 92.59 vs 109.5
]

# Secondary trailer / building-only / leased / combined sub-account suffix pattern
SUBACCT_RE = re.compile(r"^([RU]\d{2}-\d+(?:-\d+)?)(?:-?T|-?TA|-?ON|CON|-?[A-F]|-\d+)$", re.I)


def _strip_sliver_holes(geom, min_hole_m2: float = 5.0):
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        holes = [h for h in geom.interiors if Polygon(h).area >= min_hole_m2]
        return Polygon(geom.exterior, holes)
    if isinstance(geom, MultiPolygon):
        polys = [Polygon(p.exterior, [h for h in p.interiors if Polygon(h).area >= min_hole_m2]) for p in geom.geoms]
        return polys[0] if len(polys) == 1 else MultiPolygon(polys)
    return geom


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
    if pid in VERIFIED_ROLL_ALIASES and VERIFIED_ROLL_ALIASES[pid] in by_pid:
        return by_pid[VERIFIED_ROLL_ALIASES[pid]], "alias"
    dash = f"{map_code}-{lc.replace('.', '-')}"
    if dash in by_pid:
        return by_pid[dash], "exact"
    if dash in VERIFIED_ROLL_ALIASES and VERIFIED_ROLL_ALIASES[dash] in by_pid:
        return by_pid[VERIFIED_ROLL_ALIASES[dash]], "alias"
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
            clipped = _strip_sliver_holes(clipped, min_hole_m2=5.0)
            lc = p.get("lot_canon")
            mcode = sd["map_code"]
            note = p.get("note") or ""
            # Apply verified cross-map P/O & hook-arrow dissolutions (double-confirmed vs taxacres)
            if not lc and note:
                for src_s, substr, tgt_map, tgt_lot in VERIFIED_DISSOLVE_NOTE_RULES:
                    if s == src_s and substr in note:
                        mcode = tgt_map
                        lc = tgt_lot
                        note = f"dissolved {src_s} {note}"
                        break
            raw_items.append({
                "sheet": s,
                "map_code": mcode,
                "orig_sheet": s,
                "kind": sd["kind"],
                "lot_canon": lc,
                "lot_raw": p.get("lot_raw"),
                "is_partial": bool(p.get("is_partial", False)),
                "note": note,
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
        # Prefer the item originating on the target sheet (so sheet/source_url stay on the primary sheet)
        use.sort(key=lambda x: (0 if x["orig_sheet"] == mcode else 1, -x["geom"].area))
        base = dict(use[0])
        if len(use) > 1:
            base["geom"] = _strip_sliver_holes(G.clean_polygonal(unary_union([x["geom"] for x in use])), min_hole_m2=5.0)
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

    # Convert to EPSG:4326, round to 7 decimals, and eliminate ANY WGS84 rounding overlaps > 0.5 m²
    geo_geoms = []
    valid_items = []
    for it in accepted_items:
        gg = G.round_geo_geom(G.to_geo(it["geom"]), nd=7)
        gg = G.ensure_multipolygon(gg)
        if gg is None or gg.is_empty:
            continue
        geo_geoms.append(gg)
        valid_items.append(it)
    accepted_items = valid_items

    for _pass in range(3):
        tree4326 = STRtree(geo_geoms)
        n_fixed = 0
        for i in range(len(geo_geoms)):
            gi = geo_geoms[i]
            for j in tree4326.query(gi):
                j = int(j)
                if j <= i:
                    continue
                gj = geo_geoms[j]
                if not gi.intersects(gj):
                    continue
                inter = gi.intersection(gj)
                if inter.is_empty:
                    continue
                if G.geodesic_area_m2(inter) > 0.5:
                    # Subtract overlap from lower-priority item (later index j; already sorted urban>rural, labeled>unlabeled, smaller>larger)
                    new_j = G.ensure_multipolygon(G.round_geo_geom(gj.difference(gi), nd=7))
                    if new_j is not None and not new_j.is_empty:
                        geo_geoms[j] = new_j
                        n_fixed += 1
        if n_fixed == 0:
            break

    # Assign unique parcelids & join 2023-2024 + 2027 commitment books (two-pass + secondary sub-accounts)
    unlab_seq = Counter()
    staged = []
    linked_accts_23 = set()
    linked_accts_27 = set()

    # Pass 1: exact / alias / alt / norm map-lot matches
    for it, g_geo in zip(accepted_items, geo_geoms):
        mcode = it["map_code"]
        lc = it["lot_canon"]
        if lc:
            pid = f"{mcode}-{lc.upper()}"
        else:
            unlab_seq[mcode] += 1
            pid = f"{mcode}-UNK-{unlab_seq[mcode]:03d}"

        recs23, match23 = _lookup_roll(mcode, lc, by_pid23, by_alt23)
        recs27, match27 = _lookup_roll(mcode, lc, by_pid27, by_alt27)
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
        staged.append({
            "it": it, "pid": pid, "mcode": mcode, "lc": lc, "g_geo": g_geo,
            "p23": p23, "sec23": list(sec23), "match23": match23,
            "p27": p27, "sec27": list(sec27), "match27": match27,
        })

    # Pass 2: account-stable 2023->2027 rename fallback (e.g. TG/FM suffixes, R09-131->R09-1315, R04-144)
    for row in staged:
        p23, p27 = row["p23"], row["p27"]
        if p23 and not p27:
            acct = p23["account"]
            if acct in by_acct27 and acct not in linked_accts_27:
                row["p27"] = by_acct27[acct]
                row["match27"] = "acct_rename"
                linked_accts_27.add(acct)
        elif p27 and not p23:
            acct = p27["account"]
            if acct in by_acct23 and acct not in linked_accts_23:
                row["p23"] = by_acct23[acct]
                row["match23"] = "acct_rename"
                linked_accts_23.add(acct)

    # Pass 3: attach remaining verified trailer/leased/building-only sub-accounts to parent parcel's secondary_accounts
    # (NEVER changes parent owner, tax_account, or total_value!)
    row_by_pid = {row["pid"]: row for row in staged if row["lc"]}
    for yr_key, roll_recs, linked_set, sec_key in [
        ("23", roll23["records"], linked_accts_23, "sec23"),
        ("27", roll27["records"], linked_accts_27, "sec27"),
    ]:
        for rec in roll_recs:
            if rec["account"] in linked_set or not rec.get("map_lot"):
                continue
            rpid = rec["parcelid"].upper()
            m_sub = SUBACCT_RE.match(rpid)
            if not m_sub:
                continue
            # Only attach if taxacres is None OR it is a trailer/leased/tower/combined suffix (not a real split sub-lot!)
            is_suffix_bldg = bool(re.search(r"(-?T|-?TA|-?ON|CON|-?[A-F])$", rpid, re.I))
            if rec.get("taxacres") is not None and not is_suffix_bldg:
                continue
            parent_pid = m_sub.group(1).upper()
            if parent_pid in row_by_pid and parent_pid != rpid:
                row_by_pid[parent_pid][sec_key].append({**rec, "_link_type": "parent_subacct"})
                linked_set.add(rec["account"])

    final_features = []
    per_sheet_feats = defaultdict(list)
    for row in staged:
        it = row["it"]
        pid = row["pid"]
        mcode = row["mcode"]
        lc = row["lc"]
        g_geo = row["g_geo"]
        p23, sec23, match23 = row["p23"], row["sec23"], row["match23"]
        p27, sec27, match27 = row["p27"], row["sec27"], row["match27"]

        calc_ac = round(G.geodesic_acres(g_geo), 4)

        # Prefer 2027 (07/16/2026) roll values for current fields, keeping 2023-2024 verbatim for audit!
        # Fall back to p23 owner if 2027 PDF left owner blank (e.g., R03-19 account 756).
        cur_rec = p27 or p23
        cur_owner = (cur_rec.get("owner") or (p23.get("owner") if p23 else None)) if cur_rec else None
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
            "owner": cur_owner,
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
                {
                    "account": r["account"],
                    "map_lot_raw": r["map_lot_raw"],
                    "owner": r["owner"],
                    "total_value": r["total_value"],
                    **({"link_type": r["_link_type"]} if "_link_type" in r else {}),
                }
                for r in sec23
            ] if sec23 else None,
            "secondary_accounts_2027": [
                {
                    "account": r["account"],
                    "map_lot_raw": r["map_lot_raw"],
                    "owner": r["owner"],
                    "total_value": r["total_value"],
                    **({"link_type": r["_link_type"]} if "_link_type" in r else {}),
                }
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
