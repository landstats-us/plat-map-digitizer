"""Stage 3: merge all 32 verified pure-vector Newport sheets (Map_1..Map_32),
dissolve multi-part lots (e.g. red lot-hook pieces across roads), drop
cross-sheet seam-sliver interior holes, enforce disjoint planar partition and
WGS84 7-dp zero-overlap guard, join the reconciled 2026-2027 Real Estate Tax
Commitment Book (primary + secondary/campground/MHP parent attachments from
data/newport/work/attachments_*.json), compute GRS80 geodesic areas, and write
output/newport/parcels.geojsonl + per-sheet GeoJSONLs.
"""
from __future__ import annotations
import glob
import json
import os
import re
from collections import Counter
from shapely import STRtree
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G
from parse_tax_roll import TAX_ROLL_JSON, canonical_map_lot


# Confirmed unsplit deed/post-map parent mappings (attached under secondary_accounts
# without overwriting primary lot values).
EXTRA_SECONDARY_PARENTS: dict[str, tuple[str, str]] = {
    "1-24-1": ("1-24", "post_map_split"),
    "2-26": ("2-25", "unsplit_shoreline"),
    "2-100": ("2-103", "same_owner_unsplit"),
    "2-102": ("2-103", "same_owner_unsplit"),
    "2-31-A": ("2-31", "unsplit_deed"),
    "2-54-1": ("2-54", "unsplit_deed"),
    "3-15-2": ("3-15", "post_map_split"),
    "4-42-16-A": ("4-42-16", "unsplit_deed"),
    "5-4-2": ("5-4", "unsplit_deed"),
    "5-8-26": ("5-8", "unsplit_deed"),
    "6-19-2": ("6-19", "unsplit_deed"),
    "6-19-3": ("6-19", "unsplit_deed"),
    "6-26-2": ("6-26", "unsplit_deed"),
    "6-27-2": ("6-27", "unsplit_deed"),
    "6-31-A": ("6-31", "unsplit_deed"),
    "8-15-1": ("8-15", "unsplit_deed"),
    "11-7-4": ("11-7-3", "unsplit_deed"),
    "11-7-5": ("11-7-3", "unsplit_deed"),
    "15-139-2": ("15-139", "unsplit_deed"),
    "22-6-1": ("22-6", "unsplit_deed"),
}

# Coarse 1"=500' duplicate of a parcel already mapped at 1"=100' precision
SKIP_DUPLICATE_KEYS = {
    "7-72",  # exact twin of 25-39 (acct=664, 025-039,007-072; Map_25 err=0.21m vs Map_7 err=1.15m)
}


def _patch_tax_roll(tax_roll: dict) -> None:
    """Fix the two confirmed parser quirks in tax_roll_2627.json in memory."""
    for rec in tax_roll["records"]:
        if rec["account"] == 2674 and not rec.get("map_lots"):
            # HALL, CORY; HALL, STEPHEN F (214.0 ac, Palmer Rd) = Map 3 Lot 15 (214.87 ac)
            rec["map_lot_raw"] = "003-015"
            rec["map"] = "3"
            rec["lot"] = "15"
            rec["canonical_key"] = "3-15"
            rec["loose_key"] = "315"
            rec["map_lots"] = [
                {"map": "3", "lot": "15", "canonical_key": "3-15", "loose_key": "315", "unit": None, "tag": None}
            ]
        elif rec["account"] == 664:
            # 025-039,007-072: second token is Map 7 Lot 72 (not 25-7-72)
            for ml in rec.get("map_lots") or []:
                if ml.get("canonical_key") == "25-7-72":
                    ml["map"] = "7"
                    ml["lot"] = "72"
                    ml["canonical_key"] = "7-72"
                    ml["loose_key"] = "772"


def _clean_utm_poly(g):
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = g.buffer(0)
    mp = G.to_multipolygon(g)
    if mp is None:
        return None
    parts = [p for p in mp.geoms if p.area >= 10.0]  # keeps tiny 17-19 m2 waterfront-access strips (24-14/15/77)
    return MultiPolygon(parts) if parts else None


def _resolve_canonical_key(p: dict, sheet: str) -> tuple[str | None, str | None, str | None]:
    ck = None
    if p.get("po_lot"):
        ck = str(p["po_lot"]).strip().upper()
    elif p.get("is_po") and p.get("po_of"):
        ck = re.sub(r"^P/O\s+", "", str(p["po_of"]).strip().upper())
    elif p.get("cross_sheet") and p.get("canonical_key"):
        ck = str(p["canonical_key"]).strip().upper()
    elif p.get("canonical_key") and p.get("lot") and not str(p["lot"]).upper().startswith("P/O"):
        ck = str(p["canonical_key"]).strip().upper()
    elif p.get("lot"):
        raw_lot = str(p["lot"]).strip().upper()
        if raw_lot.startswith("P/O"):
            ck = re.sub(r"^P/O\s+", "", raw_lot)
        else:
            ck = canonical_map_lot(sheet, raw_lot)
    if not ck:
        return None, sheet, None
    if "-" in ck:
        m_s, lot_s = ck.split("-", 1)
        if m_s.isdigit() and 1 <= int(m_s) <= 32:
            return f"{int(m_s)}-{lot_s}", str(int(m_s)), lot_s
    return ck, sheet, ck


def _build_tax_roll_index(tax_roll: dict):
    exact_idx: dict[str, list[dict]] = {}
    loose_idx: dict[str, list[dict]] = {}
    for rec in tax_roll["records"]:
        mls = rec.get("map_lots") or []
        seen_ck = set()
        seen_lk = set()
        for mi, ml in enumerate(mls):
            ck = ml.get("canonical_key")
            lk = ml.get("loose_key")
            entry = {**rec, "_ml_pos": mi, "_ml_unit": ml.get("unit"), "_ml_tag": ml.get("tag")}
            if ck and ck not in seen_ck:
                seen_ck.add(ck)
                exact_idx.setdefault(ck, []).append(entry)
            if lk and lk not in seen_lk:
                seen_lk.add(lk)
                loose_idx.setdefault(lk, []).append(entry)

    def sort_key(r):
        is_sec = 1 if r.get("is_unit_only") else 0
        is_sub_ml = 0 if r.get("_ml_pos", 0) == 0 else 1
        has_land = 0 if (r.get("land_value") or 0) > 0 else 1
        has_ac = 0 if r.get("taxacres") is not None else 1
        return (is_sec, is_sub_ml, has_land, has_ac, -(r.get("total_value") or 0), r["account"])

    for d in (exact_idx, loose_idx):
        for k in d:
            d[k].sort(key=sort_key)
    return exact_idx, loose_idx


def _lookup_tax_roll(ck: str | None, exact_idx: dict, loose_idx: dict):
    """Exact canonical map-lot lookup only.

    Hyphen-stripping loose matching caused cross-lot collisions in Newport
    (e.g., 12-1-1 stealing 12-11, 5-83 -> 5-8-3, 21-4 -> 2-14, 23-5 -> 2-35).
    """
    if not ck:
        return "unmatched", []
    if ck in exact_idx:
        return "exact", exact_idx[ck]
    return "unmatched", []


def _load_attachments() -> dict[str, tuple[str, str]]:
    """Load subagent parent-lot attachments {child_ck: (parent_ck, relation)}."""
    out: dict[str, tuple[str, str]] = {}
    for path in sorted(glob.glob(os.path.join(C.WORK_DIR, "attachments_*.json"))):
        data = json.load(open(path))
        if isinstance(data, dict):
            for child, val in data.items():
                c_ck = str(child).strip().upper()
                if isinstance(val, str):
                    out[c_ck] = (val.strip().upper(), "sub_account")
                elif isinstance(val, dict):
                    p_ck = str(val.get("parent") or val.get("parent_key") or "").strip().upper()
                    rel = str(val.get("relation") or "sub_account")
                    if p_ck:
                        out[c_ck] = (p_ck, rel)
    return out


def _sec_entry(r: dict, relation: str) -> dict:
    return {
        "account": r["account"],
        "owner": r["owner"],
        "map_lot_raw": r["map_lot_raw"],
        "unit": r.get("_ml_unit"),
        "relation": relation,
        "land_value": r["land_value"],
        "building_value": r["building_value"],
        "exempt_value": r["exempt_value"],
        "total_value": r["total_value"],
        "tax_amount": r["tax_amount"],
        "taxacres": r["taxacres"],
        "deed_ref": r["deed_ref"],
    }


def run():
    C.ensure_dirs()
    tax_roll = json.load(open(TAX_ROLL_JSON))
    _patch_tax_roll(tax_roll)
    exact_idx, loose_idx = _build_tax_roll_index(tax_roll)
    attachments = _load_attachments()
    for k, v in EXTRA_SECONDARY_PARENTS.items():
        attachments.setdefault(k, v)

    raw_items = []
    for s in C.ALL_SHEETS:
        d = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        for p in d["polys"]:
            g = _clean_utm_poly(shape(p["geometry_utm"]))
            if g is None:
                continue
            ck, owner_sheet, lot_label = _resolve_canonical_key(p, s)
            if ck in SKIP_DUPLICATE_KEYS:
                continue
            is_po = bool(p.get("po_lot") or p.get("is_po") or p.get("cross_sheet"))
            raw_items.append({
                "src_sheet": s,
                "owner_sheet": owner_sheet,
                "canonical_key": ck,
                "lot": lot_label,
                "is_po": is_po,
                "geom_utm": g,
                "orig_area": g.area,
                "label_raw": p.get("label_raw", ""),
                "note": p.get("note", ""),
                "verified": bool(p.get("verified", False)),
                "source_page": C.SHEETS[owner_sheet]["page"] if owner_sheet in C.SHEETS else 1,
                "source_url": C.SHEETS[owner_sheet]["url"] if owner_sheet in C.SHEETS else C.SOURCE_URL,
            })

    print(f"Loaded {len(raw_items)} vector pieces across 32 sheets", flush=True)

    # Group by canonical_key BEFORE cross-key overlap cleanup (dissolves multi-part lots!)
    grouped: dict[str, list[dict]] = {}
    unlabeled: list[dict] = []
    for it in raw_items:
        if it["canonical_key"]:
            grouped.setdefault(it["canonical_key"], []).append(it)
        else:
            unlabeled.append(it)

    merged = []
    n_dissolved = 0
    for ck, items in grouped.items():
        if len(items) > 1:
            n_dissolved += 1
        geom = _clean_utm_poly(unary_union([it["geom_utm"] for it in items]))
        if geom is None:
            continue
        items_sorted = sorted(items, key=lambda x: (1 if x["is_po"] else 0, -x["orig_area"]))
        lead = items_sorted[0]
        src_sheets = sorted(set(x["src_sheet"] for x in items), key=int)
        merged.append({
            "canonical_key": ck,
            "map": lead["owner_sheet"],
            "lot": lead["lot"],
            "geom_utm": geom,
            "orig_area": geom.area,
            "label_raw": " | ".join(dict.fromkeys(x["label_raw"] for x in items_sorted if x["label_raw"])),
            "label_verified": any(x["verified"] for x in items),
            "source_sheets": src_sheets,
            "source_page": lead["source_page"],
            "source_url": lead["source_url"],
            "note": "; ".join(dict.fromkeys(x["note"] for x in items_sorted if x["note"])),
        })

    for it in unlabeled:
        merged.append({
            "canonical_key": None,
            "map": it["src_sheet"],
            "lot": None,
            "geom_utm": it["geom_utm"],
            "orig_area": it["orig_area"],
            "label_raw": it["label_raw"],
            "label_verified": it["verified"],
            "source_sheets": [it["src_sheet"]],
            "source_page": it["source_page"],
            "source_url": it["source_url"],
            "note": it["note"],
        })

    print(f"After dissolving {n_dissolved} multi-part / cross-sheet lots: {len(merged)} features", flush=True)

    # Remove cross-sheet match-line seam slivers (either < 200 m2 or compact < 0.25,
    # when not enclosing another parcel) while keeping real nested parcel/pond holes.
    m_geoms = [it["geom_utm"] for it in merged]
    m_tree = STRtree(m_geoms)
    slivers_removed = 0
    for idx, it in enumerate(merged):
        g = it["geom_utm"]
        new_parts = []
        changed = False
        for p in g.geoms:
            if not p.interiors:
                new_parts.append(p)
                continue
            keep_h = []
            for h in p.interiors:
                hp = Polygon(h)
                has_parcel = any(
                    j != idx and hp.buffer(-0.2).intersects(m_geoms[j])
                    for j in m_tree.query(hp)
                )
                h_compact = (4.0 * 3.141592653589793 * hp.area) / max(1e-6, hp.length ** 2)
                if has_parcel or (hp.area >= 200.0 and h_compact >= 0.25):
                    keep_h.append(h)
                else:
                    slivers_removed += 1
                    changed = True
            new_parts.append(Polygon(p.exterior, keep_h))
        if changed:
            it["geom_utm"] = _clean_utm_poly(MultiPolygon(new_parts)) or g
    if slivers_removed:
        print(f"Removed {slivers_removed} cross-sheet seam-sliver interior holes", flush=True)

    # Disjoint planar partition (labeled-first, smallest-first)
    merged.sort(key=lambda r: (0 if r["canonical_key"] else 1, r["orig_area"]))
    kept = []
    kept_geoms = []
    tree = None
    for item in merged:
        g = item["geom_utm"]
        if kept_geoms:
            if len(kept_geoms) % 100 == 0 or tree is None:
                tree = STRtree(kept_geoms)
            hits = [kept_geoms[i] for i in tree.query(g) if kept_geoms[i].intersects(g)]
            rebuilt_len = (len(kept_geoms) // 100) * 100
            for i in range(rebuilt_len, len(kept_geoms)):
                if kept_geoms[i].intersects(g):
                    hits.append(kept_geoms[i])
            if hits:
                u_hits = unary_union(hits)
                if g.intersection(u_hits).area > 0.01:
                    g = _clean_utm_poly(g.difference(u_hits))
                    if g is None or g.area < 10.0:
                        continue
        item["geom_utm"] = g
        kept.append(item)
        kept_geoms.append(g)

    print(f"Post-partition disjoint features: {len(kept)}", flush=True)

    present_cks = {x["canonical_key"] for x in kept if x["canonical_key"]}
    ck_counts = Counter(x["canonical_key"] for x in kept if x["canonical_key"])
    assert not any(v > 1 for v in ck_counts.values()), f"Duplicate keys: {[k for k, v in ck_counts.items() if v > 1]}"

    # Resolve secondary attachments only for child keys that do NOT have their own polygon
    extra_sec_by_parent: dict[str, list[dict]] = {}
    for child_ck, (parent_ck, rel) in sorted(attachments.items()):
        if child_ck in present_cks:
            continue
        if parent_ck not in present_cks:
            print(f"WARNING: attachment {child_ck} -> {parent_ck} ({rel}): parent not in kept polygons!", flush=True)
            continue
        for rec in exact_idx.get(child_ck, []):
            extra_sec_by_parent.setdefault(parent_ck, []).append({**rec, "_relation": rel})

    # Final WGS84-snapped zero-overlap guard (removes any sub-2m2 7dp rounding slivers)
    kept_geo: list[tuple[dict, object]] = []
    geo_geoms: list[object] = []
    geo_tree = None
    for item in kept:
        g_geo = G.clean_wgs84(G.to_geo(item["geom_utm"]))
        if geo_geoms:
            if len(geo_geoms) % 100 == 0 or geo_tree is None:
                geo_tree = STRtree(geo_geoms)
            hits = [geo_geoms[i] for i in geo_tree.query(g_geo) if geo_geoms[i].intersects(g_geo)]
            rebuilt = (len(geo_geoms) // 100) * 100
            for i in range(rebuilt, len(geo_geoms)):
                if geo_geoms[i].intersects(g_geo):
                    hits.append(geo_geoms[i])
            if hits:
                g_geo = G.clean_wgs84(g_geo.difference(unary_union(hits)))
        mp = G.to_multipolygon(g_geo)
        if mp is None:
            continue
        kept_geo.append((item, mp))
        geo_geoms.append(mp)

    features = []
    unlabeled_seq: dict[str, int] = {}
    by_sheet: dict[str, list[dict]] = {s: [] for s in C.ALL_SHEETS}
    primary_accts = set()
    all_linked_accts = set()
    # Track which accounts have already been assigned as primary on another lot
    assigned_primary: dict[int, str] = {}

    # Deterministic sheet/key order before assigning multi-lot accounts as primary
    kept_geo.sort(key=lambda pair: (int(pair[0]["map"]), pair[0]["canonical_key"] or "ZZZ"))

    for item, mp in kept_geo:
        s = item["map"]
        ck = item["canonical_key"]
        calc_ac = G.geodesic_area_acres(mp)
        if calc_ac < 0.002:
            continue

        match_kind, recs = _lookup_tax_roll(ck, exact_idx, loose_idx)
        primary = None
        secondary = []
        seen_accts = set()
        for r in recs:
            acct = r["account"]
            if acct in seen_accts:
                continue
            seen_accts.add(acct)
            if primary is None and acct not in assigned_primary:
                primary = r
                assigned_primary[acct] = ck or ""
            else:
                rel = "multi_lot_shared_account" if acct in assigned_primary else "same_lot_account"
                secondary.append(_sec_entry(r, rel))
        for r in extra_sec_by_parent.get(ck or "", []):
            if r["account"] not in seen_accts:
                seen_accts.add(r["account"])
                secondary.append(_sec_entry(r, r["_relation"]))

        if primary:
            primary_accts.add(primary["account"])
            all_linked_accts.add(primary["account"])
        for sec in secondary:
            all_linked_accts.add(sec["account"])

        tax_ac = primary["taxacres"] if primary else None
        ratio = round(calc_ac / tax_ac, 4) if (tax_ac is not None and tax_ac > 0) else None

        if ck:
            parcelid = ck
        else:
            unlabeled_seq[s] = unlabeled_seq.get(s, 0) + 1
            parcelid = f"{s}-U{unlabeled_seq[s]}"

        props = {
            "parcelid": parcelid,
            "map": s,
            "lot": item["lot"],
            "taxacres": tax_ac,
            "calcacres": round(calc_ac, 3),
            "area_ratio": ratio,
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
            "source_sheets": item["source_sheets"],
            "label_raw": item["label_raw"],
            "label_verified": item["label_verified"],
            "note": item["note"] or None,
            "source_page": item["source_page"],
            "source_url": item["source_url"],
            "tax_roll_url": tax_roll["source_url"],
        }
        feat = {"type": "Feature", "properties": props, "geometry": mapping(mp)}
        features.append(feat)
        if s in by_sheet:
            by_sheet[s].append(feat)

    features.sort(key=lambda f: (int(f["properties"]["map"]), f["properties"]["parcelid"]))
    G.write_geojsonl(features, C.PARCELS_GEOJSONL)
    for s, sfeats in by_sheet.items():
        sfeats.sort(key=lambda f: f["properties"]["parcelid"])
        G.write_geojsonl(sfeats, os.path.join(C.PARCELS_BY_SHEET_DIR, f"map_{s}.geojsonl"))

    tot_ac = sum(f["properties"]["calcacres"] for f in features)
    print(
        f"Wrote {len(features)} features ({tot_ac:.1f} ac) -> {C.PARCELS_GEOJSONL} | "
        f"primary_accts={len(primary_accts)}, total_accts={len(all_linked_accts)}/{tax_roll['n_accounts']}",
        flush=True,
    )


if __name__ == "__main__":
    run()
