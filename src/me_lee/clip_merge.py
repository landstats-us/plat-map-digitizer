"""Merge vectorized Lee, ME inset (13..24) and rural (01..12) sheets into parcels.geojsonl.

Enforces:
  1. Inset priority: high-resolution 1"=100' inset parcels (13..24) punch out their exact
     footprint from overlapping rural sheets (01, 04, 05).
  2. Strict zero-overlap across all final features (pairwise difference against placed union).
  3. Interior-hole sliver guard: removes spurious artifact / text-loop interior holes
     (< 500 m^2, or thin slivers with area/perim < 2.0 m and area < 2000 m^2) that do not
     enclose another parcel, while preserving genuine ponds / enclaves.
  4. Multi-part dissolve for parcels sharing the same parcelid (including P/O cross-sheet lots).
  5. Exact 2025 commitment-book join with secondary_accounts JSONB rollup.
  6. Clipped cleanly to Lee TIGER town boundary (2301938530) for 100% containment.
"""
from __future__ import annotations
import json
import os
import re
from collections import defaultdict
from shapely import STRtree
from shapely.geometry import Polygon, MultiPolygon, mapping, shape
from shapely.ops import unary_union
from shapely.validation import make_valid
import config as C
import geo_utils as G
from ocr_labels import lot_match_key
from vectorize import load_all_transforms, sheet_px_to_utm


def _load_overrides() -> dict:
    p = os.path.join(C.WORK_DIR, "manual_overrides.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def _strip_sliver_holes(geom, all_tree: STRtree | None = None, all_geoms: list | None = None) -> tuple:
    """Remove spurious small/sliver interior holes not enclosing another parcel."""
    removed = 0
    g = G.clean_polygonal(geom)
    if g is None:
        return None, 0
    polys = list(g.geoms) if isinstance(g, MultiPolygon) else [g]
    out_polys = []
    for p in polys:
        keep_holes = []
        for ring in p.interiors:
            hp = Polygon(ring)
            ha = hp.area
            perim = max(1e-6, hp.length)
            is_tiny = ha < 500.0
            is_sliver = (ha < 2000.0 and (ha / perim) < 2.0)
            if is_tiny or is_sliver:
                # Preserve if it encloses a real parcel centroid
                encloses = False
                if all_tree is not None and all_geoms is not None:
                    for idx in all_tree.query(hp):
                        cand = all_geoms[int(idx)]
                        if cand is not geom and hp.contains(cand.representative_point()):
                            encloses = True
                            break
                if not encloses:
                    removed += 1
                    continue
            keep_holes.append(ring)
        out_polys.append(Polygon(p.exterior, keep_holes))
    res = G.clean_polygonal(MultiPolygon(out_polys) if len(out_polys) > 1 else out_polys[0])
    return res, removed


def _build_roll_index(roll: dict) -> dict[tuple[str, str], list[dict]]:
    """Map (map_num, lot_match_key) -> list of tax-roll account records."""
    idx: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rec in roll["records"]:
        ml = rec.get("map_lot")
        if not ml:
            continue
        mnum = ml["map_num"]
        keys = {lot_match_key(ml["lot"])}
        for sl in ml.get("sub_lots", []):
            keys.add(lot_match_key(sl))
        # Also map 'parent_lot' for '-ON' / sub-accounts so mobile homes & buildings roll up!
        if ml.get("is_sub_acct") and ml.get("parent_lot"):
            keys.add(lot_match_key(ml["parent_lot"]))
        # Handle '006-007-CNORTH' / 'CSOUTH' -> map to parent '7-C' too!
        raw_up = (rec.get("map_lot_raw") or "").upper()
        if "NORTH" in raw_up or "SOUTH" in raw_up:
            base = re.sub(r"\s*(NORTH|SOUTH)\s*$", "", ml["lot"], flags=re.I)
            keys.add(lot_match_key(base))
        for k in keys:
            if k:
                if rec not in idx[(mnum, k)]:
                    idx[(mnum, k)].append(rec)
    return idx


def _parse_override_pid(sheet: str, val: str) -> tuple[str, str] | None:
    """Parse override label: '2-19' (explicit map-lot) or '19' (on current sheet)."""
    if not val or val.upper() in ("DROP", "WATER", "ROAD", "BG", "SKIP"):
        return None
    s = val.strip().upper()
    m = re.fullmatch(r"(\d{1,2})\s*[:/]\s*([A-Z0-9-]+)", s)
    if m:
        return (str(int(m.group(1))), G.normalize_lot_id(m.group(2)))
    if re.fullmatch(r"\d{1,2}-\d{1,3}(?:-[A-Z0-9]+)*", s) and sheet in C.RURAL_SHEETS:
        # Careful: on rural sheet '01', '2-19' could be explicit cross-sheet P/O if prefixed with 'M'
        pass
    m2 = re.fullmatch(r"M(\d{1,2})-([A-Z0-9-]+)", s)
    if m2:
        return (str(int(m2.group(1))), G.normalize_lot_id(m2.group(2)))
    return (C.SHEETS[sheet]["map_num"], G.normalize_lot_id(s))


def main():
    C.ensure_dirs()
    tfs = load_all_transforms()
    roll = json.load(open(C.TAX_ROLL_JSON))
    roll_idx = _build_roll_index(roll)
    overrides = _load_overrides()

    cousub_w = G.to_work(G.load_geojson_geom(C.COUSUB_GEO))
    water_fc = json.load(open(C.WATER_GEO))
    waters_w = [G.to_work(shape(ft["geometry"])) for ft in water_fc["features"] if ft.get("geometry")]
    big_waters = [w for w in waters_w if w.area > 12000.0]
    water_union = unary_union(big_waters) if big_waters else None

    # First pass: load all extra injected polygons (from manual_injections.geojsonl if present)
    extra_path = os.path.join(C.WORK_DIR, "manual_injections.json")
    injections = json.load(open(extra_path)) if os.path.exists(extra_path) else []

    # Process insets (13..24) FIRST (highest precision), then rural (01..12)
    ordered_sheets = list(C.INSET_SHEETS) + list(C.RURAL_SHEETS)
    candidates = []  # (priority, sheet, map_num, lot, lot_raw, geom_w, note)

    for s in ordered_sheets:
        raw_p = os.path.join(C.WORK_DIR, f"{s}.raw_polys.json")
        if not os.path.exists(raw_p):
            continue
        raw = json.load(open(raw_p))
        lbl_p = os.path.join(C.WORK_DIR, f"{s}.labels.json")
        labels = json.load(open(lbl_p)) if os.path.exists(lbl_p) else {}
        tf = tfs[s]
        is_inset = C.SHEETS[s]["kind"] == "inset"
        prio = 0 if is_inset else 1
        mnum = C.SHEETS[s]["map_num"]
        ov_s = overrides.get(s, {})

        for p in raw["polys"]:
            pid_str = str(p["id"])
            if pid_str in ov_s:
                ov_val = str(ov_s[pid_str]).strip()
                if ov_val.upper() in ("DROP", "WATER", "ROAD", "BG", "SKIP"):
                    continue
                parsed = _parse_override_pid(s, ov_val)
                if parsed is None:
                    continue
                pm, lot_n = parsed
                lot_raw = ov_val
                note = "manual_override"
            else:
                if p.get("is_bg") or p.get("likely_road"):
                    continue
                lrec = labels.get(pid_str, {})
                lot_raw = lrec.get("lot")
                pm = mnum
                lot_n = G.normalize_lot_id(lot_raw) if lot_raw else None
                note = None

            # Transform pixel rings -> UTM 19N polygon
            ext = [sheet_px_to_utm(tf, x, y) for x, y in p["rings"][0]]
            holes = [[sheet_px_to_utm(tf, x, y) for x, y in hr] for hr in p["rings"][1:]]
            gw = G.clean_polygonal(Polygon(ext, holes))
            if gw is None or gw.area < (30.0 if is_inset else 150.0):
                continue

            # Clip to Lee town boundary
            gw = G.clean_polygonal(gw.intersection(cousub_w))
            if gw is None or gw.area < (30.0 if is_inset else 150.0):
                continue

            # Check if polygon matches a real tax-roll lot on this map
            has_roll_hit = bool(lot_n and (pm, lot_match_key(lot_n)) in roll_idx)

            # Drop water bodies (Mattakeunk, Merrill, Bill Green, Cobb, House, No 3, Weir, Egg, Mill)
            if water_union is not None and not (pid_str in ov_s) and not has_roll_hit:
                w_frac = gw.intersection(water_union).area / max(1.0, gw.area)
                if w_frac > 0.55 and gw.area > 1500.0:
                    continue
            # Also drop tiny letter-loop/artifact polygons that don't match roll & aren't overridden
            if not (pid_str in ov_s) and not has_roll_hit:
                if (is_inset and gw.area < 100.0) or (not is_inset and gw.area < 400.0):
                    continue
                # Drop obvious bogus OCR inside Mattakeunk Pond
                if water_union is not None and gw.intersection(water_union).area / max(1.0, gw.area) > 0.80:
                    continue

            candidates.append({
                "prio": prio,
                "sheet": s,
                "map": pm,
                "lot": lot_n,
                "lot_raw": lot_raw,
                "geom": gw,
                "note": note,
                "has_roll": has_roll_hit,
                "is_override": pid_str in ov_s,
            })

    # Add manually injected geometries (e.g., M09/M12 swamp matchline fixes if needed)
    for inj in injections:
        gw = G.clean_polygonal(shape(inj["geom_utm"]) if "geom_utm" in inj else G.to_work(shape(inj["geometry"])))
        if gw is None:
            continue
        gw = G.clean_polygonal(gw.intersection(cousub_w))
        if gw is None:
            continue
        pm = str(inj["map"])
        lot_n = G.normalize_lot_id(inj["lot"]) if inj.get("lot") else None
        candidates.append({
            "prio": 0 if inj.get("priority") == "high" else 1,
            "sheet": inj["sheet"],
            "map": pm,
            "lot": lot_n,
            "lot_raw": inj.get("lot"),
            "geom": gw,
            "note": inj.get("note", "manual_inject"),
            "has_roll": bool(lot_n and (pm, lot_match_key(lot_n)) in roll_idx),
            "is_override": True,
        })

    # Sort: insets first (prio 0), then rural (prio 1); within same priority, overrides & roll hits first, then larger!
    candidates.sort(key=lambda c: (c["prio"], 0 if c["is_override"] else 1, 0 if c["has_roll"] else 1, -c["geom"].area))

    # Strict zero-overlap carving using STRtree!
    placed_geoms = []
    placed = []
    # Process insets in batch then rural subtracting full inset union so rural placeholders carve cleanly!
    inset_geoms = []
    for c in candidates:
        g = c["geom"]
        # Subtract already-placed higher-priority geometries
        if placed_geoms:
            # Find only intersecting placed polygons for fast exact difference
            if len(placed_geoms) % 100 == 1 or len(placed_geoms) < 50:
                pass
            hits = []
            gb = g.bounds
            for pg in placed_geoms:
                pb = pg.bounds
                if pb[2] >= gb[0] and pb[0] <= gb[2] and pb[3] >= gb[1] and pb[1] <= gb[3]:
                    if g.intersects(pg):
                        hits.append(pg)
            if hits:
                g = G.clean_polygonal(g.difference(unary_union(hits)))
                if g is None or g.area < 15.0:
                    continue
        # Remove tiny slivers left by carving rural placeholders against inset cutouts
        min_keep = 35.0 if c["prio"] == 0 else 180.0
        if g.area < min_keep:
            continue
        # Also drop pure carved border sliver ribbons (area/perim < 1.5 m)
        if not c["is_override"] and (g.area / max(1.0, g.length)) < 1.2 and g.area < 2000.0:
            continue
        c["geom"] = g
        placed_geoms.append(g)
        placed.append(c)

    # Dissolve same (map, lot_match_key) into single MultiPolygon (handles P/O & split hooks!)
    grouped: dict[str, list[dict]] = defaultdict(list)
    unlabeled = []
    for c in placed:
        if c["lot"]:
            key = f"{c['map']}-{lot_match_key(c['lot'])}"
            grouped[key].append(c)
        else:
            unlabeled.append(c)

    # Deduplicate/keep best parcelid labels and dissolve genuine same-lot pieces
    merged_records = []
    for key, items in grouped.items():
        # Prefer roll-matching canonical lot string & primary sheet
        items.sort(key=lambda z: (z["prio"], 0 if z["has_roll"] else 1, -z["geom"].area))
        top = items[0]
        mnum = top["map"]
        lk = lot_match_key(top["lot"])
        accts = roll_idx.get((mnum, lk), [])
        geom_u = G.clean_polygonal(unary_union([it["geom"] for it in items]))
        if geom_u is None or geom_u.area < 15.0:
            continue
        # Canonical lot string from tax roll if matched
        lot_canon = top["lot"]
        if accts:
            # Prefer exact non-sub-account lot name
            prim_cands = [r for r in accts if not r["map_lot"]["is_sub_acct"]]
            p0 = prim_cands[0] if prim_cands else accts[0]
            lot_canon = p0["map_lot"]["lot"]
        merged_records.append({
            "map": mnum,
            "lot": lot_canon,
            "lot_raw": top["lot_raw"],
            "parcelid": f"{mnum}-{lot_canon}",
            "source_sheet": ",".join(sorted({it["sheet"] for it in items}, key=lambda z: int(z))),
            "geom": geom_u,
            "accts": accts,
            "note": "; ".join(sorted({it["note"] for it in items if it["note"]})) or None,
        })

    for idx, c in enumerate(unlabeled, 1):
        merged_records.append({
            "map": c["map"],
            "lot": None,
            "lot_raw": None,
            "parcelid": f"{c['map']}-UNL-{idx}",
            "source_sheet": c["sheet"],
            "geom": c["geom"],
            "accts": [],
            "note": c["note"],
        })

    # Interior-hole sliver guard across ALL merged geometries
    all_geoms = [r["geom"] for r in merged_records]
    tree = STRtree(all_geoms)
    total_holes_removed = 0
    for r in merged_records:
        cleaned, n_rem = _strip_sliver_holes(r["geom"], tree, all_geoms)
        if cleaned is not None:
            r["geom"] = cleaned
            total_holes_removed += n_rem

    # Final strict pairwise zero-overlap pass IN EPSG:4326 with explicit grid_size=1e-7
    # so zero precision-rounding overlaps (> 1 m^2) can ever survive!
    import shapely
    merged_records.sort(key=lambda r: (0 if r["accts"] else 1, -r["geom"].area))
    final_geo = []
    final_recs = []
    for r in merged_records:
        gg = G.round_geo_geom(G.to_geo(r["geom"]), nd=7)
        if gg is None or gg.is_empty:
            continue
        hits = []
        gb = gg.bounds
        for fg in final_geo:
            fb = fg.bounds
            if fb[2] >= gb[0] and fb[0] <= gb[2] and fb[3] >= gb[1] and fb[1] <= gb[3]:
                if gg.intersects(fg):
                    hits.append(fg)
        if hits:
            u = unary_union(hits)
            gg = G.clean_polygonal(shapely.difference(gg, u, grid_size=1e-7))
            if gg is None or gg.is_empty:
                continue
        gg = G.ensure_multipolygon(gg)
        if gg is None or G.geodesic_area_m2(gg) < 15.0:
            continue
        r["geom_geo"] = gg
        final_geo.append(gg)
        final_recs.append(r)

    # Extra safety pass: shave any residual > 0.1 m^2 overlap without re-snapping neighbor
    for i in range(len(final_recs)):
        gi = final_recs[i]["geom_geo"]
        bi = gi.bounds
        for j in range(i + 1, len(final_recs)):
            gj = final_recs[j]["geom_geo"]
            bj = gj.bounds
            if bj[2] < bi[0] or bj[0] > bi[2] or bj[3] < bi[1] or bj[1] > bi[3]:
                continue
            if gi.intersects(gj):
                inter = gi.intersection(gj)
                if not inter.is_empty and G.geodesic_area_m2(inter) > 0.1:
                    gj_new = G.ensure_multipolygon(gj.difference(gi))
                    if gj_new is not None:
                        final_recs[j]["geom_geo"] = gj_new
                        gj = gj_new

    # Sort deterministically by (map, parcelid)
    final_recs.sort(key=lambda r: (int(r["map"]), r["parcelid"]))

    # Ensure unique parcelids (if two disjoint unrelated unlinked polygons got same OCR label)
    seen_pid = defaultdict(int)
    features = []
    assigned_accts = set()
    for r in final_recs:
        pid = r["parcelid"]
        seen_pid[pid] += 1
        if seen_pid[pid] > 1:
            pid = f"{pid}#{seen_pid[pid]}"

        gg = r["geom_geo"]
        calc_ac = round(G.geodesic_acres(gg), 4)

        # Deduplicate accounts (don't assign the same tax account to two different parcels!)
        avail = [a for a in r["accts"] if a["account"] not in assigned_accts]
        prim = None
        secs = []
        if avail:
            # Prefer non-sub-account with largest land/total value
            avail.sort(key=lambda a: (1 if a["map_lot"]["is_sub_acct"] else 0, -(a["total_value"] or 0)))
            prim = avail[0]
            assigned_accts.add(prim["account"])
            for sec in avail[1:]:
                assigned_accts.add(sec["account"])
                secs.append({
                    "account": sec["account"],
                    "map_lot_raw": sec["map_lot_raw"],
                    "owner": sec["owner"],
                    "taxacres": sec["taxacres"],
                    "land_value": sec["land_value"],
                    "building_value": sec["building_value"],
                    "exempt_value": sec["exempt_value"],
                    "total_value": sec["total_value"],
                    "tax_amount": sec["tax_amount"],
                })

        tax_ac = prim["taxacres"] if prim else None
        ratio = round(calc_ac / tax_ac, 4) if (tax_ac and tax_ac > 0) else None
        book = page = None
        if prim and prim.get("deed_ref"):
            m_bp = re.search(r"B(\d+)P(\d+)", prim["deed_ref"], re.I)
            if m_bp:
                book, page = m_bp.group(1), m_bp.group(2)

        props = {
            "parcelid": pid,
            "map": r["map"],
            "lot": r["lot"],
            "lot_raw": r["lot_raw"],
            "is_partial": False,
            "calcacres": calc_ac,
            "map_acres": None,
            "taxacres": tax_ac,
            "area_ratio": ratio,
            "tax_roll_match": "exact" if prim else "unmatched",
            "tax_account": prim["account"] if prim else None,
            "map_lot_raw": prim["map_lot_raw"] if prim else None,
            "taxyear": C.TAX_YEAR if prim else None,
            "owner": prim["owner"] if prim else None,
            "mailing_addr": prim["mailing_addr"] if prim else None,
            "owner_city": prim["owner_city"] if prim else None,
            "owner_state": prim["owner_state"] if prim else None,
            "owner_zip": prim["owner_zip"] if prim else None,
            "situs_addr": prim["situs_addr"] if prim else None,
            "land_value": prim["land_value"] if prim else None,
            "building_value": prim["building_value"] if prim else None,
            "exempt_value": prim["exempt_value"] if prim else None,
            "total_value": prim["total_value"] if prim else None,
            "tax_amount": prim["tax_amount"] if prim else None,
            "exemptions": prim["exemptions"] if prim else None,
            "deed_ref": prim["deed_ref"] if prim else None,
            "book": book,
            "page": page,
            "sale_date": prim["sale_date"] if prim else None,
            "secondary_accounts": secs if secs else None,
            "source_sheet": r["source_sheet"],
            "source_url": C.MAPS_URL,
            "tax_roll_url": C.COMMITMENT_URL,
            "note": r["note"],
        }
        features.append({"type": "Feature", "properties": props, "geometry": mapping(gg)})

    n_out = G.write_geojsonl(C.PARCELS_GEOJSONL, features)
    n_linked = sum(1 for f in features if f["properties"]["tax_account"] is not None)
    print(
        f"Wrote {n_out} features -> {C.PARCELS_GEOJSONL} "
        f"(linked={n_linked}, assigned_accts={len(assigned_accts)}/{roll['with_map_lot']}, "
        f"holes_removed={total_holes_removed})"
    )


if __name__ == "__main__":
    main()
