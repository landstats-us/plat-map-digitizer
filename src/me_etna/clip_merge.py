"""Merge, deduplicate, georeference, and join all 8 verified Etna, ME tax maps
(M01..M08) to the reconciled 2022 (exact vintage) and 2026 (latest) Real Estate
Tax Commitment Books.
"""
from __future__ import annotations
import json
import math
import os
import re
from collections import Counter, defaultdict
import cv2
import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, Polygon, mapping, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G

DEED_BP_RE = re.compile(r"\bB\s*(\d+)\s*P\s*(\d+)\b", re.I)

# Explicit verified account overrides (replace auto-match) and shared multi-lot links
# (do NOT strip the account from its primary lot's own exact22 match).
ACCOUNT_OVERRIDE_BY_PID: dict[str, list[int]] = {
    "1-12.1": [12],        # 001-012.1 (leading zero before decimal)
    "1-20.1": [1009],      # 001-020.1 (merged into 1-20 in 2026)
    "2-51-1": [995],       # 002-051.1 (map prints 51-1; merged into 2-51 in 2026)
}
SHARED_ACCOUNT_BY_PID: dict[str, list[int]] = {
    "4-5": [71],           # Z-hooked across Fickett Rd to 4-3 (004-003, 129 ac)
    "4-8-1": [368],        # Combined with 4-7 in 2022 (004-007 & 008-1); split in 2026
    "5-23-3": [793, 804],  # Billed with 5-23-2 (005-023-2, 30 ac) + trailer 5-23-3T
    "6-2": [628],          # 006-002-3&11 (318 ac across 6-2, 6-3, 6-11)
    "6-3": [628],          # 006-002-3&11
    "6-11": [628],         # 006-002-3&11
    "6-20-1": [110],       # 006-019&020-001 (23 ac across 6-19, 6-20-1)
}
# Verified unmapped sub-accounts, trailers, cell towers, and leased cottages attached to host lot
EXTRA_SECONDARY_BY_PID: dict[str, list[int]] = {
    "1-20": [525],         # 1-20T trailer
    "3-16": [418],         # 3-16-1 unmapped 2021 split (51 ac)
    "4-4": [1011],         # 4-4B SBA cell tower ($221,360)
    "4-12": [981],         # 4-12A (2.7 ac, same owner/situs as 4-12, unmapped)
    "5-9": [336],          # 5-9B improvement sub-account
    "5-11-3": [323, 703],  # 5-11-3T trailer + 5-11-3B ($348,160, 2.0 ac unmapped)
    "5-23-1": [960, 949],  # 5-23-1A trailer + 5-23-1D SBA cell tower ($190,180)
    "5-23-2": [702],       # 5-23-2T trailer
    "5-31": [1037],        # 5-31A improvement sub-account
    "6-8-3": [764, 765, 766],  # 6-8-3-ON1/ON2/ON3 leased pads on 6-8-3
    "7-46": [989],         # 7-46-A improvement sub-account
    "8-2": [884, 746],     # 8-2A (1.0 ac unsplit) + 8-2T trailer
    "8-9-1": [357],        # 8-9 (2.05 ac unsplit inside 8-9-1)
    "8-41-2": [852],       # 8-38-11 (25.47 ac unsplit between 38-11 and 41-2)
    "8-94": [898],         # 8-94A (0.87 ac unsplit inside 8-94)
    "8-100-5": [895, 896], # 8-100A + 8-100B American Tower ($143,590)
}
# Verified cross-sheet P/O rekeys: (source_sheet, lot_canon) -> (target_map_num, target_lot_canon)
REKEY_BY_SHEET_LOT: dict[tuple[str, str], tuple[str, str]] = {
    ("M04", "1"): ("3", "1"),  # M04 lot 1 (242.56 ac) + M03 P/O 3-1 (59.91 ac) = 003-001 (314 ac, 0.963x)
}


def _index_roll(roll_json: dict):
    by_pid = defaultdict(list)
    by_parent = defaultdict(list)
    by_acct = {}
    for rec in roll_json["records"]:
        by_acct[rec["account"]] = rec
        ml = rec.get("map_lot")
        if not ml:
            continue
        by_pid[rec["parcelid"].upper()].append(rec)
        if ml.get("is_sub_acct"):
            by_parent[ml["parent_parcelid"].upper()].append(rec)
    return by_pid, by_parent, by_acct


def _parse_book_page(deed_ref: str | None):
    if not deed_ref:
        return None, None
    m = DEED_BP_RE.search(deed_ref)
    return (m.group(1), m.group(2)) if m else (None, None)


def _pick_primary(recs: list[dict]):
    ranked = sorted(
        recs,
        key=lambda r: (
            0 if (r.get("map_lot") or {}).get("is_sub_acct") else 1,
            1 if (r.get("taxacres") or 0) > 0 else 0,
            1 if (r.get("land_value") or 0) > 0 else 0,
            r.get("total_value") or 0,
        ),
        reverse=True,
    )
    return ranked[0], ranked[1:]


def _dedup_ring(ring):
    out = []
    for pt in ring:
        p = [pt[0], pt[1]]
        if not out or p != out[-1]:
            out.append(p)
    if len(out) >= 2 and out[0] != out[-1]:
        out.append(list(out[0]))
    return out


def _render_overview(features: list[dict], town_bdy, roads):
    minx, miny, maxx, maxy = town_bdy.bounds
    pad = 400.0
    minx -= pad; miny -= pad; maxx += pad; maxy += pad
    cell = 5.0
    W = int(math.ceil((maxx - minx) / cell)) + 1
    H = int(math.ceil((maxy - miny) / cell)) + 1
    canvas = np.full((H, W, 3), 248, dtype=np.uint8)

    def _px(x, y):
        return (int(round((x - minx) / cell)), int(round((maxy - y) / cell)))

    palette = [
        (170, 215, 170), (225, 190, 155), (185, 180, 225), (160, 215, 225),
        (225, 215, 155), (215, 170, 215), (165, 225, 195), (225, 175, 175),
    ]
    overlay = canvas.copy()
    by_sheet_pts = defaultdict(list)
    for ft in features:
        g = G.to_work(shape(ft["geometry"]))
        s = ft["properties"]["source_sheet"]
        idx = int(s[1:]) - 1
        col = palette[idx % len(palette)]
        for poly in (g.geoms if hasattr(g, "geoms") else [g]):
            if isinstance(poly, Polygon):
                pts = np.array([_px(x, y) for x, y in poly.exterior.coords], dtype=np.int32)
                cv2.fillPoly(overlay, [pts], col)
                cv2.polylines(canvas, [pts], True, (80, 80, 80), 1)
                c = poly.centroid
                by_sheet_pts[s].append((c.x, c.y))

    blended = cv2.addWeighted(overlay, 0.36, canvas, 0.64, 0)
    for r in roads:
        for ls in (r.geoms if hasattr(r, "geoms") else [r]):
            if isinstance(ls, LineString):
                pts = np.array([_px(x, y) for x, y in ls.coords], dtype=np.int32)
                cv2.polylines(blended, [pts], False, (180, 70, 20), 1)
    for s, pts in by_sheet_pts.items():
        mx, my = _px(sum(x for x, _ in pts) / len(pts), sum(y for _, y in pts) / len(pts))
        cv2.putText(blended, s, (mx - 18, my + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)

    b_g = town_bdy.boundary
    for ls in (b_g.geoms if hasattr(b_g, "geoms") else [b_g]):
        if isinstance(ls, LineString):
            pts = np.array([_px(x, y) for x, y in ls.coords], dtype=np.int32)
            cv2.polylines(blended, [pts], False, (0, 0, 220), 2)

    out_png = os.path.join(C.QA_DIR, "georef_overview.png")
    cv2.imwrite(out_png, blended)
    print(f"Saved {out_png} ({W}x{H})")


def main():
    C.ensure_dirs()
    roll22 = json.load(open(C.TAX_ROLL_2022_JSON))
    roll26 = json.load(open(C.TAX_ROLL_2026_JSON))
    by_pid22, by_par22, by_acct22 = _index_roll(roll22)
    by_pid26, by_par26, _ = _index_roll(roll26)
    transforms = json.load(open(os.path.join(C.WORK_DIR, "transforms.json")))
    town_bdy = G.to_work(G.load_geojson_geom(C.COUSUB_GEO))
    roads_fc = json.load(open(C.ROADS_GEO))
    roads = [G.to_work(shape(ft["geometry"])) for ft in roads_fc["features"] if ft.get("geometry")]

    raw_items = []
    for s in C.ALL_SHEETS:
        vp = os.path.join(C.WORK_DIR, f"{s}.verified.json")
        if not os.path.exists(vp):
            raise FileNotFoundError(f"Missing verified sheet: {vp}")
        sd = json.load(open(vp))
        tf = sd.get("transform") or transforms[s]
        for p in sd["parcels"]:
            rings = p.get("rings") or []
            if not rings or len(rings[0]) < 3:
                continue
            ext_r = _dedup_ring(rings[0])
            if len(ext_r) < 4:
                continue
            ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in ext_r]
            holes = [
                [G.pdf_pt_to_utm(x, y, tf) for x, y in _dedup_ring(h)]
                for h in rings[1:]
                if len(_dedup_ring(h)) >= 4
            ]
            poly = G.clean_polygonal(Polygon(ext, holes))
            if poly is None or poly.area < 20.0:
                continue
            # Clip cleanly to Etna town boundary + 30 m buffer (for survey vs TIGER drift)
            clipped = G.clean_polygonal(poly.intersection(town_bdy.buffer(30.0)))
            if clipped is None or clipped.area < 20.0:
                continue
            target_mn = str(p["target_map_num"]).strip() if p.get("target_map_num") else sd["map_num"]
            lc_val = p.get("lot_canon")
            rekey = REKEY_BY_SHEET_LOT.get((s, (lc_val or "").upper()))
            if rekey is not None:
                target_mn, lc_val = rekey
            raw_items.append({
                "sheet": s,
                "map_num": target_mn,
                "map_code": f"{int(target_mn):02d}" if target_mn.isdigit() else sd["map_code"],
                "lot_canon": lc_val,
                "lot_raw": p.get("lot_raw"),
                "map_acres": p.get("map_acres"),
                "is_partial": bool(p.get("is_partial", False)) or (rekey is not None),
                "note": p.get("note", ""),
                "geom": clipped,
            })

    # Dissolve same-(map_num, lot_canon) partials into one MultiPolygon
    grouped = []
    by_key = defaultdict(list)
    unlabeled = []
    for it in raw_items:
        if it["lot_canon"]:
            by_key[(it["map_num"], it["lot_canon"].upper())].append(it)
        else:
            unlabeled.append(it)

    for (mnum, lc), items in by_key.items():
        items.sort(key=lambda x: -x["geom"].area)
        base = dict(items[0])
        if len(items) > 1:
            base["geom"] = G.clean_polygonal(unary_union([x["geom"] for x in items]))
            base["is_partial"] = False
            notes = []
            seen_n = set()
            for x in items:
                n = (x.get("note") or "").strip()
                if n and n not in seen_n:
                    seen_n.add(n)
                    notes.append(n)
            base["note"] = "; ".join(notes)
            if base["map_acres"] is None:
                for x in items:
                    if x["map_acres"] is not None:
                        base["map_acres"] = x["map_acres"]
                        break
        if base["geom"] is not None:
            grouped.append(base)
    grouped.extend(unlabeled)

    # Sort: labeled before unlabeled, smaller first
    grouped.sort(key=lambda x: (0 if x["lot_canon"] else 1, x["geom"].area))

    accepted_geoms = []
    accepted_items = []
    tree = None
    tree_len = 0
    for it in grouped:
        g = it["geom"]
        if accepted_geoms:
            if tree is None or (len(accepted_geoms) - tree_len) >= 100:
                tree = STRtree(accepted_geoms)
                tree_len = len(accepted_geoms)
            hits = [int(h) for h in tree.query(g)]
            hits.extend(range(tree_len, len(accepted_geoms)))
            overlappers = [accepted_geoms[h] for h in hits if accepted_geoms[h].intersects(g)]
            if overlappers:
                cu = unary_union(overlappers)
                if not cu.is_empty:
                    g = G.clean_polygonal(g.difference(cu))
            if g is None or g.area < 20.0:
                continue
        it["geom"] = g
        accepted_geoms.append(g)
        accepted_items.append(it)

    # Attach all 48 Map 9 Camp Etna leased-cottage accounts (excl. parent 9-1) onto host lot 9-1
    m9_cottages = [
        r["account"] for r in roll22["records"]
        if (r.get("map_lot") or {}).get("map_num") == "9" and r["parcelid"].upper() != "9-1"
    ]
    EXTRA_SECONDARY_BY_PID["9-1"] = m9_cottages

    claimed_override_accts = {a for accts in ACCOUNT_OVERRIDE_BY_PID.values() for a in accts}
    unlab_seq = Counter()
    final_features = []
    per_sheet = defaultdict(list)
    linked22 = set()
    linked26 = set()

    for it in accepted_items:
        mnum = it["map_num"]
        lc = it["lot_canon"]
        if lc:
            pid = f"{mnum}-{lc.upper()}"
        else:
            unlab_seq[mnum] += 1
            pid = f"{mnum}-UNK-{unlab_seq[mnum]:03d}"

        if pid.upper() in ACCOUNT_OVERRIDE_BY_PID:
            recs22 = [by_acct22[a] for a in ACCOUNT_OVERRIDE_BY_PID[pid.upper()] if a in by_acct22]
            match_kind = "override"
        elif pid.upper() in SHARED_ACCOUNT_BY_PID:
            recs22 = [by_acct22[a] for a in SHARED_ACCOUNT_BY_PID[pid.upper()] if a in by_acct22]
            match_kind = "shared"
        else:
            exact22 = [r for r in by_pid22.get(pid.upper(), []) if r["account"] not in claimed_override_accts]
            match_kind = "exact" if exact22 else "unmatched"
            sub22 = [r for r in by_par22.get(pid.upper(), []) if r["account"] not in claimed_override_accts]
            extra22 = [by_acct22[a] for a in EXTRA_SECONDARY_BY_PID.get(pid.upper(), []) if a in by_acct22]
            recs22 = list({r["account"]: r for r in exact22 + sub22 + extra22}.values())

        prim22, sec22 = _pick_primary(recs22) if recs22 else (None, [])
        if prim22:
            linked22.add(prim22["account"])
            for srec in sec22:
                linked22.add(srec["account"])

        # Enrich from 2026 book when exact map_lot exists in 2026
        recs26 = list({r["account"]: r for r in (by_pid26.get(pid.upper(), []) + by_par26.get(pid.upper(), []))}.values())
        prim26, _ = _pick_primary(recs26) if recs26 else (None, [])
        if prim26:
            linked26.add(prim26["account"])
            for r in recs26:
                linked26.add(r["account"])

        active = prim26 if prim26 is not None else prim22
        active_yr = 2026 if prim26 is not None else (2022 if prim22 is not None else None)

        g_geo = G.round_geo_geom(G.to_geo(it["geom"]), nd=7)
        g_geo = G.ensure_multipolygon(g_geo)
        if g_geo is None or g_geo.is_empty:
            continue
        calc_ac = round(G.geodesic_acres(g_geo), 4)

        book, page = _parse_book_page(active["deed_ref"] if active else None)
        map_ac_pos = it.get("map_acres") if (it.get("map_acres") or 0) > 0 else None
        tac = active["taxacres"] if (active and active.get("taxacres") is not None) else (
            prim22["taxacres"] if (prim22 and prim22.get("taxacres") is not None) else map_ac_pos
        )
        area_ratio = round(calc_ac / tac, 3) if (tac and tac > 0) else None

        props = {
            "parcelid": pid,
            "map": it["map_code"],
            "lot": lc.upper() if lc else None,
            "lot_raw": it.get("lot_raw"),
            "is_partial": it["is_partial"],
            "calcacres": calc_ac,
            "map_acres": it.get("map_acres"),
            "taxacres": tac,
            "area_ratio": area_ratio,
            "tax_roll_match": match_kind if lc else "unlabeled",
            "tax_account": active["account"] if active else None,
            "map_lot_raw": active["map_lot_raw"] if active else None,
            "taxyear": active_yr,
            "owner": active["owner"] if active else None,
            "mailing_addr": active["mailing_addr"] if active else None,
            "owner_city": active["owner_city"] if active else None,
            "owner_state": active["owner_state"] if active else None,
            "owner_zip": active["owner_zip"] if active else None,
            "situs_addr": active["situs_addr"] if active else None,
            "land_value": active["land_value"] if active else None,
            "building_value": active["building_value"] if active else None,
            "exempt_value": active["exempt_value"] if active else None,
            "total_value": active["total_value"] if active else None,
            "tax_amount": active["tax_amount"] if active else None,
            "exemptions": active["exemptions"] if active else None,
            "deed_ref": active["deed_ref"] if active else None,
            "book": book,
            "page": page,
            "sale_date": active["sale_date"] if active else None,
            "secondary_accounts": [
                {"account": r["account"], "map_lot_raw": r["map_lot_raw"], "owner": r["owner"], "total_value": r["total_value"]}
                for r in sec22
            ] if sec22 else None,
            "source_sheet": it["sheet"],
            "source_url": C.SHEETS[it["sheet"]]["url"],
            "tax_roll_url": C.COMMITMENT_2026_URL if active_yr == 2026 else C.COMMITMENT_2022_URL,
            "note": it.get("note") or None,
        }
        ft = {"type": "Feature", "properties": props, "geometry": mapping(g_geo)}
        final_features.append(ft)
        per_sheet[it["sheet"]].append(ft)

    G.write_geojsonl(C.PARCELS_GEOJSONL, final_features)
    for s, fts in per_sheet.items():
        G.write_geojsonl(os.path.join(C.BY_SHEET_DIR, f"{s}.geojsonl"), fts)

    _render_overview(final_features, town_bdy, roads)

    ml22_all = [r for r in roll22["records"] if r.get("map_lot")]
    ml22 = [r for r in ml22_all if int(r["map_lot"]["map_num"]) <= 8]
    val22_linked = sum(by_acct22[a]["total_value"] for a in linked22 if a in by_acct22)
    val22_total = roll22["final_totals"]["total"]
    unlinked22 = [
        {"account": r["account"], "map_lot_raw": r["map_lot_raw"], "parcelid": r["parcelid"],
         "owner": r["owner"], "taxacres": r["taxacres"], "total_value": r["total_value"]}
        for r in ml22 if r["account"] not in linked22
    ]
    recon = {
        "total_parcels": len(final_features),
        "with_lot_label": sum(1 for f in final_features if f["properties"]["lot"]),
        "linked_parcels": sum(1 for f in final_features if f["properties"]["tax_account"] is not None),
        "linked_2022_accounts_total": len(linked22),
        "linked_2022_accounts_m1_8": sum(1 for r in ml22 if r["account"] in linked22),
        "roll22_maps1_8_accounts": len(ml22),
        "roll22_total_accounts": roll22["record_count"],
        "roll22_value_linked": val22_linked,
        "roll22_value_total": val22_total,
        "roll22_value_pct": round(100.0 * val22_linked / max(1, val22_total), 2),
        "linked_2026_accounts": len(linked26),
        "unlinked_2022_m1_8": unlinked22,
    }
    with open(os.path.join(C.OUTPUT_DIR, "reconciliation.json"), "w") as f:
        json.dump(recon, f, indent=2)

    print(
        f"Wrote {len(final_features)} parcels to {C.PARCELS_GEOJSONL}\n"
        f"  2022 roll (M01-M08): {recon['linked_2022_accounts_m1_8']}/{len(ml22)} "
        f"(all incl. M09: {len(linked22)}/{roll22['record_count']}; "
        f"${val22_linked:,}/${val22_total:,} = {recon['roll22_value_pct']:.2f}%)\n"
        f"  2026 roll enriched:  {len(linked26)} accounts"
    )


if __name__ == "__main__":
    main()
