"""Transform, merge, deduplicate, and join all 12 verified Prospect, ME GeoPDF maps
(plus audited cross-sheet P/O recoveries) to the reconciled 2025 Real Estate Tax
Commitment Book.

Priority order: M12 (1"=200' village inset) first, then M01..M11 (1"=400'), then
cross-sheet P/O recoveries (10-9-1, 3-1, 8-9) trimmed strictly against non-target
in-map parcels so zero existing parcels shift or overlap.
Same-(map_num, lot_canon) partial polygons are dissolved into a single MultiPolygon.
Overlaps are resolved cleanly against the accepted union (STRtree + unindexed tail).
Survey-grade GeoPDF parcels are kept unclipped against TIGER's generalized boundary.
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
from shapely.geometry import Polygon, LineString, shape, mapping
from shapely.ops import unary_union
import config as C
import geo_utils as G
import recover_cross_sheet as RCS

DEED_BP_RE = re.compile(r"\bB(\d+)P(\d+)\b", re.I)

# Explicit roll-account assignments verified in the 10-subagent forensic audit:
# * 9-22-1 (2.94 ac equilateral triangle carved out of 9-22) is Maine RSA #4 cell tower
#   account 363 (09-22-00-99, 3.0 ac, $995,480); 9-22 keeps parent HYK, JOHN JR (104.5 ac).
ACCOUNT_OVERRIDE_BY_PID = {
    "9-22-1": [363],
}
# * 5-27 ('(w/ 5-27-3)', $0 acct 167, deed B4913P240) merged into 5-27-3 per black Z-hook.
EXTRA_SECONDARY_BY_PID = {
    "5-27-3": [167],
}
# Preferred home sheet when a multi-part parcel spans multiple sheets.
HOME_SHEET_BY_PID = {
    "10-9-1": "M10",
    "3-1": "M03",
    "8-9": "M08",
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

    for r in roads:
        for ls in (r.geoms if hasattr(r, "geoms") else [r]):
            if isinstance(ls, LineString):
                pts = np.array([_px(x, y) for x, y in ls.coords], dtype=np.int32)
                cv2.polylines(canvas, [pts], False, (190, 190, 190), 1)

    palette = [
        (170, 215, 170), (225, 190, 155), (185, 180, 225), (160, 215, 225),
        (225, 215, 155), (215, 170, 215), (165, 225, 195), (225, 175, 175),
        (195, 215, 165), (215, 195, 185), (175, 195, 225), (90, 120, 235),
    ]
    overlay = canvas.copy()
    by_sheet_pts = defaultdict(list)
    for ft in features:
        g = G.to_work(shape(ft["geometry"]))
        s = ft["properties"]["source_sheet"]
        pid = ft["properties"]["parcelid"]
        idx = int(s[1:]) - 1
        col = palette[idx % len(palette)]
        if pid == "10-9-1":
            col = (80, 180, 245)  # highlight CMP transmission corridor
        elif pid == "3-1":
            col = (140, 215, 140)  # highlight State of Maine Marsh River corridor
        for poly in (g.geoms if hasattr(g, "geoms") else [g]):
            if isinstance(poly, Polygon):
                pts = np.array([_px(x, y) for x, y in poly.exterior.coords], dtype=np.int32)
                cv2.fillPoly(overlay, [pts], col)
                for h in poly.interiors:
                    hpts = np.array([_px(x, y) for x, y in h.coords], dtype=np.int32)
                    cv2.fillPoly(overlay, [hpts], (248, 248, 248))
                cv2.polylines(canvas, [pts], True, (80, 80, 80), 1)
                c = poly.centroid
                if pid not in ("10-9-1", "3-1"):
                    by_sheet_pts[s].append((c.x, c.y))

    blended = cv2.addWeighted(overlay, 0.38, canvas, 0.62, 0)
    for s, pts in by_sheet_pts.items():
        mx, my = _px(sum(x for x, _ in pts) / len(pts), sum(y for _, y in pts) / len(pts))
        cv2.putText(
            blended, s, (mx - 14, my + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
            (0, 0, 160) if s == "M12" else (20, 20, 20), 2, cv2.LINE_AA,
        )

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
    roll = json.load(open(C.TAX_ROLL_JSON))
    by_pid, by_parent, by_acct = _index_roll(roll)
    town_bdy = G.to_work(G.load_geojson_geom(C.COUSUB_GEO))
    roads_fc = json.load(open(C.ROADS_GEO))
    roads = [G.to_work(shape(ft["geometry"])) for ft in roads_fc["features"] if ft.get("geometry")]

    # M12 (1"=200' village inset) first, then M01..M11
    order = ["M12"] + [f"M{i:02d}" for i in range(1, 12)]
    raw_items = []
    for s in order:
        vp = os.path.join(C.WORK_DIR, f"{s}.verified.json")
        if not os.path.exists(vp):
            raise FileNotFoundError(f"Missing verified sheet: {vp}")
        sd = json.load(open(vp))
        tf = sd["transform"]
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
            # Keep verified survey-grade GeoPDF parcels intact (do not clip off real
            # town-line lots like M02 4 & 4-1 across TIGER's generalized boundary).
            raw_items.append({
                "sheet": s,
                "map_num": sd["map_num"],
                "map_code": sd["map_code"],
                "lot_canon": p.get("lot_canon"),
                "lot_raw": p.get("lot_raw"),
                "map_acres": p.get("map_acres"),
                "is_partial": bool(p.get("is_partial", False)),
                "is_cross_sheet": False,
                "note": p.get("note", ""),
                "geom": poly,
            })

    # Recover audited cross-sheet P/O polygons (10-9-1, 3-1, 8-9) and trim strictly
    # against all non-target in-map parcels so zero existing parcels are shaved.
    print("Recovering cross-sheet P/O parcels...")
    in_map_by_pid = defaultdict(list)
    for it in raw_items:
        if it["lot_canon"]:
            in_map_by_pid[f"{it['map_num']}-{it['lot_canon'].upper()}"].append(it["geom"])
    in_map_all = [it["geom"] for it in raw_items]
    in_map_tree = STRtree(in_map_all)
    in_map_pids = [
        f"{it['map_num']}-{it['lot_canon'].upper()}" if it["lot_canon"] else ""
        for it in raw_items
    ]
    cross_items = RCS.extract_cross_sheet_partials()
    trimmed_cross = []
    for ci in cross_items:
        tgt_pid = f"{ci['map_num']}-{ci['lot_canon'].upper()}"
        g = ci["geom"]
        hits = [int(h) for h in in_map_tree.query(g) if in_map_pids[int(h)] != tgt_pid and in_map_all[int(h)].intersects(g)]
        if hits:
            blocker = unary_union([in_map_all[h] for h in hits])
            g = G.clean_polygonal(g.difference(blocker))
        if g is None or g.area < 20.0:
            continue
        # Drop microscopic cross-sheet seam slivers (< 200 m^2) detached from the main piece
        parts = [p for p in (g.geoms if hasattr(g, "geoms") else [g]) if isinstance(p, Polygon) and p.area >= 200.0]
        if not parts:
            continue
        ci["geom"] = G.clean_polygonal(unary_union(parts))
        trimmed_cross.append(ci)
    raw_items.extend(trimmed_cross)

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
        pid_key = f"{mnum}-{lc}"
        home_s = HOME_SHEET_BY_PID.get(pid_key)
        items.sort(key=lambda x: (
            0 if (home_s and x["sheet"] == home_s and not x["is_cross_sheet"]) else 1,
            0 if not x["is_cross_sheet"] else 1,
            0 if x["sheet"] == "M12" else 1,
            -x["geom"].area,
        ))
        base = dict(items[0])
        if len(items) > 1:
            base["geom"] = G.clean_polygonal(unary_union([x["geom"] for x in items]))
            base["is_partial"] = False
            notes = []
            seen_notes = set()
            for x in items:
                n = (x.get("note") or "").strip()
                if n and n not in seen_notes:
                    seen_notes.add(n)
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

    # Sort: M12 first, then non-corridor labeled parcels, then cross-sheet unions, then unlabeled, smaller first
    grouped.sort(key=lambda x: (
        0 if x["sheet"] == "M12" else 1,
        0 if x["lot_canon"] else 1,
        1 if f"{x['map_num']}-{x['lot_canon'].upper() if x['lot_canon'] else ''}" in HOME_SHEET_BY_PID else 0,
        x["geom"].area,
    ))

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

    # Track accounts explicitly claimed by ACCOUNT_OVERRIDE_BY_PID so parent lots don't duplicate them
    claimed_override_accts = {
        a for accts in ACCOUNT_OVERRIDE_BY_PID.values() for a in accts
    }

    unlab_seq = Counter()
    final_features = []
    per_sheet = defaultdict(list)
    linked_accts = set()

    for it in accepted_items:
        mnum = it["map_num"]
        lc = it["lot_canon"]
        if lc:
            pid = f"{mnum}-{lc.upper()}"
        else:
            unlab_seq[mnum] += 1
            pid = f"{mnum}-UNK-{unlab_seq[mnum]:03d}"

        if pid.upper() in ACCOUNT_OVERRIDE_BY_PID:
            all_recs = [by_acct[a] for a in ACCOUNT_OVERRIDE_BY_PID[pid.upper()] if a in by_acct]
            match_kind = "override"
        else:
            recs = [r for r in by_pid.get(pid.upper(), []) if r["account"] not in claimed_override_accts]
            match_kind = "exact" if recs else "unmatched"
            sub_recs = [r for r in by_parent.get(pid.upper(), []) if r["account"] not in claimed_override_accts]
            extra_recs = [by_acct[a] for a in EXTRA_SECONDARY_BY_PID.get(pid.upper(), []) if a in by_acct]
            all_recs = list({r["account"]: r for r in recs + sub_recs + extra_recs}.values())

        g_geo = G.round_geo_geom(G.to_geo(it["geom"]), nd=7)
        g_geo = G.ensure_multipolygon(g_geo)
        if g_geo is None or g_geo.is_empty:
            continue
        calc_ac = round(G.geodesic_acres(g_geo), 4)

        primary, secondary = _pick_primary(all_recs) if all_recs else (None, [])
        if primary:
            linked_accts.add(primary["account"])
            for srec in secondary:
                linked_accts.add(srec["account"])

        book, page = _parse_book_page(primary["deed_ref"] if primary else None)
        map_ac_pos = it.get("map_acres") if (it.get("map_acres") or 0) > 0 else None
        tac = primary["taxacres"] if (primary and primary.get("taxacres") is not None) else map_ac_pos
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
            "tax_account": primary["account"] if primary else None,
            "map_lot_raw": primary["map_lot_raw"] if primary else None,
            "taxyear": 2025 if primary else None,
            "owner": primary["owner"] if primary else None,
            "mailing_addr": primary["mailing_addr"] if primary else None,
            "owner_city": primary["owner_city"] if primary else None,
            "owner_state": primary["owner_state"] if primary else None,
            "owner_zip": primary["owner_zip"] if primary else None,
            "situs_addr": primary["situs_addr"] if primary else None,
            "land_value": primary["land_value"] if primary else None,
            "building_value": primary["building_value"] if primary else None,
            "exempt_value": primary["exempt_value"] if primary else None,
            "total_value": primary["total_value"] if primary else None,
            "tax_amount": primary["tax_amount"] if primary else None,
            "exemptions": primary["exemptions"] if primary else None,
            "deed_ref": primary["deed_ref"] if primary else None,
            "book": book,
            "page": page,
            "sale_date": primary["sale_date"] if primary else None,
            "secondary_accounts": [
                {"account": r["account"], "map_lot_raw": r["map_lot_raw"], "owner": r["owner"], "total_value": r["total_value"]}
                for r in secondary
            ] if secondary else None,
            "source_sheet": it["sheet"],
            "source_url": C.SHEETS[it["sheet"]]["url"],
            "tax_roll_url": C.COMMITMENT_URL,
            "note": it.get("note") or None,
        }
        ft = {"type": "Feature", "properties": props, "geometry": mapping(g_geo)}
        final_features.append(ft)
        per_sheet[it["sheet"]].append(ft)

    G.write_geojsonl(C.PARCELS_GEOJSONL, final_features)
    for s, fts in per_sheet.items():
        G.write_geojsonl(os.path.join(C.BY_SHEET_DIR, f"{s}.geojsonl"), fts)

    _render_overview(final_features, town_bdy, roads)

    ml_accts = [r for r in roll["records"] if r.get("map_lot")]
    unlinked = [
        {"account": r["account"], "map_lot_raw": r["map_lot_raw"], "parcelid": r["parcelid"],
         "owner": r["owner"], "taxacres": r["taxacres"], "total_value": r["total_value"]}
        for r in ml_accts if r["account"] not in linked_accts
    ]
    val_linked = sum(by_acct[a]["total_value"] for a in linked_accts if a in by_acct)
    val_total = roll["final_totals"]["total"]
    recon = {
        "total_parcels": len(final_features),
        "with_lot_label": sum(1 for f in final_features if f["properties"]["lot"]),
        "linked_parcels": sum(1 for f in final_features if f["properties"]["tax_account"] is not None),
        "linked_accounts": len(linked_accts),
        "roll_with_ml_accounts": len(ml_accts),
        "roll_total_accounts": roll["record_count"],
        "roll_value_linked": val_linked,
        "roll_value_total": val_total,
        "roll_value_pct": round(100.0 * val_linked / max(1, val_total), 2),
        "unlinked_ml_accounts": unlinked,
    }
    with open(os.path.join(C.OUTPUT_DIR, "reconciliation_2025.json"), "w") as f:
        json.dump(recon, f, indent=2)

    print(
        f"Wrote {len(final_features)} parcels to {C.PARCELS_GEOJSONL}\n"
        f"  2025 roll: {len(linked_accts)}/{len(ml_accts)} ml-accts "
        f"(${val_linked:,} / ${val_total:,} = {recon['roll_value_pct']:.2f}%)"
    )


if __name__ == "__main__":
    main()
