"""Stitch, dissolve cross-sheet parcels, deduplicate, and join all 53 verified Montville, ME sheets
to the reconciled 2026 Real Estate Tax Commitment Book.

Each verified parcel dict in `<S>.verified.json` may specify:
  - `owner_sheet` (default = `<S>`): two-digit sheet owning the tax-roll lot (for cross-sheet
    matchline partials like '4-3' drawn on sheet '01' -> owner_sheet='04', lot_canon='3').
  - `lot_canon` (normalized uppercase lot key using '-' separators, e.g. '5-1-2-1', '12-2').
  - `lot_raw`: printed label text.
  - `is_partial`: bool.
  - `note`: optional audit note.
  - `rings`: polygon rings in rectified sheet pixel coordinates (0..RECT_W, 0..RECT_H).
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

DEED_BP_RE = re.compile(r"\bB(\d+)P(\d+)\b", re.I)

# Verified improvement-only / glued-suffix sub-accounts sharing a mapped parent lot
EXTRA_PARENT_LINKS = {
    "9-5-1-1-1ON": "9-5-1-1-1",  # glued 'ON' building-only sub-account
    "21-5": "21-5-2",            # 0-ac historical parent stub on same deed B4424P114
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
        pid_up = rec["parcelid"].upper()
        by_pid[pid_up].append(rec)
        if ml.get("is_sub_acct"):
            by_parent[ml["parent_parcelid"].upper()].append(rec)
        if pid_up in EXTRA_PARENT_LINKS:
            by_parent[EXTRA_PARENT_LINKS[pid_up]].append(rec)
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
            1 if (r.get("taxacres") or 0) > 0 else 0,
            1 if (r.get("land_value") or 0) > 0 else 0,
            r.get("total_value") or 0,
        ),
        reverse=True,
    )
    return ranked[0], ranked[1:]


def _render_overview(features: list[dict], town_bdy, roads, waters):
    minx, miny, maxx, maxy = town_bdy.bounds
    pad = 500.0
    minx -= pad; miny -= pad; maxx += pad; maxy += pad
    cell = 8.0
    W = int(math.ceil((maxx - minx) / cell)) + 1
    H = int(math.ceil((maxy - miny) / cell)) + 1
    canvas = np.full((H, W, 3), 248, dtype=np.uint8)

    def _px(x, y):
        return (int(round((x - minx) / cell)), int(round((maxy - y) / cell)))

    for w in waters:
        for poly in (w.geoms if hasattr(w, "geoms") else [w]):
            if isinstance(poly, Polygon):
                pts = np.array([_px(x, y) for x, y in poly.exterior.coords], dtype=np.int32)
                cv2.fillPoly(canvas, [pts], (255, 225, 185))

    for r in roads:
        for ls in (r.geoms if hasattr(r, "geoms") else [r]):
            if isinstance(ls, LineString):
                pts = np.array([_px(x, y) for x, y in ls.coords], dtype=np.int32)
                cv2.polylines(canvas, [pts], False, (195, 195, 195), 1)

    palette = [
        (170, 215, 170), (225, 190, 155), (185, 180, 225), (160, 215, 225),
        (225, 215, 155), (215, 170, 215), (165, 225, 195), (225, 175, 175),
        (195, 215, 165), (215, 195, 185), (175, 195, 225),
    ]
    overlay = canvas.copy()
    by_sheet_pts = defaultdict(list)
    for ft in features:
        g = G.to_work(shape(ft["geometry"]))
        s = ft["properties"]["source_sheet"]
        idx = int(s) % len(palette)
        col = palette[idx]
        for poly in (g.geoms if hasattr(g, "geoms") else [g]):
            if isinstance(poly, Polygon):
                pts = np.array([_px(x, y) for x, y in poly.exterior.coords], dtype=np.int32)
                cv2.fillPoly(overlay, [pts], col)
                cv2.polylines(canvas, [pts], True, (80, 80, 80), 1)
                c = poly.centroid
                by_sheet_pts[s].append((c.x, c.y))

    blended = cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0)
    for s, pts in by_sheet_pts.items():
        mx, my = _px(sum(x for x, _ in pts) / len(pts), sum(y for _, y in pts) / len(pts))
        cv2.putText(blended, s, (mx - 10, my + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 2, cv2.LINE_AA)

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
    tf = G.load_mosaic_transform()
    roll = json.load(open(C.TAX_ROLL_JSON))
    by_pid, by_parent, by_acct = _index_roll(roll)
    town_bdy = G.to_work(G.load_geojson_geom(C.COUSUB_GEO))
    roads_fc = json.load(open(C.ROADS_GEO))
    roads = [G.to_work(shape(ft["geometry"])) for ft in roads_fc["features"] if ft.get("geometry")]
    water_fc = json.load(open(C.WATER_GEO))
    waters = [G.to_work(shape(ft["geometry"])) for ft in water_fc["features"] if ft.get("geometry")]

    raw_items = []
    missing_sheets = []
    for s in C.ALL_SHEETS:
        vp = os.path.join(C.WORK_DIR, f"{s}.verified.json")
        if not os.path.exists(vp):
            missing_sheets.append(s)
            continue
        sd = json.load(open(vp))
        for p in sd["parcels"]:
            rings = p.get("rings") or []
            if not rings or len(rings[0]) < 3:
                continue
            ext = [G.rect_px_to_utm(s, x, y, tf) for x, y in rings[0]]
            holes = [[G.rect_px_to_utm(s, x, y, tf) for x, y in h] for h in rings[1:] if len(h) >= 3]
            poly = G.clean_polygonal(Polygon(ext, holes))
            if poly is None or poly.area < 20.0:
                continue
            owner_sh = str(p.get("owner_sheet") or s).zfill(2)
            mnum = str(int(owner_sh)) if owner_sh.isdigit() else owner_sh
            lc = p.get("lot_canon")
            lc_str = str(lc).upper().strip() if lc else None
            raw_items.append({
                "sheet": s,
                "owner_sheet": owner_sh,
                "map_num": mnum,
                "map_code": f"{int(mnum):03d}" if mnum.isdigit() else mnum,
                "lot_canon": lc_str,
                "lot_raw": p.get("lot_raw"),
                "map_acres": p.get("map_acres"),
                "is_partial": bool(p.get("is_partial", False)),
                "note": p.get("note", ""),
                "geom": poly,
            })
    if missing_sheets:
        raise FileNotFoundError(f"Missing verified sheets: {missing_sheets}")

    # Dissolve same-(owner_sheet, lot_canon) pieces across match lines into one MultiPolygon!
    grouped = []
    by_key = defaultdict(list)
    unlabeled = []
    for it in raw_items:
        if it["lot_canon"]:
            by_key[(it["owner_sheet"], it["lot_canon"])].append(it)
        else:
            unlabeled.append(it)

    for (osh, lc), items in by_key.items():
        # Prefer piece located on its owner_sheet, then largest area
        items.sort(key=lambda x: (0 if x["sheet"] == osh else 1, -x["geom"].area))
        base = dict(items[0])
        if len(items) > 1:
            base["geom"] = G.clean_polygonal(unary_union([x["geom"] for x in items]))
            base["is_partial"] = False
            notes = sorted({x["note"] for x in items if x["note"]})
            sheets_str = ",".join(sorted({x["sheet"] for x in items}))
            base["note"] = ("; ".join(notes) + f" [dissolved from sheets {sheets_str}]").strip()
            base["sheet"] = osh if any(x["sheet"] == osh for x in items) else items[0]["sheet"]
        if base["geom"] is not None:
            grouped.append(base)
    grouped.extend(unlabeled)

    # Sort labeled before unlabeled, smaller area first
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

    unlab_seq = Counter()
    final_features = []
    per_sheet = defaultdict(list)
    linked_accts = set()

    for it in accepted_items:
        mnum = it["map_num"]
        lc = it["lot_canon"]
        if lc:
            pid = f"{mnum}-{lc}"
        else:
            unlab_seq[mnum] += 1
            pid = f"{mnum}-UNK-{unlab_seq[mnum]:03d}"

        recs = list(by_pid.get(pid.upper(), []))
        match_kind = "exact" if recs else "unmatched"
        sub_recs = list(by_parent.get(pid.upper(), []))
        all_recs = list({r["account"]: r for r in recs + sub_recs}.values())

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
        tac = primary["taxacres"] if (primary and primary.get("taxacres") is not None) else it.get("map_acres")
        area_ratio = round(calc_ac / tac, 3) if (tac and tac > 0) else None

        props = {
            "parcelid": pid,
            "map": it["map_code"],
            "lot": lc,
            "lot_raw": it.get("lot_raw"),
            "is_partial": it["is_partial"],
            "calcacres": calc_ac,
            "map_acres": it.get("map_acres"),
            "taxacres": tac,
            "area_ratio": area_ratio,
            "tax_roll_match": match_kind if lc else "unlabeled",
            "tax_account": primary["account"] if primary else None,
            "map_lot_raw": primary["map_lot_raw"] if primary else None,
            "taxyear": C.TAX_YEAR if primary else None,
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
            "source_url": C.MAPS_URL,
            "tax_roll_url": C.COMMITMENT_URL,
            "note": it.get("note") or None,
        }
        ft = {"type": "Feature", "properties": props, "geometry": mapping(g_geo)}
        final_features.append(ft)
        per_sheet[it["sheet"]].append(ft)

    G.write_geojsonl(C.PARCELS_GEOJSONL, final_features)
    for s, fts in per_sheet.items():
        G.write_geojsonl(os.path.join(C.BY_SHEET_DIR, f"{s}.geojsonl"), fts)

    _render_overview(final_features, town_bdy, roads, waters)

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
    with open(os.path.join(C.OUTPUT_DIR, "reconciliation_2026.json"), "w") as f:
        json.dump(recon, f, indent=2)

    print(
        f"Wrote {len(final_features)} parcels to {C.PARCELS_GEOJSONL}\n"
        f"  2026 roll: {len(linked_accts)}/{len(ml_accts)} ml-accts "
        f"(${val_linked:,} / ${val_total:,} = {recon['roll_value_pct']:.2f}%)\n"
        f"  unlinked ml-accts: {len(unlinked)}"
    )


if __name__ == "__main__":
    main()
