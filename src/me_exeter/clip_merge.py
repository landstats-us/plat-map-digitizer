"""Stitch, dissolve cross-sheet parcels, deduplicate, and join all 13 verified Exeter, ME CAD maps
to the reconciled 2026 Real Estate Tax Commitment Book.

Priority order: M13 (1"=200' Exeter Corners village inset) first, then M01..M12 (1"=500').
Same-(owner_sheet, lot_canon) partials are dissolved across match lines into one MultiPolygon.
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

# Roll accounts whose map/lot was trapped in situs_addr or mis-coded in the Commitment Book:
EXTRA_ACCT_LINKS = {
    732: "3-19-2",  # Ogden, $329,550, situs '33 EATON ROAD 003-019-002+', 8.0 ac (vs 7.59 ac)
    607: "6-1",     # Merritt, $193,880, situs '27 AVENUE EXTENSION 06-001', 51.2 ac (vs 49.07 ac)
    662: "3-32",    # Eastman, $136,160, coded 003-032-001 (Swift's lot), 74.41 ac (vs 79.73 ac)
}

# Undivided same-deed / same-owner roll accounts drawn inside a single parent polygon:
EXTRA_PARENT_LINKS = {
    "1-12-1": "1-14",   # Curtis, same deed B13815P136 (6.0 + 28.0 = 34.0 vs 49.9 ac)
    "1-18-5": "1-18-2", # Crocker, same owner & deed B12969P114 (29.0 + 27.0 = 56.0 vs 56.8 ac)
    "1-34":   "1-33",   # Goodblood, same owner (30.0 + 32.0 = 62.0 vs 80.9 ac)
    "2-6-4":  "2-6",    # Rugan, same owner & deed B14363P239 (44.86 + 2.14 = 47.0 vs 43.0 ac)
    "2-7-4":  "2-7-3",  # Daigle/Beem, same deed B17604P263 (2.48 + 27.52 = 30.0 vs 31.4 ac)
    "6-43-1": "6-43",   # Emery, same owner (50.2 + 70.0 = 120.2 vs 118.7 ac)
    "7-28-3": "7-28",   # Colbath, same owner & deed B6394P284 (2.16 + 122.98 = 125.14 vs 127.3 ac)
    "8-17-4": "8-17",   # Hostetler/Lapiere, same deed B16900P76 (11.4 + 8.6 = 20.0 vs 19.4 ac)
}


def _index_roll(roll_json: dict):
    by_pid = defaultdict(list)
    by_parent = defaultdict(list)
    by_acct = {}
    for rec in roll_json["records"]:
        acct = rec["account"]
        by_acct[acct] = rec
        if acct in EXTRA_ACCT_LINKS:
            by_pid[EXTRA_ACCT_LINKS[acct].upper()].append(rec)
            continue
        ml = rec.get("map_lot")
        if not ml:
            continue
        pid_up = rec["parcelid"].upper()
        if pid_up in EXTRA_PARENT_LINKS:
            by_parent[EXTRA_PARENT_LINKS[pid_up].upper()].append(rec)
            continue
        by_pid[pid_up].append(rec)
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
            1 if (r.get("taxacres") or 0) > 0 else 0,
            1 if (r.get("land_value") or 0) > 0 else 0,
            r.get("total_value") or 0,
        ),
        reverse=True,
    )
    return ranked[0], ranked[1:]


def _poly_to_pathpatch(poly: Polygon, **kwargs):
    from matplotlib.path import Path
    from matplotlib.patches import PathPatch
    verts = []
    codes = []
    for ring in [poly.exterior] + list(poly.interiors):
        coords = list(ring.coords)
        if len(coords) < 4:
            continue
        verts.extend(coords)
        codes.append(Path.MOVETO)
        codes.extend([Path.LINETO] * (len(coords) - 2))
        codes.append(Path.CLOSEPOLY)
    return PathPatch(Path(verts, codes), **kwargs)


def _render_overview(features: list[dict], town_bdy, roads):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    minx, miny, maxx, maxy = town_bdy.bounds
    pad = 400.0
    fig, ax = plt.subplots(figsize=(10, 10), dpi=160)
    ax.set_facecolor("#f8f8f8")

    for r in roads:
        for ls in (r.geoms if hasattr(r, "geoms") else [r]):
            if isinstance(ls, LineString):
                xs, ys = ls.xy
                ax.plot(xs, ys, color="#c3c3c3", linewidth=0.5, zorder=1)

    palette = [
        "#aad7aa", "#9bbee1", "#e1b4b9", "#e1d7a0",
        "#9bd7e1", "#d7aad7", "#c3e1a5", "#afafe1",
        "#a5d7c3", "#b9c3d7", "#e1c3af", "#a5b9d7",
        "#eb785a",
    ]
    by_sheet_pts = defaultdict(list)
    for ft in features:
        g = G.to_work(shape(ft["geometry"]))
        s = ft["properties"]["source_sheet"]
        idx = int(s[1:]) - 1
        col = palette[idx % len(palette)]
        for poly in (g.geoms if hasattr(g, "geoms") else [g]):
            if isinstance(poly, Polygon):
                patch = _poly_to_pathpatch(
                    poly, facecolor=col, edgecolor="#505050",
                    linewidth=0.35, alpha=0.55, zorder=2,
                )
                ax.add_patch(patch)
                c = poly.centroid
                by_sheet_pts[s].append((c.x, c.y))

    for s, pts in by_sheet_pts.items():
        mx = sum(x for x, _ in pts) / len(pts)
        my = sum(y for _, y in pts) / len(pts)
        ax.text(
            mx, my, s, ha="center", va="center", fontsize=8.5, fontweight="bold",
            color="#b40000" if s == "M13" else "#141414", zorder=5,
        )

    b_g = town_bdy.boundary
    for ls in (b_g.geoms if hasattr(b_g, "geoms") else [b_g]):
        if isinstance(ls, LineString):
            xs, ys = ls.xy
            ax.plot(xs, ys, color="#dc0000", linewidth=1.4, zorder=4)

    ax.set_xlim(minx - pad, maxx + pad)
    ax.set_ylim(miny - pad, maxy + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Exeter, ME — {len(features)} Digitized Parcels (PathPatch hole-aware)", fontsize=11, pad=6)
    out_png = os.path.join(C.QA_DIR, "georef_overview.png")
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.08, dpi=160)
    plt.close(fig)
    print(f"Saved {out_png} (PathPatch hole-aware)")


def main():
    C.ensure_dirs()
    roll = json.load(open(C.TAX_ROLL_JSON))
    by_pid, by_parent, by_acct = _index_roll(roll)
    town_bdy = G.to_work(G.load_geojson_geom(C.COUSUB_GEO))
    roads_fc = json.load(open(C.ROADS_GEO))
    roads = [G.to_work(shape(ft["geometry"])) for ft in roads_fc["features"] if ft.get("geometry")]

    order = ["M13"] + [f"M{i:02d}" for i in range(1, 13)]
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
            ext = [G.pdf_pt_to_utm(x, y, tf) for x, y in rings[0]]
            holes = [[G.pdf_pt_to_utm(x, y, tf) for x, y in h] for h in rings[1:] if len(h) >= 3]
            poly = G.clean_polygonal(Polygon(ext, holes))
            if poly is None or poly.area < 15.0:
                continue
            osh = str(p.get("owner_sheet") or s).upper()
            if osh.isdigit():
                osh = f"M{int(osh):02d}"
            mnum = str(int(osh[1:])) if osh.startswith("M") and osh[1:].isdigit() else sd["map_num"]
            lc = p.get("lot_canon")
            lc_str = str(lc).upper().strip() if lc else None
            raw_items.append({
                "sheet": s,
                "owner_sheet": osh,
                "map_num": mnum,
                "map_code": f"{int(mnum):03d}" if mnum.isdigit() else mnum,
                "lot_canon": lc_str,
                "lot_raw": p.get("lot_raw"),
                "map_acres": p.get("map_acres"),
                "is_partial": bool(p.get("is_partial", False)),
                "note": p.get("note", ""),
                "geom": poly,
            })

    grouped = []
    by_key = defaultdict(list)
    unlabeled = []
    for it in raw_items:
        if it["lot_canon"]:
            by_key[(it["owner_sheet"], it["lot_canon"])].append(it)
        else:
            unlabeled.append(it)

    for (osh, lc), items in by_key.items():
        items.sort(key=lambda x: (0 if x["sheet"] == "M13" else (1 if x["sheet"] == osh else 2), -x["geom"].area))
        base = dict(items[0])
        if len(items) > 1:
            base["geom"] = G.clean_polygonal(unary_union([x["geom"] for x in items]))
            base["is_partial"] = False
            notes = sorted({x["note"] for x in items if x["note"]})
            base["note"] = "; ".join(notes)
            base["sheet"] = osh if any(x["sheet"] == osh for x in items) else items[0]["sheet"]
        if base["geom"] is not None:
            grouped.append(base)
    grouped.extend(unlabeled)

    grouped.sort(key=lambda x: (0 if x["sheet"] == "M13" else 1, 0 if x["lot_canon"] else 1, x["geom"].area))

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
            if g is None or g.area < 15.0:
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
            "source_url": C.SHEETS[it["sheet"]]["url"],
            "tax_roll_url": C.COMMITMENT_URL,
            "note": it.get("note") or None,
        }
        ft = {"type": "Feature", "properties": props, "geometry": mapping(g_geo)}
        final_features.append(ft)
        per_sheet[it["sheet"]].append(ft)

    # Final EPSG:4326 pass after 7-dp rounding so rounded slivers cannot exceed 1 m^2 overlap
    final_features.sort(key=lambda ft: (0 if ft["properties"]["source_sheet"] == "M13" else 1, ft["properties"]["calcacres"]))
    geo_geoms = []
    geo_tree = None
    geo_tree_len = 0
    cleaned_features = []
    for ft in final_features:
        g_geo = G.ensure_multipolygon(G.round_geo_geom(shape(ft["geometry"]), nd=7))
        if g_geo is None or g_geo.is_empty:
            continue
        if geo_geoms:
            if geo_tree is None or (len(geo_geoms) - geo_tree_len) >= 100:
                geo_tree = STRtree(geo_geoms)
                geo_tree_len = len(geo_geoms)
            hits = [int(h) for h in geo_tree.query(g_geo)]
            hits.extend(range(geo_tree_len, len(geo_geoms)))
            ov = [geo_geoms[h] for h in hits if geo_geoms[h].intersects(g_geo)]
            if ov:
                cu = unary_union(ov)
                if not cu.is_empty:
                    inter = g_geo.intersection(cu)
                    if not inter.is_empty and G.geodesic_area_m2(inter) > 0.05:
                        g_geo = G.ensure_multipolygon(G.clean_polygonal(g_geo.difference(cu)))
                        if g_geo is None or g_geo.is_empty:
                            continue
                        ft["properties"]["calcacres"] = round(G.geodesic_acres(g_geo), 4)
                        tac = ft["properties"].get("taxacres")
                        ft["properties"]["area_ratio"] = round(ft["properties"]["calcacres"] / tac, 3) if (tac and tac > 0) else None
        ft["geometry"] = mapping(g_geo)
        geo_geoms.append(g_geo)
        cleaned_features.append(ft)
    final_features = cleaned_features
    per_sheet = defaultdict(list)
    for ft in final_features:
        per_sheet[ft["properties"]["source_sheet"]].append(ft)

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
    linked_ml = sum(1 for r in ml_accts if r["account"] in linked_accts)
    recovered_no_ml = len(linked_accts) - linked_ml
    recon = {
        "total_parcels": len(final_features),
        "with_lot_label": sum(1 for f in final_features if f["properties"]["lot"]),
        "linked_parcels": sum(1 for f in final_features if f["properties"]["tax_account"] is not None),
        "linked_accounts": len(linked_accts),
        "linked_ml_accounts": linked_ml,
        "recovered_no_ml_accounts": recovered_no_ml,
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
        f"  2026 roll: {linked_ml}/{len(ml_accts)} ml-accts (+{recovered_no_ml} recovered no_ml = {len(linked_accts)} accts) "
        f"(${val_linked:,} / ${val_total:,} = {recon['roll_value_pct']:.2f}%)\n"
        f"  unlinked ml-accts: {len(unlinked)}"
    )


if __name__ == "__main__":
    main()
