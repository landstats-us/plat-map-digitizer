"""Clip, resolve overlaps, union split/P-O parcels, link 2026 Tax Commitment Book,
compute GRS80 geodesic areas, and write output/knox/parcels.geojsonl.

All 12 Knox 2026 sheets were digitally updated through April 1, 2026 by Eastern Mapping
Services at 1 in = 400 ft. Precedence:
  1. Matched commitment-book parcels beat unnumbered/extra slivers.
  2. Smaller lots beat giant background lots so no small lot is ever swallowed.
  3. Polygons sharing the same canonical (map, lot) — e.g. split across a road/stream
     or continued across a match-line via P/O — are dissolved into one MultiPolygon.
"""
from __future__ import annotations
import json
import math
import os
import re
from collections import Counter
import cv2
import numpy as np
from shapely import STRtree
from shapely.geometry import Polygon, MultiPolygon, LineString, mapping
from shapely.ops import unary_union
import config as C
import geo_utils as G
from georeference import transform_pts
from parse_tax_roll import canonical_map_lot, loose_lot_key

# Verified PDF-to-commitment-book label aliases (proven by area + Overture address points)
LOT_ALIASES: dict[tuple[str, str], tuple[str, str]] = {
    ("8", "23"): ("8", "23-1"),  # acct 638 NEW BEAT FARM LLC, 23.0 ac vs 21.60 ac mapped
}

# Per-(sheet, polygon_id) overrides for duplicate printed labels on the same sheet
POLY_ID_LOT_OVERRIDES: dict[tuple[str, int], str] = {
    ("08", 111): "72-1",  # 1.87 ac parallelogram 7.2 m from 1283 BAILEY RD (acct 366 BILODEAU, 2.0 ac)
    ("03", 40): "33-1",   # 29.22 ac NE parcel between 33 and 34 (acct 77 LAWLER, 20.0 ac)
}


# Verified gray adjacent-sheet P/O polygons that fill neatline-clipped gaps across Maps 01-11.
# Each tuple: (pdf_sheet, target_pt_xy, ref_map, lot, notes)
EXTRA_GRAY_PO: list[tuple[str, tuple[float, float], str, str, str]] = [
    ("01", (1066.7, 759.8), "3", "25", "Gray P/O 3-25 on Map 01 (Frye Mountain WMA, unrolled state land)"),
    ("03", (718.0, 524.8), "5", "48", "Gray P/O 5-48 on Map 03 (Frye Mountain WMA, unrolled state land)"),
    ("03", (1563.9, 210.0), "6", "8", "Gray P/O 6-8 on Map 03 (completes clipped Map 06 lot 8)"),
    ("05", (2275.2, 444.0), "6", "43", "Gray P/O 6-43 on Map 05 (completes clipped Map 06 lot 43)"),
    ("06", (1595.6, 218.1), "9", "33", "Gray P/O 9-33 on Map 06 (completes clipped Map 09 lot 33)"),
    ("06", (1917.4, 245.1), "9", "31-2", "Gray P/O 9-31-2 on Map 06 (completes clipped Map 09 lot 31-2)"),
    ("06", (143.3, 746.9), "5", "50-1-1", "Gray P/O 5-50-1-1 on Map 06 (completes clipped Map 05 lot 50-1-1)"),
    ("06", (144.1, 1221.2), "5", "51", "Gray P/O 5-51 on Map 06 (completes clipped Map 05 lot 51)"),
    ("07", (1719.5, 262.1), "10", "26", "Gray P/O 10-26 on Map 07 (completes clipped Map 10 lot 26)"),
    ("07", (2099.6, 268.6), "10", "38", "Gray P/O 10-38 on Map 07 (completes clipped Map 10 lot 38)"),
]


def _extract_gray_po_for_sheet(sheet: str) -> list[dict]:
    """Extract visually verified gray P/O polygons from `sheet` PDF."""
    targets = [t for t in EXTRA_GRAY_PO if t[0] == sheet]
    if not targets:
        return []
    import pymupdf
    from shapely.geometry import Point, box
    from extract_sheet import _drawing_to_rings, _rings_to_geom, _is_color, NEATLINE

    doc = pymupdf.open(C.pdf_path(sheet))
    neat = box(*NEATLINE)
    grays = []
    for d in doc[0].get_drawings():
        f = d.get("fill")
        r = d["rect"]
        if r.x0 >= NEATLINE[2] - 2 or r.width > 3000:
            continue
        if f and _is_color(f, (0.78, 0.78, 0.78), 0.08):
            rings = _drawing_to_rings(d)
            if not rings:
                continue
            gp = _rings_to_geom(rings)
            if gp is None:
                continue
            gp = gp.intersection(neat)
            if not gp.is_empty and gp.area > 2000:
                grays.append(gp)

    out = []
    for idx, (_, (tx, ty), ref_map, lot, note) in enumerate(targets):
        pt = Point(tx, ty)
        hits = [g for g in grays if g.contains(pt)]
        if not hits:
            print(f"  WARN: gray P/O {ref_map}-{lot} not found at ({tx},{ty}) on sheet {sheet}")
            continue
        gp = min(hits, key=lambda g: g.area)
        poly = max(gp.geoms, key=lambda g: g.area) if hasattr(gp, "geoms") else gp
        out.append({
            "id": 900 + idx,
            "lot": lot,
            "raw_label": f"P/O {ref_map}-{lot}",
            "ref_map": ref_map,
            "part_of": True,
            "extra": True,
            "split": False,
            "confidence": "high",
            "notes": note,
            "rings": [list(poly.exterior.coords)] + [list(h.coords) for h in poly.interiors],
        })
    return out


def _tx_ring(ring_pt, tr):
    arr = np.asarray(ring_pt, dtype=np.float64)
    e, n = transform_pts(arr, tr["cx_pt"], tr["cy_pt"], tr["scale_m_per_pt"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
    return list(zip(e.tolist(), n.tolist()))


def _clean_utm(g, min_part_m2: float = 15.0):
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = g.buffer(0)
    mp = G.to_multipolygon(g)
    if mp is None:
        return None
    parts = [p for p in mp.geoms if p.area >= min_part_m2]
    return MultiPolygon(parts) if parts else None


def _build_roll_indexes(roll: dict):
    exact: dict[str, list[dict]] = {}
    loose: dict[str, list[dict]] = {}
    on_parent: dict[str, list[dict]] = {}
    for rec in roll["records"]:
        for ml in rec.get("map_lots", []):
            ck = ml["canonical_key"]
            lk = ml["loose_key"]
            entry = {**rec, "_unit": ml.get("unit"), "_raw_lot": ml["lot"]}
            exact.setdefault(ck, []).append(entry)
            loose.setdefault(lk, []).append(entry)
            m_on = re.match(r"^(.+?)(?:-?ON(?:-?\d+)?|-?99)$", ml["lot"], re.I)
            if m_on or (ml.get("unit") and re.match(r"^ON", ml["unit"], re.I)):
                base = m_on.group(1) if m_on else ml["lot"]
                bck = canonical_map_lot(ml["map"], base)
                if bck:
                    on_parent.setdefault(bck, []).append(entry)

    def sort_key(r):
        is_unit = 1 if r.get("_unit") else 0
        is_on = 1 if re.search(r"(?:ON|99)$", str(r.get("_raw_lot") or ""), re.I) else 0
        has_land = 0 if (r.get("land_value") or 0) > 0 else 1
        has_ac = 0 if r.get("taxacres") is not None else 1
        return (is_unit, is_on, has_land, has_ac, -(r.get("total_value") or 0), r["account"])

    for d in (exact, loose, on_parent):
        for k in d:
            d[k].sort(key=sort_key)
    return exact, loose, on_parent


def _lookup_roll(mnum: str, lot: str | None, exact: dict, loose: dict):
    if not lot:
        return "unmatched", [], None
    ck = canonical_map_lot(mnum, lot)
    if ck and ck in exact:
        return "exact", exact[ck], (mnum, lot)
    lk = loose_lot_key(mnum, lot)
    if lk and lk in loose:
        return "loose", loose[lk], (mnum, lot)
    if (mnum, lot) in LOT_ALIASES:
        am, al = LOT_ALIASES[(mnum, lot)]
        ack = canonical_map_lot(am, al)
        if ack and ack in exact:
            return "alias", exact[ack], (am, al)
    return "unmatched", [], (mnum, lot)


def _format_parcelid(mnum: str, lot: str | None, pid_idx: int) -> str:
    if not lot:
        return f"{int(mnum):03d}-UN{pid_idx:03d}"
    clean_lot = re.sub(r"\s+", "", lot.upper())
    return f"{int(mnum):03d}-{clean_lot}"


def _render_final_png(features_utm: list[dict], cousub, out_path: str):
    minx, miny, maxx, maxy = cousub.bounds
    pad = 300
    x0, y0, x1, y1 = minx - pad, miny - pad, maxx + pad, maxy + pad
    res = max(x1 - x0, y1 - y0) / 2000.0
    W = int(math.ceil((x1 - x0) / res))
    H = int(math.ceil((y1 - y0) / res))
    canvas = np.full((H, W, 3), 252, dtype=np.uint8)

    def to_px(coords):
        arr = np.asarray(coords, dtype=np.float64)
        c = np.round((arr[:, 0] - x0) / res).astype(np.int32)
        r = np.round((y1 - arr[:, 1]) / res).astype(np.int32)
        return np.column_stack([c, r])

    for props, geom in G.load_edges_utm(None):
        geoms = geom.geoms if hasattr(geom, "geoms") else [geom]
        col = (235, 185, 120) if props.get("hydroflg") == "Y" else (210, 210, 210)
        for ls in geoms:
            if isinstance(ls, LineString):
                cv2.polylines(canvas, [to_px(ls.coords)], False, col, 1)

    overlay = canvas.copy()
    for ft in features_utm:
        matched = ft["tax_roll_match"] != "unmatched"
        col = (120, 200, 120) if matched else (100, 175, 245)
        bcol = (40, 110, 40) if matched else (30, 90, 170)
        for poly in ft["geom"].geoms:
            px = to_px(poly.exterior.coords)
            cv2.fillPoly(overlay, [px], col)
            cv2.polylines(canvas, [px], True, bcol, 1)
    blended = cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0)
    cv2.polylines(blended, [to_px(cousub.exterior.coords)], True, (0, 0, 0), 2)
    cv2.putText(blended, "Knox ME - Final Merged & Linked Parcels (Green=Linked 2026 Roll, Orange=Extra/Unmatched)",
                (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(out_path, blended)
    print(f"Wrote {out_path} ({W}x{H})")


def run():
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    roll = json.load(open(C.TAX_ROLL_JSON))
    exact_idx, loose_idx, on_parent_idx = _build_roll_indexes(roll)
    cousub_utm = G.load_cousub_utm()
    cousub_geo = G.load_cousub_geo()

    items = []
    for s in C.ALL_SHEETS:
        data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        tr = georef[s]
        mnum = data["map_num"]
        sheet_polys = list(data["parcels"]) + _extract_gray_po_for_sheet(s)
        for p in sheet_polys:
            ext = _tx_ring(p["rings"][0], tr)
            holes = [_tx_ring(hr, tr) for hr in p["rings"][1:]]
            try:
                g = Polygon(ext, holes)
            except Exception:
                continue
            g = _clean_utm(g, min_part_m2=15.0)
            if g is None:
                continue
            g_clip = _clean_utm(g.intersection(cousub_utm), min_part_m2=15.0)
            if g_clip is None:
                continue
            lot = POLY_ID_LOT_OVERRIDES.get((s, int(p.get("id", -1))), p.get("lot"))
            override_note = " [override from duplicate PDF label]" if (s, int(p.get("id", -1))) in POLY_ID_LOT_OVERRIDES else ""
            owner_map = str(p["ref_map"]) if (p.get("part_of") and p.get("ref_map")) else mnum
            lot_clean = lot.upper() if (lot and lot.upper() in ("CEMETERY", "UNKNOWN")) else lot
            match_kind, _, alias_key = _lookup_roll(owner_map, lot_clean, exact_idx, loose_idx)
            if alias_key is not None and match_kind == "alias":
                owner_map, lot_clean = alias_key
            items.append({
                "sheet": s,
                "owner_map": owner_map,
                "lot": lot_clean,
                "part_of": bool(p.get("part_of")),
                "extra": bool(p.get("extra")),
                "split": bool(p.get("split")),
                "confidence": p.get("confidence", "high"),
                "raw_label": p.get("raw_label"),
                "notes": ((p.get("notes") or "") + override_note).strip(),
                "prio": 0 if not p.get("part_of") else -1,
                "is_matched": match_kind != "unmatched",
                "match_kind": match_kind,
                "geom": g_clip,
                "orig_area": g_clip.area,
            })

    print(f"Transformed & clipped to cousub: {len(items)} raw sheet polygons")

    # Prefer native (non-P/O) sheets, then matched parcels, then smaller parcels
    items.sort(key=lambda it: (-it["prio"], 0 if it["is_matched"] else 1, it["orig_area"]))

    claimed_geoms = []
    claimed_keys = []
    tree_dirty = True
    tree = None
    carved = []

    for it in items:
        g = it["geom"]
        my_key = (it["owner_map"], it["lot"]) if it["lot"] else None
        if claimed_geoms:
            if tree_dirty:
                tree = STRtree(claimed_geoms)
                tree_dirty = False
            hits = tree.query(g)
            sub = []
            for hi in hits:
                if my_key is not None and claimed_keys[hi] == my_key:
                    continue
                cg = claimed_geoms[hi]
                if g.intersects(cg):
                    sub.append(cg)
            if sub:
                diff = g.difference(unary_union(sub))
                g = _clean_utm(diff, min_part_m2=20.0)
                if g is None:
                    continue
                if g.area < 0.03 * it["orig_area"] and g.area < 120.0:
                    continue
        it["geom"] = g
        carved.append(it)
        claimed_geoms.append(g)
        claimed_keys.append(my_key)
        tree_dirty = True

    print(f"After overlap carving: {len(carved)} polygons")

    grouped = {}
    unkeyed = []
    for it in carved:
        if it["lot"] and it["lot"].upper() not in ("CEMETERY",):
            grouped.setdefault((it["owner_map"], it["lot"]), []).append(it)
        else:
            unkeyed.append(it)

    merged = []
    for (om, lt), plist in sorted(grouped.items(), key=lambda kv: (int(kv[0][0]) if kv[0][0].isdigit() else 999, kv[0][1])):
        u = _clean_utm(unary_union([x["geom"] for x in plist]), min_part_m2=20.0)
        if u is None:
            continue
        plist_sorted = sorted(plist, key=lambda x: (-x["prio"], 1 if x["part_of"] else 0, -x["orig_area"]))
        best = plist_sorted[0]
        sheets = sorted({x["sheet"] for x in plist})
        merged.append({
            "owner_map": om,
            "lot": lt,
            "sheet": best["sheet"],
            "sheets": sheets,
            "geom": u,
            "confidence": best["confidence"],
            "notes": "; ".join(sorted({x["notes"] for x in plist if x["notes"]}))[:400],
            "raw_label": best["raw_label"],
            "part_of_merged": len(sheets) > 1,
        })

    for it in unkeyed:
        merged.append({
            "owner_map": it["owner_map"],
            "lot": it["lot"],
            "sheet": it["sheet"],
            "sheets": [it["sheet"]],
            "geom": it["geom"],
            "confidence": it["confidence"],
            "notes": it["notes"][:400],
            "raw_label": it["raw_label"],
            "part_of_merged": False,
        })

    features = []
    un_idx = 0
    match_counts = Counter()
    seen_primary_accts = set()
    used_pids = set()

    for m in merged:
        om, lt = m["owner_map"], m["lot"]
        match_kind, recs, _ = _lookup_roll(om, lt if lt != "CEMETERY" else None, exact_idx, loose_idx)
        ck = canonical_map_lot(om, lt) if lt else None
        extra_on = on_parent_idx.get(ck, []) if ck else []
        all_recs = list(recs)
        have_accts = {r["account"] for r in all_recs}
        for er in extra_on:
            if er["account"] not in have_accts:
                all_recs.append(er)
                have_accts.add(er["account"])

        if lt and lt != "CEMETERY":
            pid = _format_parcelid(om, lt, 0)
            if pid in used_pids:
                un_idx += 1
                pid = f"{pid}-D{un_idx}"
        else:
            un_idx += 1
            pid = f"{int(om):03d}-CEM{un_idx:02d}" if lt == "CEMETERY" else _format_parcelid(om, None, un_idx)
        used_pids.add(pid)

        g_geo = G.clean_wgs84(G.to_geo(m["geom"]))
        mp_geo = G.to_multipolygon(g_geo)
        if mp_geo is None:
            continue
        calcacres = G.geodesic_area_acres(mp_geo)

        primary = all_recs[0] if all_recs else None
        secondary = all_recs[1:] if len(all_recs) > 1 else []
        if primary:
            seen_primary_accts.add(primary["account"])
        match_counts[match_kind] += 1
        m["tax_roll_match"] = match_kind

        taxacres = primary.get("taxacres") if primary else None
        area_ratio = round(calcacres / taxacres, 3) if (taxacres and taxacres > 0) else None

        props = {
            "parcelid": pid,
            "map": om,
            "lot": lt,
            "source_sheet": m["sheet"],
            "source_sheets": m["sheets"],
            "taxacres": taxacres,
            "calcacres": round(calcacres, 4),
            "area_ratio": area_ratio,
            "tax_roll_match": match_kind,
            "tax_account": primary["account"] if primary else None,
            "map_lot_raw": primary.get("map_lot_raw") if primary else None,
            "owner": primary.get("owner") if primary else None,
            "owner_list": primary.get("owner_list") if primary else None,
            "owner_street": primary.get("owner_street") if primary else None,
            "owner_city": primary.get("owner_city") if primary else None,
            "owner_state": primary.get("owner_state") if primary else None,
            "owner_zip": primary.get("owner_zip") if primary else None,
            "mailing_addr": primary.get("mailing_addr") if primary else None,
            "situs_addr": primary.get("situs_addr") if primary else None,
            "land_value": primary.get("land_value") if primary else None,
            "building_value": primary.get("building_value") if primary else None,
            "exempt_value": primary.get("exempt_value") if primary else None,
            "total_value": primary.get("total_value") if primary else None,
            "tax_amount": primary.get("tax_amount") if primary else None,
            "exemptions": primary.get("exemptions") if primary else None,
            "deed_ref": primary.get("deed_ref") if primary else None,
            "book": primary.get("book") if primary else None,
            "page": primary.get("page") if primary else None,
            "sale_date": primary.get("sale_date") if primary else None,
            "secondary_accounts": [
                {
                    "account": r["account"], "owner": r["owner"], "unit": r.get("_unit"),
                    "total_value": r["total_value"], "building_value": r["building_value"],
                    "map_lot_raw": r.get("map_lot_raw"),
                }
                for r in secondary
            ] if secondary else None,
            "raw_label": m["raw_label"],
            "confidence": m["confidence"],
            "notes": m["notes"],
            "source_url": C.SHEETS[m["sheet"]]["url"],
            "tax_roll_url": C.COMMITMENT_URL,
        }
        features.append({"type": "Feature", "properties": props, "geometry": mapping(mp_geo)})

    G.write_geojsonl(features, C.PARCELS_GEOJSONL, ndigits=7)
    _render_final_png(merged, cousub_utm, os.path.join(C.QA_DIR, "final_parcels.png"))

    total_ac = sum(f["properties"]["calcacres"] for f in features)
    cousub_ac = G.geodesic_area_acres(cousub_geo)
    linked = sum(1 for f in features if f["properties"]["tax_roll_match"] != "unmatched")
    print(f"Wrote {len(features)} final merged parcels -> {C.PARCELS_GEOJSONL}")
    print(f"  Linked to 2026 commitment book: {linked}/{len(features)} ({dict(match_counts)})")
    print(f"  Distinct primary accounts linked: {len(seen_primary_accts)} / {roll['record_count']}")
    print(f"  Total geodesic parcel area: {total_ac:,.1f} ac vs cousub {cousub_ac:,.1f} ac ({100*total_ac/cousub_ac:.1f}%)")


if __name__ == "__main__":
    run()
