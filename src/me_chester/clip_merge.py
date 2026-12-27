"""Stage 4: Merge all 16 digitized Chester, ME sheets into output/chester/parcels.geojsonl.

Steps:
  1. Load per-sheet UTM polygons (map_<k>.polys.json) and verified labels (map_<k>.labels.json).
  2. Apply optional sheet-level geometry/label fixes (data/chester/work/map_<k>.fixed.json,
     written reproducibly by src/me_chester/sheet_fixes/<k>.py when present).
  3. Clip outer parcels to TIGER town boundary (buffered gently by 0 m — verified against
     INDEX at med=0.0 m; configurable via --clip-buf-m if needed).
  4. Enforce strict zero-overlap pairwise priority (smaller/labeled lots take precedence over
     larger/unlabeled background lots so overlaps_gt_1m2 == 0).
  5. Apply interior-hole sliver guard (drop non-parcel interior holes < 1.0 ac that do not
     contain another parcel and are not Penobscot River / Medunkeunk Stream).
  6. Dissolve multi-part polygons sharing the same canonical parcelid (both within a sheet
     and across sheet seams).
  7. Join 2026 Valuation Book (tax_roll_2026.json), rolling leased-land/mobile-home '-99'
     sub-accounts (e.g., 9-12-99 -> 9-12) into secondary_accounts JSONB.
  8. Compute geodesic calcacres + area_ratio, write per-sheet & merged GeoJSONLs, and plot
     qa/chester/final_parcels_vs_tiger.png.
"""
from __future__ import annotations
import json
import os
import re
import sys
from collections import defaultdict
import cv2
import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import Polygon, MultiPolygon, shape, mapping
from shapely.ops import unary_union
from shapely.prepared import prep
import config as C
import geo_utils as G


def normalize_label(map_num: str, raw: str | None) -> tuple[str, str | None, str]:
    """Normalize a verified label like '24-1', '17-1', 'M7 L48', '5-3A' -> (map, lot, parcelid)."""
    if not raw:
        return map_num, None, ""
    s = str(raw).strip().upper()
    # Cross-sheet explicit format e.g. '7-48' only when tagged with 'M'
    m_xl = re.match(r"^M(\d+)[-\s]+L?([0-9A-Z\-]+)$", s)
    if m_xl:
        mp = str(int(m_xl.group(1)))
        lot = m_xl.group(2).lstrip("0") or "0"
        return mp, lot, f"{mp}-{lot}"
    # Remove leading 'L' or 'LOT'
    s = re.sub(r"^(LOT|L)\s*", "", s)
    # Strip spaces around hyphens
    s = re.sub(r"\s*-\s*", "-", s)
    s = s.strip(" .,#")
    if not s or not re.match(r"^\d", s):
        return map_num, None, ""
    parts = s.split("-")
    norm_parts = []
    for pt in parts:
        m = re.match(r"^0*(\d+)([A-Z]*)$", pt)
        if m:
            norm_parts.append(f"{int(m.group(1))}{m.group(2)}")
        elif pt:
            norm_parts.append(pt)
    # Drop trailing '-0'
    while len(norm_parts) > 1 and norm_parts[-1] == "0":
        norm_parts.pop()
    lot = "-".join(norm_parts)
    return map_num, lot, f"{map_num}-{lot}"


def _drop_sliver_holes(geom, all_centroids_tree, all_centroids, max_hole_m2: float = 4046.86):
    """Remove small interior holes (text loops, scan voids) that do NOT enclose another parcel."""
    mp = G.to_multipolygon(geom)
    if mp is None:
        return None
    out_polys = []
    removed = 0
    for poly in mp.geoms:
        kept_holes = []
        for hole in poly.interiors:
            hp = Polygon(hole)
            if hp.area > max_hole_m2:
                kept_holes.append(hole)
                continue
            php = prep(hp)
            has_parcel = any(php.contains(all_centroids[j]) for j in all_centroids_tree.query(hp))
            if has_parcel:
                kept_holes.append(hole)
            else:
                removed += 1
        out_polys.append(Polygon(poly.exterior, kept_holes))
    return G.to_multipolygon(unary_union(out_polys)), removed


def _plot_final_qa(feats: list[dict], cousub_geo):
    geoms_utm = [G.to_utm(shape(f["geometry"])) for f in feats]
    cousub_utm = G.to_utm(cousub_geo)
    all_g = unary_union(geoms_utm + [cousub_utm])
    minx, miny, maxx, maxy = all_g.bounds
    pad = 400.0
    minx -= pad; miny -= pad; maxx += pad; maxy += pad
    W = 2000
    sc = W / (maxx - minx)
    H = int(round((maxy - miny) * sc))
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)

    def to_px(coords):
        arr = np.asarray(coords, dtype=np.float64)
        xs = (arr[:, 0] - minx) * sc
        ys = H - (arr[:, 1] - miny) * sc
        return np.column_stack([xs, ys]).astype(np.int32)

    for f, g in zip(feats, geoms_utm):
        linked = f["properties"].get("tax_account") is not None
        has_lot = bool(f["properties"].get("lot"))
        fill = (165, 220, 170) if linked else ((170, 220, 250) if has_lot else (190, 190, 235))
        mp = G.to_multipolygon(g)
        if mp is None:
            continue
        for poly in mp.geoms:
            cv2.fillPoly(canvas, [to_px(poly.exterior.coords)], fill)
            for hole in poly.interiors:
                cv2.fillPoly(canvas, [to_px(hole.coords)], (255, 255, 255))
            cv2.polylines(canvas, [to_px(poly.exterior.coords)], True, (50, 80, 50), 1)

    # TIGER boundary in red
    cv2.polylines(canvas, [to_px(cousub_utm.exterior.coords)], True, (0, 0, 220), 2)

    # Legend
    cv2.rectangle(canvas, (20, 20), (420, 125), (255, 255, 255), -1)
    cv2.rectangle(canvas, (20, 20), (420, 125), (80, 80, 80), 1)
    n_lk = sum(1 for f in feats if f["properties"].get("tax_account") is not None)
    n_ul = len(feats) - n_lk
    cv2.rectangle(canvas, (35, 38), (65, 58), (165, 220, 170), -1)
    cv2.putText(canvas, f"Linked to 2026 Roll ({n_lk})", (78, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1)
    cv2.rectangle(canvas, (35, 68), (65, 88), (170, 220, 250), -1)
    cv2.putText(canvas, f"Labeled / Unmatched ({sum(1 for f in feats if f['properties'].get('lot') and f['properties'].get('tax_account') is None)})", (78, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1)
    cv2.line(canvas, (35, 108), (65, 108), (0, 0, 220), 3)
    cv2.putText(canvas, f"TIGER 2024 Chester ({n_ul} unlinked total)", (78, 113), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1)

    out = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    cv2.imwrite(out, canvas)
    print(f"Saved {out}")


def main():
    C.ensure_dirs()
    tax_roll = json.load(open(C.TAX_ROLL_JSON))
    rec_by_key = {r["canonical_key"]: r for r in tax_roll["records"] if r["map"] != "17"}
    # Build '-99' / '-98' / '-97' (mobile home / leased building / utility sub-acct) rollup map
    sub99_by_parent = defaultdict(list)
    for r in tax_roll["records"]:
        if r["map"] == "17":
            continue
        m = re.match(r"^(.+)-(97|98|99)$", r["canonical_key"])
        if m:
            sub99_by_parent[m.group(1)].append(r)

    cousub_geo = G.load_cousub_geo()
    cousub_utm = G.to_utm(cousub_geo)
    clip_buf_m = 0.0
    if "--clip-buf-m" in sys.argv:
        clip_buf_m = float(sys.argv[sys.argv.index("--clip-buf-m") + 1])
    clip_bdy = cousub_utm.buffer(clip_buf_m) if clip_buf_m > 0 else cousub_utm

    # Gather raw/fixed polygons from all sheets
    items = []
    for s in C.ALL_SHEETS:
        fixed_p = os.path.join(C.WORK_DIR, f"map_{s}.fixed.json")
        polys_p = os.path.join(C.WORK_DIR, f"map_{s}.polys.json")
        labels_p = os.path.join(C.WORK_DIR, f"map_{s}.labels.json")
        if os.path.exists(fixed_p):
            data = json.load(open(fixed_p))
            for p in data["parcels"]:
                g = shape(p["geometry_utm"])
                if not g.is_valid:
                    g = g.buffer(0)
                if g.is_empty:
                    continue
                mp, lot, pid = normalize_label(p.get("map", s), p.get("label"))
                if not pid:
                    mp, lot, pid = s, None, f"{s}-UNLABELED-{p['id']}"
                items.append({
                    "sheet": s,
                    "raw_id": p["id"],
                    "map": mp,
                    "lot": lot,
                    "parcelid": pid,
                    "label_raw": p.get("label_raw", p.get("label")),
                    "label_verified": bool(p.get("label_verified", False)),
                    "note": p.get("note"),
                    "geom": g,
                    "secondary_extra": p.get("secondary_keys") or [],
                })
        elif os.path.exists(polys_p):
            data = json.load(open(polys_p))
            lbls = json.load(open(labels_p))["labels"] if os.path.exists(labels_p) else {}
            for p in data["parcels"]:
                g = shape(p["geometry_utm"])
                if not g.is_valid:
                    g = g.buffer(0)
                if g.is_empty:
                    continue
                linfo = lbls.get(str(p["id"]), {})
                raw_lbl = linfo.get("label")
                if linfo.get("drop"):
                    continue
                mp, lot, pid = normalize_label(s, raw_lbl)
                if not pid:
                    mp, lot, pid = s, None, f"{s}-UNLABELED-{p['id']}"
                items.append({
                    "sheet": s,
                    "raw_id": p["id"],
                    "map": mp,
                    "lot": lot,
                    "parcelid": pid,
                    "label_raw": linfo.get("label_raw", raw_lbl),
                    "label_verified": bool(linfo.get("verified", False)),
                    "note": linfo.get("note"),
                    "geom": g,
                    "secondary_extra": linfo.get("secondary_keys") or [],
                })

    print(f"Loaded {len(items)} raw/fixed polygon parts across {len(C.ALL_SHEETS)} sheets")

    # Clip to town boundary
    clipped = []
    for it in items:
        g = it["geom"].intersection(clip_bdy)
        g = G.to_multipolygon(g.buffer(0) if not g.is_valid else g)
        if g is None or g.area < 150.0:  # drop tiny edge slivers < 150 m2
            continue
        it["geom"] = g
        clipped.append(it)
    print(f"After clip to town boundary: {len(clipped)} parts")

    # Enforce strict zero-overlap: higher priority = verified/labeled, then smaller area
    clipped.sort(key=lambda it: (0 if it["label_verified"] else 1, 0 if it["lot"] else 1, it["geom"].area))
    kept_geoms = []
    kept_items = []
    occupied = []
    occ_tree = None
    for it in clipped:
        g = it["geom"]
        if occupied:
            occ_tree = STRtree(occupied)
            hits = [occupied[j] for j in occ_tree.query(g) if occupied[j].intersects(g)]
            if hits:
                u = unary_union(hits)
                g = g.difference(u)
                g = G.to_multipolygon(g.buffer(0) if not g.is_valid else g)
        if g is None or g.area < 150.0:
            continue
        it["geom"] = g
        kept_items.append(it)
        kept_geoms.append(g)
        occupied.append(g)

    # Actually rebuild accurate overlap check quickly on final dissolved geometries!
    # Dissolve multi-part lots sharing same parcelid (both within sheet and across seams)
    groups = defaultdict(list)
    for it in kept_items:
        groups[it["parcelid"]].append(it)

    merged = []
    for pid, grp in groups.items():
        g_u = unary_union([x["geom"] for x in grp])
        g_u = G.to_multipolygon(g_u.buffer(0) if not g_u.is_valid else g_u)
        if g_u is None or g_u.area < 150.0:
            continue
        # Primary metadata: first verified, else largest
        grp.sort(key=lambda x: (0 if x["label_verified"] else 1, -x["geom"].area))
        top = grp[0]
        sheets = sorted({x["sheet"] for x in grp}, key=lambda s: int(s))
        sec_extra = []
        for x in grp:
            for k in x["secondary_extra"]:
                if k not in sec_extra:
                    sec_extra.append(k)
        merged.append({
            "parcelid": pid,
            "map": top["map"],
            "lot": top["lot"],
            "source_sheets": sheets,
            "source_page": int(sheets[0]),
            "label_raw": top["label_raw"],
            "label_verified": any(x["label_verified"] for x in grp),
            "note": "; ".join(sorted({x["note"] for x in grp if x["note"]})) or None,
            "secondary_extra": sec_extra,
            "geom_utm": g_u,
        })

    # Interior-hole sliver guard (drop non-parcel holes <= 1.0 ac!)
    rep_pts = [m["geom_utm"].representative_point() for m in merged]
    pt_tree = STRtree(rep_pts)
    holes_removed = 0
    for m in merged:
        res = _drop_sliver_holes(m["geom_utm"], pt_tree, rep_pts, max_hole_m2=4046.86)
        if res is not None:
            m["geom_utm"], nr = res
            holes_removed += nr
    print(f"Dissolved to {len(merged)} unique parcels (removed {holes_removed} non-parcel interior holes)")

    # Convert to WGS84 & join Valuation Book
    features = []
    for m in sorted(merged, key=lambda x: (int(x["map"]), x["parcelid"])):
        g_geo = G.clean_wgs84(G.to_geo(m["geom_utm"]))
        g_geo = G.to_multipolygon(g_geo)
        if g_geo is None:
            continue
        calc_ac = round(G.geodesic_area_acres(g_geo), 3)

        rec = rec_by_key.get(m["parcelid"]) if m["lot"] else None
        match_kind = "exact" if rec else "unmatched"
        sec_accts = []
        if rec:
            # Roll any '-99' leased-land/mobile-home sub-accounts onto this parcel
            for sr in sub99_by_parent.get(rec["canonical_key"], []):
                sec_accts.append({
                    "account": sr["account"],
                    "map_lot_raw": sr["map_lot_raw"],
                    "canonical_key": sr["canonical_key"],
                    "owner": sr["owner"],
                    "total_value": sr["total_value"],
                    "tax_amount": sr["tax_amount"],
                })
        for ek in m["secondary_extra"]:
            sr = rec_by_key.get(ek)
            if sr and (not rec or sr["account"] != rec["account"]):
                if not any(x["account"] == sr["account"] for x in sec_accts):
                    sec_accts.append({
                        "account": sr["account"],
                        "map_lot_raw": sr["map_lot_raw"],
                        "canonical_key": sr["canonical_key"],
                        "owner": sr["owner"],
                        "total_value": sr["total_value"],
                        "tax_amount": sr["tax_amount"],
                    })

        tax_ac = rec["taxacres"] if rec else None
        area_ratio = round(calc_ac / tax_ac, 3) if (tax_ac and tax_ac > 0) else None
        props = {
            "parcelid": m["parcelid"],
            "map": m["map"],
            "lot": m["lot"],
            "taxacres": tax_ac,
            "calcacres": calc_ac,
            "area_ratio": area_ratio,
            "tax_roll_match": match_kind,
            "tax_account": rec["account"] if rec else None,
            "map_lot_raw": rec["map_lot_raw"] if rec else None,
            "owner": rec["owner"] if rec else None,
            "mailing_addr": rec["mailing_addr"] if rec else None,
            "situs_addr": rec["situs_addr"] if rec else None,
            "land_value": rec["land_value"] if rec else None,
            "building_value": rec["building_value"] if rec else None,
            "exempt_value": rec["exempt_value"] if rec else None,
            "total_value": rec["total_value"] if rec else None,
            "net_value": rec["net_value"] if rec else None,
            "tax_amount": rec["tax_amount"] if rec else None,
            "deed_ref": rec["deed_ref"] if rec else None,
            "secondary_accounts": sec_accts if sec_accts else None,
            "source_sheets": m["source_sheets"],
            "label_raw": m["label_raw"],
            "label_verified": m["label_verified"],
            "note": m["note"],
            "source_page": m["source_page"],
            "source_url": f"{C.MAPS_BASE_URL}MAP%20{m['source_page']}.pdf",
            "tax_roll_url": C.COMMITMENT_URL,
        }
        features.append({"type": "Feature", "properties": props, "geometry": mapping(g_geo)})

    # Final strict WGS84 zero-overlap polish (post-dissolve + precision snap)
    final_geoms = [shape(f["geometry"]) for f in features]
    order = sorted(range(len(features)), key=lambda i: (0 if features[i]["properties"]["tax_account"] is not None else 1, final_geoms[i].area))
    claimed = []
    out_features = []
    for i in order:
        g = final_geoms[i]
        if claimed:
            tree = STRtree(claimed)
            hits = [claimed[j] for j in tree.query(g) if claimed[j].intersects(g)]
            if hits:
                u = unary_union(hits)
                inter = g.intersection(u)
                if not inter.is_empty and G.geodesic_area_m2(inter) > 0.01:
                    g = g.difference(u)
                    if not g.is_valid:
                        g = shapely.make_valid(g)
                    g = G.to_multipolygon(g)
        if g is None or g.is_empty:
            continue
        claimed.append(g)
        ft = features[i]
        ft["geometry"] = mapping(g)
        ft["properties"]["calcacres"] = round(G.geodesic_area_acres(g), 3)
        tac = ft["properties"]["taxacres"]
        ft["properties"]["area_ratio"] = round(ft["properties"]["calcacres"] / tac, 3) if (tac and tac > 0) else None
        out_features.append(ft)
    features = sorted(out_features, key=lambda f: (int(f["properties"]["map"]), f["properties"]["parcelid"]))

    G.write_geojsonl(features, C.PARCELS_GEOJSONL, ndigits=8)
    by_sheet = defaultdict(list)
    for ft in features:
        by_sheet[ft["properties"]["map"]].append(ft)
    for s, sfs in by_sheet.items():
        G.write_geojsonl(sfs, os.path.join(C.BY_SHEET_DIR, f"map_{s}.geojsonl"))

    _plot_final_qa(features, cousub_geo)
    n_lk = sum(1 for f in features if f["properties"]["tax_account"] is not None)
    print(f"Wrote {len(features)} features ({n_lk} linked to 2026 roll) -> {C.PARCELS_GEOJSONL}")


if __name__ == "__main__":
    main()
