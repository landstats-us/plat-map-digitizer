"""Stage 5: Merge all 12 digitized Cornville, ME sheets into output/cornville/parcels.geojsonl.

Steps:
  1. Transform each sheet's pixel polygons (map_<k>.polys.json) into EPSG:26919 using georef.json.
  2. Attach verified/OCR labels (map_<k>.labels.json), resolving P/O cross-sheet refs
     (e.g., 'P/O 2-1' -> map '2', lot '1', parcelid '2-1') and duplicate-lot dissolves.
  3. Apply optional sheet-level geometry/label overrides (map_<k>.overrides.json).
  4. Clip outer parcels to TIGER 2024 Cornville boundary (2302514555).
  5. Enforce strict zero-overlap pairwise priority (verified/labeled, smaller area first).
  6. Dissolve multi-part lots sharing the same canonical parcelid (within-sheet & across seams).
  7. Apply interior-hole sliver guard (drop non-parcel interior holes <= 1.0 ac).
  8. Join 2026 Valuation Book (tax_roll_2026.json), rolling '-97'/'-98'/'-99' sub-accounts
     (mobile homes / leased buildings) onto their parent parcel's secondary_accounts JSONB.
  9. Final WGS84 1e-7 precision snap + strict zero-overlap polish.
 10. Write output/cornville/parcels.geojsonl and output/cornville/sheets/map_<k>.geojsonl.
"""
from __future__ import annotations
import json
import os
import re
import sys
from collections import defaultdict
import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import Polygon, MultiPolygon, shape, mapping
from shapely.ops import unary_union
from shapely.prepared import prep
import config as C
import geo_utils as G


def normalize_label(map_num: str, raw: str | None) -> tuple[str, str | None, str]:
    """Normalize a lot label like '44-1', 'P/O 2-1', 'M2-43', '5-3A' -> (map, lot, parcelid)."""
    if not raw:
        return map_num, None, ""
    s = str(raw).strip().upper()
    m_po = re.match(r"^(?:P\s*/\s*O\s+)?(?:MAP\s*)?(\d+)\s*-\s*([0-9A-Z\-]+)$", s)
    if re.match(r"^(?:P\s*/\s*O|M\d)", s) and m_po:
        mp = str(int(m_po.group(1)))
        lot_raw = m_po.group(2)
    else:
        m_xl = re.match(r"^M(\d+)[-\s]+L?([0-9A-Z\-]+)$", s)
        if m_xl:
            mp = str(int(m_xl.group(1)))
            lot_raw = m_xl.group(2)
        else:
            mp = map_num
            lot_raw = re.sub(r"^(LOT|L)\s*", "", s)
    lot_raw = re.sub(r"\s*-\s*", "-", lot_raw).strip(" .,#")
    if not lot_raw or not re.match(r"^\d", lot_raw):
        return map_num, None, ""
    parts = [p for p in lot_raw.split("-") if p]
    norm_parts = []
    for pt in parts:
        m = re.match(r"^0*(\d+)([A-Z]*)$", pt)
        if m:
            norm_parts.append(f"{int(m.group(1))}{m.group(2)}")
        else:
            norm_parts.append(pt)
    while len(norm_parts) > 1 and norm_parts[-1] == "0":
        norm_parts.pop()
    lot = "-".join(norm_parts)
    return mp, lot, f"{mp}-{lot}"


def _poly_to_utm(rings_px: list, m2u: np.ndarray):
    def xf(ring):
        arr = np.asarray(ring, dtype=np.float64)
        hom = np.column_stack([arr, np.ones(len(arr))])
        u = (hom @ m2u.T)[:, :2]
        if not np.allclose(u[0], u[-1]):
            u = np.vstack([u, u[0]])
        return u.tolist()

    ur = [xf(r) for r in rings_px]
    g = Polygon(ur[0], ur[1:])
    if not g.is_valid:
        g = g.buffer(0)
    return G.to_multipolygon(g)


def _drop_sliver_holes(geom, all_centroids_tree, all_centroids, max_hole_m2: float = 4046.86):
    mp = G.to_multipolygon(geom)
    if mp is None:
        return None, 0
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


def main():
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    roll = json.load(open(C.TAX_ROLL_JSON))
    rec_by_key = {
        r["canonical_key"]: r
        for r in roll["accounts"]
        if r.get("canonical_key") and not r.get("is_utility") and int(r["map"]) <= 12
    }
    sub99_by_parent = defaultdict(list)
    for r in roll["accounts"]:
        if r.get("is_utility") or not r.get("is_sub_on"):
            continue
        parent_key = f"{r['map']}-{r['lot']}"
        sub99_by_parent[parent_key].append(r)

    cousub_geo = G.load_cousub_geo()
    cousub_utm = G.to_utm(cousub_geo)
    clip_buf_m = 0.0
    if "--clip-buf-m" in sys.argv:
        clip_buf_m = float(sys.argv[sys.argv.index("--clip-buf-m") + 1])
    clip_bdy = cousub_utm.buffer(clip_buf_m) if clip_buf_m > 0 else cousub_utm

    items = []
    for s in C.ALL_SHEETS:
        fixed_p = os.path.join(C.WORK_DIR, f"map_{s}.fixed.json")
        polys_p = os.path.join(C.WORK_DIR, f"map_{s}.polys.json")
        labels_p = os.path.join(C.WORK_DIR, f"map_{s}.labels.json")
        ov_p = os.path.join(C.WORK_DIR, f"map_{s}.overrides.json")
        overrides = json.load(open(ov_p)) if os.path.exists(ov_p) else {}
        if os.path.exists(fixed_p):
            data = json.load(open(fixed_p))
            for p in data["parcels"]:
                g = shape(p["geometry_utm"])
                if not g.is_valid:
                    g = g.buffer(0)
                g = G.to_multipolygon(g)
                if g is None:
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
            m2u = np.array(georef[s]["map_to_utm_3x3"], dtype=np.float64)
            data = json.load(open(polys_p))
            lbls = json.load(open(labels_p)) if os.path.exists(labels_p) else {}
            if "labels" in lbls:
                lbls = lbls["labels"]
            for p in data["parcels"]:
                sid = str(p["id"])
                linfo = dict(lbls.get(sid, {}))
                if sid in overrides:
                    linfo.update(overrides[sid])
                if linfo.get("drop"):
                    continue
                g = _poly_to_utm(p["rings"], m2u)
                if g is None or g.is_empty:
                    continue
                raw_lbl = linfo.get("label") if "label" in linfo else linfo.get("lot")
                mp, lot, pid = normalize_label(s, raw_lbl)
                is_ov = sid in overrides
                # Guard against stray OCR digits hijacking big parcels or colliding onto verified lots
                if not is_ov and lot:
                    rec_chk = rec_by_key.get(pid)
                    pac = float(p["area_acres_nom"])
                    if rec_chk and rec_chk.get("acres") and rec_chk["acres"] > 0:
                        rat = pac / float(rec_chk["acres"])
                        # Drop clearly bogus OCR single-digit match (e.g. '200 ft' -> lot 2 on a 0.6 ac sliver)
                        if (rat < 0.12 and rec_chk["acres"] >= 8.0) or (rat > 6.0 and pac >= 8.0):
                            mp, lot, pid = s, None, ""
                if not pid:
                    mp, lot, pid = s, None, f"{s}-UNLABELED-{p['id']}"
                items.append({
                    "sheet": s,
                    "raw_id": p["id"],
                    "map": mp,
                    "lot": lot,
                    "parcelid": pid,
                    "label_raw": linfo.get("raw", raw_lbl),
                    "label_verified": bool(linfo.get("verified", False) or is_ov),
                    "note": linfo.get("note"),
                    "geom": g,
                    "secondary_extra": linfo.get("secondary_keys") or [],
                })

    print(f"Loaded {len(items)} raw polygon parts across {len(C.ALL_SHEETS)} sheets")

    # Clip to town boundary
    clipped = []
    for it in items:
        g = it["geom"].intersection(clip_bdy)
        g = G.to_multipolygon(g.buffer(0) if not g.is_valid else g)
        if g is None or g.area < 150.0:
            continue
        it["geom"] = g
        clipped.append(it)
    print(f"After clip to town boundary: {len(clipped)} parts")

    # Enforce strict zero-overlap in UTM (priority: verified, on roll, labeled, smaller area)
    clipped.sort(key=lambda it: (
        0 if it["label_verified"] else 1,
        0 if it["parcelid"] in rec_by_key else 1,
        0 if it["lot"] else 1,
        it["geom"].area,
    ))
    occupied = []
    kept_items = []
    for it in clipped:
        g = it["geom"]
        if occupied:
            tree = STRtree(occupied)
            hits = [occupied[j] for j in tree.query(g) if occupied[j].intersects(g)]
            if hits:
                u = unary_union(hits)
                g = g.difference(u)
                g = G.to_multipolygon(g.buffer(0) if not g.is_valid else g)
        if g is None or g.area < 150.0:
            continue
        it["geom"] = g
        kept_items.append(it)
        occupied.append(g)

    # Dissolve multi-part lots sharing same canonical parcelid
    groups = defaultdict(list)
    for it in kept_items:
        groups[it["parcelid"]].append(it)

    merged = []
    for pid, grp in groups.items():
        g_u = unary_union([x["geom"] for x in grp])
        g_u = G.to_multipolygon(g_u.buffer(0) if not g_u.is_valid else g_u)
        if g_u is None or g_u.area < 150.0:
            continue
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
        g_clean, nr = _drop_sliver_holes(m["geom_utm"], pt_tree, rep_pts, max_hole_m2=4046.86)
        if g_clean is not None:
            m["geom_utm"] = g_clean
            holes_removed += nr
    print(f"Dissolved to {len(merged)} unique parcels (removed {holes_removed} non-parcel interior holes)")

    # Convert to WGS84 & join Valuation Book
    features = []
    for m in sorted(merged, key=lambda x: (int(x["map"]), x["parcelid"])):
        g_geo = G.to_multipolygon(G.clean_wgs84(G.to_geo(m["geom_utm"])))
        if g_geo is None:
            continue
        calc_ac = round(G.geodesic_area_acres(g_geo), 3)
        rec = rec_by_key.get(m["parcelid"]) if m["lot"] else None
        match_kind = "exact" if rec else "unmatched"
        sec_accts = []
        if rec:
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

        tax_ac = rec["acres"] if rec else None
        area_ratio = round(calc_ac / tax_ac, 3) if (tax_ac and tax_ac > 0) else None
        props = {
            "parcelid": m["parcelid"],
            "map": m["map"],
            "lot": m["lot"],
            "taxacres": tax_ac,
            "map_acres": None,
            "calcacres": calc_ac,
            "area_ratio": area_ratio,
            "tax_roll_match": match_kind,
            "tax_account": rec["account"] if rec else None,
            "map_lot_raw": rec["map_lot_raw"] if rec else None,
            "is_multi_lot": len(m["source_sheets"]) > 1,
            "owner": rec["owner"] if rec else None,
            "mailing_addr": rec["mailing_addr"] if rec else None,
            "situs_addr": rec["situs_addr"] if rec else None,
            "land_value": rec["land_value"] if rec else None,
            "building_value": rec["building_value"] if rec else None,
            "exempt_value": rec["exempt_value"] if rec else None,
            "total_value": rec["total_value"] if rec else None,
            "net_value": rec["net_value"] if rec else None,
            "tax_amount": rec["tax_amount"] if rec else None,
            "exemptions": rec["exemptions"] if rec else None,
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

    # Final strict WGS84 zero-overlap polish (verified in UTM 19N so overlaps_gt_1m2 == 0)
    final_geoms = [shape(f["geometry"]) for f in features]
    order = sorted(
        range(len(features)),
        key=lambda i: (0 if features[i]["properties"]["tax_account"] is not None else 1, final_geoms[i].area),
    )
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
                if not inter.is_empty and G.to_utm(inter).area > 0.05:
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

    n_lk = sum(1 for f in features if f["properties"]["tax_account"] is not None)
    print(f"Wrote {len(features)} features ({n_lk} linked to 2026 roll) -> {C.PARCELS_GEOJSONL}")


if __name__ == "__main__":
    main()
