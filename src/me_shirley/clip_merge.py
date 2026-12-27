"""Stage 5: build zero-overlap, clipped, tax-roll-linked Shirley, ME parcel layer.

Priority order (highest wins where sheets overlap):
  1. Village detail sheets (Maps 10-11, 1"=100')
  2. Rural/corridor inset sheets (Maps 5-9, 1"=500')
  3. Town-quadrant base sheets (Maps 1-4, 1"=1000')

Guarantees:
  * Zero pairwise overlaps (> 1 m^2) via progressive coverage subtraction
  * Interior-hole sliver removal (< 50 m^2)
  * Multi-part dissolve per unique (map, lot)
  * Multi-lot & -ON leased-building secondary_accounts JSONB rollup
  * Clipped to TIGER Shirley boundary (2302168140) with 10 m jitter buffer

Outputs:
  * output/shirley/parcels.geojsonl
  * output/shirley/sheets/map_<s>.geojsonl
  * output/shirley/reconciliation_2025.json
"""
from __future__ import annotations
import json
import os
import re
from collections import defaultdict
import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import Polygon, MultiPolygon, mapping, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G

OVERRIDES_PATH = os.path.join(C.PKG_DIR, "label_overrides.json")
HOLE_SLIVER_M2 = 50.0
MIN_FINAL_PARCEL_M2 = 80.0   # ~0.02 ac (allows small village lots on Maps 10-11)
MIN_PART_M2 = 20.0


def transform_pts(xy_px: np.ndarray, cx_px: float, cy_px: float, scale_m: float,
                  theta_deg: float, e0: float, n0: float):
    th = np.radians(theta_deg)
    ct, st = np.cos(th), np.sin(th)
    xr = (xy_px[:, 0] - cx_px) * scale_m
    yr = (cy_px - xy_px[:, 1]) * scale_m
    e = ct * xr - st * yr + e0
    n = st * xr + ct * yr + n0
    return e, n


def _drop_tiny_holes(geom, min_hole_m2: float = HOLE_SLIVER_M2):
    if geom is None or geom.is_empty:
        return geom
    polys = list(geom.geoms) if isinstance(geom, MultiPolygon) else ([geom] if isinstance(geom, Polygon) else [])
    cleaned = []
    for p in polys:
        if p.area < MIN_PART_M2:
            continue
        holes = [h for h in p.interiors if Polygon(h).area >= min_hole_m2]
        cleaned.append(Polygon(p.exterior, holes))
    if not cleaned:
        return None
    out = cleaned[0] if len(cleaned) == 1 else MultiPolygon(cleaned)
    return out if out.is_valid else shapely.make_valid(out)


def _norm_lot(raw: str | None) -> str | None:
    if not raw:
        return None
    s = str(raw).strip().upper()
    s = re.sub(r"^P\s*/\s*O\s*", "", s)
    s = re.sub(r"\s+", "", s)
    parts = []
    for seg in s.split("-"):
        m = re.fullmatch(r"0*(\d+)([A-Z]*)", seg)
        parts.append(f"{int(m.group(1))}{m.group(2)}" if m else seg)
    out = "-".join(p for p in parts if p)
    return out or None


def _load_overrides():
    if os.path.exists(OVERRIDES_PATH):
        return json.load(open(OVERRIDES_PATH))
    return {"drop": {}, "relabel": {}, "add_polys": {}}


def _index_tax_roll(roll: dict):
    by_exact: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_base: dict[tuple[str, str], list[dict]] = defaultdict(list)
    unmapped: list[dict] = []

    for a in roll["accounts"]:
        m = a.get("map")
        if not m or not str(m).isdigit():
            unmapped.append(a)
            continue
        lot = _norm_lot(a.get("lot"))
        if lot:
            by_exact[(m, lot)].append(a)
        for xl in a.get("extra_lots", []):
            xln = _norm_lot(xl)
            if xln:
                by_exact[(m, xln)].append(a)
        lb = _norm_lot(a.get("lot_base"))
        if lb:
            by_base[(m, lb)].append(a)
    return by_exact, by_base, unmapped


def _is_sub_on(a: dict) -> bool:
    ml = (a.get("map_lot_raw") or "").upper()
    return "-ON" in ml or ml.endswith("ON")


def _pick_primary_and_secondary(accts: list[dict]):
    seen = {int(a["account"]): a for a in accts}
    uniq = list(seen.values())
    uniq.sort(key=lambda a: (
        1 if _is_sub_on(a) else 0,
        0 if (a.get("acres") or 0) > 0 else 1,
        -(a.get("land_value") or 0),
        -(a.get("total_value") or 0),
        int(a["account"]),
    ))
    return uniq[0], uniq[1:]


def _transform_poly(p: dict, tr: dict):
    ext_xy = np.asarray(p["rings"][0], dtype=np.float64)
    ee, en = transform_pts(ext_xy, tr["cx_px"], tr["cy_px"], tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
    ext = list(zip(ee.tolist(), en.tolist()))
    holes = []
    for hr in p["rings"][1:]:
        hxy = np.asarray(hr, dtype=np.float64)
        he, hn = transform_pts(hxy, tr["cx_px"], tr["cy_px"], tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
        holes.append(list(zip(he.tolist(), hn.tolist())))
    try:
        g = Polygon(ext, holes)
        if not g.is_valid:
            g = shapely.make_valid(g)
        return G.to_multipolygon(g)
    except Exception:
        return None


def _subtract_from_union(g, claimed_geoms: list):
    if not claimed_geoms:
        return g
    tree = STRtree(claimed_geoms)
    idxs = tree.query(g, predicate="intersects")
    if len(idxs) == 0:
        return g
    sub = unary_union([claimed_geoms[i] for i in idxs])
    return g.difference(sub)


def build():
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    roll = json.load(open(C.TAX_ROLL_JSON))
    overrides = _load_overrides()
    drop_map = overrides.get("drop", {})
    relabel_map = overrides.get("relabel", {})
    add_polys_map = overrides.get("add_polys", {})
    by_exact, by_base, unmapped = _index_tax_roll(roll)

    cousub_utm = G.load_cousub_utm()
    town_clip = cousub_utm.buffer(10.0)

    ordered_sheets = C.VILLAGE_SHEETS + C.INSET_SHEETS + C.BASE_SHEETS
    tier = {s: 0 for s in C.VILLAGE_SHEETS}
    tier.update({s: 1 for s in C.INSET_SHEETS})
    tier.update({s: 2 for s in C.BASE_SHEETS})

    candidates = []
    for s in ordered_sheets:
        if s not in georef:
            continue
        tr = georef[s]
        ppath = os.path.join(C.WORK_DIR, f"map_{s}.polys.json")
        if not os.path.exists(ppath):
            continue
        pdata = json.load(open(ppath))
        lpath = os.path.join(C.WORK_DIR, f"map_{s}.labels.json")
        labels = json.load(open(lpath)) if os.path.exists(lpath) else {}
        drop_ids = set(str(x) for x in drop_map.get(s, []))
        relabel_s = {str(k): v for k, v in relabel_map.get(s, {}).items()}

        for p in pdata["parcels"]:
            pid_s = str(p["id"])
            if pid_s in drop_ids:
                continue
            lr = labels.get(pid_s, {})
            lot_raw = lr.get("lot")
            is_po = bool(lr.get("is_po", False))
            verified = False
            map_override = None
            if pid_s in relabel_s:
                ov = relabel_s[pid_s]
                if isinstance(ov, dict):
                    lot_raw = ov.get("lot", lot_raw)
                    is_po = bool(ov.get("is_po", False))
                    map_override = ov.get("map")
                else:
                    lot_raw = ov
                    is_po = False
                verified = True

            tgt_map = str(map_override or s)
            if lot_raw and re.match(r"^P/?O\s*(\d+)-(.+)$", str(lot_raw).strip(), re.I):
                mo = re.match(r"^P/?O\s*(\d+)-(.+)$", str(lot_raw).strip(), re.I)
                tgt_map = str(int(mo.group(1)))
                lot_norm = _norm_lot(mo.group(2))
                is_po = True
            else:
                lot_norm = _norm_lot(lot_raw)

            g = _transform_poly(p, tr)
            if g is None or g.is_empty:
                continue
            g = g.intersection(town_clip)
            g = _drop_tiny_holes(g)
            g = G.to_multipolygon(g)
            if g is None or g.area < MIN_FINAL_PARCEL_M2:
                continue

            candidates.append({
                "src_sheet": s,
                "src_id": int(p["id"]),
                "map": tgt_map,
                "lot": lot_norm,
                "label_raw": lr.get("raw", ""),
                "map_acres": lr.get("acres"),
                "label_verified": verified,
                "is_po": is_po,
                "geom_utm": g,
            })

        # Optional manually traced UTM or pixel polygons (for faint/unclosed big tracts on Maps 1-4)
        for ap in add_polys_map.get(s, []):
            if "rings_px" in ap:
                g = _transform_poly({"rings": ap["rings_px"]}, tr)
            else:
                g = G.to_multipolygon(shape(ap["geometry"]))
            if g is None or g.is_empty:
                continue
            g = g.intersection(town_clip)
            g = _drop_tiny_holes(g)
            g = G.to_multipolygon(g)
            if g is None or g.area < MIN_FINAL_PARCEL_M2:
                continue
            candidates.append({
                "src_sheet": s,
                "src_id": int(ap.get("id", 9000)),
                "map": str(ap.get("map", s)),
                "lot": _norm_lot(ap.get("lot")),
                "label_raw": ap.get("label_raw", "manual"),
                "map_acres": ap.get("map_acres"),
                "label_verified": True,
                "is_po": bool(ap.get("is_po", False)),
                "geom_utm": g,
            })

    # Progressive zero-overlap placement (village -> inset -> base)
    candidates.sort(key=lambda c: (tier.get(c["src_sheet"], 1), 0 if c["lot"] else 1, c["geom_utm"].area))

    placed = []
    claimed_utm = []
    for c in candidates:
        g = _subtract_from_union(c["geom_utm"], claimed_utm)
        g = _drop_tiny_holes(g)
        g = G.to_multipolygon(g)
        if g is None or g.area < MIN_FINAL_PARCEL_M2:
            continue
        c = dict(c)
        c["geom_utm"] = g
        placed.append(c)
        claimed_utm.append(g)

    # Dissolve parts sharing same (map, lot) (including P/O continuations across sheets!)
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    unlabeled: list[dict] = []
    for c in placed:
        if c["lot"]:
            grouped[(c["map"], c["lot"])].append(c)
        else:
            unlabeled.append(c)

    merged_records = []
    for (m, lot), items in sorted(grouped.items(), key=lambda kv: (int(kv[0][0]) if kv[0][0].isdigit() else 999, kv[0][1])):
        items.sort(key=lambda c: (tier.get(c["src_sheet"], 1), -c["geom_utm"].area))
        u = unary_union([it["geom_utm"] for it in items])
        u = _drop_tiny_holes(u)
        u = G.to_multipolygon(u)
        if u is None or u.area < MIN_FINAL_PARCEL_M2:
            continue
        primary_it = items[0]
        merged_records.append({
            "map": m,
            "lot": lot,
            "parcelid": f"{m}-{lot}",
            "src_sheet": primary_it["src_sheet"],
            "label_raw": " | ".join(dict.fromkeys(it["label_raw"] for it in items if it["label_raw"])),
            "map_acres": next((it["map_acres"] for it in items if it["map_acres"] is not None), None),
            "label_verified": any(it["label_verified"] for it in items),
            "geom_utm": u,
        })

    for idx, it in enumerate(unlabeled, 1):
        merged_records.append({
            "map": it["src_sheet"],
            "lot": None,
            "parcelid": f"{it['src_sheet']}-U{it['src_id']}",
            "src_sheet": it["src_sheet"],
            "label_raw": it["label_raw"],
            "map_acres": it["map_acres"],
            "label_verified": it["label_verified"],
            "geom_utm": it["geom_utm"],
        })

    # Convert to WGS84, snap, and enforce STRICT post-snap zero overlap
    merged_records.sort(key=lambda r: (tier.get(r["src_sheet"], 1), 0 if r["lot"] else 1, r["geom_utm"].area))
    cousub_geo = G.load_cousub_geo().buffer(0)
    final_records = []
    claimed_geo = []
    for r in merged_records:
        gg = G.clean_wgs84(G.to_geo(r["geom_utm"]))
        if claimed_geo:
            tree = STRtree(claimed_geo)
            idxs = tree.query(gg, predicate="intersects")
            if len(idxs):
                sub = unary_union([claimed_geo[i] for i in idxs])
                gg = G.clean_wgs84(gg.difference(sub))
        gg = G.to_multipolygon(gg)
        if gg is None or gg.is_empty:
            continue
        # Drop tiny post-snap holes in WGS84 via UTM check
        gu = _drop_tiny_holes(G.to_utm(gg))
        if gu is None or gu.area < MIN_FINAL_PARCEL_M2:
            continue
        gg = G.to_multipolygon(G.clean_wgs84(G.to_geo(gu)))
        if gg is None or gg.is_empty:
            continue
        r = dict(r)
        r["geom_geo"] = gg
        r["calcacres"] = round(G.geodesic_area_acres(gg), 3)
        final_records.append(r)
        claimed_geo.append(gg)

    # Link to 2025 Commitment Book (pass 1: exact; pass 2: base lot for unlinked sub-lot accounts)
    linked_accounts = set()
    used_exact_keys = set()
    features = []
    by_sheet = defaultdict(list)

    for r in final_records:
        m, lot = r["map"], r["lot"]
        match_kind = "unmatched"
        primary = None
        secondary = []
        if lot:
            key = (m, lot)
            if key in by_exact:
                primary, secondary = _pick_primary_and_secondary(by_exact[key])
                match_kind = "exact"
                used_exact_keys.add(key)
            else:
                lb = lot.split("-")[0]
                if (m, lb) in by_base:
                    # Only match by base if that base isn't claimed by an exact lot polygon
                    cands = [a for a in by_base[(m, lb)] if (m, _norm_lot(a.get("lot"))) not in {(x["map"], x["lot"]) for x in final_records if x["lot"]}]
                    if cands:
                        primary, secondary = _pick_primary_and_secondary(cands)
                        match_kind = "base_lot"

        if primary:
            linked_accounts.add(int(primary["account"]))
            for sa in secondary:
                linked_accounts.add(int(sa["account"]))

        tax_ac = primary["acres"] if primary else None
        area_ratio = round(r["calcacres"] / tax_ac, 3) if (tax_ac and tax_ac > 0) else None
        sec_json = [
            {
                "account": int(sa["account"]),
                "map_lot_raw": sa.get("map_lot_raw"),
                "owner": sa.get("owner"),
                "acres": sa.get("acres"),
                "total_value": sa.get("total_value"),
                "tax_amount": sa.get("tax_amount"),
            }
            for sa in secondary
        ] if secondary else None

        src_url = C.MAP_PDF_URLS.get(r["src_sheet"], C.MAPS_PDF_URL)
        ft = {
            "type": "Feature",
            "properties": {
                "parcelid": r["parcelid"],
                "map": m,
                "lot": lot,
                "taxacres": tax_ac,
                "map_acres": r["map_acres"],
                "calcacres": r["calcacres"],
                "area_ratio": area_ratio,
                "tax_roll_match": match_kind,
                "tax_account": int(primary["account"]) if primary else None,
                "map_lot_raw": primary.get("map_lot_raw") if primary else None,
                "is_multi_lot": bool(primary and primary.get("extra_lots")),
                "owner": primary.get("owner") if primary else None,
                "mailing_addr": primary.get("mailing_addr") if primary else None,
                "situs_addr": primary.get("situs_addr") if primary else None,
                "land_value": primary.get("land_value") if primary else None,
                "building_value": primary.get("building_value") if primary else None,
                "exempt_value": primary.get("exempt_value") if primary else None,
                "total_value": primary.get("total_value") if primary else None,
                "tax_amount": primary.get("tax_amount") if primary else None,
                "exemptions": primary.get("exemptions") if primary else None,
                "deed_ref": primary.get("deed_ref") if primary else None,
                "secondary_accounts": sec_json,
                "label_raw": r["label_raw"] or None,
                "label_verified": r["label_verified"],
                "source_page": int(C.SHEETS[r["src_sheet"]]["page"]),
                "source_url": src_url,
                "tax_roll_url": C.COMMITMENT_URL,
            },
            "geometry": mapping(r["geom_geo"]),
        }
        features.append(ft)
        by_sheet[r["src_sheet"]].append(ft)

    G.write_geojsonl(features, C.PARCELS_GEOJSONL)
    for s, fts in by_sheet.items():
        G.write_geojsonl(fts, os.path.join(C.BY_SHEET_DIR, f"map_{s}.geojsonl"))

    unlinked = [a for a in roll["accounts"] if int(a["account"]) not in linked_accounts]
    tot_val = sum(a["total_value"] for a in roll["accounts"])
    linked_val = sum(a["total_value"] for a in roll["accounts"] if int(a["account"]) in linked_accounts)
    recon = {
        "total_features": len(features),
        "labeled_features": sum(1 for f in features if f["properties"]["lot"]),
        "linked_features": sum(1 for f in features if f["properties"]["tax_account"] is not None),
        "exact_features": sum(1 for f in features if f["properties"]["tax_roll_match"] == "exact"),
        "roll_total_accounts": roll["account_count"],
        "roll_linked_accounts": len(linked_accounts),
        "roll_linked_pct": round(100.0 * len(linked_accounts) / max(1, roll["account_count"]), 2),
        "roll_total_value": tot_val,
        "roll_linked_value": linked_val,
        "roll_linked_value_pct": round(100.0 * linked_val / max(1, tot_val), 2),
        "unlinked_count": len(unlinked),
        "unlinked_accounts": [
            {
                "account": a["account"],
                "map_lot_raw": a["map_lot_raw"],
                "map": a["map"],
                "lot": a["lot"],
                "acres": a["acres"],
                "owner": a["owner"],
                "total_value": a["total_value"],
            }
            for a in sorted(unlinked, key=lambda x: -(x["total_value"] or 0))
        ],
    }
    with open(os.path.join(C.OUTPUT_DIR, "reconciliation_2025.json"), "w") as f:
        json.dump(recon, f, indent=2)
    print(
        f"Built {len(features)} parcels ({recon['labeled_features']} labeled, "
        f"{recon['linked_features']} linked [{recon['exact_features']} exact]); "
        f"roll accounts {recon['roll_linked_accounts']}/{recon['roll_total_accounts']} ({recon['roll_linked_pct']}%), "
        f"value {recon['roll_linked_value_pct']}%"
    )


if __name__ == "__main__":
    build()
