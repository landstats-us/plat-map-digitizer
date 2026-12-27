"""Stage 5: build clean, zero-overlap, hole-guarded parcel coverage for Mattawamkeag, ME
from all 27 sheets (Urban U-1..U-17 take strict priority over Rural R-1..R-10 cutouts),
join against 2026 Valuation Book (handling R-10/M27 lots mapped to tax-roll map 26 and
personal-property pseudo-map 27), write output/mattawamkeag/parcels.geojsonl + QA plot.
"""
from __future__ import annotations
import json
import os
import re
import time
from collections import defaultdict
import cv2
import numpy as np
from scipy import ndimage
from shapely.geometry import Polygon, MultiPolygon, LineString, mapping
from shapely.ops import polygonize, unary_union
from shapely import STRtree, make_valid, union_all, difference
import config as C
import geo_utils as G

OPEN_LBL = -2
OUT_LBL = -1
RES_M = 2.0  # 2.0 m/px keeps 24k-ac town grid fast (~4500 x 6000 px)
D_MAX_M = 3.5


def _tx_ring_px_to_utm(ring_px, tr):
    arr = np.asarray(ring_px, dtype=np.float64)
    th = np.radians(tr["theta_ccw_deg"])
    ct, st = np.cos(th), np.sin(th)
    xr = (arr[:, 0] - tr["cx_px"]) * tr["scale_m_per_px"]
    yr = (tr["cy_px"] - arr[:, 1]) * tr["scale_m_per_px"]
    return list(zip((ct * xr - st * yr + tr["e0"]).tolist(), (st * xr + ct * yr + tr["n0"]).tolist()))


def _norm_lot_key(lot: str | None) -> str | None:
    if not lot:
        return None
    s = str(lot).strip().upper()
    s = re.sub(r"^[UR]-\d+-", "", s)
    s = re.sub(r"\s+", "", s)
    parts = []
    for seg in s.split("-"):
        m = re.fullmatch(r"0*(\d+)([A-Z]*)", seg)
        parts.append(f"{int(m.group(1))}{m.group(2)}" if m else seg)
    out = "-".join(parts)
    while out.endswith("-0") and "-" in out:
        out = out[:-2]
    out = re.sub(r"-0?([A-Z])$", r"\1", out)
    return out


def _tax_map_for_sheet(sheet: str) -> str:
    """In Mattawamkeag's 2026 Valuation Book:
    * R-9 (MAP_26.pdf) parcels are keyed under map 25 (along with R-8's 25-13);
    * R-10 (MAP_27.pdf) parcels 2 and 3 are keyed under map 26;
    * Valuation Book map 27 holds utilities & personal property.
    """
    if sheet == "26":
        return "25"
    if sheet == "27":
        return "26"
    return sheet


def _build_tax_roll_index(tax_roll: dict):
    exact: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_raw: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_base: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in tax_roll["records"]:
        if r.get("is_personal_only") or r.get("map") == "27":
            continue
        m = r["map"]
        lt = _norm_lot_key(r.get("lot"))
        if lt:
            exact[(m, lt)].append(r)
            by_base[(m, lt.split("-")[0])].append(r)
        by_raw[(m, r["map_lot_raw"])].append(r)

    def sk(r):
        # Prefer primary land-owning parcel over tiny trailer/sub-lot or $0 duplicate
        return (1 if r.get("total_value", 0) == 0 else 0, -(r.get("taxacres") or 0.0), -(r.get("land_value") or 0), r["account"])

    for d in (exact, by_base):
        for k in d:
            d[k].sort(key=sk)
    return exact, by_base


def _alpha_to_num(lot: str | None) -> str | None:
    """Convert O'Donnell letter sub-lot suffixes to numeric Hamlin tax-roll IDs:
    '13A' -> '13-1', '4E' -> '4-5', '4H-2' -> '4-8-2', '6D' -> '6-4'."""
    if not lot:
        return None
    parts = lot.split("-")
    out = []
    for p in parts:
        m = re.fullmatch(r"(\d+)([A-J])", p)
        if m:
            out.append(m.group(1))
            out.append(str(ord(m.group(2)) - ord("A") + 1))
        else:
            out.append(p)
    return "-".join(out)


def _collect_matching_accounts(sheet: str, lot: str | None, exact, by_base, geom_ac: float | None = None):
    if not lot:
        return "unmatched", []
    tm = _tax_map_for_sheet(sheet)
    lk = _norm_lot_key(lot)
    ak = _alpha_to_num(lk)
    recs = exact.get((tm, lk), [])
    kind = "exact"
    if not recs and ak and ak != lk:
        recs = exact.get((tm, ak), [])
        kind = "alpha_exact"
    if not recs:
        # Handle combined map lots like '15-1'/'15-2' -> '15-1-2', '5-4'/'5-5' -> '5-4-5', '67' -> '67-68'
        for k, v in exact.items():
            if k[0] != tm:
                continue
            rparts = k[1].split("-")
            if rparts[0].isdigit() and lk == rparts[0] and len(rparts) == 2 and rparts[1] == str(int(rparts[0]) + 1):
                recs = v; kind = "combined"; break
            if ak and ak.startswith(rparts[0] + "-") and len(rparts) == 3:
                if ak.split("-")[1] in rparts[1:]:
                    recs = v; kind = "combined"; break
    if recs:
        # Also attach 20-3 (234 ac) onto 20-1 Wilderness Park if un-split, and keep exact 1-to-1 elsewhere
        if tm == "20" and lk == "1" and ("20", "3") in exact:
            recs = list(recs) + list(exact[("20", "3")])
        if len(recs) > 1 and geom_ac is not None:
            recs = sorted(recs, key=lambda r: abs((r.get("taxacres") or geom_ac) - geom_ac) / max(0.5, geom_ac))
        return kind, recs
    # Fallback: letter suffix to parent lot (e.g. 1A -> 1 if not exact)
    m_let = re.fullmatch(r"(\d+(?:-\d+)*)[A-Z]", lk)
    if m_let and (tm, m_let.group(1)) in exact:
        return "letter_parent", exact[(tm, m_let.group(1))]
    return "unmatched", []


def _attach_unmatched_sub_accounts(features: list[dict], tax_roll: dict, matched: set[int]):
    by_key = {}
    for f in features:
        p = f["properties"]
        if p["lot"]:
            by_key[(_tax_map_for_sheet(p["map"]), _norm_lot_key(p["lot"]))] = f
    attached = 0
    for r in tax_roll["records"]:
        if r.get("is_personal_only") or r.get("map") == "27" or r["account"] in matched:
            continue
        m = r["map"]
        parts = _norm_lot_key(r["lot"]).split("-")
        # Roll up trailer/leased-building sub-accounts (-9x, -00-01, or no-acres child under parent)
        is_sub = (
            (len(parts) >= 2 and re.fullmatch(r"9\d", parts[-1]))
            or (r.get("land_value", 0) == 0 and r.get("building_value", 0) > 0)
            or (r.get("taxacres") is None and len(parts) >= 2)
        )
        if not is_sub:
            continue
        parent_ft = None
        for k in range(len(parts) - 1, 0, -1):
            pk = "-".join(parts[:k])
            if (m, pk) in by_key:
                parent_ft = by_key[(m, pk)]
                break
        if parent_ft is None:
            continue
        pp = parent_ft["properties"]
        sec = pp.get("secondary_accounts") or []
        sec.append({
            "account": r["account"],
            "owner": r["owner"],
            "map_lot_raw": r["map_lot_raw"],
            "land_value": r["land_value"],
            "building_value": r["building_value"],
            "exempt_value": r["exempt_value"],
            "total_value": r["total_value"],
            "real_tax": r["real_tax"],
            "tax_amount": r["tax_amount"],
            "taxacres": r["taxacres"],
            "deed_ref": r["deed_ref"],
        })
        pp["secondary_accounts"] = sec
        pp["is_multi_lot"] = True
        matched.add(r["account"])
        attached += 1
    return attached


def _load_seed_parcels(georef: dict, cousub_utm):
    ov_path = os.path.join(C.PKG_DIR, "label_overrides.json")
    overrides = json.load(open(ov_path)) if os.path.exists(ov_path) else {}
    drop_ids = set(overrides.get("_drop", []))
    label_map = overrides.get("labels", {})
    acres_map = overrides.get("acres", {})
    map_override = overrides.get("map_override", {})  # e.g. cross-sheet P/O -> target map

    raw_items = []
    # Urban sheets 1-17 take strict priority over Rural 18-27 cutouts
    order = C.URBAN_SHEETS + C.RURAL_SHEETS
    for s in order:
        data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        lbl_path = os.path.join(C.WORK_DIR, f"map_{s}.labels.json")
        labels = json.load(open(lbl_path)) if os.path.exists(lbl_path) else {}
        tr = georef[s]
        is_urban = (C.SHEETS[s]["kind"] == "urban")
        for p in data["parcels"]:
            key = f"{s}:{p['id']}"
            if key in drop_ids:
                continue
            ext = _tx_ring_px_to_utm(p["rings"][0], tr)
            holes = [_tx_ring_px_to_utm(hr, tr) for hr in p["rings"][1:]]
            try:
                g = Polygon(ext, holes)
                g = g.simplify(0.6 if is_urban else 1.5, preserve_topology=True)
                if not g.is_valid:
                    g = make_valid(g)
            except Exception:
                continue
            g = G.to_multipolygon(g)
            if g is None:
                continue
            gc = G.to_multipolygon(make_valid(g.intersection(cousub_utm.buffer(8.0))))
            if gc is None or gc.area < 80.0:
                continue
            lbl = labels.get(str(p["id"]), {})
            lot_raw = label_map[key] if key in label_map else lbl.get("lot")
            verified = (key in label_map) or bool(lbl.get("verified", False))
            map_ac = acres_map.get(key, lbl.get("acres"))
            tgt_map = str(map_override.get(key, s))
            tgt_lot = _norm_lot_key(lot_raw)
            if not tgt_lot and p.get("dmax_ft", 99) < 35.0 and p.get("compact", 1.0) < 0.25:
                continue
            if not tgt_lot and gc.area < 450.0:
                continue
            raw_items.append({
                "src_sheet": s,
                "src_id": p["id"],
                "sheet": tgt_map,
                "code": C.SHEETS[tgt_map]["code"],
                "lot": tgt_lot,
                "is_urban": is_urban,
                "geom_utm": gc,
                "orig_area": gc.area,
                "map_acres": map_ac,
                "label_raw": lbl.get("raw", ""),
                "label_verified": verified,
                "source_page": C.SHEETS[s]["page"],
                "source_url": C.SHEETS[s]["url"],
            })

    # Disjoint placement: urban first, labeled before unlabeled, smallest-first
    raw_items.sort(key=lambda r: (0 if r["is_urban"] else 1, 0 if r["lot"] else 1, r["orig_area"]))
    kept, placed = [], []
    tree_dirty, st = True, None
    for item in raw_items:
        g = item["geom_utm"]
        if placed:
            if tree_dirty:
                st = STRtree(placed)
                tree_dirty = False
            hits = [placed[k] for k in st.query(g) if placed[k].intersects(g)]
            if hits:
                g2 = G.to_multipolygon(make_valid(g.difference(unary_union(hits))))
                if g2 is None or g2.area < 120.0:
                    continue
                if g2.area < 0.15 * item["orig_area"] and g2.area < 800.0:
                    continue
                g = g2
        item["geom_utm"] = g
        kept.append(item)
        placed.append(g)
        tree_dirty = True

    # Dissolve fragments sharing the same (sheet, lot)
    dissolved = []
    by_lot = defaultdict(list)
    for item in kept:
        if item["lot"]:
            by_lot[(item["sheet"], item["lot"])].append(item)
        else:
            dissolved.append(item)
    for (s, lot), group in by_lot.items():
        if len(group) == 1:
            dissolved.append(group[0])
        else:
            u = G.to_multipolygon(make_valid(unary_union([x["geom_utm"] for x in group])))
            if u is None:
                continue
            rep = max(group, key=lambda x: (1 if x["src_sheet"] == s else 0, 1 if x["map_acres"] is not None else 0, x["geom_utm"].area))
            dissolved.append({
                **rep,
                "geom_utm": u,
                "orig_area": u.area,
                "label_raw": " | ".join(dict.fromkeys(x["label_raw"] for x in group if x["label_raw"])),
                "label_verified": any(x["label_verified"] for x in group),
            })

    # Interior-hole sliver guard: drop any interior hole that does not overlap another parcel
    # (prevents filling real enclaves while erasing text-counter & swamp-outline slivers).
    g_tree = STRtree([it["geom_utm"] for it in dissolved])
    dropped_holes = 0
    for i, it in enumerate(dissolved):
        parts = []
        for p in it["geom_utm"].geoms:
            keep_h = []
            for h in p.interiors:
                hp = Polygon(h)
                has_other = any(j != i and hp.intersects(dissolved[j]["geom_utm"]) and hp.intersection(dissolved[j]["geom_utm"]).area > 1.0 for j in g_tree.query(hp))
                if has_other and hp.area >= 200.0:
                    keep_h.append(h)
                else:
                    dropped_holes += 1
            parts.append(Polygon(p.exterior, keep_h))
        it["geom_utm"] = G.to_multipolygon(make_valid(unary_union(parts))) or it["geom_utm"]
    print(f"  Interior-hole sliver guard removed {dropped_holes} spurious holes", flush=True)
    return dissolved


def _render_final_qa(features: list[dict], out_path: str):
    cousub = G.load_cousub_utm()
    roads = G.load_edges_utm("road")
    rails = G.load_edges_utm("rail")
    hydro = G.load_edges_utm("hydro")
    minx, miny, maxx, maxy = cousub.bounds
    pad = 350.0
    width = 2400
    sc = width / (maxx - minx + 2 * pad)
    height = int(round((maxy - miny + 2 * pad) * sc))
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    def to_px(xy):
        arr = np.asarray(xy, dtype=np.float64)
        return np.column_stack([
            np.round((arr[:, 0] - (minx - pad)) * sc).astype(np.int32),
            np.round(((maxy + pad) - arr[:, 1]) * sc).astype(np.int32),
        ])

    for ft in features:
        p = ft["properties"]
        color = (165, 225, 175) if p.get("tax_account") is not None else (210, 210, 235)
        if not p.get("lot"):
            color = (190, 200, 245)
        geom_g = ft["geometry"]
        polys = geom_g["coordinates"] if geom_g["type"] == "MultiPolygon" else [geom_g["coordinates"]]
        for rings in polys:
            ext = np.asarray(rings[0], float)
            eu, nu = G._to_utm.transform(ext[:, 0], ext[:, 1])
            pts = to_px(np.column_stack([eu, nu]))
            cv2.fillPoly(canvas, [pts], color)
            for hr in rings[1:]:
                ha = np.asarray(hr, float)
                heu, hnu = G._to_utm.transform(ha[:, 0], ha[:, 1])
                cv2.fillPoly(canvas, [to_px(np.column_stack([heu, hnu]))], (255, 255, 255))
            cv2.polylines(canvas, [pts], True, (65, 65, 65), 1)

    for _, ln in roads:
        for part in (ln.geoms if hasattr(ln, "geoms") else [ln]):
            cv2.polylines(canvas, [to_px(part.coords)], False, (220, 40, 20), 1)
    for _, ln in rails:
        for part in (ln.geoms if hasattr(ln, "geoms") else [ln]):
            cv2.polylines(canvas, [to_px(part.coords)], False, (40, 40, 40), 1)
    for _, ln in hydro:
        for part in (ln.geoms if hasattr(ln, "geoms") else [ln]):
            cv2.polylines(canvas, [to_px(part.coords)], False, (200, 140, 0), 2)
    cv2.polylines(canvas, [to_px(cousub.exterior.coords)], True, (0, 0, 230), 3)
    cv2.putText(canvas, f"Mattawamkeag ME - {len(features)} parcels vs TIGER 2024",
                (30, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, canvas)
    print(f"Saved {out_path} ({width}x{height})")


def run():
    t0 = time.time()
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    tax_roll = json.load(open(C.TAX_ROLL_JSON))
    exact, by_base = _build_tax_roll_index(tax_roll)
    cousub_utm = G.load_cousub_utm()
    cousub_geo = G.load_cousub_geo()

    items = _load_seed_parcels(georef, cousub_utm)
    print(f"[{time.time()-t0:5.1f}s] Loaded {len(items)} disjoint hole-guarded parcels", flush=True)

    # Project to WGS84, clip to TIGER cousub, enforce strict zero-overlap in WGS84
    wgs_items = []
    for it in items:
        g_geo = G.clean_wgs84(G.to_geo(it["geom_utm"]))
        g_geo = G.clean_wgs84(g_geo.intersection(cousub_geo))
        mp = G.to_multipolygon(g_geo)
        if mp is None or mp.is_empty:
            continue
        wgs_items.append((it, mp))

    order = sorted(range(len(wgs_items)), key=lambda i: (wgs_items[i][1].area, 0 if wgs_items[i][0]["lot"] else 1))
    placed_wgs = []
    final_wgs = [None] * len(wgs_items)
    for i in order:
        g = wgs_items[i][1]
        if placed_wgs:
            wt = STRtree(placed_wgs)
            hits = [placed_wgs[k] for k in wt.query(g) if placed_wgs[k].intersects(g)]
            if hits:
                uh = G.to_multipolygon(make_valid(union_all(hits)))
                if uh is not None:
                    g2 = G.to_multipolygon(make_valid(difference(g, uh)))
                    if g2 is not None and not g2.is_empty:
                        g = g2
        final_wgs[i] = g
        placed_wgs.append(g)

    # Post-WGS84 interior-hole sliver guard: drop only empty sliver holes (never fill real enclaves!).
    # Using exact intersection check guarantees zero new overlaps.
    wgs_tree = STRtree(final_wgs)
    post_dropped = 0
    for i, mp in enumerate(final_wgs):
        parts = []
        changed = False
        for p in mp.geoms:
            keep_h = []
            for h in p.interiors:
                hp = Polygon(h)
                has_other = any(
                    j != i and hp.intersects(final_wgs[j]) and hp.intersection(final_wgs[j]).area > 1e-10
                    for j in wgs_tree.query(hp)
                )
                if has_other:
                    keep_h.append(h)
                else:
                    post_dropped += 1
                    changed = True
            parts.append(Polygon(p.exterior, keep_h))
        if changed:
            final_wgs[i] = G.to_multipolygon(G.clean_wgs84(unary_union(parts))) or mp
    print(f"  Post-WGS84 interior-hole sliver guard removed {post_dropped} empty holes", flush=True)

    features = []
    by_sheet = defaultdict(list)
    unlabeled_seq = {}
    matched_accounts = set()

    for (item, _), mp in zip(wgs_items, final_wgs):
        s = item["sheet"]
        calc_ac = G.geodesic_area_acres(mp)
        if calc_ac < 0.025:
            continue
        lot = item["lot"]
        map_ac = item["map_acres"]
        match_kind, recs = _collect_matching_accounts(s, lot, exact, by_base, geom_ac=calc_ac)
        primary = recs[0] if recs else None
        # Only attach secondary if it shares exact same canonical key (never swallow collided 22-27-01 vs 00-01 unless same parcel)
        secondary = [
            {
                "account": r["account"],
                "owner": r["owner"],
                "map_lot_raw": r["map_lot_raw"],
                "land_value": r["land_value"],
                "building_value": r["building_value"],
                "exempt_value": r["exempt_value"],
                "total_value": r["total_value"],
                "real_tax": r["real_tax"],
                "tax_amount": r["tax_amount"],
                "taxacres": r["taxacres"],
                "deed_ref": r["deed_ref"],
            }
            for r in recs[1:]
        ]
        for r in recs:
            matched_accounts.add(r["account"])
        book_ac = primary["taxacres"] if primary else None
        tax_ac = book_ac if book_ac is not None else map_ac
        ratio = round(calc_ac / tax_ac, 4) if (tax_ac is not None and tax_ac > 0) else None
        if lot:
            parcelid = f"{s}-{lot}"
        else:
            unlabeled_seq[s] = unlabeled_seq.get(s, 0) + 1
            parcelid = f"{s}-U{unlabeled_seq[s]}"

        ft = {
            "type": "Feature",
            "properties": {
                "parcelid": parcelid,
                "map": s,
                "map_code": item["code"],
                "lot": lot,
                "taxacres": tax_ac,
                "map_acres": map_ac,
                "calcacres": round(calc_ac, 3),
                "area_ratio": ratio,
                "tax_roll_match": match_kind,
                "tax_account": primary["account"] if primary else None,
                "map_lot_raw": primary["map_lot_raw"] if primary else None,
                "is_multi_lot": bool(len(recs) > 1),
                "owner": primary["owner"] if primary else None,
                "mailing_addr": primary["mailing_addr"] if primary else None,
                "situs_addr": primary["situs_addr"] if primary else None,
                "land_value": primary["land_value"] if primary else None,
                "building_value": primary["building_value"] if primary else None,
                "exempt_value": primary["exempt_value"] if primary else None,
                "total_value": primary["total_value"] if primary else None,
                "real_tax": primary["real_tax"] if primary else None,
                "tax_amount": primary["tax_amount"] if primary else None,
                "exemptions": primary["exemptions"] if primary else None,
                "deed_ref": primary["deed_ref"] if primary else None,
                "secondary_accounts": secondary if secondary else None,
                "label_raw": item["label_raw"],
                "label_verified": item["label_verified"],
                "source_page": item["source_page"],
                "source_url": item["source_url"],
                "tax_roll_url": tax_roll["source_url"],
            },
            "geometry": mapping(mp),
        }
        features.append(ft)
        by_sheet[s].append(ft)

    n_sub = _attach_unmatched_sub_accounts(features, tax_roll, matched_accounts)
    print(f"  Attached {n_sub} unmatched sub/leased accounts onto parent polygons", flush=True)

    features.sort(key=lambda f: (int(f["properties"]["map"]), f["properties"]["parcelid"]))
    G.write_geojsonl(features, C.PARCELS_GEOJSONL)
    for s, sfs in by_sheet.items():
        G.write_geojsonl(sfs, os.path.join(C.BY_SHEET_DIR, f"map_{s}.geojsonl"))

    real_accts = [r for r in tax_roll["records"] if not r.get("is_personal_only") and r.get("map") != "27"]
    unlinked = [r for r in real_accts if r["account"] not in matched_accounts]
    linked_val = sum(r["total_value"] for r in real_accts if r["account"] in matched_accounts)
    total_val = sum(r["total_value"] for r in real_accts)
    recon = {
        "n_features": len(features),
        "n_real_accounts": len(real_accts),
        "n_linked_accounts": len(matched_accounts),
        "n_unlinked_accounts": len(unlinked),
        "linked_value": linked_val,
        "total_real_value": total_val,
        "pct_value_linked": round(100.0 * linked_val / max(1, total_val), 2),
        "unlinked_accounts": [
            {
                "account": r["account"],
                "map": r["map"],
                "map_lot_raw": r["map_lot_raw"],
                "lot": r["lot"],
                "owner": r["owner"],
                "taxacres": r["taxacres"],
                "total_value": r["total_value"],
            }
            for r in sorted(unlinked, key=lambda x: (int(x["map"]), x["map_lot_raw"]))
        ],
    }
    with open(os.path.join(C.OUTPUT_DIR, "reconciliation_2026.json"), "w") as f:
        json.dump(recon, f, indent=2)

    _render_final_qa(features, os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png"))
    tot_ac = sum(f["properties"]["calcacres"] for f in features)
    n_linked = sum(1 for f in features if f["properties"]["tax_account"] is not None)
    print(
        f"[{time.time()-t0:5.1f}s] Wrote {len(features)} features ({tot_ac:.1f} ac) -> {C.PARCELS_GEOJSONL}\n"
        f"  Linked parcels: {n_linked}/{len(features)} | Accounts: {len(matched_accounts)}/{len(real_accts)} "
        f"({100*len(matched_accounts)/max(1,len(real_accts)):.1f}%) | Value: ${linked_val:,}/${total_val:,} ({recon['pct_value_linked']:.2f}%)",
        flush=True,
    )


if __name__ == "__main__":
    run()
