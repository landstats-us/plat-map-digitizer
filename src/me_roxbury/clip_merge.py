"""Stage 4: Merge all 13 digitized Roxbury, ME sheets (base 1-4 + insets 5-13),
remove base-sheet inset cutout placeholders (M5..M13) and Ellis Pond water polygon,
dissolve cross-sheet P/O continuations (e.g. Map 2 'Part of Map 3 Lot 5/28',
Map 4 'Part of Map 1 Lot 11/12'), enforce zero-overlap planar partition with
interior-hole sliver guard, clip cleanly to the TIGER Roxbury town boundary,
compute GRS80 geodesic acres, and write output/roxbury/parcels.geojsonl.
"""
from __future__ import annotations
import json
import os
import re
from collections import Counter
from shapely import STRtree
from shapely.geometry import MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G

# Optional manual label overrides verified visually from qa/roxbury/ocr/map_<s>.ocr.jpg
# Format: (sheet_str, poly_id_int) -> lot_str (or None to drop non-parcel artifact like road/water/cutout)
MANUAL_OVERRIDES: dict[tuple[str, int], str | None] = {}
OVERRIDES_PATH = os.path.join(C.WORK_DIR, "manual_overrides.json")


def _clean_utm(g, min_area_m2: float = 25.0):
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = g.buffer(0)
    mp = G.to_multipolygon(g)
    if mp is None:
        return None
    parts = [p for p in mp.geoms if p.area >= min_area_m2]
    return MultiPolygon(parts) if parts else None


def _load_overrides() -> dict[tuple[str, int], str | None]:
    ov = dict(MANUAL_OVERRIDES)
    if os.path.exists(OVERRIDES_PATH):
        raw = json.load(open(OVERRIDES_PATH))
        for k, v in raw.items():
            s, pid = k.split(":", 1)
            ov[(str(s), int(pid))] = v
    return ov


def run():
    C.ensure_dirs()
    cousub_utm = G.load_cousub_utm()
    cousub_geo = G.load_cousub_geo()
    overrides = _load_overrides()
    water = G.load_tiger_water_utm()
    ellis_list = [g for nm, g in water if nm == "Ellis Pond"]
    ellis_utm = ellis_list[0] if ellis_list else None

    # First load all inset footprints (unions of polygons on sheets 5..13) to suppress
    # base-sheet cutout placeholders AND any duplicate base-sheet geometry underneath insets!
    raw_items = []
    inset_geoms_by_sheet = {}

    for s in C.ALL_SHEETS:
        pd = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        od_path = os.path.join(C.WORK_DIR, f"map_{s}.ocr.json")
        od = json.load(open(od_path)) if os.path.exists(od_path) else {"results": []}
        ocr_by_id = {r["id"]: r for r in od.get("results", [])}
        is_inset = C.SHEETS[s]["kind"] == "inset"

        sheet_parts = []
        for p in pd["polys"]:
            pid = int(p["id"])
            g = _clean_utm(shape(p["geometry_utm"]), min_area_m2=25.0)
            if g is None:
                continue
            ocr = ocr_by_id.get(pid, {})
            lot = ocr.get("lot")
            is_cutout = bool(ocr.get("is_cutout"))
            is_water = bool(ocr.get("is_water"))
            raw_lbl = ocr.get("raw", "")
            verified = False

            if (s, pid) in overrides:
                ov_val = overrides[(s, pid)]
                if ov_val in (None, "__DROP__", "__CUTOUT__", "__WATER__"):
                    continue
                lot = ov_val
                is_cutout = False
                is_water = False
                verified = True

            # Skip Ellis Pond waterbody if vectorized as a huge polygon on Map 3
            if is_water:
                continue
            if s == "3" and ellis_utm is not None and g.area > 1.5e6:
                ov_frac = g.intersection(ellis_utm).area / g.area
                if ov_frac > 0.6:
                    continue

            # Skip base-sheet inset cutout marker boxes (M5..M13)
            if not is_inset and is_cutout:
                continue

            # Resolve cross-sheet P/O continuations (e.g. 'PO:3-5' -> canonical '3-5', owner='3')
            owner_sheet = s
            clean_lot = lot
            is_po = False
            if isinstance(lot, str) and lot.startswith("PO:"):
                ref = lot[3:]
                if "-" in ref:
                    owner_sheet, clean_lot = ref.split("-", 1)
                    is_po = True

            ck = f"{owner_sheet}-{clean_lot}" if clean_lot else None
            if is_inset:
                sheet_parts.append(g)

            raw_items.append({
                "src_sheet": s,
                "owner_sheet": owner_sheet,
                "is_inset": is_inset,
                "is_po": is_po,
                "poly_id": pid,
                "canonical_key": ck,
                "lot": clean_lot,
                "taxacres": ocr.get("taxacres"),
                "label_raw": raw_lbl,
                "label_verified": verified,
                "geom_utm": g,
                "orig_area": g.area,
                "source_page": C.SHEETS[owner_sheet]["page"] if owner_sheet in C.SHEETS else 1,
                "source_url": C.SHEETS[owner_sheet]["url"] if owner_sheet in C.SHEETS else C.SOURCE_URL,
            })

        if is_inset and sheet_parts:
            inset_geoms_by_sheet[s] = unary_union(sheet_parts)

    print(f"Loaded {len(raw_items)} raw polygons across 13 sheets", flush=True)

    # Subtract inset-sheet total footprint from base-sheet polygons (small buffer handles seam mismatch cleanly)
    # Only subtract where the inset actually covers real parcels (not huge holes over unmapped voids).
    all_inset_union = unary_union(list(inset_geoms_by_sheet.values())) if inset_geoms_by_sheet else None
    if all_inset_union is not None:
        all_inset_buf = all_inset_union.buffer(3.0)
        trimmed = []
        n_dropped_under_inset = 0
        for it in raw_items:
            if not it["is_inset"] and it["geom_utm"].intersects(all_inset_buf):
                # Drop tiny unlabeled base-sheet duplicate fragments mostly covered by an inset
                ov_area = it["geom_utm"].intersection(all_inset_buf).area
                if ov_area / max(1e-6, it["geom_utm"].area) > 0.85:
                    n_dropped_under_inset += 1
                    continue
                ng = _clean_utm(it["geom_utm"].difference(all_inset_buf), min_area_m2=60.0)
                if ng is None:
                    n_dropped_under_inset += 1
                    continue
                it["geom_utm"] = ng
                it["orig_area"] = ng.area
            trimmed.append(it)
        raw_items = trimmed
        print(f"Inset priority mask: dropped {n_dropped_under_inset} covered base fragments", flush=True)

    # Dissolve same canonical_key pieces (e.g. transmission-line split lots or P/O continuations)
    # ONLY if pieces belong to the same lot (wait: if OCR misreads two DIFFERENT distant small lots
    # as the same number, DO NOT blindly dissolve non-adjacent lots > 150 m apart!).
    # Instead, dissolve same-key pieces that are within 80 m of each other (or are PO continuations),
    # and disambiguate any genuinely distinct same-key clusters by appending _b/_c suffix later!
    grouped: dict[str, list[dict]] = {}
    unlabeled: list[dict] = []
    for it in raw_items:
        if it["canonical_key"]:
            grouped.setdefault(it["canonical_key"], []).append(it)
        else:
            unlabeled.append(it)

    merged = []
    n_dissolved = 0
    for ck, items in grouped.items():
        if len(items) == 1:
            it = items[0]
            merged.append({
                **it,
                "source_sheets": [it["src_sheet"]],
            })
            continue
        # Connected-component clustering by distance <= 120 m (or P/O continuation always merges)
        n = len(items)
        parent = list(range(n))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for i in range(n):
            for j in range(i + 1, n):
                if items[i]["is_po"] or items[j]["is_po"] or items[i]["geom_utm"].distance(items[j]["geom_utm"]) <= 120.0:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[ri] = rj
        clusters: dict[int, list[dict]] = {}
        for i, it in enumerate(items):
            clusters.setdefault(find(i), []).append(it)

        for ci, cl in enumerate(clusters.values()):
            if len(cl) > 1:
                n_dissolved += 1
            cl.sort(key=lambda x: (0 if x["is_inset"] else 1, 1 if x["is_po"] else 0, -x["orig_area"]))
            lead = cl[0]
            g = _clean_utm(unary_union([x["geom_utm"] for x in cl]), min_area_m2=25.0)
            if g is None:
                continue
            merged.append({
                **lead,
                "geom_utm": g,
                "orig_area": g.area,
                "label_raw": " | ".join(dict.fromkeys(x["label_raw"] for x in cl if x["label_raw"])),
                "label_verified": any(x["label_verified"] for x in cl),
                "source_sheets": sorted(set(x["src_sheet"] for x in cl), key=int),
            })

    for it in unlabeled:
        merged.append({**it, "source_sheets": [it["src_sheet"]]})

    print(f"After proximity-guarded dissolve ({n_dissolved} multi-part lots): {len(merged)} features", flush=True)

    # Drop any base-sheet interior cutout holes / tiny holes strictly on the geometry post-dissolve
    m_geoms = [it["geom_utm"] for it in merged]
    m_tree = STRtree(m_geoms)
    slivers_removed = 0
    for idx, it in enumerate(merged):
        g = it["geom_utm"]
        new_parts = []
        changed = False
        for p in g.geoms:
            if not p.interiors:
                new_parts.append(p)
                continue
            keep_h = []
            for h in p.interiors:
                hp = Polygon(h)
                has_parcel = any(
                    j != idx and hp.buffer(-0.3).intersects(m_geoms[j])
                    for j in m_tree.query(hp)
                )
                h_compact = (4.0 * 3.141592653589793 * hp.area) / max(1e-6, hp.length ** 2)
                if has_parcel or (hp.area >= 2000.0 and h_compact >= 0.25):
                    keep_h.append(h)
                else:
                    slivers_removed += 1
                    changed = True
            new_parts.append(Polygon(p.exterior, keep_h))
        if changed:
            it["geom_utm"] = _clean_utm(MultiPolygon(new_parts), min_area_m2=25.0) or g
    if slivers_removed:
        print(f"Removed {slivers_removed} interior seam-sliver holes", flush=True)

    # Enforce ZERO overlaps: planar partition prioritizing inset > base, labeled > unlabeled, smallest > largest
    merged.sort(key=lambda r: (0 if r["is_inset"] else 1, 0 if r["canonical_key"] else 1, r["orig_area"]))
    kept = []
    kept_geoms = []
    tree = None
    tree_len = 0
    n_clipped_ov = 0
    for item in merged:
        g = item["geom_utm"]
        if kept_geoms:
            if tree is None or len(kept_geoms) - tree_len >= 40:
                tree = STRtree(kept_geoms)
                tree_len = len(kept_geoms)
            cand_idxs = list(tree.query(g)) + list(range(tree_len, len(kept_geoms)))
            hits = [kept_geoms[j] for j in cand_idxs if kept_geoms[j].intersects(g)]
            if hits:
                u = unary_union(hits)
                if u.intersection(g).area > 0.2:
                    n_clipped_ov += 1
                    g = _clean_utm(g.difference(u), min_area_m2=35.0)
                    if g is None:
                        continue
        # Clip cleanly to Roxbury town boundary
        g_clip = _clean_utm(g.intersection(cousub_utm), min_area_m2=35.0)
        if g_clip is None:
            continue
        item["geom_utm"] = g_clip
        kept.append(item)
        kept_geoms.append(g_clip)
    print(f"Planar partition + TIGER clip: {len(kept)} disjoint parcels (trimmed {n_clipped_ov} overlaps)", flush=True)

    # Assign unique parcelids (ME_23017_ROX_<map>_<lot>, disambiguating any duplicates or unlabeled lots)
    # Also enforce final zero-overlap directly in WGS84 (eliminates 1-3 m2 7-dp snapping slivers!)
    seen_pid: Counter[str] = Counter()
    unl_idx: Counter[str] = Counter()
    features = []
    geo_kept = []
    geo_tree = None
    geo_tree_len = 0
    for it in kept:
        s = it["owner_sheet"]
        lot = it["lot"]
        g_geo = G.clean_wgs84(G.to_geo(it["geom_utm"]).intersection(cousub_geo))
        mp_geo = G.to_multipolygon(g_geo)
        if mp_geo is None:
            continue
        # Remove tiny/thin interior seam-sliver holes ONLY if no already-kept parcel sits inside them
        mp_utm_chk = _clean_utm(G.to_utm(mp_geo), min_area_m2=35.0)
        if mp_utm_chk is not None:
            cleaned_parts = []
            h_changed = False
            for poly_p in mp_utm_chk.geoms:
                if not poly_p.interiors:
                    cleaned_parts.append(poly_p)
                    continue
                kh = []
                for h in poly_p.interiors:
                    hp = Polygon(h)
                    comp = (4.0 * 3.141592653589793 * hp.area) / max(1e-6, hp.length ** 2)
                    if hp.area < 200.0 or (hp.area < 2000.0 and comp < 0.25):
                        h_changed = True
                    else:
                        kh.append(h)
                cleaned_parts.append(Polygon(poly_p.exterior, kh))
            if h_changed:
                mp_geo = G.to_multipolygon(G.clean_wgs84(G.to_geo(MultiPolygon(cleaned_parts)).intersection(cousub_geo)))
                if mp_geo is None:
                    continue
        if geo_kept:
            if geo_tree is None or len(geo_kept) - geo_tree_len >= 40:
                geo_tree = STRtree(geo_kept)
                geo_tree_len = len(geo_kept)
            cands = list(geo_tree.query(mp_geo)) + list(range(geo_tree_len, len(geo_kept)))
            hits = [geo_kept[j] for j in cands if geo_kept[j].intersects(mp_geo)]
            if hits:
                u_geo = unary_union(hits)
                if u_geo.intersects(mp_geo):
                    inter = mp_geo.intersection(u_geo)
                    if not inter.is_empty and G.geodesic_area_m2(inter) > 0.05:
                        # 2e-7 deg (~2 cm) absorbs 7-dp GeoJSON rounding along multi-km edges
                        mp_geo = G.to_multipolygon(G.clean_wgs84(mp_geo.difference(u_geo.buffer(2e-7))))
                        if mp_geo is None:
                            continue
        if G.geodesic_area_m2(mp_geo) < 35.0:
            continue
        geo_kept.append(mp_geo)

        if lot:
            base_pid = f"ME_23017_ROX_{s}_{lot}"
            seen_pid[base_pid] += 1
            pid = base_pid if seen_pid[base_pid] == 1 else f"{base_pid}_D{seen_pid[base_pid]}"
        else:
            unl_idx[s] += 1
            pid = f"ME_23017_ROX_{s}_U{unl_idx[s]:03d}"

        calc_ac = round(G.geodesic_area_acres(mp_geo), 4)
        tax_ac = it.get("taxacres")
        ratio = round(calc_ac / tax_ac, 3) if (tax_ac and tax_ac > 0) else None
        features.append({
            "type": "Feature",
            "properties": {
                "parcelid": pid,
                "map": str(s),
                "lot": lot,
                "taxacres": tax_ac,
                "calcacres": calc_ac,
                "area_ratio": ratio,
                "tax_roll_match": "unavailable",
                "label_raw": it.get("label_raw", ""),
                "label_verified": bool(it.get("label_verified", False)),
                "source_sheets": it.get("source_sheets", [str(s)]),
                "source_page": int(it.get("source_page", 1)),
                "source_url": it.get("source_url", C.SOURCE_URL),
            },
            "geometry": mapping(mp_geo),
        })

    features.sort(key=lambda f: (int(f["properties"]["map"]), f["properties"]["parcelid"]))
    G.write_geojsonl(features, C.PARCELS_GEOJSONL)
    for s in C.ALL_SHEETS:
        sub = [f for f in features if f["properties"]["map"] == s]
        G.write_geojsonl(sub, os.path.join(C.PARCELS_BY_SHEET_DIR, f"map_{s}.geojsonl"))
    print(f"Wrote {len(features)} features to {C.PARCELS_GEOJSONL}")


if __name__ == "__main__":
    run()
