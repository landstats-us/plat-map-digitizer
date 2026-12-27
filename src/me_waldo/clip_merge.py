"""Stage 5: clip all 6 georeferenced 2026 Waldo sheets to their index match-line
polygons (zero cross-sheet double-count) and Waldo's TIGER cousub boundary,
remove remaining overlaps (smallest-first planar partition), attach verified
OCR labels + 2026 tax-commitment-book attributes, compute GRS80 geodesic areas,
and write output/waldo/parcels.geojsonl.
"""
from __future__ import annotations
import json
import os
import re
import numpy as np
from shapely import STRtree, coverage_is_valid, coverage_simplify, difference, intersection, make_valid, set_precision, union_all
from shapely.geometry import Polygon, MultiPolygon, mapping
from shapely.ops import polygonize, unary_union
import config as C
import geo_utils as G
from parse_tax_roll import TAX_ROLL_JSON, canonical_map_lot, loose_lot_key


def _tx_ring(ring_px, tr):
    arr = np.asarray(ring_px, dtype=np.float64)
    th = np.radians(tr["theta_ccw_deg"])
    ct, st = np.cos(th), np.sin(th)
    xr = (arr[:, 0] - tr["cx_px"]) * tr["scale_m_per_px"]
    yr = (tr["cy_px"] - arr[:, 1]) * tr["scale_m_per_px"]
    e = ct * xr - st * yr + tr["e0"]
    n = st * xr + ct * yr + tr["n0"]
    return list(zip(e.tolist(), n.tolist()))


def _clean_utm_poly(g):
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = g.buffer(0)
    mp = G.to_multipolygon(g)
    if mp is None:
        return None
    # Drop tiny sliver sub-parts (< 150 m2 ~ 0.037 ac)
    parts = [p for p in mp.geoms if p.area >= 150.0]
    if not parts:
        return None
    return MultiPolygon(parts)


def _parent_lot_key(ck: str | None) -> str | None:
    """Strip non-land/building/mobile-home suffixes (-NL, -NL1, -NL2, -NL-2, -MH1)
    to link sub-accounts onto their parent land parcel."""
    if not ck:
        return None
    m = re.match(r"^(\d+-[0-9A-Za-z.]+?)(?:-NL(?:-\d+|\d+)?|-MH\d+)$", ck, re.I)
    return m.group(1) if m else None


def _build_tax_roll_index(tax_roll: dict):
    """Build exact and loose lookup tables from canonical/loose map-lot keys to
    sorted lists of commitment-book records (primary land account first), including
    -NL / -MH sub-accounts folded onto their parent land lot."""
    exact_idx: dict[str, list[dict]] = {}
    loose_idx: dict[str, list[dict]] = {}
    for rec in tax_roll["records"]:
        for ml in rec.get("map_lots", []):
            ck = ml["canonical_key"]
            lk = ml["loose_key"]
            is_nl = bool(ml.get("unit")) or bool(_parent_lot_key(ck))
            entry = {**rec, "_unit": ml.get("unit"), "_is_sub": is_nl}
            exact_idx.setdefault(ck, []).append(entry)
            loose_idx.setdefault(lk, []).append(entry)
            pck = _parent_lot_key(ck)
            if pck:
                plk = _parent_lot_key(lk) or pck
                sub_tag = re.sub(rf"^{re.escape(pck)}-", "", ck, flags=re.I)
                sub_entry = {**rec, "_unit": ml.get("unit") or sub_tag, "_is_sub": True}
                exact_idx.setdefault(pck, []).append(sub_entry)
                loose_idx.setdefault(plk, []).append(sub_entry)

    def sort_key(r):
        is_sub = 1 if r.get("_is_sub") else 0
        has_land = 0 if (r.get("land_value") or 0) > 0 else 1
        has_ac = 0 if r.get("taxacres") is not None else 1
        return (is_sub, has_land, has_ac, -(r.get("total_value") or 0), r["account"])

    for d in (exact_idx, loose_idx):
        for k in d:
            # Deduplicate accounts while keeping best sort order
            seen = set()
            deduped = []
            for item in sorted(d[k], key=sort_key):
                if item["account"] not in seen:
                    seen.add(item["account"])
                    deduped.append(item)
            d[k] = deduped
    return exact_idx, loose_idx


def _lookup_tax_roll(map_s: str, lot: str | None, exact_idx: dict, loose_idx: dict):
    """Match (map, lot) against exact then loose normalized keys. Returns (match_kind, records)."""
    if not lot:
        return "unmatched", []
    ck = canonical_map_lot(map_s, lot)
    if ck and ck in exact_idx:
        return "exact", exact_idx[ck]
    lk = loose_lot_key(map_s, lot)
    if lk and lk in loose_idx:
        return "loose", loose_idx[lk]
    return "unmatched", []


def _mp_prec(g, grid_size: float = 0.05):
    """Extract valid polygonal parts snapped to a fixed UTM precision grid."""
    if g is None or g.is_empty:
        return None
    m = G.to_multipolygon(make_valid(g))
    if m is None:
        return None
    return G.to_multipolygon(make_valid(set_precision(m, grid_size)))


def _snap_parcels_utm(items: list[dict], cousub_utm, close_r: float = 4.5, snap_m: int = 6, grid: float = 0.05):
    """Close fake internal arrow/stream notches and snap adjacent parcels cleanly
    to their shared midline without closing real double-line road corridors.

    1. Drop fake interior holes (< 4000 m2 unless enclosing another parcel) and
       self-close (+close_r / -close_r, mitered) to erase rasterized arrow/dash slots.
    2. Expand every parcel outward in alternating 1.0 m steps up to snap_m meters
       (closes wall-thickness & seam gaps up to ~2*snap_m wide while keeping
       ~18-24 m road corridors and the ~55 m utility corridor open).
    3. Drop tiny residual pinholes (< 250 m2) and enforce strict zero overlap on
       the fixed 5 cm UTM precision grid.
    """
    n = len(items)
    if n == 0:
        return items
    town = _mp_prec(cousub_utm, grid)
    geoms = [_mp_prec(it["geom_utm"], grid) for it in items]
    pts = [g.representative_point() for g in geoms]
    pt_tree = STRtree(pts)

    # Step 1: drop fake interior holes (keep ONLY real enclaves containing another parcel)
    # + self-close notches to erase rasterized arrow/dash slots.
    cleaned = []
    for i, g in enumerate(geoms):
        parts = []
        for p in g.geoms:
            keep_h = []
            for h in p.interiors:
                hp = Polygon(h)
                has_other = any(j != i and hp.contains(pts[j]) for j in pt_tree.query(hp))
                if has_other:
                    keep_h.append(h)
            parts.append(Polygon(p.exterior, keep_h))
        g2 = _mp_prec(union_all(parts, grid_size=grid), grid)
        g2 = _mp_prec(
            g2.buffer(close_r, join_style=2, mitre_limit=2.5).buffer(-close_r, join_style=2, mitre_limit=2.5),
            grid,
        )
        g2 = _mp_prec(intersection(g2, town, grid_size=grid), grid) if g2 else g
        cleaned.append(g2 or g)

    # Resolve any overlaps created by self-close (labeled-first, smallest-first)
    order = sorted(range(n), key=lambda i: (0 if items[i]["lot"] else 1, cleaned[i].area))
    cur = [None] * n
    claimed = []
    for idx in order:
        g = cleaned[idx]
        if claimed:
            ct = STRtree(claimed)
            hits = [claimed[k] for k in ct.query(g) if claimed[k].intersects(g)]
            if hits:
                uh = _mp_prec(union_all(hits, grid_size=grid), grid)
                if uh is not None:
                    g = _mp_prec(difference(g, uh, grid_size=grid), grid)
        if g is None or g.is_empty:
            g = geoms[idx]
        cur[idx] = g
        claimed.append(g)

    # Step 2: progressive alternating 1.0 m midline growth up to snap_m meters
    for si in range(snap_m):
        idxs = list(range(n)) if si % 2 == 0 else list(range(n - 1, -1, -1))
        ct = STRtree(cur)
        for idx in idxs:
            g = cur[idx]
            cand = _mp_prec(
                intersection(g.buffer(1.0, join_style=2, mitre_limit=2.5), town, grid_size=grid),
                grid,
            )
            if cand is None:
                continue
            neighbors = [cur[j] for j in ct.query(cand) if j != idx]
            # Also check immediately-adjacent updated polygons in the current pass
            if neighbors:
                un = _mp_prec(union_all(neighbors, grid_size=grid), grid)
                strip = _mp_prec(difference(cand, un, grid_size=grid), grid) if un is not None else cand
            else:
                strip = cand
            if strip is not None and not strip.is_empty:
                extra = _mp_prec(difference(strip, g, grid_size=grid), grid)
                if extra is not None and not extra.is_empty:
                    merged = _mp_prec(union_all([g, extra], grid_size=grid), grid)
                    if merged is not None:
                        cur[idx] = merged
        print(
            f"  snap step {si + 1}/{snap_m} (+{si + 1}m): "
            f"union={union_all(cur, grid_size=grid).area / 4046.8564224:.1f} ac",
            flush=True,
        )

    # Step 3: fill ALL non-road/non-rail trapped gaps & slivers (<= 4.0 ac) plus
    # any parcel-surrounded hairline corner cracks (<= 300 m2, >= 60% parcel contact)
    # so adjacent parcels fit together tightly without touching roads or rail corridors.
    roads = [g for _, g in G.load_edges_utm("road")]
    rails = [g for _, g in G.load_edges_utm("rail")]
    road_u = _mp_prec(union_all([r.buffer(12.0) for r in roads], grid_size=grid), grid) if roads else None
    rail_u = _mp_prec(union_all([r.buffer(12.0) for r in rails], grid_size=grid), grid) if rails else None
    cur_u = _mp_prec(union_all(cur, grid_size=grid), grid)
    gap_all = _mp_prec(difference(town, cur_u, grid_size=grid), grid) if cur_u is not None else None

    if gap_all is not None and not gap_all.is_empty:
        nrg = gap_all
        if road_u is not None:
            nrg = _mp_prec(difference(nrg, road_u, grid_size=grid), grid)
        if rail_u is not None and nrg is not None:
            nrg = _mp_prec(difference(nrg, rail_u, grid_size=grid), grid)

        fill_targets = []
        if nrg is not None and not nrg.is_empty:
            for gp in nrg.geoms:
                if gp.area <= 16187.0:  # <= 4.0 ac: streams, ponds, match-line cracks, slivers
                    fill_targets.append(gp)

        # Also catch tiny corner-bevel / hairline cracks (<= 300 m2) enclosed mostly by parcels
        ct_all = STRtree(cur)
        for gp in gap_all.geoms:
            if gp.area <= 300.0:
                p_len = gp.exterior.length
                if p_len <= 0:
                    continue
                touch_len = sum(
                    gp.boundary.intersection(cur[j].boundary).length
                    for j in ct_all.query(gp.buffer(0.5))
                    if cur[j].distance(gp) <= 0.5
                )
                if touch_len / p_len >= 0.60:
                    fill_targets.append(gp)

        filled_count = 0
        filled_area = 0.0
        if fill_targets:
            # Deduplicate overlapping targets (when a tiny crack is in both lists)
            targets_u = _mp_prec(union_all(fill_targets, grid_size=grid), grid)
            ct_fill = STRtree(cur)
            for gp in (targets_u.geoms if targets_u is not None else []):
                if gp.area < 0.2:
                    continue
                nb = [j for j in ct_fill.query(gp.buffer(1.5)) if cur[j].distance(gp) <= 1.5]
                if not nb:
                    continue
                if len(nb) == 1:
                    idx = nb[0]
                    merged = _mp_prec(union_all([cur[idx], gp], grid_size=grid), grid)
                    if merged is not None:
                        cur[idx] = merged
                        filled_count += 1
                        filled_area += gp.area
                else:
                    # Partition gp strictly across its touching neighbors via progressive growth
                    rem = gp
                    for step in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0):
                        if rem is None or rem.is_empty or rem.area < 0.2:
                            break
                        # Prefer parcel with longer shared boundary contact on final catch-all
                        nb_order = sorted(
                            nb,
                            key=lambda j: (0 if items[j]["lot"] else 1, -cur[j].boundary.intersection(rem.boundary).length),
                        )
                        for idx in nb_order:
                            if rem is None or rem.is_empty or rem.area < 0.2:
                                break
                            claim = _mp_prec(intersection(cur[idx].buffer(step, join_style=2, mitre_limit=2.5), rem, grid_size=grid), grid)
                            if claim is not None and not claim.is_empty:
                                merged = _mp_prec(union_all([cur[idx], claim], grid_size=grid), grid)
                                if merged is not None:
                                    cur[idx] = merged
                                    rem = _mp_prec(difference(rem, claim, grid_size=grid), grid)
                    if rem is not None and not rem.is_empty and rem.area >= 0.2:
                        # Assign tiny leftover inside gp to nearest touching neighbor
                        rp = rem.representative_point()
                        best = min(nb, key=lambda j: cur[j].distance(rp))
                        merged = _mp_prec(union_all([cur[best], rem], grid_size=grid), grid)
                        if merged is not None:
                            cur[best] = merged
                    filled_count += 1
                    filled_area += gp.area
        print(
            f"  closed {filled_count} non-road gaps/slivers (+{filled_area / 4046.8564224:.1f} ac)",
            flush=True,
        )

    # Step 4: drop ALL fake residual interior holes (keep ONLY real enclaves),
    # node into a strictly valid planar coverage, and run coverage_simplify so
    # EVERY shared and outer edge becomes crisp CAD-straight segments with zero
    # stair-stepping and zero new gaps or overlaps.
    pts2 = [g.representative_point() for g in cur]
    pt_tree2 = STRtree(pts2)
    final_order = sorted(range(n), key=lambda i: (0 if items[i]["lot"] else 1, cur[i].area))
    final_geoms = [None] * n
    placed = []
    for idx in final_order:
        g = cur[idx]
        # Keep only interior rings that genuinely enclose another parcel
        parts = []
        for p in g.geoms:
            keep_h = []
            for h in p.interiors:
                hp = Polygon(h)
                has_other = any(j != idx and hp.contains(pts2[j]) for j in pt_tree2.query(hp))
                if has_other:
                    keep_h.append(h)
            parts.append(Polygon(p.exterior, keep_h))
        g = _mp_prec(union_all(parts, grid_size=grid), grid) or g
        if placed:
            pt = STRtree(placed)
            hits = [placed[k] for k in pt.query(g) if placed[k].intersects(g)]
            if hits:
                uh = _mp_prec(union_all(hits, grid_size=grid), grid)
                if uh is not None:
                    g2 = _mp_prec(difference(g, uh, grid_size=grid), grid)
                    if g2 is not None and not g2.is_empty:
                        g = g2
        final_geoms[idx] = g
        placed.append(g)

    # Re-node ALL boundaries into a strictly valid planar coverage, map faces back
    # to owning parcels, simplify shared edges simultaneously via coverage_simplify!
    try:
        noded_lines = union_all([g.boundary for g in final_geoms], grid_size=grid)
        faces = [f for f in polygonize(noded_lines) if f.area >= 1.0]
        owner_tree = STRtree(final_geoms)
        by_owner: dict[int, list] = {i: [] for i in range(n)}
        for fc in faces:
            rp = fc.representative_point()
            hit = None
            best_a = 0.0
            for j in owner_tree.query(rp):
                if final_geoms[j].contains(rp):
                    hit = j
                    break
            if hit is not None:
                by_owner[hit].append(fc)
        cov_geoms = []
        for i in range(n):
            if by_owner[i]:
                cov_geoms.append(G.to_multipolygon(union_all(by_owner[i], grid_size=grid)) or final_geoms[i])
            else:
                cov_geoms.append(final_geoms[i])
        is_val = coverage_is_valid(cov_geoms)
        before_v = sum(len(p.exterior.coords) for g in cov_geoms for p in g.geoms)
        simp_geoms = list(coverage_simplify(cov_geoms, tolerance=2.0))
        after_v = sum(len(p.exterior.coords) for g in simp_geoms for p in (g.geoms if hasattr(g, "geoms") else [g]))
        # Use simplified coverage ONLY if every parcel remains valid & non-empty
        if all(g is not None and not g.is_empty and g.is_valid for g in simp_geoms):
            final_geoms = [G.to_multipolygon(g) or final_geoms[i] for i, g in enumerate(simp_geoms)]
            print(
                f"  coverage_simplify(2.0m): valid={is_val} verts {before_v:,} -> {after_v:,}",
                flush=True,
            )
    except Exception as exc:
        print(f"  coverage_simplify skipped: {exc}", flush=True)

    out = []
    for it, g in zip(items, final_geoms):
        out.append({**it, "geom_utm": g, "orig_area": g.area})
    return out


def run():
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    priors = json.load(open(os.path.join(C.WORK_DIR, "index_priors.json")))
    tax_roll = json.load(open(TAX_ROLL_JSON))
    exact_idx, loose_idx = _build_tax_roll_index(tax_roll)
    cousub_utm = G.load_cousub_utm()
    cousub_geo = G.load_cousub_geo()

    # Load all georeferenced parcels, clipped to (sheet_prior_poly buffered 45m) & cousub
    raw_items = []
    for s in C.ALL_SHEETS:
        data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        lbl_path = os.path.join(C.WORK_DIR, f"map_{s}.labels.json")
        labels = json.load(open(lbl_path)) if os.path.exists(lbl_path) else {}
        tr = georef[s]
        sheet_mask = Polygon(priors["sheets"][s]["polygon_epsg26919"]).buffer(160.0).intersection(cousub_utm)
        for p in data["parcels"]:
            ext = _tx_ring(p["rings"][0], tr)
            holes = [_tx_ring(hr, tr) for hr in p["rings"][1:]]
            try:
                g = Polygon(ext, holes)
                # Remove raw contour pixel stair-stepping (e.g. manually traced 6-11, 6-67-2-1)
                # BEFORE snapping so jagged vertices never propagate to neighbors.
                g = g.simplify(1.8, preserve_topology=True)
            except Exception:
                continue
            g = _clean_utm_poly(g)
            if g is None:
                continue
            # Reject town-name / margin / north-arrow artifacts outside sheet prior & cousub
            g_clip = _clean_utm_poly(g.intersection(sheet_mask))
            if g_clip is None:
                continue
            if g_clip.area < 0.20 * g.area and g_clip.area < 1000.0:
                continue
            lbl = labels.get(str(p["id"]), {})
            lot = lbl.get("lot")
            map_ac = lbl.get("acres")
            # Drop clear utility/noise unlabeled slivers (< 0.12 ac)
            if not lot and map_ac is None and g_clip.area < 485.0:
                continue
            raw_items.append({
                "sheet": s,
                "src_id": p["id"],
                "geom_utm": g_clip,
                "orig_area": g_clip.area,
                "lot": lot,
                "map_acres": map_ac,
                "label_raw": lbl.get("raw", ""),
                "label_verified": bool(lbl.get("verified", False)),
                "source_page": C.SHEETS[s]["page"],
                "source_url": C.SHEETS[s]["url"],
            })

    print(f"Pre-partition parcels (clipped to sheet+town): {len(raw_items)}", flush=True)

    # First-wins planar partition (smallest-first, labeled-first so nested lots/cemeteries
    # aren't swallowed by a larger neighbor; guarantees ZERO overlaps!).
    raw_items.sort(key=lambda r: (0 if r["lot"] else 1, r["orig_area"]))
    kept = []
    kept_geoms = []
    tree = None
    for item in raw_items:
        g = item["geom_utm"]
        if kept_geoms:
            if len(kept_geoms) % 50 == 0 or tree is None:
                tree = STRtree(kept_geoms)
            cand_idx = list(tree.query(g))
            hits = [kept_geoms[i] for i in cand_idx if kept_geoms[i].intersects(g)]
            rebuilt_len = (len(kept_geoms) // 50) * 50
            for i in range(rebuilt_len, len(kept_geoms)):
                if kept_geoms[i].intersects(g):
                    hits.append(kept_geoms[i])
            if hits:
                g = _clean_utm_poly(g.difference(unary_union(hits)))
                if g is None or g.area < 150.0:
                    continue
                if g.area < 0.20 * item["orig_area"] and g.area < 1000.0:
                    continue
        item["geom_utm"] = g
        kept.append(item)
        kept_geoms.append(g)

    print(f"Post-partition disjoint polygons: {len(kept)}", flush=True)

    # Dissolve multi-polygon lots that share the same (map, lot) into one MultiPolygon
    # per parcel so every parcel matches the 2026 tax roll 1:1 with no duplicate accounts.
    dissolved = []
    by_lot: dict[tuple[str, str], list[dict]] = {}
    for item in kept:
        if item["lot"]:
            by_lot.setdefault((item["sheet"], item["lot"]), []).append(item)
        else:
            dissolved.append(item)
    for (s, lot), group in by_lot.items():
        if len(group) == 1:
            dissolved.append(group[0])
        else:
            u = _clean_utm_poly(unary_union([x["geom_utm"] for x in group]))
            if u is None:
                continue
            # Pick representative metadata (prefer largest polygon with non-null map_acres)
            rep = max(group, key=lambda x: (1 if x["map_acres"] is not None else 0, x["geom_utm"].area))
            raws = " | ".join(dict.fromkeys(x["label_raw"] for x in group if x["label_raw"]))
            dissolved.append({
                **rep,
                "geom_utm": u,
                "orig_area": u.area,
                "label_raw": raws,
                "label_verified": any(x["label_verified"] for x in group),
            })

    print(f"Post-dissolve unique parcels: {len(dissolved)}", flush=True)

    # Close fake internal arrow/stream notches and snap shared parcel edges tightly together
    dissolved = _snap_parcels_utm(dissolved, cousub_utm, close_r=4.5, snap_m=4, grid=0.05)

    # Convert to WGS84, snap to 7 dp, clip strictly inside cousub_geo, and enforce
    # strict zero overlap AFTER WGS84 quantization so output GeoJSONL has 0 overlaps.
    wgs_items = []
    for item in dissolved:
        g_geo = G.to_geo(item["geom_utm"])
        g_geo = G.clean_wgs84(g_geo)
        g_geo = g_geo.intersection(cousub_geo)
        g_geo = G.clean_wgs84(g_geo)
        mp = G.to_multipolygon(g_geo)
        if mp is None:
            continue
        wgs_items.append((item, mp))

    # Resolve any tiny sliver overlaps introduced by 7-dp quantization (smallest-first wins)
    # Do NOT re-run set_precision on the trimmed result before saving so overlaps stay literally 0.
    wgs_order = sorted(range(len(wgs_items)), key=lambda i: (0 if wgs_items[i][0]["lot"] else 1, wgs_items[i][1].area))
    wgs_placed = []
    wgs_final = [None] * len(wgs_items)
    for idx in wgs_order:
        g = wgs_items[idx][1]
        if wgs_placed:
            wt = STRtree(wgs_placed)
            hits = [wgs_placed[k] for k in wt.query(g) if wgs_placed[k].intersects(g)]
            if hits:
                uh = G.to_multipolygon(make_valid(union_all(hits)))
                if uh is not None:
                    g2 = G.to_multipolygon(make_valid(difference(g, uh)))
                    if g2 is not None and not g2.is_empty:
                        g = g2
        wgs_final[idx] = g
        wgs_placed.append(g)

    features = []
    unlabeled_seq = {}
    matched_accounts = set()
    for (item, _), mp in zip(wgs_items, wgs_final):
        s = item["sheet"]
        calc_ac = G.geodesic_area_acres(mp)
        if calc_ac < 0.04:
            continue
        lot = item["lot"]
        map_ac = item["map_acres"]

        match_kind, recs = _lookup_tax_roll(s, lot, exact_idx, loose_idx)
        primary = recs[0] if recs else None
        secondary = []
        for r in recs[1:]:
            secondary.append({
                "account": r["account"],
                "owner": r["owner"],
                "map_lot_raw": r["map_lot_raw"],
                "unit": r.get("_unit"),
                "land_value": r["land_value"],
                "building_value": r["building_value"],
                "exempt_value": r["exempt_value"],
                "total_value": r["total_value"],
                "tax_amount": r["tax_amount"],
                "taxacres": r["taxacres"],
                "deed_ref": r["deed_ref"],
            })
        for r in recs:
            matched_accounts.add(r["account"])

        # Authoritative taxacres: 2026 commitment book when matched (non-multi-lot,
        # or always store book_acres separately too), else map OCR acreage
        book_ac = primary["taxacres"] if primary else None
        tax_ac = book_ac if book_ac is not None else map_ac
        ratio = round(calc_ac / tax_ac, 4) if (tax_ac is not None and tax_ac > 0) else None

        if lot:
            parcelid = f"{s}-{lot}"
        else:
            unlabeled_seq[s] = unlabeled_seq.get(s, 0) + 1
            parcelid = f"{s}-U{unlabeled_seq[s]}"

        props = {
            "parcelid": parcelid,
            "map": s,
            "lot": lot,
            "taxacres": tax_ac,
            "map_acres": map_ac,
            "calcacres": round(calc_ac, 3),
            "area_ratio": ratio,
            "tax_roll_match": match_kind,
            "tax_account": primary["account"] if primary else None,
            "map_lot_raw": primary["map_lot_raw"] if primary else None,
            "is_multi_lot": bool(primary["is_multi_lot"]) if primary else False,
            "owner": primary["owner"] if primary else None,
            "mailing_addr": primary["mailing_addr"] if primary else None,
            "situs_addr": primary["situs_addr"] if primary else None,
            "land_value": primary["land_value"] if primary else None,
            "building_value": primary["building_value"] if primary else None,
            "exempt_value": primary["exempt_value"] if primary else None,
            "total_value": primary["total_value"] if primary else None,
            "tax_amount": primary["tax_amount"] if primary else None,
            "exemptions": primary["exemptions"] if primary else None,
            "deed_ref": primary["deed_ref"] if primary else None,
            "secondary_accounts": secondary if secondary else None,
            "label_raw": item["label_raw"],
            "label_verified": item["label_verified"],
            "source_page": item["source_page"],
            "source_url": item["source_url"],
            "tax_roll_url": tax_roll["source_url"],
        }
        features.append({
            "type": "Feature",
            "properties": props,
            "geometry": mapping(mp),
        })

    # Sort deterministically by map, parcelid
    features.sort(key=lambda f: (int(f["properties"]["map"]), f["properties"]["parcelid"]))
    G.write_geojsonl(features, C.PARCELS_GEOJSONL)
    tot_ac = sum(f["properties"]["calcacres"] for f in features)
    n_linked = sum(1 for f in features if f["properties"]["tax_account"] is not None)
    print(
        f"Wrote {len(features)} features ({tot_ac:.1f} ac) -> {C.PARCELS_GEOJSONL} | "
        f"tax-roll linked: {n_linked} parcels, {len(matched_accounts)}/{tax_roll['n_accounts']} accounts",
        flush=True,
    )


if __name__ == "__main__":
    run()
