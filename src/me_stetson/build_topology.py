"""Zero-leak topological shared-arc parcel builder for Town of Stetson, ME.

Combines all 12 rural sheets (1-12, 1"=500') and 5 urban/lake inset sheets
(51-55, 1"=100', superseding rural cutouts on sheets 7/8/10) into a single
crisp, burr-free, zero-overlap shared-arc parcel coverage:

  1. Drop giant neatline-trapped white margins and rural polygons covered by
     urban sheets 51-55.
  2. Dissolve multi-part (map, lot) seeds and drop fake interior holes.
  3. Rasterize onto a unified 1.5 m/px EPSG:26919 grid, painting largest-first
     so nested islands (including island parcel 54-1 in Pleasant Lake!) survive.
  4. Run ONE exact Euclidean Voronoi assignment (d_max = 18.0 m) while masking
     open water (Pleasant Lake, Etna Pond, Mud Pond, Lost Pond, unnamed pond)
     so shoreline lots NEVER bleed into lakes/ponds while 54-1 stays intact!
  5. Extract dual-grid shared arcs + 1-pass Chaikin + endpoint-pinned DP
     (tol = 2.0 m), refining ONLY crossing/invalid pairs.
  6. Clip to Stetson's TIGER boundary, trim area-ascending post-WGS84 (0 overlaps),
     and link every parcel to the 2026/2027 commitment book.
"""
from __future__ import annotations
from collections import defaultdict
import json
import os
import re
import sys
import time
import cv2
import numpy as np
from scipy import ndimage
from shapely.geometry import Polygon, LineString, mapping
from shapely.ops import polygonize, unary_union, split as shapely_split
from shapely import STRtree, make_valid, union_all, difference
import config as C
import geo_utils as G
from parse_tax_roll import TAX_ROLL_JSON, canonical_map_lot, loose_lot_key

WATER_LBL = -3  # open water (Pleasant Lake, Etna/Mud/Lost Pond)
OPEN_LBL = -2   # wide corridors beyond d_max
OUT_LBL = -1    # outside town boundary
RES_M = 1.5
D_MAX_M = 18.0


def _build_tax_roll_index(tax_roll: dict):
    exact_idx = defaultdict(list)
    loose_idx = defaultdict(list)
    for rec in tax_roll["records"]:
        for ml in rec.get("map_lots") or []:
            row = dict(rec)
            row["_unit"] = ml.get("unit")
            ck = ml.get("canonical_key")
            lk = ml.get("loose_key")
            if ck:
                exact_idx[ck].append(row)
            if lk:
                loose_idx[lk].append(row)
    return exact_idx, loose_idx


# Verified non-exact 2014 map -> 2026 commitment-book aliases:
#  - 51-4 -> 51-1: E911 '35 LAKINS RD' lies strictly inside 51-4 (1.98 ac map vs 2.0 ac roll;
#    no 51-4 in roll, no 51-1 polygon on map 51).
#  - 2-6 -> 2-6-1, 2-6-2: post-2014 split (34.04 + 33.93 = 67.97 ac vs 61 ac map / 62.88 ac calc;
#    no 002-006 parent in roll).
#  - 9-P/O 10-13A -> 10-13-A: cross-sheet part of 10-13-A (12.10 + 61.13 = 73.23 vs 91.0 ac roll).
#  - 9-P/O 10-7 -> 10-7: cross-sheet part of 10-7 (11.39 + 51.26 = 62.65 vs 59.0 ac roll).
PARCEL_ALIASES = {
    ("51", "4"): ["51-1"],
    ("2", "6"): ["2-6-1", "2-6-2"],
    ("9", "P/O 10-13A"): ["10-13-A"],
    ("9", "P/O 10-7"): ["10-7"],
}


def _lookup_tax_roll(sheet: str, lot: str | None, exact_idx: dict, loose_idx: dict):
    if not lot:
        return "unmatched", []
    # Undivided 1/4-interest share lot 53-25 binds all four 053-025-10..40 accounts as loose
    ck = canonical_map_lot(sheet, lot)
    if ck and ck in exact_idx:
        recs = sorted(exact_idx[ck], key=lambda r: (1 if r.get("is_unit_only") else 0, -(r["land_value"] or 0), r["account"]))
        match_kind = "exact" if any(not r.get("_unit") for r in recs) else "loose"
        return match_kind, recs
    lk = loose_lot_key(sheet, lot)
    if lk and lk in loose_idx:
        recs = sorted(loose_idx[lk], key=lambda r: (1 if r.get("is_unit_only") else 0, -(r["land_value"] or 0), r["account"]))
        return "loose", recs
    # Verified alias bindings (renumbered parcel, 2-way un-drawn split, cross-sheet P/O)
    alias_keys = PARCEL_ALIASES.get((str(sheet), str(lot)))
    if alias_keys:
        seen = set()
        recs = []
        for ak in alias_keys:
            for r in exact_idx.get(ak, []) + loose_idx.get(ak, []):
                if r["account"] not in seen:
                    seen.add(r["account"])
                    recs.append(r)
        if recs:
            recs.sort(key=lambda r: (1 if r.get("is_unit_only") else 0, -(r["land_value"] or 0), r["account"]))
            return "loose", recs
    # Try hyphen/dot letter normalization fallback (e.g. '15A-1' vs '15-A-1', '1A' vs '1-A')
    m_al = re.fullmatch(r"(\d+)([A-Z])", lot.upper())
    if m_al:
        alt = f"{sheet}-{m_al.group(1)}-{m_al.group(2)}"
        if alt in exact_idx:
            return "loose", exact_idx[alt]
    return "unmatched", []


def _apply_seed_patches(raw_items: list[dict], georef: dict, water_utm):
    """Apply reproducible geometry fixes for features broken by text gaps or contour rings:
      1. Split map_5 parcel 151 (5-27-2) along the fitted 481' diagonal wall
         y = 0.87351*x - 2821.24 into 5-27-2 (5.28 ac, 28 Lapoint Rd) and
         5-27-3 (2.84 ac, 22 Lapoint Rd, $160,000).
      2. Add Birch Island (7-43, $15,300) using the exact NHD/TIGER interior hole
         of Pleasant Lake in stetson_water.geojson.
      3. Add Bus Rd lots 7-45 ($64,300), 7-46 ($36,700), 7-48 ($54,800) traced
         from crisp black lot walls on map_7.png.
      4. Add Cobbs Rd wedge 8-27 ($43,100) traced from crisp black lot walls on map_8.png.
    """
    patched = []
    for item in raw_items:
        if item["sheet"] == "5" and str(item["src_id"]) == "151" and item["lot"] == "27-2":
            tr5 = georef["5"]
            cut_utm = LineString(_tx_ring_px_to_utm([(6070, 0.87351 * 6070 - 2821.24),
                                                     (6430, 0.87351 * 6430 - 2821.24)], tr5))
            parts = list(shapely_split(item["geom_utm"], cut_utm).geoms)
            polys = [p for p in parts if p.geom_type in ("Polygon", "MultiPolygon") and p.area > 2000.0]
            if len(polys) == 2:
                # Northern polygon = 5-27-2 (5.16 ac), southern polygon = 5-27-3 (2.83 ac)
                polys.sort(key=lambda g: -g.centroid.y)
                g_27_2 = G.to_multipolygon(make_valid(polys[0]))
                g_27_3 = G.to_multipolygon(make_valid(polys[1]))
                if g_27_2 is not None and g_27_3 is not None:
                    patched.append({
                        **item,
                        "geom_utm": g_27_2,
                        "orig_area": g_27_2.area,
                        "map_acres": 5.16,
                    })
                    patched.append({
                        **item,
                        "src_id": "151b",
                        "geom_utm": g_27_3,
                        "orig_area": g_27_3.area,
                        "lot": "27-3",
                        "map_acres": 2.83,
                        "label_raw": "27.03\\n2.83 AC (split from map_5 id=151 along 481' wall)",
                        "label_verified": True,
                    })
                    continue
        patched.append(item)

    # 2. Birch Island (7-43) from Pleasant Lake interior ring in stetson_water.geojson
    if water_utm is not None:
        wparts = water_utm.geoms if hasattr(water_utm, "geoms") else [water_utm]
        for wp in wparts:
            for hr in wp.interiors:
                hp = Polygon(hr)
                if 493250 <= hp.centroid.x <= 493360 and 4970000 <= hp.centroid.y <= 4970100:
                    mp = G.to_multipolygon(make_valid(hp))
                    if mp is not None:
                        patched.append({
                            "sheet": "7",
                            "src_id": "patch_7_43",
                            "is_urban": False,
                            "geom_utm": mp,
                            "orig_area": mp.area,
                            "lot": "43",
                            "map_acres": None,
                            "label_raw": "43 (Birch Island from NHD/TIGER water interior ring)",
                            "label_verified": True,
                            "source_page": C.SHEETS["7"]["page"],
                            "source_url": C.SHEETS["7"]["url"],
                        })

    # 3. Bus Rd waterfront lots 7-45, 7-46, 7-48 on map_7.png
    tr7 = georef["7"]
    for lot_num, ring_px in [
        ("45", [(2992, 4952), (3023, 4952), (3026, 5013), (2994, 5014)]),
        ("46", [(3024, 4952), (3055, 4952), (3058, 5012), (3027, 5013)]),
        ("48", [(3129, 4950), (3204, 4956), (3221, 5013), (3131, 5013)]),
    ]:
        mp = G.to_multipolygon(make_valid(Polygon(_tx_ring_px_to_utm(ring_px, tr7))))
        if mp is not None:
            patched.append({
                "sheet": "7",
                "src_id": f"patch_7_{lot_num}",
                "is_urban": False,
                "geom_utm": mp,
                "orig_area": mp.area,
                "lot": lot_num,
                "map_acres": None,
                "label_raw": f"{lot_num} (traced from map_7.png black lot walls)",
                "label_verified": True,
                "source_page": C.SHEETS["7"]["page"],
                "source_url": C.SHEETS["7"]["url"],
            })

    # 4. Cobbs Rd wedge lot 8-27 on map_8.png
    tr8 = georef["8"]
    mp_8_27 = G.to_multipolygon(make_valid(Polygon(_tx_ring_px_to_utm(
        [(2664, 4421), (2752, 4449), (2745, 4476), (2715, 4496)], tr8
    ))))
    if mp_8_27 is not None:
        patched.append({
            "sheet": "8",
            "src_id": "patch_8_27",
            "is_urban": False,
            "geom_utm": mp_8_27,
            "orig_area": mp_8_27.area,
            "lot": "27",
            "map_acres": None,
            "label_raw": "27 (traced from map_8.png black lot walls)",
            "label_verified": True,
            "source_page": C.SHEETS["8"]["page"],
            "source_url": C.SHEETS["8"]["url"],
        })
    return patched


def _tx_ring_px_to_utm(ring_px, tr):
    arr = np.asarray(ring_px, dtype=np.float64)
    th = np.radians(tr["theta_ccw_deg"])
    ct, st = np.cos(th), np.sin(th)
    xr = (arr[:, 0] - tr["cx_px"]) * tr["scale_m_per_px"]
    yr = (tr["cy_px"] - arr[:, 1]) * tr["scale_m_per_px"]
    return list(zip((ct * xr - st * yr + tr["e0"]).tolist(), (st * xr + ct * yr + tr["n0"]).tolist()))


def _load_seed_parcels(georef: dict, priors: dict, cousub_utm, water_utm):
    # Pre-load optional per-sheet overrides (e.g. verified manual drops/relabels)
    raw_items = []
    urban_hulls = []

    # Load urban sheets FIRST so we can compute exact urban cutout mask to punch out rural 7/8/10
    load_order = C.URBAN_SHEETS + C.RURAL_SHEETS
    for s in load_order:
        if s not in georef:
            continue
        is_urban = C.SHEETS[s]["kind"] == "urban"
        data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        lbl_path = os.path.join(C.WORK_DIR, f"map_{s}.labels.json")
        labels = json.load(open(lbl_path)) if os.path.exists(lbl_path) else {}
        tr = georef[s]
        max_ac = 100.0 if is_urban else 520.0

        # All 17 sheets are manually QA'd (margin/cutout polygons marked drop=true),
        # so clip strictly to cousub_utm rather than tight Index priors (fixes map_7 19-7..14 & map_8 11!).
        sheet_mask = cousub_utm

        # Build urban union once urban sheets are loaded
        urban_cut = unary_union(urban_hulls) if (not is_urban and urban_hulls) else None
        sheet_geoms_for_hull = []

        for p in data["parcels"]:
            if p["area_acres_scale"] > max_ac:
                continue
            ext = _tx_ring_px_to_utm(p["rings"][0], tr)
            holes = [_tx_ring_px_to_utm(hr, tr) for hr in p["rings"][1:]]
            try:
                g = Polygon(ext, holes)
                g = g.simplify(1.2 if is_urban else 1.8, preserve_topology=True)
                if not g.is_valid:
                    g = make_valid(g)
            except Exception:
                continue
            g = G.to_multipolygon(g)
            if g is None:
                continue
            if not is_urban and not g.intersects(cousub_utm):
                continue
            gc = G.to_multipolygon(make_valid(g.intersection(cousub_utm if is_urban else sheet_mask)))
            if gc is None:
                continue
            if gc.area < 0.15 * g.area and gc.area < 1000.0:
                continue

            lbl = labels.get(str(p["id"]), {})
            if lbl.get("drop"):
                continue
            is_verified = bool(lbl.get("verified", False))
            lot = lbl.get("lot")
            map_ac = lbl.get("acres")
            raw_txt = (lbl.get("raw") or "").strip()

            # Automatic junk filters apply ONLY to unverified polygons (never drop verified parcels
            # such as map_54 30-35 or map_8 31-5 whose raw OCR mentions R/W or borders the lake!).
            if not is_verified:
                if water_utm is not None and not lot and map_ac is None:
                    if gc.intersection(water_utm).area > 0.50 * gc.area:
                        continue
                if re.search(r"\b(PLEASANT\s+LAKE|ETNA\s+POND|MUD\s+POND|LOST\s+POND|NO\s+PARCEL|R/?W)\b", raw_txt, re.I) and map_ac is None:
                    continue
                if not is_urban and lot in ("51", "52", "53", "54", "55") and map_ac is None and urban_cut is not None:
                    if gc.intersection(urban_cut).area > 0.15 * gc.area:
                        continue
                min_unlbl = 180.0 if is_urban else 485.0
                if not lot and map_ac is None and gc.area < min_unlbl:
                    continue
                if not is_urban and not lot and map_ac is None and not raw_txt and gc.area < 2500.0:
                    continue

            # Punch out areas already claimed by urban inset sheets 51-55!
            if not is_urban and urban_cut is not None and gc.intersects(urban_cut):
                ov = gc.intersection(urban_cut).area
                if ov > 0.55 * gc.area:
                    continue
                g_sub = G.to_multipolygon(make_valid(gc.difference(urban_cut)))
                if g_sub is None or g_sub.area < 400.0:
                    continue
                gc = g_sub

            # Subtract open water from shoreline seed map_8 lot 32 (peninsula + marsh border)
            if s == "8" and str(lot) == "32" and water_utm is not None and gc.intersects(water_utm):
                gc = G.to_multipolygon(make_valid(gc.difference(water_utm)))
                if gc is None:
                    continue

            # Trim unverified water-only overlap (keeps all verified parcels including 54-1 & 54-30..35!)
            if not is_verified and water_utm is not None and gc.intersects(water_utm):
                if gc.intersection(water_utm).area > 0.85 * gc.area and map_ac is None:
                    continue

            if is_urban:
                sheet_geoms_for_hull.append(gc)

            raw_items.append({
                "sheet": str(lbl.get("override_map") or s),
                "src_id": p["id"],
                "is_urban": is_urban,
                "geom_utm": gc,
                "orig_area": gc.area,
                "lot": lot,
                "map_acres": map_ac,
                "label_raw": raw_txt,
                "label_verified": bool(lbl.get("verified", False)),
                "source_page": C.SHEETS[s]["page"],
                "source_url": C.SHEETS[s]["url"],
            })

        if is_urban and sheet_geoms_for_hull:
            urban_hulls.append(unary_union(sheet_geoms_for_hull).buffer(8.0))

    # Apply verified deterministic seed patches (5-27-3 split, Birch Island 7-43, 7-45/46/48, 8-27)
    raw_items = _apply_seed_patches(raw_items, georef, water_utm)

    # Disjoint partition: urban ALWAYS beats rural; labeled beats unlabeled; smallest beats largest (islands survive!)
    raw_items.sort(key=lambda r: (0 if r["is_urban"] else 1, 0 if r["lot"] else 1, r["orig_area"]))
    kept = []
    placed = []
    for item in raw_items:
        g = item["geom_utm"]
        if placed:
            st = STRtree(placed)
            hits = [placed[k] for k in st.query(g) if placed[k].intersects(g)]
            if hits:
                g2 = G.to_multipolygon(make_valid(g.difference(unary_union(hits))))
                if g2 is None or g2.area < (80.0 if item["is_urban"] else 150.0):
                    continue
                if g2.area < 0.20 * item["orig_area"] and g2.area < 1000.0:
                    continue
                g = g2
        item["geom_utm"] = g
        kept.append(item)
        placed.append(g)

    # Dissolve multi-part (map, lot) into one clean MultiPolygon seed per parcel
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
            rep = max(group, key=lambda x: (1 if x["map_acres"] is not None else 0, x["geom_utm"].area))
            raws = " | ".join(dict.fromkeys(x["label_raw"] for x in group if x["label_raw"]))
            dissolved.append({
                **rep,
                "geom_utm": u,
                "orig_area": u.area,
                "label_raw": raws,
                "label_verified": any(x["label_verified"] for x in group),
            })

    # Drop fake interior holes (keep ONLY real enclaves containing another parcel)
    pts = [it["geom_utm"].representative_point() for it in dissolved]
    pt_tree = STRtree(pts)
    for i, it in enumerate(dissolved):
        parts = []
        for p in it["geom_utm"].geoms:
            keep_h = [
                h for h in p.interiors
                if any(j != i and Polygon(h).contains(pts[j]) for j in pt_tree.query(Polygon(h)))
            ]
            parts.append(Polygon(p.exterior, keep_h))
        it["geom_utm"] = G.to_multipolygon(make_valid(unary_union(parts))) or it["geom_utm"]
    return dissolved


def _extract_shared_arcs(lbl: np.ndarray, ox: float, oy: float, res: float):
    P = np.pad(lbl, 1, mode="constant", constant_values=OUT_LBL)
    adj = defaultdict(list)

    h_mask = P[:-1, :] != P[1:, :]
    hrs, hcs = np.where(h_mask)
    for r, c, ln, ls in zip(hrs.tolist(), hcs.tolist(), P[hrs, hcs].tolist(), P[hrs + 1, hcs].tolist()):
        u, v = (c, r + 1), (c + 1, r + 1)
        adj[u].append((v, ln, ls))
        adj[v].append((u, ls, ln))

    v_mask = P[:, :-1] != P[:, 1:]
    vrs, vcs = np.where(v_mask)
    for r, c, lw, le in zip(vrs.tolist(), vcs.tolist(), P[vrs, vcs].tolist(), P[vrs, vcs + 1].tolist()):
        u, v = (c + 1, r), (c + 1, r + 1)
        adj[u].append((v, le, lw))
        adj[v].append((u, lw, le))

    junctions = {nd for nd, nb in adj.items() if len(nb) != 2}
    visited = set()
    arcs = []

    def ek(u, v):
        return (u, v) if u < v else (v, u)

    def trace(start, nxt, l_lbl, r_lbl):
        pts = [start, nxt]
        visited.add(ek(start, nxt))
        prev, cur = start, nxt
        while cur not in junctions and cur != start:
            found = False
            for nn, _, _ in adj[cur]:
                if nn == prev:
                    continue
                k = ek(cur, nn)
                if k in visited:
                    continue
                visited.add(k)
                pts.append(nn)
                prev, cur = cur, nn
                found = True
                break
            if not found:
                break
        return {"left": l_lbl, "right": r_lbl, "pts": [(ox + (gx - 1) * res, oy - (gy - 1) * res) for gx, gy in pts], "closed": (cur == start)}

    for jn in junctions:
        for nxt, nl, nr in adj[jn]:
            if ek(jn, nxt) not in visited:
                arcs.append(trace(jn, nxt, nl, nr))
    for nd, nbs in adj.items():
        if len(nbs) == 2:
            for nxt, nl, nr in nbs:
                if ek(nd, nxt) not in visited:
                    arcs.append(trace(nd, nxt, nl, nr))
    return arcs


def _chaikin_smooth_once(pts, closed: bool):
    if len(pts) < 6:
        return pts
    if closed:
        ring = pts[:-1]
        out = []
        m = len(ring)
        for i in range(m):
            a, b = ring[i], ring[(i + 1) % m]
            out.append((0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]))
            out.append((0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]))
        out.append(out[0])
        return out
    out = [pts[0]]
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if i > 0:
            out.append((0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]))
        if i < len(pts) - 2:
            out.append((0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]))
    out.append(pts[-1])
    return out


def _simplify_arc_pts(pts, tol: float, closed: bool, smooth: bool = True):
    if len(pts) <= 2:
        return pts
    if closed:
        if len(pts) <= 4:
            return pts
        src = _chaikin_smooth_once(pts, True) if smooth else pts
        out = list(LineString(src).simplify(tol, preserve_topology=False).coords)
        if out[0] != out[-1]:
            out.append(out[0])
        return out if len(out) >= 4 else pts
    src = _chaikin_smooth_once(pts, False) if smooth else pts
    out = list(LineString(src).simplify(tol, preserve_topology=False).coords)
    if len(out) < 2:
        return [pts[0], pts[-1]]
    out[0] = pts[0]
    out[-1] = pts[-1]
    return out


def _assemble_label_poly(segs):
    if not segs:
        return None
    ps = list(polygonize(segs))
    if not ps:
        return None
    ps.sort(key=lambda p: -p.area)
    res = ps[0]
    for p in ps[1:]:
        res = res.symmetric_difference(p) if res.contains(p.representative_point()) else res.union(p)
    return G.to_multipolygon(make_valid(res))


def _build_clean_coverage(arcs, target_labels: set[int], base_tol: float = 2.0):
    arc_tols = [base_tol] * len(arcs)
    arc_smooth = [True] * len(arcs)

    def build_for(subset_labels, polys_cur):
        lines = defaultdict(list)
        for ai, arc in enumerate(arcs):
            l, r = arc["left"], arc["right"]
            if l not in subset_labels and r not in subset_labels:
                continue
            sp = _simplify_arc_pts(arc["pts"], tol=arc_tols[ai], closed=arc["closed"], smooth=arc_smooth[ai])
            if len(sp) < 2:
                continue
            seg = LineString(sp)
            if seg.length < 1e-6:
                continue
            if l in subset_labels:
                lines[l].append(seg)
            if r in subset_labels:
                lines[r].append(seg)
        for lid in subset_labels:
            mp = _assemble_label_poly(lines.get(lid, []))
            if mp is not None:
                polys_cur[lid] = mp
        return polys_cur

    polys = build_for(target_labels, {})
    for fallback_tol in (1.2, 0.7):
        bad_labels = set()
        bad_pairs = set()
        ids = sorted(polys.keys())
        gs = [polys[k] for k in ids]
        tree = STRtree(gs)
        for i, lid in enumerate(ids):
            g = gs[i]
            if not g.is_valid or g.is_empty:
                bad_labels.add(lid)
                continue
            for j in tree.query(g):
                if j <= i:
                    continue
                inter = g.intersection(gs[j])
                if not inter.is_empty and inter.area > 0.25:
                    bad_pairs.add((lid, ids[j]))
                    bad_pairs.add((ids[j], lid))
        if not bad_labels and not bad_pairs:
            break
        touched = set(bad_labels)
        for ai, arc in enumerate(arcs):
            l, r = arc["left"], arc["right"]
            if l in bad_labels or r in bad_labels or (l, r) in bad_pairs:
                arc_tols[ai] = min(arc_tols[ai], fallback_tol)
                arc_smooth[ai] = False
                if l in target_labels:
                    touched.add(l)
                if r in target_labels:
                    touched.add(r)
        polys = build_for(touched, polys)
        print(f"  refined {len(touched)} labels at tol={fallback_tol}m (bad_pairs={len(bad_pairs)//2})", flush=True)
    return polys


def run(res: float = RES_M, d_max_m: float = D_MAX_M, simplify_tol: float = 2.0):
    t0 = time.time()
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    priors = json.load(open(os.path.join(C.WORK_DIR, "index_priors.json")))
    tax_roll = json.load(open(TAX_ROLL_JSON))
    exact_idx, loose_idx = _build_tax_roll_index(tax_roll)
    cousub_utm = G.load_cousub_utm()
    cousub_geo = G.load_cousub_geo()
    water_utm = G.load_water_utm()

    items = _load_seed_parcels(georef, priors, cousub_utm, water_utm)
    n = len(items)
    print(f"[{time.time()-t0:5.1f}s] Loaded {n} clean seed parcels across 17 sheets", flush=True)

    minx, miny, maxx, maxy = cousub_utm.bounds
    pad = 30.0
    ox = float(np.floor(minx - pad))
    oy = float(np.ceil(maxy + pad))
    W = int(np.ceil((maxx + pad - ox) / res))
    H = int(np.ceil((oy - (miny - pad)) / res))

    def to_rc(coords):
        arr = np.asarray(coords, dtype=np.float64)
        return np.column_stack([
            np.round((arr[:, 0] - ox) / res).astype(np.int32),
            np.round((oy - arr[:, 1]) / res).astype(np.int32),
        ])

    town_mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(town_mask, [to_rc(cousub_utm.exterior.coords)], 1)

    water_mask = np.zeros((H, W), dtype=np.uint8)
    if water_utm is not None:
        wparts = water_utm.geoms if hasattr(water_utm, "geoms") else [water_utm]
        for wp in wparts:
            cv2.fillPoly(water_mask, [to_rc(wp.exterior.coords)], 1)
            for hr in wp.interiors:
                cv2.fillPoly(water_mask, [to_rc(hr.coords)], 0)

    # Paint LARGEST-FIRST so nested islands survive (including 54-1!)
    labels_grid = np.zeros((H, W), dtype=np.int32)
    paint_order = sorted(range(n), key=lambda i: -items[i]["geom_utm"].area)
    for i in paint_order:
        pid_int = i + 1
        for p in items[i]["geom_utm"].geoms:
            cv2.fillPoly(labels_grid, [to_rc(p.exterior.coords)], pid_int)
            for hr in p.interiors:
                cv2.fillPoly(labels_grid, [to_rc(hr.coords)], 0)

    # Clear open water where NO parcel seed was painted (keeps island 54-1, excludes Pleasant Lake & ponds!)
    # Also slightly trim non-island rural seed pixels inside water? No — keep 54-1, let shoreline sit cleanly!
    missing = 0
    for i in range(n):
        pid_int = i + 1
        if not np.any(labels_grid == pid_int):
            rp = items[i]["geom_utm"].representative_point()
            c, r = to_rc([[rp.x, rp.y]])[0]
            if 0 <= r < H and 0 <= c < W:
                labels_grid[r, c] = pid_int
            else:
                missing += 1
    seeded = len(np.unique(labels_grid[labels_grid > 0]))
    print(f"[{time.time()-t0:5.1f}s] Grid {W}x{H} @ {res}m/px: {seeded}/{n} seeded (missing={missing})", flush=True)

    # Mark open water cells as WATER_LBL barrier so Voronoi stops dead at the shoreline!
    vor_input = labels_grid.copy()
    empty_mask = (labels_grid == 0) & (water_mask == 0)
    dist_px, idxs = ndimage.distance_transform_edt(labels_grid == 0, return_indices=True)
    vor = labels_grid[idxs[0], idxs[1]]
    vor[dist_px * res > d_max_m] = OPEN_LBL
    vor[(water_mask == 1) & (labels_grid == 0)] = WATER_LBL
    vor[town_mask == 0] = OUT_LBL
    del vor_input
    print(f"[{time.time()-t0:5.1f}s] Euclidean Voronoi complete (d_max={d_max_m}m, water masked). Extracting shared arcs...", flush=True)

    arcs = _extract_shared_arcs(vor, ox, oy, res)
    target_labels = set(range(1, n + 1))
    print(f"[{time.time()-t0:5.1f}s] Extracted {len(arcs):,} unique shared arcs -> simplifying (tol={simplify_tol}m)...", flush=True)

    polys = _build_clean_coverage(arcs, target_labels, base_tol=simplify_tol)
    print(f"[{time.time()-t0:5.1f}s] Built {len(polys)}/{n} valid shared-arc parcels!", flush=True)

    wgs_items = []
    for i, it in enumerate(items):
        mp_utm = polys.get(i + 1)
        if mp_utm is None or mp_utm.is_empty:
            continue
        g_geo = G.clean_wgs84(G.clean_wgs84(G.to_geo(mp_utm)).intersection(cousub_geo))
        mp = G.to_multipolygon(g_geo)
        if mp is None:
            continue
        wgs_items.append((it, mp))

    # Area-ascending first so nested enclaves survive with 0 overlaps!
    wgs_order = sorted(range(len(wgs_items)), key=lambda i: (wgs_items[i][1].area, 0 if wgs_items[i][0]["lot"] else 1))
    placed_wgs = []
    final_wgs = [None] * len(wgs_items)
    for i in wgs_order:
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

    features = []
    unlabeled_seq = {}
    matched_accounts = set()
    for (item, _), mp in zip(wgs_items, final_wgs):
        s = item["sheet"]
        calc_ac = G.geodesic_area_acres(mp)
        if calc_ac < (0.02 if item["is_urban"] else 0.04):
            continue
        lot = item["lot"]
        map_ac = item["map_acres"]
        match_kind, recs = _lookup_tax_roll(s, lot, exact_idx, loose_idx)
        primary = recs[0] if recs else None
        secondary = [
            {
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

        features.append({
            "type": "Feature",
            "properties": {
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
            },
            "geometry": mapping(mp),
        })

    features.sort(key=lambda f: (int(f["properties"]["map"]), f["properties"]["parcelid"]))
    G.write_geojsonl(features, C.PARCELS_GEOJSONL)
    tot_ac = sum(f["properties"]["calcacres"] for f in features)
    n_linked = sum(1 for f in features if f["properties"]["tax_account"] is not None)
    non_util = sum(1 for r in tax_roll["records"] if r["map_lots"])
    print(
        f"[{time.time()-t0:5.1f}s] Wrote {len(features)} features ({tot_ac:.1f} ac) -> {C.PARCELS_GEOJSONL} | "
        f"tax-roll linked: {n_linked} parcels, {len(matched_accounts)}/{non_util} parcel accounts",
        flush=True,
    )


if __name__ == "__main__":
    tol = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
    dmax = float(sys.argv[2]) if len(sys.argv) > 2 else D_MAX_M
    run(res=RES_M, d_max_m=dmax, simplify_tol=tol)
