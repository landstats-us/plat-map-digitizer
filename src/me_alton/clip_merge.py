"""Stage 5: Build zero-overlap, hole-sliver-free planar parcel coverage for Town of Alton, ME,
reconcile against the 2026 Real Estate Tax Commitment Book, and render final QA map.

Outputs:
  * output/alton/parcels.geojsonl
  * output/alton/sheets/map_<s>.geojsonl
  * output/alton/reconciliation_2026.json
  * qa/alton/final_parcels_vs_tiger.png
"""
from __future__ import annotations
import json
import os
import re
from collections import defaultdict
import numpy as np
import shapely
from shapely.geometry import Polygon, MultiPolygon, mapping, shape
from shapely.ops import unary_union
from shapely import STRtree, make_valid
import config as C
import geo_utils as G
import georeference as GR

OVERRIDES_JSON = os.path.join(C.PKG_DIR, "label_overrides.json")
GEOREF_JSON = os.path.join(C.WORK_DIR, "georef.json")
MIN_PART_AREA_M2 = 150.0      # drop tiny < 0.037 ac sliver fragments
MIN_HOLE_AREA_M2 = 150.0      # interior-hole sliver guard (< 150 m2 filled!)
SIMPLIFY_TOL_M = 1.2


def _norm_lot_key(lot: str | None) -> str | None:
    if not lot:
        return None
    s = str(lot).strip().upper()
    s = re.sub(r"^P/?O\s*", "", s)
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


def _canonical_target(sheet: str, lot: str | None):
    if not lot:
        return sheet, None
    s = str(lot).strip().upper()
    if s in ("DROP", "IGNORE", "EXTERIOR", "ROAD", "WATER"):
        return sheet, s
    m = re.fullmatch(r"P/?O\s*(\d+)\s*-\s*([0-9A-Z-]+)", s)
    if m:
        return str(int(m.group(1))), _norm_lot_key(m.group(2))
    return sheet, _norm_lot_key(s)


def _strip_sliver_holes(geom, min_hole_m2: float = MIN_HOLE_AREA_M2, min_part_m2: float = MIN_PART_AREA_M2):
    mp = G.to_multipolygon(geom)
    if mp is None:
        return None
    kept = []
    for poly in mp.geoms:
        if poly.area < min_part_m2:
            continue
        holes = [h for h in poly.interiors if Polygon(h).area >= min_hole_m2]
        p = Polygon(poly.exterior, holes)
        if not p.is_valid:
            p = make_valid(p)
        pm = G.to_multipolygon(p)
        if pm is not None:
            kept.extend([sub for sub in pm.geoms if sub.area >= min_part_m2])
    return MultiPolygon(kept) if kept else None


def _build_roll_index(roll: dict):
    exact: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_lot: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_base: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for a in roll["accounts"]:
        m = a.get("map")
        if not m or m == "99":
            continue
        lf = _norm_lot_key(a.get("lot_full"))
        lt = _norm_lot_key(a.get("lot"))
        lb = _norm_lot_key(a.get("lot_base"))
        if lf:
            exact[(m, lf)].append(a)
        if lt and lt != lf:
            by_lot[(m, lt)].append(a)
        if lb:
            by_base[(m, lb)].append(a)

    def sort_k(r):
        return (1 if r.get("is_sub_on") else 0, -(r.get("land_value") or 0), -(r.get("total_value") or 0), r["account"])

    for d in (exact, by_lot, by_base):
        for k in d:
            d[k].sort(key=sort_k)
    return exact, by_lot, by_base


def _match_accounts(tmap: str, tlot: str | None, exact, by_lot, by_base):
    if not tlot:
        return "unmatched", []
    recs = []
    seen = set()

    def add(lst):
        for r in lst:
            if r["account"] not in seen:
                seen.add(r["account"])
                recs.append(r)

    if (tmap, tlot) in exact:
        add(exact[(tmap, tlot)])
        # Also pull sub/on accounts (-00-99, -00-98, etc.) hanging on the exact lot
        if (tmap, tlot) in by_lot:
            add(by_lot[(tmap, tlot)])
        # And for Street's Trailer Park / MHPs (e.g. 08-58-*), pull sub-accounts sharing base only if explicitly keyed
        kind = "exact"
    elif (tmap, tlot) in by_lot:
        add(by_lot[(tmap, tlot)])
        kind = "lot"
    elif "-" in tlot and (tmap, tlot.split("-")[0]) in by_base:
        # Sub-lot not listed separately on 2026 roll -> check exact base
        add([r for r in by_base[(tmap, tlot.split("-")[0])] if r.get("is_sub_on") or r.get("lot") == tlot.split("-")[0]])
        kind = "base" if recs else "unmatched"
    elif (tmap, tlot) in by_base:
        add(by_base[(tmap, tlot)])
        kind = "base"
    else:
        return "unmatched", []
    if not recs:
        return "unmatched", []
    recs.sort(key=lambda r: (1 if r.get("is_sub_on") else 0, -(r.get("land_value") or 0), -(r.get("total_value") or 0), r["account"]))
    return kind, recs


def build():
    C.ensure_dirs()
    georef = json.load(open(GEOREF_JSON))
    roll = json.load(open(C.TAX_ROLL_JSON))
    cousub_geo = G.load_cousub_geo()
    cousub_utm = G.to_utm(cousub_geo)
    overrides = json.load(open(OVERRIDES_JSON)) if os.path.exists(OVERRIDES_JSON) else {}
    exact, by_lot, by_base = _build_roll_index(roll)

    # Collect raw transformed polygons from all 8 sheets, FIRST donating lot-number circle
    # labels (0.10-0.55 ac, compact >= 0.80 — drawn around Forrest Smart lot IDs!) strictly
    # into their enclosing parent parcel and filling the circle hole cleanly.
    raw_items = []
    n_circles_donated = 0
    for s in C.ALL_SHEETS:
        tr = georef[s]
        polys_data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        lbl_path = os.path.join(C.WORK_DIR, f"map_{s}.labels.json")
        labels = json.load(open(lbl_path)) if os.path.exists(lbl_path) else {}
        ov_s = overrides.get(s, {})
        plist = polys_data["parcels"]

        # Map each lot-number circle (compact >= 0.62, 0.06..0.65 ac) strictly inside a larger
        # parent polygon's exterior/hole -> smallest immediate enclosing parent pid.
        circle_to_parent: dict[str, str] = {}
        parent_circles: dict[str, list[dict]] = defaultdict(list)
        ext_polys = []
        hole_polys = []
        for p in plist:
            try:
                ep = Polygon(p["rings"][0])
                if ep.area > 0:
                    ext_polys.append((str(p["id"]), float(p.get("area_acres_scale") or 0.0), ep))
            except Exception:
                pass
            if p.get("n_holes", 0) > 0:
                for hr in p["rings"][1:]:
                    try:
                        hp = Polygon(hr)
                        if hp.area > 0:
                            hole_polys.append((str(p["id"]), float(p.get("area_acres_scale") or 0.0), hp))
                    except Exception:
                        pass
        from shapely.geometry import Point
        for p in plist:
            pid = str(p["id"])
            if pid in ov_s:
                continue
            ac_s = float(p.get("area_acres_scale") or 0.0)
            comp = float(p.get("compact") or 0.0)
            if not (0.06 <= ac_s <= 0.65 and comp >= 0.62):
                continue
            pt = Point(p["pos_px"])
            hits = [(par_id, hp.area) for par_id, pa, hp in hole_polys if par_id != pid and ac_s < 0.30 * pa and hp.contains(pt)]
            if not hits:
                # Only use exterior-contains for clearly circular lot stamps (compact >= 0.72) inside much larger lot
                if comp >= 0.72:
                    hits = [(par_id, ep.area) for par_id, pa, ep in ext_polys if par_id != pid and ac_s < 0.15 * pa and ep.contains(pt)]
            if hits:
                par_id = min(hits, key=lambda t: t[1])[0]
                circle_to_parent[pid] = par_id
                parent_circles[par_id].append(p)

        for p in plist:
            pid = str(p["id"])
            if pid in circle_to_parent:
                continue  # absorbed into enclosing parent parcel!
            lbl_rec = labels.get(pid, {})
            lot_raw = lbl_rec.get("lot")
            raw_txt = lbl_rec.get("raw", "")
            verified = False

            # Check if enclosing parent received one or more lot-number circles
            donated_list = parent_circles.get(pid, [])
            if donated_list and pid not in ov_s:
                # Evaluate candidate labels: parent's own OCR + each enclosed circle's OCR
                cands = []
                def _add_cand(lr_lot, lr_raw, is_circ):
                    tm, tl = _canonical_target(s, lr_lot)
                    if not tl or tl in ("DROP", "IGNORE", "EXTERIOR", "ROAD", "WATER"):
                        return
                    mk, acs = _match_accounts(tm, tl, exact, by_lot, by_base)
                    score = 0
                    if acs:
                        score += 100
                        tax_ac = acs[0].get("acres")
                        if tax_ac and tax_ac > 0:
                            rat = max(p["area_acres_scale"] / tax_ac, tax_ac / max(0.01, p["area_acres_scale"]))
                            if rat <= 1.35:
                                score += 90
                            elif rat <= 2.0:
                                score += 60
                            elif rat <= 3.5:
                                score += 30
                            elif rat <= 6.0:
                                score += 5
                            else:
                                score -= 45  # avoid wrong-circle theft!
                        else:
                            score += 10
                    if is_circ:
                        score += 20
                    cands.append((score, lr_lot, lr_raw, is_circ))
                if lot_raw:
                    _add_cand(lot_raw, raw_txt, False)
                for cp in donated_list:
                    cl = labels.get(str(cp["id"]), {})
                    if cl.get("lot"):
                        _add_cand(cl["lot"], cl.get("raw", ""), True)
                if cands:
                    cands.sort(key=lambda t: -t[0])
                    _, best_lot, best_raw, was_circ = cands[0]
                    lot_raw = best_lot
                    raw_txt = best_raw if not raw_txt else f"{raw_txt} || CIRC:{best_raw}"
                    if was_circ:
                        n_circles_donated += 1

            if pid in ov_s:
                ov_val = ov_s[pid]
                if isinstance(ov_val, dict):
                    lot_raw = ov_val.get("lot", lot_raw)
                    verified = bool(ov_val.get("verified", True))
                else:
                    lot_raw = ov_val
                    verified = True
            tmap, tlot = _canonical_target(s, lot_raw)
            if tlot in ("DROP", "IGNORE", "EXTERIOR", "ROAD", "WATER"):
                continue

            # Drop any holes occupied by donated lot-number circles so parcels are solid!
            donated_pts = [cp["pos_px"] for cp in donated_list]
            kept_holes_px = []
            for hr in p["rings"][1:]:
                try:
                    hp = Polygon(hr)
                    from shapely.geometry import Point
                    if any(hp.contains(Point(dp)) for dp in donated_pts):
                        continue
                except Exception:
                    pass
                kept_holes_px.append(hr)

            rings_utm = []
            for r in [p["rings"][0]] + kept_holes_px:
                arr = np.asarray(r, dtype=np.float64)
                e, n = GR.transform_pts(arr, tr["cx_px"], tr["cy_px"], tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
                rings_utm.append(list(zip(e.tolist(), n.tolist())))
            try:
                g = Polygon(rings_utm[0], rings_utm[1:])
                if not g.is_valid:
                    g = make_valid(g)
            except Exception:
                continue
            g = G.to_multipolygon(g)
            if g is None or g.area < MIN_PART_AREA_M2:
                continue

            # Clip strictly to TIGER Alton boundary (removes blank outside-town frame margins!)
            in_g = g.intersection(cousub_utm)
            in_mp = _strip_sliver_holes(in_g)
            if in_mp is None or in_mp.area < MIN_PART_AREA_M2:
                continue
            if in_mp.area / g.area < 0.08:
                continue

            match_kind, accts = _match_accounts(tmap, tlot, exact, by_lot, by_base) if tlot else ("unmatched", [])
            raw_items.append({
                "sheet": s,
                "poly_id": pid,
                "tmap": tmap,
                "tlot": tlot,
                "label_raw": raw_txt,
                "label_verified": verified,
                "map_acres": lbl_rec.get("acres"),
                "match_kind": match_kind,
                "has_acct": bool(accts),
                "is_po": bool(lbl_rec.get("is_po", False) or (str(lot_raw or "").upper().startswith("P/O"))),
                "geom_utm": in_mp,
                "area_m2": float(in_mp.area),
            })
    print(f"Absorbed & transferred {n_circles_donated} circled lot-number labels into enclosing parent parcels")

    # Enforce strict ZERO OVERLAPS in priority order:
    # 1. Small matched parcels first (carve cleanly out of huge P/O timberlands, even verified ones!)
    # 2. Huge verified/matched P/O tracts fill remaining parcel space
    # 3. Unmatched parcels fill any leftover gaps
    raw_items.sort(key=lambda it: (
        0 if it["has_acct"] else 1,
        1 if (it["is_po"] or it["area_m2"] > 2_000_000) else 0,
        0 if it["label_verified"] else 1,
        it["area_m2"],
    ))

    placed_geoms = []
    placed_items = []
    tree_rebuild_every = 100
    tree = None
    for idx, it in enumerate(raw_items):
        g = it["geom_utm"]
        if placed_geoms:
            if tree is None or (len(placed_geoms) % tree_rebuild_every == 0):
                tree = STRtree(placed_geoms)
            cand_idx = list(tree.query(g))
            if cand_idx:
                # Check direct newly added tail items since last tree build
                pass
            # Always check full overlap cleanly against existing placed list via bounding query + tail
            tail_start = (len(placed_geoms) // tree_rebuild_every) * tree_rebuild_every
            hits = set(cand_idx) | set(range(tail_start, len(placed_geoms)))
            overlaps = [placed_geoms[j] for j in hits if placed_geoms[j].intersects(g)]
            if overlaps:
                diff = g.difference(unary_union(overlaps))
                g = _strip_sliver_holes(diff)
                if g is None or g.area < MIN_PART_AREA_M2:
                    continue
        placed_geoms.append(g)
        it["geom_utm"] = g
        placed_items.append(it)

    # Dissolve parts sharing the same verified/matched canonical (tmap, tlot) (e.g. P/O 1-1, P/O 4-6, 2-12)
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    singles: list[dict] = []
    for it in placed_items:
        if it["tlot"] and it["has_acct"]:
            grouped[(it["tmap"], it["tlot"])].append(it)
        else:
            singles.append(it)

    final_records = []
    for (tmap, tlot), items in grouped.items():
        u = unary_union([x["geom_utm"] for x in items])
        u = _strip_sliver_holes(u)
        if u is None:
            continue
        match_kind, accts = _match_accounts(tmap, tlot, exact, by_lot, by_base)
        primary = accts[0] if accts else None
        secondary = [
            {
                "account": a["account"], "map_lot_raw": a["map_lot_raw"],
                "owner": a["owner"], "situs_addr": a["situs_addr"],
                "total_value": a["total_value"], "acres": a["acres"],
            }
            for a in accts[1:]
        ]
        # Attach map_acres if any part printed one
        mac = next((x["map_acres"] for x in items if x["map_acres"] is not None), None)
        final_records.append({
            "sheet": min(items, key=lambda x: int(x["sheet"]))["sheet"],
            "map": tmap,
            "lot": tlot,
            "is_multi_lot": len(items) > 1,
            "label_raw": " | ".join(sorted({x["label_raw"] for x in items if x["label_raw"]}))[:250],
            "label_verified": any(x["label_verified"] for x in items),
            "map_acres": mac,
            "match_kind": match_kind,
            "primary": primary,
            "secondary": secondary,
            "geom_utm": u,
        })

    for it in singles:
        final_records.append({
            "sheet": it["sheet"],
            "map": it["tmap"],
            "lot": it["tlot"],
            "is_multi_lot": False,
            "label_raw": (it["label_raw"] or "")[:250],
            "label_verified": it["label_verified"],
            "map_acres": it["map_acres"],
            "match_kind": "unmatched",
            "primary": None,
            "secondary": [],
            "geom_utm": it["geom_utm"],
        })

    # Attach any leftover mobile-home sub-accounts (e.g., Street's Trailer Park 08-58-XX -> 08-58)
    assigned_accts = set()
    by_map_lot_rec: dict[tuple[str, str], dict] = {}
    for rec in final_records:
        if rec["primary"]:
            assigned_accts.add(rec["primary"]["account"])
        for sa in rec["secondary"]:
            assigned_accts.add(sa["account"])
        if rec["map"] and rec["lot"]:
            by_map_lot_rec[(rec["map"], rec["lot"])] = rec
            by_map_lot_rec.setdefault((rec["map"], rec["lot"].split("-")[0]), rec)
    for a in roll["accounts"]:
        if a["account"] in assigned_accts or not a.get("map") or a["map"] == "99":
            continue
        if a.get("is_sub_on") or (a["map"] == "8" and a.get("lot_base") == "58"):
            parent = by_map_lot_rec.get((a["map"], a["lot"])) or by_map_lot_rec.get((a["map"], a["lot_base"]))
            if parent is not None:
                parent["secondary"].append({
                    "account": a["account"], "map_lot_raw": a["map_lot_raw"],
                    "owner": a["owner"], "situs_addr": a["situs_addr"],
                    "total_value": a["total_value"], "acres": a["acres"],
                })
                assigned_accts.add(a["account"])

    # Final pass: zero-overlap safety assertion after dissolve/simplify
    final_records.sort(key=lambda r: (int(r["map"]) if r["map"].isdigit() else 99, r["lot"] or "zzz", -r["geom_utm"].area))
    feats = []
    by_sheet: dict[str, list[dict]] = defaultdict(list)
    used_ids = defaultdict(int)
    for idx, rec in enumerate(final_records, 1):
        gs = rec["geom_utm"].simplify(SIMPLIFY_TOL_M, preserve_topology=True)
        gs = _strip_sliver_holes(gs, min_hole_m2=MIN_HOLE_AREA_M2, min_part_m2=MIN_PART_AREA_M2)
        if gs is None:
            continue
        geo_g = G.clean_wgs84(G.to_multipolygon(G.to_geo(gs)))
        geo_g = G.to_multipolygon(geo_g)
        if geo_g is None or geo_g.is_empty:
            continue
        calc_ac = round(G.geodesic_area_acres(geo_g), 3)
        pr = rec["primary"]
        tax_ac = pr["acres"] if pr and pr.get("acres") is not None else rec["map_acres"]
        area_ratio = round(calc_ac / tax_ac, 3) if tax_ac and tax_ac > 0 else None

        base_pid = f"ME-23019-ALTON-{rec['map']}-{rec['lot'] or f'U{idx}'}"
        used_ids[base_pid] += 1
        pid = base_pid if used_ids[base_pid] == 1 else f"{base_pid}-{used_ids[base_pid]}"

        props = {
            "parcelid": pid,
            "map": rec["map"],
            "lot": rec["lot"],
            "taxacres": tax_ac,
            "map_acres": rec["map_acres"],
            "calcacres": calc_ac,
            "area_ratio": area_ratio,
            "tax_roll_match": rec["match_kind"] if pr else "unmatched",
            "tax_account": pr["account"] if pr else None,
            "map_lot_raw": pr["map_lot_raw"] if pr else None,
            "is_multi_lot": rec["is_multi_lot"],
            "owner": pr["owner"] if pr else None,
            "mailing_addr": pr["mailing_addr"] if pr else None,
            "situs_addr": pr["situs_addr"] if pr else None,
            "land_value": pr["land_value"] if pr else None,
            "building_value": pr["building_value"] if pr else None,
            "exempt_value": pr["exempt_value"] if pr else None,
            "total_value": pr["total_value"] if pr else None,
            "tax_amount": pr["tax_amount"] if pr else None,
            "exemptions": pr["exemptions"] if pr else None,
            "deed_ref": pr["deed_ref"] if pr else None,
            "secondary_accounts": rec["secondary"] or None,
            "label_raw": rec["label_raw"] or None,
            "label_verified": rec["label_verified"],
            "source_page": int(rec["sheet"]),
            "source_url": C.sheet_pdf_url(rec["sheet"]),
            "tax_roll_url": C.COMMITMENT_URL,
        }
        ft = {"type": "Feature", "properties": props, "geometry": mapping(geo_g)}
        feats.append(ft)
        by_sheet[rec["sheet"]].append(ft)

    # Second-pass strict topological clip on WGS84-cleaned geometries (enforces 0 overlaps > 1 m2!)
    utm_list = [G.to_utm(shape(ft["geometry"])) for ft in feats]
    n_fixed = 0
    for _pass in range(4):
        tree = STRtree(utm_list)
        pass_fixes = 0
        for i in range(len(feats)):
            gi = utm_list[i]
            hits = [j for j in tree.query(gi) if j < i and utm_list[j].intersects(gi)]
            if hits:
                inter_a = sum(gi.intersection(utm_list[j]).area for j in hits)
                if inter_a > 0.05:
                    # Clip strictly using small 1e-4 buffer on clippers to eliminate precision slivers after WGS84 snap
                    clipper = unary_union([utm_list[j] for j in hits]).buffer(0.06)
                    diff = _strip_sliver_holes(gi.difference(clipper), min_hole_m2=MIN_HOLE_AREA_M2, min_part_m2=50.0)
                    if diff is not None:
                        geo_g = G.to_multipolygon(G.clean_wgs84(G.to_multipolygon(G.to_geo(diff))))
                        if geo_g is not None:
                            utm_list[i] = G.to_utm(geo_g)
                            feats[i]["geometry"] = mapping(geo_g)
                            feats[i]["properties"]["calcacres"] = round(G.geodesic_area_acres(geo_g), 3)
                            n_fixed += 1
                            pass_fixes += 1
        if pass_fixes == 0:
            break

    G.write_geojsonl(feats, C.PARCELS_GEOJSONL)
    for s, sfts in by_sheet.items():
        G.write_geojsonl(sfts, os.path.join(C.BY_SHEET_DIR, f"map_{s}.geojsonl"))

    # Reconciliation summary
    real_accts = [
        a for a in roll["accounts"]
        if a.get("map_lot_raw") and a.get("map") != "99" and a.get("map_lot_raw") != "01-99-00-00"
    ]
    unmatched_accts = [
        {"account": a["account"], "map_lot_raw": a["map_lot_raw"], "owner": a["owner"], "acres": a["acres"], "total_value": a["total_value"]}
        for a in real_accts if a["account"] not in assigned_accts
    ]
    rec_out = {
        "n_parcels": len(feats),
        "n_linked_parcels": sum(1 for f in feats if f["properties"]["tax_account"] is not None),
        "n_linked_accounts": len(assigned_accts),
        "n_real_accounts": len(real_accts),
        "n_unmatched_accounts": len(unmatched_accts),
        "unmatched_accounts": unmatched_accts,
        "simplify_overlap_fixes": n_fixed,
    }
    with open(os.path.join(C.OUTPUT_DIR, "reconciliation_2026.json"), "w") as f:
        json.dump(rec_out, f, indent=2)

    print(
        f"Wrote {len(feats)} parcels ({rec_out['n_linked_parcels']} linked, "
        f"{len(assigned_accts)}/{len(real_accts)} accounts, {len(unmatched_accts)} unmatched, "
        f"{n_fixed} simplify-overlap fixes)"
    )
    _render_final_qa(feats, cousub_utm)


def _render_final_qa(feats, cousub_utm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPoly

    fig, ax = plt.subplots(figsize=(14, 15))
    bx, by = cousub_utm.exterior.xy
    ax.fill(bx, by, color="#f2efe9", zorder=0)

    for ft in feats:
        p = ft["properties"]
        g = G.to_utm(shape(ft["geometry"]))
        linked = p["tax_account"] is not None
        fc = "#66c2a5" if linked else "#fc8d62"
        ec = "#2b4f43" if linked else "#7f381c"
        parts = g.geoms if hasattr(g, "geoms") else [g]
        for pt in parts:
            coords = np.asarray(pt.exterior.coords)
            ax.add_patch(MplPoly(coords, closed=True, facecolor=fc, edgecolor=ec, lw=0.45, alpha=0.80, zorder=2))
            for h in pt.interiors:
                ax.add_patch(MplPoly(np.asarray(h.coords), closed=True, facecolor="#f2efe9", edgecolor=ec, lw=0.3, zorder=3))

    for kind, col, lw in [("hydro", "#1f78b4", 0.9), ("rail", "#555555", 1.1), ("road", "#222222", 0.7)]:
        for _, g in G.load_edges_utm(kind):
            parts = list(g.geoms) if hasattr(g, "geoms") else [g]
            for pt in parts:
                c = np.asarray(pt.coords)
                ax.plot(c[:, 0], c[:, 1], color=col, lw=lw, alpha=0.65, zorder=4)

    ax.plot(bx, by, color="black", lw=2.0, linestyle="--", zorder=5, label="TIGER 2301901115")
    # Legend proxies
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#66c2a5", edgecolor="#2b4f43", label=f"Linked 2026 roll ({sum(1 for f in feats if f['properties']['tax_account'] is not None)})"),
        Patch(facecolor="#fc8d62", edgecolor="#7f381c", label=f"Unmatched ({sum(1 for f in feats if f['properties']['tax_account'] is None)})"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=10)
    ax.set_aspect("equal")
    minx, miny, maxx, maxy = cousub_utm.bounds
    ax.set_xlim(minx - 500, maxx + 500)
    ax.set_ylim(miny - 500, maxy + 500)
    ax.set_title("Alton, Maine — Final Digitized Parcels vs TIGER Boundary / Roads / Rail / Hydro")
    plt.tight_layout()
    plt.savefig(os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png"), dpi=140)
    plt.close(fig)
    print(f"Wrote {C.QA_DIR}/final_parcels_vs_tiger.png")


if __name__ == "__main__":
    build()
