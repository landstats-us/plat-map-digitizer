"""Stage 3: Resolve spilled multi-labels into touching unlabeled parcels using tax-roll
acreage + proximity, merge all 35 GeoPDF sheets hierarchically with zero overlap,
dissolve same-key multi-piece lots, join 2026 RE tax commitment book (primary + aliases +
building-only/post-2019 splits in secondary_accounts JSONB), enforce zero pairwise overlap
after WGS84 1e-7 rounding, and write output/embden/parcels.geojsonl.
"""
from __future__ import annotations
import json
import math
import os
import re
from collections import defaultdict
import numpy as np
import pymupdf
from shapely import STRtree
from shapely.geometry import MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G
from extract_vector import SHEETS_WORK_DIR
from georef import parse_mc_polygons_utm
from parse_tax_roll import TAX_ROLL_JSON


def _dash_depth(lot: str) -> int:
    return lot.count("-")


def _build_roll_lookup(records: list[dict]):
    by_key: dict[str, list[dict]] = defaultdict(list)
    by_alias: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        k = r.get("canonical_key")
        if k:
            by_key[k].append(r)
        for ak in r.get("alias_keys") or []:
            by_alias[ak].append(r)
    return by_key, by_alias


def _roll_acres_for_key(key: str, by_key, by_alias) -> float | None:
    recs = by_key.get(key) or []
    land_recs = [r for r in recs if not r["is_building_only_on"] and r.get("taxacres")]
    if land_recs:
        return sum(r["taxacres"] for r in land_recs)
    # Don't use combined multi-lot alias acreage as a single lot's expected acreage unless desperate
    return None


def _resolve_spilled_labels(sheet_data: dict, by_key, by_alias) -> tuple[list[dict], int]:
    """Reassign spilled labels from multi-labeled polygons P to touching unlabeled neighbors U."""
    s = sheet_data["sheet"]
    scale = sheet_data["scale_ft_per_in"]
    parcels = []
    for p in sheet_data["parcels"]:
        parcels.append({
            **p,
            "geom": shape(p["geometry_utm"]),
            "labels": list(p["labels"]),
        })

    geoms = [p["geom"] for p in parcels]
    tree = STRtree(geoms)
    moved = 0

    # Iterate twice in case freeing a label helps another neighbor
    for _pass in range(2):
        changed = False
        # Process smaller multi-label polygons first? Actually process those with exact acreage matches first.
        multi_indices = [i for i, p in enumerate(parcels) if len(p["labels"]) >= 2]
        for pi in multi_indices:
            P = parcels[pi]
            if len(P["labels"]) < 2:
                continue
            pg = P["geom"]
            # Find touching/very-close unlabeled polygons
            cand_u = []
            for j in tree.query(pg.buffer(5.0)):
                if j == pi or parcels[j]["labels"]:
                    continue
                if pg.distance(parcels[j]["geom"]) <= 5.0:
                    cand_u.append(j)
            if not cand_u:
                continue

            # Score every (label_idx, unlabeled_idx) pair
            # Phase A: strong acreage match (|log(u_ac / roll_ac)| <= 0.35 or map_acres_hint <= 0.15)
            pairs = []
            for li, lb in enumerate(P["labels"]):
                key = f"{s}-{lb['lot']}"
                r_ac = _roll_acres_for_key(key, by_key, by_alias)
                lpt = Point(lb["x_utm"], lb["y_utm"]) if "x_utm" in lb else pg.centroid
                for ui in cand_u:
                    U = parcels[ui]
                    u_ac = U["area_acres"]
                    u_hint = U.get("map_acres_hint")
                    dist = lpt.distance(U["geom"])
                    max_dist = 35.0 if scale == 100 else 150.0
                    if dist > max_dist:
                        continue
                    err_roll = abs(math.log(max(u_ac, 1e-4) / r_ac)) if (r_ac and r_ac > 0) else None
                    err_hint = abs(math.log(max(u_hint, 1e-4) / r_ac)) if (r_ac and r_ac > 0 and u_hint and u_hint > 0) else None
                    # Also check if P itself matches lb much better than U
                    p_err = abs(math.log(max(P["area_acres"], 1e-4) / r_ac)) if (r_ac and r_ac > 0) else None

                    strong = False
                    if err_hint is not None and err_hint <= 0.12:
                        strong = True
                    elif err_roll is not None and err_roll <= 0.30 and (p_err is None or err_roll + 0.15 < p_err):
                        strong = True

                    if strong:
                        score = (0, (err_hint if err_hint is not None else err_roll) * 100.0 + dist * 0.2)
                        pairs.append((score, li, ui))
                    elif (
                        U["area_acres"] < P["area_acres"] * 0.65
                        and (err_roll is None or err_roll <= 0.60)
                        and (p_err is None or p_err > 0.35 or _dash_depth(lb["lot"]) > 0)
                    ):
                        # Proximity fallback: only move if this label is closer to U than P's centroid and not a huge mismatch
                        # Slight preference to move deeper sub-lot IDs (e.g. 27-1, 17-1-1) off parent polygons!
                        depth_bonus = -15.0 * _dash_depth(lb["lot"])
                        score = (1, dist + depth_bonus)
                        pairs.append((score, li, ui))

            pairs.sort()
            used_l = set()
            used_u = set()
            # Keep at least 1 label on P!
            for score, li, ui in pairs:
                if len(P["labels"]) - len(used_l) <= 1:
                    break
                if li in used_l or ui in used_u:
                    continue
                # For fallback (tier 1), require label not be the unique best match to P
                lb = P["labels"][li]
                if score[0] == 1:
                    key = f"{s}-{lb['lot']}"
                    r_ac = _roll_acres_for_key(key, by_key, by_alias)
                    if r_ac and r_ac > 0 and abs(math.log(max(P["area_acres"], 1e-4) / r_ac)) < 0.15:
                        continue
                used_l.add(li)
                used_u.add(ui)
                parcels[ui]["labels"].append({**lb, "via": "spilled_from_parent"})
                moved += 1
                changed = True
            if used_l:
                P["labels"] = [lb for li, lb in enumerate(P["labels"]) if li not in used_l]
        if not changed:
            break
    return parcels, moved


def _fill_tiny_holes(geom, max_hole_m2: float = 100.0):
    def clean_poly(p: Polygon) -> Polygon:
        if not p.interiors:
            return p
        keep = [ring for ring in p.interiors if Polygon(ring).area > max_hole_m2]
        return Polygon(p.exterior, keep)

    if geom.geom_type == "Polygon":
        return clean_poly(geom)
    if geom.geom_type == "MultiPolygon":
        return MultiPolygon([clean_poly(p) for p in geom.geoms])
    return geom


def _pick_primary_and_secondary(key: str, by_key, by_alias):
    """Return (primary_record_or_None, secondary_list, match_kind, note_or_None)."""
    direct = by_key.get(key) or []
    aliases = by_alias.get(key) or []
    if direct:
        # Prefer land record over building-only `-ON`
        land = [r for r in direct if not r["is_building_only_on"]]
        on_recs = [r for r in direct if r["is_building_only_on"]]
        ordered = land + on_recs
        primary = ordered[0]
        secs = []
        for r in ordered[1:]:
            secs.append({
                "account": r["account"],
                "map_lot_raw": r["map_lot_raw"],
                "owner": r["owner"],
                "total_value": r["total_value"],
                "tax_amount": r["tax_amount"],
                "taxacres": r["taxacres"],
                "link_type": "building_only_on" if r["is_building_only_on"] else "same_key_additional",
            })
        return primary, secs, "exact", None
    if aliases:
        r = aliases[0]
        return (
            r,
            [],
            "exact",
            f"combined account alias of {r['canonical_key']} ({r['map_lot_raw']})",
        )
    return None, [], "unmatched", None


def _parent_keys(key: str) -> list[str]:
    """Yield parent keys for post-2019 splits: '12-1-1-1' -> ['12-1-1', '12-1', '12']."""
    parts = key.split("-")
    out = []
    for k in range(len(parts) - 1, 1, -1):
        out.append("-".join(parts[:k]))
    return out


def _clean_overlap_roundtrip(feats_utm: list[dict]) -> list[dict]:
    """Roundtrip to WGS84 (1e-7 deg precision) and eliminate any pairwise overlap > 0.05 m²."""
    geo_geoms = [G.to_multipolygon(G.clean_wgs84(G.to_geo(ft["geom_utm"]))) for ft in feats_utm]

    for it in range(10):
        utm_geoms = [G.to_utm(g) for g in geo_geoms]
        tree = STRtree(utm_geoms)
        n_fixed = 0
        # Slight buffer on later passes guarantees quantized 1e-7 deg vertices stop re-overlapping
        buf_m = 0.0 if it == 0 else min(0.03 * (2 ** (it - 1)), 0.15)
        for i, gi in enumerate(utm_geoms):
            for j in tree.query(gi):
                if j <= i:
                    continue
                gj = utm_geoms[j]
                if not gi.intersects(gj):
                    continue
                inter = gi.intersection(gj)
                if inter.area > 0.02:
                    if gi.area >= gj.area:
                        ni = G.to_multipolygon(gi.difference(gj.buffer(buf_m) if buf_m > 0 else gj))
                        if ni is not None:
                            geo_geoms[i] = G.to_multipolygon(G.clean_wgs84(G.to_geo(ni)))
                            gi = G.to_utm(geo_geoms[i])
                            utm_geoms[i] = gi
                            n_fixed += 1
                    else:
                        nj = G.to_multipolygon(gj.difference(gi.buffer(buf_m) if buf_m > 0 else gi))
                        if nj is not None:
                            geo_geoms[j] = G.to_multipolygon(G.clean_wgs84(G.to_geo(nj)))
                            utm_geoms[j] = G.to_utm(geo_geoms[j])
                            n_fixed += 1
        if n_fixed == 0:
            break
    out = []
    for ft, gg in zip(feats_utm, geo_geoms):
        if gg is None or gg.is_empty:
            continue
        out.append({**ft, "geom_geo": gg})
    return out


def _attach_leftover_labels(sheet_data: dict, parcels: list[dict], by_key, by_alias) -> int:
    """Attach unassigned >=11.5pt labels just outside a tiny unlabeled parcel (e.g., 23-24 0.03 ac)."""
    s = sheet_data["sheet"]
    scale = sheet_data["scale_ft_per_in"]
    max_d = 18.0 if scale == 100 else 65.0
    n_att = 0
    for lf in sheet_data.get("leftover_big_labels") or []:
        t = lf["text"].strip()
        if not re.match(r"^\d{1,3}(?:[A-Z])?(?:-\d{1,3}[A-Z]?){0,3}$", t, re.I):
            continue
        key = f"{s}-{t.lstrip('0') or t}"
        if any(any(f"{s}-{x['lot']}" == key for x in p["labels"]) for p in parcels):
            continue
        r_ac = _roll_acres_for_key(key, by_key, by_alias)
        if not r_ac or r_ac <= 0:
            continue
        pt = Point(lf["x_utm"], lf["y_utm"])
        cands = []
        for pi, p in enumerate(parcels):
            if p["labels"]:
                continue
            d = p["geom"].distance(pt)
            if d > max_d:
                continue
            err = abs(math.log(max(p["area_acres"], 1e-4) / r_ac))
            if err <= 0.35:
                cands.append((err, d, pi))
        if cands:
            cands.sort()
            pi = cands[0][2]
            parcels[pi]["labels"].append({
                "raw": t,
                "lot": t.lstrip("0") or t,
                "size": lf["size"],
                "x_utm": lf["x_utm"],
                "y_utm": lf["y_utm"],
                "via": "leftover_tax_match",
            })
            n_att += 1
    return n_att


def _recover_index_gaps(merged_raw: list[dict], by_key, by_alias) -> list[dict]:
    """Recover unclipped parcel continuations present in Index.pdf Parcel_Poly but clipped out
    of individual Map-01..35 Map_Poly exports (e.g., 10-13 south 794 ac, 8-6 west 173 ac,
    6-69 131 ac, 6-2 23 ac, 10-21 9 ac).
    """
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    ic = np.array(georef["index"]["pt_to_utm"], dtype=np.float64)
    idoc = pymupdf.open(C.INDEX_PDF)
    ipg = idoc[0]
    i_items = parse_mc_polygons_utm(idoc, ipg, "Parcel_Poly", ic)
    i_parcels = [it["geom"] for it in i_items if it["fill"] is None and it["stroke_w"] and it["stroke_w"] > 0.7]
    idoc.close()

    placed_u = unary_union([m["geom"] for m in merged_raw]).buffer(0.5)
    idx_u = unary_union(i_parcels)
    missing = idx_u.difference(placed_u)
    pieces = [
        g for g in (missing.geoms if hasattr(missing, "geoms") else [missing])
        if g.area >= 404.6856  # >= 0.1 ac (ignores tiny < 0.5m sheet-edge registration slivers)
    ]
    if not pieces:
        return merged_raw

    # Pre-cache all sheet viewports text spans for identifying unlabeled gap pieces (e.g. Map-06 '69' inside 6-69!)
    def find_label_in_piece(piece_geom):
        hits = []
        for s in C.ALL_SHEETS:
            co = np.array(georef[s]["pt_to_utm"], dtype=np.float64)
            vx0, vy0, vx1, vy1 = georef[s]["vp_bbox_mupdf"]
            doc = pymupdf.open(C.raw_pdf_path(s))
            pg = doc[0]
            for b in pg.get_text("dict")["blocks"]:
                if b["type"] != 0:
                    continue
                for ln in b["lines"]:
                    for sp in ln["spans"]:
                        if "Arial" not in sp["font"] or sp["size"] < 12.0 or sp["size"] > 18.0:
                            continue
                        t = sp["text"].strip()
                        if not re.match(r"^\d{1,3}(?:-\d{1,3}[A-Z]?)*$", t):
                            continue
                        cx = 0.5 * (sp["bbox"][0] + sp["bbox"][2])
                        cy = 0.5 * (sp["bbox"][1] + sp["bbox"][3])
                        if not (vx0 <= cx <= vx1 and vy0 <= cy <= vy1):
                            continue
                        u = np.array([cx, cy, 1.0]) @ co
                        if piece_geom.contains(Point(u[0], u[1])):
                            key = f"{s}-{t.lstrip('0') or t}"
                            if key in by_key:
                                hits.append((s, t.lstrip("0") or t, key, sp["size"]))
            doc.close()
        return hits

    recovered = 0
    for g in sorted(pieces, key=lambda x: -x.area):
        rp = g.representative_point()
        parents = [p for p in i_parcels if p.contains(rp)]
        target_rec = None
        if parents:
            par = parents[0]
            # Find already-placed features inside the exact same Index.pdf parent polygon
            ov = sorted(
                ((par.intersection(m["geom"]).area, m) for m in merged_raw if par.intersects(m["geom"])),
                key=lambda x: -x[0],
            )
            ov = [(a, m) for a, m in ov if a > 2000.0]
            if ov:
                best_m = ov[0][1]
                # If the overlapping placed parcel is UNLABELED (e.g. 9-UNL-1 inside 6-69), check adjacent-sheet label!
                if "UNL" in best_m["key"]:
                    lbl_hits = find_label_in_piece(g)
                    if lbl_hits:
                        ms, mlot, mkey, _ = lbl_hits[0]
                        best_m["key"] = mkey
                        best_m["map"] = ms
                        best_m["lot"] = mlot
                        best_m["raw_lbl"] = mlot
                        best_m["verified"] = True
                        best_m["all_label_keys"] = [mkey]
                        best_m["note"] = f"recovered from Index.pdf Parcel_Poly + Map-{int(ms):02d} label '{mlot}'"
                target_rec = best_m

        mp = G.to_multipolygon(g.buffer(0))
        if mp is None:
            continue
        if target_rec is not None:
            note_add = f"recovered {g.area/4046.8564224:.2f} ac continuation from Index.pdf Parcel_Poly"
            merged_raw.append({
                **target_rec,
                "geom": mp,
                "source_sheet": "Index",
                "note": f"{target_rec['note']}; {note_add}" if target_rec["note"] else note_add,
            })
            print(f"  Index gap recovery: +{g.area/4046.8564224:7.2f} ac -> {target_rec['key']}")
        else:
            # Check if any sheet's All_Anno places a label inside the isolated gap piece
            lbl_hits = find_label_in_piece(g)
            if lbl_hits:
                ms, mlot, mkey, _ = lbl_hits[0]
                merged_raw.append({
                    "key": mkey,
                    "map": ms,
                    "lot": mlot,
                    "geom": mp,
                    "raw_lbl": mlot,
                    "verified": False,
                    "note": f"recovered isolated {g.area/4046.8564224:.2f} ac from Index.pdf",
                    "source_sheet": "Index",
                    "source_page": int(ms),
                    "extra_labels": [],
                    "all_label_keys": [mkey],
                })
                print(f"  Index gap recovery: +{g.area/4046.8564224:7.2f} ac -> {mkey} (isolated)")
            else:
                # Assign to nearest sheet number for clean schema
                merged_raw.append({
                    "key": f"34-IDX-{recovered}",
                    "map": "34",
                    "lot": None,
                    "geom": mp,
                    "raw_lbl": None,
                    "verified": False,
                    "note": f"recovered unlabeled {g.area/4046.8564224:.2f} ac from Index.pdf Parcel_Poly",
                    "source_sheet": "Index",
                    "source_page": 0,
                    "extra_labels": [],
                    "all_label_keys": [],
                })
                print(f"  Index gap recovery: +{g.area/4046.8564224:7.2f} ac -> 34-IDX-{recovered} (unlabeled)")
        recovered += 1
    print(f"Total Index.pdf gap pieces recovered: {recovered}")
    return merged_raw


def merge():
    C.ensure_dirs()
    roll = json.load(open(TAX_ROLL_JSON))
    by_key, by_alias = _build_roll_lookup(roll["records"])

    # Priority: 1"=100' (13..33), then 1"=400' (34..35), then 1"=500' (1..12)
    def sheet_prio(s: str) -> tuple[int, int]:
        sc = C.SHEETS[s]["scale_ft_per_in"]
        return (sc, int(s))

    ordered_sheets = sorted(C.ALL_SHEETS, key=sheet_prio)
    placed_geoms = []
    placed_tree = None
    merged_raw: list[dict] = []
    tot_spilled_moved = 0

    for s in ordered_sheets:
        sd = json.load(open(os.path.join(SHEETS_WORK_DIR, f"sheet_{int(s):02d}.json")))
        parcels, n_moved = _resolve_spilled_labels(sd, by_key, by_alias)
        n_left = _attach_leftover_labels(sd, parcels, by_key, by_alias)
        tot_spilled_moved += n_moved
        if n_moved or n_left:
            print(f"  Map-{int(s):02d}: reassigned {n_moved} spilled label(s), attached {n_left} leftover tax-matched label(s)")

        # Rebuild spatial index of placed polygons for cross-sheet overlap guard
        if placed_geoms:
            placed_tree = STRtree(placed_geoms)

        for p in parcels:
            g = p["geom"].buffer(0)
            if g.is_empty or g.area < 1.0:
                continue
            if placed_tree is not None:
                hits = [placed_geoms[j] for j in placed_tree.query(g) if placed_geoms[j].intersects(g)]
                if hits:
                    occ = unary_union(hits)
                    if g.intersection(occ).area > 0.5:
                        g = g.difference(occ).buffer(0)
                        if g.is_empty or g.area < 25.0:
                            continue
            mp = G.to_multipolygon(g)
            if mp is None:
                continue
            placed_geoms.append(mp)

            lbs = p["labels"]
            if len(lbs) == 1:
                lot_s = lbs[0]["lot"]
                key = f"{s}-{lot_s}"
                raw_lbl = lbs[0]["raw"]
                verified = lbs[0].get("via") in ("inside", "leader", "spilled_from_parent")
                note = None if lbs[0].get("via") == "inside" else f"label via {lbs[0].get('via')}"
            elif len(lbs) > 1:
                # Choose primary label: best taxacres match, else shortest dash-depth, else largest font
                scored = []
                for lb in lbs:
                    k = f"{s}-{lb['lot']}"
                    r_ac = _roll_acres_for_key(k, by_key, by_alias)
                    err = abs(math.log(max(p["area_acres"], 1e-4) / r_ac)) if (r_ac and r_ac > 0) else 9.9
                    scored.append((err, _dash_depth(lb["lot"]), -lb["size"], lb))
                scored.sort(key=lambda x: (x[0], x[1], x[2]))
                best_lb = scored[0][3]
                lot_s = best_lb["lot"]
                key = f"{s}-{lot_s}"
                raw_lbl = " | ".join(x["raw"] for x in lbs)
                verified = False
                note = f"multi-label unsplit face: {raw_lbl}"
            else:
                lot_s = None
                key = f"{s}-UNL-{p['idx']}"
                raw_lbl = None
                verified = False
                et = " ".join(p.get("extra_text") or [])[:80]
                note = f"unlabeled face ({et})" if et else "unlabeled face"

            merged_raw.append({
                "key": key,
                "map": s,
                "lot": lot_s,
                "geom": mp,
                "raw_lbl": raw_lbl,
                "verified": verified,
                "note": note,
                "source_sheet": f"Map-{int(s):02d}",
                "source_page": int(s),
                "extra_labels": [f"{s}-{x['lot']}" for x in lbs[1:]] if len(lbs) > 1 else [],
                "all_label_keys": [f"{s}-{x['lot']}" for x in lbs],
            })

    print(f"Total spilled labels reassigned: {tot_spilled_moved}")
    print(f"Pre-recovery placed faces: {len(merged_raw)}")
    merged_raw = _recover_index_gaps(merged_raw, by_key, by_alias)
    print(f"Pre-dissolve placed faces: {len(merged_raw)}")

    # Dissolve same canonical key (multi-piece parcels split by roads/rivers/hooks)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for rec in merged_raw:
        grouped[rec["key"]].append(rec)

    dissolved = []
    for key, items in sorted(grouped.items(), key=lambda kv: (int(kv[1][0]["map"]), kv[0])):
        if len(items) == 1:
            g = items[0]["geom"]
        else:
            g = G.to_multipolygon(unary_union([x["geom"] for x in items]).buffer(0))
        g = _fill_tiny_holes(g, max_hole_m2=100.0)
        g = G.to_multipolygon(g)
        if g is None or g.is_empty:
            continue
        sheets = sorted({x["source_sheet"] for x in items})
        raw_lbls = sorted({x["raw_lbl"] for x in items if x["raw_lbl"]})
        notes = sorted({x["note"] for x in items if x["note"]})
        all_lbl_keys = sorted({lk for x in items for lk in x["all_label_keys"]})
        if len(items) > 1:
            notes.append(f"dissolved {len(items)} pieces")
        dissolved.append({
            "key": key,
            "map": items[0]["map"],
            "lot": items[0]["lot"],
            "geom_utm": g,
            "raw_lbl": " | ".join(raw_lbls) if raw_lbls else None,
            "verified": all(x["verified"] for x in items),
            "note": "; ".join(notes) if notes else None,
            "source_sheets": sheets,
            "source_page": min(x["source_page"] for x in items),
            "all_label_keys": all_lbl_keys,
        })

    print(f"Post-dissolve unique features: {len(dissolved)}")

    # WGS84 roundtrip + zero-overlap cleanup
    cleaned = _clean_overlap_roundtrip(dissolved)
    print(f"Post-roundtrip zero-overlap features: {len(cleaned)}")

    # Join tax roll (primary + alias + unsplit multi-label siblings)
    feat_by_key = {ft["key"]: ft for ft in cleaned}
    linked_accts: set[int] = set()

    for ft in cleaned:
        primary, secs, mkind, mnote = _pick_primary_and_secondary(ft["key"], by_key, by_alias)
        ft["primary_rec"] = primary
        ft["secondary_accounts"] = list(secs)
        ft["tax_roll_match"] = mkind
        if mnote:
            ft["note"] = f"{ft['note']}; {mnote}" if ft["note"] else mnote
        if primary:
            linked_accts.add(primary["account"])
        for sc in secs:
            linked_accts.add(sc["account"])

        # Attach any additional sibling labels sitting inside an unsplit multi-label face
        for lk in ft["all_label_keys"]:
            if lk == ft["key"]:
                continue
            for r in by_key.get(lk) or []:
                if r["account"] not in linked_accts:
                    ft["secondary_accounts"].append({
                        "account": r["account"],
                        "map_lot_raw": r["map_lot_raw"],
                        "owner": r["owner"],
                        "total_value": r["total_value"],
                        "tax_amount": r["tax_amount"],
                        "taxacres": r["taxacres"],
                        "link_type": "unsplit_sibling_label",
                    })
                    linked_accts.add(r["account"])

    # Attach remaining unlinked 2026 accounts that are combined aliases or post-2019 parent splits
    # Pass 1: alias_keys pointing to an existing feature
    for r in roll["records"]:
        if r["account"] in linked_accts:
            continue
        for ak in r.get("alias_keys") or []:
            if ak in feat_by_key:
                feat_by_key[ak]["secondary_accounts"].append({
                    "account": r["account"],
                    "map_lot_raw": r["map_lot_raw"],
                    "owner": r["owner"],
                    "total_value": r["total_value"],
                    "tax_amount": r["tax_amount"],
                    "taxacres": r["taxacres"],
                    "link_type": "combined_alias",
                })
                linked_accts.add(r["account"])
                break

    # Pass 2: post-2019 split child -> parent feature (ONLY if canonical_key has >= 3 segments like 1-12-1-1)
    for r in roll["records"]:
        if r["account"] in linked_accts or not r.get("canonical_key"):
            continue
        ck = r["canonical_key"]
        if ck.count("-") < 2:
            continue
        for pk in _parent_keys(ck):
            if pk in feat_by_key:
                feat_by_key[pk]["secondary_accounts"].append({
                    "account": r["account"],
                    "map_lot_raw": r["map_lot_raw"],
                    "owner": r["owner"],
                    "total_value": r["total_value"],
                    "tax_amount": r["tax_amount"],
                    "taxacres": r["taxacres"],
                    "link_type": "parent_split",
                })
                linked_accts.add(r["account"])
                break

    # Attach documented commitment-book typo 034-0515 -> 34-51 (40 LOON ROAD, 1.79 ac vs 1.83 ac) if 34-51 is unmatched
    for r in roll["records"]:
        if r["account"] in linked_accts or r.get("map_lot_raw") != "034-0515":
            continue
        ft51 = feat_by_key.get("34-51")
        if ft51 and ft51["primary_rec"] is None:
            ft51["primary_rec"] = r
            ft51["tax_roll_match"] = "loose"
            note_t = "matched 2026 tax-roll typo 034-0515 (1.79 ac vs 1.83 ac, 40 Loon Rd)"
            ft51["note"] = f"{ft51['note']}; {note_t}" if ft51["note"] else note_t
            linked_accts.add(r["account"])

    # Emit GeoJSONL features
    out_feats = []
    for ft in cleaned:
        gg = ft["geom_geo"]
        calcacres = round(G.geodesic_area_acres(gg), 4)
        pr = ft["primary_rec"]
        taxacres = pr.get("taxacres") if pr else None
        area_ratio = round(calcacres / taxacres, 4) if (taxacres and taxacres > 0) else None
        props = {
            "parcelid": ft["key"],
            "map": ft["map"],
            "lot": ft["lot"],
            "taxacres": taxacres,
            "calcacres": calcacres,
            "area_ratio": area_ratio,
            "tax_roll_match": ft["tax_roll_match"],
            "tax_account": pr["account"] if pr else None,
            "map_lot_raw": pr["map_lot_raw"] if pr else None,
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
            "secondary_accounts": ft["secondary_accounts"] or None,
            "source_sheets": ft["source_sheets"],
            "label_raw": ft["raw_lbl"],
            "label_verified": ft["verified"],
            "note": ft["note"],
            "source_page": ft["source_page"],
            "source_url": C.SHEET_URLS[ft["map"]],
            "tax_roll_url": C.COMMITMENT_URL,
        }
        out_feats.append({"type": "Feature", "properties": props, "geometry": mapping(gg)})

    G.write_geojsonl(out_feats, C.PARCELS_GEOJSONL, ndigits=7)
    print(f"Wrote {len(out_feats)} features -> {C.PARCELS_GEOJSONL}")
    print(f"Linked tax accounts: {len(linked_accts)} / {roll['record_count']} ({100.0*len(linked_accts)/roll['record_count']:.2f}%)")


if __name__ == "__main__":
    merge()
