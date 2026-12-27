"""Merge, link tax cards, clip to town boundary, and enforce zero-overlap + sliver guards.

Precedence:
  1. Village/inset sheets (37-53 at 1"=100') take precedence over rural sheets (01-36 at 1"=400')
     wherever they overlap (specifically inside Maps 13, 14, 17, 18, 28).
  2. Within the same tier, labeled & tax-roll-matched polygons take precedence over
     unlabeled/corridor polygons, and larger valid parcels cut cleanly against overlaps.
  3. 'P/O <map>-<lot>' continuation labels (e.g. P/O 30-1 on Map 34, P/O 16-3 on Map 12)
     link directly to their parent tax card while preserving their unique sheet-scoped parcelid
     or marking map_lot_raw='P/O <map>-<lot>'.
  4. Enforces:
       - Strict clip to TIGER cousub 2300301710 (100% containment)
       - Interior-hole sliver guard (drops tiny interior rings < 10 m^2)
       - Iterative WGS84 1e-7 precision zero-overlap guard (0 overlaps > 0.01 m^2)
"""
from __future__ import annotations
import json
import math
import os
import re
from collections import defaultdict
import numpy as np
from shapely.geometry import shape, Polygon, MultiPolygon, mapping
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
import geo_utils as G

RAW_POLYS_DIR = os.path.join(C.WORK_DIR, "raw_polys")


def _strip_tiny_holes(geom, min_hole_m2: float = 10.0):
    if geom is None or geom.is_empty:
        return geom
    def _clean_poly(p: Polygon) -> Polygon:
        if not p.interiors:
            return p
        keep = [r for r in p.interiors if Polygon(r).area >= min_hole_m2]
        if len(keep) == len(p.interiors):
            return p
        return Polygon(p.exterior, keep)
    if geom.geom_type == "Polygon":
        return _clean_poly(geom)
    if geom.geom_type == "MultiPolygon":
        return MultiPolygon([_clean_poly(p) for p in geom.geoms if p.area > 0])
    return geom


def _clean_polygonal(geom, min_area_m2: float = 5.0):
    if geom is None or geom.is_empty:
        return None
    g = geom.buffer(0)
    if g.is_empty:
        return None
    if g.geom_type == "Polygon":
        parts = [g]
    elif g.geom_type == "MultiPolygon":
        parts = list(g.geoms)
    elif g.geom_type == "GeometryCollection":
        parts = [x for x in g.geoms if x.geom_type in ("Polygon", "MultiPolygon")]
        flat = []
        for x in parts:
            flat.extend(list(x.geoms) if x.geom_type == "MultiPolygon" else [x])
        parts = flat
    else:
        return None
    parts = [p for p in parts if p.area >= min_area_m2]
    if not parts:
        return None
    out = parts[0] if len(parts) == 1 else MultiPolygon(parts)
    out = _strip_tiny_holes(out.buffer(0), 10.0)
    return out if (out and not out.is_empty and out.area >= min_area_m2) else None


_GARBAGE_RE = re.compile(r"(```|\$\$|\\frac|\\textcircled|\\bigcirc|1\.\s*2\.\s*3\.|\b\d{1,2}\.\s*\d{1,2}\.\s*\d{1,2}\.)", re.I)
_COMMON_DIM_NUMS = {"66", "75", "82", "100", "120", "125", "132", "150", "165", "198", "200", "231", "264", "330", "400"}


def _clean_ocr_cands(raw_txts: list[str], raw_lbl: str | None, cands: list[str]) -> tuple[str | None, list[str]]:
    """Drop glm-ocr hallucinated markdown/latex/numbered-list garbage before matching."""
    good_txts = [t for t in (raw_txts or []) if t and not _GARBAGE_RE.search(t) and t.strip() not in ("---", ".", "_", "/", "___")]
    if not good_txts:
        return None, []
    # Re-extract only from non-garbage text if any raw_txt was garbage
    if len(good_txts) < len(raw_txts or []):
        import ocr_labels as OL
        new_cands = []
        for t in good_txts:
            new_cands.extend(OL._extract_candidates(t))
        cands = new_cands
        raw_lbl = cands[0] if cands else None
    return raw_lbl, cands


def _match_tax_roll(sheet: str, label: str | None, cands: list[str], area_ac: float,
                    roll_by_map_lot: dict, roll_by_map: dict, used_keys: set[str],
                    prefer_unused: bool = True):
    """Match a polygon to tax_roll.json (exact, P/O, OCR repair, or area-guided 1-edit)."""
    m_key = G.norm_map(sheet)
    all_check = []
    for tok in ([label] if label else []) + list(cands):
        if tok and tok not in all_check:
            all_check.append(tok)

    # 1. P/O continuation label (e.g. 'P/O 16-3' -> lookup ('16', '3'))
    for tok in all_check:
        m_po = re.match(r"^P/O\s+(\d+)-([A-Z0-9]+)$", tok.upper())
        if m_po:
            pm, pl = G.norm_map(m_po.group(1)), G.norm_lot(m_po.group(2))
            if (pm, pl) in roll_by_map_lot:
                return roll_by_map_lot[(pm, pl)], "po_matched"

    # 2. Exact match on this sheet — score candidates preferring unused lots & close area!
    exact_hits = []
    for idx, tok in enumerate(all_check):
        if tok.startswith("P/O "):
            continue
        nl = G.norm_lot(tok)
        if nl and (m_key, nl) in roll_by_map_lot:
            rec = roll_by_map_lot[(m_key, nl)]
            ta = rec.get("taxacres") or 0.0
            ratio = (area_ac / ta) if ta > 0 else 1.0
            log_err = abs(np.log(max(ratio, 1e-4))) if ta > 0 else 1.5
            is_used = (m_key, nl) in used_keys
            is_dim = (nl in _COMMON_DIM_NUMS and log_err > 0.65)
            # Reject wildly impossible dimension-number matches (e.g. 1300 ac lot matching 21 ac lot!)
            if is_dim and len(all_check) > 1:
                continue
            score = (
                1 if (prefer_unused and is_used) else 0,
                1 if is_dim else 0,
                round(log_err, 3),
                idx,
            )
            exact_hits.append((score, rec))
    if exact_hits:
        exact_hits.sort(key=lambda x: x[0])
        best_score, best_rec = exact_hits[0]
        # Guard: reject pure markdown/garbage or extreme area mismatch on a dim-like number (> 5x off)
        ta = best_rec.get("taxacres") or 0.0
        if ta > 0 and best_rec["lot"] in _COMMON_DIM_NUMS and not (0.25 <= area_ac / ta <= 4.0):
            pass
        elif ta > 0 and not (0.08 <= area_ac / ta <= 12.0) and best_score[0] == 1:
            pass
        else:
            return best_rec, "matched"

    # 3. Single-char OCR confusion repairs (I<->1, O<->0, S<->5, Z<->2, B<->8, L<->1, G<->6)
    swaps = [("1", "I"), ("I", "1"), ("0", "O"), ("O", "0"), ("5", "S"), ("S", "5"),
             ("2", "Z"), ("8", "B"), ("1", "L"), ("6", "G"), ("3", "B"), ("7", "I")]
    for tok in all_check:
        if tok.startswith("P/O "):
            continue
        nl = G.norm_lot(tok)
        if not nl:
            continue
        for i in range(len(nl)):
            for a, b in swaps:
                if nl[i] == a:
                    alt = nl[:i] + b + nl[i + 1:]
                    if (m_key, alt) in roll_by_map_lot:
                        rec = roll_by_map_lot[(m_key, alt)]
                        ta = rec.get("taxacres") or 0
                        if (m_key, alt) not in used_keys or (ta > 0 and 0.4 <= area_ac / ta <= 2.5):
                            return rec, "matched_ocrfix"

    # 4. Also check P/O without 'P/O' prefix (e.g. OCR read '14-9' on map 10 -> ('14', '9'))
    for tok in all_check:
        m_ml = re.match(r"^(\d{1,2})-([A-Z0-9]+)$", tok.upper())
        if m_ml:
            pm, pl = G.norm_map(m_ml.group(1)), G.norm_lot(m_ml.group(2))
            if pm != m_key and (pm, pl) in roll_by_map_lot:
                return roll_by_map_lot[(pm, pl)], "po_matched"

    # 5. Area-guided match if label matches a single unused lot within 1 edit & area within +-35%
    sheet_recs = roll_by_map.get(m_key, [])
    if label and sheet_recs:
        nl = G.norm_lot(label)
        best = None
        for rec in sheet_recs:
            rk = (m_key, rec["lot"])
            if rk in used_keys:
                continue
            ta = rec.get("taxacres")
            if not ta or ta <= 0:
                continue
            ratio = area_ac / ta
            if 0.65 <= ratio <= 1.35:
                rl = rec["lot"] or ""
                if nl and len(nl) == len(rl) and sum(c1 != c2 for c1, c2 in zip(nl, rl)) == 1:
                    dist_r = abs(ratio - 1.0)
                    if best is None or dist_r < best[0]:
                        best = (dist_r, rec)
        if best is not None:
            return best[1], "matched_area_1edit"

    return None, "unmatched"


def _dedupe_overlaps(items: list[dict], label_fn) -> list[dict]:
    """Fast STRtree-backed exact zero-overlap carving in UTM."""
    items.sort(key=label_fn, reverse=True)
    # Process in one clean spatial pass using a fixed STRtree over ALL input geoms!
    all_geoms = [it["geom_utm"] for it in items]
    tree = STRtree(all_geoms)
    kept_flags = [False] * len(items)
    for i, it in enumerate(items):
        g = it["geom_utm"]
        if g is None or g.is_empty:
            continue
        hits = tree.query(g)
        ov_list = []
        for hi in hits:
            j = int(hi)
            if j < i and kept_flags[j]:
                hg = items[j]["geom_utm"]
                if hg.intersects(g):
                    ov_list.append(hg)
        if ov_list:
            ov_u = unary_union(ov_list)
            if g.intersection(ov_u).area > 0.005:
                g = _clean_polygonal(g.difference(ov_u), min_area_m2=8.0)
                if g is None:
                    continue
        # Double-check tiny slivers or empty after rounding to WGS84 1e-7
        it["geom_utm"] = g
        kept_flags[i] = True
    return [it for i, it in enumerate(items) if kept_flags[i]]


def main():
    C.ensure_dirs()
    bnd = G.load_boundary_utm()
    roll = json.load(open(C.TAX_ROLL_JSON))
    cache = json.load(open(C.OCR_CACHE_JSON)) if os.path.exists(C.OCR_CACHE_JSON) else {}

    roll_by_map_lot = {}
    roll_by_map = defaultdict(list)
    for r in roll["records"]:
        mk = G.norm_map(r.get("map"))
        lk = G.norm_lot(r.get("lot"))
        if mk and lk:
            roll_by_map_lot[(mk, lk)] = r
            roll_by_map[mk].append(r)

    # First collect all raw features across 53 sheets, clip to town boundary, link tax roll
    used_keys = set()
    candidates = []
    dropped_outside = 0
    dropped_corridor = 0
    dropped_tiny = 0

    # Process village sheets first so tax-roll matching prefers village cards!
    ordered_sheets = list(C.VILLAGE_SHEETS) + list(C.RURAL_SHEETS)
    for s in ordered_sheets:
        path = os.path.join(RAW_POLYS_DIR, f"map_{s}.geojsonl")
        if not os.path.exists(path):
            continue
        is_rural = s in C.RURAL_SHEETS
        feats = G.read_geojsonl(path)
        for ft in feats:
            p = ft["properties"]
            pid_key = f"{s}_{p['poly_idx']}"
            oc = cache.get(pid_key, {})
            raw_txts = oc.get("raw", [])
            raw_lbl, cands = _clean_ocr_cands(raw_txts, oc.get("label"), oc.get("cands", []))
            area_ac_raw = float(p.get("area_ac", 0.0))

            # Drop obvious unlabeled skinny road/rail/river corridors
            if p.get("corridor_suspect") and oc.get("kind") in ("corridor_skip", "none", None):
                dropped_corridor += 1
                continue
            # Also drop completely blank small interior triangles/road boxes with no OCR text at all
            if not raw_lbl and not raw_txts and area_ac_raw < (2.0 if is_rural else 0.15):
                dropped_tiny += 1
                continue

            g = shape(ft["geometry"]).buffer(0)
            # Clip strictly to town boundary 2300301710
            if not g.intersects(bnd):
                dropped_outside += 1
                continue
            g_clip = _clean_polygonal(g.intersection(bnd), min_area_m2=15.0 if is_rural else 8.0)
            if g_clip is None:
                dropped_outside += 1
                continue

            area_ac = g_clip.area / G.SQM_PER_ACRE
            rec, match_kind = _match_tax_roll(s, raw_lbl, cands, area_ac, roll_by_map_lot, roll_by_map, used_keys)
            # Stash cands for 1-to-1 best-area duplicate resolution below
            if rec is not None and match_kind.startswith("matched"):
                used_keys.add((G.norm_map(rec["map"]), G.norm_lot(rec["lot"])))

            # Build stable parcelid
            m_norm = G.norm_map(s)
            if rec is not None and match_kind == "po_matched":
                lot_str = f"P/O {rec['map']}-{rec['lot']}"
                parcelid = f"{m_norm}-PO-{rec['map']}-{rec['lot']}"
                ml_raw = f"P/O {rec['map_lot_raw']}"
            elif rec is not None:
                lot_str = rec["lot"]
                parcelid = f"{rec['map']}-{rec['lot']}"
                ml_raw = rec["map_lot_raw"]
            elif raw_lbl:
                lot_str = raw_lbl
                parcelid = f"{m_norm}-{raw_lbl.replace(' ', '').replace('/', '')}"
                ml_raw = f"{s}-{raw_lbl}"
            else:
                lot_str = None
                parcelid = f"{m_norm}-UNK-{p['poly_idx']}"
                ml_raw = None

            # Drop unlabeled extremely elongated corridors even if slightly wider
            if rec is None and raw_lbl is None and p.get("compactness", 1.0) < 0.04 and p.get("mean_width_m", 99) < 25.0:
                dropped_corridor += 1
                continue

            candidates.append({
                "sheet": s,
                "is_village": not is_rural,
                "poly_idx": p["poly_idx"],
                "parcelid": parcelid,
                "map": m_norm,
                "lot": lot_str,
                "map_lot_raw": ml_raw,
                "tax_roll_match": match_kind if rec is not None else "unmatched",
                "rec": rec,
                "cands": cands,
                "raw_lbl": raw_lbl,
                "area_ac_clip": area_ac,
                "label_raw": " | ".join(raw_txts[:2]) if raw_txts else None,
                "label_verified": bool(rec is not None and match_kind in ("matched", "po_matched")),
                "source_page": int(s),
                "tier": p.get("tier", 1),
                "geom_utm": g_clip,
            })

    # 1-to-1 best-area deduplication pass:
    # When multiple polygons on the same sheet share the same matched tax-roll lot
    # (often caused by frontage dimensions like 66', 75', 132', 165'!), keep the best
    # area match and try to re-match the others to an unused candidate token.
    groups_by_lot = defaultdict(list)
    for it in candidates:
        if it["rec"] is not None and it["tax_roll_match"].startswith("matched"):
            groups_by_lot[(G.norm_map(it["rec"]["map"]), G.norm_lot(it["rec"]["lot"]))].append(it)
    reassigned = 0
    unlinked_dups = 0
    for key, grp in groups_by_lot.items():
        if len(grp) <= 1:
            continue
        ta = grp[0]["rec"].get("taxacres") or 0.0
        def _fit_err(it):
            ac = it["area_ac_clip"]
            return abs(math.log(max(ac / ta, 1e-4))) if ta > 0 else -ac
        grp.sort(key=_fit_err)
        # Keep winner (grp[0]); attempt re-match on others excluding this lot
        for loser in grp[1:]:
            alt_cands = [c for c in loser["cands"] if G.norm_lot(c) != key[1]]
            alt_lbl = alt_cands[0] if alt_cands else None
            rec2, mk2 = _match_tax_roll(loser["sheet"], alt_lbl, alt_cands, loser["area_ac_clip"],
                                        roll_by_map_lot, roll_by_map, used_keys)
            m_norm = loser["map"]
            if rec2 is not None:
                loser["rec"] = rec2
                loser["tax_roll_match"] = mk2
                if mk2 == "po_matched":
                    loser["lot"] = f"P/O {rec2['map']}-{rec2['lot']}"
                    loser["parcelid"] = f"{m_norm}-PO-{rec2['map']}-{rec2['lot']}"
                    loser["map_lot_raw"] = f"P/O {rec2['map_lot_raw']}"
                else:
                    used_keys.add((G.norm_map(rec2["map"]), G.norm_lot(rec2["lot"])))
                    loser["lot"] = rec2["lot"]
                    loser["parcelid"] = f"{rec2['map']}-{rec2['lot']}"
                    loser["map_lot_raw"] = rec2["map_lot_raw"]
                reassigned += 1
            else:
                # If the duplicate is a plausible split of the winner (same rural lot on ratio < 0.8),
                # mark po_matched/multi-part? Otherwise keep unmatched without wrong owner/value!
                if ta > 0 and 0.15 <= loser["area_ac_clip"] / ta <= 1.25 and not loser["is_village"]:
                    loser["tax_roll_match"] = "matched_part"
                else:
                    loser["rec"] = None
                    loser["tax_roll_match"] = "unmatched"
                    loser["lot"] = alt_lbl
                    loser["parcelid"] = f"{m_norm}-{alt_lbl}" if alt_lbl else f"{m_norm}-UNK-{loser['poly_idx']}"
                    loser["map_lot_raw"] = f"{loser['sheet']}-{alt_lbl}" if alt_lbl else None
                    loser["label_verified"] = False
                    unlinked_dups += 1
    print(f"1-to-1 dedup: reassigned={reassigned}, unlinked_false_dups={unlinked_dups}")

    print(f"Pre-merge candidates: {len(candidates)} (dropped_outside={dropped_outside}, corridor={dropped_corridor}, blank_tiny={dropped_tiny})")

    # Priority: village (1"=100') > rural (1"=400'), then matched > po_matched > labeled > unlabeled,
    # then tier 1 > tier 2 > tier 3, then area ascending? No, prefer exact/village first so small village lots
    # carve cleanly out of huge rural parent sheets!
    def prio(it):
        m_score = {"matched": 5, "matched_ocrfix": 4, "matched_area_1edit": 4, "po_matched": 3, "unmatched": 1 if it["lot"] else 0}.get(it["tax_roll_match"], 0)
        return (1 if it["is_village"] else 0, m_score, -it["tier"], -it["geom_utm"].area)

    deduped = _dedupe_overlaps(candidates, prio)
    print(f"After UTM zero-overlap carve: {len(deduped)} parcels")

    # Round to WGS84 1e-7 and run an iterative round-trip zero-overlap guard (carving with
    # a 1.5 cm margin in UTM so WGS84 1e-7 rounding can never bounce back into a neighbor).
    from shapely import make_valid, set_precision
    bnd_in = bnd.buffer(-0.02)
    for rnd in range(6):
        items_g = []
        for it in deduped:
            g_geo = set_precision(make_valid(G.to_geo(it["geom_utm"])), 1e-7)
            g_geo = make_valid(g_geo)
            g_rt = _clean_polygonal(G.to_utm(g_geo), min_area_m2=8.0)
            if g_rt is None:
                continue
            it["geom_utm"] = g_rt
            items_g.append(it)
        items_g.sort(key=prio, reverse=True)
        tree = STRtree([x["geom_utm"] for x in items_g])
        n_ov = 0
        for i in range(len(items_g)):
            gi = items_g[i]["geom_utm"]
            if gi.is_empty:
                continue
            for hi in tree.query(gi):
                j = int(hi)
                if j <= i:
                    continue
                gj_u = items_g[j]["geom_utm"]
                if gj_u.is_empty or not gi.intersects(gj_u):
                    continue
                try:
                    ia = gi.intersection(gj_u).area
                except Exception:
                    ia = 1.0
                if ia > 0.005:
                    n_ov += 1
                    try:
                        new_j = _clean_polygonal(gj_u.difference(gi.buffer(0.03)), min_area_m2=8.0)
                    except Exception:
                        new_j = _clean_polygonal(make_valid(gj_u).difference(make_valid(gi).buffer(0.03)), min_area_m2=8.0)
                    items_g[j]["geom_utm"] = new_j if new_j is not None else Polygon()
        deduped = [x for x in items_g if not x["geom_utm"].is_empty and x["geom_utm"].area >= 8.0]
        print(f"  Round-trip 1e-7 guard pass {rnd+1}: fixed {n_ov} overlaps (remaining {len(deduped)} parcels)")
        if n_ov == 0:
            break

    # Final export with strict make_valid, interior-hole sliver removal, boundary tuck, and unique parcelid
    seen_pid = defaultdict(int)
    out_feats = []
    for it in sorted(deduped, key=lambda x: (int(x["map"]), x["parcelid"])):
        g_final = _clean_polygonal(make_valid(it["geom_utm"]).intersection(bnd_in), min_area_m2=8.0)
        if g_final is None:
            continue
        g_geo = make_valid(set_precision(make_valid(G.to_geo(g_final)), 1e-7))
        if g_geo.geom_type == "GeometryCollection":
            polys = [x for x in g_geo.geoms if x.geom_type in ("Polygon", "MultiPolygon")]
            if not polys:
                continue
            g_geo = unary_union(polys)
        if g_geo.is_empty or not g_geo.is_valid:
            continue
        gj = mapping(g_geo)
        gj["coordinates"] = G.round_coords(gj["coordinates"], 7)
        g_chk = make_valid(shape(gj))
        if g_chk.is_empty:
            continue
        g_utm_chk = G.to_utm(g_chk)
        pid = it["parcelid"]
        seen_pid[pid] += 1
        if seen_pid[pid] > 1:
            pid = f"{pid}-P{seen_pid[pid]}"

        calcacres = round(g_utm_chk.area / G.SQM_PER_ACRE, 4)
        rec = it["rec"]
        taxacres = rec.get("taxacres") if rec else None
        area_ratio = round(calcacres / taxacres, 4) if (taxacres and taxacres > 0) else None
        out_feats.append({
            "type": "Feature",
            "properties": {
                "parcelid": pid,
                "map": it["map"],
                "lot": it["lot"],
                "account": rec.get("account") if rec else None,
                "taxacres": taxacres,
                "calcacres": calcacres,
                "area_ratio": area_ratio,
                "tax_roll_match": it["tax_roll_match"],
                "map_lot_raw": it["map_lot_raw"],
                "owner": rec.get("owner") if rec else None,
                "mailing_addr": rec.get("mailing_addr") if rec else None,
                "situs_addr": rec.get("situs_addr") if rec else None,
                "land_value": rec.get("land_value") if rec else None,
                "building_value": rec.get("building_value") if rec else None,
                "exempt_value": rec.get("exempt_value") if rec else None,
                "total_value": rec.get("total_value") if rec else None,
                "tax_year": rec.get("tax_year") if rec else None,
                "deed_ref": rec.get("deed_ref") if rec else None,
                "sale_date": rec.get("sale_date") if rec else None,
                "sale_price": rec.get("sale_price") if rec else None,
                "zone_land_use": rec.get("zone_land_use") if rec else None,
                "label_raw": it["label_raw"],
                "label_verified": it["label_verified"],
                "source_page": it["source_page"],
                "source_url": C.MAPS_DRIVE_URL,
                "tax_card_url": C.TAX_CARDS_DRIVE_URL,
            },
            "geometry": gj,
        })

    G.write_geojsonl(C.PARCELS_GEOJSONL, out_feats)
    sum_ac = sum(f["properties"]["calcacres"] for f in out_feats)
    n_match = sum(1 for f in out_feats if f["properties"]["tax_roll_match"] != "unmatched")
    n_lbl = sum(1 for f in out_feats if f["properties"]["lot"])
    print(f"Wrote {C.PARCELS_GEOJSONL}: {len(out_feats)} parcels, {n_lbl} labeled, {n_match} linked to tax roll, sum_calcacres={sum_ac:,.1f}")


if __name__ == "__main__":
    main()
