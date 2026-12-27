"""Merge, label-match, dissolve, clip, and enforce zero-overlap on Millinocket, ME parcels.

Priority order:
  * Urban sheets (U01-U19, 1"=100') take precedence over Rural sheets (R01-R08, 1"=500').
  * Within each tier, matched parcels take precedence over unmatched parcels, and smaller
    (more detailed) parcels beat giant background faces.
  * Exact WGS84 7-dp round-trip zero-overlap guard + interior-hole sliver removal (< 25 m^2).
  * Attaches FY27 (4-1-26) Real Estate Tax Commitment Book records (primary + secondary_accounts
    JSONB for multi-account/building-only/mobile-home-park parcels).
"""
from __future__ import annotations
import json
import os
import re
from collections import defaultdict
from shapely.geometry import Polygon, MultiPolygon, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
import geo_utils as G

MIN_PART_SQM = 15.0
MIN_HOLE_SQM = 30.0
MIN_PARCEL_ACRES_URBAN = 0.02
MIN_PARCEL_ACRES_RURAL = 0.08


def _strip_lz(tok: str) -> str:
    s = tok.strip().upper()
    m = re.fullmatch(r"0*(\d+)([A-Z]*)", s)
    return f"{int(m.group(1))}{m.group(2)}" if m else s


def norm_lot(raw: str | None) -> str | None:
    if not raw:
        return None
    s = re.sub(r"\s+", "", str(raw).strip().upper())
    s = s.replace(".", "-").replace("_", "-").replace("\u2013", "-").replace("\u2014", "-")
    # Common OCR letter-for-digit confusions only inside numeric context
    parts = [p for p in s.split("-") if p]
    out = []
    for p in parts:
        # Remove trailing garbage punctuation
        p = re.sub(r"[^0-9A-Z]", "", p)
        if not p:
            continue
        out.append(_strip_lz(p))
    return "-".join(out) if out else None


def _clean_poly(g, min_hole_sqm: float = MIN_HOLE_SQM, min_part_sqm: float = MIN_PART_SQM):
    if g is None or g.is_empty:
        return None
    g = g.buffer(0)
    if g.is_empty:
        return None
    polys = []
    def _collect(x):
        if x.is_empty:
            return
        if x.geom_type == "Polygon":
            if x.area >= min_part_sqm:
                holes = [h for h in x.interiors if Polygon(h).area >= min_hole_sqm]
                p = Polygon(x.exterior, holes).buffer(0)
                if not p.is_empty and p.area >= min_part_sqm:
                    if p.geom_type == "Polygon":
                        polys.append(p)
                    elif p.geom_type == "MultiPolygon":
                        polys.extend([sp for sp in p.geoms if sp.area >= min_part_sqm])
        elif x.geom_type in ("MultiPolygon", "GeometryCollection"):
            for sg in x.geoms:
                _collect(sg)
    _collect(g)
    if not polys:
        return None
    res = unary_union(polys).buffer(0)
    if res.is_empty:
        return None
    if res.geom_type == "Polygon":
        return MultiPolygon([res])
    if res.geom_type == "MultiPolygon":
        return res
    # Extract polygons only
    sub = [sg for sg in res.geoms if sg.geom_type == "Polygon" and sg.area >= min_part_sqm]
    return MultiPolygon(sub) if sub else None


def _build_roll_index(roll: dict):
    exact = defaultdict(list)
    loose = defaultdict(list)
    by_sheet = defaultdict(list)
    for rec in roll["records"]:
        for k in rec.get("keys", []):
            exact[k["canonical_key"]].append(rec)
            loose[k["loose_key"]].append(rec)
            by_sheet[k["map"]].append((k["lot"], rec))
    return exact, loose, by_sheet


def _match_record(sheet: str, lot_norm: str | None, calc_acres: float, exact, loose, by_sheet):
    if not lot_norm:
        return None, "unlabeled"
    ck = f"{sheet}-{lot_norm}"
    lk = ck.replace("-", "")
    if ck in exact:
        return exact[ck], "exact"
    if lk in loose:
        return loose[lk], "loose"
    # Strip trailing letter suffix fallback? Only if area matches within 0.65..1.55!
    # Check single-edit-distance candidate on same sheet with tight area agreement!
    cands = []
    for rlot, rec in by_sheet.get(sheet, []):
        tac = rec.get("acres")
        if tac is None or tac <= 0:
            continue
        ratio = calc_acres / tac
        if not (0.72 <= ratio <= 1.38):
            continue
        # Edit distance 1 check on lot strings
        a, b = lot_norm, rlot
        if abs(len(a) - len(b)) > 1:
            continue
        if len(a) == len(b):
            diffs = sum(1 for x, y in zip(a, b) if x != y)
            if diffs == 1:
                cands.append((abs(ratio - 1.0), rec))
        else:
            s_short, s_long = (a, b) if len(a) < len(b) else (b, a)
            for i in range(len(s_long)):
                if s_long[:i] + s_long[i + 1:] == s_short:
                    cands.append((abs(ratio - 1.0), rec))
                    break
    if len(cands) == 1:
        return [cands[0][1]], "ocr_repaired"
    if len(cands) > 1:
        cands.sort(key=lambda x: x[0])
        if cands[0][0] < 0.08 and cands[1][0] > 0.20:
            return [cands[0][1]], "ocr_repaired"
    return None, "unmatched"


def _acct_to_props(recs: list[dict] | None, match_kind: str) -> dict:
    if not recs:
        return {"tax_roll_match": match_kind}
    # Primary record = largest total_value (or largest acres) among matched accounts
    recs_sorted = sorted(recs, key=lambda r: (-(r.get("acres") or 0), -(r.get("total_value") or 0), r["account"]))
    p = recs_sorted[0]
    sec = []
    for r in recs_sorted[1:]:
        sec.append({
            "account": r["account"],
            "map_lot_raw": r.get("map_lot_raw"),
            "owner": r.get("owner"),
            "acres": r.get("acres"),
            "total_value": r.get("total_value"),
            "situs_addr": r.get("situs_addr"),
        })
    return {
        "tax_roll_match": match_kind,
        "tax_account": p["account"],
        "map_lot_raw": p.get("map_lot_raw"),
        "taxyear": p.get("taxyear", 2026),
        "owner": p.get("owner"),
        "mailing_addr": p.get("mailing_addr"),
        "owner_city": p.get("owner_city"),
        "owner_state": p.get("owner_state"),
        "owner_zip": p.get("owner_zip"),
        "situs_addr": p.get("situs_addr"),
        "taxacres": p.get("acres"),
        "land_value": p.get("land_value"),
        "building_value": p.get("building_value"),
        "exempt_value": p.get("exempt_value"),
        "total_value": p.get("total_value"),
        "tax_amount": p.get("tax_amount"),
        "exemptions": p.get("exemptions") or [],
        "deed_ref": p.get("deed_ref"),
        "book": p.get("book"),
        "page": p.get("page"),
        "sale_date": p.get("sale_date"),
        "secondary_accounts": sec if sec else None,
    }


def _zero_overlap_pass(items: list[dict]) -> list[dict]:
    """Difference lower-priority polygons against higher-priority ones so overlaps == 0.00 m^2."""
    # Sort: priority (0=urban/inset, 1=rural small, 2=rural large), matched before unmatched, smaller area first
    items.sort(key=lambda it: (
        it.get("priority", 0 if it["sheet"].startswith("U") else 1),
        0 if it["props"].get("tax_account") else 1,
        it["geom"].area,
    ))
    kept = []
    accepted_geoms = []
    for it in items:
        g = it["geom"]
        if accepted_geoms:
            tree = STRtree(accepted_geoms) if len(accepted_geoms) % 500 == 0 else None
            # Actually fast STRtree rebuilt incrementally in batches: use simple bbox list?
            pass
    # Clean fast batch STRtree: check against all previously accepted geoms via spatial index
    # Tier 1: resolve inside each sheet first, then across sheets (ultra-fast O(N log N))
    by_sheet = defaultdict(list)
    for it in items:
        by_sheet[it["sheet"]].append(it)
    after_sheet = []
    for s, slist in by_sheet.items():
        geoms = [it["geom"] for it in slist]
        tree = STRtree(geoms)
        for i, it in enumerate(slist):
            g = it["geom"]
            for j in tree.query(g):
                if j >= i:
                    continue
                inter = g.intersection(slist[j]["geom"])
                if inter.area > 0.005:
                    g = g.difference(slist[j]["geom"])
                    if g.is_empty:
                        break
            g = _clean_poly(g)
            if g is not None:
                it["geom"] = g
                after_sheet.append(it)

    # Tier 2: cross-sheet (priority 0 beats 1 beats 2, matched beats unmatched, smaller beats larger)
    after_sheet.sort(key=lambda it: (
        it.get("priority", 0 if it["sheet"].startswith("U") else 1),
        0 if it["props"].get("tax_account") else 1,
        it["geom"].area,
    ))
    geoms = [it["geom"] for it in after_sheet]
    tree = STRtree(geoms)
    final_items = []
    removed = set()
    for i, it in enumerate(after_sheet):
        g = it["geom"]
        for j in tree.query(g):
            if j >= i or j in removed:
                continue
            inter = g.intersection(after_sheet[j]["geom"])
            if inter.area > 0.005:
                g = g.difference(after_sheet[j]["geom"])
                if g.is_empty:
                    break
        g = _clean_poly(g)
        if g is None:
            removed.add(i)
            continue
        it["geom"] = g
        after_sheet[i]["geom"] = g
        final_items.append(it)
    return final_items


def _wgs84_exact_zero_overlap(items: list[dict]) -> list[dict]:
    """Iterative WGS84 7-dp precision difference guard ensuring 0 overlaps > 0.01 m^2."""
    from shapely import set_precision
    for it in items:
        gj = G.geom_to_geo_json(it["geom"], ndigits=7)
        it["geom_4326"] = set_precision(shape(gj).buffer(0), 1e-7).buffer(0)
        it["geom"] = G.to_utm(it["geom_4326"]).buffer(0)

    for _pass in range(3):
        geoms_utm = [it["geom"] if (it["geom"] is not None and not it["geom"].is_empty) else Polygon() for it in items]
        tree = STRtree(geoms_utm)
        n_fixed = 0
        for i, it in enumerate(items):
            g_utm = it["geom"]
            if g_utm is None or g_utm.is_empty:
                continue
            g4326 = it["geom_4326"]
            changed = False
            for j in tree.query(g_utm):
                if j >= i:
                    continue
                other_u = items[j]["geom"]
                if other_u is None or other_u.is_empty:
                    continue
                inter = g_utm.intersection(other_u)
                if inter.area > 0.002:
                    g4326 = g4326.buffer(0).difference(items[j]["geom_4326"].buffer(0))
                    changed = True
            if changed:
                g4326 = set_precision(g4326.buffer(0), 1e-7).buffer(0)
                gu = _clean_poly(G.to_utm(g4326))
                if gu is None:
                    it["geom"] = None
                    it["geom_4326"] = None
                else:
                    if _pass >= 1:
                        gu = _clean_poly(gu.buffer(-0.02))
                    if gu is None:
                        it["geom"] = None
                        it["geom_4326"] = None
                    else:
                        it["geom_4326"] = set_precision(G.to_geo(gu).buffer(0), 1e-7).buffer(0)
                        it["geom"] = _clean_poly(G.to_utm(it["geom_4326"]))
                n_fixed += 1
        print(f"  WGS84 zero-overlap pass {_pass + 1}: fixed {n_fixed} polygons")
        if n_fixed == 0:
            break

    kept = []
    for it in items:
        if it["geom"] is None or it["geom"].is_empty:
            continue
        it["geo_json"] = G.geom_to_geo_json(it["geom"], ndigits=7)
        kept.append(it)
    return kept


def main():
    C.ensure_dirs()
    tfs = G.load_transforms()
    roll = json.load(open(C.TAX_ROLL_JSON))
    bnd = G.load_boundary_utm()
    exact, loose, by_sheet = _build_roll_index(roll)

    raw_items = []
    sheet_stats = {}
    for sheet in C.ALL_SHEETS:
        rp = os.path.join(C.WORK_DIR, f"{sheet}.raw_polys.json")
        lp = os.path.join(C.WORK_DIR, f"{sheet}.labels.json")
        if not os.path.exists(rp):
            continue
        pdata = json.load(open(rp))
        labels = {}
        if os.path.exists(lp):
            for r in json.load(open(lp))["labels"]:
                labels[r["id"]] = r
        tf = tfs[sheet]
        is_rural = sheet.startswith("R")
        min_ac = MIN_PARCEL_ACRES_RURAL if is_rural else MIN_PARCEL_ACRES_URBAN
        kept_s = 0
        matched_s = 0
        for p in pdata["polys"]:
            if p.get("likely_road") or p.get("likely_water"):
                continue
            # Drop neatline/margin frame boxes (L-shaped yellow bands around sheets!)
            x0, y0, x1, y1 = p["bbox"]
            bw, bh = x1 - x0, y1 - y0
            if p.get("touches_frame", 0) >= 1 and (bw > 900 or bh > 700):
                continue
            if not is_rural and (bw > 2400 or bh > 1500):
                continue
            if p.get("compact", 1.0) < 0.09 and (bw > 700 or bh > 700):
                continue
            ext = [G.px_to_utm_similarity(x, y, tf) for x, y in p["rings"][0]]
            hs = [[G.px_to_utm_similarity(x, y, tf) for x, y in h] for h in p["rings"][1:]]
            g = _clean_poly(Polygon(ext, hs))
            if g is None:
                continue
            ac_raw = g.area / G.SQM_PER_ACRE
            # Large rural faces (> 15 ac) come cleanly from rural_overrides.py (avoids duplicate __2 & bad OCR repairs!)
            if is_rural and ac_raw > 15.0:
                continue
            # Restore ~1.5 px inward erosion from MORPH_CLOSE(3x3, iter=2) on urban parcels (< 5 ac)
            if not is_rural and ac_raw < 5.0:
                g = _clean_poly(g.buffer(0.42))
                if g is None:
                    continue
            # Clip strictly to Millinocket town boundary
            g = _clean_poly(g.intersection(bnd))
            if g is None:
                continue
            ac = g.area / G.SQM_PER_ACRE
            if ac < min_ac:
                continue
            if not is_rural and ac > 120.0:
                continue
            lbl_rec = labels.get(p["id"], {})
            lot_raw = lbl_rec.get("lot_ocr")
            lot_n = norm_lot(lot_raw)
            recs, mkind = _match_record(sheet, lot_n, ac, exact, loose, by_sheet)
            # Drop leftover narrow outer-sheet blank corridors that have no tax-roll match
            if not recs and (p.get("touches_frame", 0) >= 1 and ac > (1.5 if not is_rural else 5.0)):
                continue
            props = _acct_to_props(recs, mkind)
            tax_ac = props.get("taxacres")
            props.update({
                "parcelid": f"{sheet}-{lot_n}" if lot_n else f"{sheet}-UNL-{p['id']}",
                "map": sheet,
                "lot": lot_n,
                "lot_raw": lot_raw,
                "is_partial": False,
                "calcacres": round(ac, 4),
                "area_ratio": round(ac / tax_ac, 3) if (tax_ac and tax_ac > 0) else None,
                "source_sheet": f"Map-{sheet}.pdf",
                "source_url": C.sheet_pdf_url(sheet),
                "tax_roll_url": C.COMMITMENT_URL,
                "note": None,
            })
            if props.get("tax_account"):
                matched_s += 1
            kept_s += 1
            raw_items.append({"sheet": sheet, "geom": g, "props": props})
        sheet_stats[sheet] = {"kept": kept_s, "matched": matched_s}
        print(f"Sheet {sheet}: kept={kept_s:3d} matched={matched_s:3d}")

    # Load R07_INSET subdivision lots (3-1..3-24)
    from rural_overrides import RURAL_LARGE_LOT_MAP, RURAL_LARGE_CROSS_SHEET, R07_INSET_LOT_MAP
    inset_p = os.path.join(C.WORK_DIR, "R07_INSET.raw_polys.json")
    if os.path.exists(inset_p) and "R07_INSET" in tfs:
        idata = json.load(open(inset_p))
        tf_in = tfs["R07_INSET"]
        for p in idata["polys"]:
            lot_n = R07_INSET_LOT_MAP.get(p["id"])
            if not lot_n:
                continue
            ext = [G.px_to_utm_similarity(x, y, tf_in) for x, y in p["rings"][0]]
            g = _clean_poly(Polygon(ext).intersection(bnd))
            if g is None or g.area / G.SQM_PER_ACRE < 0.05:
                continue
            ac = g.area / G.SQM_PER_ACRE
            recs, mkind = _match_record("R07", lot_n, ac, exact, loose, by_sheet)
            props = _acct_to_props(recs, mkind if recs else "unmatched")
            tac = props.get("taxacres")
            props.update({
                "parcelid": f"R07-{lot_n}", "map": "R07", "lot": lot_n, "lot_raw": lot_n,
                "is_partial": False, "calcacres": round(ac, 4),
                "area_ratio": round(ac / tac, 3) if (tac and tac > 0) else None,
                "source_sheet": "Map-R07.pdf (1\"=300' inset)", "source_url": C.sheet_pdf_url("R07"),
                "tax_roll_url": C.COMMITMENT_URL, "note": "Extracted from R07 1\"=300' inset",
            })
            raw_items.append({"sheet": "R07", "geom": g, "props": props, "priority": 0})

    # Load large dashed-closed rural parcels (R01-R08), dissolving same-owner multi-part blocks!
    rural_groups = defaultdict(list)
    for sheet in C.RURAL_SHEETS:
        rlp = os.path.join(C.WORK_DIR, f"{sheet}.rural_large.json")
        if not os.path.exists(rlp):
            continue
        rdata = json.load(open(rlp))
        tf = tfs[sheet]
        lmap = RURAL_LARGE_LOT_MAP.get(sheet, {})
        for p in rdata["polys"]:
            pid_idx = p["id"]
            if (sheet, pid_idx) in RURAL_LARGE_CROSS_SHEET:
                t_sheet, lot_n = RURAL_LARGE_CROSS_SHEET[(sheet, pid_idx)]
            elif pid_idx in lmap:
                t_sheet, lot_n = sheet, lmap[pid_idx]
            else:
                continue
            ext = [G.px_to_utm_similarity(x, y, tf) for x, y in p["rings"][0]]
            g = _clean_poly(Polygon(ext).intersection(bnd))
            if g is None or g.area / G.SQM_PER_ACRE < 1.0:
                continue
            rural_groups[(t_sheet, lot_n)].append((sheet, g))
    for (t_sheet, lot_n), parts in rural_groups.items():
        g = _clean_poly(unary_union([pg for _, pg in parts]))
        if g is None:
            continue
        ac = g.area / G.SQM_PER_ACRE
        recs, mkind = _match_record(t_sheet, lot_n, ac, exact, loose, by_sheet)
        props = _acct_to_props(recs, f"rural_{mkind}" if recs else "unmatched")
        tac = props.get("taxacres")
        src_sheets = sorted({s for s, _ in parts})
        props.update({
            "parcelid": f"{t_sheet}-{lot_n}", "map": t_sheet, "lot": lot_n, "lot_raw": lot_n,
            "is_partial": len(src_sheets) > 1, "calcacres": round(ac, 4),
            "area_ratio": round(ac / tac, 3) if (tac and tac > 0) else None,
            "source_sheet": ",".join(f"Map-{s}.pdf" for s in src_sheets),
            "source_url": C.sheet_pdf_url(t_sheet),
            "tax_roll_url": C.COMMITMENT_URL, "note": "Large rural parcel (dashed-line closed)",
        })
        raw_items.append({"sheet": t_sheet, "geom": g, "props": props, "priority": 2})

    print(f"Total pre-merge parcels: {len(raw_items)}")
    merged = _zero_overlap_pass(raw_items)
    print(f"After zero-overlap pass: {len(merged)}")
    final = _wgs84_exact_zero_overlap(merged)
    print(f"After WGS84 7-dp pass: {len(final)}")

    # Refresh calcacres/area_ratio + deduplicate parcelids cleanly
    seen_pid = defaultdict(int)
    feats = []
    by_s_out = defaultdict(list)
    for it in final:
        p = it["props"]
        ac = it["geom"].area / G.SQM_PER_ACRE
        p["calcacres"] = round(ac, 4)
        tac = p.get("taxacres")
        p["area_ratio"] = round(ac / tac, 3) if (tac and tac > 0) else None
        pid = p["parcelid"]
        seen_pid[pid] += 1
        if seen_pid[pid] > 1:
            p["parcelid"] = f"{pid}__{seen_pid[pid]}"
            p["is_partial"] = True
        ft = {"type": "Feature", "properties": p, "geometry": it["geo_json"]}
        feats.append(ft)
        by_s_out[it["sheet"]].append(ft)

    G.write_geojsonl(C.PARCELS_GEOJSONL, feats)
    for s, sfeats in by_s_out.items():
        G.write_geojsonl(os.path.join(C.PARCELS_BY_SHEET_DIR, f"{s}.geojsonl"), sfeats)
    print(f"Wrote {len(feats)} features to {C.PARCELS_GEOJSONL}")


if __name__ == "__main__":
    main()
