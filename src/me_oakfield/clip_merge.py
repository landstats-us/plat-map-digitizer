"""Stage 5: Transform vectorized Oakfield polygons to UTM19N/WGS84, enforce inset-over-rural
precedence + zero-overlap + interior-hole-sliver-free planar coverage, reconcile against the
2020 Real Estate Tax Commitment Book, and render qa/oakfield/final_parcels_vs_tiger.png.
"""
from __future__ import annotations
import json
import os
import re
from collections import defaultdict
import numpy as np
from shapely import STRtree, make_valid
from shapely.geometry import MultiPolygon, Polygon, mapping
from shapely.ops import unary_union
import config as C
import geo_utils as G
import georeference as GR

OVERRIDES_JSON = os.path.join(C.PKG_DIR, "label_overrides.json")
GEOREF_JSON = os.path.join(C.WORK_DIR, "georef.json")
MIN_HOLE_AREA_M2 = 150.0
MIN_PART_AREA_RURAL_M2 = 150.0
MIN_PART_AREA_INSET_M2 = 60.0
SIMPLIFY_TOL_M = 0.8


def _sheet_sort_key(k: str):
    m = re.fullmatch(r"(\d+)([A-Z]*)", str(k))
    return (int(m.group(1)), m.group(2)) if m else (999, str(k))


def _norm_lot_key(lot: str | None) -> str | None:
    if not lot:
        return None
    s = str(lot).strip().upper()
    s = re.sub(r"^P/?O\s*", "", s)
    s = re.sub(r"\s+", "", s)
    s = s.replace(".", "-")
    parts = []
    for seg in s.split("-"):
        m = re.fullmatch(r"0*(\d+)([A-Z]*)", seg)
        parts.append(f"{int(m.group(1))}{m.group(2)}" if m else seg)
    out = "-".join(parts)
    while out.endswith("-0") and "-" in out:
        out = out[:-2]
    return out


def _canonical_target(sheet: str, lot: str | None):
    if not lot:
        return sheet, None
    s = str(lot).strip().upper()
    if s in ("DROP", "IGNORE", "EXTERIOR", "ROAD", "WATER"):
        return sheet, s
    m = re.fullmatch(r"P/?O\s*(\d+[A-Z]?)\s*-\s*([0-9A-Z.-]+)", s)
    if m:
        mp = m.group(1)
        m_mp = re.fullmatch(r"0*(\d+)([A-Z]?)", mp)
        tmap = f"{int(m_mp.group(1))}{m_mp.group(2)}" if m_mp else mp
        return tmap, _norm_lot_key(m.group(2))
    return sheet, _norm_lot_key(s)


def _strip_sliver_holes(geom, min_hole_m2: float = MIN_HOLE_AREA_M2, min_part_m2: float = 100.0):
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


_NUM_TO_LET = {str(i): chr(64 + i) for i in range(1, 27)}


def _lot_aliases(val: str) -> list[str]:
    """Generate Oakfield map<->TRIO aliases: Sewall uses '20-3', TRIO uses '20-C' or '20-003'."""
    out = [val]
    alt1 = re.sub(r"-([A-Z])$", r"\1", val)
    if alt1 not in out:
        out.append(alt1)
    m = re.fullmatch(r"(\d+)-(\d+)", val)
    if m and m.group(2) in _NUM_TO_LET:
        let = _NUM_TO_LET[m.group(2)]
        for cand in (f"{m.group(1)}-{let}", f"{m.group(1)}{let}"):
            if cand not in out:
                out.append(cand)
    return out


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
        for key_d, val in ((exact, lf), (by_lot, lt), (by_base, lb)):
            if not val:
                continue
            if key_d is by_lot and val == lf:
                continue
            for alt in _lot_aliases(val):
                key_d[(m, alt)].append(a)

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

    aliases = _lot_aliases(tlot)
    if any((tmap, a) in exact for a in aliases):
        for a in aliases:
            add(exact.get((tmap, a), []))
        for a in aliases:
            add(by_lot.get((tmap, a), []))
        kind = "exact"
    elif any((tmap, a) in by_lot for a in aliases):
        for a in aliases:
            add(by_lot.get((tmap, a), []))
        kind = "lot"
    elif "-" in tlot and (tmap, tlot.split("-")[0]) in by_base:
        add([r for r in by_base[(tmap, tlot.split("-")[0])] if r.get("is_sub_on") or r.get("lot") == tlot.split("-")[0]])
        kind = "base" if recs else "unmatched"
    elif any((tmap, a) in by_base for a in aliases):
        for a in aliases:
            add(by_base.get((tmap, a), []))
        kind = "base"
    else:
        return "unmatched", []
    if not recs:
        return "unmatched", []
    recs.sort(key=lambda r: (1 if r.get("is_sub_on") else 0, -(r.get("land_value") or 0), -(r.get("total_value") or 0), r["account"]))
    return kind, recs


def _transform_poly_to_utm(p: dict, tr: dict) -> Polygon | MultiPolygon | None:
    rings_utm = []
    for rg in p["rings"]:
        arr = np.asarray(rg, dtype=np.float64)
        e, n = GR.transform_pts(arr, tr["cx_px"], tr["cy_px"], tr["scale_m_per_px"], tr["theta_ccw_deg"], tr["e0"], tr["n0"])
        rings_utm.append(np.column_stack([e, n]))
    if len(rings_utm[0]) < 4:
        return None
    try:
        g = Polygon(rings_utm[0], rings_utm[1:])
        if not g.is_valid:
            g = make_valid(g)
        g = G.to_multipolygon(g)
        if g is None:
            return None
        g = g.simplify(SIMPLIFY_TOL_M, preserve_topology=True)
        if not g.is_valid:
            g = make_valid(g)
        return G.to_multipolygon(g)
    except Exception:
        return None


def _account_summary(a: dict) -> dict:
    return {
        "account": a["account"],
        "map_lot_raw": a.get("map_lot_raw"),
        "owner": a.get("owner"),
        "situs_addr": a.get("situs_addr"),
        "acres": a.get("acres"),
        "land_value": a.get("land_value"),
        "building_value": a.get("building_value"),
        "exempt_value": a.get("exempt_value"),
        "total_value": a.get("total_value"),
        "tax_amount": a.get("tax_amount"),
        "is_sub_on": bool(a.get("is_sub_on", False)),
    }


def merge():
    C.ensure_dirs()
    georef = json.load(open(GEOREF_JSON))
    roll = json.load(open(C.TAX_ROLL_JSON))
    overrides = json.load(open(OVERRIDES_JSON)) if os.path.exists(OVERRIDES_JSON) else {}
    bdy_utm = G.load_boundary_utm()
    exact, by_lot, by_base = _build_roll_index(roll)

    candidates = []
    for s in C.ALL_SHEETS:
        if s not in georef:
            continue
        pp = os.path.join(C.WORK_DIR, f"map_{s.lower()}.polys.json")
        if not os.path.exists(pp):
            continue
        pdata = json.load(open(pp))
        lp = os.path.join(C.WORK_DIR, f"map_{s.lower()}.labels.json")
        labels = json.load(open(lp)) if os.path.exists(lp) else {}
        ov_s = overrides.get(s, {})
        tr = georef[s]
        is_inset = s in C.INSET_SHEETS
        min_part_m2 = MIN_PART_AREA_INSET_M2 if is_inset else MIN_PART_AREA_RURAL_M2

        for p in pdata["parcels"]:
            pid = str(p["id"])
            rec = labels.get(pid, {})
            lot_use = ov_s.get(pid, rec.get("lot"))
            verified = pid in ov_s
            tmap, tlot = _canonical_target(s, lot_use)
            if tlot in ("DROP", "IGNORE", "EXTERIOR", "ROAD", "WATER"):
                continue
            g_utm = _transform_poly_to_utm(p, tr)
            if g_utm is None or g_utm.is_empty:
                continue
            g_utm = g_utm.intersection(bdy_utm)
            g_utm = _strip_sliver_holes(g_utm, MIN_HOLE_AREA_M2, min_part_m2)
            if g_utm is None or g_utm.is_empty:
                continue
            match_kind, recs = _match_accounts(tmap, tlot, exact, by_lot, by_base)
            candidates.append({
                "sheet": s,
                "is_inset": is_inset,
                "orig_id": p["id"],
                "tmap": tmap,
                "tlot": tlot,
                "label_raw": rec.get("raw", ""),
                "label_verified": verified,
                "map_acres": rec.get("acres"),
                "match_kind": match_kind,
                "recs": recs,
                "geom": g_utm,
                "area": g_utm.area,
                "min_part_m2": min_part_m2,
                "source_url": C.SHEETS[s]["url"],
            })

    candidates.sort(key=lambda c: (
        0 if c["label_verified"] else 1,
        0 if c["is_inset"] else 1,
        0 if c["match_kind"] != "unmatched" else 1,
        c["area"],
        _sheet_sort_key(c["sheet"]),
        c["orig_id"],
    ))

    # Incremental UTM zero-overlap pass
    kept_geoms = []
    kept_items = []
    tree = None
    for idx_c, c in enumerate(candidates):
        g = c["geom"]
        if kept_geoms:
            if idx_c % 40 == 0 or tree is None:
                tree = STRtree(kept_geoms)
            start_recent = max(0, len(kept_geoms) - 42)
            idxs = set(int(j) for j in tree.query(g)) | set(range(start_recent, len(kept_geoms)))
            hits = [kept_geoms[j] for j in idxs if j < len(kept_geoms) and kept_geoms[j].intersects(g)]
            if hits:
                u_b = unary_union(hits)
                if u_b.intersects(g):
                    g = g.difference(u_b)
                    g = _strip_sliver_holes(g, MIN_HOLE_AREA_M2, c["min_part_m2"])
                    if g is None or g.is_empty:
                        continue
        c["geom"] = g
        c["area"] = g.area
        kept_geoms.append(g)
        kept_items.append(c)
        if len(kept_geoms) % 25 == 0:
            tree = STRtree(kept_geoms)

    # Convert to WGS84 snapped to 1e-7, subtracting 4cm UTM hairline buffer before snapping
    wgs_geoms, wgs_items = [], []
    for c in kept_items:
        g_wgs = G.clean_wgs84(G.to_geo(c["geom"]))
        if g_wgs is None or g_wgs.is_empty:
            continue
        wgs_geoms.append(g_wgs)
        wgs_items.append(c)

    order = sorted(range(len(wgs_items)), key=lambda i: (
        0 if wgs_items[i]["label_verified"] else 1,
        0 if wgs_items[i]["is_inset"] else 1,
        0 if wgs_items[i]["match_kind"] != "unmatched" else 1,
        wgs_items[i]["area"],
    ))
    kept_wgs_map = {}
    kept_wgs_list = []
    wtree = None
    for k, i in enumerate(order):
        g = wgs_geoms[i]
        if kept_wgs_list:
            if wtree is None or k % 40 == 0:
                wtree = STRtree(kept_wgs_list)
            recent_start = max(0, len(kept_wgs_list) - 42)
            idxs = set(int(j) for j in wtree.query(g)) | set(range(recent_start, len(kept_wgs_list)))
            hits = [kept_wgs_list[j] for j in idxs if kept_wgs_list[j].intersects(g)]
            if hits:
                g_utm = G.to_utm(g)
                h_utm = unary_union([G.to_utm(h).buffer(0.04) for h in hits if h.intersects(g)])
                if h_utm.intersects(g_utm):
                    g_utm = g_utm.difference(h_utm)
                    g_utm = _strip_sliver_holes(g_utm, MIN_HOLE_AREA_M2, wgs_items[i]["min_part_m2"])
                    if g_utm is None or g_utm.is_empty:
                        continue
                    g = G.clean_wgs84(G.to_geo(g_utm))
                    if g is None or g.is_empty:
                        continue
        g_utm_chk = _strip_sliver_holes(G.to_utm(g), MIN_HOLE_AREA_M2, wgs_items[i]["min_part_m2"])
        if g_utm_chk is None or g_utm_chk.is_empty:
            continue
        if (
            len(G.to_multipolygon(g_utm_chk).geoms) != len(g.geoms)
            or sum(len(p.interiors) for p in g_utm_chk.geoms) != sum(len(p.interiors) for p in g.geoms)
        ):
            g = G.clean_wgs84(G.to_geo(g_utm_chk))
            if g is None or g.is_empty:
                continue
        if G.geodesic_area_m2(g) < wgs_items[i]["min_part_m2"]:
            continue
        kept_wgs_map[i] = g
        kept_wgs_list.append(g)

    surv_items = [wgs_items[i] for i in sorted(kept_wgs_map)]
    surv_wgs = [kept_wgs_map[i] for i in sorted(kept_wgs_map)]

    best_poly_for_acct = {}
    for si, c in enumerate(surv_items):
        calc_ac = G.geodesic_area_acres(surv_wgs[si])
        for r in c["recs"]:
            if r.get("is_sub_on"):
                continue
            tac = r.get("acres")
            log_err = abs(np.log(calc_ac / float(tac))) if (tac and tac > 0 and calc_ac > 0) else 1.5
            sc = (
                0 if c["label_verified"] else 1,
                0 if c["match_kind"] == "exact" else (1 if c["match_kind"] == "lot" else 2),
                0 if c["is_inset"] else 1,
                round(log_err, 3),
                -calc_ac,
            )
            cur = best_poly_for_acct.get(r["account"])
            if cur is None or sc < cur[0]:
                best_poly_for_acct[r["account"]] = (sc, si)

    seen_primary_accts = set()
    features = []
    by_sheet = defaultdict(list)

    for si, c in enumerate(surv_items):
        g_wgs = surv_wgs[si]
        calcacres = round(G.geodesic_area_acres(g_wgs), 4)
        tmap = c["tmap"]
        tlot = c["tlot"]
        if tmap == "0" or not tmap:
            tmap = c["sheet"]
            tlot = None
        parcelid = f"{tmap}-{tlot}" if tlot else f"{tmap}-U{c['orig_id']}"

        recs = c["recs"]
        primary = None
        secondary = []
        match_kind = c["match_kind"]
        if recs:
            preferred = [
                r for r in recs
                if r["account"] not in seen_primary_accts
                and best_poly_for_acct.get(r["account"], (None, -1))[1] == si
            ]
            unclaimed = preferred or [r for r in recs if r["account"] not in seen_primary_accts]
            if unclaimed:
                cand_p = unclaimed[0]
                tac = cand_p.get("acres")
                if not c["label_verified"] and tac and tac > 0 and (calcacres / float(tac) > 12.0 or calcacres / float(tac) < 0.05):
                    primary = None
                    secondary = []
                    match_kind = "unmatched"
                else:
                    primary = cand_p
                    seen_primary_accts.add(primary["account"])
                    secondary = [_account_summary(r) for r in recs if r["account"] != primary["account"]]
                    if primary["account"] != recs[0]["account"]:
                        match_kind = f"{match_kind}_sec"
            else:
                primary = None
                secondary = [_account_summary(r) for r in recs]
                match_kind = f"{match_kind}_dup"

        taxacres = primary.get("acres") if primary else None
        map_acres = c.get("map_acres")
        ref_ac = taxacres if (taxacres and taxacres > 0) else (map_acres if (map_acres and map_acres > 0) else None)
        area_ratio = round(calcacres / ref_ac, 4) if ref_ac else None

        props = {
            "parcelid": parcelid,
            "map": tmap,
            "lot": tlot,
            "taxacres": taxacres,
            "map_acres": map_acres,
            "calcacres": calcacres,
            "area_ratio": area_ratio,
            "tax_roll_match": match_kind,
            "tax_account": primary["account"] if primary else None,
            "map_lot_raw": primary.get("map_lot_raw") if primary else None,
            "is_multi_lot": bool(primary and primary.get("map_lot_raw") and ("&" in primary["map_lot_raw"] or "," in primary["map_lot_raw"])),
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
            "secondary_accounts": secondary if secondary else None,
            "label_raw": c["label_raw"][:400] if c["label_raw"] else None,
            "label_verified": c["label_verified"],
            "source_sheet": c["sheet"],
            "source_url": c["source_url"],
            "tax_roll_url": C.COMMITMENT_URL,
        }
        ft = {"type": "Feature", "properties": props, "geometry": mapping(g_wgs)}
        features.append(ft)
        by_sheet[c["sheet"]].append(ft)

    G.write_geojsonl(C.PARCELS_GEOJSONL, features)
    for s, fts in by_sheet.items():
        G.write_geojsonl(os.path.join(C.BY_SHEET_DIR, f"map_{s.lower()}.geojsonl"), fts)

    linked_accts = set(seen_primary_accts)
    for ft in features:
        for sa in (ft["properties"].get("secondary_accounts") or []):
            linked_accts.add(sa["account"])
    missing = [
        {"account": a["account"], "map_lot_raw": a["map_lot_raw"], "map": a["map"], "lot_full": a["lot_full"],
         "owner": a["owner"], "acres": a["acres"], "total_value": a["total_value"]}
        for a in roll["accounts"]
        if a.get("map_lot_raw") and a.get("map") != "99" and a["account"] not in linked_accts
    ]
    rec_out = {
        "n_polygons": len(features),
        "n_linked_primary": len(seen_primary_accts),
        "n_linked_including_secondary": len(linked_accts),
        "n_roll_with_maplot_excl_99": sum(1 for a in roll["accounts"] if a.get("map_lot_raw") and a.get("map") != "99"),
        "n_missing_accounts": len(missing),
        "sum_calcacres": round(sum(ft["properties"]["calcacres"] for ft in features), 1),
        "missing_by_map": dict(sorted(
            {m: sum(1 for x in missing if x["map"] == m) for m in {x["map"] for x in missing}}.items(),
            key=lambda kv: _sheet_sort_key(kv[0]),
        )),
        "missing_sample": missing[:80],
    }
    with open(os.path.join(C.OUTPUT_DIR, "reconciliation_2020.json"), "w") as f:
        json.dump(rec_out, f, indent=2)
    print(json.dumps({k: v for k, v in rec_out.items() if k != "missing_sample"}, indent=2))

    qa_items = [
        {"geom": G.to_utm(g), "match_kind": ft["properties"]["tax_roll_match"]}
        for ft, g in zip(features, surv_wgs)
    ]
    _render_final_qa(qa_items, bdy_utm)


def _render_final_qa(final_items, bdy_utm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPoly
    from matplotlib.collections import PatchCollection

    roads = [g for p, g in G.load_edges_utm("road") if p.get("class") not in ("footway", "path", "steps", "track")]
    hydro = [g for _, g in G.load_edges_utm("hydro")]

    fig, axes = plt.subplots(1, 2, figsize=(20, 10), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    patches_linked, patches_un = [], []
    for c in final_items:
        mp = G.to_multipolygon(c["geom"])
        if not mp:
            continue
        target = patches_linked if c["match_kind"] != "unmatched" else patches_un
        for poly in mp.geoms:
            target.append(MplPoly(np.asarray(poly.exterior.coords), closed=True))

    if patches_linked:
        ax.add_collection(PatchCollection(patches_linked, facecolor="#74c476", edgecolor="#1b4332", linewidth=0.35, alpha=0.65))
    if patches_un:
        ax.add_collection(PatchCollection(patches_un, facecolor="#fdae6b", edgecolor="#8c2d04", linewidth=0.35, alpha=0.65))
    for g in hydro:
        for pt in (list(g.geoms) if hasattr(g, "geoms") else [g]):
            if hasattr(pt, "coords"):
                cs = np.asarray(pt.coords)
                ax.plot(cs[:, 0], cs[:, 1], color="#2171b5", lw=0.7, alpha=0.7)
    for g in roads:
        for pt in (list(g.geoms) if hasattr(g, "geoms") else [g]):
            if hasattr(pt, "coords"):
                cs = np.asarray(pt.coords)
                ax.plot(cs[:, 0], cs[:, 1], color="#333333", lw=0.5, alpha=0.55)
    bdy_poly = max(bdy_utm.geoms, key=lambda g: g.area) if hasattr(bdy_utm, "geoms") else bdy_utm
    bx, by = bdy_poly.exterior.xy
    ax.plot(bx, by, "k--", lw=2.0)
    minx, miny, maxx, maxy = bdy_utm.bounds
    ax.set_xlim(minx - 400, maxx + 400)
    ax.set_ylim(miny - 400, maxy + 400)
    ax.set_aspect("equal")
    ax.set_title(f"Oakfield ME Final Parcels ({len(final_items)} polys) vs TIGER 2300354385 & Overture")

    ax2 = axes[1]
    if patches_linked:
        ax2.add_collection(PatchCollection(patches_linked, facecolor="#74c476", edgecolor="#1b4332", linewidth=0.45, alpha=0.65))
    if patches_un:
        ax2.add_collection(PatchCollection(patches_un, facecolor="#fdae6b", edgecolor="#8c2d04", linewidth=0.45, alpha=0.65))
    for g in hydro:
        for pt in (list(g.geoms) if hasattr(g, "geoms") else [g]):
            if hasattr(pt, "coords"):
                cs = np.asarray(pt.coords)
                ax2.plot(cs[:, 0], cs[:, 1], color="#2171b5", lw=1.1, alpha=0.8)
    for g in roads:
        for pt in (list(g.geoms) if hasattr(g, "geoms") else [g]):
            if hasattr(pt, "coords"):
                cs = np.asarray(pt.coords)
                ax2.plot(cs[:, 0], cs[:, 1], color="#111111", lw=0.85, alpha=0.75)
    ax2.plot(bx, by, "k--", lw=1.5)
    ax2.set_xlim(564100, 566600)
    ax2.set_ylim(5103800, 5107800)
    ax2.set_aspect("equal")
    ax2.set_title("Village / West Strip Zoom (Maps 14-21)")

    plt.tight_layout()
    out_p = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    plt.savefig(out_p, dpi=150)
    plt.close(fig)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    merge()
