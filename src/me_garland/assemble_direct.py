"""Assemble all 13 directly Gemini-read Garland, ME tax sheets (1..13) into
output/garland/parcels.geojsonl joined to the reconciled 2025 RE Tax Commitment Book.
"""
from __future__ import annotations

import argparse, json, os, re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
import numpy as np
from pyproj import Transformer
from shapely import set_precision
from shapely.geometry import MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import transform as shp_transform, unary_union
from shapely.strtree import STRtree
from shapely.validation import make_valid

ROOT = "/mnt/big2/home/tjwebb/workspace/landstats/plat-map-digitizer"
DIRECT_DIR = os.path.join(ROOT, "data/garland/direct")
REF_DIR = os.path.join(ROOT, "data/garland/reference")
ROLL_PATH = os.path.join(ROOT, "data/garland/work/tax_roll_2025.json")
SHEET_POLYS_PATH = os.path.join(ROOT, "data/garland/work/sheet_polys.json")
OUT_DIR = os.path.join(ROOT, "output/garland")
QA_DIR = os.path.join(ROOT, "qa/garland")
SHEETS = [str(i) for i in range(1, 14)]
RAW_ONLY_SHEETS = {"2"}  # 10-px snap weld introduced 15 overlaps up to 398 px² on sheet 2
# Grid adjacency for 3x4 main grid (1-3, 4-6, 7-9, 10-12) + village inset 13
ADJ_SHEETS = {
    "1": {"1", "2", "4", "5", "13"}, "2": {"1", "2", "3", "4", "5", "6", "13"}, "3": {"2", "3", "5", "6"},
    "4": {"1", "2", "4", "5", "7", "8", "13"}, "5": {"1", "2", "3", "4", "5", "6", "7", "8", "9", "13"}, "6": {"2", "3", "5", "6", "8", "9"},
    "7": {"4", "5", "7", "8", "10", "11"}, "8": {"4", "5", "6", "7", "8", "9", "10", "11", "12"}, "9": {"5", "6", "8", "9", "11", "12"},
    "10": {"7", "8", "10", "11"}, "11": {"7", "8", "9", "10", "11", "12"}, "12": {"8", "9", "11", "12"},
    "13": {"1", "2", "4", "5", "13"},
}
MAPS_URL = "https://www.garlandmaine.net/taxassessor"
ROLL_URL = "https://www.maineassessment.com/_files/ugd/85f57f_1f608222301d4ae0bf028969d03b175c.pdf"
M2_PER_ACRE = 4046.8564224
TF_UTM_4326 = Transformer.from_crs("EPSG:26919", "EPSG:4326", always_xy=True)
TF_4326_UTM = Transformer.from_crs("EPSG:4326", "EPSG:26919", always_xy=True)


def apply_M(M, pts): return (np.asarray(pts, float) @ M[:, :2].T) + M[:, 2]
def norm_lot(s):
    s = re.sub(r"\s+", "", str(s or "").strip().upper())
    return "".join((t.lstrip("0") or "0") if t.isdigit() else re.sub(r"^0+(\d)", r"\1", t) for t in re.split(r"([-/.])", s))
def strip_sub(nl): return re.sub(r"-(ON|T|BLDG|MH|CELL|TOWER|SOLAR|LEASE)(-\d+)?\d*$", "", nl)


def clean_poly(g, min_area=1.0, min_hole=2.0):
    if g is None or g.is_empty: return None
    if not g.is_valid: g = make_valid(g)
    g = set_precision(g, 0.05)
    if not g.is_valid: g = make_valid(g)
    polys, stack = [], [g]
    while stack:
        cur = stack.pop()
        if cur is None or cur.is_empty: continue
        if cur.geom_type == "Polygon" and cur.area >= min_area:
            p = Polygon(cur.exterior, [r for r in cur.interiors if Polygon(r).area >= min_hole])
            if not p.is_valid: p = make_valid(p)
            if p.geom_type == "Polygon" and p.area >= min_area: polys.append(p)
            elif hasattr(p, "geoms"): stack.extend(p.geoms)
        elif hasattr(cur, "geoms"): stack.extend(cur.geoms)
    if not polys: return None
    if len(polys) == 1: return polys[0]
    u = unary_union(polys)
    if u.geom_type == "Polygon": return u
    ps = [p for p in getattr(u, "geoms", []) if p.geom_type == "Polygon" and p.area >= min_area]
    return MultiPolygon(ps) if len(ps) > 1 else (ps[0] if ps else None)


def to_mp(g):
    if g is None or g.is_empty: return None
    if g.geom_type == "Polygon": return MultiPolygon([g])
    if g.geom_type == "MultiPolygon": return g
    ps = [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon" and not p.is_empty]
    return MultiPolygon(ps) if ps else None


def poly_to_patch(geom, **kw):
    verts, codes = [], []
    for pl in ([geom] if geom.geom_type == "Polygon" else getattr(geom, "geoms", [])):
        if pl.geom_type != "Polygon": continue
        for ring in [pl.exterior] + list(pl.interiors):
            cs = list(ring.coords)
            if len(cs) < 3: continue
            verts.extend(cs); codes.append(MplPath.MOVETO); codes.extend([MplPath.LINETO]*(len(cs)-2)); codes.append(MplPath.CLOSEPOLY)
    return PathPatch(MplPath(verts, codes), **kw) if verts else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--clip-boundary", action="store_true")
    args = ap.parse_args()

    town_bdy = unary_union([shp_transform(TF_4326_UTM.transform, shape(f["geometry"])) for f in json.load(open(os.path.join(REF_DIR, "garland_boundary.geojson")))["features"]])
    wp = os.path.join(REF_DIR, "garland_water.geojson")
    water_u = unary_union([shp_transform(TF_4326_UTM.transform, shape(f["geometry"])) for f in json.load(open(wp))["features"]]) if os.path.exists(wp) else None
    e911_pts = [Point(f["properties"]["utm_x"], f["properties"]["utm_y"]) for f in json.load(open(os.path.join(REF_DIR, "e911_addresses_garland.geojson")))["features"] if "utm_x" in f["properties"]]
    e911_roads = [shp_transform(TF_4326_UTM.transform, ls) for f in json.load(open(os.path.join(REF_DIR, "e911_roads_garland.geojson")))["features"] for ls in ([shape(f["geometry"])] if shape(f["geometry"]).geom_type == "LineString" else getattr(shape(f["geometry"]), "geoms", []))]

    sheet_polys = {}
    if os.path.exists(SHEET_POLYS_PATH):
        sp_raw = json.load(open(SHEET_POLYS_PATH))
        for k, v in sp_raw.items():
            ext = v.get("exterior_utm")
            if ext and len(ext) >= 3:
                sp = clean_poly(Polygon(ext).buffer(0.5))
                if sp is not None:
                    sheet_polys[str(k)] = sp

    items, missing = [], []
    for sh in SHEETS:
        sdir = os.path.join(DIRECT_DIR, sh)
        tp = os.path.join(sdir, "transform.json")
        snapped_p = os.path.join(sdir, "parcels_snapped.json")
        raw_p = os.path.join(sdir, "parcels_raw.json")
        pp = raw_p if (sh in RAW_ONLY_SHEETS or not os.path.exists(snapped_p)) else snapped_p
        if not (os.path.exists(tp) and os.path.exists(pp)): missing.append(sh); continue
        tf = json.load(open(tp)); M = np.array(tf["M"], float); kept = 0; clipped_m2 = 0.0
        sp_clip = sheet_polys.get(sh) if sh != "13" else None
        for p in json.load(open(pp)):
            kind = p.get("kind", "parcel")
            if kind not in ("parcel", "exempt", "cemetery"): continue
            vs = p.get("vertices_snapped") or p.get("vertices") or []
            if len(vs) < 3: continue
            g = clean_poly(Polygon(apply_M(M, vs)))
            if g is None: continue
            lr = str(p.get("lot") or "").strip()
            own_sh = sh
            lr_u = lr.upper().strip()
            m_po_cross = re.match(r"^P/?O\s+(\d+)[-/\s]+(.+)$", lr_u)
            m_po_own = re.match(r"^P/?O\s+(.+)$", lr_u)
            if m_po_cross and m_po_cross.group(1) in ADJ_SHEETS.get(sh, {sh}):
                own_sh, lr_clean = m_po_cross.group(1), m_po_cross.group(2).strip()
            elif m_po_own:
                # Own-sheet split portion (e.g. Map 10's "p/o 1-5" -> 10-1-5, "p/o 1" -> 10-1, "p/o 9" -> 10-9).
                # Keep "P/O 7" on Map 10 separated as P/O 7 when it does not match a split lot on Map 10.
                cand = m_po_own.group(1).strip()
                if sh == "10" and cand == "7":
                    lr_clean = lr_u
                else:
                    lr_clean = cand
            else:
                # Never strip leading "<sh>-" from own-sheet sub-lots like 3-1, 5-1, 5-2, 11-1!
                lr_clean = lr_u
            nl = norm_lot(lr_clean)
            # Clip unlabeled neighbor-edge polygons on rural sheets to the sheet exterior
            # (keep labeled lots unclipped, and skip sheet 13 which holds 13-1..3 south of pond).
            if sp_clip is not None and not nl:
                a0 = g.area
                g = clean_poly(g.intersection(sp_clip))
                if g is not None: clipped_m2 += max(0.0, a0 - g.area)
                if g is None: continue
            items.append({"src_sheet": sh, "sheet": own_sh, "is_urban": sh == "13", "lot_raw": lr, "lot_norm": nl, "kind": kind, "note": p.get("note") or "", "geom": g, "area": g.area})
            kept += 1
        print(f"  map_{sh:2s}: {kept:3d} polys ({os.path.basename(pp)}, {tf['model']} med={tf['median_err_m']:.2f}m, unlab_clipped={clipped_m2:.0f}m2)")
    if missing and not args.allow_partial: raise RuntimeError(f"Missing Garland sheets: {missing}")

    raw_u = unary_union([x["geom"] for x in items])
    cont_pct = 100.0 * raw_u.intersection(town_bdy).area / max(1.0, raw_u.area)

    items.sort(key=lambda x: (0 if x["is_urban"] else 1, 0 if x["lot_norm"] else 1, x["area"], int(x["sheet"]), x["lot_norm"]))
    claimed, out = [], []
    for it in items:
        g = it["geom"]
        if water_u is not None and g.intersects(water_u): g = clean_poly(g.difference(water_u))
        if args.clip_boundary and g is not None: g = clean_poly(g.intersection(town_bdy))
        if g is None: continue
        if claimed:
            tr = STRtree(claimed); hits = [claimed[j] for j in tr.query(g) if claimed[j].intersects(g)]
            if hits: g = clean_poly(g.difference(unary_union(hits)))
        if g is None: continue
        out.append({**it, "geom": g, "area": g.area}); claimed.append(g)
    for _ in range(3):
        tr = STRtree([o["geom"] for o in out]); ov = 0; ova = 0.0
        for i in range(len(out)):
            if out[i]["geom"] is None: continue
            for j in tr.query(out[i]["geom"]):
                if j <= i or out[j]["geom"] is None: continue
                a = out[i]["geom"].intersection(out[j]["geom"]).area
                if a > 0.25: ov += 1; ova += a; out[j]["geom"] = clean_poly(out[j]["geom"].difference(out[i]["geom"]))
        out = [o for o in out if o["geom"] is not None]
        if ov == 0: break

    # Dissolve cross-sheet P/O lots into unified MultiPolygon per (sheet, lot_norm)
    records = json.load(open(ROLL_PATH))["records"]
    # Known 2025 commitment roll typo: account 1194 (Thomas, Frank, 33.72 ac) is printed as 6-25-1 instead of 6-25-2.
    for r in records:
        if r.get("account") == 1194 and str(r.get("map")) == "6" and str(r.get("lot")) == "25-1":
            r["lot"] = "25-2"
    by_exact, by_base = defaultdict(list), defaultdict(list)
    for r in records:
        sh, nl = str(r.get("map") or ""), norm_lot(r.get("lot"))
        if sh and nl: by_exact[(sh, nl)].append(r); by_base[(sh, strip_sub(nl))].append(r)

    groups = defaultdict(list)
    unlabeled = []
    for p in out:
        if p["lot_norm"]: groups[(p["sheet"], p["lot_norm"])].append(p)
        else: unlabeled.append(p)

    used_accts, features, fid = set(), [], 1
    def emit_feat(sh, nl, grp, accts, mk, pid):
        nonlocal fid
        u_g = unary_union([x["geom"] for x in grp])
        mp = to_mp(clean_poly(u_g))
        if mp is None: return
        calc_ac = mp.area / M2_PER_ACRE
        pr = accts[0] if accts else None
        sec = [{"account": s["account"], "map_lot_raw": s["map_lot_raw"], "owner": s["owner"], "taxacres": s["taxacres"], "land_value": s["land_value"], "building_value": s["building_value"], "exempt_value": s["exempt_value"], "total_value": s["total_value"], "tax_amount": s["tax_amount"]} for s in accts[1:]]
        tac = pr.get("taxacres") if pr else None
        features.append({"type": "Feature", "properties": {
            "parcelid": pid, "map": sh, "lot": nl or None,
            "taxacres": tac, "calcacres": round(calc_ac, 4),
            "area_ratio": round(calc_ac / tac, 4) if (tac and tac > 0) else None,
            "tax_roll_match": mk,
            "tax_account": pr.get("account") if pr else None,
            "map_lot_raw": pr.get("map_lot_raw") if pr else None,
            "owner": pr.get("owner") if pr else None,
            "mailing_addr": pr.get("mailing_addr") if pr else None,
            "situs_addr": pr.get("situs_addr") if pr else None,
            "land_value": pr.get("land_value") if pr else None,
            "building_value": pr.get("building_value") if pr else None,
            "exempt_value": pr.get("exempt_value") if pr else None,
            "total_value": pr.get("total_value") if pr else None,
            "tax_amount": pr.get("tax_amount") if pr else None,
            "exemptions": pr.get("exemptions") if pr else None,
            "deed_ref": pr.get("deed_ref") if pr else None,
            "secondary_accounts": sec or None,
            "source_sheets": sorted(dict.fromkeys(x["src_sheet"] for x in grp), key=lambda z: int(z)),
            "label_raw": " | ".join(dict.fromkeys(x["lot_raw"] for x in grp if x["lot_raw"]))[:240],
            "label_verified": True, "note": "; ".join(dict.fromkeys(x["note"] for x in grp if x["note"])) or None,
            "source_page": 1, "source_url": MAPS_URL, "tax_roll_url": ROLL_URL,
        }, "geometry": mapping(shp_transform(TF_UTM_4326.transform, mp))})
        fid += 1

    for (sh, nl), grp in sorted(groups.items()):
        accts, mk = [], "unmatched"
        if (sh, nl) in by_exact: accts, mk = list(by_exact[(sh, nl)]), "exact"
        elif (sh, strip_sub(nl)) in by_base: accts, mk = list(by_base[(sh, strip_sub(nl))]), "exact_base"
        if accts:
            st = {a["account"] for a in accts}
            for r in by_base.get((sh, strip_sub(nl)), []):
                if r["account"] not in st: accts.append(r); st.add(r["account"])
            used_accts.update(a["account"] for a in accts)
        accts.sort(key=lambda r: (-(float(r.get("total_value") or 0)+float(r.get("exempt_value") or 0)), int(r.get("account") or 0)))
        emit_feat(sh, nl, grp, accts, mk, f"{sh}-{nl}")
    for ui, x in enumerate(unlabeled, 1):
        emit_feat(x["sheet"], None, [x], [], "unmatched", f"{x['sheet']}-U{ui}")

    # Attach unmapped building-only / sub-accounts (e.g. *-0-1 with no acreage) to parent lot
    pid_set = {f["properties"]["parcelid"] for f in features}
    nested = defaultdict(list)
    for r in records:
        if r["account"] in used_accts or not r.get("map"): continue
        sh_, nl_ = str(r["map"]), norm_lot(r.get("lot"))
        m_sub = re.match(r"^(.+)-0-\d+$", nl_)
        if m_sub and r.get("taxacres") is None:
            parent = f"{sh_}-{m_sub.group(1)}"
            if parent in pid_set:
                nested[parent].append(r); used_accts.add(r["account"])
    if nested:
        for f in features:
            p = f["properties"]
            if p["parcelid"] not in nested: continue
            cur = list(p["secondary_accounts"] or [])
            for s in nested[p["parcelid"]]:
                cur.append({"account": s["account"], "map_lot_raw": s["map_lot_raw"], "owner": s["owner"], "taxacres": s["taxacres"], "land_value": s["land_value"], "building_value": s["building_value"], "exempt_value": s["exempt_value"], "total_value": s["total_value"], "tax_amount": s["tax_amount"], "nested_reason": "subacct_on_parent"})
            p["secondary_accounts"] = cur

    os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(QA_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "parcels.geojsonl"), "w") as fp:
        for f in features: fp.write(json.dumps(f) + "\n")

    fig, ax = plt.subplots(figsize=(12, 12), dpi=160); ax.set_facecolor("#f8f9fa")
    for pl in ([town_bdy] if town_bdy.geom_type == "Polygon" else town_bdy.geoms): ax.plot(*pl.exterior.xy, color="#111", lw=1.6, zorder=4)
    if water_u is not None:
        pw = poly_to_patch(water_u, facecolor="#a8d5ff", edgecolor="#2a6fb0", lw=0.6, alpha=0.85, zorder=2)
        if pw: ax.add_patch(pw)
    for it in out:
        pp = poly_to_patch(it["geom"], facecolor="#f7b267" if it["is_urban"] else ("#74c476" if it["kind"] == "parcel" else "#ffd166"), edgecolor="#1b4332", lw=0.3, alpha=0.68, zorder=3)
        if pp: ax.add_patch(pp)
    for ls in e911_roads: ax.plot(*ls.xy, color="#cc2222", lw=0.45, alpha=0.6, zorder=5)
    ax.scatter([p.x for p in e911_pts], [p.y for p in e911_pts], s=3, c="#0044cc", alpha=0.7, linewidths=0, zorder=6)
    mnx, mny, mxx, mxy = town_bdy.bounds; ax.set_xlim(mnx-200, mxx+200); ax.set_ylim(mny-200, mxy+200); ax.set_aspect("equal")
    ax.set_title(f"Garland, ME — Direct Gemini Plat Digitization ({len(features)} features vs TIGER 2024 + E911)")
    fig.savefig(os.path.join(QA_DIR, "final_parcels_vs_tiger.png"), bbox_inches="tight"); plt.close(fig)

    u_all = unary_union([p["geom"] for p in out]); tot_ac = u_all.area / M2_PER_ACRE
    mappable = [r for r in records if r.get("map")]
    ratios = [f["properties"]["area_ratio"] for f in features if f["properties"]["area_ratio"]]
    linked_val = sum(r.get("total_value") or 0 for r in mappable if r["account"] in used_accts)
    tot_val = sum(r.get("total_value") or 0 for r in mappable)
    unlinked = [r for r in mappable if r["account"] not in used_accts]
    def _vstats(polys):
        verts, spikes = 0, 0
        for g in polys:
            for pl in ([g] if g.geom_type == "Polygon" else getattr(g, "geoms", [])):
                for ring in [pl.exterior] + list(pl.interiors):
                    cs = np.asarray(ring.coords, float)[:-1]
                    n = len(cs); verts += n
                    if n < 3: continue
                    for i in range(n):
                        v1, v2 = cs[(i-1)%n]-cs[i], cs[(i+1)%n]-cs[i]
                        d = np.linalg.norm(v1)*np.linalg.norm(v2)
                        if d > 1e-6:
                            ang = np.degrees(np.arccos(np.clip(np.dot(v1, v2)/d, -1.0, 1.0)))
                            if ang < 25.0: spikes += 1
        return verts, spikes
    n_verts, n_spikes = _vstats([p["geom"] for p in out])
    rep = {
        "method": "direct_gemini_vision", "sheets_loaded": len(SHEETS)-len(missing), "features": len(features),
        "polygons": len(out), "vertices": n_verts, "verts_per_poly": round(n_verts/max(1,len(out)), 2), "spikes_lt_25deg": n_spikes,
        "invalid": sum(1 for p in out if not p["geom"].is_valid), "residual_overlaps_gt025m2": ov, "residual_overlap_m2": round(ova, 2),
        "parcel_acres": round(tot_ac, 2), "unclipped_tiger_containment_pct": round(cont_pct, 3),
        "unlabeled_count": len(unlabeled),
        "e911_inside_pct": round(100*sum(1 for pt in e911_pts if u_all.contains(pt))/max(1,len(e911_pts)), 2),
        "e911_within_15m_pct": round(100*sum(1 for pt in e911_pts if u_all.distance(pt)<=15.0)/max(1,len(e911_pts)), 2),
        "area_ratio_median": round(float(np.median(ratios)), 4) if ratios else None,
        "area_ratio_within_25pct": round(100*sum(0.75<=r<=1.25 for r in ratios)/max(1,len(ratios)), 2) if ratios else None,
        "roll_reconciliation": {"mappable": len(mappable), "linked": len(used_accts), "linked_pct": round(100*len(used_accts)/max(1,len(mappable)), 2),
                                "linked_value": linked_val, "mappable_total_value": tot_val, "linked_value_pct": round(100*linked_val/max(1,tot_val), 2),
                                "unlinked_sample": [{"pid": f"{r.get('map')}-{r.get('lot')}", "acct": r.get("account"), "ac": r.get("taxacres"), "val": r.get("total_value"), "owner": r.get("owner")} for r in sorted(unlinked, key=lambda x: -(x.get("total_value") or 0))[:20]]},
    }
    json.dump(rep, open(os.path.join(QA_DIR, "validation_report.json"), "w"), indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
