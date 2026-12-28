"""Assemble all 23 directly Gemini-read Sangerville, ME tax sheets (1..23) into
output/sangerville/parcels.geojsonl joined to the reconciled 2026 Valuation Book.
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
DIRECT_DIR = os.path.join(ROOT, "data/sangerville/direct")
REF_DIR = os.path.join(ROOT, "data/sangerville/reference")
ROLL_PATH = os.path.join(ROOT, "data/sangerville/work/tax_roll_2026.json")
OUT_DIR = os.path.join(ROOT, "output/sangerville")
QA_DIR = os.path.join(ROOT, "qa/sangerville")
SHEETS = [str(i) for i in range(1, 24)]
MAPS_URL = "http://hamlinassociatesinc.com/Sangerville/ListFilesvb.aspx"
ROLL_URL = "http://hamlinassociatesinc.com/Sangerville/Docs/ValuationBook.PDF"
M2_PER_ACRE = 4046.8564224
TF_UTM_4326 = Transformer.from_crs("EPSG:26919", "EPSG:4326", always_xy=True)
TF_4326_UTM = Transformer.from_crs("EPSG:4326", "EPSG:26919", always_xy=True)
ADJ_SHEETS = {
    "1": {"1", "2", "4", "5"}, "2": {"1", "2", "3", "4", "5", "6"}, "3": {"2", "3", "5", "6", "12"},
    "4": {"1", "2", "4", "5", "7", "8"}, "5": {"1", "2", "3", "4", "5", "6", "7", "8", "9", "13", "14", "15", "16", "17"},
    "6": {"2", "3", "5", "6", "8", "9"},
    "7": {"4", "5", "7", "8", "10", "11", "18"}, "8": {"4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17"},
    "9": {"5", "6", "8", "9", "11", "12"},
    "10": {"7", "8", "10", "11", "18", "19", "20", "21", "22", "23"}, "11": {"7", "8", "9", "10", "11", "12"}, "12": {"8", "9", "11", "12"},
    **{str(i): {"5", "8", str(i), str(max(13, i-1)), str(min(17, i+1))} for i in range(13, 18)},
    "18": {"7", "10", "18"},
    **{str(i): {"10", str(i), "19", "20", "21", "22", "23"} for i in range(19, 24)},
}
ISLAND_LOTS: set[tuple[str, str]] = set()


def apply_M(M, pts): return (np.asarray(pts, float) @ M[:, :2].T) + M[:, 2]
def norm_lot(s):
    s = re.sub(r"\s+", "", str(s or "").strip().upper())
    out = "".join((t.lstrip("0") or "0") if t.isdigit() else re.sub(r"^0+(\d)", r"\1", t) for t in re.split(r"([-/.])", s))
    return re.sub(r"-0?([A-Z])$", r"\1", out)
def strip_sub(nl): return re.sub(r"(?<=[\d-])(?:-?(?:ON|T|BLDG|MH|CELL|TOWER|SOLAR|LEASE|9\d))(-\d+)?\d*$", "", nl)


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

    town_bdy = unary_union([shp_transform(TF_4326_UTM.transform, shape(f["geometry"])) for f in json.load(open(os.path.join(REF_DIR, "sangerville_boundary.geojson")))["features"]])
    wp = os.path.join(REF_DIR, "sangerville_water.geojson")
    water_u = unary_union([shp_transform(TF_4326_UTM.transform, shape(f["geometry"])) for f in json.load(open(wp))["features"]]) if os.path.exists(wp) else None
    e911_pts = [Point(f["properties"]["utm_x"], f["properties"]["utm_y"]) for f in json.load(open(os.path.join(REF_DIR, "e911_addresses_sangerville.geojson")))["features"] if "utm_x" in f["properties"]]
    e911_roads = [shp_transform(TF_4326_UTM.transform, ls) for f in json.load(open(os.path.join(REF_DIR, "e911_roads_sangerville.geojson")))["features"] for ls in ([shape(f["geometry"])] if shape(f["geometry"]).geom_type == "LineString" else getattr(shape(f["geometry"]), "geoms", []))]

    items, missing = [], []
    for sh in SHEETS:
        sdir = os.path.join(DIRECT_DIR, sh)
        tp = os.path.join(sdir, "transform.json")
        sp = os.path.join(sdir, "parcels_snapped.json")
        rp = os.path.join(sdir, "parcels_raw.json")
        pp = sp if os.path.exists(sp) else rp
        if not (os.path.exists(tp) and os.path.exists(pp)): missing.append(sh); continue
        tf = json.load(open(tp)); M = np.array(tf["M"], float); kept = 0
        for p in json.load(open(pp)):
            kind = p.get("kind", "parcel")
            if kind not in ("parcel", "exempt", "cemetery"): continue
            vs = p.get("vertices_snapped") or p.get("vertices") or []
            if len(vs) < 3: continue
            g = clean_poly(Polygon(apply_M(M, vs)))
            if g is None: continue
            lr = str(p.get("lot") or "").strip(); lr_u = lr.upper()
            own_sh = sh
            m_po_cross = re.match(r"^P/?O\s+(?:MAP\s*)?(\d+)[-/\s]+(.+)$", lr_u)
            m_po_own = re.match(r"^P/?O\s+(.+)$", lr_u)
            if m_po_cross and m_po_cross.group(1) in ADJ_SHEETS.get(sh, {sh}):
                own_sh, lr_clean = str(int(m_po_cross.group(1))), m_po_cross.group(2).strip()
            elif m_po_own:
                lr_clean = m_po_own.group(1).strip()
            else:
                lr_clean = re.sub(r"^MAP\s*\d+[-/\s]+", "", lr_u).strip()
            nl = norm_lot(lr_clean)
            items.append({"src_sheet": sh, "sheet": own_sh, "is_urban": int(own_sh) >= 13, "lot_raw": lr, "lot_norm": nl, "kind": kind, "note": p.get("note") or "", "acres_printed": p.get("acres_printed"), "geom": g, "area": g.area})
            kept += 1
        print(f"  map_{sh:2s}: {kept:3d} polys ({tf['model']} med={tf['median_err_m']:.2f}m)")
    if missing and not args.allow_partial: raise RuntimeError(f"Missing Sangerville sheets: {missing}")

    raw_u = unary_union([x["geom"] for x in items])
    cont_pct = 100.0 * raw_u.intersection(town_bdy).area / max(1.0, raw_u.area)

    items.sort(key=lambda x: (0 if x["is_urban"] else 1, 0 if x["lot_norm"] else 1, x["area"], int(x["sheet"]), x["lot_norm"]))
    claimed, out = [], []
    for it in items:
        g = it["geom"]
        if water_u is not None and g.intersects(water_u) and (it["sheet"], it["lot_norm"]) not in ISLAND_LOTS:
            g = clean_poly(g.difference(water_u))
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

    records = [r for r in json.load(open(ROLL_PATH))["accounts"] if r.get("map") and not r.get("is_utility") and int(r["map"]) <= 23]
    by_exact, by_base = defaultdict(list), defaultdict(list)
    for r in records:
        sh, nl = str(int(r["map"])), norm_lot(r.get("lot_full") or r.get("lot"))
        if nl: by_exact[(sh, nl)].append(r); by_base[(sh, norm_lot(r.get("lot_base") or strip_sub(nl)))].append(r)

    groups = defaultdict(list); unlabeled = []
    for p in out:
        if p["lot_norm"]: groups[(p["sheet"], p["lot_norm"])].append(p)
        else: unlabeled.append(p)

    used_accts, features = set(), []
    def emit_feat(sh, nl, grp, accts, mk, pid):
        u_g = unary_union([x["geom"] for x in grp])
        mp = to_mp(clean_poly(u_g))
        if mp is None: return
        calc_ac = mp.area / M2_PER_ACRE
        pr = accts[0] if accts else None
        sec = [{"account": s["account"], "map_lot_raw": s["map_lot_raw"], "owner": s["owner"], "taxacres": s["acres"], "land_value": s["land_value"], "building_value": s["building_value"], "exempt_value": s["exempt_value"], "total_value": s["total_value"], "tax_amount": s["tax_amount"]} for s in accts[1:]]
        tac = pr.get("acres") if pr else None
        features.append({"type": "Feature", "properties": {
            "parcelid": pid, "map": sh, "lot": nl or None,
            "taxacres": tac, "map_acres": grp[0].get("acres_printed"), "calcacres": round(calc_ac, 4),
            "area_ratio": round(calc_ac / tac, 4) if (tac and tac > 0) else None,
            "tax_roll_match": mk, "tax_account": pr.get("account") if pr else None,
            "map_lot_raw": pr.get("map_lot_raw") if pr else pid,
            "is_multi_lot": len(grp) > 1,
            "owner": pr.get("owner") if pr else None, "mailing_addr": pr.get("mailing_addr") if pr else None,
            "situs_addr": pr.get("situs_addr") if pr else None,
            "land_value": pr.get("land_value") if pr else None, "building_value": pr.get("building_value") if pr else None,
            "exempt_value": pr.get("exempt_value") if pr else None, "total_value": pr.get("total_value") if pr else None,
            "tax_amount": pr.get("tax_amount") if pr else None, "exemptions": pr.get("exemptions") if pr else None,
            "deed_ref": pr.get("deed_ref") if pr else None, "secondary_accounts": sec or None,
            "label_raw": " | ".join(dict.fromkeys(x["lot_raw"] for x in grp if x["lot_raw"]))[:240],
            "label_verified": True, "source_page": int(sh), "source_url": MAPS_URL, "tax_roll_url": ROLL_URL,
        }, "geometry": mapping(shp_transform(TF_UTM_4326.transform, mp))})

    for (sh, nl), grp in sorted(groups.items(), key=lambda kv: (int(kv[0][0]), kv[0][1])):
        accts, mk = [], "unmatched"
        if (sh, nl) in by_exact: accts, mk = list(by_exact[(sh, nl)]), "exact"
        elif (sh, strip_sub(nl)) in by_base: accts, mk = list(by_base[(sh, strip_sub(nl))]), "exact_base"
        if accts:
            st = {a["account"] for a in accts}
            for r in by_base.get((sh, strip_sub(nl)), []):
                if r["account"] not in st and r.get("is_sub_on"): accts.append(r); st.add(r["account"])
            used_accts.update(a["account"] for a in accts)
        accts.sort(key=lambda r: (1 if r.get("is_sub_on") else 0, -(float(r.get("total_value") or 0)), int(r.get("account") or 0)))
        emit_feat(sh, nl, grp, accts, mk, f"{sh}-{nl}")
    for ui, x in enumerate(unlabeled, 1):
        emit_feat(x["sheet"], None, [x], [], "unmatched", f"{x['sheet']}-U{ui}")

    pid_set = {f["properties"]["parcelid"] for f in features}; nested = defaultdict(list)
    for r in records:
        if r["account"] in used_accts: continue
        sh_, lb_ = str(int(r["map"])), norm_lot(r.get("lot_base") or strip_sub(norm_lot(r.get("lot_full") or r.get("lot"))))
        if r.get("is_sub_on") and f"{sh_}-{lb_}" in pid_set:
            nested[f"{sh_}-{lb_}"].append(r); used_accts.add(r["account"])
    if nested:
        for f in features:
            p = f["properties"]
            if p["parcelid"] not in nested: continue
            cur = list(p["secondary_accounts"] or [])
            for s in nested[p["parcelid"]]:
                cur.append({"account": s["account"], "map_lot_raw": s["map_lot_raw"], "owner": s["owner"], "taxacres": s["acres"], "total_value": s["total_value"], "tax_amount": s["tax_amount"], "nested_reason": "sub_on_parent"})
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
    ax.set_title(f"Sangerville, ME — Direct Gemini Plat Digitization ({len(features)} features vs TIGER 2024 + E911)")
    fig.savefig(os.path.join(QA_DIR, "final_parcels_vs_tiger.png"), bbox_inches="tight"); plt.close(fig)

    u_all = unary_union([p["geom"] for p in out]); tot_ac = u_all.area / M2_PER_ACRE
    ratios = [f["properties"]["area_ratio"] for f in features if f["properties"]["area_ratio"]]
    linked_val = sum(r.get("total_value") or 0 for r in records if r["account"] in used_accts)
    tot_val = sum(r.get("total_value") or 0 for r in records)
    unlinked = [r for r in records if r["account"] not in used_accts]
    verts, spikes = 0, 0
    for p in out:
        g = p["geom"]
        for pl in ([g] if g.geom_type == "Polygon" else getattr(g, "geoms", [])):
            for ring in [pl.exterior] + list(pl.interiors):
                cs = np.asarray(ring.coords, float)[:-1]; n = len(cs); verts += n
                for i in range(n):
                    v1, v2 = cs[(i-1)%n]-cs[i], cs[(i+1)%n]-cs[i]; d = np.linalg.norm(v1)*np.linalg.norm(v2)
                    if d > 1e-6 and np.degrees(np.arccos(np.clip(np.dot(v1, v2)/d, -1.0, 1.0))) < 25.0: spikes += 1
    rep = {
        "method": "direct_gemini_vision", "sheets_loaded": len(SHEETS)-len(missing), "features": len(features),
        "polygons": len(out), "vertices": verts, "verts_per_poly": round(verts/max(1,len(out)), 2), "spikes_lt_25deg": spikes,
        "invalid": sum(1 for p in out if not p["geom"].is_valid), "residual_overlaps_gt025m2": ov, "residual_overlap_m2": round(ova, 2),
        "parcel_acres": round(tot_ac, 2), "unclipped_tiger_containment_pct": round(cont_pct, 3),
        "e911_inside_pct": round(100*sum(1 for pt in e911_pts if u_all.contains(pt))/max(1,len(e911_pts)), 2),
        "e911_within_15m_pct": round(100*sum(1 for pt in e911_pts if u_all.distance(pt)<=15.0)/max(1,len(e911_pts)), 2),
        "area_ratio_median": round(float(np.median(ratios)), 4) if ratios else None,
        "area_ratio_within_25pct": round(100*sum(0.75<=r<=1.25 for r in ratios)/max(1,len(ratios)), 2) if ratios else None,
        "roll_reconciliation": {"mappable": len(records), "linked": len(used_accts), "linked_pct": round(100*len(used_accts)/max(1,len(records)), 2),
                                "linked_value": linked_val, "mappable_total_value": tot_val, "linked_value_pct": round(100*linked_val/max(1,tot_val), 2),
                                "unlinked_sample": [{"pid": f"{r.get('map')}-{r.get('lot_full') or r.get('lot')}", "acct": r["account"], "ac": r.get("acres"), "val": r.get("total_value"), "owner": r.get("owner")} for r in sorted(unlinked, key=lambda x: -(x.get("total_value") or 0))[:25]]},
    }
    json.dump(rep, open(os.path.join(QA_DIR, "validation_report.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in rep.items() if k != "roll_reconciliation"}, indent=2))
    print("Roll:", {k: v for k, v in rep["roll_reconciliation"].items() if k != "unlinked_sample"})


if __name__ == "__main__":
    main()
