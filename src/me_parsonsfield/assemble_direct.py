"""Assemble all 37 directly Gemini-read Parsonsfield, ME panels (R1-R21, U1-U14,
with U6a/U6b and U7a/U7b) into output/parsonsfield/parcels.geojsonl joined to the
reconciled 2026 RE Tax Commitment Book.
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
DIRECT_DIR = os.path.join(ROOT, "data/parsonsfield/direct")
REF_DIR = os.path.join(ROOT, "data/parsonsfield/reference")
ROLL_PATH = os.path.join(ROOT, "data/parsonsfield/reference/tax_roll_2026.json")
OUT_DIR = os.path.join(ROOT, "output/parsonsfield")
QA_DIR = os.path.join(ROOT, "qa/parsonsfield")
PANELS = [f"R{i}" for i in range(1, 22)] + [f"U{i}" for i in range(1, 6)] + ["U6a", "U6b", "U7a", "U7b"] + [f"U{i}" for i in range(8, 15)]
MAPS_URL = "https://www.parsonsfield.org/1208/2025-Tax-Maps"
ROLL_URL = "https://www.parsonsfield.org/DocumentCenter/View/1736/Real-Estate-Commitment-Book-2026"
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

    town_bdy = unary_union([shape(f["geometry"]) for f in json.load(open(os.path.join(REF_DIR, "parsonsfield_utm19n.geojson")))["features"]])
    wp = os.path.join(REF_DIR, "parsonsfield_water_utm19n.geojson")
    water_u = unary_union([shape(f["geometry"]) for f in json.load(open(wp))["features"]]) if os.path.exists(wp) else None
    e911_pts = [Point(f["properties"]["utm_x"], f["properties"]["utm_y"]) for f in json.load(open(os.path.join(REF_DIR, "e911_addresses_parsonsfield.geojson")))["features"] if "utm_x" in f["properties"]]
    e911_roads = [shp_transform(TF_4326_UTM.transform, ls) for f in json.load(open(os.path.join(REF_DIR, "e911_roads_parsonsfield.geojson")))["features"] for ls in ([shape(f["geometry"])] if shape(f["geometry"]).geom_type == "LineString" else getattr(shape(f["geometry"]), "geoms", []))]

    items, missing = [], []
    for pn in PANELS:
        sdir = os.path.join(DIRECT_DIR, pn); sh = pn.rstrip("ab")
        tp = os.path.join(sdir, "transform.json")
        pp = os.path.join(sdir, "parcels_snapped.json") if os.path.exists(os.path.join(sdir, "parcels_snapped.json")) else os.path.join(sdir, "parcels_raw.json")
        if not (os.path.exists(tp) and os.path.exists(pp)): missing.append(pn); continue
        tf = json.load(open(tp)); M = np.array(tf["M"], float); kept = 0
        for p in json.load(open(pp)):
            kind = p.get("kind", "parcel")
            if kind not in ("parcel", "exempt", "cemetery"): continue
            vs = p.get("vertices_snapped") or p.get("vertices") or []
            if len(vs) < 3: continue
            g = clean_poly(Polygon(apply_M(M, vs)))
            if g is None: continue
            lr = str(p.get("lot") or "").strip()
            own_sh = sh
            lr_u = lr.upper()
            m_po_sh = re.match(r"^P/?O\s+([RU])[-/\s]*(\d+)[-/\s]+(.+)$", lr_u)
            if m_po_sh:
                own_sh = f"{m_po_sh.group(1)}{int(m_po_sh.group(2))}"
                lr_clean = m_po_sh.group(3).strip()
            else:
                lr_clean = re.sub(r"^P/?O\s+", "", lr_u).strip()
                lr_clean = re.sub(r"^[RU]\d+[-/\s]+", "", lr_clean).strip()
            nl = norm_lot(lr_clean)
            items.append({"panel": pn, "sheet": own_sh, "is_urban": own_sh.startswith("U"), "lot_raw": lr, "lot_norm": nl, "kind": kind, "note": p.get("note") or "", "acres_printed": p.get("acres_printed"), "geom": g, "area": g.area})
            kept += 1
        print(f"  {pn:4s}: {kept:3d} polys ({tf['model']} med={tf['median_err_m']:.2f}m max={tf['max_err_m']:.2f}m)")
    if missing and not args.allow_partial: raise RuntimeError(f"Missing Parsonsfield panels: {missing}")

    raw_u = unary_union([x["geom"] for x in items])
    cont_pct = 100.0 * raw_u.intersection(town_bdy).area / max(1.0, raw_u.area)

    items.sort(key=lambda x: (0 if x["is_urban"] else 1, x["area"], x["sheet"], x["lot_norm"]))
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

    records = json.load(open(ROLL_PATH))["records"]
    by_exact, by_base = defaultdict(list), defaultdict(list)
    for r in records:
        sh, nl = r.get("sheet"), norm_lot(r.get("lot"))
        if sh and nl: by_exact[(sh, nl)].append(r); by_base[(sh, strip_sub(nl))].append(r)

    groups = defaultdict(list)
    for p in out: groups[(p["sheet"], p["lot_norm"])].append(p)
    used_accts, features, seen_pids, fid = set(), [], set(), 1
    for (sh, nl), grp in sorted(groups.items()):
        grp.sort(key=lambda x: -x["area"]); tot_ac = sum(x["area"] for x in grp) / M2_PER_ACRE
        accts, mk = [], "unmatched"
        if nl and (sh, nl) in by_exact: accts, mk = list(by_exact[(sh, nl)]), "exact"
        elif nl and (sh, strip_sub(nl)) in by_base: accts, mk = list(by_base[(sh, strip_sub(nl))]), "exact_base"
        if accts:
            st = {a["tax_account"] for a in accts}
            for r in by_base.get((sh, strip_sub(nl)), []):
                if r["tax_account"] not in st: accts.append(r); st.add(r["tax_account"])
            used_accts.update(a["tax_account"] for a in accts)
        accts.sort(key=lambda r: (1 if re.search(r"-(ON|T|LEASE)", str(r.get("lot") or "").upper()) else 0, -(float(r.get("total_value") or 0)+float(r.get("exempt_value") or 0)), -(float(r.get("taxacres") or 0)), int(r.get("tax_account") or 0)))
        pr = accts[0] if accts else None
        sec = [{"tax_account": s.get("tax_account"), "map_lot_raw": s.get("map_lot_raw"), "owner": s.get("owner"), "situs_addr": s.get("situs_addr"), "taxacres": s.get("taxacres"), "land_value": s.get("land_value"), "building_value": s.get("building_value"), "exempt_value": s.get("exempt_value"), "total_value": s.get("total_value"), "tax_amount": s.get("tax_amount"), "exemptions": s.get("exemptions")} for s in accts[1:]]
        base_pid = pr["parcelid"] if pr else (f"{sh}-{nl}" if nl else f"{sh}-UNK-{fid}")
        for pi, item in enumerate(grp):
            is_p = pi > 0; pid = base_pid if pi == 0 else f"{base_pid}_{pi+1}"
            while pid in seen_pids: pid += "_x"
            seen_pids.add(pid)
            tac = pr.get("taxacres") if (pr and not is_p) else None
            features.append({"type": "Feature", "properties": {
                "id": fid, "parcelid": pid, "map": sh, "lot": nl or None, "lot_raw": item["lot_raw"] or None,
                "is_partial": is_p, "calcacres": round(item["area"]/M2_PER_ACRE, 4), "map_acres": item["acres_printed"],
                "taxacres": tac, "area_ratio": round(tot_ac / tac, 4) if (tac and tac > 0) else None,
                "tax_roll_match": (mk + "_part") if is_p else mk,
                "tax_account": pr.get("tax_account") if (pr and not is_p) else None,
                "map_lot_raw": pr.get("map_lot_raw") if pr else base_pid,
                "taxyear": 2026,
                "owner": pr.get("owner") if (pr and not is_p) else None,
                "mailing_addr": pr.get("mailing_addr") if (pr and not is_p) else None,
                "owner_city": pr.get("owner_city") if (pr and not is_p) else None,
                "owner_state": pr.get("owner_state") if (pr and not is_p) else None,
                "owner_zip": pr.get("owner_zip") if (pr and not is_p) else None,
                "situs_addr": pr.get("situs_addr") if (pr and not is_p) else None,
                "land_value": pr.get("land_value") if (pr and not is_p) else None,
                "building_value": pr.get("building_value") if (pr and not is_p) else None,
                "exempt_value": pr.get("exempt_value") if (pr and not is_p) else None,
                "total_value": pr.get("total_value") if (pr and not is_p) else None,
                "tax_amount": pr.get("tax_amount") if (pr and not is_p) else None,
                "exemptions": pr.get("exemptions") if (pr and not is_p) else None,
                "deed_ref": pr.get("deed_ref") if (pr and not is_p) else None,
                "book": pr.get("book") if (pr and not is_p) else None,
                "page": pr.get("page") if (pr and not is_p) else None,
                "sale_date": pr.get("sale_date") if (pr and not is_p) else None,
                "secondary_accounts": (sec or None) if (pr and not is_p) else None,
                "source_sheet": item["panel"], "source_url": MAPS_URL, "tax_roll_url": ROLL_URL, "note": item["note"] or None,
            }, "geometry": mapping(shp_transform(TF_UTM_4326.transform, to_mp(item["geom"])))})
            fid += 1

    pid_set = {f["properties"]["parcelid"] for f in features}; nested = defaultdict(list)
    by_acct_pid = {f["properties"]["tax_account"]: f["properties"]["parcelid"] for f in features if f["properties"]["tax_account"] is not None}
    for r in records:
        if r["tax_account"] in used_accts: continue
        sh_, nl_ = r.get("sheet"), norm_lot(r.get("lot")); base_ = strip_sub(nl_)
        # match against parent lot on same sheet
        for f in features:
            fp = f["properties"]
            if not fp["is_partial"] and fp["map"] == sh_ and fp["lot"] and (fp["lot"] == base_ or ("-" in nl_ and fp["lot"] == nl_.rsplit("-", 1)[0])):
                nested[fp["parcelid"]].append(r); used_accts.add(r["tax_account"]); break
    if nested:
        for f in features:
            p = f["properties"]
            if p["is_partial"] or p["parcelid"] not in nested: continue
            cur = list(p["secondary_accounts"] or [])
            for s in nested[p["parcelid"]]:
                cur.append({"tax_account": s.get("tax_account"), "map_lot_raw": s.get("map_lot_raw"), "owner": s.get("owner"), "taxacres": s.get("taxacres"), "total_value": s.get("total_value"), "tax_amount": s.get("tax_amount"), "nested_reason": "unmapped_unit_or_subacct"})
            p["secondary_accounts"] = cur

    os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(QA_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "parcels.geojsonl"), "w") as fp:
        for f in features: fp.write(json.dumps(f) + "\n")

    fig, ax = plt.subplots(figsize=(15, 14), dpi=160); ax.set_facecolor("#f8f9fa")
    for pl in ([town_bdy] if town_bdy.geom_type == "Polygon" else town_bdy.geoms): ax.plot(*pl.exterior.xy, color="#111", lw=1.6, zorder=4)
    if water_u is not None:
        pw = poly_to_patch(water_u, facecolor="#a8d5ff", edgecolor="#2a6fb0", lw=0.6, alpha=0.85, zorder=2)
        if pw: ax.add_patch(pw)
    for it in out:
        pp = poly_to_patch(it["geom"], facecolor="#f7b267" if it["is_urban"] else ("#74c476" if it["kind"] == "parcel" else "#ffd166"), edgecolor="#1b4332", lw=0.28, alpha=0.68, zorder=3)
        if pp: ax.add_patch(pp)
    for ls in e911_roads: ax.plot(*ls.xy, color="#cc2222", lw=0.45, alpha=0.6, zorder=5)
    ax.scatter([p.x for p in e911_pts], [p.y for p in e911_pts], s=3, c="#0044cc", alpha=0.7, linewidths=0, zorder=6)
    mnx, mny, mxx, mxy = town_bdy.bounds; ax.set_xlim(mnx-300, mxx+300); ax.set_ylim(mny-300, mxy+300); ax.set_aspect("equal")
    ax.set_title(f"Parsonsfield, ME — Direct Gemini Plat Digitization ({len(out)} polygons vs TIGER 2024 + E911)")
    fig.savefig(os.path.join(QA_DIR, "final_parcels_vs_tiger.png"), bbox_inches="tight"); plt.close(fig)

    u_all = unary_union([p["geom"] for p in out]); tot_ac = u_all.area / M2_PER_ACRE
    aland_ac = (town_bdy.difference(water_u) if water_u is not None else town_bdy).area / M2_PER_ACRE
    ratios = [f["properties"]["area_ratio"] for f in features if f["properties"]["area_ratio"] and not f["properties"]["is_partial"]]
    linked_val = sum(r.get("total_value") or 0 for r in records if r["tax_account"] in used_accts)
    tot_val = sum(r.get("total_value") or 0 for r in records)
    unlinked = [r for r in records if r["tax_account"] not in used_accts]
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
                        if d > 1e-6 and np.degrees(np.arccos(np.clip(np.dot(v1, v2)/d, -1.0, 1.0))) < 25.0:
                            spikes += 1
        return verts, spikes
    n_verts, n_spikes = _vstats([p["geom"] for p in out])
    rep = {
        "method": "direct_gemini_vision", "panels_loaded": len(PANELS)-len(missing), "features": len(features),
        "polygons": len(out), "vertices": n_verts, "verts_per_poly": round(n_verts/max(1,len(out)), 2), "spikes_lt_25deg": n_spikes,
        "invalid": sum(1 for p in out if not p["geom"].is_valid), "residual_overlaps_gt025m2": ov, "residual_overlap_m2": round(ova, 2),
        "parcel_acres": round(tot_ac, 2), "aland_acres": round(aland_ac, 2), "aland_pct": round(100*tot_ac/max(1, aland_ac), 2),
        "unclipped_tiger_containment_pct": round(cont_pct, 3),
        "e911_inside_pct": round(100*sum(1 for pt in e911_pts if u_all.contains(pt))/max(1,len(e911_pts)), 2),
        "e911_within_15m_pct": round(100*sum(1 for pt in e911_pts if u_all.distance(pt)<=15.0)/max(1,len(e911_pts)), 2),
        "area_ratio_median": round(float(np.median(ratios)), 4) if ratios else None,
        "area_ratio_within_25pct": round(100*sum(0.75<=r<=1.25 for r in ratios)/max(1,len(ratios)), 2) if ratios else None,
        "roll_reconciliation": {"total": len(records), "linked": len(used_accts), "linked_pct": round(100*len(used_accts)/max(1,len(records)), 2),
                                "linked_value": linked_val, "total_value": tot_val, "linked_value_pct": round(100*linked_val/max(1,tot_val), 2),
                                "unlinked_sample": [{"pid": r.get("parcelid"), "ac": r.get("taxacres"), "val": r.get("total_value"), "owner": r.get("owner")} for r in sorted(unlinked, key=lambda x: -(x.get("total_value") or 0))[:25]]},
    }
    json.dump(rep, open(os.path.join(QA_DIR, "validation_report.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in rep.items() if k != "roll_reconciliation"}, indent=2))
    print("Roll:", {k: v for k, v in rep["roll_reconciliation"].items() if k != "unlinked_sample"})


if __name__ == "__main__":
    main()
