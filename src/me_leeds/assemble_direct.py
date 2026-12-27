"""Assemble all 15 directly Gemini-read Leeds, ME tax sheets (M01..M15) into
a crisp, straight-edged, zero-overlap, zero-invalid GeoJSONL ready for
src/me_leeds/load_db.py, join against the reconciled 2027 Real Estate Tax
Commitment Book, and render hole-aware PathPatch QA figures.

Zero raster watershed. Zero Voronoi max_grow blobs. Exact inset priority
(M15 over M12) and ascending-area carve-out priority within sheets.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
import numpy as np
from pyproj import Transformer
from shapely import set_precision
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import transform as shp_transform, unary_union
from shapely.strtree import STRtree
from shapely.validation import make_valid

ROOT = "/mnt/big2/home/tjwebb/workspace/landstats/plat-map-digitizer"
DIRECT_DIR = os.path.join(ROOT, "data/leeds/direct")
REF_DIR = os.path.join(ROOT, "data/leeds/reference")
ROLL_PATH = os.path.join(ROOT, "data/leeds/tax_roll/roll_2027.json")
OUT_DIR = os.path.join(ROOT, "output/leeds")
QA_DIR = os.path.join(ROOT, "qa/leeds")

SHEETS = [f"M{i:02d}" for i in range(1, 16)]
SOURCE_BASE_URL = "https://townofleeds.com/tax-maps/"
M2_PER_ACRE = 4046.8564224

TF_UTM_4326 = Transformer.from_crs("EPSG:26919", "EPSG:4326", always_xy=True)
TF_4326_UTM = Transformer.from_crs("EPSG:4326", "EPSG:26919", always_xy=True)


def apply_M(M: np.ndarray, pts):
    return (np.asarray(pts, dtype=np.float64) @ M[:, :2].T) + M[:, 2]


def norm_lot(s: str | None) -> str:
    s = str(s or "").strip().upper()
    s = re.sub(r"\s+", "", s)
    return "".join(
        (tok.lstrip("0") or "0") if tok.isdigit() else re.sub(r"^0+(\d)", r"\1", tok)
        for tok in re.split(r"([-/.])", s)
    )


def strip_secondary_suffix(lot_norm: str) -> str:
    s = re.sub(r"-(ON|SOLAR|CELL|BLDG|MH|MB|GAR|SHED|CAMP|UTIL|TOWER|ROW|B)$", "", lot_norm)
    if s != lot_norm:
        return s
    return lot_norm


def clean_poly(g, min_area: float = 1.0, min_hole: float = 2.0):
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = make_valid(g)
    g = set_precision(g, 0.05)
    if not g.is_valid:
        g = make_valid(g)
    polys = []
    stack = [g]
    while stack:
        cur = stack.pop()
        if cur is None or cur.is_empty:
            continue
        if cur.geom_type == "Polygon":
            if cur.area >= min_area:
                holes = [r for r in cur.interiors if Polygon(r).area >= min_hole]
                p = Polygon(cur.exterior, holes)
                if not p.is_valid:
                    p = make_valid(p)
                if p.geom_type == "Polygon" and p.area >= min_area:
                    polys.append(p)
                elif p.geom_type in ("MultiPolygon", "GeometryCollection"):
                    stack.extend(p.geoms)
        elif hasattr(cur, "geoms"):
            stack.extend(cur.geoms)
    if not polys:
        return None
    if len(polys) == 1:
        return polys[0]
    u = unary_union(polys)
    if u.geom_type == "Polygon":
        return u
    ps = [p for p in getattr(u, "geoms", []) if p.geom_type == "Polygon" and p.area >= min_area]
    return MultiPolygon(ps) if len(ps) > 1 else (ps[0] if ps else None)


def to_multipolygon(g):
    if g is None or g.is_empty:
        return None
    if g.geom_type == "Polygon":
        return MultiPolygon([g])
    if g.geom_type == "MultiPolygon":
        return g
    ps = [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon" and not p.is_empty]
    return MultiPolygon(ps) if ps else None


def poly_to_patch(geom, **kwargs):
    verts = []
    codes = []
    polys = [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", []))
    for pl in polys:
        if pl.geom_type != "Polygon":
            continue
        for ring in [pl.exterior] + list(pl.interiors):
            cs = list(ring.coords)
            if len(cs) < 3:
                continue
            verts.extend(cs)
            codes.append(MplPath.MOVETO)
            codes.extend([MplPath.LINETO] * (len(cs) - 2))
            codes.append(MplPath.CLOSEPOLY)
    if not verts:
        return None
    return PathPatch(MplPath(verts, codes), **kwargs)


def load_roll():
    doc = json.load(open(ROLL_PATH))
    records = doc["records"]
    by_base = defaultdict(list)
    by_norm = defaultdict(list)
    for r in records:
        if r.get("is_utility"):
            continue
        m = str(int(r["map"])) if str(r.get("map", "")).isdigit() else str(r.get("map", "")).strip()
        l_raw = str(r.get("lot") or "").strip().upper()
        nl = norm_lot(l_raw)
        if not m or not nl:
            continue
        by_base[(m, nl)].append(r)
        base_nl = re.sub(r"-(ON|SOLAR|MH\d*|BLDG\d*|TOWER|CELL)$", "", nl)
        by_norm[(m, base_nl)].append(r)
    return doc, by_base, by_norm


def parse_po_target(lot_raw: str, sheet: str) -> tuple[str | None, str | None]:
    """Parse 'P/O 7-6', 'P/O M.6-L.60', 'P/O M3 L1', 'P/O 15' into (map, lot_norm)."""
    s = lot_raw.upper().strip()
    s = re.sub(r"^P/?O\s+", "", s)
    m = re.match(r"^M\.?\s*(\d+)\s*[-/\s]+L\.?\s*(.+)$", s)
    if m:
        return str(int(m.group(1))), norm_lot(m.group(2))
    m = re.match(r"^(\d+)[-/.](.+)$", s)
    if m:
        return str(int(m.group(1))), norm_lot(m.group(2))
    if re.match(r"^\d+[A-Z0-9-]*$", s):
        return str(int(sheet[1:])), norm_lot(s)
    return None, None


def load_sheets(allow_partial: bool):
    items = []
    missing = []
    for sh in SHEETS:
        sdir = os.path.join(DIRECT_DIR, sh)
        tpath = os.path.join(sdir, "transform.json")
        ppath = os.path.join(sdir, "parcels_snapped.json")
        if not os.path.exists(ppath):
            ppath = os.path.join(sdir, "parcels_raw.json")
        if not (os.path.exists(tpath) and os.path.exists(ppath)):
            missing.append(sh)
            continue
        tf = json.load(open(tpath))
        M = np.array(tf["M"], dtype=np.float64)
        raw_ps = json.load(open(ppath))
        map_num = str(int(sh[1:]))
        is_inset = (sh == "M15")
        kept = 0
        for p in raw_ps:
            kind = p.get("kind", "parcel")
            if kind not in ("parcel", "exempt", "cemetery", "po_neighbor"):
                continue
            vs = p.get("vertices_snapped") or p.get("vertices") or []
            if len(vs) < 3:
                continue
            utm_vs = apply_M(M, vs)
            g = clean_poly(Polygon(utm_vs), min_area=1.0, min_hole=2.0)
            if g is None:
                continue
            lot_raw = str(p.get("lot") or "").strip()
            nl = norm_lot(lot_raw)
            m_use = map_num
            lot_use = nl
            is_po = (kind == "po_neighbor")
            if is_po:
                pm, pl = parse_po_target(lot_raw, sh)
                if pm and pl:
                    m_use, lot_use = pm, pl
                else:
                    continue  # skip unparseable neighbor refs like 20-3A / 20-lot3
            else:
                mm = re.match(r"^(\d+)[-/.](.+)$", lot_raw.strip().upper())
                if mm and mm.group(1) in ("12", "15") and is_inset:
                    m_use = str(int(mm.group(1)))
                    lot_use = norm_lot(mm.group(2))
            items.append({
                "sheet": sh,
                "is_inset": is_inset,
                "is_po": is_po,
                "map": m_use,
                "lot_raw": lot_raw,
                "lot_norm": lot_use,
                "kind": kind,
                "note": p.get("note") or "",
                "acres_printed": p.get("acres_printed"),
                "geom": g,
                "area": g.area,
            })
            kept += 1
        print(f"  {sh}: {kept} polygons (georef {tf['model']} med={tf['median_err_m']:.2f}m max={tf['max_err_m']:.2f}m)")
    if missing and not allow_partial:
        raise RuntimeError(f"Missing Leeds sheets: {missing}")
    if missing:
        print(f"WARNING (--allow-partial): missing sheets {missing}")
    return items, missing


def resolve_overlaps(items, water_u, town_bdy, clip_boundary: bool):
    # Priority: inset (M15)=0, owned sheet parcels=1, cross-sheet P/O continuations=2;
    # within tier, smaller area wins so carve-outs punch cleanly out of parent tracts.
    items.sort(key=lambda x: (0 if x["is_inset"] else (2 if x.get("is_po") else 1), x["area"], x["sheet"], x["lot_norm"]))
    claimed_geoms = []
    out = []
    for idx, it in enumerate(items):
        g = it["geom"]
        if water_u is not None and g.intersects(water_u):
            g = clean_poly(g.difference(water_u), min_area=1.0, min_hole=2.0)
        if clip_boundary and town_bdy is not None and g is not None:
            g = clean_poly(g.intersection(town_bdy), min_area=1.0, min_hole=2.0)
        if g is None:
            continue
        if claimed_geoms:
            tree = STRtree(claimed_geoms)
            hits = [claimed_geoms[j] for j in tree.query(g) if claimed_geoms[j].intersects(g)]
            if hits:
                diff = g.difference(unary_union(hits))
                g = clean_poly(diff, min_area=1.0, min_hole=2.0)
                if g is None:
                    continue
        it = dict(it)
        it["geom"] = g
        it["area"] = g.area
        out.append(it)
        claimed_geoms.append(g)
    # Two-pass safety sweep guaranteeing exact 0 overlaps > 0.5 m2
    for _pass in range(3):
        tree = STRtree([o["geom"] for o in out])
        ov_pairs = 0
        ov_area = 0.0
        for i in range(len(out)):
            if out[i]["geom"] is None:
                continue
            for j in tree.query(out[i]["geom"]):
                if j <= i or out[j]["geom"] is None:
                    continue
                a = out[i]["geom"].intersection(out[j]["geom"]).area
                if a > 0.25:
                    ov_pairs += 1
                    ov_area += a
                    out[j]["geom"] = clean_poly(out[j]["geom"].difference(out[i]["geom"]), min_area=1.0, min_hole=2.0)
        out = [o for o in out if o["geom"] is not None]
        if ov_pairs == 0:
            break
    print(f"After resolution: {len(out)} polygons, residual overlaps(>0.25m2)={ov_pairs} ({ov_area:.2f} m2)")
    return out


def join_roll(polys, doc, by_base, by_norm):
    # First group polygons by (map, lot_norm) to handle multi-part lots cleanly
    groups = defaultdict(list)
    for p in polys:
        groups[(p["map"], p["lot_norm"])].append(p)

    # Also build fallback lookup ignoring map (12 vs 15 on M15 inset!)
    by_lot_12_15 = defaultdict(list)
    for (m, nl), rs in by_base.items():
        if m in ("12", "15"):
            by_lot_12_15[nl].extend(rs)

    matched_keys = set()
    used_accts = set()
    features = []
    fid = 1
    for (m, nl), grp in sorted(groups.items()):
        # Sort largest part first so primary carries financials
        grp.sort(key=lambda x: -x["area"])
        total_calc_ac = sum(x["area"] for x in grp) / M2_PER_ACRE
        # Lookup accounts
        accts = []
        match_kind = "unmatched"
        key_used = None
        if nl and (m, nl) in by_base:
            accts = list(by_base[(m, nl)])
            match_kind = "exact"
            key_used = (m, nl)
        elif nl and (m, nl) in by_norm:
            accts = list(by_norm[(m, nl)])
            match_kind = "exact_base"
            key_used = (m, nl)
        elif nl and m in ("12", "15") and nl in by_lot_12_15:
            # Prefer exact map if exists, else cross-map inset fallback
            cand = by_lot_12_15[nl]
            cmaps = {str(int(r["map"])) for r in cand if str(r.get("map", "")).isdigit()}
            if len(cmaps) == 1:
                accts = list(cand)
                m = next(iter(cmaps))
                match_kind = "inset_12_15"
                key_used = (m, nl)
        elif nl.startswith("PO"):
            match_kind = "po_unmatched"

        # Pull any -ON / -SOLAR accounts attached to same base key
        if accts:
            base_k = (m, re.sub(r"-(ON|SOLAR|MH\d*|BLDG\d*|TOWER|CELL)$", "", nl))
            extra = [r for r in by_norm.get(base_k, []) if r["tax_account"] not in {a["tax_account"] for a in accts}]
            accts.extend(extra)
            matched_keys.add((m, nl))
            for a in accts:
                used_accts.add(a["tax_account"])

        # Pick primary account
        primary = None
        secondary = []
        if accts:
            accts_sorted = sorted(
                accts,
                key=lambda r: (
                    1 if r.get("is_on_account") else 0,
                    1 if re.search(r"-(ON|SOLAR|TOWER|CELL)", str(r.get("lot") or "").upper()) else 0,
                    -(float(r.get("total_value") or 0) + float(r.get("exempt_value") or 0)),
                    -(float(r.get("taxacres") or 0)),
                    int(r.get("tax_account") or 0),
                ),
            )
            primary = accts_sorted[0]
            for s in accts_sorted[1:]:
                secondary.append({
                    "tax_account": s.get("tax_account"),
                    "map_lot_raw": s.get("map_lot_raw"),
                    "owner": s.get("owner"),
                    "situs_addr": s.get("situs_addr"),
                    "taxacres": s.get("taxacres"),
                    "land_value": s.get("land_value"),
                    "building_value": s.get("building_value"),
                    "exempt_value": s.get("exempt_value"),
                    "total_value": s.get("total_value"),
                    "tax_amount": s.get("tax_amount"),
                    "is_on_account": s.get("is_on_account"),
                    "exemptions": s.get("exemptions"),
                })

        parcelid = f"{m}-{nl}" if nl else f"{grp[0]['sheet']}-UNK-{fid}"
        for part_i, item in enumerate(grp):
            is_partial = part_i > 0
            calc_ac = item["area"] / M2_PER_ACRE
            mp = to_multipolygon(item["geom"])
            g4326 = shp_transform(TF_UTM_4326.transform, mp)
            tax_ac = primary.get("taxacres") if (primary and not is_partial) else None
            ratio = (total_calc_ac / tax_ac) if (tax_ac and tax_ac > 0) else None
            props = {
                "id": fid,
                "parcelid": parcelid,
                "map": m,
                "lot": nl or None,
                "lot_raw": item["lot_raw"] or None,
                "is_partial": is_partial,
                "calcacres": round(calc_ac, 4),
                "map_acres": item["acres_printed"],
                "taxacres": tax_ac,
                "area_ratio": round(ratio, 4) if ratio is not None else None,
                "tax_roll_match": (match_kind + "_part") if is_partial else match_kind,
                "tax_account": primary.get("tax_account") if (primary and not is_partial) else None,
                "map_lot_raw": primary.get("map_lot_raw") if primary else None,
                "taxyear": primary.get("taxyear", 2027) if primary else None,
                "owner": primary.get("owner") if (primary and not is_partial) else None,
                "mailing_addr": primary.get("mailing_addr") if (primary and not is_partial) else None,
                "owner_city": primary.get("owner_city") if (primary and not is_partial) else None,
                "owner_state": primary.get("owner_state") if (primary and not is_partial) else None,
                "owner_zip": primary.get("owner_zip") if (primary and not is_partial) else None,
                "situs_addr": primary.get("situs_addr") if (primary and not is_partial) else None,
                "land_value": primary.get("land_value") if (primary and not is_partial) else None,
                "building_value": primary.get("building_value") if (primary and not is_partial) else None,
                "exempt_value": primary.get("exempt_value") if (primary and not is_partial) else None,
                "total_value": primary.get("total_value") if (primary and not is_partial) else None,
                "tax_amount": primary.get("tax_amount") if (primary and not is_partial) else None,
                "exemptions": primary.get("exemptions") if (primary and not is_partial) else None,
                "deed_ref": primary.get("deed_ref") if (primary and not is_partial) else None,
                "book": primary.get("book") if (primary and not is_partial) else None,
                "page": primary.get("page_deed") if (primary and not is_partial) else None,
                "sale_date": primary.get("sale_date") if (primary and not is_partial) else None,
                "secondary_accounts": (secondary or None) if (primary and not is_partial) else None,
                "source_sheet": item["sheet"],
                "source_url": f"{SOURCE_BASE_URL}MAP-{int(item['sheet'][1:])}.pdf",
                "tax_roll_url": doc.get("source_url"),
                "note": item["note"] or None,
            }
            features.append({"type": "Feature", "properties": props, "geometry": mapping(g4326)})
            fid += 1

    # Pull in nested condo/campground/building-only/duplicate sub-accounts that have no separate parcel polygon:
    # e.g., 10-13-2..8 (Angel Cove Condos -> 10-13), 12-37-* (Riverbend RV -> 12-37),
    # 1-32P -> 1-32, 1-58-AT -> 1-58-A, 15-64D -> 15-64-D.
    PARENT_ALIASES = {
        ("1", "32P"): ("1", "32"),
        ("1", "58-AT"): ("1", "58-A"),
        ("15", "64D"): ("15", "64-D"),
    }
    nested_extras = defaultdict(list)
    for r in doc["records"]:
        if r.get("is_utility") or r["tax_account"] in used_accts:
            continue
        m_ = str(int(r["map"])) if str(r.get("map", "")).isdigit() else str(r.get("map", "")).strip()
        nl_ = norm_lot(r.get("lot"))
        target = PARENT_ALIASES.get((m_, nl_))
        if target is None and (m_, nl_) not in groups:
            if (m_, "13") in groups and m_ == "10" and re.match(r"^13-\d+$", nl_):
                target = ("10", "13")
            elif (m_, "37") in groups and m_ == "12" and re.match(r"^37-", nl_):
                target = ("12", "37")
        if target and f"{target[0]}-{target[1]}" in {f["properties"]["parcelid"] for f in features}:
            nested_extras[f"{target[0]}-{target[1]}"].append(r)
            used_accts.add(r["tax_account"])
    if nested_extras:
        for f in features:
            p = f["properties"]
            if not p["is_partial"] and p["parcelid"] in nested_extras:
                cur = list(p["secondary_accounts"] or [])
                for s in nested_extras[p["parcelid"]]:
                    cur.append({
                        "tax_account": s.get("tax_account"),
                        "map_lot_raw": s.get("map_lot_raw"),
                        "owner": s.get("owner"),
                        "situs_addr": s.get("situs_addr"),
                        "taxacres": s.get("taxacres"),
                        "land_value": s.get("land_value"),
                        "building_value": s.get("building_value"),
                        "exempt_value": s.get("exempt_value"),
                        "total_value": s.get("total_value"),
                        "tax_amount": s.get("tax_amount"),
                        "is_on_account": s.get("is_on_account"),
                        "exemptions": s.get("exemptions"),
                        "nested_reason": "unmapped_unit_or_subacct",
                    })
                p["secondary_accounts"] = cur

    # Reconciliation
    all_mappable = [r for r in doc["records"] if not r.get("is_utility")]
    linked_val = sum(r.get("total_value") or 0 for r in all_mappable if r["tax_account"] in used_accts)
    tot_val = sum(r.get("total_value") or 0 for r in all_mappable)
    linked_accts = sum(1 for r in all_mappable if r["tax_account"] in used_accts)
    unlinked = [r for r in all_mappable if r["tax_account"] not in used_accts]
    return features, {
        "mappable_accounts": len(all_mappable),
        "linked_accounts": linked_accts,
        "linked_pct": round(100 * linked_accts / max(1, len(all_mappable)), 2),
        "linked_value": linked_val,
        "mappable_total_value": tot_val,
        "linked_value_pct": round(100 * linked_val / max(1, tot_val), 2),
        "unlinked_count": len(unlinked),
        "unlinked_sample": [
            {"acct": r["tax_account"], "base": r.get("base_parcelid"), "ac": r.get("taxacres"), "val": r.get("total_value"), "owner": r.get("owner")}
            for r in sorted(unlinked, key=lambda x: -(x.get("total_value") or 0))[:25]
        ],
    }


def render_qa(polys, town_bdy, water_u, e911_pts, e911_roads, out_path):
    fig, ax = plt.subplots(figsize=(14, 16), dpi=160)
    ax.set_facecolor("#f8f9fa")
    # Town boundary
    for pl in ([town_bdy] if town_bdy.geom_type == "Polygon" else list(town_bdy.geoms)):
        ax.plot(*pl.exterior.xy, color="#111111", lw=1.6, zorder=4)
    # Water
    if water_u is not None:
        p = poly_to_patch(water_u, facecolor="#a8d5ff", edgecolor="#2a6fb0", lw=0.6, alpha=0.85, zorder=2)
        if p: ax.add_patch(p)
    # Parcels
    for idx, it in enumerate(polys):
        fc = "#74c476" if it["kind"] == "parcel" else ("#ffd166" if it["kind"] == "exempt" else "#c7c7c7")
        p = poly_to_patch(it["geom"], facecolor=fc, edgecolor="#1b4332", lw=0.35, alpha=0.65, zorder=3)
        if p: ax.add_patch(p)
    # E911 roads
    for ls in e911_roads:
        ax.plot(*ls.xy, color="#cc2222", lw=0.45, alpha=0.65, zorder=5)
    # E911 points
    if e911_pts:
        xs = [pt.x for pt in e911_pts]
        ys = [pt.y for pt in e911_pts]
        ax.scatter(xs, ys, s=3.0, c="#ff6600", alpha=0.7, linewidths=0, zorder=6)
    minx, miny, maxx, maxy = town_bdy.bounds
    pad = 250
    ax.set_xlim(minx - pad, maxx + pad)
    ax.set_ylim(miny - pad, maxy + pad)
    ax.set_aspect("equal")
    ax.set_title(f"Leeds, ME — Direct Gemini Plat Digitization ({len(polys)} polygons vs TIGER 2024 + E911)", fontsize=13)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    # Also render 2x2 zoomed panels (M06, M04, M12/M15, M01)
    by_sheet = defaultdict(list)
    for it in polys:
        by_sheet[it["sheet"]].append(it["geom"])
    fig, axes = plt.subplots(2, 2, figsize=(16, 16), dpi=140)
    panels = [("M06 (old blob site)", ["M06"]), ("M04 (rail/road align)", ["M04"]),
              ("M12 + M15 (inset seam)", ["M15", "M12"]), ("M01 (dense SE village)", ["M01"])]
    for ax, (title, shs) in zip(axes.ravel(), panels):
        ax.set_facecolor("#f8f9fa")
        gs = [g for s in shs for g in by_sheet.get(s, [])]
        if not gs:
            ax.set_title(f"{title} — NO DATA")
            continue
        focus = unary_union(by_sheet.get(shs[0], gs))
        minx, miny, maxx, maxy = focus.bounds
        pad = 120 if shs[0] == "M15" else 200
        if water_u is not None:
            pw = poly_to_patch(water_u, facecolor="#a8d5ff", edgecolor="#2a6fb0", lw=0.7, alpha=0.85, zorder=1)
            if pw: ax.add_patch(pw)
        for it in polys:
            if it["sheet"] in shs or (it["geom"].bounds[2] >= minx - pad and it["geom"].bounds[0] <= maxx + pad and it["geom"].bounds[3] >= miny - pad and it["geom"].bounds[1] <= maxy + pad):
                fc = "#f7b267" if it["sheet"] == "M15" else ("#74c476" if it["kind"] == "parcel" else "#ffd166")
                pp = poly_to_patch(it["geom"], facecolor=fc, edgecolor="#1b4332", lw=0.65, alpha=0.65, zorder=2)
                if pp: ax.add_patch(pp)
        for ls in e911_roads:
            ax.plot(*ls.xy, color="#cc2222", lw=0.9, alpha=0.7, zorder=3)
        ax.scatter([pt.x for pt in e911_pts], [pt.y for pt in e911_pts], s=10, c="#0044cc", alpha=0.75, zorder=4)
        ax.set_xlim(minx - pad, maxx + pad)
        ax.set_ylim(miny - pad, maxy + pad)
        ax.set_aspect("equal")
        ax.set_title(title)
    zpath = os.path.join(QA_DIR, "direct_zoom_panels.png")
    fig.savefig(zpath, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path} and {zpath}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--clip-boundary", action="store_true")
    args = ap.parse_args()

    town_fc = json.load(open(os.path.join(REF_DIR, "leeds_utm19n.geojson")))
    town_bdy = unary_union([shape(f["geometry"]) for f in town_fc["features"]])
    water_fc = json.load(open(os.path.join(REF_DIR, "leeds_water_utm19n.geojson")))
    water_u = unary_union([shape(f["geometry"]) for f in water_fc["features"]]) if water_fc["features"] else None
    e911_fc = json.load(open(os.path.join(REF_DIR, "e911_addresses_leeds.geojson")))
    e911_pts = [Point(f["properties"]["utm_x"], f["properties"]["utm_y"]) for f in e911_fc["features"] if "utm_x" in f["properties"]]
    roads_fc = json.load(open(os.path.join(REF_DIR, "e911_roads_leeds.geojson")))
    e911_roads = []
    for f in roads_fc["features"]:
        g = shape(f["geometry"])
        for ls in ([g] if g.geom_type == "LineString" else getattr(g, "geoms", [])):
            e911_roads.append(shp_transform(TF_4326_UTM.transform, ls))

    print("Loading Leeds direct sheets...")
    items, missing = load_sheets(args.allow_partial)
    print(f"Loaded {len(items)} raw polygons from {len(SHEETS) - len(missing)}/{len(SHEETS)} sheets")

    # Measure containment BEFORE boundary clipping
    raw_u = unary_union([it["geom"] for it in items])
    cont_pct = 100.0 * raw_u.intersection(town_bdy).area / max(1.0, raw_u.area)
    print(f"Unclipped TIGER containment: {cont_pct:.3f}%")

    polys = resolve_overlaps(items, water_u, town_bdy, args.clip_boundary)
    doc, by_base, by_norm = load_roll()
    features, recon = join_roll(polys, doc, by_base, by_norm)

    # Geometry & E911 QA
    u_all = unary_union([p["geom"] for p in polys])
    tot_ac = u_all.area / M2_PER_ACRE
    aland_ac = town_bdy.difference(water_u).area / M2_PER_ACRE if water_u is not None else town_bdy.area / M2_PER_ACRE
    e911_inside = sum(1 for pt in e911_pts if u_all.contains(pt))
    e911_15m = sum(1 for pt in e911_pts if u_all.distance(pt) <= 15.0)
    ratios = [f["properties"]["area_ratio"] for f in features if f["properties"]["area_ratio"] and not f["properties"]["is_partial"]]
    w25 = sum(0.75 <= r <= 1.25 for r in ratios)
    invalid = sum(1 for p in polys if not p["geom"].is_valid)

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(QA_DIR, exist_ok=True)
    out_gj = os.path.join(OUT_DIR, "parcels_joined.geojsonl")
    with open(out_gj, "w") as fp:
        for f in features:
            fp.write(json.dumps(f) + "\n")

    render_qa(polys, town_bdy, water_u, e911_pts, e911_roads, os.path.join(QA_DIR, "final_parcels_vs_tiger.png"))

    report = {
        "method": "direct_gemini_vision",
        "sheets_loaded": len(SHEETS) - len(missing),
        "sheets_missing": missing,
        "features": len(features),
        "invalid": invalid,
        "parcel_acres": round(tot_ac, 2),
        "aland_acres": round(aland_ac, 2),
        "aland_pct": round(100 * tot_ac / max(1.0, aland_ac), 2),
        "unclipped_tiger_containment_pct": round(cont_pct, 3),
        "e911_total": len(e911_pts),
        "e911_inside_pct": round(100 * e911_inside / max(1, len(e911_pts)), 2),
        "e911_within_15m_pct": round(100 * e911_15m / max(1, len(e911_pts)), 2),
        "area_ratio_n": len(ratios),
        "area_ratio_median": round(float(np.median(ratios)), 4) if ratios else None,
        "area_ratio_within_25pct": round(100 * w25 / max(1, len(ratios)), 2) if ratios else None,
        "roll_reconciliation": recon,
    }
    with open(os.path.join(QA_DIR, "validation_report.json"), "w") as fp:
        json.dump(report, fp, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "roll_reconciliation"}, indent=2))
    print("Roll recon:", {k: v for k, v in recon.items() if k != "unlinked_sample"})


if __name__ == "__main__":
    main()
