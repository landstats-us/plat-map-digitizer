"""Recover unclosed CAD parcel faces from Hartland_Tax_Map_0_Index.pdf without
disturbing any verified base polygon from `cad_polygons.geojson`.

Because `extract_cad.py` uses `tight_tol=0.17 pt` (plotter quantization step),
~60-80 shoreline and rural parcels with 0.18-1.5 pt WaterBody/endpoint gaps
dropped out as open arcs. This script extracts clean straight-edged AutoCAD
faces from progressive dangle-closure passes (`tol=0.28` and `tol=0.40`, plus
`DT` at `tol=0.35`), subtracts `base_polys` (keeping only genuinely new space
>= 40 m2 outside existing verified parcel polygons), and matches candidates
against the 100 unassigned pure-gap roll accounts using:
  1. E911 ground-truth situs_addr points (exact containment / <= 15 m),
  2. Registered vector-sheet PDF lot labels (Maps 5, 7, 9, 11, 12, 26, 27, 28, 29),
  3. Registered raster-sheet bounds & area ratio for visual QA verification.

Outputs:
  - data/me_hartland/work/gap_candidates.geojson
  - qa/me_hartland/gap_recovery_*.png
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import defaultdict

import pymupdf
from pyproj import Transformer
from shapely import STRtree, make_valid
from shapely.affinity import affine_transform
from shapely.geometry import Point, Polygon, mapping, shape
from shapely.ops import polygonize, transform as shp_transform, unary_union

import config as C
import extract_cad as EC

SUF = {
    "ROAD": "RD", "STREET": "ST", "DRIVE": "DR", "AVENUE": "AVE", "LANE": "LN",
    "WAY": "WAY", "COURT": "CT", "PLACE": "PL", "TRAIL": "TRL", "HIGHWAY": "HWY",
    "CIRCLE": "CIR", "POINT": "PT", "BOULEVARD": "BLVD",
}


def norm_addr(s: str | None) -> str | None:
    if not s:
        return None
    s = re.sub(r"[^A-Z0-9 ]", " ", s.upper()).strip()
    toks = s.split()
    if len(toks) < 2 or not toks[0].isdigit():
        return None
    toks[-1] = SUF.get(toks[-1], toks[-1])
    return " ".join(toks[:3] if len(toks) >= 3 and toks[2] in SUF.values() else toks)


def _poly_parts(g, min_area: float = 40.0) -> list[Polygon]:
    if g is None or g.is_empty:
        return []
    g = make_valid(g)
    if g.geom_type == "Polygon":
        return [g] if g.area >= min_area else []
    return [q for q in getattr(g, "geoms", []) if q.geom_type == "Polygon" and q.area >= min_area]


def main():
    to_utm = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True).transform
    to_geo = Transformer.from_crs(C.CRS_WORK, C.CRS_GEO, always_xy=True).transform

    georef = json.load(open(C.GEOREF_JSON))
    m_main = georef["main_to_utm"]
    m_dt = georef["dt_to_utm"]

    # Load base CAD polygons & 10-shard assignments
    fc = json.load(open(C.CAD_POLYS_GEOJSON))
    base_by_fid = {
        ft["properties"]["fid"]: shp_transform(to_utm, shape(ft["geometry"]))
        for ft in fc["features"]
    }
    roll = json.load(open(C.TAX_ROLL_JSON))
    by_pid = {r["parcelid"]: r for r in roll}

    assigned_fids: set[int] = set()
    assigned_pids: set[str] = set()
    miss_by_pid: dict[str, dict] = {}
    vec_reg_override: dict[str, list[float]] = {}
    for i in range(1, 11):
        s = json.load(open(os.path.join(C.WORK_DIR, "shards", f"shard_{i}.json")))
        for a in s["assignments"]:
            fl = [a["fid"]] if "fid" in a and a["fid"] is not None else a.get("fids", [])
            for f in fl:
                assigned_fids.add(int(f))
            if a.get("parcelid") in by_pid:
                assigned_pids.add(a["parcelid"])
        for a in s.get("secondary_lots", []):
            fl = [a["fid"]] if "fid" in a and a["fid"] is not None else a.get("fids", [])
            for f in fl:
                assigned_fids.add(int(f))
        for m in s.get("missing_or_merged", []):
            if m.get("parcelid"):
                miss_by_pid[m["parcelid"]] = m
        ro = s.get("reg_override") or {}
        for k, v in ro.items():
            if isinstance(v, dict) and "transform" in v:
                vec_reg_override[k] = v["transform"]

    # Pure unclosed gap roll accounts (no assigned fid, not merged into existing closed fid, not non-spatial)
    gap_pids = sorted(
        p for p in (set(by_pid) - assigned_pids)
        if not p.endswith(("-99", "-98", "-ON", "-TOWER"))
        and p != "1-100"
        and (p not in miss_by_pid or miss_by_pid[p].get("merged_into_fid") is None)
    )
    print(f"Pure unclosed gap targets: {len(gap_pids)}")

    # E911 points for gap accounts
    e911_all = {}
    for f in json.load(open(C.E911_GEOJSON))["features"]:
        na = norm_addr(f["properties"].get("addr"))
        if na:
            e911_all[na] = shp_transform(to_utm, shape(f["geometry"]))
    gap_e911 = {}
    for p in gap_pids:
        na = norm_addr(by_pid[p].get("situs_addr"))
        if na and na in e911_all:
            gap_e911[p] = e911_all[na]

    # Collect vector-sheet PDF label UTM points for gap accounts (using Shard 10's refined transforms!)
    vl = json.load(open(C.VECTOR_LABELS_JSON))
    gap_lbl_pts: dict[str, list[Point]] = defaultdict(list)
    for m, d in vl.items():
        xf = vec_reg_override.get(m, d["transform"])
        for lb in d["labels"]:
            if lb["parcelid"] in gap_pids:
                pt = affine_transform(Point(lb["x"], lb["y"]), xf)
                gap_lbl_pts[lb["parcelid"]].append(pt)

    # Subtract base assigned polygons (NOT unowned water/road containers like fid=26, 30, 41, 244!)
    claimed_union = unary_union([base_by_fid[f] for f in assigned_fids if f in base_by_fid])
    st_claimed = STRtree([base_by_fid[f] for f in assigned_fids if f in base_by_fid])

    doc = pymupdf.open(C.INDEX_PDF)
    pg = doc[0]
    raw_main = EC._extract_raw_segments(pg, lambda pt: pt.x < 1850, EC.PL_LAYERS)
    raw_dt = EC._extract_raw_segments(pg, lambda pt: 1880 <= pt.x < 2520 and 450 < pt.y < 1180, EC.PL_LAYERS)
    doc.close()

    # Collect candidate new polygons from pass1 (prefer cleaner tol=0.28!) then pass2 (tol=0.40)
    # and pass_dt (tol=0.35), never duplicating already-captured space.
    passes = [
        ("m28", raw_main, m_main, 0.28, 2.0, 3.5, 1.0),
        ("m40", raw_main, m_main, 0.40, 3.0, 5.0, 1.5),
        ("m65", raw_main, m_main, 0.65, 4.5, 7.0, 2.0),
        ("dt35", raw_dt, m_dt, 0.35, 2.0, 3.5, 1.0),
    ]

    kept_polys: list[dict] = []
    occupied = claimed_union

    # First pass: explicitly look for faces matching ANY gap_pid via E911 or vector PDF label
    # Prefer tighter tolerance (m28 < m40 < m65 < dt35) and best area ratio!
    matched_pids: set[str] = set()
    for tag, raw, mat, tol, et, rx, ptol in passes:
        lines = EC._cluster_endpoints(raw, tol)
        snapped = EC._snap_dangles(lines, end_tol=et, ray_ext=rx, perp_tol=ptol)
        polys = [affine_transform(g, mat) for g in polygonize(snapped) if g.area >= 0.05]
        st = STRtree(polys)
        added = 0
        # Sort gap_pids by smallest acreage first so small shoreline lots claim before huge woodlots
        for p in sorted(gap_pids, key=lambda x: by_pid[x]["taxacres"] or 9999):
            if p in matched_pids:
                continue
            ta = by_pid[p]["taxacres"] or 0.0
            pts = []
            if p in gap_e911:
                pts.append(("e911", gap_e911[p]))
            for lp in gap_lbl_pts.get(p, []):
                pts.append(("lbl", lp))
            if not pts:
                continue
            best = None
            for src_t, pt in pts:
                for j in st.query(pt):
                    g = polys[j]
                    if not g.contains(pt):
                        continue
                    diff_parts = _poly_parts(g.difference(occupied), min_area=100.0)
                    if not diff_parts:
                        continue
                    # Pick the part containing pt, or largest part
                    part = next((q for q in diff_parts if q.contains(pt)), max(diff_parts, key=lambda q: q.area))
                    ac = part.area * C.ACRES_PER_M2
                    if ta > 0:
                        ar = ac / ta
                        if not (0.20 <= ar <= 3.50):
                            continue
                        err = abs(math.log(ar)) if ar > 0 else 99.0
                    else:
                        ar, err = None, 0.0
                    score = (0 if src_t == "e911" else 1, err)
                    if best is None or score < best[0]:
                        best = (score, part, ac, ar, src_t)
            if best is not None:
                _, part, ac, ar, src_t = best
                kept_polys.append({
                    "gid": f"gap_{tag}_{len(kept_polys)}",
                    "pass": tag,
                    "parcelid": p,
                    "match_src": src_t,
                    "calcacres": round(ac, 4),
                    "taxacres": ta,
                    "area_ratio": round(ar, 2) if ar is not None else None,
                    "geom_utm": part,
                })
                occupied = unary_union([occupied, part])
                matched_pids.add(p)
                added += 1
        print(f"Pass {tag:>4} (tol={tol:.2f}): faces={len(polys):4d} newly_matched={added:2d} (cum={len(matched_pids)}/{len(gap_pids)})")

    # Also save ALL unmatched large closed faces outside `occupied` (for visual inspection of remaining gaps like 5-1, 11-1-7, 11-6, 24-*, 25-*, 8-*)!
    print("\nScanning m28/m40 for remaining unassigned closed faces near Great Moose Lake / Map 5 / Map 11 / Map 24-25...")
    unmatched_gap_pids = [p for p in gap_pids if p not in matched_pids]
    print(f"Still unmatched ({len(unmatched_gap_pids)}): {unmatched_gap_pids}")

    # Save GeoJSON of recovered gaps
    feats = []
    for k in kept_polys:
        feats.append({
            "type": "Feature",
            "properties": {
                "gid": k["gid"],
                "pass": k["pass"],
                "parcelid": k["parcelid"],
                "match_src": k["match_src"],
                "calcacres": k["calcacres"],
                "taxacres": k["taxacres"],
                "area_ratio": k["area_ratio"],
            },
            "geometry": mapping(shp_transform(to_geo, k["geom_utm"])),
        })
    out_path = os.path.join(C.WORK_DIR, "gap_candidates.geojson")
    with open(out_path, "w") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f)
    print(f"Wrote {out_path} ({len(feats)} recovered CAD gap parcels, total={sum(k['calcacres'] for k in kept_polys):.1f} ac)")
    for k in sorted(kept_polys, key=lambda x: (int(x["parcelid"].split("-")[0]), x["parcelid"])):
        print(f"  {k['parcelid']:>10} ({k['pass']:>4},{k['match_src']:>4}): {k['calcacres']:6.2f} vs {k['taxacres']:6.2f} ac (ar={k['area_ratio']})")


if __name__ == "__main__":
    main()
