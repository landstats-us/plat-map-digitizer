"""Merge all Orient, ME digitized frames in priority order with strict zero-overlap
and interior-hole sliver guards, generate Map 01 large timberland/island remainders,
join 2026 commitment-book attributes, and write output/orient/orient_parcels.geojsonl.
"""
from __future__ import annotations
import json
import os
import re
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
import numpy as np
from shapely.geometry import LineString, MultiPolygon, Polygon, box, mapping, shape
from shapely.ops import polygonize, split, unary_union
from shapely.strtree import STRtree
from shapely.validation import make_valid
import config as C
import geo_utils as G


OVERRIDES_JSON = os.path.join(C.INTER_DIR, "label_overrides.json")
OCR_CACHE_JSON = os.path.join(C.INTER_DIR, "ocr_cache.json")

# Priority order: lake insets (highest res) -> rural sheets -> 06_inset -> Map 01 base
FRAME_ORDER = (
    [f"{i:02d}" for i in range(8, 20)]
    + ["06_inset"]
    + [f"{i:02d}" for i in range(2, 8)]
)


def _clean_poly_min(geom, min_m2: float = 20.0):
    polys = [p for p in G.only_polys(geom) if p.area >= min_m2]
    if not polys:
        return None
    return make_valid(unary_union(polys))


def _load_tax_roll() -> dict:
    with open(C.TAX_ROLL_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_tax_props(pid: Optional[str], tr: dict) -> dict:
    if not pid or pid not in tr["by_parcel"]:
        return {
            "tax_roll_match": "unmatched",
            "tax_account": None,
            "map_lot_raw": None,
            "owner": None,
            "mailing_addr": None,
            "situs_addr": None,
            "land_value": None,
            "building_value": None,
            "exempt_value": None,
            "total_value": None,
            "tax_amount": None,
            "exemptions": None,
            "deed_ref": None,
            "secondary_accounts": None,
            "taxacres": None,
        }
    accts = tr["by_parcel"][pid]
    # Primary account = largest assessment or first
    primary = sorted(accts, key=lambda a: (-(a["total_value"] or 0), a["tax_account"]))[0]
    sec = accts[1:] if len(accts) > 1 else None
    match_kind = "exact" if len(primary["map_lots"]) == 1 else "multi_lot_account"
    return {
        "tax_roll_match": match_kind,
        "tax_account": primary["tax_account"],
        "map_lot_raw": primary["map_lot_raw"],
        "owner": primary["owner"],
        "mailing_addr": primary["mailing_addr"],
        "situs_addr": primary["situs_addr"],
        "land_value": primary["land_value"],
        "building_value": primary["building_value"],
        "exempt_value": primary["exempt_value"],
        "total_value": primary["total_value"],
        "tax_amount": primary["tax_amount"],
        "exemptions": primary["exemptions"] or None,
        "deed_ref": primary["deed_ref"],
        "secondary_accounts": (
            [{"tax_account": a["tax_account"], "owner": a["owner"], "map_lot_raw": a["map_lot_raw"], "total_value": a["total_value"]} for a in sec]
            if sec else None
        ),
        "taxacres": primary["acres"],
    }


def _absorb_interior_slivers(records: List[dict], max_sliver_m2: float = 400.0) -> int:
    """Absorb tiny interior pinhole slivers (< max_sliver_m2) inside the union of all parcels
    into the adjacent parcel with the longest shared boundary.
    """
    cov = unary_union([make_valid(r["geom_w"]) for r in records if r["geom_w"] is not None])
    slivers = []
    for p in G.only_polys(cov):
        for hole in p.interiors:
            hp = make_valid(Polygon(hole.coords))
            if 0.0 < hp.area < max_sliver_m2:
                slivers.append(hp)
    if not slivers:
        return 0
    geoms = [r["geom_w"] for r in records]
    tree = STRtree(geoms)
    absorbed = 0
    for sl in slivers:
        sl_b = sl.buffer(0.5)
        best_idx = None
        best_len = 0.0
        for j in tree.query(sl_b):
            j = int(j)
            bl = records[j]["geom_w"].boundary.intersection(sl_b).length
            if bl > best_len:
                best_len = bl
                best_idx = j
        if best_idx is not None and best_len > 0.0:
            records[best_idx]["geom_w"] = make_valid(unary_union([records[best_idx]["geom_w"], sl]))
            absorbed += 1
    return absorbed


def _build_map01_remainders(bnd, nhd_wb, occupied_w) -> List[dict]:
    """Construct Map 01 giant timberland parcels (001-001, 001-011, 001-002) and islands
    (001-003 Round, 001-004 Bear, 001-005 Half Moon) from Orient land minus higher-priority sheets.
    """
    out = []
    town_land = make_valid(bnd.difference(nhd_wb)) if nhd_wb is not None else bnd
    # Remove already-digitized sheets (buffer slightly to avoid 1-m road edge hairlines? No, exact diff first then filter slivers!)
    rem = make_valid(town_land.difference(occupied_w))

    # Extract US Route 1 extended slightly past town boundary to split West vs East cleanly
    sr_lines = G.load_lines_work([C.SEC_ROADS_GEO])
    from shapely.ops import linemerge
    sr_u = unary_union(sr_lines)
    # Use a single continuous LineString for US Route 1
    rt1_coords = []
    if sr_u.geom_type == "MultiLineString":
        merged = linemerge(sr_u)
        rt1_parts = [merged] if merged.geom_type == "LineString" else list(merged.geoms)
    else:
        rt1_parts = [sr_u]
    rt1_main = max(rt1_parts, key=lambda l: l.length)

    # Split remaining polygons using US Route 1 (buffered 0.01? Better: split LineString or buffer 12m road corridor!)
    # Buffering US Route 1 by 8m removes the ~16m ROW cleanly without introducing slivers.
    rt1_row = rt1_main.buffer(8.0)
    rem_no_rt1 = make_valid(rem.difference(rt1_row))

    # Also separate Longley Lake SE block (001-002, ~1412 ac) from NE block (001-011, ~6047 ac)
    # along the real boundary: line from Longley Lake north tip / Peters Cove Rd -> Grand Lake!
    # Look at Map 01 & reference_map.png: Peters Cove Rd runs from Rt1 (589906, 5073531) SE to (591828, 5072372)!
    peters_lines = G.load_lines_work([C.LOCAL_ROADS_GEO], name_filter=r"Peters Cove")
    peters_row = unary_union([l.buffer(6.0) for l in peters_lines]) if peters_lines else Polygon()
    rem_split = make_valid(rem_no_rt1.difference(peters_row))

    # Classify each major connected piece (> 50 ac) and each island (> 0.5 ac inside Grand Lake)
    # West of Rt 1 (x < 589000 at middle latitude) -> 001-001 (9,204 ac)
    # East of Rt 1 & north of Peters Cove -> 001-011 (6,046.61 ac)
    # East of Rt 1 & south of Peters Cove (around Longley Lake) -> 001-002 (1,412 ac)
    islands_found = []
    west_parts, ne_parts, se_parts = [], [], []
    for p in G.only_polys(rem_split):
        ac = G.acres(p)
        if ac < 0.4:
            continue
        cx, cy = p.representative_point().x, p.representative_point().y
        # Check if piece is a Grand Lake island (surrounded by water / inside Grand Lake bbox)
        if 591700 < cx < 593000 and 5069700 < cy < 5071850 and ac < 50.0:
            islands_found.append((ac, cx, cy, p))
            continue
        if ac < 10.0:
            # Small roadside residual sliver; attach only if clearly part of main tracts
            continue
        # Test which side of US Route 1: interpolate Rt 1 X at y=cy
        h_line = LineString([(580000, cy), (600000, cy)])
        ix = rt1_main.intersection(h_line)
        rx = ix.x if ix.geom_type == "Point" else (min(q.x for q in ix.geoms) if not ix.is_empty else 589200.0)
        if cx < rx:
            west_parts.append(p)
        else:
            # South of Peters Cove Rd / Longley Lake area -> 001-002
            if cy < 5072500 and cx < 592000:
                se_parts.append(p)
            else:
                ne_parts.append(p)

    # Sort remaining islands by area/latitude to map Half Moon (~31.6 ac), Bear (~3.4 ac), Round (~1.4 ac)
    islands_found.sort(key=lambda x: -x[0])
    print("Map 01 islands found:", [(round(a, 2), round(x, 0), round(y, 0)) for a, x, y, _ in islands_found])
    if islands_found:
        # Largest (~36.7 ac NHD, tax 31.57 ac) = Half Moon Island (001-005)
        out.append({"frame": "01", "map": "001", "lot": "005", "parcelid": "001-005", "geom_w": islands_found[0][3], "note": "Half Moon Island (NHD waterbody hole minus overlays)"})
    for a, x, y, ip in islands_found[1:]:
        if 592200 < x < 592500 and 5070300 < y < 5070900 and a > 5.0:
            out.append({"frame": "01", "map": "001", "lot": "004", "parcelid": "001-004", "geom_w": ip, "note": "Bear Island (NHD waterbody hole; tax 3.43 ac vs NHD 14.7 ac)"})
        elif 592500 < x < 592800 and 5070000 < y < 5070400:
            out.append({"frame": "01", "map": "001", "lot": "003", "parcelid": "001-003", "geom_w": ip, "note": "Round Island (NHD waterbody hole)"})

    if west_parts:
        out.append({"frame": "01", "map": "001", "lot": "001", "parcelid": "001-001", "geom_w": make_valid(unary_union(west_parts)), "note": "Map 1 base remainder west of US Route 1"})
    if ne_parts:
        out.append({"frame": "01", "map": "001", "lot": "011", "parcelid": "001-011", "geom_w": make_valid(unary_union(ne_parts)), "note": "Map 1 base remainder east of US Route 1 / north of Peters Cove Rd"})
    if se_parts:
        out.append({"frame": "01", "map": "001", "lot": "002", "parcelid": "001-002", "geom_w": make_valid(unary_union(se_parts)), "note": "Map 1 base remainder east of US Route 1 / SE Longley Lake area"})
    return out


def merge_all(include_map01: bool = True) -> List[dict]:
    tr = _load_tax_roll()
    bnd = G.load_boundary_work()
    nhd_wb = G.load_union_work(C.NHD_WATERBODY_GEO)

    ocr_cache = {}
    if os.path.exists(OCR_CACHE_JSON):
        with open(OCR_CACHE_JSON, "r", encoding="utf-8") as f:
            ocr_cache = json.load(f)
    overrides = {}
    if os.path.exists(OVERRIDES_JSON):
        with open(OVERRIDES_JSON, "r", encoding="utf-8") as f:
            overrides = json.load(f)

    # First pass: collect candidate features in strict priority order, applying overrides + OCR labels
    occupied = Polygon()
    records = []
    skip_keys = set(overrides.get("_skip", []))
    drop_ids = set(overrides.get("_drop", []))

    for key in FRAME_ORDER:
        jl = os.path.join(C.INTER_DIR, "candidates", f"cand_{key}.geojsonl")
        if not os.path.exists(jl):
            continue
        feats = G.read_geojsonl(jl)
        # Sort by area descending inside same frame? No, keep cand_id order; zero-overlap inside frame already!
        for ft in feats:
            cid = ft["properties"]["cand_id"]
            ckey = f"{key}:{cid}"
            if ckey in drop_ids or key in skip_keys:
                continue
            gw = make_valid(shape(ft["geometry"]))
            gw = gw.intersection(bnd)
            if gw.is_empty:
                continue
            # Also clip off open waterbody (keeping islands because NHD has island holes!)
            if nhd_wb is not None:
                gw = gw.difference(nhd_wb)
            gw = _clean_poly_min(gw, min_m2=25.0)
            if gw is None:
                continue
            # Priority cookie-cut against higher-priority already-placed parcels
            if not occupied.is_empty:
                gw = gw.difference(occupied)
                gw = _clean_poly_min(gw, min_m2=35.0)
                if gw is None:
                    continue

            map_num = f"{int(ft['properties']['map']):03d}"
            lot = None
            raw_ocr = ""
            verified = False
            if ckey in overrides:
                ov = overrides[ckey]
                if ov is None or ov == "DROP":
                    continue
                if re.match(r"^\d{3}-\d{3}", str(ov)):
                    pid = str(ov)
                    map_num, lot = pid.split("-", 1)
                else:
                    lot = str(ov)
                raw_ocr = f"override:{ov}"
                verified = True
            elif ckey in ocr_cache:
                raw_ocr = ocr_cache[ckey].get("raw", "")
                lot = ocr_cache[ckey].get("norm")

            pid = f"{map_num}-{lot}" if lot else f"{map_num}-UNK-{key}-{cid}"
            records.append({
                "frame": key,
                "map": map_num,
                "lot": lot,
                "parcelid": pid,
                "label_raw": raw_ocr or None,
                "label_verified": verified,
                "geom_w": gw,
                "note": None,
            })
            occupied = make_valid(unary_union([occupied, gw]))

    # Add Map 01 giant parcels & islands
    if include_map01:
        m1 = _build_map01_remainders(bnd, nhd_wb, occupied)
        for rec in m1:
            gw = _clean_poly_min(rec["geom_w"].intersection(bnd).difference(occupied), min_m2=25.0)
            if gw is None:
                continue
            rec["geom_w"] = gw
            rec["label_raw"] = rec["parcelid"]
            rec["label_verified"] = True
            records.append(rec)
            occupied = make_valid(unary_union([occupied, gw]))

    # Absorb tiny interior pinhole slivers (< 400 m2)
    n_abs = _absorb_interior_slivers(records, max_sliver_m2=400.0)
    print(f"Absorbed {n_abs} interior pinhole slivers (< 400 m2)")

    # Final strict zero-overlap verification pass (in case sliver absorption touched neighbor edge)
    clean_occ = Polygon()
    final_records = []
    for r in records:
        gw = make_valid(r["geom_w"])
        if not clean_occ.is_empty:
            gw = gw.difference(clean_occ)
        gw = _clean_poly_min(gw, min_m2=25.0)
        if gw is None:
            continue
        r["geom_w"] = G.as_multipolygon(gw)
        if r["geom_w"] is None:
            continue
        clean_occ = make_valid(unary_union([clean_occ, r["geom_w"]]))
        final_records.append(r)

    # Merge duplicate parcelids ONLY if from same map (e.g. a road split inside a lot? Keep separate or union!)
    # Better: union fragments with identical real parcelid (not UNK) that belong to the same sheet!
    grouped = {}
    out_recs = []
    for r in final_records:
        pid = r["parcelid"]
        if "-UNK-" in pid:
            out_recs.append(r)
        elif pid not in grouped:
            grouped[pid] = r
            out_recs.append(r)
        else:
            prev = grouped[pid]
            prev["geom_w"] = G.as_multipolygon(unary_union([prev["geom_w"], r["geom_w"]]))
            prev["frame"] = ",".join(sorted(set(prev["frame"].split(",") + [r["frame"]])))

    # Write final GeoJSONL & GeoJSON in EPSG:4326
    out_feats = []
    for r in out_recs:
        pid = r["parcelid"]
        tr_props = _build_tax_props(pid if "-UNK-" not in pid else None, tr)
        calc_ac = round(G.acres(r["geom_w"]), 3)
        tax_ac = tr_props["taxacres"]
        ratio = round(calc_ac / tax_ac, 3) if tax_ac and tax_ac > 0 else None
        s_frames = [s for s in r["frame"].split(",")]
        src_page = int(r["map"])
        g_geo = G.as_multipolygon(make_valid(G.to_geo(r["geom_w"])))
        if g_geo is None:
            continue
        props = {
            "parcelid": pid,
            "map": r["map"],
            "lot": r["lot"],
            "taxacres": tax_ac,
            "calcacres": calc_ac,
            "area_ratio": ratio,
            **tr_props,
            "source_sheets": s_frames,
            "label_raw": r["label_raw"],
            "label_verified": bool(r["label_verified"]),
            "note": r["note"],
            "source_page": src_page,
            "source_url": C.SHEETS.get(f"{src_page:02d}", {}).get("url", C.SOURCE_URL),
            "tax_roll_url": C.COMMITMENT_URL,
        }
        out_feats.append({"type": "Feature", "properties": props, "geometry": mapping(g_geo)})

    os.makedirs(C.OUTPUT_DIR, exist_ok=True)
    n_w = G.write_geojsonl(C.PARCELS_GEOJSONL, out_feats)
    with open(C.PARCELS_GEOJSON, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": out_feats}, f)

    linked = sum(1 for ft in out_feats if ft["properties"]["tax_account"] is not None)
    tot_ac = sum(ft["properties"]["calcacres"] for ft in out_feats)
    print(f"Wrote {n_w} parcels ({linked} tax-roll linked), sum_calcacres={tot_ac:.1f} ac -> {C.PARCELS_GEOJSONL}")
    return out_feats


if __name__ == "__main__":
    merge_all()
