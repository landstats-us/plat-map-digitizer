"""Stage 2: Assemble all 16 GeoPDF sheets in exact NAD83 / UTM zone 19N (EPSG:26919),
close per-sheet ArcMap dashed lines + tiny T-junctions + perimeter townline gaps,
polygonize ONCE globally (guaranteeing disjoint topology, 0 overlaps > 1 m^2, and
full interior-hole preservation), merge multi-part parcels sharing a parcelid, join
the 2026-2027 Real Estate Tax Commitment Book, and write WGS84 GeoJSONL.

Outputs:
  output/somerville/parcels.geojsonl
  output/somerville/parcels_<SHEET>.geojsonl
  output/somerville/unlinked_tax_accounts.json
  data/somerville/georef/transforms.json  (summary pointing to exact GeoPDF affines)
"""
from __future__ import annotations
import json, os
from collections import Counter, defaultdict
import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree
from scipy.spatial import cKDTree
import config as C
import geo_utils as G
from parse_tax_roll import normalize_lot_str


def _bridge_sheet_dashes(segs: list[LineString], max_gap_m: float, t_snap_m: float) -> list[LineString]:
    """Close ArcMap dashed-line gaps (e.g. shoreline/lot-line dashes) and tiny
    T-junction undershoots within a single sheet without shifting vertices."""
    if not segs:
        return []
    u = unary_union(segs)
    geoms = [g for g in getattr(u, "geoms", [u]) if g.geom_type == "LineString" and len(g.coords) >= 2]
    deg: Counter = Counter()
    for g in geoms:
        p0 = (round(g.coords[0][0], 2), round(g.coords[0][1], 2))
        p1 = (round(g.coords[-1][0], 2), round(g.coords[-1][1], 2))
        if p0 != p1:
            deg[p0] += 1
            deg[p1] += 1
    tips = [p for p, c in deg.items() if c == 1]
    bridges: list[LineString] = []
    if len(tips) >= 2:
        arr = np.asarray(tips, float)
        tree = cKDTree(arr)
        dists, idxs = tree.query(arr, k=2)
        seen = set()
        for i in range(len(tips)):
            j = int(idxs[i, 1])
            if dists[i, 1] <= max_gap_m:
                key = (min(i, j), max(i, j))
                if key not in seen:
                    seen.add(key)
                    bridges.append(LineString([tips[i], tips[j]]))
    if tips and t_snap_m > 0:
        tree_l = STRtree(geoms)
        for p in tips:
            pt = Point(p)
            best_d = t_snap_m
            best_q = None
            for k in tree_l.query(pt.buffer(t_snap_m)):
                g = geoms[int(k)]
                if (abs(g.coords[0][0] - p[0]) < 0.02 and abs(g.coords[0][1] - p[1]) < 0.02) or (
                    abs(g.coords[-1][0] - p[0]) < 0.02 and abs(g.coords[-1][1] - p[1]) < 0.02
                ):
                    continue
                dd = g.distance(pt)
                if 0.01 < dd < best_d:
                    best_d = dd
                    best_q = g.interpolate(g.project(pt))
            if best_q is not None:
                bridges.append(LineString([p, (best_q.x, best_q.y)]))
    return segs + bridges


def _close_townline_gaps(existing_lines: list[LineString], cousub_utm: Polygon) -> list[LineString]:
    """Close straight perimeter gaps where an adjacent-sheet townline segment was
    omitted (e.g. 003-17 west border and 010-24 north-east border), ONLY when the
    bridge chord stays within <= 5 m of the TIGER town boundary."""
    u = unary_union(existing_lines)
    geoms = [g for g in getattr(u, "geoms", [u]) if g.geom_type == "LineString" and len(g.coords) >= 2]
    deg: Counter = Counter()
    for g in geoms:
        p0 = (round(g.coords[0][0], 2), round(g.coords[0][1], 2))
        p1 = (round(g.coords[-1][0], 2), round(g.coords[-1][1], 2))
        if p0 != p1:
            deg[p0] += 1
            deg[p1] += 1
    bnd = cousub_utm.boundary
    # Only consider dangling tips lying right on the town boundary (< 3.5 m)
    btips = [p for p, c in deg.items() if c == 1 and bnd.distance(Point(p)) <= 3.5]
    added: list[LineString] = []
    if len(btips) < 2:
        return added
    # Order tips by distance along TIGER boundary and bridge adjacent pairs whose
    # straight chord stays strictly within <= 5 m of the boundary (gap <= 320 m).
    ordered = sorted((bnd.project(Point(p)), p) for p in btips)
    L = bnd.length
    used = set()
    for i in range(len(ordered)):
        if i in used:
            continue
        p = ordered[i][1]
        best = None
        for j in (i + 1, (i + 1) % len(ordered)):
            if j == i or j in used:
                continue
            q = ordered[j][1]
            d_eucl = float(np.hypot(p[0] - q[0], p[1] - q[1]))
            if 0.5 < d_eucl <= 320.0:
                chord = LineString([p, q])
                # Check midpoint + quartiles lie within 5 m of TIGER boundary
                max_off = max(bnd.distance(chord.interpolate(f, normalized=True)) for f in (0.25, 0.5, 0.75))
                if max_off <= 5.0:
                    if best is None or d_eucl < best[0]:
                        best = (d_eucl, j, chord)
        if best is not None:
            used.add(i)
            used.add(best[1])
            added.append(best[2])
    return added


def _ensure_multipolygon(geom) -> MultiPolygon | None:
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    if geom.geom_type == "Polygon":
        polys = [geom] if geom.area >= 0.5 else []
    elif geom.geom_type == "MultiPolygon":
        polys = [g for g in geom.geoms if g.area >= 0.5]
    elif geom.geom_type == "GeometryCollection":
        polys = [g for g in geom.geoms if g.geom_type == "Polygon" and g.area >= 0.5]
    else:
        return None
    if not polys:
        return None
    # Guard against microscopic (< 0.5 m^2) interior hole slivers while keeping all real holes
    cleaned = []
    for p in polys:
        holes = [r for r in p.interiors if Polygon(r).area >= 0.5]
        cp = Polygon(p.exterior, holes)
        if not cp.is_valid:
            cp = shapely.make_valid(cp)
        if cp.geom_type == "Polygon" and cp.area >= 0.5:
            cleaned.append(cp)
        elif cp.geom_type == "MultiPolygon":
            cleaned.extend([g for g in cp.geoms if g.area >= 0.5])
    return MultiPolygon(cleaned) if cleaned else None


def main():
    tr_data = json.load(open(C.TAX_ROLL_JSON))
    accts_by_pid: dict[str, list[dict]] = defaultdict(list)
    for a in tr_data["accounts"]:
        if a["parcelid"]:
            accts_by_pid[a["parcelid"]].append(a)

    cousub_utm = G.load_cousub_utm()
    all_lines: list[LineString] = []
    all_parc_lines: list[LineString] = []
    all_stream_lines: list[LineString] = []
    all_labels: list[dict] = []
    all_notes: list[dict] = []
    townline_pts: list[tuple[float, float]] = []

    print("1. Loading 16 GeoPDF sheets & bridging per-sheet ArcMap dashes...")
    for n in range(1, 17):
        s = f"Map{n:02d}"
        d = json.load(open(os.path.join(C.WORK_DIR, f"{s}.utm.json")))
        segs = [LineString(pl["coords"]) for pl in d["parc_lines"] if len(pl["coords"]) >= 2]
        all_parc_lines.extend(segs)
        wlines = [LineString(wl) for wl in d["water_lines"] if len(wl) >= 2]
        all_stream_lines.extend(LineString(sl) for sl in d.get("stream_lines", []) if len(sl) >= 2)
        rlines = [LineString(shape(rp).exterior.coords) for rp in d["row_polys"]]
        max_gap = 5.0 if n <= 10 else 2.5
        t_snap = 2.5 if n <= 10 else 1.2
        bridged = _bridge_sheet_dashes(segs + wlines + rlines, max_gap_m=max_gap, t_snap_m=t_snap)
        all_lines.extend(bridged)
        for pl in d["townline"]:
            for pt in pl:
                townline_pts.append((pt[0], pt[1]))
        for lb in d["labels"]:
            lot_norm = normalize_lot_str(lb["lot"])
            all_labels.append({
                "sheet": s, "map_num": n, "is_inset": n >= 11,
                "lot_raw": lb["lot"], "lot": lot_norm,
                "parcelid": f"{n:03d}-{lot_norm}",
                "x": lb["x"], "y": lb["y"],
            })
        for nt in d.get("non_lot_notes", []):
            all_notes.append({**nt, "sheet": s, "map_num": n})

    print(f"   Input lines: {len(all_lines)}, labels: {len(all_labels)}")
    # Measure townline accuracy vs TIGER 2024
    bnd = cousub_utm.boundary
    tl_dists = np.array([bnd.distance(Point(p)) for p in townline_pts])
    tl_summary = {
        "method": "Esri ArcMap GeoPDF embedded /VP /BBox /Measure (/LPTS, /GPTS) -> EPSG:26919",
        "n_sheets": 16,
        "n_townline_pts": len(townline_pts),
        "townline_vs_tiger_median_m": round(float(np.median(tl_dists)), 2),
        "townline_vs_tiger_p75_m": round(float(np.percentile(tl_dists, 75)), 2),
        "townline_vs_tiger_p95_m": round(float(np.percentile(tl_dists, 95)), 2),
        "townline_vs_tiger_max_m": round(float(tl_dists.max()), 2),
    }
    print(f"   Townline vs TIGER 2024: median={tl_summary['townline_vs_tiger_median_m']} m (was 143.1 m)")
    with open(os.path.join(C.GEOREF_DIR, "transforms.json"), "w") as f:
        json.dump(tl_summary, f, indent=2)

    print("2. Closing straight perimeter townline gaps (< 5 m off TIGER)...")
    t_bridges = _close_townline_gaps(all_lines, cousub_utm)
    print(f"   Added {len(t_bridges)} perimeter townline bridge(s):")
    for tb in t_bridges:
        c0, c1 = tb.coords[0], tb.coords[-1]
        print(f"     ({c0[0]:.1f},{c0[1]:.1f}) -> ({c1[0]:.1f},{c1[1]:.1f}) len={tb.length:.1f}m")
    all_lines.extend(t_bridges)

    print("3. Global planar polygonization in UTM 19N (0.10 m snap grid)...")
    u = unary_union(all_lines)
    u = unary_union(shapely.set_precision(u, 0.10))
    faces = [f for f in polygonize(u) if f.area >= 40.0]
    print(f"   Global planar faces (>=40 m^2): {len(faces)}")

    # Assign labels to faces (smallest containing face if nested)
    ftree = STRtree(faces)
    face_labels: dict[int, list[dict]] = defaultdict(list)
    unmatched_labels = []
    for lb in all_labels:
        pt = Point(lb["x"], lb["y"])
        hits = [(faces[int(j)].area, int(j)) for j in ftree.query(pt) if faces[int(j)].contains(pt)]
        if hits:
            hits.sort()
            face_labels[hits[0][1]].append(lb)
        else:
            unmatched_labels.append(lb)

    # Special explicit rule for Kinney Island (015-14): Map15 prints "Kinney Island / (Windsor)"
    # without a numeric lot label; tax roll account 229 is 015-14 "KINNEY ISLAND" (3.13 ac).
    kinney_pts = [nt for nt in all_notes if nt["sheet"] == "Map15" and "Kinney Island" in nt["text"]]
    if kinney_pts:
        kpt = Point(kinney_pts[0]["x"], kinney_pts[0]["y"])
        khits = [(faces[int(j)].area, int(j)) for j in ftree.query(kpt) if faces[int(j)].contains(kpt)]
        if khits:
            khits.sort()
            kj = khits[0][1]
            # Grab any adjacent unlabeled island piece sharing the straight Map15 water clip seam
            # inside the small island envelope (area < 5000 m^2 touching kj with >=15m shared boundary).
            island_faces = [kj]
            for nb in ftree.query(faces[kj].buffer(0.5)):
                nb = int(nb)
                if nb == kj or nb in face_labels:
                    continue
                if faces[nb].area < 6000.0:
                    sb = faces[kj].boundary.intersection(faces[nb].boundary).length
                    if sb >= 15.0:
                        island_faces.append(nb)
            for idx_f in island_faces:
                face_labels[idx_f].append({
                    "sheet": "Map15", "map_num": 15, "is_inset": True,
                    "lot_raw": "Kinney Island", "lot": "14",
                    "parcelid": "015-14",
                    "x": kinney_pts[0]["x"], "y": kinney_pts[0]["y"],
                    "note": "Kinney Island (no numeric lot label on Map15; text says 'Kinney Island / (Windsor)')",
                })
            print(f"   Assigned Kinney Island (015-14): {len(island_faces)} face(s), {sum(faces[i].area for i in island_faces)*C.ACRES_PER_M2:.2f} ac")

    # Surgical split: if any face holds >= 2 distinct rolled parcelids (e.g. 003-63 / 003-65
    # where a parcel divider terminates at a river/brook in ME_HYD24_A), re-polygonize ONLY
    # that face using interior parcel lines + ME_HYD24_A streams clipped to it, bridging small
    # dangling tips so streams elsewhere never fragment unrelated parcels.
    stream_tree = STRtree(all_stream_lines) if all_stream_lines else None
    parc_tree = STRtree(all_parc_lines) if all_parc_lines else None
    to_split = []
    for j, lbs in list(face_labels.items()):
        rolled_pids = sorted({lb["parcelid"] for lb in lbs if lb["parcelid"] in accts_by_pid})
        if len(rolled_pids) >= 2 and stream_tree is not None:
            to_split.append((j, lbs, rolled_pids))
    for j, lbs, rolled_pids in to_split:
        face_poly = faces[j]
        local_segs = [LineString(face_poly.exterior.coords)] + [LineString(ir.coords) for ir in face_poly.interiors]
        if parc_tree is not None:
            for pk in parc_tree.query(face_poly.buffer(1.0)):
                pl = all_parc_lines[int(pk)]
                if pl.intersects(face_poly):
                    local_segs.append(pl.intersection(face_poly.buffer(0.5)))
        for sk in stream_tree.query(face_poly.buffer(2.0)):
            sl = all_stream_lines[int(sk)]
            if sl.intersects(face_poly.buffer(1.0)):
                local_segs.append(sl)
        # Flatten geometry collections from intersection
        flat_segs = []
        for g in local_segs:
            if g.geom_type == "LineString" and g.length > 0.05:
                flat_segs.append(g)
            elif hasattr(g, "geoms"):
                flat_segs.extend(gg for gg in g.geoms if gg.geom_type == "LineString" and gg.length > 0.05)
        bridged_local = _bridge_sheet_dashes(flat_segs, max_gap_m=8.0, t_snap_m=8.0)
        lu = unary_union(shapely.set_precision(unary_union(bridged_local), 0.10))
        sub_faces = [sf for sf in polygonize(lu) if sf.area >= 40.0 and sf.representative_point().within(face_poly)]
        stree = STRtree(sub_faces) if sub_faces else None
        sub_labels: dict[int, list[dict]] = defaultdict(list)
        if stree is not None:
            for lb in lbs:
                pt = Point(lb["x"], lb["y"])
                hits = [(sub_faces[int(k)].area, int(k)) for k in stree.query(pt) if sub_faces[int(k)].contains(pt)]
                if hits:
                    hits.sort()
                    sub_labels[hits[0][1]].append(lb)
        distinct_sub_rolled = {lb["parcelid"] for slbs in sub_labels.values() for lb in slbs if lb["parcelid"] in accts_by_pid}
        if len(sub_labels) >= 2 and len(distinct_sub_rolled) == len(rolled_pids):
            unlab = [sf for k, sf in enumerate(sub_faces) if k not in sub_labels]
            assigned = {k: sub_faces[k] for k in sub_labels}
            for uf in unlab:
                best_k = max(assigned.keys(), key=lambda k: assigned[k].boundary.intersection(uf.boundary).length)
                merged_sf = unary_union([assigned[best_k], uf])
                if merged_sf.is_valid and merged_sf.geom_type == "Polygon":
                    assigned[best_k] = merged_sf
            del face_labels[j]
            for k, slbs in sub_labels.items():
                new_j = len(faces)
                faces.append(assigned[k])
                face_labels[new_j] = slbs
            print(f"   Surgically split multi-rolled face {j} ({rolled_pids}) -> {[(slbs[0]['parcelid'], round(assigned[k].area*C.ACRES_PER_M2,2)) for k, slbs in sub_labels.items()]}")

    print(f"   Labeled faces: {len(face_labels)}, unmatched labels: {len(unmatched_labels)}")
    if unmatched_labels:
        print("   UNMATCHED:", [(x["parcelid"], round(x["x"], 1), round(x["y"], 1)) for x in unmatched_labels])

    # Resolve any multi-label faces (prefer rolled parcelid, then inset)
    pid_faces: dict[str, list[int]] = defaultdict(list)
    pid_meta: dict[str, dict] = {}
    pid_notes: dict[str, list[str]] = defaultdict(list)
    for j, lbs in face_labels.items():
        uniq_pids = sorted({lb["parcelid"] for lb in lbs})
        chosen_lb = None
        if len(uniq_pids) == 1:
            chosen_lb = sorted(lbs, key=lambda x: (not x["is_inset"], x["sheet"]))[0]
        else:
            # Prefer a label present in the 2026-2027 tax roll, then inset
            rolled = [lb for lb in lbs if lb["parcelid"] in accts_by_pid]
            pool = rolled if rolled else lbs
            chosen_lb = sorted(pool, key=lambda x: (not x["is_inset"], x["sheet"]))[0]
            others = [p for p in uniq_pids if p != chosen_lb["parcelid"]]
            pid_notes[chosen_lb["parcelid"]].append(
                f"Face also contains unrolled/secondary map label(s): {', '.join(others)}"
            )
            print(f"   Multi-label face {j} ({faces[j].area*C.ACRES_PER_M2:.2f} ac): {uniq_pids} -> kept {chosen_lb['parcelid']}")
        pid = chosen_lb["parcelid"]
        pid_faces[pid].append(j)
        if pid not in pid_meta or (chosen_lb["is_inset"] and not pid_meta[pid]["is_inset"]):
            pid_meta[pid] = chosen_lb
        if chosen_lb.get("note") and chosen_lb["note"] not in pid_notes[pid]:
            pid_notes[pid].append(chosen_lb["note"])

    print(f"4. Merging multi-part faces sharing a parcelid ({len(pid_faces)} unique parcelids)...")
    # Track any split parcelids merged from >1 face
    features = []
    matched_accounts = set()
    matched_pids = set()
    merged_log = []

    for pid in sorted(pid_faces.keys()):
        fidxs = sorted(set(pid_faces[pid]))
        raw_geom = unary_union([faces[j] for j in fidxs])
        mp_utm = _ensure_multipolygon(raw_geom)
        if mp_utm is None:
            continue
        if len(fidxs) > 1:
            merged_log.append((pid, len(fidxs), round(mp_utm.area * C.ACRES_PER_M2, 2)))
        mp_geo = G.to_geo(mp_utm)
        if not mp_geo.is_valid:
            mp_geo = _ensure_multipolygon(mp_geo)
        if mp_geo is None:
            continue
        # Ensure MultiPolygon in GeoJSON
        if mp_geo.geom_type == "Polygon":
            mp_geo = MultiPolygon([mp_geo])
        calcacres = round(G.geodesic_area_acres(mp_geo), 4)
        n_holes = sum(len(p.interiors) for p in mp_geo.geoms)
        meta = pid_meta[pid]
        notes = list(pid_notes.get(pid, []))

        accts = accts_by_pid.get(pid, [])
        if accts:
            matched_pids.add(pid)
            # If multiple accounts share a normalized parcelid (001-30-1!), pick closest taxacres
            if len(accts) > 1:
                accts_sorted = sorted(
                    accts,
                    key=lambda a: abs((a["taxacres"] or calcacres) - calcacres),
                )
                primary = accts_sorted[0]
                secondary = accts_sorted[1:]
                notes.append(
                    f"Duplicate map-lot in 2026 commitment book; primary acct {primary['tax_account']} "
                    f"({primary['taxacres']} ac) matched by acreage vs secondary acct(s) "
                    f"{[s['tax_account'] for s in secondary]}"
                )
            else:
                primary = accts[0]
                secondary = []
            for a in accts:
                matched_accounts.add(a["tax_account"])
            taxacres = primary["taxacres"]
            area_ratio = round(calcacres / taxacres, 3) if (taxacres and taxacres > 0) else None
            match_status = "exact" if len(accts) == 1 else "exact_multi_account"
            sec_payload = [
                {
                    "tax_account": s["tax_account"],
                    "map_lot_raw": s["map_lot_raw"],
                    "owner": s["owner"],
                    "situs_addr": s["situs_addr"],
                    "taxacres": s["taxacres"],
                    "land_value": s["land_value"],
                    "building_value": s["building_value"],
                    "exempt_value": s["exempt_value"],
                    "total_value": s["total_value"],
                    "tax_amount": s["tax_amount"],
                    "sale_date": s["sale_date"],
                    "deed_ref": s["deed_ref"],
                }
                for s in secondary
            ] if secondary else None
        else:
            primary = {}
            sec_payload = None
            taxacres = None
            area_ratio = None
            match_status = "unmatched"

        props = {
            "id": len(features) + 1,
            "parcelid": pid,
            "map": f"{meta['map_num']:03d}",
            "lot": meta["lot"],
            "lot_raw": meta["lot_raw"],
            "is_partial": len(fidxs) > 1,
            "n_parts": len(mp_geo.geoms),
            "n_holes": n_holes,
            "calcacres": calcacres,
            "map_acres": None,
            "taxacres": taxacres,
            "area_ratio": area_ratio,
            "tax_roll_match": match_status,
            "tax_account": primary.get("tax_account"),
            "map_lot_raw": primary.get("map_lot_raw"),
            "taxyear": C.TAX_YEAR if primary else None,
            "owner": primary.get("owner"),
            "mailing_addr": primary.get("mailing_addr"),
            "owner_city": primary.get("owner_city"),
            "owner_state": primary.get("owner_state"),
            "owner_zip": primary.get("owner_zip"),
            "situs_addr": primary.get("situs_addr"),
            "land_value": primary.get("land_value"),
            "building_value": primary.get("building_value"),
            "exempt_value": primary.get("exempt_value"),
            "total_value": primary.get("total_value"),
            "tax_amount": primary.get("tax_amount"),
            "exemptions": primary.get("exemptions"),
            "deed_ref": primary.get("deed_ref"),
            "book": primary.get("book"),
            "page": primary.get("page"),
            "sale_date": primary.get("sale_date"),
            "secondary_accounts": sec_payload,
            "source_sheet": meta["sheet"],
            "source_url": C.sheet_url(meta["sheet"]),
            "tax_roll_url": C.TAX_ROLL_URL if primary else None,
            "note": "; ".join(notes) if notes else None,
        }
        features.append({"type": "Feature", "properties": props, "geometry": mapping(mp_geo)})

    print(f"   Merged {len(merged_log)} multi-face parcelids: {merged_log[:20]}")
    G.write_geojsonl(features, C.PARCELS_GEOJSONL)

    by_sheet: dict[str, list[dict]] = defaultdict(list)
    for ft in features:
        by_sheet[ft["properties"]["source_sheet"]].append(ft)
    for s, fs in sorted(by_sheet.items()):
        G.write_geojsonl(fs, os.path.join(C.OUTPUT_DIR, f"parcels_{s}.geojsonl"))

    # Copy boundary to output dir for convenience
    cou_geojson = open(C.COUSUB_GEO).read()
    with open(os.path.join(C.OUTPUT_DIR, "somerville_boundary.geojson"), "w") as f:
        f.write(cou_geojson)

    # Save unlinked tax accounts report
    unlinked = [a for a in tr_data["accounts"] if a["tax_account"] not in matched_accounts and a["parcelid"]]
    with open(os.path.join(C.OUTPUT_DIR, "unlinked_tax_accounts.json"), "w") as f:
        json.dump(
            {
                "matched_accounts": len(matched_accounts),
                "total_accounts_with_map_lot": tr_data["summary"]["accounts_with_map_lot"],
                "unlinked_count": len(unlinked),
                "unlinked_value": sum(a["total_value"] for a in unlinked),
                "accounts": unlinked,
            },
            f,
            indent=2,
        )

    tot_val = tr_data["summary"]["final_totals_parsed"]["total_value"]
    linked_val = sum(
        a["total_value"] for a in tr_data["accounts"] if a["tax_account"] in matched_accounts
    )
    print(f"\nDONE -> {C.PARCELS_GEOJSONL}")
    print(f"  Parcels: {len(features)} (unique parcelids={len({f['properties']['parcelid'] for f in features})})")
    print(f"  Linked accounts: {len(matched_accounts)}/{tr_data['summary']['accounts_with_map_lot']} ({len(matched_accounts)/tr_data['summary']['accounts_with_map_lot']*100:.1f}%)")
    print(f"  Linked value: ${linked_val:,} / ${tot_val:,} ({linked_val/tot_val*100:.1f}%)")
    print(f"  Unlinked value: ${tot_val - linked_val:,} ({len(unlinked)} accounts)")


if __name__ == "__main__":
    main()
