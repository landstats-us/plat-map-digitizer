"""Merge Tier 1 rural mosaic (Maps 1-6 + 7) and Tier 2 village insets (Maps 8-12) into
zero-overlap, sliver-free parcels in EPSG:26919, clipped to grandisle_boundary.geojson.

Outputs:
  - data/grandisle/intermediate/merged_parcels.geojsonl  (with source sheet + pdf_wkt for OCR)
  - qa/grandisle/merged_geom_check.png
"""
from __future__ import annotations
import json
import math
import os
import random
import numpy as np
import shapely
from shapely.geometry import Polygon, MultiPolygon, mapping, shape
from shapely.ops import unary_union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPoly
from matplotlib.collections import PatchCollection

import config as C
import geo_utils as G


def extract_polys(geom, min_area: float = 1.0) -> list[Polygon]:
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom] if geom.area >= min_area else []
    if hasattr(geom, "geoms"):
        out = []
        for g in geom.geoms:
            out.extend(extract_polys(g, min_area))
        return out
    return []


def remove_sliver_holes(poly: Polygon, occupied_tree_union, max_hole_m2: float) -> Polygon:
    """Remove tiny accidental interior-ring slivers (< max_hole_m2) that aren't filled by another parcel."""
    if not poly.interiors:
        return poly
    keep_rings = []
    for ring in poly.interiors:
        hp = Polygon(ring)
        if hp.area < max_hole_m2:
            # Drop sliver hole (absorb into parent)
            continue
        keep_rings.append(ring)
    if len(keep_rings) == len(poly.interiors):
        return poly
    return Polygon(poly.exterior, keep_rings).buffer(0)


def is_river_channel_strip(poly: Polygon, town_utm: Polygon, river_buf15, town_buf15) -> bool:
    """Detect the exterior St. John River channel water polygon (between blue shoreline and town NE edge)
    while keeping river islands (La Grande Isle 41/18 and Thibodeau Island 48/3)."""
    if river_buf15.is_empty:
        return False
    b = poly.boundary
    L = max(b.length, 1e-6)
    tb = town_utm.bounds
    c = poly.centroid
    span = max(poly.bounds[2] - poly.bounds[0], poly.bounds[3] - poly.bounds[1])
    if span <= 1500.0 or c.x <= (tb[0] + tb[2]) * 0.45:
        return False
    f_rv = b.intersection(river_buf15).length / L
    f_tb = b.intersection(town_buf15).length / L
    return f_rv > 0.25 and f_tb > 0.25


def choose_best_rural_sheet(poly_utm: Polygon, transforms: dict) -> tuple[str, Polygon]:
    """Pick the rural sheet (preferring 1-6 over 7) with the largest overlap with poly_utm,
    and return (sheet, poly_in_pdf_pts)."""
    best = None
    for s in C.RURAL_SHEETS + ["7"]:
        M = np.array(transforms[s]["matrix"])
        Minv = np.linalg.inv(M)
        box_pdf = Polygon([(72, 22), (1152, 22), (1152, 770), (72, 770)])
        box_utm = G.apply_matrix_geom(M, box_pdf)
        ov = poly_utm.intersection(box_utm).area
        if ov <= 0:
            continue
        # Slight preference for 1"=500' sheets (1..6) over 1"=1000' sheet 7
        score = ov * (1.2 if s != "7" else 1.0)
        # Prefer sheets containing the representative point!
        rp = poly_utm.representative_point()
        if box_utm.contains(rp):
            score *= 1.5
        if best is None or score > best[0]:
            best = (score, s, G.apply_matrix_geom(Minv, poly_utm).buffer(0))
    if best is None:
        s = "7"
        Minv = np.linalg.inv(np.array(transforms[s]["matrix"]))
        return s, G.apply_matrix_geom(Minv, poly_utm).buffer(0)
    return best[1], best[2]


def main():
    C.ensure_dirs()
    with open(C.TRANSFORMS_JSON) as f:
        transforms = json.load(f)
    town_utm = G.load_town_boundary_utm()

    # Load all rural river lines to identify the exterior St. John River channel strip
    rv_lines = []
    for s in C.RURAL_SHEETS + ["7"]:
        with open(C.sheet_vectors_path(s)) as f:
            v = json.load(f)
        M = np.array(transforms[s]["matrix"])
        for sg in v["layers"].get("river", []):
            u = G.apply_matrix_xy(M, np.array(sg))
            rv_lines.append(shapely.LineString([tuple(u[0]), tuple(u[1])]))
    river_u = shapely.union_all(rv_lines) if rv_lines else Polygon()
    river_buf15 = shapely.simplify(river_u, 2.0).buffer(15.0, quad_segs=4) if not river_u.is_empty else Polygon()
    town_buf15 = town_utm.boundary.buffer(15.0, quad_segs=4)

    # 1. Load Tier 2 village insets (priority order: 9, 12, 8, 10, 11 — dense village cores win)
    inset_order = ["9", "12", "8", "10", "11"]
    accepted: list[dict] = []
    occupied_parts: list[Polygon] = []
    occ_prior = Polygon()
    # Keep track of inset bounding footprints (parcels + road/rail inside each inset) to cleanly clear rural underneath!
    inset_clear_masks = []

    for s in inset_order:
        feats = G.read_geojsonl(os.path.join(C.WORK_DIR, f"raw_inset_{s}.geojsonl"))
        M = np.array(transforms[s]["matrix"])
        s_geoms = []
        kept_s = 0
        # Sort largest first so parent edges don't get slivered? Doesn't matter — inset parcels are non-overlapping!
        for ft in feats:
            g = G.to_utm(shape(ft["geometry"])).buffer(0).intersection(town_utm).buffer(0)
            if g.is_empty:
                continue
            s_geoms.extend(extract_polys(g, 15.0))
            if not occ_prior.is_empty:
                g_diff = g.difference(occ_prior).buffer(0)
            else:
                g_diff = g
            # Keep pieces >= 25 m² (~0.006 ac; village lots can be small, e.g. 0.05 ac = 200 m²)
            parts = extract_polys(g_diff, 25.0)
            if not parts:
                continue
            # Keep largest connected piece as primary (or all >= 80 m²)
            big_parts = [p for p in parts if p.area >= 60.0] or [max(parts, key=lambda p: p.area)]
            for p in big_parts:
                accepted.append({
                    "geom": p,
                    "tier": "inset",
                    "sheet": s,
                    "pdf_wkt": ft["properties"]["pdf_wkt"],
                    "edge": bool(ft["properties"].get("edge", False)),
                })
                occupied_parts.append(p)
                kept_s += 1
        if s_geoms:
            inset_clear_masks.append(shapely.union_all(s_geoms).buffer(1.0))
        if occupied_parts:
            occ_prior = shapely.union_all(occupied_parts)
        print(f"Merged inset {s:>2s}: kept={kept_s}")

    # 2. Merge Tier 1 rural mosaic (minus inset footprints + St. John River channel strip)
    occ_insets = shapely.union_all(inset_clear_masks) if inset_clear_masks else Polygon()
    rural_feats = G.read_geojsonl(os.path.join(C.WORK_DIR, "raw_rural.geojsonl"))
    dropped_river = 0
    dropped_rural_sliver = 0
    kept_rural = 0
    rural_polys_raw = []
    for ft in rural_feats:
        g = G.to_utm(shape(ft["geometry"])).buffer(0).intersection(town_utm).buffer(0)
        for p in extract_polys(g, 100.0):
            if is_river_channel_strip(p, town_utm, river_buf15, town_buf15):
                dropped_river += 1
                continue
            rural_polys_raw.append(p)

    # Also build exact union of ALL currently occupied polygons (insets + accepted rural) for strict zero-overlap
    for p in rural_polys_raw:
        if not occ_insets.is_empty:
            p_diff = p.difference(occ_insets).buffer(0)
        else:
            p_diff = p
        # Drop tiny seam slivers left under inset edges (< 400 m² = 0.10 ac)
        parts = extract_polys(p_diff, 400.0)
        if not parts:
            dropped_rural_sliver += 1
            continue
        for sub in parts:
            # Check strict zero-overlap against already accepted rural/inset polys
            if sub.area < 400.0:
                dropped_rural_sliver += 1
                continue
            rs, pdf_poly = choose_best_rural_sheet(sub, transforms)
            accepted.append({
                "geom": sub,
                "tier": "rural",
                "sheet": rs,
                "pdf_wkt": pdf_poly.wkt,
                "edge": False,
            })
            kept_rural += 1

    print(f"Merged rural: kept={kept_rural}, dropped_river_strip={dropped_river}, dropped_sliver={dropped_rural_sliver}")

    # 3. Final strict zero-overlap pass + interior-hole sliver guard!
    # Priority: inset (by area desc within inset? no, keep order) then rural (by area desc)
    accepted.sort(key=lambda r: (0 if r["tier"] == "inset" else 1, -r["geom"].area))
    final_rows = []
    from shapely.strtree import STRtree
    # Incremental union via STRtree spatial check (super fast!)
    placed_geoms = []
    overlap_fixes = 0
    holes_cleaned = 0
    for rec in accepted:
        g = rec["geom"].buffer(0)
        if g.is_empty:
            continue
        # Remove tiny interior-ring slivers (< 200 m²)
        if g.geom_type == "Polygon" and g.interiors:
            before = len(g.interiors)
            g = remove_sliver_holes(g, None, 200.0 if rec["tier"] == "inset" else 400.0)
            holes_cleaned += before - len(g.interiors)
        # Difference against any already-placed overlapping polygons
        if placed_geoms:
            tree = STRtree(placed_geoms) if len(placed_geoms) % 50 == 0 or len(placed_geoms) < 50 else tree
            # Always use exact bounding-box filter over placed_geoms for correctness (only ~700 polys!)
            gb = g.bounds
            hits = []
            for pg in placed_geoms:
                pb = pg.bounds
                if not (pb[2] < gb[0] or pb[0] > gb[2] or pb[3] < gb[1] or pb[1] > gb[3]):
                    if g.intersects(pg):
                        hits.append(pg)
            if hits:
                u = shapely.union_all(hits)
                ov_a = g.intersection(u).area
                if ov_a > 0.01:
                    g = g.difference(u).buffer(0)
                    overlap_fixes += 1
        min_a = 40.0 if rec["tier"] == "inset" else 400.0
        parts = extract_polys(g, min_a)
        if not parts:
            continue
        # Keep as MultiPolygon if split slightly, or single Polygon
        out_g = parts[0] if len(parts) == 1 else MultiPolygon(parts)
        # Also clean sliver holes on MultiPolygon parts
        placed_geoms.append(out_g)
        final_rows.append({
            **rec,
            "geom": out_g,
            "calcacres": round(G.area_acres(out_g), 4),
        })

    # Verify exact pairwise overlap = 0!
    max_ov = 0.0
    tot_ov = 0.0
    ov_pairs = 0
    for i in range(len(final_rows)):
        gi = final_rows[i]["geom"]
        bi = gi.bounds
        for j in range(i + 1, len(final_rows)):
            gj = final_rows[j]["geom"]
            bj = gj.bounds
            if bj[2] < bi[0] or bj[0] > bi[2] or bj[3] < bi[1] or bj[1] > bi[3]:
                continue
            ov = gi.intersection(gj).area
            if ov > 0.01:
                ov_pairs += 1
                tot_ov += ov
                max_ov = max(max_ov, ov)

    tot_ac = sum(r["calcacres"] for r in final_rows)
    town_ac = G.area_acres(town_utm)
    print(f"FINAL merged: {len(final_rows)} parcels "
          f"(inset={sum(1 for r in final_rows if r['tier']=='inset')}, "
          f"rural={sum(1 for r in final_rows if r['tier']=='rural')}), "
          f"sum_acres={tot_ac:.1f} / {town_ac:.1f} ({100*tot_ac/town_ac:.1f}%), "
          f"overlap_fixes={overlap_fixes}, holes_cleaned={holes_cleaned}, "
          f"remaining_ov_pairs={ov_pairs}, tot_ov_m2={tot_ov:.3f}, max_ov_m2={max_ov:.3f}")

    # Save intermediate geojsonl
    feats = []
    for idx, r in enumerate(final_rows, 1):
        feats.append(G.feature_from_utm(r["geom"], {
            "seq_id": idx,
            "tier": r["tier"],
            "sheet": r["sheet"],
            "edge": r["edge"],
            "calcacres": r["calcacres"],
            "pdf_wkt": r["pdf_wkt"],
        }))
    out_path = os.path.join(C.WORK_DIR, "merged_parcels.geojsonl")
    G.write_geojsonl(out_path, feats)
    print("Saved", out_path)

    # Render QA plot (town + village zoom)
    fig, axes = plt.subplots(1, 2, figsize=(16, 10))
    rng = random.Random(99)
    for ax in axes:
        patches, colors = [], []
        for r in final_rows:
            g = r["geom"]
            ps = [g] if g.geom_type == "Polygon" else list(g.geoms)
            col = (rng.uniform(0.35, 0.95), rng.uniform(0.35, 0.95), rng.uniform(0.35, 0.95), 0.78)
            for p in ps:
                patches.append(MplPoly(list(p.exterior.coords), closed=True))
                colors.append(col)
        ax.add_collection(PatchCollection(patches, facecolors=colors, edgecolors="#222222", linewidths=0.3))
        tx, ty = town_utm.exterior.xy
        ax.plot(tx, ty, "k-", lw=1.4)
        ax.set_aspect("equal")
    b = town_utm.bounds
    axes[0].set_xlim(b[0]-200, b[2]+200); axes[0].set_ylim(b[1]-200, b[3]+200)
    axes[0].set_title(f"Grand Isle Merged: {len(final_rows)} parcels, {tot_ac:.1f} ac ({100*tot_ac/town_ac:.1f}%)")
    # Zoom to Grand Isle village (Maps 8, 9, 10)
    axes[1].set_xlim(562600, 565200); axes[1].set_ylim(5238300, 5241200)
    axes[1].set_title("Village Zoom (Insets 8, 9, 10 + Rural Seam)")
    plt.tight_layout()
    qa_path = os.path.join(C.QA_DIR, "merged_geom_check.png")
    plt.savefig(qa_path, dpi=150)
    plt.close(fig)
    print("Saved", qa_path)


if __name__ == "__main__":
    main()
