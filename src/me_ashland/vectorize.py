"""Vectorize all 53 Ashland, ME tax map sheets into clean candidate parcel polygons.

Each 9000x7200 1-bit CCITT Sewall sheet has crisp black parcel lines on white paper.
We:
  1. Binarize ink (im < 128), mask sheet borders / legend / title block.
  2. Lightly close ink with an elliptical kernel (7x7 rural, 5x5 village) to seal
     tiny text/tick breaks while preserving narrow lots.
  3. Flood-fill sheet background from borders (and also drop any margin frame region
     touching >=3 sides of the outer image border, e.g. trapped margins inside neatlines).
  4. Extract connected components and trace contours (RETR_CCOMP / RETR_TREE) so real
     island parcels inside larger parcels remain separate and are carved as holes in
     their enclosing parcel, while interior text/dimensions/swamps are automatically ignored.
  5. Transform pixel rings to EPSG:26919 using transforms.json, compensate morphological
     closing erosion with a small positive buffer, simplify lightly, and compute pixel/acre
     metrics plus bbox_px for OCR label cropping.
  6. Save per-sheet GeoJSONL to data/ashland/intermediate/raw_polys/map_XX.geojsonl and
     render QA overlays on representative sheets.
"""
from __future__ import annotations
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from shapely.geometry import Polygon, MultiPolygon, mapping
from shapely.ops import unary_union
import config as C
import geo_utils as G

RAW_POLYS_DIR = os.path.join(C.WORK_DIR, "raw_polys")


def _extract_sheet(args):
    sheet, tf = args
    is_rural = sheet in C.RURAL_SHEETS
    im = cv2.imread(C.sheet_img_path(sheet), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    ink = (im < 128).astype(np.uint8)

    # Clear extreme outer border / scan frame (keep neatline just outside map area clean)
    ink[:25, :] = 0
    ink[H - 25:, :] = 0
    ink[:, :25] = 0
    ink[:, W - 25:] = 0
    # Clear legend bottom-left & title block bottom-right (below y ~ 0.935*H where map ends)
    ink[int(H * 0.935):, :int(W * 0.25)] = 0
    ink[int(H * 0.935):, int(W * 0.72):] = 0

    # Three-tier morphological closing:
    #   Tier 1 (ksz=7 rural / 5 village): razor-sharp solid-line parcel boundaries
    #   Tier 2 (ksz=27 rural / 19 village): seals small text-gap & short-dash borders
    #   Tier 3 (HV 81 rural / HV 51 village): seals long horizontal/vertical dashed match lines
    #     and survey lot lines on timberland & village-edge sheets (zero thickness inflation!)
    ksz1 = 7 if is_rural else 5
    ksz2 = 27 if is_rural else 19
    hv_len = 85 if is_rural else 55
    mpp = tf["m_per_px"]
    simp_m = 0.40 if is_rural else 0.12
    min_area_px = 4500 if is_rural else 8000

    def _extract_from_closed(closed: np.ndarray, tier: int, buf_comp: float, min_px: int):
        closed[0, :] = 0
        closed[-1, :] = 0
        closed[:, 0] = 0
        closed[:, -1] = 0
        ff = (1 - closed).astype(np.uint8)
        cv2.floodFill(ff, np.zeros((H + 2, W + 2), np.uint8), (0, 0), 0)
        n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(ff, connectivity=4)
        cands = []
        for i in range(1, n_cc):
            area_px = int(stats[i, cv2.CC_STAT_AREA])
            if area_px < min_px:
                continue
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            edge_hits = int(x <= 150) + int(y <= 150) + int(x + w >= W - 150) + int(y + h >= H - 150)
            if w > W * 0.92 and h > H * 0.90 and edge_hits >= 3:
                continue
            if area_px > 48_000_000 and edge_hits >= 3:
                continue
            cands.append((i, area_px, x, y, w, h))
        out_pm = []
        for i, area_px, x, y, w, h in cands:
            pad = 2
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
            sub = (cc[y0:y1, x0:x1] == i).astype(np.uint8)
            cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cnts:
                continue
            ext_cnt = max(cnts, key=cv2.contourArea)
            if len(ext_cnt) < 4:
                continue
            ext_cnt = cv2.approxPolyDP(ext_cnt, 0.8, True).reshape(-1, 2).astype(np.float64)
            ext_cnt[:, 0] += x0
            ext_cnt[:, 1] += y0
            if len(ext_cnt) < 3:
                continue
            pg = Polygon(G.px_pts_to_utm(ext_cnt, tf)).buffer(0)
            if pg.is_empty:
                continue
            out_pm.append({
                "area_px": area_px,
                "bbox_px": [x, y, x + w, y + h],
                "geom": pg,
                "buf_comp": buf_comp,
                "tier": tier,
            })
        return out_pm

    def _extract_tier(ksz: int, buf_scale: float, tier: int):
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
        closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k, iterations=1)
        return _extract_from_closed(closed, tier, (ksz * buf_scale) * mpp, min_area_px)

    pm1 = _extract_tier(ksz1, 0.42, 1)
    pm2 = _extract_tier(ksz2, 0.42, 2)
    # Tier 3: directional horizontal + vertical close (bridges long dashed match/lot lines cleanly!)
    cl_h = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, hv_len), np.uint8))
    cl_v = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((hv_len, 1), np.uint8))
    cl3 = cv2.bitwise_or(cl_h, cl_v)
    # Also lightly close 5x5 so diagonal/orthogonal corner ticks meet
    cl3 = cv2.morphologyEx(cl3, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    min_px_t3 = 120_000 if is_rural else 35_000  # >= ~5 ac rural, ~0.09 ac village (skip swamp dash fragments!)
    pm3 = _extract_from_closed(cl3, 3, 2.0 * mpp, min_px_t3)

    # Merge tiers strictly additively: Tier 1 > Tier 2 > Tier 3
    from shapely.strtree import STRtree
    polys_meta = list(pm1)

    def _merge_add(extra_list, min_uncov_frac: float, min_new_m2: float):
        if not polys_meta:
            polys_meta.extend(extra_list)
            return
        cur_geoms = [p["geom"] for p in polys_meta]
        tree = STRtree(cur_geoms)
        for p in extra_list:
            g = p["geom"]
            if g.area <= min_new_m2:
                continue
            hits = tree.query(g)
            ov_geoms = [cur_geoms[int(hi)] for hi in hits if cur_geoms[int(hi)].intersects(g)]
            if not ov_geoms:
                polys_meta.append(p)
                continue
            ov_u = unary_union(ov_geoms)
            inter_a = g.intersection(ov_u).area
            if (g.area - inter_a) / g.area >= min_uncov_frac and (g.area - inter_a) >= min_new_m2:
                g_cut = g.difference(ov_u).buffer(0)
                if not g_cut.is_empty:
                    # Keep only substantial pieces (avoid tiny slivers cut off by Tier 1/2)
                    parts = list(g_cut.geoms) if g_cut.geom_type == "MultiPolygon" else [g_cut]
                    parts = [pt for pt in parts if pt.area >= min_new_m2]
                    if parts:
                        p["geom"] = unary_union(parts).buffer(0)
                        polys_meta.append(p)

    _merge_add(pm2, 0.65, min_area_px * mpp * mpp)
    _merge_add(pm3, 0.55, (5.0 if is_rural else 0.10) * G.SQM_PER_ACRE)

    # Carve out smaller candidate polygons completely enclosed inside a larger one (real island lots!)
    # Sort descending by area so outer parents get holes carved cleanly.
    polys_meta.sort(key=lambda d: d["geom"].area, reverse=True)
    # Build bbox filter for O(n) fast check
    final_records = []
    for idx, pm in enumerate(polys_meta):
        pg = pm["geom"]
        bx0, by0, bx1, by1 = pm["bbox_px"]
        min_hole_area = 150.0 if is_rural else 40.0
        holes_to_cut = []
        for pm2 in polys_meta[idx + 1:]:
            b2 = pm2["bbox_px"]
            if b2[0] < bx0 or b2[1] < by0 or b2[2] > bx1 or b2[3] > by1:
                continue
            g2 = pm2["geom"]
            if g2.area < min_hole_area:
                continue
            if pg.contains(g2.representative_point()):
                holes_to_cut.append(g2)
        if holes_to_cut:
            pg = pg.difference(unary_union(holes_to_cut)).buffer(0)
        buf_comp = pm.get("buf_comp", 0.0)
        if buf_comp > 0:
            pg = pg.buffer(buf_comp, join_style=2)
        pg = pg.simplify(simp_m, preserve_topology=True).buffer(0)
        if pg.is_empty or pg.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        area_m2 = pg.area
        area_ac = area_m2 / G.SQM_PER_ACRE
        if area_ac < (0.12 if is_rural else 0.015):
            continue
        perim_m = pg.length
        compact = (4.0 * math.pi * area_m2 / (perim_m * perim_m)) if perim_m > 0 else 0.0
        mean_width_m = (2.0 * area_m2 / perim_m) if perim_m > 0 else 0.0
        rep = pg.representative_point()
        rx, ry = G.utm_to_px_similarity(rep.x, rep.y, tf)
        is_corridor_suspect = bool(mean_width_m < (14.0 if is_rural else 11.0) and compact < 0.08)
        final_records.append({
            "type": "Feature",
            "properties": {
                "sheet": sheet,
                "poly_idx": len(final_records) + 1,
                "tier": pm.get("tier", 1),
                "bbox_px": pm["bbox_px"],
                "rep_px": [round(rx, 1), round(ry, 1)],
                "area_px": pm["area_px"],
                "area_m2": round(area_m2, 1),
                "area_ac": round(area_ac, 3),
                "perim_m": round(perim_m, 1),
                "compactness": round(compact, 4),
                "mean_width_m": round(mean_width_m, 2),
                "corridor_suspect": is_corridor_suspect,
            },
            "geometry": mapping(pg),
        })

    # Re-number cleanly and write per-sheet geojsonl (UTM 26919 coordinates!)
    out_path = os.path.join(RAW_POLYS_DIR, f"map_{sheet}.geojsonl")
    G.write_geojsonl(out_path, final_records)
    return sheet, len(final_records), round(sum(r["properties"]["area_ac"] for r in final_records), 1), sum(1 for r in final_records if r["properties"]["corridor_suspect"])


def render_check(sheets: list[str], tfs: dict):
    os.makedirs(os.path.join(C.QA_DIR, "vectorize"), exist_ok=True)
    for s in sheets:
        im = cv2.imread(C.sheet_img_path(s), cv2.IMREAD_GRAYSCALE)
        tf = tfs[s]
        ds = 5
        vis = cv2.cvtColor(cv2.resize(im, (im.shape[1] // ds, im.shape[0] // ds), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        feats = G.read_geojsonl(os.path.join(RAW_POLYS_DIR, f"map_{s}.geojsonl"))
        rng = np.random.default_rng(int(s))
        for ft in feats:
            from shapely.geometry import shape
            g = shape(ft["geometry"])
            col = (0, 0, 220) if ft["properties"]["corridor_suspect"] else tuple(int(c) for c in rng.integers(60, 230, 3))
            polys = list(g.geoms) if g.geom_type == "MultiPolygon" else [g]
            for p in polys:
                coords = np.array(p.exterior.coords)
                ppx = (G.utm_pts_to_px(coords, tf) / ds).astype(np.int32)
                overlay = vis.copy()
                cv2.fillPoly(overlay, [ppx], col)
                cv2.addWeighted(overlay, 0.25, vis, 0.75, 0, vis)
                cv2.polylines(vis, [ppx], True, col, 1)
            rp = ft["properties"]["rep_px"]
            cv2.putText(vis, str(ft["properties"]["poly_idx"]), (int(rp[0] / ds) - 6, int(rp[1] / ds) + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
        cv2.imwrite(os.path.join(C.QA_DIR, "vectorize", f"vec_{s}.png"), vis)


def main():
    C.ensure_dirs()
    os.makedirs(RAW_POLYS_DIR, exist_ok=True)
    tfs = G.load_transforms()
    jobs = [(s, tfs[s]) for s in C.ALL_SHEETS]
    print(f"Vectorizing all {len(jobs)} Ashland tax map sheets...")
    tot_polys = 0
    tot_corr = 0
    tot_ac = 0.0
    with ProcessPoolExecutor(max_workers=8) as ex:
        for s, n, ac, nc in sorted(ex.map(_extract_sheet, jobs)):
            tot_polys += n
            tot_ac += ac
            tot_corr += nc
            print(f"  map_{s}: {n:3d} polys ({nc:2d} corridor_suspect), sum={ac:8.1f} ac")
    print(f"TOTAL raw polygons: {tot_polys} ({tot_corr} corridor_suspect), sum_ac={tot_ac:,.1f}")
    render_check(["01", "10", "23", "44", "45", "51"], tfs)
    print("Saved QA vectorize overlays in qa/ashland/vectorize/")


if __name__ == "__main__":
    main()
