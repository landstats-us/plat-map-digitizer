"""Vectorize all 29 Van Buren, ME tax map sheets into candidate parcel polygons (EPSG:26919).

Each 7650x4950 grayscale sheet has crisp black CAD lines on white inside a detected neatline.
We:
  1. Mask outside the neatline to white so outer margins flood-fill cleanly.
  2. Lightly close ink (7x7 rural, 5x5 urban) to seal minor tick/text breaks without merging lots.
  3. Flood-fill background from (0, 0), extract connected components, filter noise & trapped frames.
  4. Extract pixel contours, transform to EPSG:26919 via transforms.json, carve enclosed island lots
     as holes inside enclosing parents, compensate morphological closing erosion, and simplify.
  5. Compute TIGER road-corridor score and town-boundary overlap fraction to flag road ROW strips
     and off-town polygons.
Outputs data/vanburen/intermediate/raw_polys/map_<S>.geojsonl and QA summary.
"""
from __future__ import annotations
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from shapely.geometry import Polygon, MultiPolygon, mapping
from shapely.ops import unary_union
import config as C
import geo_utils as G


def _vectorize_sheet(args):
    sheet, tf, road_union_wkt, bnd_wkt = args
    from shapely import wkt
    road_buf = wkt.loads(road_union_wkt)
    bnd = wkt.loads(bnd_wkt)
    is_rural = sheet in C.RURAL_SHEETS
    nl = tf["neatline"]
    im = cv2.imread(C.sheet_img_path(sheet), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape

    # Extract strictly inside neatline (inset 10px to drop the black neatline itself)
    pad_in = 10
    y0, y1 = nl["top"] + pad_in, nl["bot"] - pad_in
    x0, x1 = nl["left"] + pad_in, nl["right"] - pad_in
    ink = np.zeros((H, W), dtype=np.uint8)
    ink[y0:y1, x0:x1] = (im[y0:y1, x0:x1] < (220 if is_rural else 215)).astype(np.uint8)

    # Bridge collinear dashed match lines (long straight segments only, high ink density so we
    # never draw through open parcel interiors).
    # Rural match lines span 1000+ px with ~15-55px dashes/gaps; urban sheets mostly have solid lines
    # except occasional dashed sheet-edge match lines.
    if is_rural:
        lines = cv2.HoughLinesP(ink, 1, np.pi / 360, threshold=120, minLineLength=200, maxLineGap=65)
        if lines is not None:
            br = ink.copy()
            for x_a, y_a, x_b, y_b in lines[:, 0]:
                L = float(np.hypot(x_b - x_a, y_b - y_a))
                n_s = max(12, int(L / 4))
                xs = np.linspace(x_a, x_b, n_s).astype(np.int32)
                ys = np.linspace(y_a, y_b, n_s).astype(np.int32)
                if ink[ys, xs].mean() >= 0.44:
                    cv2.line(br, (int(x_a), int(y_a)), (int(x_b), int(y_b)), 1, 2)
            ink = br
    else:
        # Lighter collinear dash bridge for urban sheet-edge match lines only (e.g. M17/M18/M20/M25)
        lines = cv2.HoughLinesP(ink, 1, np.pi / 360, threshold=180, minLineLength=320, maxLineGap=45)
        if lines is not None:
            br = ink.copy()
            for x_a, y_a, x_b, y_b in lines[:, 0]:
                L = float(np.hypot(x_b - x_a, y_b - y_a))
                n_s = max(16, int(L / 4))
                xs = np.linspace(x_a, x_b, n_s).astype(np.int32)
                ys = np.linspace(y_a, y_b, n_s).astype(np.int32)
                if ink[ys, xs].mean() >= 0.62:
                    cv2.line(br, (int(x_a), int(y_a)), (int(x_b), int(y_b)), 1, 2)
            ink = br

    # Close tiny gaps (7x7 rural ~5.3m, 7x7 urban ~1.05m)
    ksz = 7
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k, iterations=1)
    # Force outer 2px white so floodFill visits entire outer margin
    closed[:2, :] = 0
    closed[-2:, :] = 0
    closed[:, :2] = 0
    closed[:, -2:] = 0

    white = (1 - closed).astype(np.uint8)
    ff = white.copy()
    mask = np.zeros((H + 2, W + 2), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 0)

    n_cc, cc, stats, centroids = cv2.connectedComponentsWithStats(ff, connectivity=4)
    mpp = tf["m_per_px"]
    min_area_px = 700 if is_rural else 4000  # ~0.10 ac rural, ~0.023 ac urban
    buf_comp = (ksz * 0.42) * mpp
    simp_m = 0.35 if is_rural else 0.10

    candidates = []
    for i in range(1, n_cc):
        area_px = int(stats[i, cv2.CC_STAT_AREA])
        if area_px < min_area_px:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        # Drop trapped outer sheet margin touching >=3 neatline borders
        edge_hits = int(x <= x0 + 60) + int(y <= y0 + 60) + int(x + w >= x1 - 60) + int(y + h >= y1 - 60)
        if area_px > 10_000_000 and edge_hits >= 3:
            continue
        if w > (x1 - x0) * 0.92 and h > (y1 - y0) * 0.90 and edge_hits >= 3:
            continue
        candidates.append((i, area_px, x, y, w, h, float(centroids[i, 0]), float(centroids[i, 1])))

    polys_meta = []
    for i, area_px, x, y, w, h, cx_px, cy_px in candidates:
        pad = 2
        px0, py0 = max(0, x - pad), max(0, y - pad)
        px1, py1 = min(W, x + w + pad), min(H, y + h + pad)
        sub = (cc[py0:py1, px0:px1] == i).astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        ext_cnt = max(cnts, key=cv2.contourArea)
        if len(ext_cnt) < 4:
            continue
        ext_cnt = cv2.approxPolyDP(ext_cnt, 0.8, True).reshape(-1, 2).astype(np.float64)
        ext_cnt[:, 0] += px0
        ext_cnt[:, 1] += py0
        if len(ext_cnt) < 3:
            continue
        utm_pts = G.px_pts_to_utm(ext_cnt, tf)
        pg = Polygon(utm_pts).buffer(0)
        if pg.is_empty:
            continue
        polys_meta.append({
            "cc_id": i,
            "area_px": area_px,
            "bbox_px": [x, y, x + w, y + h],
            "centroid_px": [round(cx_px, 1), round(cy_px, 1)],
            "geom": pg,
            "sub_mask_bbox": (px0, py0, px1, py1),
        })

    # Carve enclosed island polygons as holes in larger parents
    polys_meta.sort(key=lambda d: d["geom"].area, reverse=True)
    min_hole_m2 = 120.0 if is_rural else 35.0
    feats = []
    road_dropped = 0
    out_bnd_dropped = 0

    for idx, pm in enumerate(polys_meta):
        pg = pm["geom"]
        bx0, by0, bx1, by1 = pm["bbox_px"]
        holes = []
        for pm2 in polys_meta[idx + 1:]:
            b2 = pm2["bbox_px"]
            if b2[0] < bx0 or b2[1] < by0 or b2[2] > bx1 or b2[3] > by1:
                continue
            g2 = pm2["geom"]
            if g2.area < min_hole_m2:
                continue
            if pg.contains(g2.representative_point()):
                holes.append(g2)
        if holes:
            pg = pg.difference(unary_union(holes)).buffer(0)
        if buf_comp > 0:
            pg = pg.buffer(buf_comp, join_style=2)
        pg = pg.simplify(simp_m, preserve_topology=True).buffer(0)
        if pg.is_empty or pg.geom_type not in ("Polygon", "MultiPolygon"):
            continue

        area_m2 = pg.area
        area_ac = area_m2 / G.SQM_PER_ACRE
        if area_ac < (0.08 if is_rural else 0.02):
            continue
        perim_m = pg.length
        compact = (4.0 * math.pi * area_m2 / (perim_m * perim_m)) if perim_m > 0 else 0.0
        mean_w = (2.0 * area_m2 / perim_m) if perim_m > 0 else 0.0

        # Check town boundary overlap
        in_bnd_area = pg.intersection(bnd).area
        in_bnd_frac = in_bnd_area / area_m2 if area_m2 > 0 else 0.0
        if in_bnd_frac < 0.05:
            out_bnd_dropped += 1
            continue

        # Check road corridor overlap (TIGER road buffered by 16m — a road ROW lies almost entirely inside!)
        road_ov = pg.intersection(road_buf).area / area_m2 if area_m2 > 0 else 0.0
        is_road_corridor = (road_ov >= 0.78 and mean_w <= 22.0 and compact < 0.35)
        if is_road_corridor:
            road_dropped += 1
            continue

        # Also drop razor-thin double-line slivers (e.g. RR/easement strips < 6m wide, very low compactness)
        if mean_w < (4.5 if is_rural else 2.2) and compact < 0.12:
            road_dropped += 1
            continue

        # Compute representative interior point in pixel coords (great anchor for OCR crop!)
        rp = pg.representative_point()
        rp_px = G.utm_pts_to_px(np.array([[rp.x, rp.y]]), tf)[0]

        feats.append({
            "type": "Feature",
            "properties": {
                "sheet": sheet,
                "poly_idx": len(feats),
                "area_ac": round(area_ac, 3),
                "area_m2": round(area_m2, 1),
                "compactness": round(compact, 3),
                "mean_width_m": round(mean_w, 2),
                "road_ov": round(road_ov, 3),
                "in_bnd_frac": round(in_bnd_frac, 3),
                "bbox_px": pm["bbox_px"],
                "rep_px": [round(float(rp_px[0]), 1), round(float(rp_px[1]), 1)],
                "area_px": pm["area_px"],
                "n_holes": len(holes),
            },
            "geometry": mapping(pg),
        })

    out_path = C.sheet_raw_polys_path(sheet)
    G.write_geojsonl(out_path, feats)
    return sheet, len(feats), road_dropped, out_bnd_dropped, round(sum(f["properties"]["area_ac"] for f in feats), 1)


def main():
    C.ensure_dirs()
    t0 = time.time()
    tfs = G.load_transforms()
    bnd = G.load_boundary_utm()
    te = G.load_tiger_edges()
    # 16m road ROW buffer for corridor detection
    road_buf = unary_union([g.buffer(16.0) for _, _, g in te["roads"]])
    # Also add rail ROW buffer (12m) so railroad corridors drop cleanly
    if te["rail"]:
        road_buf = unary_union([road_buf] + [g.buffer(12.0) for _, _, g in te["rail"]])
    road_wkt = road_buf.wkt
    bnd_wkt = bnd.wkt

    tr = json.load(open(C.TAX_ROLL_JSON))
    tr_cnt = {}
    for r in tr["records"]:
        if r["map"]:
            tr_cnt[r["map"]] = tr_cnt.get(r["map"], 0) + 1

    sheets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_SHEETS
    tasks = [(s, tfs[s], road_wkt, bnd_wkt) for s in sheets]
    tot_p = 0
    with ProcessPoolExecutor(max_workers=min(8, len(tasks))) as ex:
        for s, n, rd, ob, ac in ex.map(_vectorize_sheet, tasks):
            tot_p += n
            print(f"M{s:>3s}: polys={n:3d} (tax_roll={tr_cnt.get(s, 0):3d})  road_drop={rd:2d}  out_bnd={ob:2d}  area={ac:7.1f} ac")
    print(f"Total candidate polygons: {tot_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
