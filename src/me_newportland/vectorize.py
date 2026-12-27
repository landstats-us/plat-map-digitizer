"""Vectorize all 24 New Portland, ME tax-map sheets into candidate parcel polygons.

Uses native upright 1-bit 3400x2200 sheets (map_XX_full.png):
  1. Threshold ink (< 128), mask outer neatline border.
  2. Seal faint dashed perimeter matchlines & tiny line breaks via thin oriented closing kernels.
  3. Extract white basins (cv2.findContours RETR_CCOMP), swallowing tiny interior text/wetland holes.
  4. Project into EPSG:26919 using sheet_georef.json and classify road ribbons & water channels.
  5. Save data/newportland/work/map_XX.raw_polys.json + QA overlay qa/newportland/vec/map_XX.png.
"""
from __future__ import annotations
import json
import math
import os
import sys
import cv2
import numpy as np
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
from geo_utils import to_utm

SIMPLIFY_EPS_PX = 1.0


def apply_affine(pts_px, aff):
    a, b, c, d, e0, n0 = aff
    return [(a * x + b * y + e0, c * x + d * y + n0) for x, y in pts_px]


def load_tiger_masks():
    road_lines = []
    for ft in json.load(open(C.ROADS_GEO))["features"]:
        g = to_utm(shape(ft["geometry"]))
        for ls in (g.geoms if hasattr(g, "geoms") else [g]):
            road_lines.append(ls)
    water_polys = []
    for ft in json.load(open(C.WATER_GEO))["features"]:
        g = to_utm(shape(ft["geometry"]))
        for poly in (g.geoms if hasattr(g, "geoms") else [g]):
            water_polys.append(poly)
    stream_lines = []
    for ft in json.load(open(C.STREAMS_GEO))["features"]:
        g = to_utm(shape(ft["geometry"]))
        for ls in (g.geoms if hasattr(g, "geoms") else [g]):
            stream_lines.append(ls)
    water_union = unary_union(water_polys) if water_polys else None
    road_tree = STRtree(road_lines) if road_lines else None
    stream_tree = STRtree(stream_lines) if stream_lines else None
    return road_lines, road_tree, water_union, stream_lines, stream_tree


def vectorize_sheet(map_id: str, georef: dict, meta: dict, tiger_masks=None) -> dict:
    info = georef[map_id]
    m_info = meta[map_id]
    neat = m_info["neatline_work"]
    aff = info["px_to_utm"]
    is_rural = C.MAP_KIND[map_id] == "rural"
    s_px_per_m = info["s_px_per_m"]

    im = cv2.imread(C.sheet_work_path(map_id), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(C.sheet_work_path(map_id))
    H, W = im.shape

    ink = (im < 128).astype(np.uint8)
    # Paint outer frame borders black so exterior leaks stay bounded
    pad = 8
    x0 = max(pad, neat["x0"] + pad)
    y0 = max(pad, neat["y0"] + pad)
    x1 = min(W - pad, neat["x1"] - pad)
    y1 = min(H - pad, neat["y1"] - pad)
    ink[:y0, :] = 1
    ink[y1:, :] = 1
    ink[:, :x0] = 1
    ink[:, x1:] = 1

    # Remove isolated digit/letter blobs (never thin 1-2 px line dashes or long walls)
    # BEFORE morphological closing so lot numbers never bridge to parcel walls or slice
    # dense subdivision lots in half. OCR still reads untouched map_XX_full.png!
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    n_i, cc_i, st_i, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    ink_lines = ink.copy()
    for i in range(1, n_i):
        bw = int(st_i[i, cv2.CC_STAT_WIDTH])
        bh = int(st_i[i, cv2.CC_STAT_HEIGHT])
        area_i = int(st_i[i, cv2.CC_STAT_AREA])
        # Keep all thin/elongated dashes (<= 3 px thick or aspect > 2.2) and long segments (> 26 px)
        if bw <= 3 or bh <= 3 or max(bw, bh) > 26:
            continue
        if max(bw, bh) / max(min(bw, bh), 1) > 2.2:
            continue
        # Remove digits/letters/periods/dimension glyphs
        if (min(bw, bh) >= 4 and area_i >= 14) or (max(bw, bh) <= 10 and area_i <= 25):
            ink_lines[cc_i == i] = 0

    ink_c = cv2.morphologyEx(ink_lines, cv2.MORPH_CLOSE, k3, iterations=1)
    ks = 13 if is_rural else 9
    for kern in (
        np.ones((1, ks), np.uint8),
        np.ones((ks, 1), np.uint8),
        np.eye(ks, dtype=np.uint8),
        np.fliplr(np.eye(ks, dtype=np.uint8)),
    ):
        ink_c |= cv2.morphologyEx(ink_lines, cv2.MORPH_CLOSE, kern)
    if is_rural:
        # Seal dashed matchlines & town borders cleanly now that digits are absent
        for kern in (np.ones((1, 25), np.uint8), np.ones((25, 1), np.uint8)):
            ink_c |= cv2.morphologyEx(ink_lines, cv2.MORPH_CLOSE, kern)

    white = (1 - ink_c).astype(np.uint8)
    # Rural 1.30 m/px -> 120 px^2 ≈ 202 m^2 ≈ 0.05 ac; Village 0.31 m/px -> 550 px^2 ≈ 53 m^2 ≈ 0.013 ac
    min_area_px = 120 if is_rural else 550
    max_hole_fill_px = 2500 if is_rural else 4500

    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(white)
    clean_white = np.zeros_like(white, dtype=np.uint8)
    for i in range(1, n_cc):
        if stats[i, cv2.CC_STAT_AREA] >= min_area_px:
            clean_white[cc == i] = 255

    dist = cv2.distanceTransform(clean_white, cv2.DIST_L2, 3)

    # Identify exterior background component(s).
    # Rural sheets fill corner-to-corner with real parcels (e.g. M8-2, M6-12/13/15), so only
    # mark huge exterior margins (> 32% of neatline frame) as background on rural sheets.
    bg_ids = set()
    fw, fh = x1 - x0, y1 - y0
    if not is_rural:
        sample_bg_pts = [
            (x0 + 40, y0 + 40),
            (x1 - 40, y0 + 40),
            (x1 - 40, y1 - 40),
            (x0 + 40, y1 - 40),
            (int(x0 + 0.5 * fw), y0 + 35),
            (int(x0 + 0.5 * fw), y1 - 35),
            (x0 + 35, int(y0 + 0.5 * fh)),
            (x1 - 35, int(y0 + 0.5 * fh)),
        ]
        for bx, by in sample_bg_pts:
            if 0 <= bx < W and 0 <= by < H and clean_white[by, bx] > 0:
                bg_ids.add(int(cc[by, bx]))
    for i in range(1, n_cc):
        if stats[i, cv2.CC_STAT_AREA] > (fw * fh) * (0.32 if is_rural else 0.35):
            bg_ids.add(i)

    contours, hier = cv2.findContours(clean_white, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    road_lines, road_tree, water_union, stream_lines, stream_tree = tiger_masks if tiger_masks else (None, None, None, None, None)

    polys = []
    if hier is not None:
        hier = hier[0]
        for idx, cnt in enumerate(contours):
            if hier[idx][3] != -1:
                continue
            area_px = float(cv2.contourArea(cnt))
            if area_px < min_area_px:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            mask_roi = np.zeros((bh, bw), dtype=np.uint8)
            cv2.drawContours(mask_roi, [cnt - np.array([[[x, y]]])], -1, 1, -1)
            ys_m, xs_m = np.where(mask_roi > 0)
            if len(ys_m) == 0:
                continue
            sy, sx = int(y + ys_m[len(ys_m) // 2]), int(x + xs_m[len(xs_m) // 2])
            if int(cc[sy, sx]) in bg_ids:
                continue
            if area_px > 0.35 * fw * fh:
                continue

            approx = cv2.approxPolyDP(cnt, SIMPLIFY_EPS_PX, True)
            if len(approx) < 3:
                continue
            ring = [[round(float(p[0][0]), 1), round(float(p[0][1]), 1)] for p in approx]
            ring.append(ring[0])
            holes = []
            ch = hier[idx][2]
            while ch != -1:
                if cv2.contourArea(contours[ch]) >= max_hole_fill_px:
                    h_app = cv2.approxPolyDP(contours[ch], SIMPLIFY_EPS_PX, True)
                    if len(h_app) >= 3:
                        hr = [[round(float(p[0][0]), 1), round(float(p[0][1]), 1)] for p in h_app]
                        hr.append(hr[0])
                        holes.append(hr)
                ch = hier[ch][0]

            poly_px = Polygon(ring, holes)
            if not poly_px.is_valid:
                poly_px = poly_px.buffer(0)
            if poly_px.is_empty:
                continue
            if isinstance(poly_px, MultiPolygon):
                poly_px = max(poly_px.geoms, key=lambda g: g.area)
            if poly_px.geom_type != "Polygon":
                continue

            ext_u = apply_affine(list(poly_px.exterior.coords), aff)
            holes_u = [apply_affine(list(h.coords), aff) for h in poly_px.interiors]
            poly_u = Polygon(ext_u, holes_u)
            if not poly_u.is_valid:
                poly_u = poly_u.buffer(0)
            if poly_u.is_empty:
                continue
            ac_utm = abs(poly_u.area) / 4046.8564224

            max_hw_px = float(dist[y:y + bh, x:x + bw][mask_roi > 0].max())
            max_hw_m = max_hw_px / s_px_per_m
            perim = max(1.0, cv2.arcLength(cnt, True))
            compact = 4.0 * math.pi * area_px / (perim * perim)

            water_frac = 0.0
            if water_union is not None and poly_u.area > 0 and water_union.intersects(poly_u):
                water_frac = poly_u.intersection(water_union).area / poly_u.area

            road_len_ratio = 0.0
            if road_tree is not None and poly_u.area > 0 and max_hw_m < 28.0:
                rlen = 0.0
                for ri in road_tree.query(poly_u):
                    rl = road_lines[ri]
                    if rl.intersects(poly_u):
                        rlen += rl.intersection(poly_u).length
                road_len_ratio = rlen / max(poly_u.length * 0.5, 1.0)

            stream_len_ratio = 0.0
            if stream_tree is not None and poly_u.area > 0 and max_hw_m < 42.0:
                slen = 0.0
                for si in stream_tree.query(poly_u):
                    sl = stream_lines[si]
                    if sl.intersects(poly_u):
                        slen += sl.intersection(poly_u).length
                stream_len_ratio = slen / max(poly_u.length * 0.5, 1.0)

            is_road = bool(
                (max_hw_m < 13.0 and compact < 0.08)
                or (max_hw_m < 20.0 and road_len_ratio > 0.35 and compact < 0.16)
            )
            is_water = bool(
                (water_frac > 0.65 and (compact < 0.25 or ac_utm > 5.0))
                or (max_hw_m < 35.0 and stream_len_ratio > 0.45 and compact < 0.12)
            )

            rp = poly_px.representative_point()
            polys.append({
                "id": len(polys),
                "map": map_id,
                "area_px": round(area_px, 1),
                "calc_acres_utm": round(ac_utm, 3),
                "max_hw_m": round(max_hw_m, 1),
                "compact": round(compact, 3),
                "water_frac": round(water_frac, 3),
                "road_ratio": round(road_len_ratio, 3),
                "stream_ratio": round(stream_len_ratio, 3),
                "is_road": is_road,
                "is_water": is_water,
                "drop": is_road or is_water,
                "rep_pt": [round(rp.x, 1), round(rp.y, 1)],
                "bbox": [int(x), int(y), int(x + bw), int(y + bh)],
                "rings": [[[round(px, 1), round(py, 1)] for px, py in poly_px.exterior.coords]]
                + [[[round(px, 1), round(py, 1)] for px, py in h.coords] for h in poly_px.interiors],
            })

    polys.sort(key=lambda p: -p["area_px"])
    for i, p in enumerate(polys):
        p["id"] = i

    out_json = os.path.join(C.WORK_DIR, f"map_{int(map_id):02d}.raw_polys.json")
    with open(out_json, "w") as f:
        json.dump({"map": map_id, "count": len(polys), "polys": polys}, f)

    vec_qa_dir = os.path.join(C.QA_DIR, "vec")
    os.makedirs(vec_qa_dir, exist_ok=True)
    sc = 0.45
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    pal = [(170, 225, 170), (225, 200, 165), (195, 185, 230), (165, 220, 230), (230, 220, 165), (220, 180, 220)]
    for p in polys:
        pts = (np.array(p["rings"][0]) * sc).astype(np.int32)
        if p["drop"]:
            col = (180, 180, 255) if p["is_road"] else (255, 220, 150)
        else:
            col = pal[p["id"] % len(pal)]
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(vis, [pts], True, (0, 100, 0) if not p["drop"] else (0, 0, 200), 1)
    vis = cv2.addWeighted(overlay, 0.42, vis, 0.58, 0)
    for p in polys:
        if p["area_px"] < 500:
            continue
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        txt = f"{p['id']}" + ("R" if p["is_road"] else ("W" if p["is_water"] else ""))
        cv2.putText(vis, txt, (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 160), 1)
    cv2.imwrite(os.path.join(vec_qa_dir, f"map_{int(map_id):02d}.png"), vis)

    kept = sum(1 for p in polys if not p["drop"])
    n_rd = sum(1 for p in polys if p["is_road"])
    n_wt = sum(1 for p in polys if p["is_water"])
    tot_ac = sum(p["calc_acres_utm"] for p in polys if not p["drop"])
    print(f"Map {int(map_id):2d}: total={len(polys):3d} kept={kept:3d} roads={n_rd:2d} water={n_wt:2d} area={tot_ac:7.1f} ac")
    return {"map": map_id, "total": len(polys), "kept": kept, "roads": n_rd, "water": n_wt, "acres": round(tot_ac, 1)}


def main():
    C.ensure_dirs()
    georef = json.load(open(C.GEOREF_JSON))
    meta = json.load(open(C.META_JSON))
    tiger = load_tiger_masks()
    targets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_MAPS
    stats = [vectorize_sheet(m, georef, meta, tiger) for m in targets]
    tot_k = sum(s["kept"] for s in stats)
    tot_a = sum(s["acres"] for s in stats)
    print(f"SUMMARY: {len(stats)} maps, kept={tot_k} candidate basins, sum_area={tot_a:.1f} ac")


if __name__ == "__main__":
    main()
