"""Vectorize all 27 crisp 1-bit Sewall/CAI Mexico, ME tax-map sheets into UTM 19N polygons.

Extracts closed white parcel basins from rendered sheet PNGs, bridges small dashed
match-line breaks conservatively, removes digit/letter counter holes, tags candidate
road corridors and river basins using TIGER centerlines + compactness, and writes
per-sheet GeoJSONLs (in pixel AND UTM coords) plus QA overlay PNGs.
"""
from __future__ import annotations
import json
import math
import os
import sys
import cv2
import numpy as np
from shapely.geometry import Polygon, MultiPolygon, shape, mapping
from shapely.ops import unary_union
import shapely
import config as C
import geo_utils as G


def px_to_utm_ring(ring_px, M):
    return [
        (M[0][0] * x + M[0][1] * y + M[0][2],
         M[1][0] * x + M[1][1] * y + M[1][2])
        for x, y in ring_px
    ]


def bridge_dashed_gaps(ink: np.ndarray, scale_ft: int) -> np.ndarray:
    """Bridge small scan breaks and short dashed match-line gaps without thickening walls.

    Uses a light 3x3 morphological close followed by 4 cardinal/diagonal line closes
    (plus 2 intermediate angles on rural sheets) to seal dashed match lines cleanly.
    """
    wall = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    klen = 11 if scale_ft == 500 else 13
    closed = wall.copy()
    half = klen // 2
    angles = (0, 30, 60, 90, 120, 150) if scale_ft == 500 else (0, 45, 90, 135)
    for ang in angles:
        kern = np.zeros((klen, klen), dtype=np.uint8)
        rad = math.radians(ang)
        dx = math.cos(rad) * half
        dy = math.sin(rad) * half
        cv2.line(kern,
                 (int(round(half - dx)), int(round(half - dy))),
                 (int(round(half + dx)), int(round(half + dy))), 1, 1)
        closed |= cv2.morphologyEx(wall, cv2.MORPH_CLOSE, kern)

    # On rural 1"=500' sheets, match lines & town boundaries have 20-70 px collinear dashes.
    # HoughLinesP bridges strictly collinear straight segments without fusing nearby lots!
    if scale_ft == 500:
        lines = cv2.HoughLinesP(closed, rho=1.0, theta=math.pi / 720.0,
                                threshold=160, minLineLength=280, maxLineGap=75)
        if lines is not None:
            for ln in lines[:, 0, :]:
                x1, y1, x2, y2 = [int(v) for v in ln]
                cv2.line(closed, (x1, y1), (x2, y2), 1, 2)
    return closed


# Minimal pixel-space line closures for parcels clipped strictly by the outer sheet frame
# or a dashed interior lot line (verified on qa/mexico/preview/grid_s{11,13,24}.png).
MANUAL_CLOSURES: dict[str, list[tuple[int, int, int, int]]] = {
    "4": [
        (1980, 3260, 2500, 3210), # 4-1/2/3/11 south across Mitchell Brook / CAI box
        (2460, 3210, 2750, 3040), # 4-11 south to Webb River
    ],
    "5": [
        (2430, 3250, 2610, 3250), # 5-46 & P/O 3-1 north of CAI box
        (2520, 3250, 2720, 3090), # 5-46 east-south seam
    ],
    "7": [
        (2150, 3320, 2400, 3320), # 7-19 south corner
        (4110, 2000, 4110, 3000), # P/O 5-33 east matchline
    ],
    "11": [
        (2200, 320, 3260, 120),   # 11-3 north along Farrington Mt. Rd
    ],
    "13": [
        (2480, 4500, 3875, 4500), # 13-1 Walmart south edge to Route 2
        (3500, 120, 4050, 120),   # 13-11 north edge
        (3075, 2580, 3490, 2320), # 13-4 / 13-5 dashed split (Dead River Petroleum)
    ],
    "24": [
        (3140, 4440, 3925, 4440), # 24-26 Lovejoy Trailer Park south edge
        (2490, 4600, 3080, 4600), # 24-1 south edge
        (2640, 130, 3020, 130),   # 24-6 north edge
    ],
}


def extract_sheet_polygons(sheet: str, tf: dict, roads_union, hydro_union, dbg: bool = False):
    scale_ft = tf["scale_ft_per_in"]
    m_per_px = tf["m_per_px"]
    M = tf["M_px_to_utm"]
    im = cv2.imread(os.path.join(C.RENDERS_DIR, f"s{int(sheet):02d}.png"), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape

    # Keep the printed outer neatline border INTACT so border-touching parcels
    # (e.g. s13 Walmart 13-1, s11 11-3, s24 Lovejoy 24-26, s21 21-38/1C, s12 12-1)
    # close cleanly against the sheet frame! Only mask the interior of the Legend /
    # CAI logo / Title text boxes and flood-fill background from the outer 3 px strip.
    mask = np.ones((H, W), dtype=np.uint8)
    # Keep outer border line (usually 5-25 px from edge); only zero out 0..3 px so flood flows outside
    b = 3
    mask[:b, :] = 0
    mask[-b:, :] = 0
    mask[:, :b] = 0
    mask[:, -b:] = 0
    # Zero out Legend (bottom-left), CAI logo (bottom-center), Title text (bottom-right)
    # ONLY well inside the bottom edge (leave the bottom border line untouched!).
    mask[int(H * 0.93):int(H * 0.985), int(W * 0.01):int(W * 0.255)] = 0
    mask[int(H * 0.935):int(H * 0.985), int(W * 0.45):int(W * 0.62)] = 0
    mask[int(H * 0.925):int(H * 0.985), int(W * 0.745):int(W * 0.985)] = 0

    ink = ((im < 185) & (mask > 0)).astype(np.uint8)
    # Ensure the outer frame itself stays open to row/col 0 if needed, wait:
    # Actually we WANT background to stop at the printed black neatline border, AND
    # still exclude the giant white margin between the neatline and the parcels!
    # We'll handle that cleanly by checking `area_ac` + `touches_neatline` below!
    wall = bridge_dashed_gaps(ink, scale_ft)
    for x1, y1, x2, y2 in MANUAL_CLOSURES.get(sheet, []):
        cv2.line(wall, (x1, y1), (x2, y2), 1, 3)

    # Force outer 2 px strip = 0 so outside background forms a single connected component
    wall[:2, :] = 0
    wall[-2:, :] = 0
    wall[:, :2] = 0
    wall[:, -2:] = 0

    # Find connected white basins
    white = (1 - wall).astype(np.uint8)
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=4)

    # Identify outer background component (touches outer border pixels!) AND the
    # giant white outer-margin basin surrounding the map (usually the single largest basin, > 15% of page!).
    edge_lbls = (
        set(np.unique(lbls[0, :]))
        | set(np.unique(lbls[-1, :]))
        | set(np.unique(lbls[:, 0]))
        | set(np.unique(lbls[:, -1]))
    )
    total_px = H * W
    # Any single white basin touching the outer corners OR > 22% of the entire page is margin!
    margin_pts = [(int(H * 0.03), int(W * 0.03)), (int(H * 0.03), int(W * 0.97))]
    for my, mx in margin_pts:
        edge_lbls.add(int(lbls[my, mx]))
    for l_i in range(1, n_lbl):
        if stats[l_i, cv2.CC_STAT_AREA] > 0.22 * total_px:
            edge_lbls.add(l_i)

    # Minimum parcel area in m^2 and pixels
    min_area_m2 = 80.0 if scale_ft == 500 else 30.0  # ~0.02 ac rural, ~320 sq ft urban
    min_area_px = max(80, int(min_area_m2 / (m_per_px ** 2)))
    max_hole_px = int(1500 if scale_ft == 500 else 4000)

    # Dilate walls slightly? No — findContours on binary mask of each valid basin (fast using bbox slice!)
    simplify_px = 1.2 if scale_ft == 500 else 1.5
    raw_feats = []
    for lbl in range(1, n_lbl):
        if lbl in edge_lbls:
            continue
        x, y, bw, bh, area = stats[lbl]
        if area < min_area_px:
            continue
        # Reject absurdly thin slivers spanning huge box (likely road shoulder/river strip artifact)
        if min(bw, bh) < 5:
            continue
        sub = (lbls[y:y + bh, x:x + bw] == lbl).astype(np.uint8)
        # Pad 1 px so contour closes cleanly on bbox edges
        sub_p = np.pad(sub, 1, mode="constant", constant_values=0)
        contours, hier = cv2.findContours(sub_p, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hier is None:
            continue
        hier = hier[0]
        # Build polygons from outer contours (parent == -1) and keep only LARGE holes (>= max_hole_px)
        # (Small holes are lot-number digits `0/6/8/9/A/B/D` or dimensions floating inside!)
        for ci, hinfo in enumerate(hier):
            if hinfo[3] != -1:
                continue
            ext = contours[ci][:, 0, :].astype(np.float64) + np.array([x - 1, y - 1])
            if len(ext) < 4:
                continue
            holes = []
            ch = hinfo[2]
            while ch != -1:
                hc = contours[ch][:, 0, :].astype(np.float64) + np.array([x - 1, y - 1])
                if len(hc) >= 4 and cv2.contourArea(contours[ch]) >= max_hole_px:
                    holes.append(hc)
                ch = hier[ch][0]
            p_px = Polygon(ext, holes)
            if not p_px.is_valid:
                p_px = p_px.buffer(0)
            p_px = p_px.simplify(simplify_px, preserve_topology=True)
            if p_px.is_empty or p_px.area < min_area_px:
                continue
            # Also ignore degenerate single-char enclosed ink? No, min_area_m2 already filters!
            # Check outer contour compactness & bbox
            for poly in (p_px.geoms if isinstance(p_px, MultiPolygon) else [p_px]):
                if poly.area < min_area_px:
                    continue
                # Expand tiny 1.5 px outward? Wait: wall lines are ~3-5 px wide, so white basins
                # shrink by ~1.5-2.0 px on each side! We expand by ~1.8 px in clip_merge (Voronoi/buffer)
                # so adjacent parcels share exact zero-gap boundaries!
                # First compute px geometry, centroid, and UTM geometry
                utm_ext = px_to_utm_ring(poly.exterior.coords, M)
                utm_holes = [px_to_utm_ring(r.coords, M) for r in poly.interiors]
                p_utm = Polygon(utm_ext, utm_holes)
                if not p_utm.is_valid:
                    p_utm = p_utm.buffer(0)
                if p_utm.is_empty or p_utm.area < min_area_m2:
                    continue
                if isinstance(p_utm, MultiPolygon):
                    p_utm = max(p_utm.geoms, key=lambda g: g.area)

                perim = poly.length
                compact = (4.0 * math.pi * poly.area) / max(perim * perim, 1e-6)
                # Candidate road/river check (heuristic tag, never blindly delete before inspection!)
                area_m2 = p_utm.area
                road_ov = roads_union.intersection(p_utm).length if roads_union is not None else 0.0
                hydro_ov = hydro_union.intersection(p_utm).length if hydro_union is not None else 0.0
                # True road corridors: very elongated (compact < 0.08) and TIGER road runs inside length
                is_road_cand = (compact < 0.09 and road_ov > 0.35 * math.sqrt(area_m2))
                # Wide river corridor: elongated + hydro centerline runs inside
                is_water_cand = (compact < 0.14 and hydro_ov > 0.50 * math.sqrt(area_m2) and area_m2 > 2000)

                bx0, by0, bx1, by1 = poly.bounds
                raw_feats.append({
                    "type": "Feature",
                    "properties": {
                        "sheet": sheet,
                        "fid": len(raw_feats),
                        "area_px": round(float(poly.area), 1),
                        "area_m2": round(float(area_m2), 1),
                        "area_ac": round(float(area_m2 / 4046.8564224), 3),
                        "compact": round(float(compact), 4),
                        "px_bbox": [round(float(bx0), 1), round(float(by0), 1), round(float(bx1), 1), round(float(by1), 1)],
                        "road_len_m": round(float(road_ov), 1),
                        "hydro_len_m": round(float(hydro_ov), 1),
                        "is_road_cand": bool(is_road_cand),
                        "is_water_cand": bool(is_water_cand),
                    },
                    "geometry": mapping(p_utm),
                    "_poly_px": poly,
                })

    # Write clean GeoJSONL (without _poly_px) + px-coord sidecar for OCR crops
    out_path = os.path.join(C.VECTORS_DIR, f"s{int(sheet):02d}_raw.geojsonl")
    px_path = os.path.join(C.VECTORS_DIR, f"s{int(sheet):02d}_px.json")
    clean_feats = [{k: v for k, v in ft.items() if k != "_poly_px"} for ft in raw_feats]
    G.write_geojsonl(clean_feats, out_path, ndigits=2)
    px_records = []
    for ft in raw_feats:
        p = ft["_poly_px"]
        px_records.append({
            "fid": ft["properties"]["fid"],
            "ext": [[round(float(cx), 1), round(float(cy), 1)] for cx, cy in p.exterior.coords],
            "holes": [[[round(float(cx), 1), round(float(cy), 1)] for cx, cy in r.coords] for r in p.interiors],
            "bbox": ft["properties"]["px_bbox"],
            "area_ac": ft["properties"]["area_ac"],
            "is_road_cand": ft["properties"]["is_road_cand"],
            "is_water_cand": ft["properties"]["is_water_cand"],
        })
    with open(px_path, "w") as f:
        json.dump(px_records, f)

    if dbg:
        os.makedirs(os.path.join(C.QA_DIR, "vec"), exist_ok=True)
        vis = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        overlay = vis.copy()
        for ft in raw_feats:
            pr = ft["properties"]
            col = (255, 180, 120) if pr["is_road_cand"] else ((255, 220, 80) if pr["is_water_cand"] else (120, 220, 120))
            pts = np.rint(np.array(ft["_poly_px"].exterior.coords)).astype(np.int32)
            cv2.fillPoly(overlay, [pts], col)
            cv2.polylines(vis, [pts], True, (0, 100, 0), 2)
        blended = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
        small = cv2.resize(blended, (1400, int(1400 * H / W)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(C.QA_DIR, "vec", f"s{int(sheet):02d}_vec.png"), small)

    n_road = sum(1 for f in raw_feats if f["properties"]["is_road_cand"])
    n_wat = sum(1 for f in raw_feats if f["properties"]["is_water_cand"])
    tot_ac = sum(f["properties"]["area_ac"] for f in raw_feats if not f["properties"]["is_road_cand"] and not f["properties"]["is_water_cand"])
    print(f"s{int(sheet):02d}: {len(raw_feats):3d} faces (road_cand={n_road}, water_cand={n_wat}, parcel_ac={tot_ac:7.1f})")
    return len(raw_feats)


def _worker(args):
    s, tf, edges_path, dbg = args
    edges = G.load_geojson_geoms_utm(edges_path)
    roads_union = unary_union([g for p, g in edges if p.get("roadflg") == "Y"])
    hydro_union = unary_union([g for p, g in edges if p.get("hydroflg") == "Y"])
    return extract_sheet_polygons(s, tf, roads_union, hydro_union, dbg=dbg)


def main():
    from concurrent.futures import ProcessPoolExecutor
    C.ensure_dirs()
    dbg = "--dbg" in sys.argv
    sheets = [a for a in sys.argv[1:] if not a.startswith("-")] or C.ALL_SHEETS
    georef = json.load(open(C.GEOREF_JSON))
    edges_path = os.path.join(C.REF_DIR, "mexico_edges.geojson")
    jobs = [(s, georef[s], edges_path, dbg) for s in sheets]
    with ProcessPoolExecutor(max_workers=min(8, len(jobs))) as ex:
        list(ex.map(_worker, jobs))


if __name__ == "__main__":
    main()
