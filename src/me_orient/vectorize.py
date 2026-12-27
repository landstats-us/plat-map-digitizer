"""Vectorize all Orient, ME rural sheets (02-07 + 06_inset) and lake insets (08-19)
into crisp, zero-overlap candidate parcel polygons in EPSG:26919.
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from shapely.geometry import Polygon, MultiPolygon, mapping, shape
from shapely.ops import unary_union
from shapely.validation import make_valid
import config as C
import geo_utils as G
import chamfer_refiner as CR


# Frame-specific polygonization tuning:
# exclude: boxes to white-out (margins, title, legend, north arrow, inset cutouts)
# keep_box: optional bounding box to keep exclusively (for 06_inset)
# close_k: morphological close kernel size to bridge tiny drafting/dimension breaks
# min_px: minimum connected component pixel area for a candidate parcel
FRAME_CFG = {
    "02": {"map": "02", "kind": "rural", "close_k": 9, "min_px": 400, "speck_px": 10,
           "exclude": [(0, 0, 560, 2200), (2350, 1950, 3248, 2200), (550, 1980, 1200, 2200), (580, 180, 820, 700)]},
    "03": {"map": "03", "kind": "rural", "close_k": 11, "min_px": 350, "speck_px": 10,
           "exclude": [(0, 0, 560, 2200), (2350, 1980, 3247, 2200), (550, 1980, 1200, 2200), (580, 120, 760, 700)]},
    "04": {"map": "04", "kind": "rural", "close_k": 11, "min_px": 350, "speck_px": 10,
           "exclude": [(0, 0, 560, 2200), (2350, 1980, 3246, 2200), (550, 1980, 1200, 2200), (620, 100, 780, 650)]},
    "05": {"map": "05", "kind": "rural", "close_k": 9, "min_px": 300, "speck_px": 10,
           "exclude": [(0, 0, 550, 2200), (2350, 1980, 3250, 2200), (540, 1980, 1200, 2200), (560, 1280, 700, 1850)]},
    "06": {"map": "06", "kind": "rural", "close_k": 9, "min_px": 300, "speck_px": 10,
           "exclude": [(0, 0, 560, 2200), (2470, 1020, 3261, 2200), (550, 1980, 1200, 2200), (620, 120, 760, 680)]},
    "06_inset": {"map": "06", "kind": "rural", "close_k": 5, "dir_len": 0, "min_px": 250, "speck_px": 10,
                 "keep_box": (2495, 1045, 3195, 2005)},
    "07": {"map": "07", "kind": "rural", "close_k": 9, "min_px": 250, "speck_px": 10,
           "exclude": [(0, 0, 560, 2200), (2350, 1980, 3254, 2200), (550, 1980, 1200, 2200), (770, 120, 920, 650)]},
    "08": {"map": "08", "kind": "lake", "close_k": 11, "min_px": 900, "speck_px": 10,
           "exclude": [(0, 0, 560, 2200), (2350, 1980, 3259, 2200), (550, 1980, 1200, 2200), (660, 150, 810, 660)]},
    "09": {"map": "09", "kind": "lake", "close_k": 11, "min_px": 900, "speck_px": 10,
           "exclude": [(0, 0, 560, 2200), (2350, 1980, 3255, 2200), (550, 1980, 1200, 2200), (660, 150, 810, 660)]},
    "10": {"map": "10", "kind": "lake", "close_k": 15, "min_px": 900, "speck_px": 10,
           "exclude": [(0, 0, 560, 2200), (2350, 1980, 3262, 2200), (550, 1980, 1200, 2200), (720, 150, 1200, 350)]},
    "11": {"map": "11", "kind": "lake", "close_k": 15, "min_px": 900, "speck_px": 10,
           "exclude": [(0, 0, 560, 2200), (2350, 1980, 3256, 2200), (550, 1980, 1200, 2200), (680, 200, 1140, 520)]},
    "12": {"map": "12", "kind": "lake", "close_k": 13, "min_px": 900, "speck_px": 10,
           "exclude": [(0, 0, 560, 2200), (2350, 1980, 3263, 2200), (550, 1980, 1200, 2200), (580, 120, 1080, 280)]},
    "13": {"map": "13", "kind": "lake", "close_k": 11, "min_px": 800, "speck_px": 10,
           "exclude": [(0, 0, 560, 2200), (2350, 1980, 3256, 2200), (550, 1980, 1200, 2200), (700, 180, 1100, 520)]},
    "14": {"map": "14", "kind": "lake", "close_k": 11, "min_px": 800, "speck_px": 10,
           "exclude": [(0, 0, 560, 2200), (2350, 1980, 3261, 2200), (550, 1980, 1200, 2200), (640, 120, 790, 650)]},
    "15": {"map": "15", "kind": "lake", "close_k": 11, "min_px": 800, "speck_px": 10,
           "exclude": [(0, 0, 560, 2200), (2350, 1980, 3255, 2200), (550, 1980, 1200, 2200), (620, 220, 1020, 520)]},
    "16": {"map": "16", "kind": "lake", "close_k": 11, "min_px": 800, "speck_px": 10,
           "exclude": [(0, 0, 560, 2200), (2350, 1980, 3259, 2200), (550, 1980, 1200, 2200), (600, 520, 950, 900)]},
    "17": {"map": "17", "kind": "lake", "close_k": 11, "min_px": 900, "speck_px": 10,
           "exclude": [(0, 0, 560, 2200), (2350, 1980, 3258, 2200), (550, 1980, 1200, 2200), (540, 80, 760, 480)]},
    "18": {"map": "18", "kind": "lake", "close_k": 13, "min_px": 800, "speck_px": 10,
           "exclude": [(0, 0, 560, 2200), (2350, 1980, 3265, 2200), (550, 1980, 1200, 2200), (620, 150, 770, 680)]},
    "19": {"map": "19", "kind": "lake", "close_k": 11, "min_px": 800, "speck_px": 10,
           "exclude": [(0, 0, 560, 2200), (2350, 1980, 3261, 2200), (550, 1980, 1200, 2200), (960, 120, 1120, 680)]},
}


def directional_close(ink: np.ndarray, length: int = 25, n_angles: int = 18) -> np.ndarray:
    """Close collinear gaps up to length-1 px along n_angles orientations without fattening walls."""
    out = ink.copy()
    half = length // 2
    for i in range(n_angles):
        ang = i * (180.0 / n_angles)
        rad = np.deg2rad(ang)
        k = np.zeros((length, length), dtype=np.uint8)
        x1 = int(round(half - half * np.cos(rad)))
        y1 = int(round(half - half * np.sin(rad)))
        x2 = int(round(half + half * np.cos(rad)))
        y2 = int(round(half + half * np.sin(rad)))
        cv2.line(k, (x1, y1), (x2, y2), 1, 1)
        out = np.maximum(out, cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k))
    return out


# Extra pixel bridge lines [(x1, y1, x2, y2), ...] on wall mask to close faint/text-gapped borders.
# Coordinates are in native rotated sheet pixel space (verified on grid_XX.png / vec_XX.png).
EXTRA_BRIDGES = {
    "02": [
        # Close lot 10 & lot 12 & lot 14 & lot 11 faint borders along No. 9 Rd and back line
        (2140, 320, 2410, 260), (2410, 260, 2500, 620), (2210, 690, 2520, 610),
        (1780, 860, 2480, 670), (2350, 1150, 1040, 1900), (1490, 1640, 2350, 1150),
    ],
    "04": [
        # Close lot 8 east of Route 1? Wait lot 8 is open right side near Longley Lk; leave it to Map 01/04
    ],
    "05": [
        # Close lot 18/20/21/23/26 faint borders & lot 3 east side
        (2060, 240, 2380, 240), (2380, 240, 2560, 560), (1950, 175, 2720, 175),
        (2810, 1000, 2860, 1270), (2630, 1290, 2860, 1270),
        (1000, 830, 1180, 1210), (770, 990, 1050, 1090),
    ],
    "06": [
        # Close lot 17 (top left), lot 7 (west), lot 16 (center-right), lot 12, lot 2/2A/2B
        (1290, 145, 1620, 145), (1290, 145, 1290, 440), (1290, 440, 1570, 440),
        (600, 790, 990, 780), (990, 780, 990, 1720),
        (1290, 440, 1290, 780), (1570, 440, 1570, 780),
        (1820, 750, 2370, 740), (2370, 740, 2370, 1750), (2210, 1980, 2370, 1750),
        (800, 1740, 960, 2110), (960, 2110, 1090, 2060),
    ],
    "06_inset": [
        # Crop 06_inset left edge of 21 & right edge along Boundary Rd (offset from x=2480, y=1030)
        (2525, 1690, 2675, 1965), (2710, 1890, 2735, 1935), (2760, 1860, 2810, 1895),
        (3080, 1665, 3145, 1660),
    ],
    "08": [
        # Close lot 1 bottom/left, lot 23 right edge, lot 8 bottom shore
        (790, 1795, 1430, 1790), (1430, 1790, 1570, 1620),
        (2850, 1650, 2970, 1670), (2970, 1670, 2970, 1400),
    ],
    "09": [
        # Close lot 2 & lot 23 shoreline/road gaps
        (870, 1410, 880, 1580), (2550, 1340, 2550, 1600), (2420, 1640, 2750, 1640),
    ],
    "10": [
        # Close lots 1-6 along shore & back line, plus lots 16, 17, 18, 20
        (760, 2080, 1390, 1490), (740, 1890, 1320, 1330),
        (1320, 1330, 1430, 1450), (2200, 620, 2290, 910), (2290, 910, 2610, 1050),
        (2460, 1210, 2660, 1180), (2660, 1180, 2860, 720),
        (2850, 560, 3140, 480), (2940, 220, 3100, 200), (3100, 200, 3140, 480),
    ],
    "11": [
        # Close lots 3, 5, 6 along shoreline
        (1090, 1980, 1610, 2110), (1610, 2110, 1795, 1875),
    ],
    "13": [
        # Close lot 32 (top right) & lot 24 & lot 23 & lot 20
        (2570, 340, 2970, 650), (2750, 580, 2970, 650), (2560, 340, 2400, 560),
    ],
    "15": [
        # Close lot 8 (bottom-left tip) & lot 22/23 (right end)
        (600, 1940, 720, 1980), (720, 1980, 820, 1910),
        (2920, 1220, 3070, 1160), (2960, 860, 3070, 1160),
    ],
    "16": [
        # Close lots 1/2 (bottom-left), 21/22/25 (right)
        (650, 1840, 820, 2040), (820, 2040, 960, 1930),
        (2370, 1400, 2460, 1730), (2460, 1730, 2670, 1740),
        (2570, 140, 3150, 460), (3150, 460, 3000, 1080),
    ],
    "17": [
        # Close lots 7 & 8 bottom shore
        (2200, 1680, 2900, 1720),
    ],
    "18": [
        # Close lots 1-5 shore, lots 13-14, and faint pencil lines on 19 & 20
        (620, 1800, 1190, 1660), (1190, 1660, 1340, 1520),
        (620, 1620, 620, 1800), (2250, 1510, 2480, 1660),
        (780, 580, 1030, 595), (780, 580, 770, 1005), (1030, 595, 1015, 1040),
        (2100, 325, 3170, 680), (2100, 325, 1900, 1140), (3170, 680, 3160, 1490),
    ],
}


def build_wall_mask(bin_img: np.ndarray, cfg: dict, key: str = "") -> np.ndarray:
    """Create clean 1=wall, 0=open binary mask keeping all thin lines & dashes, bridging small collinear breaks."""
    h, w = bin_img.shape
    ink = (bin_img == 0).astype(np.uint8)
    if "keep_box" in cfg:
        x0, y0, x1, y1 = cfg["keep_box"]
        keep = np.zeros_like(ink)
        keep[y0:y1, x0:x1] = 1
        ink = ink & keep
    else:
        ink[:60, :] = 0; ink[-55:, :] = 0
        ink[:, :50] = 0; ink[:, -60:] = 0
        for x0, y0, x1, y1 in cfg.get("exclude", []):
            ink[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = 0

    # First gently connect 1-2 px hairline dropouts
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ink_s = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k_small)

    # Remove tiny isolated specks/digits/marsh-tufts BEFORE directional closing so they never link up
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink_s, connectivity=8)
    clean_lines = np.zeros_like(ink_s)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        bw = stats[i, cv2.CC_STAT_WIDTH]
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        if area >= 60 or max(bw, bh) >= 24:
            clean_lines[lbl == i] = 1

    # Bridge collinear drafting/scan/dimension breaks cleanly
    ck = cfg.get("close_k", 9)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck))
    w0 = cv2.morphologyEx(clean_lines, cv2.MORPH_CLOSE, k)
    dlen = cfg.get("dir_len", 25)
    wall = directional_close(w0, length=dlen, n_angles=18) if dlen > 0 else w0
    # Apply targeted manual pixel bridges for remaining faint/text-gapped borders
    for (bx1, by1, bx2, by2) in EXTRA_BRIDGES.get(key, []):
        cv2.line(wall, (bx1, by1), (bx2, by2), 1, 3)
    return wall


def mask_to_polygon_work(mask_bool: np.ndarray, A: np.ndarray, t: np.ndarray, simp_m: float):
    """Extract shapely Polygon/MultiPolygon (with holes) in EPSG:26919 from a boolean pixel mask."""
    u8 = mask_bool.astype(np.uint8)
    contours, hier = cv2.findContours(u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None or not contours:
        return None
    hier = hier[0]
    polys = []
    for idx, cnt in enumerate(contours):
        if hier[idx][3] != -1:
            continue  # hole; handled under parent
        if len(cnt) < 3:
            continue
        pts = cnt.reshape(-1, 2).astype(float)
        ext_utm = G.apply_transform(pts, A, t)
        if len(ext_utm) < 3:
            continue
        holes = []
        child = hier[idx][2]
        while child != -1:
            hc = contours[child].reshape(-1, 2).astype(float)
            if len(hc) >= 3:
                h_utm = G.apply_transform(hc, A, t)
                if len(h_utm) >= 3:
                    holes.append(h_utm)
            child = hier[child][0]
        try:
            p = Polygon(ext_utm, holes)
            p = make_valid(p)
            for sp in G.only_polys(p):
                if sp.area > 0:
                    polys.append(sp)
        except Exception:
            continue
    if not polys:
        return None
    geom = unary_union(polys)
    if simp_m > 0:
        geom = make_valid(geom.simplify(simp_m, preserve_topology=True))
    return G.as_multipolygon(geom)


def vectorize_frame(key: str, tf: dict, ref_water, ref_roads_buf) -> list[dict]:
    cfg = FRAME_CFG[key]
    s_name = tf.get("sheet", key)
    bin_img = cv2.imread(os.path.join(C.SHEETS_IMG_DIR, f"sheet_{s_name}_bin.png"), cv2.IMREAD_GRAYSCALE)
    gray_img = cv2.imread(os.path.join(C.SHEETS_IMG_DIR, f"sheet_{s_name}.png"), cv2.IMREAD_GRAYSCALE)
    h, w = bin_img.shape
    A = np.asarray(tf["A"], dtype=float)
    t = np.asarray(tf["t"], dtype=float)

    wall = build_wall_mask(bin_img, cfg, key=key)
    open_mask = (wall == 0).astype(np.uint8)
    # Force image edges to be open so exterior background connects cleanly
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(open_mask, connectivity=4)

    # Labels touching the outer neatline margin (or keep_box margin) are exterior background
    border_labels = {0}
    if "keep_box" in cfg:
        x0, y0, x1, y1 = cfg["keep_box"]
        border_labels.update(np.unique(lbl[y0, x0:x1]).tolist())
        border_labels.update(np.unique(lbl[y1 - 1, x0:x1]).tolist())
        border_labels.update(np.unique(lbl[y0:y1, x0]).tolist())
        border_labels.update(np.unique(lbl[y0:y1, x1 - 1]).tolist())
    else:
        border_labels.update(np.unique(lbl[65, :]).tolist())
        border_labels.update(np.unique(lbl[h - 65, :]).tolist())
        border_labels.update(np.unique(lbl[:, 65]).tolist())
        border_labels.update(np.unique(lbl[:, w - 65]).tolist())

    min_px = cfg["min_px"]
    max_px = int(0.45 * h * w)  # avoid whole-sheet background if border didn't touch
    kept_ids = []
    for i in range(1, n):
        if i in border_labels:
            continue
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_px or area > max_px:
            continue
        kept_ids.append(i)

    # Build preliminary label map of kept regions, filter water & narrow road ribbons using GIS
    prelim = np.zeros((h, w), dtype=np.int32)
    simp_m = 0.75 if cfg["kind"] == "rural" else 0.25
    # Distance-transform expand ONLY across ink pixels (wall == 1), within 5 px!
    # First filter out obvious road corridors and open-water polygons before expanding.
    good_ids = []
    for i in kept_ids:
        area_px = int(stats[i, cv2.CC_STAT_AREA])
        x0 = stats[i, cv2.CC_STAT_LEFT]
        y0 = stats[i, cv2.CC_STAT_TOP]
        bw = stats[i, cv2.CC_STAT_WIDTH]
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        sub = (lbl[y0:y0 + bh, x0:x0 + bw] == i)
        # Compactness / thickness check for road ribbons
        dist_in = cv2.distanceTransform(sub.astype(np.uint8), cv2.DIST_L2, 3)
        max_half_w = float(dist_in.max())
        # Compute quick bbox/polygon in UTM
        g = mask_to_polygon_work(sub, A, t + np.array([x0, y0]) @ A, simp_m * 1.5)
        if g is None or g.area < 50.0:
            continue
        # Water check: skip open water (islands remain land because NHD has island holes!)
        if ref_water is not None and ref_water.intersects(g):
            w_frac = g.intersection(ref_water).area / g.area
            if w_frac > 0.75:
                continue
        # Narrow road-ribbon check
        if max_half_w < (16.0 if cfg["kind"] == "lake" else 10.0) and ref_roads_buf is not None:
            r_frac = g.intersection(ref_roads_buf).area / g.area
            if r_frac > 0.55:
                continue
        good_ids.append(i)

    for new_id, old_id in enumerate(good_ids, 1):
        prelim[lbl == old_id] = new_id

    # Expand kept labels ONLY onto nearby ink pixels (<= 5 px) so adjacent parcels meet at centerline
    seed_mask = prelim > 0
    if seed_mask.any():
        d_px, (iy, ix) = distance_transform_edt(~seed_mask, return_indices=True)
        fill_ink = (wall == 1) & (d_px <= 5.0)
        expanded = prelim.copy()
        expanded[fill_ink] = prelim[iy[fill_ink], ix[fill_ink]]
    else:
        expanded = prelim

    # Vectorize final polygons + save diagnostic image
    out_feats = []
    rng = np.random.default_rng(42)
    vis = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()

    for new_id in range(1, len(good_ids) + 1):
        mask = (expanded == new_id)
        ys, xs = np.where(mask)
        if len(xs) == 0:
            continue
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        sub = mask[y0:y1, x0:x1]
        g = mask_to_polygon_work(sub, A, t + np.array([x0, y0]) @ A, simp_m)
        if g is None or g.area < 50.0:
            continue
        col = [int(c) for c in rng.integers(80, 235, size=3)]
        overlay[mask] = col
        # Centroid / interior point in pixels for ID stamp
        pt_in = g.representative_point()
        px = (np.array([[pt_in.x, pt_in.y]]) - t) @ np.linalg.inv(A)
        cx_p, cy_p = int(px[0, 0]), int(px[0, 1])

        out_feats.append({
            "type": "Feature",
            "properties": {
                "frame": key,
                "map": cfg["map"],
                "cand_id": new_id,
                "calcacres": round(G.acres(g), 3),
                "px_bbox": [x0, y0, x1, y1],
                "px_pt": [cx_p, cy_p],
                "kind": cfg["kind"],
            },
            "geometry": mapping(g),
        })

    blended = cv2.addWeighted(overlay, 0.40, vis, 0.60, 0)
    for ft in out_feats:
        cid = ft["properties"]["cand_id"]
        cx_p, cy_p = ft["properties"]["px_pt"]
        cv2.putText(blended, f"{cid}", (cx_p - 12, cy_p + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 160), 2, cv2.LINE_AA)
    scale = min(1.0, 1800.0 / w)
    out_vis = os.path.join(C.QA_DIR, "vec", f"vec_{key}.png")
    os.makedirs(os.path.dirname(out_vis), exist_ok=True)
    cv2.imwrite(out_vis, cv2.resize(blended, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA))

    # Write per-frame candidate polygons in EPSG:26919
    out_jl = os.path.join(C.INTER_DIR, "candidates", f"cand_{key}.geojsonl")
    G.write_geojsonl(out_jl, out_feats)
    return out_feats


def main(targets=None):
    with open(C.GEOREF_JSON, "r", encoding="utf-8") as f:
        tfs = json.load(f)
    ref_water = G.load_union_work(C.NHD_WATERBODY_GEO)
    roads = G.load_lines_work([C.SEC_ROADS_GEO, C.LOCAL_ROADS_GEO])
    ref_roads_buf = unary_union([r.buffer(12.0) for r in roads]) if roads else None

    keys = targets or list(FRAME_CFG.keys())
    for key in keys:
        feats = vectorize_frame(key, tfs[key], ref_water, ref_roads_buf)
        tot_ac = sum(ft["properties"]["calcacres"] for ft in feats)
        print(f"{key:8s}: {len(feats):3d} candidate polygons, sum={tot_ac:7.1f} ac")


if __name__ == "__main__":
    main(sys.argv[1:] if len(sys.argv) > 1 else None)
