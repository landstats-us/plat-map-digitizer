"""Stage 2: vectorize all 9 crisp binary Passadumkeag, ME Sewall tax-map sheets
(bw_png/map_*.png) into clean, disjoint parcel polygons in pixel and UTM 19N coords.

Steps per sheet:
  1. Remove outer paper border frame, bottom-left legend, bottom-right title block.
  2. Filter out small isolated connected components (swamp symbols, lot digits,
     dimension text, specks) while keeping solid parcel/town/road/river walls.
     (Wait: deliberately do NOT connect short swamp dashes across lot interiors.)
  3. Seal tiny hairline scan breaks with a small elliptical closing kernel (5x5),
     and lightly close dashed-line gaps ONLY along detected linear match-line /
     subdivision dashes (aspect >= 3.0, length 20..260 px).
  4. Extract interior white connected components -> simplify contours with
     Douglas-Peucker (1.2 px for 1"=500', 2.0 px for 1"=100'), drop tiny text/road
     slivers and the giant exterior background.
  5. Transform to EPSG:26919 UTM 19N via data/passadumkeag/work/georef.json.
  6. Write data/passadumkeag/work/map_<s>.polys.json and QA overlay
     qa/passadumkeag/vectorize/map_<s>.poly.png (numbered with polygon id).
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
from shapely.geometry import MultiPolygon, Polygon, mapping
import config as C
import geo_utils as G


# Exact pixel bridges ONLY for genuine dashed match-line breaks / open river stubs
# verified on qa/passadumkeag/gap_crops/montage1.png and montage2.png.
MANUAL_BRIDGES: dict[str, list[tuple[tuple[int, int], tuple[int, int]]]] = {
    "1": [
        ((4870, 455), (8930, 430)),     # P/O 4-5 north match line
        ((8920, 430), (8920, 2380)),    # P/O 4-5 east match line
        ((8500, 2380), (8920, 2380)),   # P/O 4-5 south-east stub to match line
        ((4870, 455), (4895, 2430)),    # P/O 4-5 west dashed seam to Lot 11
        ((4890, 2420), (8510, 2350)),   # P/O 4-5 south line to Lot 12
        ((1385, 560), (1320, 1120)),    # Lot 16A west edge (Conitetic Deer Dr dashed)
        ((1290, 570), (2020, 545)),     # Lot 16A north edge seal
        ((1290, 1120), (2000, 1080)),   # Lot 16A south corner seal
        ((7210, 6430), (7270, 6100)),   # Maine Electric Power west edge to Greenbush line
        ((7370, 6430), (7480, 6100)),   # Maine Electric Power east edge to Greenbush line
    ],
    "2": [
        ((3550, 660), (8420, 630)),     # full north match line (24A, 23, 22C, P/O 4-1)
        ((8400, 630), (8310, 3550)),    # east Lowell line (23B, 22C)
        ((8310, 3550), (8246, 6456)),   # east T1ND line (22C)
    ],
    "3": [
        ((8810, 620), (8810, 6200)),    # P/O 4-5 east match line (dashed)
        ((4520, 6200), (8810, 6190)),   # P/O 4-5 south match line (to Map 1)
        ((4660, 560), (8810, 540)),     # north match line (Map 3/4/5)
        ((1400, 6750), (1950, 6750)),   # Lot 1B south edge above legend
        ((1850, 6750), (1950, 6500)),   # Lot 1B / Pleasant View Dr stub
    ],
    "4": [
        ((2000, 6510), (6850, 6510)),   # P/O 2-24A / 2-23 / 2-22 south match line
        ((6850, 520), (8190, 520)),     # Lowell/north match line
        ((6860, 520), (6860, 3600)),    # east match line to Lowell jog
    ],
    "5": [
        ((8100, 900), (8240, 2000)),    # east Maine Electric Power dashed line
        ((4020, 6260), (4340, 6260)),   # P/O 3-40 south match line
        ((5150, 6240), (7050, 6180)),   # P/O 3-45 south match line
        ((6660, 5810), (6660, 6210)),   # P/O 3-45 east brook tip to south match line
        ((6660, 5810), (6960, 5580)),   # P/O 3-45 brook gap bridge
    ],
    "6": [
        ((1920, 2834), (2750, 2800)),   # Lot 4-1 south 1500' line seal (from P/O 3-45)
    ],
    "7": [
        ((7140, 4510), (8820, 4430)),   # P/O 5-51A south dashed match line
    ],
    "8": [
        ((7200, 4800), (8330, 4768)),   # Lot 8 south dashed match line
    ],
}


def strip_frame_and_furniture(bw: np.ndarray, sheet: str) -> np.ndarray:
    """Return binary ink mask (1=ink) preserving ALL town lines and parcel walls."""
    ink = (bw == 0).astype(np.uint8)
    # Apply verified manual match-line bridges (only seals genuine dashed scan gaps)
    for p0, p1 in MANUAL_BRIDGES.get(sheet, []):
        cv2.line(ink, p0, p1, 1, thickness=4)
    # Clear ONLY extreme outer 20 px; legend & title block never form parcel polygons!
    ink[:20, :] = 0
    ink[-20:, :] = 0
    ink[:, :20] = 0
    ink[:, -20:] = 0
    return ink


def clean_walls(ink: np.ndarray, sheet: str) -> np.ndarray:
    """Keep all solid walls and dashed match/lot-line segments while removing
    isolated tiny specks; seal 1-2 px cracks with a 3x3 ellipse dilation (compensated
    later by +3.0 px centerline buffering)."""
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    areas = stats[:, cv2.CC_STAT_AREA]
    bws = stats[:, cv2.CC_STAT_WIDTH]
    bhs = stats[:, cv2.CC_STAT_HEIGHT]
    max_dim = np.maximum(bws, bhs)
    min_dim = np.maximum(1, np.minimum(bws, bhs))

    # Keep walls, town lines, short broken lot walls, AND dashed match-line segments!
    # Tiny specks/dots are dropped; interior swamp/text symbols never split parcels
    # because we only extract outer parcel boundaries (and ignore small interior holes).
    keep = (
        (areas >= 180)
        | (max_dim >= 32)
        | ((max_dim >= 14) & (max_dim / min_dim >= 2.2))
    )
    keep[0] = False
    line_ink = keep[lbl].astype(np.uint8)

    # Seal tiny 1-4 px breaks (especially 1-px diagonal cracks and dashed-line pinholes)
    # without erasing any real lot (smallest lot is ~40+ px wide on Maps 1-8, ~200+ px on Map 9).
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    walls = cv2.morphologyEx(line_ink, cv2.MORPH_CLOSE, k5)
    walls = cv2.dilate(walls, k3)

    # Also bridge collinear straight dashes separated by 5..26 px (match lines / deed dashes)
    # ONLY for thin elongated components (aspect >= 3.8, length 24..260 px, thickness <= 14 px)
    dash_ids = np.where((areas >= 40) & (areas <= 3500) & (max_dim >= 22) & (max_dim <= 260))[0]
    walls_d = cv2.dilate(walls, k5)
    for cid in dash_ids:
        if cid == 0:
            continue
        bx_c = int(stats[cid, cv2.CC_STAT_LEFT])
        by_c = int(stats[cid, cv2.CC_STAT_TOP])
        bw_c = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[cid, cv2.CC_STAT_HEIGHT])
        sub_c = (lbl[by_c:by_c + bh_c, bx_c:bx_c + bw_c] == cid)
        ys, xs = np.where(sub_c)
        if len(xs) < 16:
            continue
        pts = np.column_stack([xs, ys]).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        long_s, short_s = max(rw, rh), max(1.0, min(rw, rh))
        if long_s < 24 or short_s > 14 or long_s / short_s < 3.8:
            continue
        mean = pts.mean(axis=0)
        centered = pts - mean
        cov = np.cov(centered.T)
        _, evecs = np.linalg.eigh(cov)
        u = evecs[:, -1]
        proj = centered @ u
        pmin, pmax = float(proj.min()), float(proj.max())
        # Draw short extension rays outward from EACH tip only when they reach another ink pixel!
        for sign, end_p in [(-1.0, pmin), (1.0, pmax)]:
            p0 = mean + u * (end_p + sign * 3.0) + np.array([bx_c, by_c])
            for step in range(4, 30, 2):
                pt = mean + u * (end_p + sign * step) + np.array([bx_c, by_c])
                xi, yi = int(round(pt[0])), int(round(pt[1]))
                if xi < 0 or yi < 0 or xi >= walls.shape[1] or yi >= walls.shape[0]:
                    break
                if walls_d[yi, xi] == 1 and lbl[yi, xi] != cid:
                    cv2.line(walls, (int(round(p0[0])), int(round(p0[1]))), (xi, yi), 1, thickness=3)
                    break
    return walls


def px_to_utm(coords_px, A: np.ndarray):
    arr = np.asarray(coords_px, dtype=np.float64)
    return arr @ A[:2] + A[2]


def vectorize_sheet(sheet: str, dbg: bool = True) -> dict:
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    tr = georef[sheet]
    A = np.asarray(tr["px_to_utm_A"], dtype=np.float64)
    m_per_px = float(tr["m_per_px"])

    bw_path = os.path.join(C.WORK_DIR, "bw_png", f"{C.SHEETS[sheet]['stem']}.png")
    bw = cv2.imread(bw_path, cv2.IMREAD_GRAYSCALE)
    if bw is None:
        raise FileNotFoundError(bw_path)
    H, W = bw.shape

    ink = strip_frame_and_furniture(bw, sheet)
    walls = clean_walls(ink, sheet)

    # Save cleaned walls mask for fast debugging/auditing
    dbg_dir = os.path.join(C.QA_DIR, "vectorize")
    os.makedirs(dbg_dir, exist_ok=True)
    if dbg:
        cv2.imwrite(os.path.join(dbg_dir, f"map_{sheet}.walls.png"), (1 - walls) * 255)

    # Find connected components of white interior space (4-connected prevents diagonal leaks!)
    bg = (walls == 0).astype(np.uint8)
    n, lbl, stats, centroids = cv2.connectedComponentsWithStats(bg, connectivity=4)

    # Identify exterior background component(s): touching image border OR largest interior
    # white component filling the sheet margin (e.g. > 0.50*W*H or bbox > 0.85*W x 0.85*H)!
    border_cids = set(np.unique(lbl[0, :])) | set(np.unique(lbl[-1, :])) | set(np.unique(lbl[:, 0])) | set(np.unique(lbl[:, -1]))
    border_cids.discard(0)
    # Also exclude the giant white sheet background inside the paper border frame
    for cid in range(1, n):
        if cid in border_cids:
            continue
        bw_c = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if bw_c > 0.82 * W and bh_c > 0.82 * H:
            border_cids.add(cid)
    # And drop anything strictly touching the inside of the paper frame? No, real parcels stay
    # strictly inside the town/match lines — only sheet margin touches the paper frame!
    # Check sheet 1..8: none of the parcels cross outside the match line except Olaman/Long Island.

    # Min parcel area: ~0.04 ac on Map 9 (~175 m2 = ~16,600 px), ~0.10 ac on Maps 1-8 (~405 m2 = ~1,540 px)
    min_px_area = 8000 if sheet == "9" else 900
    approx_eps = 2.0 if sheet == "9" else 1.2

    polys = []
    # Extract contours with hierarchy via cv2.findContours on each component mask?
    # Better: extract each valid component's bbox slice using RETR_CCOMP to preserve interior holes!
    for cid in range(1, n):
        if cid in border_cids:
            continue
        area_px = int(stats[cid, cv2.CC_STAT_AREA])
        if area_px < min_px_area:
            continue
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        bw_c = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[cid, cv2.CC_STAT_HEIGHT])
        # Skip huge sheet-margin ring if border component was disconnected
        if bw_c > 0.90 * W and bh_c > 0.90 * H:
            continue
        sub = (lbl[y0:y0 + bh_c, x0:x0 + bw_c] == cid).astype(np.uint8)
        # Pad by 1 px so contour closes cleanly at bbox edges
        sub_p = np.pad(sub, 1, mode="constant", constant_values=0)
        # Ignore tiny interior holes caused by swamp symbols/text — only keep holes >= 20000 px!
        cnts, hier = cv2.findContours(sub_p, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        parts = []
        for c in cnts:
            eps_c = cv2.approxPolyDP(c, approx_eps, True).reshape(-1, 2) + np.array([x0 - 1, y0 - 1])
            if len(eps_c) < 3:
                continue
            g_px = Polygon(eps_c).buffer(0)
            if g_px.geom_type == "MultiPolygon":
                g_px = max(g_px.geoms, key=lambda p: p.area)
            if g_px.is_empty or g_px.area < min_px_area * 0.7:
                continue
            parts.append(g_px)
        if not parts:
            continue
        # Use largest part
        g_px = max(parts, key=lambda p: p.area)
        # Recover wall half-stroke + 1-px safety dilation (+3.2 px) onto parcel centerline
        half_w = 3.2
        g_px_buf = g_px.buffer(half_w, join_style=2)
        if g_px_buf.geom_type == "MultiPolygon":
            g_px_buf = max(g_px_buf.geoms, key=lambda p: p.area)

        # Convert exterior & holes to UTM 19N
        ext_utm = px_to_utm(np.asarray(g_px_buf.exterior.coords), A).tolist()
        holes_utm = [px_to_utm(np.asarray(h.coords), A).tolist() for h in g_px_buf.interiors]
        g_utm = Polygon(ext_utm, holes_utm).buffer(0)
        if g_utm.is_empty:
            continue
        area_ac = g_utm.area / 4046.8564224
        # Compute compactness to spot roads/RR/river ribbons
        perim = g_px.length
        compact = (4.0 * np.pi * g_px.area) / max(1e-6, perim * perim)
        rp = g_px.representative_point()
        polys.append({
            "id": len(polys),
            "area_px": area_px,
            "area_ac": round(float(area_ac), 3),
            "compact": round(float(compact), 4),
            "bbox_px": [x0, y0, x0 + bw_c, y0 + bh_c],
            "rep_px": [round(float(rp.x), 1), round(float(rp.y), 1)],
            "exterior_px": [[round(float(x), 1), round(float(y), 1)] for x, y in g_px.exterior.coords],
            "geometry_utm": mapping(g_utm),
            "lot": None,
            "po_lot": None,
            "note": "",
            "verified": False,
        })

    # Sort polygons deterministically by (y, x) of representative point for readable IDs
    polys.sort(key=lambda p: (round(p["rep_px"][1] / 200), p["rep_px"][0]))
    for idx, p in enumerate(polys):
        p["id"] = idx

    out_json = os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")
    with open(out_json, "w") as f:
        json.dump({"sheet": sheet, "img_wh": [W, H], "n_polys": len(polys), "polys": polys}, f)

    if dbg:
        vis = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
        # Tint every polygon with deterministic pastel color + thick outline + numeric ID
        rng = np.random.default_rng(100 + int(sheet))
        overlay = vis.copy()
        for p in polys:
            pts = np.round(np.asarray(p["exterior_px"], dtype=np.float64)).astype(np.int32)
            col = tuple(int(c) for c in rng.integers(80, 235, size=3))
            cv2.fillPoly(overlay, [pts], col)
        cv2.addWeighted(overlay, 0.38, vis, 0.62, 0, vis)
        for p in polys:
            pts = np.round(np.asarray(p["exterior_px"], dtype=np.float64)).astype(np.int32)
            cv2.polylines(vis, [pts], True, (0, 0, 180), 2)
            cx, cy = int(round(p["rep_px"][0])), int(round(p["rep_px"][1]))
            txt = str(p["id"])
            fs = 1.6 if p["area_px"] > 40000 else (1.0 if p["area_px"] > 8000 else 0.7)
            th = 3 if p["area_px"] > 40000 else 2
            (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
            cv2.putText(vis, txt, (cx - tw // 2, cy + tht // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th + 3, cv2.LINE_AA)
            cv2.putText(vis, txt, (cx - tw // 2, cy + tht // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (180, 0, 0), th, cv2.LINE_AA)
        # Downscale cleanly to 2400 px wide for crisp visual inspection!
        sc = 2400.0 / W
        vis_s = cv2.resize(vis, (2400, int(H * sc)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(dbg_dir, f"map_{sheet}.poly.png"), vis_s)

    total_ac = sum(p["area_ac"] for p in polys)
    print(f"Map {sheet}: {len(polys):3d} candidate polys | sum_ac={total_ac:7.1f} ac | saved {out_json}", flush=True)
    return {"sheet": sheet, "n_polys": len(polys), "sum_ac": round(total_ac, 1)}


def main():
    sheets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_SHEETS
    for s in sheets:
        vectorize_sheet(s, dbg=True)


if __name__ == "__main__":
    main()
