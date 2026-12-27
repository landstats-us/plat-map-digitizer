"""Extract closed parcel boundary polygons from Corinna, ME 300-dpi color-coded raster tax maps.

Corinna's 22 June 2024 scanned tax maps (5100x3300 px at 300 dpi, James W. Sewall / R.J. Butler)
encode linework strictly by color on a pure white background:
  * Property lines:         CYAN   (B > R + 25, G > R + 8)
  * Road right-of-ways:     RED    (R > B + 25, R > G + 15)
  * Town limit:             PURPLE (R > G + 12, B > G + 12)
  * Railroad right-of-ways: GREEN  (G > R + 12, G > B + 8)
  * Text / lot numbers / dimensions / match lines: BLACK/GRAY (ignored by color mask!)

Rural sheets (01-12):   500-0-500-1000 ft bar (~467 px => 0.31133 px/ft, 1" = 500')
Village sheets (13-22): 100-0-100-200 ft bar  (~468 px => 1.56000 px/ft, 1" = 100')

Usage:
  python3 src/me_corinna/extract_sheet.py --all
  python3 src/me_corinna/extract_sheet.py 01 10 18
"""
from __future__ import annotations
import argparse
import json
import os
import cv2
import numpy as np
import pymupdf
from shapely.geometry import Polygon
import config as C

# Map interior (excludes right legend sidebar x >= 4370 and outer page border)
MAP_CLIP = (120, 100, 4370, 3200)


def _measure_scale_bar(arr_rgb: np.ndarray, sheet: str) -> tuple[float, float]:
    """Measure exact horizontal pixel span of the 4-segment scale bar, excluding the right page border (~x=4934)."""
    crop = arr_rgb[2450:2750, 4420:4910]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    row_dark = (gray < 100).sum(axis=1)
    best_r = int(np.argmax(row_dark))
    xs = np.where(gray[best_r] < 100)[0]
    span_px = float(xs[-1] - xs[0]) if len(xs) >= 2 and 360 < (xs[-1] - xs[0]) < 430 else 399.0
    total_ft = 1500.0 if C.SHEETS[sheet]["kind"] == "rural" else 300.0
    return span_px, span_px / total_ft


def _build_line_mask(arr_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return boolean masks: (boundary_lines, cyan_mask, red_mask, purple_mask)."""
    R = arr_rgb[:, :, 0].astype(np.int16)
    G = arr_rgb[:, :, 1].astype(np.int16)
    B = arr_rgb[:, :, 2].astype(np.int16)
    sat_ok = (np.maximum(np.maximum(R, G), B) - np.minimum(np.minimum(R, G), B)) >= 14
    cyan = sat_ok & ((B - R) >= 22) & ((G - R) >= 6)
    red = sat_ok & ((R - B) >= 24) & ((R - G) >= 14)
    purple = sat_ok & ((R - G) >= 12) & ((B - G) >= 12)
    green = sat_ok & ((G - R) >= 12) & ((G - B) >= 8)
    lines = cyan | red | purple | green
    return lines, cyan, red, purple


def _dump_expected_roll(sheet: str):
    if not os.path.exists(C.TAX_ROLL_JSON):
        return
    roll = json.load(open(C.TAX_ROLL_JSON))
    mnum = C.SHEETS[sheet]["map_num"]
    by_key = {}
    for rec in roll["records"]:
        for ml in rec.get("map_lots", []):
            if ml["map"] != mnum:
                continue
            by_key.setdefault(ml["lot"], []).append({
                "account": rec["account"],
                "map_lot_raw": rec["map_lot_raw"],
                "unit": ml.get("unit"),
                "owner": rec["owner"],
                "taxacres": rec["taxacres"],
                "situs_addr": rec["situs_addr"],
                "total_value": rec["total_value"],
            })
    out = {
        "sheet": sheet,
        "map_num": mnum,
        "expected_lot_count": len(by_key),
        "lots": dict(sorted(by_key.items())),
    }
    with open(os.path.join(C.WORK_DIR, f"map_{sheet}.expected_roll.json"), "w") as f:
        json.dump(out, f, indent=2)


def _sample_mask_segs(mask: np.ndarray, step: int = 8, max_pts: int = 2500) -> list[list[float]]:
    """Sample sparse [x, y] points along a binary feature mask (purple townline, red roads) for georeferencing."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return []
    # Keep thinned subset
    stride = max(1, len(xs) // max_pts)
    pts = [[round(float(xs[i]), 1), round(float(ys[i]), 1)] for i in range(0, len(xs), stride)]
    return pts


def extract_sheet(sheet: str):
    C.ensure_dirs()
    os.makedirs(os.path.join(C.QA_DIR, "previews"), exist_ok=True)
    doc = pymupdf.open(C.pdf_path(sheet))
    pg = doc[0]
    pix = pg.get_pixmap(dpi=300)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()
    H, W, _ = arr.shape
    bar_px, px_per_ft = _measure_scale_bar(arr, sheet)
    is_rural = C.SHEETS[sheet]["kind"] == "rural"

    # Save clean 150-dpi preview for visual inspection
    bgr_full = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(C.QA_DIR, "previews", f"tax_map_{sheet}.png"), cv2.resize(bgr_full, (W // 2, H // 2), interpolation=cv2.INTER_AREA))

    # Build color-coded linework mask strictly inside map clip
    x0, y0, x1, y1 = MAP_CLIP
    sub = arr[y0:y1, x0:x1]
    lines, cyan, red, purple = _build_line_mask(sub)
    barrier = (lines.astype(np.uint8) * 255)
    # Light closing bridges tiny dashed/text/compression gaps without merging narrow village lots
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    barrier_c = cv2.dilate(barrier, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    barrier_c = cv2.morphologyEx(barrier_c, cv2.MORPH_CLOSE, k_close, iterations=1)

    # Connected components of WHITE (open) regions inside barrier
    open_mask = (barrier_c == 0).astype(np.uint8)
    # Add 1px white border so exterior background is guaranteed 1 component
    open_mask[0, :] = 1
    open_mask[-1, :] = 1
    open_mask[:, 0] = 1
    open_mask[:, -1] = 1
    num_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(open_mask, connectivity=4)
    ext_label = labels[0, 0]

    min_area = 600 if is_rural else 1200
    max_area = int((y1 - y0) * (x1 - x0) * 0.45)

    # Also build red & cyan boundary proximity checks to reject pure road corridors quickly (flag only, don't over-drop!)
    polys = []
    for lbl in range(1, num_cc):
        if lbl == ext_label:
            continue
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        bx, by, bw, bh = stats[lbl, cv2.CC_STAT_LEFT], stats[lbl, cv2.CC_STAT_TOP], stats[lbl, cv2.CC_STAT_WIDTH], stats[lbl, cv2.CC_STAT_HEIGHT]
        # Skip thin narrow strips spanning huge widths (likely road corridors) — still keep if aspect < 12
        comp = (labels[by:by + bh, bx:bx + bw] == lbl).astype(np.uint8) * 255
        # Recover exact pixel boundary (dilate 1px to sit on line centerline)
        comp = cv2.dilate(comp, np.ones((3, 3), np.uint8), iterations=1)
        cnts, hier = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        # Outer contour = largest
        outer_idx = max(range(len(cnts)), key=lambda i: cv2.contourArea(cnts[i]))
        outer = cnts[outer_idx]
        if cv2.contourArea(outer) < min_area * 0.8:
            continue
        eps = 1.6 if is_rural else 1.2
        ext_pts = cv2.approxPolyDP(outer, eps, True).reshape(-1, 2)
        if len(ext_pts) < 3:
            continue
        ext_ring = [[round(float(px + bx + x0), 1), round(float(py + by + y0), 1)] for px, py in ext_pts]
        ext_ring.append(ext_ring[0])
        try:
            poly = Polygon(ext_ring)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if hasattr(poly, "geoms"):
                poly = max(poly.geoms, key=lambda g: g.area)
            if poly.is_empty or poly.area < min_area * 0.8:
                continue
        except Exception:
            continue
        # Detect dominant bounding color (red-only corridors are likely roads!)
        dil_b = cv2.dilate(comp, np.ones((3, 3), np.uint8), iterations=1) & (~comp)
        bd_r = red[by:by + bh, bx:bx + bw][dil_b > 0].sum()
        bd_c = cyan[by:by + bh, bx:bx + bw][dil_b > 0].sum()
        bd_p = purple[by:by + bh, bx:bx + bw][dil_b > 0].sum()
        tot_b = max(1, bd_r + bd_c + bd_p)
        rp = poly.representative_point()
        polys.append({
            "px_area": round(poly.area, 1),
            "est_acres": round(poly.area / (px_per_ft ** 2) / 43560.0, 3),
            "rep_pt": [round(rp.x, 1), round(rp.y, 1)],
            "rings": [[[round(x, 1), round(y, 1)] for x, y in poly.exterior.coords]],
            "cyan_frac": round(float(bd_c / tot_b), 2),
            "red_frac": round(float(bd_r / tot_b), 2),
            "purple_frac": round(float(bd_p / tot_b), 2),
            "likely_road": bool(bd_r / tot_b > 0.72 and poly.area < (80000 if is_rural else 250000)),
        })

    polys.sort(key=lambda p: -p["px_area"])
    for idx, p in enumerate(polys):
        p["id"] = idx

    # Render annotated 150-dpi QA overlay
    canvas = bgr_full.copy()
    ov = canvas.copy()
    for p in polys:
        pts = np.array(p["rings"][0], dtype=np.int32)
        if p["likely_road"]:
            col = (180, 180, 240)
        else:
            col = (220, 190, 90) if p["id"] % 2 == 0 else (120, 210, 120)
        cv2.fillPoly(ov, [pts], col)
        cv2.polylines(canvas, [pts], True, (180, 40, 0), 2)
    blended = cv2.addWeighted(ov, 0.25, canvas, 0.75, 0)
    for p in polys:
        cx, cy = int(p["rep_pt"][0]), int(p["rep_pt"][1])
        cv2.putText(blended, f"p{p['id']}", (cx - 18, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (180, 0, 180), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(C.QA_DIR, f"map_{sheet}_raw_polys.png"), cv2.resize(blended, (W // 2, H // 2), interpolation=cv2.INTER_AREA))

    # Save sparse purple townline & red road points for georeferencing (full-page coords)
    purple_pts = [[x + x0, y + y0] for x, y in _sample_mask_segs(purple, max_pts=1500)]
    red_pts = [[x + x0, y + y0] for x, y in _sample_mask_segs(red, max_pts=2500)]

    _dump_expected_roll(sheet)
    exp_cnt = json.load(open(os.path.join(C.WORK_DIR, f"map_{sheet}.expected_roll.json")))["expected_lot_count"]
    non_road = sum(1 for p in polys if not p["likely_road"])
    out = {
        "sheet": sheet,
        "map_num": C.SHEETS[sheet]["map_num"],
        "kind": C.SHEETS[sheet]["kind"],
        "image_size_px": [W, H],
        "dpi": 300,
        "scale_bar_span_px": round(bar_px, 2),
        "scale_px_per_ft": round(px_per_ft, 6),
        "scale_ft_per_in": round(300.0 / px_per_ft, 2),
        "counts": {
            "total_closed": len(polys),
            "non_road": non_road,
            "likely_road": len(polys) - non_road,
            "expected_roll": exp_cnt,
        },
        "purple_pts": purple_pts,
        "red_pts": red_pts,
        "parcels": polys,
    }
    with open(os.path.join(C.WORK_DIR, f"map_{sheet}.raw_polys.json"), "w") as f:
        json.dump(out, f)
    print(f"map {sheet} ({out['kind']:7s}): non_road={non_road:3d} (tot={len(polys):3d}) / exp={exp_cnt:3d} | bar={bar_px:.1f}px ({px_per_ft:.5f} px/ft)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sheets", nargs="*")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    targets = C.ALL_SHEETS if args.all else [f"{int(s):02d}" for s in args.sheets]
    for s in targets:
        extract_sheet(s)


if __name__ == "__main__":
    main()
