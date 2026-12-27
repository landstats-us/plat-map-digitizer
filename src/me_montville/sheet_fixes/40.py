"""Verified sheet fixes and lot labeling for Montville, ME Tax Map 40 (1\"=200').

Source scan: data/montville/rectified/40.png (3600x2400).
Expected 2026 tax roll: 52 lots / 52 accounts.

Key findings & repairs (verified against rectified scan + neighbor sheets 34, 35, 39, 41, 45):
1. Baseline `vectorize.py` (INK_THRESH=222) suffered faint-ink leaks and dropped a >1.2M-px
   MultiPolygon component containing 4.1, 7.1, 6.0.2, 7, 26, 29, 20, 19, 17.3, 35-3.1,
   34-12.4.1, and 34-11.2. Re-extracting from the rectified grayscale image in memory at
   INK_THRESH=240 (morph close 3x3 iter=1) cleanly recovers all parcel faces.
2. Targeted in-memory ink closing strokes (do NOT modify rectified/40.png on disk):
   - Lot 2 / Lot 13.1 seam: 1-2 px break near NE corner of lot 35 -> SW corner of lot 1.
   - Lot 17.3 NW edge: 1-2 px break under 'Sp' in 'Spring Hill Road'.
   - Lot 14.3 south edge: dashed Spring Hill Rd extension leaves SW/SE corners open.
   - Lot 15 north wedge / Spring Hill Rd east extension: seal south dashed edge.
3. Parcel-hook unions across the wavy feature line (verified on scan + sheet 45):
   - 40-17-1, 40-17-2, 40-16, 40-15, and 40-14-2 each have explicit Austin Engineering
     parcel hooks joining their portions north and south of the wavy line.
4. Text-clipped small lot reconstructions (exact corner polygons from scan lines, 0 overlap):
   - 40-21, 40-22, 40-24 (printed digits touch borders of tiny lots at Peavey Town / S Mtn Valley).
   - 34-11-2 (bold '34-11.2' touches both side lines); 34-11-4 and 34-11-3 share its borders.
5. Map-vs-roll numbering note on the 40-6 subdivision (verified by acreage AND street address):
   - Scan '6.1'   (1.29 ac) -> roll 40-6-0-1 (1.00 ac, 111 Peavey Town Rd, Christiansen).
   - Scan '6.0.1' (3.56 ac) -> roll 40-6-0-2 (4.04 ac,  91 Peavey Town Rd, Hubiak).
   - Scan '6.0.2' (3.29 ac) -> roll 40-6-2   (3.66 ac,  83 Peavey Town Rd, Schwarz).
   House numbers increase northward cleanly: 67 (lot 27) < 83 < 91 < 111 < 117 (lot 34).
6. Cross-sheet matchline labels assigned to owning sheets (is_partial=True):
   - Sheet 34: 11-1-1, 11-1-0-2, 11-4, 11-2, 11-3, 12-3, 12-4-2, 12-4-1, 12, 13, 17.
   - Sheet 35: 3-1 (west of James Lane + parcel-hooked strip), 3-1-2, 3-1-1.
   - Sheet 39: 4 (NE corner + east-edge wedge).
   - Sheet 41: 9.
   - Sheet 45: 5, 4, 2-2 (printed '45-2'; verified as 45-2-2 on sheet 45), 1.
   - Note: scan '3' below '34' is confirmed as 40-3 (not 34-3) on sheet 34 (Oldrin, 292 S Mtn Valley Hwy).
7. Dropped non-parcel faces:
   - Mud Pond (SW corner, ~4.75 ac; water feature in montville_water.geojson).
   - Road ribbons (Peavey Town Rd, South Mountain Valley Hwy, Spring Hill Rd, James Ln, Ednas Way).
   - Tiny neatline/text specks (<0.05 ac at border edges).
8. Unmapped 2026 roll lots (5 post-2021 splits not drawn on the 2021 tax map scan):
   - 40-4-3 (1.4 ac, Horton, deed 2021-07-19; same owner/day as 40-4-2).
   - 40-10-1 (16.4 ac, Kirkham, 4 Spring Hill Rd; undivided inside 40-10: 29.95 ac = 13.6 + 16.4).
   - 40-13-2 (4.0 ac, Whited, 70 Spring Hill Rd, deed 2021-09-02; carved from 40-13).
   - 40-14-1 (1.0 ac, 11 Foy Rd) & 40-14-4 (2.0 ac, 5 Foy Rd, deed 2021-04-23; Gregory Mathieson).
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from shapely import STRtree
from shapely.geometry import Point, Polygon, MultiPolygon
from shapely.ops import unary_union
from shapely.validation import make_valid

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(HERE)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "40"
INK_THRESH = 240
SIMPLIFY_EPS_PX = 1.2
MAX_HOLE_FILL_PX = 2500

# Documented closing strokes drawn ONLY on the in-memory ink mask: ((x1, y1), (x2, y2), thickness)
CLOSE_STROKES = [
    # 1. Seal 40-2 / 40-13-1 seam (NE corner of 40-35 to SW corner of 40-1)
    ((2445, 799), (2770, 682), 3),
    # 2. Seal 40-17-3 NW corner gap under 'Sp' in Spring Hill Road
    ((1668, 1852), (1685, 1858), 3),
    # 3. Seal 40-14-3 south border along north dashed edge of Spring Hill Rd extension
    ((2292, 2044), (2450, 2118), 3),
    # 4. Seal south dashed edge of Spring Hill Rd extension across 40-15 north edge
    ((2288, 2059), (2510, 2166), 3),
    # 5. Seal Peavey Town Rd / S Mtn Valley / Spring Hill Rd junctions where dashes or labels open
    ((2443, 2114), (2495, 2138), 3),
    # 6. Seal tiny edge breaks on 34-12-3, 34-11-1-0-2, and 34-11-4/34-11-2
    ((303, 141), (377, 195), 3),
    ((377, 195), (345, 286), 3),
    ((345, 286), (259, 258), 3),
    ((259, 258), (303, 141), 3),
    # 7. Seal 40-34-11-4 north line and 40-34-11-3 south/east lines
    ((172, 145), (303, 148), 3),
]

# Reconstructed exact corner polygons for text-clipped small lots
EXACT_POLYS: list[dict] = [
    {
        "owner_sheet": "40",
        "lot_canon": "24",
        "lot_raw": "24",
        "is_partial": False,
        "note": "Reconstructed clean 4-corner polygon (printed '24' touches border lines).",
        "ring": [(1044.0, 1627.0), (1101.6, 1645.5), (1099.7, 1728.4), (1044.0, 1729.8)],
    },
    {
        "owner_sheet": "40",
        "lot_canon": "22",
        "lot_raw": "22",
        "is_partial": False,
        "note": "Reconstructed clean 4-corner polygon (printed '22' touches border lines).",
        "ring": [(1101.6, 1645.5), (1154.2, 1666.8), (1154.9, 1726.8), (1099.7, 1728.4)],
    },
    {
        "owner_sheet": "40",
        "lot_canon": "21",
        "lot_raw": "21",
        "is_partial": False,
        "note": "Reconstructed clean 4-corner polygon (printed '21' clipped interior of tiny 0.12 ac lot).",
        "ring": [(1104.0, 1728.3), (1154.9, 1726.8), (1155.3, 1754.8), (1106.2, 1752.2)],
    },
    {
        "owner_sheet": "34",
        "lot_canon": "11-2",
        "lot_raw": "34-11.2",
        "is_partial": False,
        "note": "Reconstructed clean 4-corner polygon (bold '34-11.2' touches both side borders; 200'x260' ~1.1 ac vs 1.0 ac roll).",
        "ring": [(303.0, 141.0), (377.0, 195.0), (345.0, 286.0), (259.0, 258.0)],
    },
    {
        "owner_sheet": "40",
        "lot_canon": "23",
        "lot_raw": "23",
        "is_partial": False,
        "note": "Reconstructed clean 4-corner polygon (bold '23' split raw face in half; 66'x269' strip on Peavey Town Rd, roll 1.0 ac).",
        "ring": [(1018.0, 1546.0), (1168.0, 1602.0), (1157.0, 1635.0), (1008.0, 1580.0)],
    },
    {
        "owner_sheet": "34",
        "lot_canon": "11-3",
        "lot_raw": "34-11.3",
        "is_partial": False,
        "note": "Reconstructed clean 3-corner triangle (bold '34-11.3' split raw face in half; roll 34-11-3, 1.5 ac).",
        "ring": [(181.0, 275.0), (340.0, 326.0), (281.2, 483.7)],
    },
]

# Probe points (x, y) inside each extracted face -> (owner_sheet, lot_canon, lot_raw, is_partial, note)
# Multiple entries with the same (owner_sheet, lot_canon) are unary_unioned cleanly.
PROBE_LABELS: list[tuple[float, float, str, str, str, bool, str]] = [
    # --- Sheet 40 own lots ---
    (2899.0, 359.0, "40", "1", "1", True, "Continues north onto sheet 34 (total roll 30.0 ac)."),
    (2100.0, 300.0, "40", "2", "2", True, "Closed via NE-of-35 to SW-of-1 ink stroke; barely touches sheet 34 (roll 40.0 ac)."),
    (1480.0, 169.0, "40", "3", "3", True, "Confirmed as 40-3 (not 34-3) on sheet 34 (Oldrin, 292 S Mtn Valley Hwy; roll 24.0 ac)."),
    (560.0, 460.0, "40", "4-1", "4.1", False, "Main parcel (roll 15.6 ac)."),
    (702.0, 252.0, "40", "4-2", "4.2", False, "248'x523' rectangle (roll 3.0 ac)."),
    (369.0, 449.0, "40", "5", "5", False, "Small road-front lot (roll 0.35 ac)."),
    (317.0, 824.0, "40", "6-0-1", "6.1", False, "Scan prints '6.1'; matched to roll 40-6-0-1 (1.0 ac, 111 Peavey Town Rd) by acreage & house-number order."),
    (316.0, 945.0, "40", "6-0-2", "6.0.1", False, "Scan prints '6.0.1'; matched to roll 40-6-0-2 (4.04 ac, 91 Peavey Town Rd) by acreage & house-number order."),
    (350.0, 1080.0, "40", "6-2", "6.0.2", False, "Scan prints '6.0.2'; matched to roll 40-6-2 (3.66 ac, 83 Peavey Town Rd) by acreage & house-number order."),
    (850.0, 1460.0, "40", "7", "7", False, "South of 7.1.1 and 9, north of Peavey Town Rd (roll 6.0 ac)."),
    (560.0, 850.0, "40", "7-1", "7.1", False, "Interior flag/back lot (roll 7.12 ac; scan also includes unsplit remainder)."),
    (750.0, 1280.0, "40", "7-1-1", "7.1.1", False, "663.75' south of 7.1.3 (roll 7.0 ac)."),
    (1082.0, 1178.0, "40", "7-1-2", "7.1.2", False, "Scan shows 7.1.2 / 7.1.3 split; eastern road-front lot (roll 3.0 ac)."),
    (850.0, 1050.0, "40", "7-1-3", "7.1.3", False, "West lot with 50'x50' notch at NW (roll 4.54 ac)."),
    (1091.0, 533.0, "40", "8-1", "8.1", False, "Roll 17.0 ac."),
    (998.0, 872.0, "40", "8-2", "8.2", False, "Roll 17.6 ac."),
    (1100.0, 1398.0, "40", "9", "9", False, "407.22' frontage on S Mtn Valley Hwy (roll 2.4 ac)."),
    (1500.0, 1100.0, "40", "10", "10", False, "Includes undivided post-2021 split 40-10-1 (16.4 ac): calc ~30.0 ac = 13.6 + 16.4 ac."),
    (1643.0, 1568.0, "40", "11-1", "11.1", False, "350'x750' rectangle on Spring Hill Rd (roll 6.0 ac)."),
    (1850.0, 1200.0, "40", "11-2", "11.2", False, "Surrounding 11.1 (roll 25.0 ac)."),
    (2062.0, 1550.0, "40", "12", "12", False, "Roll 15.0 ac."),
    (2377.0, 1561.0, "40", "13", "13", False, "Roll 26.0 ac (40-13-2 4.0 ac likely post-2021 split from 13)."),
    (2900.0, 900.0, "40", "13-1", "13.1", False, "Closed from lot 2 via ink stroke (roll 70.0 ac)."),
    (3055.0, 1760.0, "40", "14-2", "14.2", True, "Main lobe north of wavy line; parcel-hooked to south lobe; continues onto sheets 39 & 45 (roll 187.0 ac)."),
    (3125.0, 2278.0, "40", "14-2", "14.2", True, "South lobe below wavy line, joined by parcel hook to 14.2 north."),
    (2480.0, 1980.0, "40", "14-3", "14.3", False, "281'x489' rectangle; sealed south edge along Spring Hill Rd dashed ROW (roll 3.0 ac)."),
    (2366.0, 2217.0, "40", "15", "15", False, "Main portion south of wavy line; parcel-hooked to north wedge (roll 3.0 ac)."),
    (2331.0, 2109.0, "40", "15", "15", False, "North wedge between dashed road and wavy line, joined by parcel hook to 15 south."),
    (2112.0, 2279.0, "40", "16", "16", True, "South portion below wavy line; parcel-hooked to north portion; continues onto sheet 45 (roll 8.0 ac)."),
    (2166.0, 2103.0, "40", "16", "16", True, "North portion above wavy line, joined by parcel hook to 16 south."),
    (1582.0, 2215.0, "40", "17-1", "17.1", True, "South portion below wavy line; parcel-hooked to north portion; continues onto sheet 45 (roll 16.0 ac)."),
    (1502.0, 1982.0, "40", "17-1", "17.1", True, "North portion wrapping south/west of 18, joined by parcel hook to 17.1 south."),
    (1950.0, 2055.0, "40", "17-2", "17.2", True, "North portion above wavy line; parcel-hooked to south portion; continues onto sheet 45 (roll 9.0 ac)."),
    (1868.0, 2274.0, "40", "17-2", "17.2", True, "South portion below wavy line, joined by parcel hook to 17.2 north."),
    (1740.0, 1945.0, "40", "17-3", "17.3", False, "Sealed NW gap under 'Sp' in Spring Hill Rd (roll 1.0 ac)."),
    (1613.0, 1942.0, "40", "18", "18", False, "Roll 1.0 ac."),
    (1330.0, 1940.0, "40", "19", "19", False, "Roll 7.3 ac."),
    (1219.0, 1864.0, "40", "20", "20", False, "Roll 0.5 ac."),
    (998.0, 1948.0, "40", "25", "25", False, "Roll 12.0 ac."),
    (700.0, 1870.0, "40", "26", "26", False, "Roll 12.0 ac."),
    (416.0, 1275.0, "40", "27", "27", False, "Roll 7.0 ac."),
    (2423.0, 188.0, "40", "28", "28", True, "Continues north onto sheet 34 (roll 18.0 ac)."),
    (1330.0, 2240.0, "40", "29", "29", False, "426'x490' triangle (roll 1.7 ac)."),
    (944.0, 1664.0, "40", "31", "31", False, "Roll 2.0 ac."),
    (1076.0, 1316.0, "40", "32", "32", False, "582.12' frontage on S Mtn Valley Hwy (roll 1.6 ac)."),
    (417.0, 280.0, "40", "33", "33", False, "Small lot east of Peavey Town Rd (roll 0.34 ac)."),
    (305.0, 667.0, "40", "34", "34", False, "Roll 2.0 ac."),
    (2227.0, 999.0, "40", "35", "35", False, "Roll 14.2 ac."),
    # --- Cross-sheet matchline lots ---
    (217.0, 100.0, "34", "11-1-1", "34-11.1.1", True, "Cross-sheet matchline parcel; continues north onto sheet 34 (Town of Montville, 12.34 ac)."),
    (371.0, 56.0, "34", "11-1-0-2", "34-11.1.0.2", True, "Cross-sheet matchline parcel; continues north onto sheet 34 (roll 4.0 ac)."),
    (228.0, 215.0, "34", "11-4", "34-11.4", False, "Cross-sheet lot on sheet 40; roll 34-11-4 (1.8 ac)."),
    (522.0, 62.0, "34", "12-3", "34-12.3", True, "215'x215' corner lot; barely touches sheet 34 (roll 1.1 ac)."),
    (688.0, 115.0, "34", "12-4-2", "34-12.4.2", True, "Continues north onto sheet 34 (roll 5.0 ac)."),
    (1050.0, 180.0, "34", "12-4-1", "34-12.4.1", True, "Continues north onto sheet 34 (roll 9.4 ac)."),
    (1151.0, 57.0, "34", "12", "34-12", True, "Cross-sheet corner tip; continues north onto sheet 34 (roll 25.06 ac)."),
    (1832.0, 52.0, "34", "13", "34-13", True, "Cross-sheet corner tip; continues north onto sheet 34 (roll 77.0 ac)."),
    (2731.0, 148.0, "34", "17", "34-17", True, "Continues north onto sheet 34 (roll 17.0 ac)."),
    (103.0, 530.0, "35", "3-1", "35-3.1", True, "West of James Lane; continues west onto sheet 35 (roll 330.0 ac)."),
    (67.0, 1085.0, "35", "3-1-2", "35-3.1.2", True, "Continues west onto sheet 41 (roll 3.78 ac, Darby)."),
    (84.0, 1195.0, "35", "3-1-1", "35-3.1.1", True, "Continues west onto sheet 41 (roll 3.78 ac, Fischer)."),
    (3455.0, 126.0, "39", "4", "39-4", True, "NE corner; continues east onto sheet 39 and north onto sheet 34 (roll 150.0 ac)."),
    (3579.0, 1204.0, "39", "4", "39-4", True, "East-edge wedge labeled '39-4->'."),
    (290.0, 1825.0, "41", "9", "41-9", True, "Continues west onto sheet 41 (48.49 ac on 41 + 39.8 ac on 40 ~ 88.3 ac vs 91.0 ac roll)."),
    (774.0, 2246.0, "45", "5", "45-5", True, "Continues south onto sheet 45 (roll 72.0 ac)."),
    (1091.0, 2295.0, "45", "4", "45-4", True, "Continues south onto sheet 45 (roll 8.19 ac)."),
    (1275.0, 2326.0, "45", "2-2", "45-2", True, "Printed '45-2'; verified on sheet 45 as 45-2-2 (roll 14.0 ac)."),
    (2538.0, 2282.0, "45", "1", "45-1", True, "Continues south onto sheet 45 (roll 55.0 ac)."),
]


def _poly_utm_acres(poly: Polygon | MultiPolygon, tf: dict) -> float:
    parts = poly.geoms if isinstance(poly, MultiPolygon) else [poly]
    total = 0.0
    for p in parts:
        ext = [G.rect_px_to_utm(SHEET, x, y, tf) for x, y in p.exterior.coords]
        hs = [[G.rect_px_to_utm(SHEET, x, y, tf) for x, y in h.coords] for h in p.interiors]
        total += abs(Polygon(ext, hs).area)
    return total / 4046.8564224


def _poly_to_rings(poly: Polygon) -> list:
    ext = [[round(float(x), 1), round(float(y), 1)] for x, y in poly.exterior.coords]
    if ext[0] != ext[-1]:
        ext.append(ext[0])
    holes = []
    for h in poly.interiors:
        hr = [[round(float(x), 1), round(float(y), 1)] for x, y in h.coords]
        if hr[0] != hr[-1]:
            hr.append(hr[0])
        holes.append(hr)
    return [ext] + holes


def _extract_faces(im: np.ndarray) -> list[Polygon]:
    H, W = im.shape
    ink = (im < INK_THRESH).astype(np.uint8)
    ink[:4, :] = 1
    ink[-4:, :] = 1
    ink[:, :4] = 1
    ink[:, -4:] = 1
    for p1, p2, th in CLOSE_STROKES:
        cv2.line(ink, p1, p2, 1, th)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink_closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k, iterations=1)
    white = (1 - ink_closed).astype(np.uint8) * 255
    contours, hier = cv2.findContours(white, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    faces = []
    if hier is None:
        return faces
    hier = hier[0]
    for idx, cnt in enumerate(contours):
        if hier[idx][3] != -1:
            continue
        if cv2.contourArea(cnt) < 250:
            continue
        approx = cv2.approxPolyDP(cnt, SIMPLIFY_EPS_PX, True)
        if len(approx) < 3:
            continue
        ring = [(float(p[0][0]), float(p[0][1])) for p in approx]
        holes = []
        ch = hier[idx][2]
        while ch != -1:
            if cv2.contourArea(contours[ch]) >= MAX_HOLE_FILL_PX:
                ha = cv2.approxPolyDP(contours[ch], SIMPLIFY_EPS_PX, True)
                if len(ha) >= 3:
                    holes.append([(float(p[0][0]), float(p[0][1])) for p in ha])
            ch = hier[ch][0]
        poly = G.clean_polygonal(Polygon(ring, holes))
        if isinstance(poly, Polygon) and poly.area >= 250:
            faces.append(poly)
        elif isinstance(poly, MultiPolygon):
            for g in poly.geoms:
                if isinstance(g, Polygon) and g.area >= 250:
                    faces.append(g)
    return faces


def _render_qa(im: np.ndarray, parcels: list[dict], exp_lots: set[str], out_png: str):
    H, W = im.shape
    sc = 0.5
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    own_pal = [(170, 225, 170), (225, 200, 165), (195, 185, 230), (165, 220, 230), (230, 220, 165), (220, 180, 220)]
    for i, p in enumerate(parcels):
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        is_own = p["owner_sheet"] == SHEET
        is_roll = is_own and (p["lot_canon"] in exp_lots)
        if is_roll:
            col = own_pal[i % len(own_pal)]
            bcol = (0, 120, 0)
        elif not is_own:
            col = (240, 210, 170)
            bcol = (180, 90, 0)
        else:
            col = (170, 200, 255)
            bcol = (0, 0, 200)
        cv2.fillPoly(overlay, [pts], col)
        for hr in p["rings"][1:]:
            hpts = np.array([[x * sc, y * sc] for x, y in hr], dtype=np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
        cv2.polylines(vis, [pts], True, bcol, 2 if "Reconstructed" in p["note"] else 1)
    blended = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    for p in parcels:
        poly = Polygon(p["rings"][0], p["rings"][1:])
        rp = poly.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        prefix = "" if p["owner_sheet"] == SHEET else f"{p['owner_sheet']}-"
        tag = f"{prefix}{p['lot_canon']} ({p['calc_acres_utm']:.1f})"
        fs = 0.33 if poly.area < 12000 else 0.40
        cv2.putText(blended, tag, (max(2, cx - 24), max(10, cy + 3)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(2, cx - 24), max(10, cy + 3)), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 120), 1, cv2.LINE_AA)
    cv2.imwrite(out_png, blended)


def build_verified():
    tf = G.load_mosaic_transform()
    im = cv2.imread(C.rect_path(SHEET), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(C.rect_path(SHEET))
    faces = _extract_faces(im)
    tree = STRtree(faces)

    # First reserve EXACT_POLYS so they override any text-clipped face fragments
    exact_union = unary_union([Polygon(e["ring"]) for e in EXACT_POLYS])
    grouped: dict[tuple[str, str], list[tuple[Polygon, str, bool, str]]] = {}
    for e in EXACT_POLYS:
        key = (e["owner_sheet"], e["lot_canon"])
        grouped.setdefault(key, []).append((Polygon(e["ring"]), e["lot_raw"], e["is_partial"], e["note"]))

    used_face_idxs: dict[int, tuple[str, str]] = {}
    for x, y, osh, lc, lraw, is_p, note in PROBE_LABELS:
        pt = Point(x, y)
        hits = [int(h) for h in tree.query(pt) if faces[int(h)].contains(pt)]
        if not hits:
            raise RuntimeError(f"Probe ({x},{y}) for {osh}-{lc} hit NO face!")
        fidx = min(hits, key=lambda i: faces[i].area)
        if fidx in used_face_idxs and used_face_idxs[fidx] != (osh, lc):
            raise RuntimeError(
                f"LEAK: probe ({x},{y}) for {osh}-{lc} shares face #{fidx} (area={faces[fidx].area:.0f}) "
                f"with {used_face_idxs[fidx]}!"
            )
        used_face_idxs[fidx] = (osh, lc)
        g = faces[fidx]
        if g.intersects(exact_union):
            g = g.difference(exact_union)
            if not g.is_valid:
                g = make_valid(g)
            if isinstance(g, MultiPolygon):
                g = max(g.geoms, key=lambda p: p.area)
        if isinstance(g, Polygon) and g.area >= 200:
            grouped.setdefault((osh, lc), []).append((g, lraw, is_p, note))

    parcels = []
    check_geoms_utm = []
    for (osh, lc), parts in sorted(grouped.items(), key=lambda kv: (0 if kv[0][0] == SHEET else 1, kv[0][0], kv[0][1])):
        u = unary_union([p[0] for p in parts])
        if not u.is_valid:
            u = make_valid(u)
        lraw = parts[0][1]
        is_p = any(p[2] for p in parts)
        notes = []
        for _, _, _, nt in parts:
            if nt and nt not in notes:
                notes.append(nt)
        note_str = " ".join(notes)
        sub_polys = list(u.geoms) if isinstance(u, MultiPolygon) else [u]
        sub_polys = [p for p in sub_polys if isinstance(p, Polygon) and p.area >= 200]
        if not sub_polys:
            continue
        # If parcel-hook union yielded separate disconnected polygons (across wavy line / road),
        # emit each piece sharing (owner_sheet, lot_canon) so clip_merge dissolves them cleanly.
        total_utm = round(sum(_poly_utm_acres(p, tf) for p in sub_polys), 3)
        for sp in sub_polys:
            sp_utm = Polygon(
                [G.rect_px_to_utm(SHEET, px, py, tf) for px, py in sp.exterior.coords],
                [[G.rect_px_to_utm(SHEET, px, py, tf) for px, py in h.coords] for h in sp.interiors],
            )
            if not sp_utm.is_valid:
                sp_utm = make_valid(sp_utm)
            assert sp_utm.is_valid and sp_utm.area > 0, f"Invalid UTM geom for {osh}-{lc}"
            check_geoms_utm.append((f"{osh}-{lc}", sp_utm))
            parcels.append({
                "owner_sheet": osh,
                "lot_canon": lc,
                "lot_raw": lraw,
                "map_acres": None,
                "calc_acres_utm": round(sp_utm.area / 4046.8564224, 3),
                "is_partial": is_p,
                "note": note_str + (f" [total_sheet_ac={total_utm:.3f}]" if len(sub_polys) > 1 else ""),
                "rings": _poly_to_rings(sp),
            })

    # Verify 0 internal overlaps > 1.0 m^2
    overlaps = []
    utree = STRtree([g for _, g in check_geoms_utm])
    for i, (lbl_i, gi) in enumerate(check_geoms_utm):
        for h in utree.query(gi):
            j = int(h)
            if j <= i:
                continue
            lbl_j, gj = check_geoms_utm[j]
            inter = gi.intersection(gj)
            if inter.area > 1.0:
                overlaps.append((lbl_i, lbl_j, round(inter.area, 2)))
    if overlaps:
        print(f"WARNING overlaps on sheet {SHEET}:", overlaps[:20])

    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    exp_lots = set(exp["lots"].keys())
    own_lots = {p["lot_canon"] for p in parcels if p["owner_sheet"] == SHEET}
    missing = sorted(exp_lots - own_lots)
    extra = sorted(own_lots - exp_lots)

    out = {
        "sheet": SHEET,
        "map_num": C.SHEETS[SHEET]["map_num"],
        "map_code": C.SHEETS[SHEET]["map_code"],
        "parcels": parcels,
    }
    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    _render_qa(im, parcels, exp_lots, out_png)

    print(f"Sheet {SHEET}: wrote {len(parcels)} parcel polygons ({len(own_lots)}/{len(exp_lots)} roll lots mapped)")
    print(f"  overlaps > 1 m2: {len(overlaps)}")
    print(f"  missing roll lots ({len(missing)}): {missing}")
    print(f"  extra own lots ({len(extra)}): {extra}")
    # Print area checks for own roll lots
    by_lot_ac: dict[str, float] = {}
    for p in parcels:
        if p["owner_sheet"] == SHEET:
            by_lot_ac[p["lot_canon"]] = by_lot_ac.get(p["lot_canon"], 0.0) + p["calc_acres_utm"]
    for lc in sorted(own_lots):
        tac = exp["lots"][lc][0]["taxacres"] if lc in exp["lots"] else None
        cac = by_lot_ac[lc]
        flag = ""
        if tac and tac > 0:
            ratio = cac / tac
            if ratio < 0.7 or ratio > 1.3:
                flag = f" [ratio={ratio:.2f}]"
        print(f"  40-{lc:8s} calc={cac:6.3f} tax={str(tac):6s}{flag}")


if __name__ == "__main__":
    build_verified()
