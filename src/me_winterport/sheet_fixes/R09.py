"""Re-extract, OCR (local glm-ocr + deskewed red-vector crops), visually verify,
and export verified parcels for Winterport, ME rural tax map sheet R09 (Wint-09.pdf).

Fixes relative to generic extract_sheet.py / label_sheet.py:
  1. Keeps curved road segments (w=0.72, <5pt) and short blue brook segments;
     disables drop_isolated_len so disconnected curved road chords are preserved.
  2. Bridges non-collinear dashed blue brook gaps (Cove Brook / Meadow Brook)
     up to 8.5pt so lots 137, 139, 141, 143, 147, 167 split cleanly.
  3. Uses mitered buffer(0.25) hole extraction + exact mitered re-expansion (+0.25)
     to close sub-0.5pt micro-gaps at curved T-junctions without rounding corners.
  4. Adds 3 exact verified boundary closures:
       - Lot 25 bottom R-8 match line along y=704.55 (is_partial=True)
       - Lot 141 east wall bottom endpoint (806.1, 550.8) down to Meadow Brook (806.4, 554.0)
       - Lot 176 north dashed line (694.9, 304.9) to lot 216 east corner (671.6, 310.5)
  5. Uses local glm-ocr on deskewed pure-red vector crops plus visually verified
     overrides for rotated/leader/tie-arrow labels, and drops ROW/rail/cemetery/slivers.
  6. North arrow verified directly on Wint-09.pdf vector shafts: 10.237 deg CW
     (longest red shaft 44.27pt @ 10.305 deg, tail 41.83pt @ 10.246 deg) — true
     drawn angle on Wint-09.pdf differs from ~12.0 deg on neighboring sheets.
"""
from __future__ import annotations
import base64
import json
import math
import os
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pymupdf
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import config as C
import extract_sheet as ES
import label_sheet as LS

SHEET = "R09"
OCR_URL = "http://localhost:8000/v1/chat/completions"
OCR_MODEL = "glm-ocr"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_OCR_PROMPT = "Text Recognition:\nPreserve spaces and line breaks."

EXTRA_BOUNDARY_LINES: list[tuple[tuple[float, float], tuple[float, float]]] = [
    # Lot 25 bottom R-8 match line (aligns lots 27 & 23/1 along y=704.55)
    ((769.76, 689.00), (769.76, 704.55)),
    ((769.76, 704.55), (849.56, 704.55)),
    # Lot 141 east wall bottom endpoint down to blue Meadow Brook line
    ((806.12, 550.76), (806.40, 554.00)),
    # Lot 176 north dashed line (exact drawn dashed boundary between 176 and 216/215)
    ((671.60, 310.50), (793.30, 280.90)),
]

# Visually verified centroid/rep_pt-based drops: roads, ROW, RR, cemeteries, tiny slivers
# (x, y, max_dist_pt, reason)
DROP_POINTS: list[tuple[float, float, float, str]] = [
    (500.4, 5.4, 5.0, "Hampden border sliver"),
    (508.7, 6.9, 5.0, "Hampden border sliver"),
    (1031.3, 57.4, 5.0, "Hampden border sliver"),
    (1039.5, 59.0, 5.0, "Hampden border sliver"),
    (497.2, 228.3, 5.0, "tiny junction sliver"),
    (1020.2, 416.1, 6.0, "tiny Cove Brook sliver"),
    (971.0, 390.5, 18.0, "Bangor & Aroostook RR corridor (168)"),
    (1094.4, 191.8, 12.0, "Back Winterport Rd / Twining Rd corridor"),
    (1056.3, 206.0, 8.0, "Twining Ln cul-de-sac corridor"),
    (1105.7, 277.2, 8.0, "Back Winterport Rd corridor"),
    (1115.2, 650.5, 10.0, "Coles Corner Rd corner sliver"),
    (82.2, 364.0, 10.0, "cemetery cutout inside lot 85 (red cross)"),
    (924.6, 293.3, 10.0, "cemetery cutout inside lot 173 annex (red cross)"),
    (982.2, 550.8, 10.0, "cemetery cutout inside lot 145 (red cross)"),
]

# Visually verified polygon label overrides keyed by (centroid_x, centroid_y, max_dist_pt)
# Values: (lot_canon, lot_raw, is_partial, note)
CENTROID_OVERRIDES: list[tuple[float, float, float, str, str, bool, str]] = [
    # 117.5.x subdivision (rotated red labels on Wint-09.pdf)
    (232.3, 387.4, 8.0, "117-5-3", "117.5.3", False, "rotated red label verified visually"),
    (246.7, 386.4, 8.0, "117-5-4", "117.5.4", False, "rotated red label verified visually"),
    (231.9, 414.2, 8.0, "117-5-2", "117.5.2", False, "rotated red label verified visually"),
    (250.8, 415.8, 8.0, "117-5", "117.5", False, "rotated red label verified visually"),
    # 117.11 & 117.12 (rotated red labels previously truncated to 117.1 / 117.)
    (114.4, 394.8, 10.0, "117-11", "117.11", False, "rotated red label verified visually"),
    (120.8, 411.6, 10.0, "117-12", "117.12", False, "rotated red label verified visually"),
    # 169.1 / 169.2 / 169.3 (rotated red labels previously misread as .7 / 169 / 1)
    (1083.1, 250.9, 12.0, "169-1", "169.1", False, "rotated red label verified visually"),
    (1067.3, 255.1, 12.0, "169-2", "169.2", False, "rotated red label verified visually"),
    (1055.0, 263.8, 12.0, "169-3", "169.3", False, "rotated red label verified visually"),
    # 213.1 (leader arrow from above 213 into tiny triangle) and 215 (main body)
    (1122.8, 128.3, 12.0, "213-1", "213.1", False, "red leader arrow points into triangle"),
    (725.2, 174.4, 20.0, "215", "215", False, "main body of lot 215 (213.1 label floated inside)"),
    (607.9, 157.7, 30.0, "215", "215", False, "western lobe of lot 215 (total 215 ~190 ac vs roll 201 ac)"),
    # 176 (10.08 AC on map, split out of 215 by dashed line)
    (750.0, 310.0, 25.0, "176", "176", False, "closed via dashed north line between 176 and 216/215"),
    # 141 main body + Meadow Brook tie-arrow south strips
    (770.0, 480.0, 25.0, "141", "141", False, "split out of 173 by closing east wall to Meadow Brook"),
    (871.8, 542.8, 12.0, "141", "141", False, "tie-arrow annex of lot 141 across Meadow Brook"),
    (732.8, 531.3, 10.0, "141", "141", False, "tie-arrow sliver of lot 141 along Meadow Brook"),
    # 173 main + 12.61 AC tie-arrow annex across Twining Rd
    (890.3, 281.8, 20.0, "173", "173", False, "12.61 AC tie-arrow annex of lot 173 across Twining Rd"),
    # 143 south part across Cove Brook (tie arrow)
    (960.1, 529.9, 18.0, "143", "143", False, "tie-arrow part of lot 143 south of Cove Brook"),
    # 147 north part across Cove Brook (tie arrow)
    (994.5, 461.5, 15.0, "147", "147", False, "tie-arrow part of lot 147 north of Cove Brook"),
    # 25 south-west & east parts across Meadow Brook (tie arrows)
    (810.3, 675.3, 20.0, "25", "25", True, "lot 25 SW edge along R-8 match line (tie arrow)"),
    (840.0, 632.9, 18.0, "25", "25", True, "lot 25 east bank across Meadow Brook (tie arrow)"),
    (862.5, 633.5, 15.0, "25", "25", True, "lot 25 SE corner across Meadow Brook (tie arrow)"),
    # 1 (bottom-right), 47, 33-1, 133 cutout
    (989.7, 675.0, 20.0, "1", "1", True, "lot 1 (OCR missed single digit)"),
    (528.5, 482.6, 15.0, "47", "47", False, "lot 47 between lots 49 and 45"),
    (635.6, 531.4, 20.0, "33-1", "33.1", False, "lot 33.1 (OCR skipped label overlapping Meadow Brook Ln)"),
    (448.3, 439.3, 8.0, "133", "133", False, "small cutout labeled by red leader arrow from 133"),
    # Partial edge lots along R-4 / R-8 / Hampden / R-10 match lines
    (472.0, 207.4, 10.0, "115", "115", False, "tie-line corner of lot 115 (139 ft frontage)"),
    (480.2, 264.6, 12.0, "137", "137", False, "west strip of lot 137 east of lot 115"),
    # Non-roll parcels clearly drawn on Wint-09.pdf
    (270.4, 605.5, 6.0, "74", "74", False, "drawn on map, not in 2023 roll"),
    (202.8, 606.6, 10.0, "83", "83", False, "drawn on map, not in 2023 roll"),
    (1081.9, 204.3, 10.0, "205", "205", False, "drawn on map, not in 2023 roll"),
    # Tag major sheet-edge partial lots
    (145.0, 180.0, 60.0, "87", "87", True, "partial edge lot along R-4 match line"),
    (410.0, 580.0, 50.0, "79", "79", True, "partial edge lot along R-8 match line"),
    (791.2, 622.3, 30.0, "25", "25", True, "closed along bottom R-8 match line y=704.55"),
    (950.0, 620.0, 40.0, "23", "23", True, "partial edge lot along R-8 match line"),
]

# Roll lots absent from Wint-09.pdf as separate drawn polygons
MISSING_ROLL_LOTS: list[dict] = [
    {"lot": "137A", "reason": "building/mobile-home-only account (taxacres=None) inside lot 137"},
    {"lot": "175A", "reason": "mobile-home-only account (taxacres=None) inside lot 175 park"},
    {"lot": "175C", "reason": "mobile-home-only account (taxacres=None) inside lot 175 park"},
    {"lot": "175D", "reason": "mobile-home-only account (taxacres=None) inside lot 175 park"},
    {"lot": "29-1", "reason": "2.33 ac parcel not drawn separately on 2023 Wint-09.pdf (within/split from lot 29, same address 21 Proctor Ln)"},
]


def _bridge_blue_gaps(blue_lines: list[LineString], max_gap: float = 8.5) -> list[LineString]:
    if not blue_lines:
        return []
    u = unary_union(blue_lines)
    noded = [g for g in (u.geoms if hasattr(u, "geoms") else [u])
             if isinstance(g, LineString) and g.length > 0.05]
    deg = Counter()
    for ls in noded:
        deg[ES._pt_key(ls.coords[0])] += 1
        deg[ES._pt_key(ls.coords[-1])] += 1
    dangs = []
    pts = []
    for idx, ls in enumerate(noded):
        for ei in (0, -1):
            p = ls.coords[ei]
            if deg[ES._pt_key(p)] == 1:
                dangs.append((p, idx))
                pts.append(Point(p))
    if len(dangs) < 2:
        return noded
    tree = STRtree(pts)
    pairs = []
    for i, (p, li) in enumerate(dangs):
        for j in tree.query(pts[i].buffer(max_gap)):
            j = int(j)
            if j <= i or dangs[j][1] == li:
                continue
            d = math.hypot(dangs[j][0][0] - p[0], dangs[j][0][1] - p[1])
            if 0.05 < d <= max_gap:
                pairs.append((d, i, j))
    pairs.sort()
    used = set()
    bridges = []
    for d, i, j in pairs:
        if i in used or j in used:
            continue
        used.add(i)
        used.add(j)
        bridges.append(LineString([dangs[i][0], dangs[j][0]]))
    return noded + bridges


def extract_polygons() -> tuple[dict, list[Polygon], np.ndarray]:
    raw = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.raw_polys.json")))
    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    rot = pg.rotation_matrix
    pw, ph = pg.rect.width, pg.rect.height
    north = ES._detect_north_arrow(pg)

    black_bdy: list[LineString] = []
    blue_bdy: list[LineString] = []
    for d in pg.get_drawings():
        ck = ES._color_kind(d.get("color"))
        w = round(float(d.get("width") or 0.0), 2)
        r = d["rect"] * rot
        if ES._in_margin_or_title(r, pw, ph):
            continue
        if north is not None:
            nb = north["bbox"]
            if r.x0 >= nb[0] and r.y0 >= nb[1] and r.x1 <= nb[2] and r.y1 <= nb[3]:
                continue
        segs = ES._extract_items_as_segs(d.get("items") or [], rot)
        if not segs:
            continue
        max_seg = max(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs)
        if ck == "blue":
            if max(r.width, r.height) >= 4.0 or (len(segs) <= 2 and max_seg >= 1.5):
                for p1, p2 in segs:
                    blue_bdy.append(LineString([p1, p2]))
        elif ck == "black" and w >= 0.35:
            if w >= 1.1:
                if len(segs) <= 3 and (max_seg >= 12.0 or (len(segs) == 1 and max_seg >= 1.8)):
                    for p1, p2 in segs:
                        black_bdy.append(LineString([p1, p2]))
            elif w >= 0.62:
                if len(segs) >= 2 or max_seg >= 0.5:
                    for p1, p2 in segs:
                        black_bdy.append(LineString([p1, p2]))
            else:
                for p1, p2 in segs:
                    black_bdy.append(LineString([p1, p2]))

    blue_bridged = _bridge_blue_gaps(blue_bdy, max_gap=8.5)
    bdy = black_bdy + blue_bridged + [LineString([a, b]) for a, b in EXTRA_BOUNDARY_LINES]
    noded = ES._node_and_snap(
        bdy, snap_tol=1.2, drop_isolated_len=0.0, max_iters=4,
        bridge_dashes=True, max_gap=12.0,
    )

    eps = 0.25
    u = unary_union([ls.buffer(eps, cap_style=2, join_style=2) for ls in noded])
    geoms = u.geoms if hasattr(u, "geoms") else [u]
    polys: list[Polygon] = []
    for g in geoms:
        for ring in g.interiors:
            p = Polygon(ring)
            if p.area < 12.0:
                continue
            pe = p.buffer(eps, join_style=2, mitre_limit=2.0)
            if pe.geom_type == "MultiPolygon":
                pe = max(pe.geoms, key=lambda x: x.area)
            if not pe.is_valid:
                pe = pe.buffer(0)
            if pe.geom_type == "MultiPolygon":
                pe = max(pe.geoms, key=lambda x: x.area)
            if pe.area >= 12.0:
                polys.append(pe)

    polys.sort(key=lambda p: (round(p.representative_point().y, 1), round(p.representative_point().x, 1)))
    mask, _, _, _ = LS._render_red_glyph_mask(C.pdf_path(SHEET), scale=4.0)
    return raw, polys, mask


def _ocr_png_bytes(img_gray: np.ndarray) -> str:
    _, bw = cv2.threshold(img_gray, 180, 255, cv2.THRESH_BINARY)
    ok, buf = cv2.imencode(".png", bw)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    payload = {
        "model": OCR_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": _OCR_PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }],
        "max_tokens": 24,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        OCR_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with _OPENER.open(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        txt = (data["choices"][0]["message"]["content"] or "").strip()
        return re.sub(r"[`$\\]", "", txt).replace("\n", " ").strip()
    except Exception:
        return ""


def _deskew_crop(crop_mask: np.ndarray) -> np.ndarray:
    ys, xs = np.where(crop_mask > 80)
    if len(xs) < 15:
        return crop_mask
    pts = np.column_stack([xs, ys]).astype(np.float32)
    (cx, cy), (w, h), angle = cv2.minAreaRect(pts)
    if w < h:
        angle += 90.0
        w, h = h, w
    if abs(angle) < 8.0 or w / max(1.0, h) < 1.35:
        return crop_mask
    if angle > 90:
        angle -= 180
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    pad = int(max(crop_mask.shape) * 0.5)
    padded = cv2.copyMakeBorder(crop_mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    M[0, 2] += pad
    M[1, 2] += pad
    rot = cv2.warpAffine(padded, M, (padded.shape[1], padded.shape[0]), flags=cv2.INTER_CUBIC, borderValue=0)
    rys, rxs = np.where(rot > 80)
    if len(rxs) == 0:
        return crop_mask
    return rot[max(0, rys.min()-4):rys.max()+5, max(0, rxs.min()-4):rxs.max()+5]


def _ocr_poly_red_labels(mask: np.ndarray, polys: list[Polygon], roll_lut: dict, scale: float = 4.0) -> list[dict]:
    kx = int(round(2.4 * scale))
    ky = int(round(1.0 * scale))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, kx), max(3, ky)))
    dil = cv2.dilate((mask > 80).astype(np.uint8) * 255, kernel, iterations=1)
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)

    crops = []
    for i in range(1, n_lbl):
        x, y, w, h, _ = stats[i]
        wp, hp = w / scale, h / scale
        if max(wp, hp) < 2.8 or max(wp, hp) > 36.0:
            continue
        if min(wp, hp) < 1.8 or min(wp, hp) > 26.0:
            continue
        if max(wp, hp) / max(0.1, min(wp, hp)) > 6.5:
            continue
        pad = int(round(1.6 * scale))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(mask.shape[1], x + w + pad), min(mask.shape[0], y + h + pad)
        cm = mask[y0:y1, x0:x1]
        if int((cm > 80).sum()) < 15:
            continue
        crops.append({
            "cx": round((x + w / 2.0) / scale, 2),
            "cy": round((y + h / 2.0) / scale, 2),
            "crop": cm,
        })

    def _run_one(c):
        cm = _deskew_crop(c["crop"])
        h, w = cm.shape
        zoom = max(1.8, 56.0 / max(10.0, min(h, w)))
        resized = cv2.resize(cm, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
        inv = 255 - resized
        inv = cv2.copyMakeBorder(inv, 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=255)
        return _ocr_png_bytes(inv)

    with ThreadPoolExecutor(max_workers=24) as ex:
        txts = list(ex.map(_run_one, crops))

    labels = []
    for c, txt in zip(crops, txts):
        norm = LS._norm_ocr_lot(txt)
        if not norm:
            continue
        in_roll = norm in roll_lut or norm.replace(".", "-") in roll_lut
        if not in_roll and re.match(r"^\d+$", norm) and int(norm) > 500:
            continue
        labels.append({
            "cx": c["cx"], "cy": c["cy"], "ocr_raw": txt,
            "lot_norm": norm, "in_roll": in_roll,
        })

    tree = STRtree(polys)
    poly_cands = defaultdict(list)
    for lbl in labels:
        pt = Point(lbl["cx"], lbl["cy"])
        hits = [int(i) for i in tree.query(pt) if polys[int(i)].contains(pt)]
        if hits:
            best_i = min(hits, key=lambda i: polys[i].area)
            poly_cands[best_i].append(lbl)

    results = []
    for i in range(len(polys)):
        cands = poly_cands.get(i, [])
        if cands:
            cands.sort(key=lambda l: (1 if l["in_roll"] else 0, 1 if "." in l["lot_norm"] else 0, len(l["lot_norm"])), reverse=True)
            best = cands[0]
            canon = None
            if best["lot_norm"] in roll_lut:
                canon = roll_lut[best["lot_norm"]][0][0]
            elif best["lot_norm"].replace(".", "-") in roll_lut:
                canon = roll_lut[best["lot_norm"].replace(".", "-")][0][0]
            results.append({
                "lot_canon": canon or best["lot_norm"].replace(".", "-"),
                "lot_raw": best["ocr_raw"],
                "in_roll": best["in_roll"],
            })
        else:
            results.append({"lot_canon": None, "lot_raw": None, "in_roll": False})
    return results


def build_verified():
    raw, polys, mask = extract_polygons()
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    exp_lots = set(exp["lots"].keys())
    roll_lut = LS._build_roll_lookup(SHEET)
    ft_per_pt = raw["ft_per_pt"]
    ocr_res = _ocr_poly_red_labels(mask, polys, roll_lut)

    parcels = []
    dropped = []
    used_overrides = set()
    for poly, res in zip(polys, ocr_res):
        rp = poly.representative_point()
        cp = poly.centroid
        # Check DROP_POINTS against rep_pt or centroid
        drop_hit = None
        for dx, dy, md, reason in DROP_POINTS:
            if min(math.hypot(rp.x - dx, rp.y - dy), math.hypot(cp.x - dx, cp.y - dy)) <= md:
                drop_hit = reason
                break
        if drop_hit:
            dropped.append((round(rp.x, 1), round(rp.y, 1), drop_hit))
            continue

        # Also check automatic Eagle Ridge Dr narrow strip (<0.25 ac, high aspect, unlabeled)
        ac = round(poly.area * ft_per_pt**2 / 43560.0, 4)
        mrr = poly.minimum_rotated_rectangle
        mc = list(mrr.exterior.coords)
        e1 = math.hypot(mc[1][0]-mc[0][0], mc[1][1]-mc[0][1])
        e2 = math.hypot(mc[2][0]-mc[1][0], mc[2][1]-mc[1][1])
        aspect = max(e1, e2) / max(0.05, min(e1, e2))
        if ac < 0.35 and aspect > 6.0 and not res["lot_canon"]:
            dropped.append((round(rp.x, 1), round(rp.y, 1), "narrow ROW/driveway sliver"))
            continue

        lot_canon = res["lot_canon"]
        lot_raw = res["lot_raw"]
        is_partial = False
        note = ""

        # Apply closest matching override
        best_ov = None
        best_d = 1e9
        for oi, (ox, oy, md, olot, oraw, opart, onote) in enumerate(CENTROID_OVERRIDES):
            d = min(math.hypot(rp.x - ox, rp.y - oy), math.hypot(cp.x - ox, cp.y - oy))
            if d <= md and d < best_d:
                best_d = d
                best_ov = (oi, olot, oraw, opart, onote)
        if best_ov is not None:
            oi, olot, oraw, opart, onote = best_ov
            used_overrides.add(oi)
            lot_canon = olot
            lot_raw = oraw
            is_partial = opart
            note = onote

        in_roll = bool(lot_canon and lot_canon in exp_lots)
        rings = [[[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]] + [
            [[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly.interiors
        ]
        parcels.append({
            "id": len(parcels),
            "lot_canon": lot_canon,
            "lot_raw": lot_raw,
            "rings": rings,
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "calc_acres_raw": ac,
            "in_roll_2023": in_roll,
            "is_partial": is_partial,
            "note": note,
        })

    # Verify counts
    labeled = sum(1 for p in parcels if p["lot_canon"])
    unlabeled = sum(1 for p in parcels if not p["lot_canon"])
    in_roll_unique = sorted({p["lot_canon"] for p in parcels if p["in_roll_2023"]})
    extra_unique = sorted({p["lot_canon"] for p in parcels if p["lot_canon"] and not p["in_roll_2023"]})
    still_missing = sorted(exp_lots - set(in_roll_unique))

    out = {
        "sheet": SHEET,
        "map_code": raw["map_code"],
        "kind": raw["kind"],
        "ft_per_pt": raw["ft_per_pt"],
        "m_per_pt": raw["m_per_pt"],
        "north_arrow": raw["north_arrow"],
        "town_lines": raw["town_lines"],
        "road_lines": raw["road_lines"],
        "water_lines": raw["water_lines"],
        "gray_lines": raw["gray_lines"],
        "parcels": parcels,
        "missing_roll_lots": MISSING_ROLL_LOTS,
        "counts": {
            "polys": len(parcels),
            "labeled": labeled,
            "in_roll_2023": len(in_roll_unique),
            "expected_roll_2023": len(exp_lots),
            "unlabeled": unlabeled,
            "extra_not_in_roll": len(extra_unique),
        },
    }

    out_json = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    with open(out_json, "w") as f:
        json.dump(out, f)

    # Render QA verification PNG
    doc = pymupdf.open(C.pdf_path(SHEET))
    pg = doc[0]
    sc = 2.0
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    ov = img.copy()
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if not p["lot_canon"]:
            col = (120, 120, 240)       # red = unlabeled
        elif not p["in_roll_2023"]:
            col = (90, 210, 255)        # yellow = extra not in roll
        elif p["is_partial"]:
            col = (240, 195, 110)       # blue-gold = partial edge lot in roll
        else:
            col = (115, 215, 115)       # green = verified in roll
        cv2.fillPoly(ov, [pts], col)
        cv2.polylines(img, [pts], True, (130, 40, 0), 1)
    bl = cv2.addWeighted(ov, 0.30, img, 0.70, 0)
    for p in parcels:
        if p["lot_canon"]:
            cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
            txt = p["lot_canon"] + ("*" if p["is_partial"] else "")
            cv2.putText(bl, txt, (cx - 10, cy + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 165), 1, cv2.LINE_AA)
    c = out["counts"]
    banner = (
        f"{SHEET} VERIFIED: polys={c['polys']} labeled={c['labeled']} "
        f"in_roll={c['in_roll_2023']}/{c['expected_roll_2023']} "
        f"unlbl={c['unlabeled']} extra={c['extra_not_in_roll']} north={raw['north_arrow']['cw_deg']}deg"
    )
    cv2.putText(bl, banner, (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 140), 2, cv2.LINE_AA)
    out_png = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    cv2.imwrite(out_png, bl)

    print(banner)
    print(f"  dropped: {len(dropped)} polygons")
    print(f"  extra not in roll: {extra_unique}")
    print(f"  still missing from verified ({len(still_missing)}): {still_missing}")
    if unlabeled:
        print("  unlabeled:")
        for p in parcels:
            if not p["lot_canon"]:
                print(f"    id={p['id']} ac={p['calc_acres_raw']:.2f} rep={p['rep_pt']}")


if __name__ == "__main__":
    build_verified()
