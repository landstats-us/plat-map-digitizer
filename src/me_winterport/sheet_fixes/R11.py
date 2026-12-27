"""Re-extract, OCR (local glm-ocr + deskewed red-vector crops), visually verify,
and export verified parcels for Winterport, ME rural tax map sheet R11 (Wint-11.pdf).

Fixes relative to generic extract_sheet.py / label_sheet.py:
  1. Gray w=0.48 lines >= 12pt on Wint-11.pdf are REAL parcel boundaries (lots
     53, 55, 65, 67, 69), NOT an urban inset ghost layer. Pond-hatching gray
     lines are shorter/dense and excluded.
  2. Curved road segments (w=0.72, <5pt) and short blue Penobscot River
     shoreline dashes (3-5pt) were previously dropped, and drop_isolated_len=12
     deleted short curved road edges.
  3. Non-collinear blue shoreline/brook gaps are bridged blue-to-blue up to 8.5pt
     so waterfront lots 231-265 close cleanly along the Penobscot River.
  4. Mitered buffer(0.25) hole extraction + exact mitered re-expansion (+0.25)
     closes sub-0.5pt micro-gaps without rounding parcel corners.
  5. Explicit verified match-line and divider closures for partial edge lots
     along R-10 (1, 3, 187, 185.1) and R-12 (103, 261, 263, 265).
  6. Local glm-ocr on deskewed pure-red vector crops + visually verified overrides,
     dropping road ROW corridors, pond cutouts, and tiny brook/border slivers.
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

SHEET = "R11"
OCR_URL = "http://localhost:8000/v1/chat/completions"
OCR_MODEL = "glm-ocr"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_OCR_PROMPT = "Text Recognition:\nPreserve spaces and line breaks."

def _in_margin_r11(r: pymupdf.Rect, pw: float, ph: float) -> bool:
    """Same as extract_sheet._in_margin_or_title except legend strip starts at x=640
    so real parcels 103, 261, 263, 265 (x=508..623, y=725..788) are preserved!"""
    if r.y0 > 690 and r.x0 > 880:
        return True
    if r.y0 > 725 and 640 < r.x0 < 880:
        return True
    if r.y0 > 710 and r.x1 < 440:
        return True
    if (r.x0 < 25 or r.x1 > pw - 25) and (r.y0 < 25 or r.y1 > ph - 25) and max(r.width, r.height) < 60:
        return True
    return False


# Exact sheet-edge match-line closures verified on Wint-11.pdf
EXTRA_BOUNDARY_LINES: list[tuple[tuple[float, float], tuple[float, float]]] = [
    # Top R-10 match line closing lots 3 & 1 along y=2.0
    ((177.3, 2.0), (367.3, 2.0)),
    ((367.3, 2.0), (367.3, 12.2)),
    # Top R-10 match line closing lots 187 & 185.1
    ((553.9, 36.7), (528.0, 2.0)),
    ((528.0, 2.0), (597.0, 2.0)),
    # Bottom R-12 match line closing Main St ROW & lot 265 south edge
    ((557.6, 774.0), (568.4, 770.0)),
    ((568.4, 770.0), (607.5, 788.6)),
]

# Visually verified road ROW, pond, and tiny sliver drops: (x, y, max_dist_pt, reason)
DROP_POINTS: list[tuple[float, float, float, str]] = [
    (608.3, 64.6, 10.0, "Souder Station Ln / access corridor"),
    (679.7, 103.2, 10.0, "brook/ROW strip east of lot 181"),
    (707.7, 138.4, 10.0, "North Main St corridor"),
    (600.9, 658.8, 10.0, "Hamor Ln corridor"),
    (573.2, 600.7, 8.0, "pond/wetland cutout inside lot 111.4"),
    (548.8, 708.0, 12.0, "Main St corridor"),
    (769.1, 325.8, 6.0, "tiny ROW sliver"),
    (793.3, 331.8, 6.0, "tiny brook sliver"),
    (809.3, 338.3, 6.0, "tiny brook sliver"),
    (843.4, 340.3, 6.0, "tiny brook sliver"),
    (859.6, 475.5, 5.0, "tiny pond sliver"),
    (860.0, 478.6, 5.0, "tiny pond sliver"),
    (861.5, 480.1, 5.0, "tiny pond sliver"),
    (863.1, 481.4, 5.0, "tiny pond sliver"),
    (856.8, 509.9, 2.0, "tiny pond sliver"),
    (589.8, 778.9, 6.0, "R-12 edge triangle south of lot 265"),
    (761.8, 528.4, 5.0, "tiny brook sliver"),
    (757.3, 534.5, 5.0, "tiny brook sliver"),
    (960.0, 550.8, 5.0, "tiny Penobscot River sliver"),
    (957.4, 559.0, 5.0, "tiny Penobscot River sliver"),
    (951.0, 565.1, 5.0, "tiny Penobscot River sliver"),
    (928.0, 600.3, 5.0, "tiny Penobscot River sliver"),
    (932.0, 601.6, 5.0, "tiny Penobscot River sliver"),
    (670.7, 560.5, 5.0, "tiny pond/marsh sliver"),
    (673.4, 560.9, 5.0, "tiny pond/marsh sliver"),
    (675.4, 561.8, 5.0, "tiny pond/marsh sliver"),
    (677.0, 563.1, 5.0, "tiny pond/marsh sliver"),
    (682.6, 563.3, 5.0, "tiny pond/marsh sliver"),
    (688.7, 563.4, 5.0, "tiny pond/marsh sliver"),
    (678.4, 564.6, 5.0, "tiny pond/marsh sliver"),
    (606.1, 703.9, 5.0, "tiny brook sliver"),
    (620.3, 709.1, 5.0, "tiny brook sliver"),
    (622.9, 715.0, 5.0, "tiny brook sliver"),
    (1162.8, 244.1, 5.0, "tiny edge sliver"),
    (318.8, 365.5, 6.0, "tiny pipeline/brook sliver"),
    (297.3, 392.1, 6.0, "tiny pipeline/brook sliver"),
    (279.7, 510.6, 6.0, "tiny pipeline/brook sliver"),
    (481.2, 670.0, 8.0, "tiny brook/edge sliver"),
]

# Visually verified label overrides: (x, y, max_dist_pt, lot_canon, lot_raw, is_partial, note)
CENTROID_OVERRIDES: list[tuple[float, float, float, str, str, bool, str]] = [
    # Partial edge lots along R-10 / R-12
    (309.0, 45.3, 30.0, "1", "1", True, "closed along top R-10 match line y=2.0"),
    (210.0, 70.0, 30.0, "3", "3", True, "closed along top R-10 match line y=2.0"),
    (550.0, 40.0, 20.0, "187", "187", True, "partial edge lot along R-10 match line"),
    (580.0, 20.0, 15.0, "185-1", "185.1", True, "partial edge lot along R-10 match line"),
    # 183.1 on map == 184 (2.20 ac) in 2023 roll
    (657.5, 37.4, 15.0, "184", "183.1", False, "printed as 183.1 (2.2 AC) on Wint-11.pdf; roll key is 184 (2.20 ac)"),
    # 151 (main) & 151T (100x100 cell tower square inside 151)
    (544.7, 337.3, 12.0, "151T", "151T", False, "100x100 cell tower lease box labeled by leader from 151T"),
    (622.6, 392.5, 20.0, "151", "151", False, "main body of lot 151 (151T label floated inside)"),
    # 217 (small dot-leader lot) & 219 (main lot)
    (985.0, 273.1, 8.0, "217", "217", False, "small lot labeled by dot-leader from 217"),
    (967.4, 296.2, 18.0, "219", "219", False, "lot 219 (217 leader passed inside)"),
    # 225, 227-1, 227-2, 227
    (791.4, 259.4, 20.0, "225", "225", False, "10.41 AC lot 225 (227.1 leader floated inside)"),
    (801.5, 293.7, 5.0, "227-1", "227.1", False, "strip labeled by dot-leader from 227.1"),
    (770.4, 282.2, 8.0, "227-2", "227.2", False, "lot labeled by dot-leader from 227.2"),
    (799.6, 302.6, 6.0, "227", "227", False, "lot 227 south of 227.1"),
    # 211 (tighten 209 south strip radius so it doesn't capture 211)
    (1090.7, 226.7, 8.0, "211", "211", False, "lot 211"),
    # 241 (east of 242 Penobscot Ln)
    (872.8, 512.9, 12.0, "241", "241", False, "lot 241 waterfront"),
    # 249 & 249-8
    (736.6, 596.3, 18.0, "249", "249", False, "lot 249 (Skyview Ln park)"),
    (734.1, 617.9, 10.0, "249-8", "249.8", False, "0.69 AC waterfront lot labeled by dot-leader from 249.8"),
    # 117 & 119 (Hamor Ln) — 121 is OCR'd directly
    (629.2, 656.8, 8.0, "117", "117", False, "lot 117 along Hamor Ln"),
    (637.1, 651.2, 6.0, "119", "119", False, "lot 119 along Hamor Ln"),
    # 105 & 103 (Memorial Dr) — original w=0.48 lines preserved by legend x>=640 fix!
    (555.5, 737.3, 10.0, "105", "105", False, "lot 105 along Main St"),
    (547.3, 749.7, 10.0, "103", "103", True, "lot 103 along Memorial Dr (partial edge)"),
    # 139 (between 137/138 and 143)
    (684.3, 527.8, 12.0, "139", "139", False, "lot 139 south of 143"),
    # 261, 263, 265 (bottom-right along Main St / Penobscot River / R-12)
    (614.1, 735.7, 12.0, "261", "261", True, "lot 261 along Main St / river / R-12"),
    (600.0, 754.1, 12.0, "263", "263", True, "lot 263 along Main St / river / R-12"),
    (592.2, 770.0, 8.0, "265", "265", True, "lot 265 along Main St / river / R-12"),
    # Utility corridor segments (Maritimes & Northeast Pipeline / Maine Electric Power Co)
    (407.6, 320.2, 20.0, "63", "63", False, "CMP/pipeline ROW corridor (lot 63)"),
    (280.1, 327.2, 20.0, "63", "63", False, "CMP/pipeline ROW corridor (lot 63)"),
    (238.2, 424.2, 20.0, "63", "63", False, "CMP/pipeline ROW corridor (lot 63)"),
    (230.9, 455.4, 20.0, "63", "63", False, "CMP/pipeline ROW corridor (lot 63)"),
    (146.7, 483.4, 20.0, "63", "63", False, "CMP/pipeline ROW corridor (lot 63)"),
    (405.8, 580.4, 25.0, "63", "63", False, "pipeline/electric ROW south of lot 71"),
    (958.4, 81.5, 40.0, "MEPCO", "MEPCO", False, "Maine Electric Power Co / Maritimes Pipeline corridor (not lot 194)"),
    # Tie-arrow secondary parts of real parcels across brooks/roads
    (684.1, 140.7, 15.0, "194", "194", False, "tie-arrow annex of lot 194 west of North Main St"),
    (620.5, 165.1, 20.0, "173", "173", False, "tie-arrow annex of lot 173 across brook"),
    (677.0, 176.0, 12.0, "175", "175", False, "tie-arrow annex of lot 175 across brook"),
    (706.1, 188.6, 12.0, "175", "175", False, "lot 175 west side of North Main St"),
    (692.7, 228.3, 12.0, "171", "171", False, "west strip of lot 171"),
    (707.0, 270.8, 15.0, "167", "167", False, "tie-arrow annex of lot 167 across brook"),
    (786.3, 358.3, 20.0, "165", "165", False, "tie-arrow annex of lot 165"),
    (762.3, 557.1, 12.0, "245", "245", False, "tie-arrow part of lot 245 west of brook"),
    (802.6, 602.2, 18.0, "247", "247", False, "tie-arrow part of lot 247 east of brook"),
    (744.0, 542.0, 12.0, "147", "147", False, "tie-arrow part of lot 147 across brook"),
    (732.3, 547.3, 12.0, "145", "145", False, "tie-arrow part of lot 145 across brook"),
    (717.6, 552.1, 12.0, "143", "143", False, "tie-arrow part of lot 143 across brook"),
    (645.8, 671.0, 15.0, "107", "107", False, "tie-arrow part of lot 107 along brook"),
    (637.2, 639.8, 5.0, "121", "121", False, "lot 121 along Main St / Hamor Ln"),
    (576.1, 711.1, 15.0, "108", "108", False, "tie-arrow annex of lot 108"),
    (560.6, 698.6, 10.0, "109", "109", False, "west bank of lot 109 across brook"),
    (815.3, 329.5, 10.0, "231", "231", False, "tie-arrow brook strip of lot 231"),
    (790.2, 336.6, 10.0, "229", "229", False, "tie-arrow brook strip of lot 229"),
    (825.1, 60.3, 15.0, "194", "194", False, "north edge strip of lot 194"),
    (1076.3, 227.8, 8.0, "209", "209", False, "tie-arrow strip of lot 209 south of road"),
    (180.0, 600.0, 40.0, "89", "89", True, "partial edge lot along R-7 / R-12 match line"),
]

# Missing 2023 roll lots (ALL 30 are taxacres=None mobile-home / building-only accounts!)
MISSING_ROLL_LOTS: list[dict] = [
    {"lot": "115T", "reason": "mobile-home/building-only account (taxacres=None) at 15 Hamor Ln inside lot 115"},
    {"lot": "123A", "reason": "building-only account (taxacres=None) at 5 Tucker Ridge Rd inside lot 123"},
    {"lot": "43B", "reason": "mobile-home/building-only account (taxacres=None) at 18 Staples Rd inside lot 43"},
    {"lot": "242B", "reason": "mobile-home account (taxacres=None) on Penobscot Ln inside lot 242 park"},
    {"lot": "242C", "reason": "mobile-home account (taxacres=None) on Penobscot Ln inside lot 242 park"},
    {"lot": "242D", "reason": "mobile-home account (taxacres=None) on Penobscot Ln inside lot 242 park"},
    {"lot": "245-B", "reason": "building-only account (taxacres=None) at 1067 N Main St inside lot 245"},
    {"lot": "245A", "reason": "mobile-home account (taxacres=None) on Seabreeze Ln inside lot 245 park"},
    {"lot": "245C", "reason": "mobile-home account (taxacres=None) at 1071 N Main St inside lot 245"},
    {"lot": "245D", "reason": "mobile-home account (taxacres=None) on Seabreeze Ln inside lot 245 park"},
    {"lot": "249-3", "reason": "mobile-home account (taxacres=None) at 2 Skyview Ln inside lot 249 park"},
    {"lot": "249-5", "reason": "mobile-home account (taxacres=None) at 6 Skyview Ln inside lot 249 park"},
    {"lot": "249-7", "reason": "mobile-home account (taxacres=None) at 7 Skyview Ln inside lot 249 park"},
] + [
    {"lot": f"147-{k}", "reason": "mobile-home account (taxacres=None) in Roxy/Taylor/Johnson Ln park inside lot 147"}
    for k in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 18, 19)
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
        if _in_margin_r11(r, pw, ph):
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
        elif ck == "gray" and w >= 0.4:
            for p1, p2 in segs:
                if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) >= 12.0:
                    black_bdy.append(LineString([p1, p2]))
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
    for poly, res in zip(polys, ocr_res):
        rp = poly.representative_point()
        cp = poly.centroid
        ac = round(poly.area * ft_per_pt**2 / 43560.0, 4)

        drop_hit = None
        for dx, dy, md, reason in DROP_POINTS:
            if min(math.hypot(rp.x - dx, rp.y - dy), math.hypot(cp.x - dx, cp.y - dy)) <= md:
                drop_hit = reason
                break
        if drop_hit:
            dropped.append((round(rp.x, 1), round(rp.y, 1), drop_hit))
            continue

        # Drop tiny unlabeled river/marsh/road slivers (<0.20 ac with no label and not matching any override)
        lot_canon = res["lot_canon"]
        lot_raw = res["lot_raw"]
        is_partial = False
        note = ""

        best_ov = None
        best_d = 1e9
        for ox, oy, md, olot, oraw, opart, onote in CENTROID_OVERRIDES:
            d = min(math.hypot(rp.x - ox, rp.y - oy), math.hypot(cp.x - ox, cp.y - oy))
            if d <= md and d < best_d:
                best_d = d
                best_ov = (olot, oraw, opart, onote)
        if best_ov is not None:
            lot_canon, lot_raw, is_partial, note = best_ov
        elif not lot_canon and ac < 0.25:
            dropped.append((round(rp.x, 1), round(rp.y, 1), "tiny unlabeled sliver <0.25 ac"))
            continue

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
            col = (120, 120, 240)
        elif not p["in_roll_2023"]:
            col = (90, 210, 255)
        elif p["is_partial"]:
            col = (240, 195, 110)
        else:
            col = (115, 215, 115)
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
    print(f"  extra not in roll ({len(extra_unique)}): {extra_unique}")
    print(f"  still missing from verified ({len(still_missing)}): {still_missing}")
    if unlabeled:
        print("  unlabeled:")
        for p in parcels:
            if not p["lot_canon"]:
                print(f"    id={p['id']} ac={p['calc_acres_raw']:.2f} rep={p['rep_pt']}")


if __name__ == "__main__":
    build_verified()
