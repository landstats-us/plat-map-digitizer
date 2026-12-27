"""Extract clean vector geometry and native lot/text labels from all 24 Canaan tax map sheets."""
from __future__ import annotations
import json
import math
import os
import re
from typing import Dict, List, Tuple

import pymupdf

import config as C
from geo_utils import ensure_dir, norm_lot_code, norm_map_code

# Inset boxes in displayed (2592 x 1728) PDF coords to exclude from main-sheet extraction
# (and optionally extract separately!)
INSET_BOXES_DISPLAY = {
    "01": [
        # Carrabassett Heights Subdivision inset (1"=200')
        {"name": "carrabassett_heights", "bbox": (500, 680, 1030, 1080), "ft_per_pt": 200.0 / 72.0},
    ],
    "02": [
        # ENLARGED PLAN AT SUBDIVISIONS (1"=300', VP BBox[750 39 1686 824] rotated 270 -> display x=1768..2553, y=42..978)
        {"name": "enlarged_subdivisions", "bbox": (1750, 25, 2575, 1055), "ft_per_pt": 4.16605},
    ],
    "10": [
        # DETAIL 10-1 (lots 54-57 on Pittsfield line)
        {"name": "detail_10_1", "bbox": (1540, 860, 1890, 1310), "ft_per_pt": 6.94432},
        # part of Lot 30 matchline continuation box
        {"name": "part_lot_30", "bbox": (1870, 880, 2560, 1210), "ft_per_pt": 6.94207},
    ],
}

# Lot-like regex (excludes pure footage with ', ", decimals like 123.45, parenthesized historical lots handled separately)
LOT_TEXT_RE = re.compile(r"^\d+[A-Z]?(?:-[A-Z0-9]+)*$", re.I)
PART_OF_RE = re.compile(r"part\s+of\s+map\s+(U?\d+[A-Z]?)\s+lot\s+(\d+[A-Z]?(?:-[A-Z0-9]+)*)", re.I)
HIST_LOT_RE = re.compile(r"^\(\d+[A-Z]?(?:-[A-Z0-9]+)*\)$", re.I)
SKIP_WORDS = {"B", "LE", "TG", "TAX", "MAP", "INDEX", "LOCUS", "LEGEND", "SCALE", "NOTES", "CANAAN"}


def _in_box(x: float, y: float, box: Tuple[float, float, float, float]) -> bool:
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def _seg_in_any_box(p0, p1, boxes: List[Tuple[float, float, float, float]]) -> bool:
    mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
    for b in boxes:
        if _in_box(mx, my, b):
            return True
    return False


def _sample_bezier(pts, n: int = 8):
    out = []
    p0, p1, p2, p3 = pts
    for k in range(1, n + 1):
        t = k / n
        mt = 1.0 - t
        x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
        y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
        out.append((x, y))
    return out


def _get_main_vp_ft_per_pt(doc: pymupdf.Document, page: pymupdf.Page, nominal_ft_per_in: float) -> float:
    vp = doc.xref_get_key(page.xref, "VP")[1]
    nom_pt = nominal_ft_per_in / 72.0
    cands = []
    for m in re.finditer(r"/X\[\s*<</C\s+([\d.]+).*?/BBox\[\s*([\d.\s]+)\]", vp):
        c = float(m.group(1))
        if c < 0.5:
            continue
        bb = [float(x) for x in m.group(2).split()]
        area = (bb[2] - bb[0]) * (bb[3] - bb[1])
        # Ignore full-page fallback if a better scale match exists
        cands.append((abs(c - nom_pt), -area, c))
    if not cands:
        return nom_pt
    cands.sort()
    best_c = cands[0][2]
    # Sanity guard: if VP scale deviates >10% from nominal printed scale, use nominal
    if abs(best_c - nom_pt) / nom_pt > 0.10:
        return nom_pt
    return best_c


def _find_exclusion_boxes(page: pymupdf.Page, sheet_id: str) -> List[Tuple[float, float, float, float]]:
    rot = page.rotation_matrix
    boxes: List[Tuple[float, float, float, float]] = [
        # Outer border frame strips
        (0, 0, 2592, 36),
        (0, 1692, 2592, 1728),
        (0, 0, 42, 1728),
        (2554, 0, 2592, 1728),
    ]
    # Legend block
    for r in page.search_for("LEGEND")[:2]:
        rr = r * rot
        if rr.x0 > 1300:
            boxes.append((rr.x0 - 80, rr.y0 - 20, rr.x0 + 260, rr.y0 + 360))
    # Locus map block
    for r in page.search_for("LOCUS MAP")[:1]:
        rr = r * rot
        boxes.append((rr.x0 - 150, rr.y0 - 300, rr.x0 + 220, 1728))
    # Title block & scale bar
    for r in page.search_for("TOWN OF CANAAN")[:1]:
        rr = r * rot
        boxes.append((rr.x0 - 100, rr.y0 - 70, 2592, 1728))
    # Bottom-right scale bar corner safety
    boxes.append((2100, 1550, 2592, 1728))
    # Also north arrow: usually small isolated area; handled by polygon area/filter
    # Exclude insets from main sheet extraction
    for ins in INSET_BOXES_DISPLAY.get(sheet_id, []):
        boxes.append(ins["bbox"])
    return boxes


def _extract_segments_from_page(page: pymupdf.Page, excl_boxes: List[Tuple[float, float, float, float]], sheet_id: str = ""):
    rot = page.rotation_matrix
    buckets = {
        "boundary": [],   # w=1.44, 1.62 (non-gray) — primary parcel walls, ROWs, shorelines
        "medium": [],     # w=1.08, 0.90 (non-qu)
        "subdiv": [],     # w=0.54 (dashed subdivision outlines)
        "gray": [],       # w=0.72 gray (adjacent map lines)
        "thin": [],       # w=0.72 black (utility lines, tie-hooks, curves)
    }
    for d in page.get_drawings():
        w = round(d["width"] or 0, 2)
        if w <= 0.0:
            continue
        col = d.get("color") or ()
        is_gray = len(col) == 3 and col[0] > 0.3
        if w >= 1.8:
            continue  # sheet border frame

        # On timberland sheets 13 & 14, w=1.44 drawings whose bbox diagonal < 18 pt are exploded woods-trail dashes, NOT parcel lines!
        if sheet_id in ("13", "14") and w == 1.44:
            diag = math.hypot(d["rect"].width, d["rect"].height)
            if diag < 18.0:
                continue

        target = None
        if w in (1.44, 1.62) and not is_gray:
            target = "boundary"
        elif w in (1.08, 0.90) and not is_gray:
            target = "medium"
        elif w == 0.54 and not is_gray:
            target = "subdiv"
        elif w == 0.72 and is_gray:
            target = "gray"
        elif w == 0.72 and not is_gray:
            target = "thin"
        else:
            continue

        segs = []
        for it in d["items"]:
            op = it[0]
            if op == "l":
                a, b = it[1] * rot, it[2] * rot
                if math.hypot(b.x - a.x, b.y - a.y) >= 0.15:
                    segs.append(((a.x, a.y), (b.x, b.y)))
            elif op == "c":
                pts = [it[k] * rot for k in (1, 2, 3, 4)]
                prev = (pts[0].x, pts[0].y)
                for q in _sample_bezier([(p.x, p.y) for p in pts], n=6):
                    if math.hypot(q[0] - prev[0], q[1] - prev[1]) >= 0.15:
                        segs.append((prev, q))
                    prev = q
            elif op == "re":
                r = it[1] * rot
                c0, c1, c2, c3 = (r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)
                segs.extend([(c0, c1), (c1, c2), (c2, c3), (c3, c0)])
            elif op == "qu":
                # Skip tiny building quads in medium/0.90
                q = it[1]
                pts = [(p * rot) for p in (q.ul, q.ur, q.lr, q.ll)]
                if w == 0.90:
                    continue
                for i in range(4):
                    a, b = pts[i], pts[(i + 1) % 4]
                    segs.append(((a.x, a.y), (b.x, b.y)))

        for p0, p1 in segs:
            if not _seg_in_any_box(p0, p1, excl_boxes):
                buckets[target].append([round(p0[0], 4), round(p0[1], 4), round(p1[0], 4), round(p1[1], 4)])
    return buckets


def _detect_north_arrow_deg(page: pymupdf.Page, excl_boxes: List[Tuple[float, float, float, float]]) -> float:
    """Estimate clockwise rotation of the sheet's North Arrow from vertical (up). Default 0."""
    # Look for a long narrow filled/stroked arrow shaft near top/right area; otherwise fall back to 0
    return 0.0


def _extract_labels(page: pymupdf.Page, map_code: str, excl_boxes: List[Tuple[float, float, float, float]]):
    rot = page.rotation_matrix
    lot_labels = []
    part_of_labels = []
    road_labels = []
    adj_map_labels = []
    hist_labels = []

    raw_spans = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            line_text = "".join(s["text"] for s in l.get("spans", [])).strip()
            if not line_text:
                continue
            for s in l.get("spans", []):
                t = s["text"].strip()
                if not t:
                    continue
                r = pymupdf.Rect(s["bbox"]) * rot
                cx, cy = 0.5 * (r.x0 + r.x1), 0.5 * (r.y0 + r.y1)
                if any(_in_box(cx, cy, bx) for bx in excl_boxes):
                    continue
                raw_spans.append({
                    "text": t,
                    "line": line_text,
                    "font": s["font"],
                    "size": round(s["size"], 2),
                    "x": round(cx, 2),
                    "y": round(cy, 2),
                    "bbox": [round(r.x0, 1), round(r.y0, 1), round(r.x1, 1), round(r.y1, 1)],
                    "dir": [round(l["dir"][0], 3), round(l["dir"][1], 3)],
                })

    # Detect multi-part labels like "Part of Map 13 Lot 2"
    seen_part = set()
    for sp in raw_spans:
        lt = sp["line"]
        m = PART_OF_RE.search(lt)
        if m:
            key = (norm_map_code(m.group(1)), norm_lot_code(m.group(2)), round(sp["x"] / 15), round(sp["y"] / 15))
            if key not in seen_part:
                seen_part.add(key)
                part_of_labels.append({
                    "map": key[0],
                    "lot": key[1],
                    "raw": lt,
                    "x": sp["x"],
                    "y": sp["y"],
                    "size": sp["size"],
                })

    # Identify lot numbers (ArialMT size 11.5..18.5, NOT ArialNarrow, NOT footage/decimals, NOT historical '(...)')
    for sp in raw_spans:
        t = sp["text"]
        lt = sp["line"]
        sz = sp["size"]
        font = sp["font"]
        if t.upper() in SKIP_WORDS:
            continue
        if "'" in t or '"' in t or "AC" in t.upper() or "±" in t:
            continue
        if "Part of Map" in lt or "See Map" in lt or "Map " in lt and "Lot " in lt:
            continue
        if "SCALE" in lt.upper() or "SUBDIVISION" in lt.upper() or "INCH" in lt.upper():
            continue
        if "ROUTE" in lt.upper() or "ROAD" in lt.upper() or "STREET" in lt.upper() or "LANE" in lt.upper() or "DRIVE" in lt.upper() or "RD." in lt.upper() or "AVE" in lt.upper():
            road_labels.append({"text": lt, "x": sp["x"], "y": sp["y"], "size": sz})
            continue
        if "Narrow" in font:
            # Adjacent map reference numbers
            if re.fullmatch(r"U-?\d+|\d+[A-Z]?", t, re.I):
                adj_map_labels.append({"text": t, "x": sp["x"], "y": sp["y"], "size": sz})
            continue
        if HIST_LOT_RE.match(t):
            hist_labels.append({"text": t, "x": sp["x"], "y": sp["y"], "size": sz})
            continue
        if "ArialMT" in font and 11.5 <= sz <= 18.5:
            t_clean = t.replace("I", "1") if re.fullmatch(r"I\d+[A-Z]?(?:-\d+)?", t) else t
            t_clean = re.sub(r"^I(\d)", r"1\1", t_clean)
            t_clean = re.sub(r"-I$", "-1", t_clean)
            if LOT_TEXT_RE.match(t_clean):
                lot_labels.append({
                    "lot": norm_lot_code(t_clean),
                    "raw": t,
                    "x": sp["x"],
                    "y": sp["y"],
                    "size": sz,
                    "line": lt,
                })
        elif "ArialMT" in font and 8.5 <= sz < 11.5 and re.fullmatch(r"\d+[A-Z]\d*(?:-\d+)?", t.strip(), re.I):
            # Compact alphanumeric subdivision tax lots (e.g. 24C6, 24C13, 24C17, 10D, 10I)
            lot_labels.append({
                "lot": norm_lot_code(t.strip()),
                "raw": t,
                "x": sp["x"],
                "y": sp["y"],
                "size": sz,
                "line": lt,
            })
        elif "ArialMT" in font and 8.5 <= sz <= 16.0 and re.fullmatch(r"[A-Z]\d+(?:-\d+)?", t.strip(), re.I):
            # Second line of stacked label (e.g. '24' above 'B1' / 'C1' / 'C2')
            lot_labels.append({
                "lot": f"__SUB__{t.strip().upper()}",
                "raw": t,
                "x": sp["x"],
                "y": sp["y"],
                "size": sz,
                "line": lt,
            })
        elif "ArialMT" in font and 11.5 <= sz <= 16.0 and re.fullmatch(r"\d+\s+[A-Z]\d*", t.strip()):
            t_clean = re.sub(r"\s+", "-", t.strip())
            lot_labels.append({
                "lot": norm_lot_code(t_clean),
                "raw": t,
                "x": sp["x"],
                "y": sp["y"],
                "size": sz,
                "line": lt,
            })

    # Merge stacked two-line labels: numeric token (e.g. '24') directly above '__SUB__B1' within 22 pt
    subs = [lb for lb in lot_labels if lb["lot"].startswith("__SUB__")]
    mains = [lb for lb in lot_labels if not lb["lot"].startswith("__SUB__")]
    used_main = set()
    merged_subs = []
    for sb in subs:
        sub_tok = sb["lot"].replace("__SUB__", "")
        best = None
        best_d = 999.0
        for mi, mn in enumerate(mains):
            if mi in used_main:
                continue
            if not re.fullmatch(r"\d+", mn["lot"]):
                continue
            dx = abs(sb["x"] - mn["x"])
            dy = sb["y"] - mn["y"]
            if dx <= 16.0 and 3.0 <= dy <= 24.0:
                d = math.hypot(dx, dy)
                if d < best_d:
                    best_d = d
                    best = mi
        if best is not None:
            used_main.add(best)
            mn = mains[best]
            merged_subs.append({
                "lot": norm_lot_code(f"{mn['lot']}{sub_tok}"),
                "raw": f"{mn['raw']} {sb['raw']}",
                "x": round(0.5 * (mn["x"] + sb["x"]), 2),
                "y": round(0.5 * (mn["y"] + sb["y"]), 2),
                "size": mn["size"],
                "line": f"{mn['raw']} {sb['raw']}",
            })
    lot_labels = [mn for mi, mn in enumerate(mains) if mi not in used_main] + merged_subs
    return {
        "lot_labels": lot_labels,
        "part_of_labels": part_of_labels,
        "road_labels": road_labels,
        "adj_map_labels": adj_map_labels,
        "hist_labels": hist_labels,
    }


def extract_sheet(doc: pymupdf.Document, sheet_cfg: dict) -> dict:
    sid = sheet_cfg["sheet_id"]
    mcode = sheet_cfg["map_code"]
    pno = sheet_cfg["page_no"]
    page = doc[pno - 1]
    ft_per_pt = _get_main_vp_ft_per_pt(doc, page, sheet_cfg["ft_per_in"])
    excl = _find_exclusion_boxes(page, sid)
    segs = _extract_segments_from_page(page, excl, sheet_id=sid)
    labs = _extract_labels(page, mcode, excl)
    data = {
        "sheet_id": sid,
        "map_code": mcode,
        "page_no": pno,
        "priority": sheet_cfg["priority"],
        "ft_per_in": sheet_cfg["ft_per_in"],
        "ft_per_pt": ft_per_pt,
        "m_per_pt_nom": ft_per_pt * C.M_PER_FT,
        "exclusion_boxes": [list(b) for b in excl],
        "segments": segs,
        "labels": labs,
    }
    ensure_dir(C.SHEETS_RAW_DIR)
    out_path = os.path.join(C.SHEETS_RAW_DIR, f"{sid}.json")
    with open(out_path, "w") as f:
        json.dump(data, f)
    return data


def main():
    doc = pymupdf.open(C.MAPS_PDF_PATH)
    print(f"Extracting {len(C.SHEETS)} sheets from {C.MAPS_PDF_PATH}...")
    tot_lots = 0
    for sid, mcode, pno, fpi, prio in C.SHEETS:
        d = extract_sheet(doc, C.SHEET_BY_ID[sid])
        nl = len(d["labels"]["lot_labels"])
        np_ = len(d["labels"]["part_of_labels"])
        nb = len(d["segments"]["boundary"])
        ns = len(d["segments"]["subdiv"])
        tot_lots += nl
        print(
            f"  {sid:3s} (p{pno:02d}, 1\"={fpi:3.0f}', vp={d['ft_per_pt']*72:5.1f}'/in): "
            f"bdy_segs={nb:4d}, med={len(d['segments']['medium']):4d}, subdiv={ns:4d}, "
            f"lots={nl:3d}, part_of={np_}"
        )
    print(f"Total native lot labels extracted across 24 sheets: {tot_lots}")


if __name__ == "__main__":
    main()
