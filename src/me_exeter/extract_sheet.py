"""Extract parcel polygons and embedded lot-number text from Exeter, ME 2026 CAD PDFs.

Plisga & Day CAD layers:
  * Boundary layers: 'PARCEL', 'PARCELS', 'BOUND', 'MATCH', 'ROW', 'TAXSTRM', '0',
    and all 'UPDATE*' layers (90/93/99/2013/2025/2026). ('DISCONT', 'EASEMENT', 'MAPTXT'
    are excluded from closing so easements/dimensions/discontinued roads do not falsely split lots.)
  * Embedded lot labels: ArialMT, 10.5-14.5 pt (850 at 12.6 pt, 3 at 10.6 pt), inside drawing frame
    (excluding legend/title block).

Pure vector polygonize loses most parcels because CAD endpoints have hairline gaps/dashes/overshoots.
Instead, we rasterize boundary layers at 2 px/pt (5184x3456 px), close hairline gaps with a 3x3
MORPH_CLOSE, extract connected-component exteriors + real interior holes (>= 1200 px^2 to skip
small text-loop artifacts), simplify with approxPolyDP(1.5 px), and clean via G.clean_polygonal
(preserving MultiPolygon outputs instead of dropping them).
"""
from __future__ import annotations
import argparse
import json
import math
import os
import re
import cv2
import numpy as np
import pymupdf
from shapely import STRtree
from shapely.geometry import Polygon, Point
import config as C
import geo_utils as G

LOT_ID_RE = re.compile(r"^(?:p/?o\s+)?(\d{1,3}[A-Z]?(?:-\d{1,3}[A-Z]?)*)$", re.I)
PO_OTHER_RE = re.compile(r"^(?:p/?o\s+)?(\d{1,2})-(\d{1,3}[A-Z]?(?:-\d{1,3}[A-Z]?)*)$", re.I)
BDY_LAYERS = {"PARCEL", "PARCELS", "BOUND", "MATCH", "ROW", "TAXSTRM", "0"}
RASTER_SC = 2.0  # px per PDF pt -> 5184 x 3456 px for 36"x24" Arch D
MIN_HOLE_PX2 = 1200.0
MIN_FACE_PX2 = 200.0
APPROX_EPS_PX = 1.5


def _norm_lot(s: str) -> str:
    parts = []
    for p in re.split(r"[-.]", s.upper().strip()):
        if not p:
            continue
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        parts.append(f"{m.group(1)}{m.group(2)}" if m else p)
    return "-".join(parts)


def _extract_segs(items):
    out = []
    for it in items:
        k = it[0]
        if k == "l":
            a, b = it[1], it[2]
            if math.hypot(b.x - a.x, b.y - a.y) > 0.05:
                out.append(((a.x, a.y), (b.x, b.y)))
        elif k == "c":
            pts = [it[1], it[2], it[3], it[4]]
            prev = (pts[0].x, pts[0].y)
            for j in range(1, 9):
                t = j / 8.0
                u = 1.0 - t
                x = u**3 * pts[0].x + 3 * u**2 * t * pts[1].x + 3 * u * t**2 * pts[2].x + t**3 * pts[3].x
                y = u**3 * pts[0].y + 3 * u**2 * t * pts[1].y + 3 * u * t**2 * pts[2].y + t**3 * pts[3].y
                if math.hypot(x - prev[0], y - prev[1]) > 0.05:
                    out.append((prev, (x, y)))
                prev = (x, y)
        elif k == "re":
            r = it[1]
            c = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
            for j in range(4):
                out.append((c[j], c[(j + 1) % 4]))
        elif k == "qu":
            q = it[1]
            c = [(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y)]
            for j in range(4):
                out.append((c[j], c[(j + 1) % 4]))
    return out


def _in_legend_or_title(x: float, y: float) -> bool:
    if x < 460 and y > 960:
        return True
    if x > 2200 and y > 1300:
        return True
    if x < 100 or x > 2500 or y < 30 or y > 1700:
        return True
    return False


def _extract_labels(pg: pymupdf.Page, sheet_map_num: str):
    lot_labels = []
    other_labels = []
    for blk in pg.get_text("dict")["blocks"]:
        for ln in blk.get("lines", []):
            for sp in ln.get("spans", []):
                txt = sp["text"].strip()
                if not txt:
                    continue
                bb = sp["bbox"]
                cx, cy = (bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0
                if _in_legend_or_title(cx, cy):
                    continue
                sz = sp["size"]
                if sp["font"] == "ArialMT" and 10.5 <= sz <= 14.5:
                    if txt.lower() in ("legend", "sheet", "exeter"):
                        continue
                    is_po = bool(re.match(r"^p/?o\s+", txt, re.I))
                    if is_po:
                        mo = PO_OTHER_RE.match(txt)
                        if mo and mo.group(1) != sheet_map_num:
                            other_labels.append({"text": txt, "owner_map": mo.group(1), "lot_canon": _norm_lot(mo.group(2)), "cx": round(cx, 2), "cy": round(cy, 2)})
                            continue
                    m = LOT_ID_RE.match(txt)
                    if m:
                        lot_labels.append({
                            "text": txt,
                            "lot_canon": _norm_lot(m.group(1)),
                            "is_po": is_po,
                            "cx": round(cx, 2),
                            "cy": round(cy, 2),
                            "size": round(sz, 1),
                        })
                    else:
                        other_labels.append({"text": txt, "cx": round(cx, 2), "cy": round(cy, 2), "size": round(sz, 1)})
    return lot_labels, other_labels


def _extract_poly_list(geom):
    """Return every valid positive-area Polygon inside geom (never silently drop MultiPolygons)."""
    g = G.clean_polygonal(geom)
    if g is None:
        return []
    if isinstance(g, Polygon):
        return [g]
    return [p for p in getattr(g, "geoms", []) if isinstance(p, Polygon) and p.area > 0]


def _extract_faces_raster(pg: pymupdf.Page, tf: dict, sc: float = RASTER_SC):
    W = int(math.ceil(pg.rect.width * sc))
    H = int(math.ceil(pg.rect.height * sc))
    ink = np.zeros((H, W), dtype=np.uint8)
    for d in pg.get_drawings():
        ly = d.get("layer") or ""
        if ly in BDY_LAYERS or ly.upper().startswith("UPD"):
            for a, b in _extract_segs(d.get("items") or []):
                cx = 0.5 * (a[0] + b[0])
                cy = 0.5 * (a[1] + b[1])
                if _in_legend_or_title(cx, cy):
                    continue
                p0 = (int(round(a[0] * sc)), int(round(a[1] * sc)))
                p1 = (int(round(b[0] * sc)), int(round(b[1] * sc)))
                cv2.line(ink, p0, p1, 255, 2)

    ink_c = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    # Mask out legend/title so open edge lines cannot merge into sky weirdly
    white = (255 - ink_c)
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats((white > 0).astype(np.uint8), connectivity=4)

    raw_polys = []
    for i in range(1, n_cc):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < MIN_FACE_PX2 or area > 0.35 * W * H:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if x <= 2 or y <= 2 or x + bw >= W - 2 or y + bh >= H - 2:
            continue
        # Pad 1 px around crop so contours never clip on ROI boundary
        m = np.zeros((bh + 2, bw + 2), dtype=np.uint8)
        m[1:bh + 1, 1:bw + 1] = (cc[y:y + bh, x:x + bw] == i).astype(np.uint8)
        cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hier is None or not cnts:
            continue
        hier = hier[0]
        ox, oy = x - 1, y - 1
        for ci, cnt in enumerate(cnts):
            if hier[ci][3] != -1:
                continue
            if cv2.contourArea(cnt) < MIN_FACE_PX2:
                continue
            ap = cv2.approxPolyDP(cnt, APPROX_EPS_PX, True)
            if len(ap) < 3:
                continue
            ext = [(float(p[0][0] + ox) / sc, float(p[0][1] + oy) / sc) for p in ap]
            ext.append(ext[0])
            holes = []
            ch = hier[ci][2]
            while ch != -1:
                hcnt = cnts[ch]
                if cv2.contourArea(hcnt) >= MIN_HOLE_PX2:
                    hap = cv2.approxPolyDP(hcnt, APPROX_EPS_PX, True)
                    if len(hap) >= 3:
                        hr = [(float(p[0][0] + ox) / sc, float(p[0][1] + oy) / sc) for p in hap]
                        hr.append(hr[0])
                        holes.append(hr)
                ch = hier[ch][0]
            # Small margin dilation (+0.5 px) restores the half-stroke removed by thickness=2 rasterization
            base = Polygon(ext, holes)
            for poly in _extract_poly_list(base.buffer(0.5 / sc, join_style=2)):
                ext_u = [G.pdf_pt_to_utm(px, py, tf) for px, py in poly.exterior.coords]
                hs_u = [[G.pdf_pt_to_utm(px, py, tf) for px, py in h.coords] for h in poly.interiors]
                ac = abs(Polygon(ext_u, hs_u).area) / 4046.8564224
                if ac < 0.02:
                    continue
                raw_polys.append((poly, ac))
    return raw_polys


def extract_sheet(sheet: str, tfs: dict):
    C.ensure_dirs()
    tf = tfs[sheet]
    doc = pymupdf.open(C.pdf_path(sheet))
    pg = doc[0]

    raw_polys = _extract_faces_raster(pg, tf)

    lot_labels, other_labels = _extract_labels(pg, C.SHEETS[sheet]["map_num"])
    geom_list = [p for p, _ in raw_polys]
    tree = STRtree(geom_list) if geom_list else None

    lot_hits = {i: [] for i in range(len(raw_polys))}
    unmatched_lots = []
    for lbl in lot_labels:
        pt = Point(lbl["cx"], lbl["cy"])
        cands = [int(i) for i in tree.query(pt) if geom_list[int(i)].contains(pt)] if tree else []
        if cands:
            lot_hits[min(cands, key=lambda i: geom_list[i].area)].append(lbl)
        else:
            unmatched_lots.append(lbl)

    exp = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.expected_roll.json")))
    exp_lots = set(exp["lots"].keys())

    parcels = []
    for i, (poly, ac) in enumerate(raw_polys):
        lls = lot_hits[i]
        rp = poly.representative_point()
        lc = lls[0]["lot_canon"] if lls else None
        lr = lls[0]["text"] if lls else None
        is_po = bool(lls[0]["is_po"]) if lls else False
        multi = [l["text"] for l in lls] if len(lls) > 1 else None
        parcels.append({
            "id": i,
            "lot_canon": lc,
            "lot_raw": lr,
            "multi_labels": multi,
            "calc_acres_utm": round(ac, 3),
            "is_partial": is_po,
            "in_roll_2026": bool(lc and lc in exp_lots),
            "rep_pt": [round(rp.x, 2), round(rp.y, 2)],
            "rings": [[[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]]
            + [[[round(x, 2), round(y, 2)] for x, y in h.coords] for h in poly.interiors],
        })

    # Render QA PNG
    sc = 0.75
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for p in parcels:
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["multi_labels"]:
            col = (0, 165, 255)
        elif p["in_roll_2026"]:
            col = (110, 210, 110)
        elif p["lot_canon"]:
            col = (90, 220, 255)
        else:
            col = (120, 120, 240)
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(img, [pts], True, (160, 60, 0), 1)
    blended = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)
    for p in parcels:
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        tag = f"{p['lot_canon']} ({p['calc_acres_utm']:.1f})" if p["lot_canon"] else f"#{p['id']} ({p['calc_acres_utm']:.1f})"
        cv2.putText(blended, tag, (cx - 18, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 170), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(C.QA_DIR, f"{sheet}_raw_polys.png"), blended)

    matched = len({p["lot_canon"] for p in parcels if p["in_roll_2026"]})
    out = {
        "sheet": sheet,
        "map_num": C.SHEETS[sheet]["map_num"],
        "map_code": C.SHEETS[sheet]["map_code"],
        "transform": tf,
        "counts": {
            "polys": len(parcels),
            "labeled": sum(1 for p in parcels if p["lot_canon"]),
            "unlabeled": sum(1 for p in parcels if not p["lot_canon"]),
            "multi_label": sum(1 for p in parcels if p["multi_labels"]),
            "in_roll_2026_uniq": matched,
            "expected_roll_2026": len(exp_lots),
            "unmatched_lot_labels": len(unmatched_lots),
            "other_labels": len(other_labels),
        },
        "parcels": parcels,
        "unmatched_lot_labels": unmatched_lots,
        "other_labels": other_labels,
    }
    with open(os.path.join(C.WORK_DIR, f"{sheet}.raw_polys.json"), "w") as f:
        json.dump(out, f)
    c = out["counts"]
    print(
        f"{sheet}: polys={c['polys']:3d} lbl={c['labeled']:3d} unlbl={c['unlabeled']:2d} "
        f"roll26={c['in_roll_2026_uniq']:3d}/{c['expected_roll_2026']:3d} "
        f"multi={c['multi_label']:2d} unm_lbl={c['unmatched_lot_labels']:2d} oth={c['other_labels']:2d}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sheets", nargs="*")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    tfs = G.load_transforms()
    targets = C.ALL_SHEETS if args.all else [s.upper() for s in args.sheets]
    for s in targets:
        extract_sheet(s, tfs)


if __name__ == "__main__":
    main()
