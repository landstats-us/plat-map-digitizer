"""Reproducible verification and labeling script for Montville, ME Tax Map 53.

Fixes applied on top of rectified/53.png:
1. Use INK_THRESH = 232 (same 3x3 ellipse close, iter=2) instead of 222:
   - Cleanly separates lot 23 (42.48 ac) from lot 35 (15.11 ac) along the faint
     existing boundary line (at 222 they merged across a 1-px light-grey break).
   - Preserves tiny village lots 17 (0.03 ac, 389 px), 20 (0.05 ac), 29 (0.20 ac),
     37 (0.23 ac), and 9 (0.12 ac) intact without over-thickening or splitting them.
2. Keep largest valid polygon component when make_valid produces a MultiPolygon
   from tiny 1-px pinches.
3. Cross-sheet matchline reconciliation verified against stitched 51-53 sheets:
   - Unlabeled NW lot [2] (22.03 ac) continues 53-7 from Sheet 51 (1.26 ac) -> 53-7.
   - Unlabeled SW corner [12] (4.84 ac) continues 52-20 from Sheet 51 (2.36 ac) and
     Sheet 52 (7.76 ac) -> 14.96 ac total vs 14.0 ac taxacres!
   - Printed '51-12' (0.94 ac) -> owner_sheet='51', lot_canon='12', is_partial=True.
   - Printed '51-15' (5.50 ac) -> owner_sheet='51', lot_canon='15', is_partial=True.
   - Printed '51-11' (3.28 ac) -> owner_sheet='51', lot_canon='11', is_partial=True
     (absent from 2026 roll; east of Peters Road).
   - Printed '1' (2.74 ac, east of Peters Rd) -> 53-1 (continues onto Sheet 51 as
     13.39 ac).

Unmapped 2026 roll records (with reasons):
  - 53-15-ON (sub-account / building on lot 53-15, $30,100)
  - 53-23-1 (26.3 ac, Maine Farmland Trust; not drawn separately on 2021 map —
    combined with 53-23 here: 42.48 + 3.97 on 54 = 46.45 ac vs 25.83 + 26.3 = 52.13 ac)

Printed map numbers absent from 2026 roll (kept verbatim with audit notes):
  - 53-14 (4.41 ac; with 53-2-1 7.64 ac = 12.05 ac vs 13.0 ac taxacres)
  - 53-31 (0.54 ac; adjacent to 53-37)
  - 53-38 (2.94 ac) and 53-39 (1.76 ac)
  - 51-11 (3.28 ac)

Intentionally dropped non-parcel faces:
  - Outside-town sky (Searsmont, E/SE)
  - Top banner margin ('TOWN OF MONTVILLE' / '51')
  - Trues Pond brook/channel ribbons and narrow stream slivers
  - Choate Rd / Woodsmen Mills Rd / Peters Rd / Cemetery Rd ROWs
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from shapely.geometry import Point, Polygon
from shapely.validation import make_valid

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

import config as C
import geo_utils as G

SHEET = "53"
INK_THRESH = 232
MIN_FACE_PX = 250
MAX_HOLE_FILL_PX = 1800
SIMPLIFY_EPS_PX = 1.2

# (seed_x, seed_y, owner_sheet, lot_canon, lot_raw, is_partial, note)
SEEDS = [
    (414,  497,  "53", "7",    "7 (unlab)", True,  "Unlabeled on 53; continues 53-7 from sheets 51/52/54 (23.6 ac drawn vs 54.0 ac taxacres)"),
    (138,  563,  "53", "8",    "8",         True,  "Partial on sheet 53; continues onto sheets 52/54 (48.8 ac total vs 27.72 ac taxacres)"),
    (680,  384,  "53", "6",    "6",         True,  "Partial on sheet 53 (13.81 ac + 3.48 ac on sheet 51 = 17.29 ac vs 20.16 ac taxacres)"),
    (1022, 200,  "51", "15",   "51-15",     True,  "Cross-sheet partial; continues north onto sheet 51 (14.8 ac total vs 15.0 ac)"),
    (1224, 137,  "53", "4",    "4",         True,  "Partial on sheet 53 (1.40 ac + 0.03 ac on sheet 51 vs 1.5 ac)"),
    (1334, 87,   "51", "12",   "51-12",     True,  "Cross-sheet partial; continues north onto sheet 51"),
    (1340, 262,  "53", "3",    "3",         False, ""),
    (1524, 327,  "53", "2-1",  "2.1",       False, "7.64 ac + adjacent unrolled lot 14 (4.41 ac) = 12.05 ac vs 13.0 ac taxacres"),
    (1564, 569,  "53", "14",   "14",        False, "Printed '14'; absent from 2026 roll (likely combined with 53-2-1)"),
    (1730, 248,  "53", "1",    "1",         True,  "Partial on sheet 53 (2.74 ac + 13.39 ac on sheet 51 vs 35.0 ac taxacres)"),
    (1842, 203,  "51", "11",   "51-11",     True,  "Printed '51-11'; absent from 2026 roll (east of Peters Rd)"),
    (1222, 591,  "53", "2-2",  "2.2",       False, ""),
    (1309, 901,  "53", "15",   "15",        False, "5.48 ac vs 8.0 ac taxacres (-31.5%); secondary acct 53-15-ON sits on this lot"),
    (1163, 879,  "53", "16",   "16",        False, ""),
    (896,  357,  "53", "10",   "10",        False, "0.19 ac vs 0.10 ac taxacres"),
    (908,  464,  "53", "11",   "11",        False, "0.31 ac vs 1.0 ac taxacres (-69%); clean closed strip on scan"),
    (1053, 389,  "53", "12",   "12",        False, ""),
    (1128, 284,  "53", "13",   "13",        False, ""),
    (992,  612,  "53", "18",   "18",        False, ""),
    (825,  685,  "53", "5",    "5",         False, ""),
    (948,  683,  "53", "21",   "21",        False, ""),
    (740,  794,  "53", "22",   "22",        False, "0.36 ac vs 0.50 ac taxacres"),
    (984,  799,  "53", "20",   "20",        False, "0.05 ac vs 0.38 ac taxacres; tiny triangle on Woodsmen Mills Rd"),
    (1008, 775,  "53", "19",   "19",        False, "0.41 ac vs 1.0 ac taxacres (-59%); narrow brookfront lot"),
    (1070, 855,  "53", "17",   "17",        False, "0.03 ac vs 0.10 ac taxacres; tiny corner lot on scan"),
    (1062, 937,  "53", "9",    "9",         False, "0.12 ac vs 0.20 ac taxacres"),
    (647,  976,  "53", "25",   "25",        False, "0.55 ac vs 2.50 ac taxacres (-78%); clean closed box on scan"),
    (737,  962,  "53", "26",   "26",        False, ""),
    (802,  914,  "53", "27",   "27",        False, "1.04 ac vs 1.53 ac taxacres (-32%)"),
    (903,  874,  "53", "28",   "28",        False, "0.28 ac vs 0.50 ac taxacres (-44%)"),
    (916,  902,  "53", "29",   "29",        False, "0.20 ac vs 0.38 ac taxacres (-47%)"),
    (950,  929,  "53", "37",   "37",        False, "0.23 ac vs 1.50 ac taxacres (-85%); likely combined with adjacent unrolled 31 on roll"),
    (962,  1015, "53", "31",   "31",        False, "Printed '31'; absent from 2026 roll (likely combined with 53-37)"),
    (1110, 1005, "53", "30",   "30",        False, "1.04 ac vs 1.50 ac taxacres (-31%)"),
    (1032, 1042, "53", "32",   "32",        False, ""),
    (1228, 1143, "53", "33",   "33",        False, "1.89 ac vs 2.90 ac taxacres (-35%)"),
    (1136, 1301, "53", "34",   "34",        False, ""),
    (1051, 1477, "53", "36",   "36",        False, "0.72 ac vs 2.00 ac taxacres (-64%); clean closed wedge on scan"),
    (706,  1119, "53", "38",   "38",        False, "Printed '38'; absent from 2026 roll"),
    (861,  1074, "53", "39",   "39",        False, "Printed '39'; absent from 2026 roll"),
    (373,  1523, "53", "23",   "23",        True,  "42.48 ac (+ 3.97 ac on 54 = 46.45 ac); likely combines 53-23 (25.83 ac) + 53-23-1 (26.3 ac)"),
    (894,  1510, "53", "35",   "35",        False, "Separated cleanly from lot 23 at t=232; 15.11 ac vs 18.0 ac taxacres"),
    (403,  2039, "53", "35-1", "35.1",      False, ""),
    (90,   2208, "52", "20",   "52-20 (unlab)", True, "Unlabeled SW corner; continues 52-20 from sheets 51/52 (14.96 ac total vs 14.0 ac!)"),
]

DROP_PREFIX_REASONS = [
    ("sky", 2450, 1225),
    ("banner", 1800, 26),
]


def _poly_utm_acres(poly: Polygon, tf: dict) -> float:
    ext = [G.rect_px_to_utm(SHEET, x, y, tf) for x, y in poly.exterior.coords]
    hs = [[G.rect_px_to_utm(SHEET, x, y, tf) for x, y in h.coords] for h in poly.interiors]
    return abs(Polygon(ext, hs).area) / 4046.8564224


def _poly_rings(poly: Polygon) -> list[list[list[float]]]:
    ext = [[round(float(x), 1), round(float(y), 1)] for x, y in poly.exterior.coords]
    hs = [[[round(float(x), 1), round(float(y), 1)] for x, y in h.coords] for h in poly.interiors]
    return [ext] + hs


def _extract_faces(im: np.ndarray) -> list[Polygon]:
    ink = (im < INK_THRESH).astype(np.uint8)
    ink[:4, :] = 1
    ink[-4:, :] = 1
    ink[:, :4] = 1
    ink[:, -4:] = 1
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink_closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k_close, iterations=2)
    white = (1 - ink_closed).astype(np.uint8) * 255
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats((white > 0).astype(np.uint8))
    clean = np.zeros_like(white)
    for i in range(1, n_cc):
        if stats[i, cv2.CC_STAT_AREA] >= MIN_FACE_PX:
            clean[cc == i] = 255
    contours, hier = cv2.findContours(clean, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    faces = []
    if hier is not None:
        hier = hier[0]
        for idx, cnt in enumerate(contours):
            if hier[idx][3] != -1:
                continue
            if cv2.contourArea(cnt) < MIN_FACE_PX:
                continue
            approx = cv2.approxPolyDP(cnt, SIMPLIFY_EPS_PX, True)
            if len(approx) < 3:
                continue
            ring = [[float(p[0][0]), float(p[0][1])] for p in approx]
            ring.append(ring[0])
            holes = []
            ch = hier[idx][2]
            while ch != -1:
                if cv2.contourArea(contours[ch]) >= MAX_HOLE_FILL_PX:
                    ha = cv2.approxPolyDP(contours[ch], SIMPLIFY_EPS_PX, True)
                    if len(ha) >= 3:
                        hr = [[float(p[0][0]), float(p[0][1])] for p in ha]
                        hr.append(hr[0])
                        holes.append(hr)
                ch = hier[ch][0]
            p = Polygon(ring, holes)
            if not p.is_valid:
                p = make_valid(p)
            if p.geom_type == "MultiPolygon":
                p = max(p.geoms, key=lambda g: g.area)
            elif p.geom_type == "GeometryCollection":
                polys = [g for g in p.geoms if g.geom_type == "Polygon"]
                if not polys:
                    continue
                p = max(polys, key=lambda g: g.area)
            if p.geom_type == "Polygon" and p.area >= MIN_FACE_PX:
                faces.append(p)
    return faces


def _find_face(faces: list[Polygon], x: float, y: float) -> tuple[int, Polygon]:
    pt = Point(x, y)
    hits = [(i, f) for i, f in enumerate(faces) if f.contains(pt)]
    if not hits:
        raise RuntimeError(f"Sheet {SHEET}: no extracted face contains seed ({x}, {y})")
    return min(hits, key=lambda t: t[1].area)


def _load_roll_acres() -> dict[str, float | None]:
    roll = json.load(open(C.TAX_ROLL_JSON))
    out: dict[str, float | None] = {}
    for r in roll["records"]:
        pid = (r.get("parcelid") or "").upper()
        if pid and pid not in out:
            out[pid] = r.get("taxacres")
    return out


def _render_qa(im: np.ndarray, parcels: list[dict], out_path: str) -> None:
    sc = 0.5
    H, W = im.shape
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    palette = [
        (170, 225, 170), (225, 200, 165), (195, 185, 230), (165, 220, 230),
        (230, 220, 165), (220, 180, 220), (175, 230, 200), (225, 185, 185),
    ]
    for i, pr in enumerate(parcels):
        pts = np.array([[x * sc, y * sc] for x, y in pr["rings"][0]], dtype=np.int32)
        col = (195, 215, 250) if pr["owner_sheet"] != SHEET else palette[i % len(palette)]
        cv2.fillPoly(overlay, [pts], col)
        border = (0, 120, 200) if pr["owner_sheet"] != SHEET else (140, 40, 0)
        cv2.polylines(vis, [pts], True, border, 1)
    blended = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    for pr in parcels:
        poly = Polygon(pr["rings"][0], pr["rings"][1:])
        rp = poly.representative_point()
        cx, cy = int(rp.x * sc), int(rp.y * sc)
        lbl = f"{pr['owner_sheet']}-{pr['lot_canon']}" if pr["owner_sheet"] != SHEET else pr["lot_canon"]
        tag = f"{lbl} ({pr['calc_acres_utm']:.2f})" if pr["calc_acres_utm"] < 1.5 else (
            f"{lbl} ({pr['calc_acres_utm']:.1f}/{pr['map_acres']:.1f})" if pr["map_acres"] else f"{lbl} ({pr['calc_acres_utm']:.1f})"
        )
        txt_col = (120, 40, 0)
        if pr["map_acres"] and not pr["is_partial"]:
            ratio = pr["calc_acres_utm"] / pr["map_acres"]
            if ratio < 0.75 or ratio > 1.33:
                txt_col = (0, 0, 200)
        cv2.putText(blended, tag, (max(2, cx - 26), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(blended, tag, (max(2, cx - 26), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, txt_col, 1, cv2.LINE_AA)
    cv2.imwrite(out_path, blended)


def main() -> None:
    tf = G.load_mosaic_transform()
    roll_ac = _load_roll_acres()
    im = cv2.imread(C.rect_path(SHEET), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(C.rect_path(SHEET))

    faces = _extract_faces(im)
    used_idx: dict[int, str] = {}
    parcels: list[dict] = []

    for sx, sy, osh, lc, lraw, is_part, note in SEEDS:
        idx, poly = _find_face(faces, sx, sy)
        if idx in used_idx:
            raise RuntimeError(f"Sheet {SHEET}: duplicate hit on face {idx} for {osh}-{lc} and {used_idx[idx]}")
        used_idx[idx] = f"{osh}-{lc}"
        pid = f"{int(osh)}-{lc}".upper()
        ac = round(_poly_utm_acres(poly, tf), 3)
        tac = roll_ac.get(pid)
        parcels.append({
            "owner_sheet": osh,
            "lot_canon": lc,
            "lot_raw": lraw,
            "map_acres": tac,
            "calc_acres_utm": ac,
            "is_partial": bool(is_part),
            "note": note,
            "rings": _poly_rings(poly),
        })

    # Log any leftover faces (roads / Trues Pond brook / banner / sky) so we verify none is a missed lot!
    dropped = []
    for i, f in enumerate(faces):
        if i not in used_idx:
            rp = f.representative_point()
            dropped.append((round(_poly_utm_acres(f, tf), 3), round(rp.x, 1), round(rp.y, 1), [int(v) for v in f.bounds]))
    dropped.sort(reverse=True)
    # Assert no unexpected large parcel (> 15 ac except sky/banner/road) remains dropped!
    for ac, rx, ry, bb in dropped:
        if ac > 15.0 and not (rx > 1500 or ry < 60):
            raise RuntimeError(f"Sheet {SHEET}: unexpected large dropped face ac={ac} rep=({rx},{ry}) bb={bb}")

    utm_geoms = []
    invalid = 0
    for pr in parcels:
        ext = [G.rect_px_to_utm(SHEET, x, y, tf) for x, y in pr["rings"][0]]
        hs = [[G.rect_px_to_utm(SHEET, x, y, tf) for x, y in h] for h in pr["rings"][1:]]
        g = Polygon(ext, hs)
        if not g.is_valid or g.is_empty:
            invalid += 1
        utm_geoms.append(g)

    overlaps = 0
    for i in range(len(utm_geoms)):
        for j in range(i + 1, len(utm_geoms)):
            inter = utm_geoms[i].intersection(utm_geoms[j])
            if not inter.is_empty and inter.area > 0.01:
                overlaps += 1

    out_path = os.path.join(C.WORK_DIR, f"{SHEET}.verified.json")
    qa_path = os.path.join(C.QA_DIR, f"{SHEET}_verified.png")
    out = {
        "sheet": SHEET,
        "map_num": C.SHEETS[SHEET]["map_num"],
        "map_code": C.SHEETS[SHEET]["map_code"],
        "parcels": parcels,
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    _render_qa(im, parcels, qa_path)

    exp = json.load(open(os.path.join(C.WORK_DIR, f"{SHEET}.expected_roll.json")))
    exp_lots = set(exp["lots"].keys())
    mapped_own = {pr["lot_canon"] for pr in parcels if pr["owner_sheet"] == SHEET}
    missing = sorted(exp_lots - mapped_own)
    extra = sorted(mapped_own - exp_lots)
    partials = sum(1 for pr in parcels if pr["is_partial"])
    print(f"Sheet {SHEET}: {len(parcels)} parcels ({len(mapped_own)} own, {len(parcels)-len(mapped_own)} cross-sheet, {partials} partial)")
    print(f"  expected roll lots: {len(exp_lots)} | matched: {len(exp_lots & mapped_own)} | missing: {missing} | extra_on_map: {extra}")
    print(f"  invalid: {invalid} | internal overlaps (>0.01 m2): {overlaps}")
    print(f"  dropped non-parcel faces ({len(dropped)}): {dropped}")
    for pr in parcels:
        r_str = f"{pr['calc_acres_utm']/pr['map_acres']:.2f}x" if pr["map_acres"] else "-"
        print(f"    {pr['owner_sheet']}-{pr['lot_canon']:8s} partial={int(pr['is_partial'])} calc={pr['calc_acres_utm']:6.2f} tax={str(pr['map_acres']):6s} ratio={r_str:5s} {pr['note']}")


if __name__ == "__main__":
    main()
