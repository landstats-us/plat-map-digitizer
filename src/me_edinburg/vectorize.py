"""Stage 3: Vectorize clean Sewall parcel polygons from Edinburg 300-DPI sheets 1..5.

Uses morphological filtering (keeps structural line ink, suppresses tiny text/digits/marsh
tufts, bridges dashed lines) + connected-component basin extraction + contour smoothing
+ georef.json transform into EPSG:26919.

Also renders qa/edinburg/polys_m{1..5}.png (colored polygons with index labels) and
writes data/edinburg/work/map_{s}.polys.json for labeling & merging.
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
from scipy import ndimage
from shapely.geometry import Polygon, MultiPolygon, mapping
from shapely.ops import unary_union
import config as C
import georef as GR


def _mask_rect_norm(H: int, W: int, rects):
    m = np.ones((H, W), dtype=bool)
    for rx0, ry0, rx1, ry1 in rects:
        m[int(ry0 * H):int(ry1 * H), int(rx0 * W):int(rx1 * W)] = False
    return m


# Per-sheet exclusion boxes (pasted tables, title blocks, legends, hatch cutout labels)
EXCLUSION_RECTS = {
    "1": [
        (0.400, 0.365, 0.550, 0.855),  # pasted owner table
        (0.790, 0.890, 1.000, 1.000),  # title block
        (0.110, 0.900, 0.340, 1.000),  # legend
    ],
    "2": [
        (0.790, 0.890, 1.000, 1.000),  # title block
        (0.110, 0.900, 0.340, 1.000),  # legend
    ],
    "3": [
        (0.748, 0.468, 0.985, 0.805),  # pasted owner table
        (0.790, 0.890, 1.000, 1.000),  # title block
        (0.110, 0.900, 0.340, 1.000),  # legend
    ],
    "4": [
        (0.708, 0.015, 0.990, 0.885),  # right owner tables (clear of 4-24..35, 17, 18)
        (0.588, 0.640, 0.725, 0.875),  # riverside lots table
        (0.790, 0.890, 1.000, 1.000),  # title block
        (0.110, 0.900, 0.340, 1.000),  # legend
    ],
    "5": [
        (0.562, 0.015, 0.760, 0.405),  # top-middle owner table (clear of 5-28..35 & 49..6)
        (0.760, 0.015, 0.990, 0.590),  # top-right owner table
        (0.720, 0.600, 0.970, 0.900),  # lower right owner table
        (0.790, 0.890, 1.000, 1.000),  # title block
        (0.110, 0.900, 0.340, 1.000),  # legend
    ],
}


def build_walls(gray: np.ndarray, sheet: str, nl: list[int], close_k: int = 7):
    H, W = gray.shape
    x0, y0, x1, y1 = nl
    valid = _mask_rect_norm(H, W, EXCLUSION_RECTS.get(sheet, []))
    # Mask outside neatline
    frame = np.zeros((H, W), dtype=bool)
    frame[max(0, y0 + 18):min(H, y1 - 18), max(0, x0 + 18):min(W, x1 - 18)] = True
    valid &= frame

    # Threshold dark neutral ink (higher threshold seals faint riverbanks on Sewall scans)
    thresh = 175
    ink = ((gray < thresh) & valid).astype(np.uint8)

    # Suppress isolated text characters, digits, marsh tufts while preserving linework
    n, lbl, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    areas = st[:, cv2.CC_STAT_AREA]
    bws = st[:, cv2.CC_STAT_WIDTH]
    bhs = st[:, cv2.CC_STAT_HEIGHT]
    md = np.maximum(bws, bhs)
    mn = np.maximum(1, np.minimum(bws, bhs))
    keep = (areas >= 600) | (md >= 65) | ((md >= 22) & (md / mn >= 2.8))
    keep[0] = False
    line_ink = keep[lbl].astype(np.uint8)

    # Bridge small gaps along dashed lines / text breaks over parcel lines
    walls = cv2.morphologyEx(
        line_ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    ) | cv2.morphologyEx(
        line_ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    ) | cv2.morphologyEx(
        line_ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
    )
    # Seal the 2 tiny open P/O match lines (4-13A/14A north edge on Map 4, south edge on Map 5)
    # so they form closed polygons for clean cross-sheet dissolution
    if sheet == "4":
        # Close top border across 13A/14A (Wait: 10A/13A/14A share north edge)
        cv2.line(walls, (int(0.535 * W), int(0.044 * H)), (int(0.625 * W), int(0.046 * H)), 1, thickness=5)
        cv2.line(walls, (int(0.625 * W), int(0.046 * H)), (int(0.625 * W), int(0.120 * H)), 1, thickness=5)
    elif sheet == "5":
        # Close bottom border of P/O 4-13 & P/O 4-14 (below the P/O labels)
        cv2.line(walls, (int(0.510 * W), int(0.858 * H)), (int(0.618 * W), int(0.858 * H)), 1, thickness=5)
    return walls, line_ink, valid


def extract_sheet(sheet: str, cal: dict, gf: dict):
    path = os.path.join(C.WORK_DIR, f"map_{sheet}_300.png")
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    H, W = gray.shape
    nl = cal["sheets"][sheet]["neatline_px"]
    M = np.array(gf["sheets"][sheet]["matrix_px_to_utm"], dtype=np.float64)
    m_per_px = gf["sheets"][sheet]["m_per_px"]
    px_per_ft = C.M_PER_FT / m_per_px

    close_k = 11 if sheet in ("3", "4", "5") else 9
    walls, line_ink, valid = build_walls(gray, sheet, nl, close_k=close_k)

    # Optional: slightly dilate walls by 1 px so hairline breaks in scanned ink seal reliably
    walls_seal = cv2.dilate(walls, np.ones((3, 3), np.uint8))
    bg = (walls_seal == 0).astype(np.uint8)
    n_bg, lbl_bg, st_bg, _ = cv2.connectedComponentsWithStats(bg, 4)

    border_ids = set(np.unique(np.concatenate([
        lbl_bg[0, :], lbl_bg[-1, :], lbl_bg[:, 0], lbl_bg[:, -1]
    ])))
    border_ids.discard(0)

    # Minimum parcel area: ~0.10 ac on detail maps (smallest in roll is 0.35 ac = 3-16),
    # ~0.25 ac on rural maps (smallest on map 1 is 0.52 ac = 1-4-2)
    min_ac = 0.20 if sheet in ("1", "2") else 0.08
    min_m2 = min_ac * 4046.8564224
    min_px = max(400, int(min_m2 / (m_per_px ** 2)))
    max_px = int(0.55 * H * W)
    min_inrad_px = 5.0 * px_per_ft if sheet in ("3", "4", "5") else 3.0 * px_per_ft

    boxes = ndimage.find_objects(lbl_bg)
    raw_polys = []
    for i in range(1, n_bg):
        if i in border_ids:
            continue
        area_px = int(st_bg[i, cv2.CC_STAT_AREA])
        if area_px < min_px or area_px > max_px:
            continue
        sl = boxes[i - 1]
        sub = (lbl_bg[sl] == i).astype(np.uint8)
        dt = cv2.distanceTransform(sub, cv2.DIST_L2, 3)
        if float(dt.max()) < min_inrad_px:
            continue
        # Dilate basin slightly (1 px) back to centerline of the 1-px dilated wall!
        cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if not cnts or hier is None:
            continue
        hier = hier[0]
        oy, ox = sl[0].start, sl[1].start
        for ci, hinfo in enumerate(hier):
            if hinfo[3] != -1:
                continue
            pts_ext = cnts[ci][:, 0, :].astype(np.float64) + np.array([ox, oy])
            if len(pts_ext) < 4:
                continue
            # Simplify ~1.2 px in image space (clean straight lines, tiny file)
            ext_utm = GR.apply_affine(M, pts_ext)
            holes_utm = []
            ch = hinfo[2]
            while ch != -1:
                ph = cnts[ch][:, 0, :].astype(np.float64) + np.array([ox, oy])
                if len(ph) >= 4:
                    holes_utm.append(GR.apply_affine(M, ph))
                ch = hier[ch][0]
            poly_utm = Polygon(ext_utm, holes_utm)
            if not poly_utm.is_valid:
                poly_utm = poly_utm.buffer(0)
            if poly_utm.is_empty:
                continue
            # Expand by +1.5 px (undo walls_seal + half wall thickness) to close inter-parcel gaps!
            poly_utm = poly_utm.buffer(1.5 * m_per_px, join_style=2)
            # Simplify 0.8 m on detail maps, 1.5 m on rural maps
            tol = 1.5 if sheet in ("1", "2") else 0.7
            poly_utm = poly_utm.simplify(tol, preserve_topology=True)
            if poly_utm.geom_type == "MultiPolygon":
                parts = [p for p in poly_utm.geoms if p.area >= min_m2 * 0.8]
                if not parts:
                    continue
                poly_utm = max(parts, key=lambda p: p.area)
            if poly_utm.area < min_m2 * 0.8:
                continue
            # Compute compactness & aspect ratio to flag road strips / long slivers
            compact = (4.0 * np.pi * poly_utm.area) / max(1e-6, poly_utm.length ** 2)
            ac = poly_utm.area / 4046.8564224
            # Compute centroid in pixel coords for labeling overlay
            cen_utm = poly_utm.representative_point()
            cen_px = GR.apply_affine(GR.invert_affine(M), np.array([[cen_utm.x, cen_utm.y]]))[0]
            raw_polys.append({
                "idx": len(raw_polys),
                "sheet": sheet,
                "calc_ac": round(float(ac), 3),
                "compact": round(float(compact), 3),
                "area_px": area_px,
                "inrad_m": round(float(dt.max() * m_per_px), 1),
                "cen_px": [round(float(cen_px[0]), 1), round(float(cen_px[1]), 1)],
                "cen_utm": [round(float(cen_utm.x), 1), round(float(cen_utm.y), 1)],
                "geometry_utm": mapping(poly_utm),
            })

    # Re-index sorted top-to-bottom, left-to-right for easy visual inspection
    raw_polys.sort(key=lambda r: (round(r["cen_px"][1] / 200), r["cen_px"][0]))
    for k, r in enumerate(raw_polys):
        r["idx"] = k

    # Render colorful labeled overlay (full sheet + zoomed dense crop if detail sheet)
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()
    Minv = GR.invert_affine(M)
    rng = np.random.default_rng(100 + int(sheet))
    for r in raw_polys:
        col = tuple(int(v) for v in rng.integers(40, 230, 3))
        g_u = Polygon(r["geometry_utm"]["coordinates"][0])
        pts = np.round(GR.apply_affine(Minv, np.asarray(g_u.exterior.coords))).astype(np.int32)
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(vis, [pts], True, (0, 0, 255), 3)
    vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    for r in raw_polys:
        cx, cy = int(r["cen_px"][0]), int(r["cen_px"][1])
        txt = f"{r['idx']}:{r['calc_ac']:.1f}"
        fscale = 1.1 if r["calc_ac"] >= 2 else 0.7
        cv2.putText(vis, txt, (cx - 28, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, fscale, (0, 0, 0), 5)
        cv2.putText(vis, txt, (cx - 28, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, fscale, (255, 255, 255), 2)

    s_out = 0.32
    vis_sm = cv2.resize(vis, (int(W * s_out), int(H * s_out)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(C.QA_DIR, f"polys_m{sheet}.png"), vis_sm)

    out_json = os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")
    with open(out_json, "w") as f:
        json.dump({"sheet": sheet, "n_polys": len(raw_polys), "polys": raw_polys}, f)
    print(f"map_{sheet}: extracted {len(raw_polys)} polygons (sum={sum(r['calc_ac'] for r in raw_polys):.1f} ac) -> {out_json}", flush=True)
    return raw_polys


def main():
    C.ensure_dirs()
    cal = json.load(open(os.path.join(C.WORK_DIR, "calibration.json")))
    gf = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    sheets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_SHEETS
    for s in sheets:
        extract_sheet(s, cal, gf)


if __name__ == "__main__":
    main()
