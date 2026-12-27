"""Stage 2: Vectorize all 13 Roxbury, ME monochrome scanned tax-map sheets into
clean, disjoint parcel polygons in both pixel and EPSG:26919 (UTM 19N) coordinates.

Uses full-resolution neutral ink (threshold 205, no destructive small-component
pruning that breaks thin lot lines between dimension ticks), scale-appropriate
morphological closing (bridges tiny 3-12 px scan/whiteout breaks while leaving
50+ px roads and 45+ px small lots intact), optional surgical seal segments from
data/roxbury/work/seal_lines.json for base-sheet dashed match lines, and
container/road-sliver filtering.
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
from scipy import ndimage
from shapely import STRtree
from shapely.geometry import Point, Polygon, mapping
from shapely.prepared import prep
import config as C
from georef import apply_M

SEAL_LINES_PATH = os.path.join(C.WORK_DIR, "seal_lines.json")


def _load_seal_lines() -> dict[str, list[list[list[int]]]]:
    if os.path.exists(SEAL_LINES_PATH):
        return json.load(open(SEAL_LINES_PATH))
    return {}


def vectorize_sheet(sheet: str, georef: dict, seal_lines: dict, dbg: bool = True) -> dict:
    info = georef[sheet]
    M = np.array(info["M"], float)
    st = info["stats"]
    ft_per_px = float(st["ft_per_px"])
    scale_nom = C.SHEETS[sheet]["scale_ft_per_in"]

    gray = cv2.imread(C.sheet_image_path(sheet), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(C.sheet_image_path(sheet))
    H, W = gray.shape

    x0, y0, x1, y1 = info["crop"]
    x0 = max(0, x0 - 40)
    y0 = max(0, y0 - 25)
    x_cap = 3425 if sheet == "3" else 3265
    x1 = min(x_cap, x1 + 40)
    y1 = min(H - 10, y1 + 25)
    sub = gray[y0:y1, x0:x1]
    sH, sW = sub.shape

    # Keep ALL dark ink (205 captures faint anti-aliased thin lines in scans)
    ink = (sub < 205).astype(np.uint8)

    # Remove only isolated tiny dust specks (area <= 6 px) that aren't part of text/lines
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    keep = stats[:, cv2.CC_STAT_AREA] >= 6
    keep[0] = False
    line_ink = keep[lbl].astype(np.uint8)

    # Draw surgical seal lines (dashed match lines on base sheets, tiny whiteout breaks)
    segs = seal_lines.get(sheet, [])
    for p1, p2 in segs:
        cv2.line(
            line_ink,
            (int(p1[0] - x0), int(p1[1] - y0)),
            (int(p2[0] - x0), int(p2[1] - y0)),
            1,
            thickness=3,
        )

    if scale_nom >= 1000:
        close_k = 5
        min_area_px = 45       # ~3,700 ft2 (~0.085 ac)
        min_inradius_px = 2.0  # ~18 ft halfwidth
        road_half_ft = 16.0
        road_narrow_ft = 28.0
    elif scale_nom >= 400:
        close_k = 7
        min_area_px = 180      # ~2,300 ft2 (~0.05 ac)
        min_inradius_px = 3.2
        road_half_ft = 15.0
        road_narrow_ft = 25.0
    else:
        close_k = 13           # seals up to 12 px gaps (e.g. m8 lot 36/66, m9 lot 19) without closing 55+ px roads
        min_area_px = 1200     # ~1,100 ft2 (~0.025 ac)
        min_inradius_px = 8.0  # ~8 ft halfwidth
        road_half_ft = 16.0
        road_narrow_ft = 24.0  # keeps long narrow lots like 11-30 & 11-32 (~60' wide)!

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    walls = cv2.morphologyEx(line_ink, cv2.MORPH_CLOSE, k)

    # Note: closing tiny digits INSIDE a lot creates isolated small white blobs (e.g. inside '0', '6', '8'),
    # while leaving the lot's exterior flood-fill intact! Wait — if a lot's interior number has dense pixels
    # closed into a solid blob, fill holes smaller than 0.4 * min_area_px so they don't punch holes in parcels.
    bg = (walls == 0).astype(np.uint8)
    n_bg, lbl_bg, st_bg, _ = cv2.connectedComponentsWithStats(bg, 4)

    border_ids = set(np.unique(np.concatenate([
        lbl_bg[0, :], lbl_bg[-1, :], lbl_bg[:, 0], lbl_bg[:, -1]
    ])))
    border_ids.discard(0)

    max_area_px = int(0.82 * sH * sW)
    rej = {"border": 0, "area": 0, "sliver": 0, "degenerate": 0, "road": 0, "container": 0}
    polys = []
    boxes = ndimage.find_objects(lbl_bg)
    for i in range(1, n_bg):
        if i in border_ids:
            rej["border"] += 1
            continue
        a = int(st_bg[i, cv2.CC_STAT_AREA])
        if a < min_area_px or a > max_area_px:
            rej["area"] += 1
            continue
        sl = boxes[i - 1]
        sub_c = (lbl_bg[sl] == i).astype(np.uint8)
        dt_sub = cv2.distanceTransform(sub_c, cv2.DIST_L2, 3)
        dmax = float(dt_sub.max())
        if dmax < min_inradius_px:
            rej["sliver"] += 1
            continue
        # Only trace outer ring + genuine large interior holes (not text-digit loops!)
        cnts, hier = cv2.findContours(sub_c, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            rej["degenerate"] += 1
            continue
        hier = hier[0]
        oy2, ox2 = sl[0].start, sl[1].start

        def simp(c):
            eps = max(0.75, 0.0007 * cv2.arcLength(c, True))
            return cv2.approxPolyDP(c, eps, True).reshape(-1, 2) + [ox2 + x0, oy2 + y0]

        outers = [m for m in range(len(cnts)) if hier[m][3] == -1]
        oi = max(outers, key=lambda m: cv2.contourArea(cnts[m]))
        ext = simp(cnts[oi])
        if len(ext) < 3:
            rej["degenerate"] += 1
            continue
        holes = []
        hole_min = max(600.0 if scale_nom < 400 else 120.0, 0.8 * min_area_px)
        m = hier[oi][2]
        while m != -1:
            if cv2.contourArea(cnts[m]) > hole_min:
                h_pts = simp(cnts[m])
                if len(h_pts) >= 3:
                    holes.append(h_pts.tolist())
            m = hier[m][0]
        rings = [ext.tolist()] + holes
        px_area = float(cv2.contourArea(ext)) - sum(cv2.contourArea(np.array(h)) for h in holes)
        if px_area < min_area_px:
            rej["area"] += 1
            continue

        perim = sum(cv2.arcLength(np.array(r, np.int32), True) for r in rings)
        compact = float(4 * np.pi * px_area / (perim ** 2)) if perim > 0 else 0.0
        dmax_ft = dmax * ft_per_px
        is_compact_tiny = compact >= 0.25 and dmax_ft >= 10.0
        if (compact < 0.015 and dmax_ft < 65.0) or (
            not is_compact_tiny
            and (
                dmax_ft < road_half_ft
                or (dmax_ft < road_narrow_ft and compact < 0.11)
            )
        ):
            rej["road"] += 1
            continue

        bx, by, bw, bh = cv2.boundingRect(cnts[oi])
        bx_f, by_f = bx + ox2 + x0, by + oy2 + y0
        iy, ix = np.unravel_index(np.argmax(dt_sub), dt_sub.shape)
        pos_x, pos_y = float(ix + ox2 + x0), float(iy + oy2 + y0)

        ext_utm = apply_M(M, ext).tolist()
        holes_utm = [apply_M(M, np.array(h)).tolist() for h in holes]
        g_utm = Polygon(ext_utm, holes_utm)
        if not g_utm.is_valid:
            g_utm = g_utm.buffer(0)
        if g_utm.is_empty or g_utm.area < 40.0:
            rej["degenerate"] += 1
            continue

        polys.append({
            "id": int(i),
            "rings": rings,
            "bbox_px": [int(bx_f), int(by_f), int(bw), int(bh)],
            "label_pt_px": [round(pos_x, 1), round(pos_y, 1)],
            "px_area": round(px_area, 1),
            "area_acres_est": round(g_utm.area / 4046.8564224, 3),
            "compactness": round(compact, 4),
            "inradius_ft": round(dmax_ft, 1),
            "geometry_utm": mapping(g_utm),
        })

    # Drop container polygons ONLY on inset sheets or when enclosing >= 6 parcels (base sheets
    # like Map 1 Lot 11 / Map 3 Lot 28 legitimately enclose small ponds/cutout boxes!).
    if scale_nom < 1000 and len(polys) >= 5:
        sh_polys = [Polygon(p["rings"][0]) for p in polys]
        tree = STRtree(sh_polys)
        drop_idx = set()
        for idx, sp in enumerate(sh_polys):
            ps = prep(sp)
            enclosed = sum(
                1 for j in tree.query(sp)
                if j != idx and sh_polys[j].area < 0.5 * sp.area and ps.contains(Point(polys[j]["label_pt_px"]))
            )
            if enclosed >= 6:
                drop_idx.add(idx)
                rej["container"] += 1
        polys = [p for idx, p in enumerate(polys) if idx not in drop_idx]

    out_json = os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")
    payload = {
        "sheet": sheet,
        "scale_ft_per_in": scale_nom,
        "n_polys": len(polys),
        "rejected": rej,
        "polys": polys,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f)

    if dbg:
        dbg_dir = os.path.join(C.QA_DIR, "vectorize")
        os.makedirs(dbg_dir, exist_ok=True)
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        rng = np.random.default_rng(42 + int(sheet))
        overlay = vis.copy()
        for p in polys:
            col = tuple(int(c) for c in rng.integers(50, 235, 3))
            ext = np.array(p["rings"][0], np.int32)
            cv2.fillPoly(overlay, [ext], col)
            for h in p["rings"][1:]:
                cv2.fillPoly(overlay, [np.array(h, np.int32)], (255, 255, 255))
            cv2.polylines(vis, [ext], True, (0, 0, 200), 2)
        blended = cv2.addWeighted(overlay, 0.38, vis, 0.62, 0)
        for idx, p in enumerate(polys, 1):
            px_c, py_c = int(round(p["label_pt_px"][0])), int(round(p["label_pt_px"][1]))
            cv2.putText(blended, str(idx), (px_c - 10, py_c + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
        small = cv2.resize(blended, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(dbg_dir, f"map_{sheet}.poly.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 85])

    tot_ac = sum(p["area_acres_est"] for p in polys)
    print(f"map_{sheet:2s}: {len(polys):3d} polys  {tot_ac:8.1f} ac  rej={rej}")
    return payload


def main():
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    seal_lines = _load_seal_lines()
    sheets = sys.argv[1:] if len(sys.argv) > 1 else C.ALL_SHEETS
    for s in sheets:
        vectorize_sheet(s, georef, seal_lines, dbg=True)


if __name__ == "__main__":
    main()
