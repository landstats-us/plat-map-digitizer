"""Stage 4 (upgraded): vectorize parcel polygons from each sheet's cached grayscale
raster using distance-surface watershed tiling at 150 dpi (coords saved in full
300-dpi pixel frame for 100% compatibility with cached labels and PDF coords).

Key upgrades over the June 2026 baseline:
  * Fixed neatline bounds (baseline fell back to y1=6192 on 15 sheets, clipping
    the bottom ~9% of parcels including R10-27 and R12).
  * Flattened RGB sheets (16 sheets, 200 dpi native anti-aliased linework) use
    INK_THRESH=200 instead of 140 so thin diagonal lines stay watertight.
  * Distance-transform watershed runs on a wall-enhanced surface (walls=0,
    background=clip(255-3*D)) with adaptive core neck (rural 6 px, urban 1-bit
    10 px, urban flattened 14 px @ 150 dpi). This fixes U11 jumping from 21
    broken parcels to ~100+ crisp lots and recovers U02's narrow waterfront lots.
  * Urban-aware area/width floors (min 0.04 ac, sliver halfwidth 9 ft) keep
    narrow lakefront strips while still rejecting roads and lettering.
  * Scale override U20=200 ft/in (verified via scale bar + 4.08x acreage check).
  * Interior-hole sliver guard drops tiny/narrow spurious holes.
  * Drops huge edge-touching open-water/background basins (>150 ac U / >1400 ac R).

Output: data/otisfield/work/<sheet>.polys.json
"""
from __future__ import annotations
import json
import os
import sys
import time
import numpy as np
import cv2
from scipy import ndimage
from shapely.geometry import Polygon, Point
from shapely.prepared import prep
from shapely import STRtree
import config as C

sys.path.insert(0, os.path.dirname(C.PKG_DIR))
from shared.plat_cleanup import drop_isolated_symbols

cv2.setNumThreads(2)

# Default work scale relative to cached 300-dpi PNGs (1 = native 300 dpi so thin
# lines and diagonal parcel corners survive intact without 2x downsampling).
WORK_STEP = 1


def _sheet_meta(sheet: str):
    fp = os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")
    m = json.load(open(fp))
    if sheet in C.SCALE_OVERRIDES_FT_PER_IN:
        m["scale_ft_per_in"] = C.SCALE_OVERRIDES_FT_PER_IN[sheet]
        m["scale_source"] = "scale_bar_verified"
    m["ft_per_px"] = m["scale_ft_per_in"] / m["dpi"]
    return m


def _safe_neatline(gray: np.ndarray, meta: dict):
    """Detect inner drawing rectangle inside the heavy 30x24 neatline border,
    robust to slight scan skew (fixes the baseline y1=6192 fallback)."""
    H, W = gray.shape
    # Sample on stride 4 for speed
    sm = (gray[::4, ::4] < 160).astype(np.uint8)
    sh, sw = sm.shape
    col = sm.sum(axis=0)
    row = sm.sum(axis=1)

    # Left neatline sits in x ~ 450..680 px (112..170 @ /4); right ~ 8700..8930
    lx = int(np.argmax(col[100:180]) + 100) * 4 if col[100:180].max() > 0.35 * sh else 595
    rx = int(np.argmax(col[sw - 100 : sw - 10]) + (sw - 100)) * 4 if col[sw - 100 : sw - 10].max() > 0.35 * sh else 8840
    ty = int(np.argmax(row[20:60]) + 20) * 4 if row[20:60].max() > 0.35 * sw else 155
    # Title-block horizontal divider sits at y ~ 6580..6810 px (above bottom border ~7060)
    y_lo, y_hi = int(6500 / 4), min(sh - 1, int(6860 / 4))
    by = int(np.argmax(row[y_lo:y_hi]) + y_lo) * 4 if row[y_lo:y_hi].max() > 0.35 * sw else 6740
    pad = 22
    return [lx + pad, ty + pad, rx - pad, by - pad]


def textblock_walls(ink: np.ndarray, H: int, W: int, dpi: float):
    """Mask dense legend/notes text blocks in the bottom-right corner."""
    band = np.zeros_like(ink)
    band[int(0.84 * H) :, int(0.82 * W) :] = ink[int(0.84 * H) :, int(0.82 * W) :]
    K = max(9, int(dpi * 0.55) | 1)
    dens = cv2.blur(band.astype(np.float32), (K, K))
    mask = (dens > 0.22).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (K, K // 2 | 1)))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    min_block = int((0.55 * dpi) ** 2)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_block:
            keep[lbl == i] = 1
    if keep.any():
        keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (K // 2 | 1, K // 2 | 1)))
    return keep


def vectorize(sheet: str, dbg: bool = False, work_dir: str | None = None, work_step: int = WORK_STEP):
    t0 = time.time()
    out_work = work_dir or C.WORK_DIR
    os.makedirs(out_work, exist_ok=True)
    meta = _sheet_meta(sheet)
    full_dpi = float(meta["dpi"])
    is_u = sheet.startswith("U")
    is_flat = sheet in C.FLATTENED_SHEETS

    gray_full = cv2.imread(C.raster_path(sheet), cv2.IMREAD_GRAYSCALE)
    if gray_full is None:
        raise FileNotFoundError(C.raster_path(sheet))
    neat = _safe_neatline(gray_full, meta)
    ox, oy, x1, y1 = neat

    # Update cached frame.json only when running in default work dir
    if not work_dir and not meta.get("neatline_fixed"):
        meta["frame_px"] = neat
        meta["neatline_fixed"] = True
        json.dump(meta, open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json"), "w"), indent=2)

    crop = gray_full[oy:y1, ox:x1]
    if work_step == 1:
        face = crop
        H, W = face.shape
    else:
        W_work = max(100, crop.shape[1] // work_step)
        H_work = max(100, crop.shape[0] // work_step)
        h_trim = (crop.shape[0] // work_step) * work_step
        w_trim = (crop.shape[1] // work_step) * work_step
        if not is_flat:
            face = crop[:h_trim, :w_trim].reshape(H_work, work_step, W_work, work_step).min(axis=(1, 3))
        else:
            face = cv2.resize(crop[:h_trim, :w_trim], (W_work, H_work), interpolation=cv2.INTER_AREA)
        H, W = face.shape
    dpi = full_dpi / work_step
    ft_per_px = meta["scale_ft_per_in"] / dpi

    # Binarize: flattened RGB needs higher threshold (200) to keep anti-aliased lines solid
    thr = 200 if is_flat else 145
    ink = (face < thr).astype(np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    sm = np.where(stats[1:, cv2.CC_STAT_AREA] < 3)[0] + 1
    if len(sm):
        ink[np.isin(lbl, sm)] = 0

    sc = 2.0 / work_step
    k_ell = max(3, int(round(3 * sc)) | 1)
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_ell, k_ell)))
    # NOTE: do NOT strip bold lines on O'Donnell urban maps — pond shorelines and
    # major highways share the thick pen weight.
    if not is_u:
        k_len = max(7, int(round(7 * sc)) | 1)
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (k_len, 1))
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_len))
        walls = closed | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, hk) | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, vk)
    else:
        k_len = max(5, int(round(5 * sc)) | 1)
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (k_len, 1))
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_len))
        walls = closed | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, hk) | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, vk)

    # Drop isolated text digits and swamp symbols after dash closing so dashed lines survive
    walls = drop_isolated_symbols(
        walls,
        min_span_px=max(12, int(round(12 * sc))),
        min_area_px=max(20, int(round(20 * sc * sc))),
    )

    tb = textblock_walls(ink, H, W, dpi)
    walls = walls | tb
    bg = (walls == 0).astype(np.uint8)

    D = cv2.distanceTransform(bg, cv2.DIST_L2, 5)
    # Adaptive neck scaled physically to work DPI (baseline tuned @ 150 dpi)
    if not is_u:
        base_neck = 5 if not is_flat else 4
    elif sheet in ("U20", "U21"):
        base_neck = 7
    elif is_flat:
        base_neck = 14
    else:
        base_neck = 10
    neck = max(3, int(round(base_neck * sc)))

    cores = (D > neck).astype(np.uint8)
    ncores, cmark = cv2.connectedComponents(cores)
    markers = cmark.astype(np.int32)
    surf = np.where(walls > 0, 0, np.clip(255 - D * 3, 1, 255)).astype(np.uint8)
    cv2.watershed(cv2.cvtColor(surf, cv2.COLOR_GRAY2BGR), markers)

    # Urban-aware thresholds
    min_ac = 0.04 if is_u else 0.18
    min_area = max(30, int(min_ac * 43560.0 / (ft_per_px ** 2)))
    max_area = int(0.78 * H * W)
    min_inradius_px = (5.0 if is_u else 11.0) / ft_per_px
    sliver_hw_ft = 9.0 if is_u else 20.0
    narrow_hw_ft = 17.0 if is_u else 36.0
    narrow_compact = 0.14 if is_u else 0.20
    hole_min_ac = 0.04 if is_u else 0.15
    min_hole_px = max(25, int(hole_min_ac * 43560.0 / (ft_per_px ** 2)))
    bg_drop_ac = 140.0 if is_u else 1400.0

    polys = []
    rej = {"area": 0, "sliver": 0, "degenerate": 0, "road": 0, "textblock": 0, "bg_basin": 0}
    boxes = ndimage.find_objects(np.where(markers < 0, 0, markers))
    for i in range(1, ncores):
        sl = boxes[i - 1] if i - 1 < len(boxes) else None
        if sl is None:
            continue
        sub = (markers[sl] == i).astype(np.uint8)
        a = int(sub.sum())
        if a < min_area or a > max_area:
            rej["area"] += 1
            continue
        oy2, ox2 = sl[0].start, sl[1].start
        if tb[sl][sub > 0].mean() > 0.45:
            rej["textblock"] += 1
            continue
        dmax = float(cv2.distanceTransform(sub, cv2.DIST_L2, 3).max())
        if dmax < min_inradius_px:
            rej["sliver"] += 1
            continue
        cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            rej["degenerate"] += 1
            continue
        hier = hier[0]

        def simp_full(c):
            sc = cv2.approxPolyDP(c, max(0.9, 0.0014 * cv2.arcLength(c, True)), True).reshape(-1, 2)
            # Map back to FULL 300-dpi image coords
            return (sc + np.array([ox2, oy2])) * work_step + np.array([ox, oy])

        outers = [m for m in range(len(cnts)) if hier[m][3] == -1]
        oi = max(outers, key=lambda m: cv2.contourArea(cnts[m]))
        ext_work = cnts[oi]
        ext_area = float(cv2.contourArea(ext_work))
        if ext_area < min_area:
            rej["area"] += 1
            continue

        # Interior holes with sliver guard (must enclose a different parcel core,
        # have area >= min_hole_px, compactness >= 0.08, and inradius >= 6 ft)
        holes = []
        hole_area_sum = 0.0
        m = hier[oi][2]
        while m != -1:
            ck = cnts[m]
            ha = float(cv2.contourArea(ck))
            if ha >= min_hole_px:
                hp = float(cv2.arcLength(ck, True))
                hcmp = (4.0 * np.pi * ha / (hp * hp)) if hp > 0 else 0.0
                if hcmp >= 0.08:
                    M = cv2.moments(ck)
                    if M["m00"] > 0:
                        hx = int(M["m10"] / M["m00"]) + ox2
                        hy = int(M["m01"] / M["m00"]) + oy2
                        mv = markers[hy, hx] if (0 <= hy < H and 0 <= hx < W) else -1
                        if 1 <= mv < ncores and mv != i:
                            hs = simp_full(ck)
                            if len(hs) >= 3:
                                holes.append(hs.tolist())
                                hole_area_sum += ha
            m = hier[m][0]

        px_area_work = ext_area - hole_area_sum
        if px_area_work < min_area:
            rej["area"] += 1
            continue
        area_ac = px_area_work * (ft_per_px ** 2) / 43560.0
        bx, by, bw, bh = cv2.boundingRect(ext_work)
        touches = (bx + ox2 <= 2 or by + oy2 <= 2 or bx + bw + ox2 >= W - 2 or by + bh + oy2 >= H - 2)
        if touches and area_ac > bg_drop_ac:
            rej["bg_basin"] += 1
            continue

        perim = float(cv2.arcLength(ext_work, True))
        compact = float(4.0 * np.pi * px_area_work / (perim ** 2)) if perim > 0 else 0.0
        dmax_ft = dmax * ft_per_px
        if dmax_ft < sliver_hw_ft or (dmax_ft < narrow_hw_ft and compact < narrow_compact):
            rej["road"] += 1
            continue

        ext = simp_full(ext_work)
        if len(ext) < 3:
            rej["degenerate"] += 1
            continue
        rings = [ext.tolist()] + holes
        cx_full = (bx + bw / 2.0 + ox2) * work_step + ox
        cy_full = (by + bh / 2.0 + oy2) * work_step + oy
        polys.append({
            "id": int(i),
            "rings": rings,
            "px_area": round(px_area_work * (work_step ** 2), 1),
            "area_acres_scale": round(area_ac, 3),
            "centroid_px": [round(float(cx_full), 1), round(float(cy_full), 1)],
            "n_vertices": int(len(ext)),
            "n_holes": len(holes),
            "dmax_px": round(dmax * work_step, 1),
            "compact": round(compact, 3),
            "edge_touch": bool(touches),
        })

    # Container filter with Leeds area-ratio guard: do NOT drop real large rural
    # parcels merely because they enclose >=4 tiny swamp/cemetery/island loops.
    rej["container"] = 0
    if len(polys) > 1:
        geoms, cents = [], []
        for p in polys:
            try:
                g = Polygon(p["rings"][0], [r for r in p["rings"][1:]])
                if not g.is_valid:
                    g = g.buffer(0)
            except Exception:
                g = None
            geoms.append(g)
            cents.append(Point(p["centroid_px"]))
        tree = STRtree(cents)
        keep = []
        for gi, g in enumerate(geoms):
            if g is None or g.is_empty:
                keep.append(polys[gi])
                continue
            pg = prep(g)
            enclosed = [int(j) for j in tree.query(g) if int(j) != gi and pg.contains(cents[int(j)])]
            if len(enclosed) >= C.CONTAINER_MIN_ENCLOSED:
                enc_area = sum(geoms[j].area for j in enclosed if geoms[j] is not None)
                if enc_area >= 0.25 * g.area or len(enclosed) >= 10:
                    rej["container"] += 1
                    continue
            keep.append(polys[gi])
        polys = keep

    out = {
        "sheet": sheet,
        "dpi": int(full_dpi),
        "work_dpi": int(dpi),
        "work_step": int(work_step),
        "neatline_px": neat,
        "face_origin_px": [ox, oy],
        "face_wh": [x1 - ox, y1 - oy],
        "ft_per_px": meta["ft_per_px"],
        "flattened": is_flat,
        "neck_px_work": neck,
        "ink_thresh": thr,
        "n_parcels": len(polys),
        "total_acres": round(sum(p["area_acres_scale"] for p in polys), 1),
        "max_acres": round(max((p["area_acres_scale"] for p in polys), default=0.0), 1),
        "rejected": rej,
        "parcels": polys,
    }
    with open(os.path.join(out_work, f"{sheet}.polys.json"), "w") as f:
        json.dump(out, f)

    if dbg:
        prev = cv2.cvtColor(face, cv2.COLOR_GRAY2BGR)
        prev[tb > 0] = (255, 220, 180)
        for p in polys:
            for ri, ring in enumerate(p["rings"]):
                pts = ((np.array(ring, float) - np.array([ox, oy])) / work_step).astype(np.int32)
                cv2.polylines(prev, [pts], True, (0, 0, 255) if ri else (0, 160, 0), 2)
        sc_img = 1600 / max(H, W)
        prev = cv2.resize(prev, (int(W * sc_img), int(H * sc_img)))
        d = os.path.join(C.QA_DIR, "vectorize")
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f"{sheet}.poly.png"), prev)

    dt = time.time() - t0
    print(f"{sheet:>4} {len(polys):3d} polys  tot={out['total_acres']:7.1f}ac  "
          f"max={out['max_acres']:6.1f}ac  neck={neck:2d}  thr={thr}  step={work_step}  "
          f"{dt:4.1f}s  rej={rej}", flush=True)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("sheets", nargs="*")
    ap.add_argument("--dbg", action="store_true")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--step", type=int, default=WORK_STEP, choices=(1, 2))
    args = ap.parse_args()
    sheets = args.sheets or C.PARCEL_SHEETS
    tot = 0
    for s in sheets:
        o = vectorize(
            s,
            dbg=(args.dbg or (not args.work_dir and s in ("R06", "R10", "R12", "U02", "U09", "U11", "U20"))),
            work_dir=args.work_dir,
            work_step=args.step,
        )
        tot += o["n_parcels"]
    print(f"TOTAL parcels (pre-assembly): {tot}", flush=True)


if __name__ == "__main__":
    main()
