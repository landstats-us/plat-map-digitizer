"""Stage 3: vectorize parcel polygons from each sheet's linework raster by WATERSHED
tiling (the method proven on Newfield/Parsonsfield/Cornish).

Why watershed and not "enclosed white region = parcel": every Leeds lot fronts a
road, and a single boundary gap at the frontage leaks the lot into the open road
network so a naive flood drops it. Instead:

  binarize ink  ->  seal hairline/dashed/frontage gaps (close + dash-bridge)
  ->  distance transform over the WHOLE background  ->  parcel CORES = D > neck
  ->  connected-component the cores as watershed markers  ->  cv2.watershed
  ->  trace basins (RETR_CCOMP -> nested parcels become holes, never overlaps).

Basins are a partition of the sheet => DISJOINT by construction (no within-sheet
overlaps). Thin road corridors fall below the core threshold and get absorbed to
their centreline; we then REJECT basins that are road ribbons / text-letter loops /
slivers so roads and lettering never become parcels (the user requirement). The
land under a rejected road is reclaimed later by the gap-fill into flanking lots.

TITLE BLOCK + LEGEND: each sheet has a dense-text title block (bottom-centre) and
legend (bottom-left) printed over the map face. We detect those high-ink-density
text blocks and seal them as walls so they don't vectorize into giant fake parcels.

Rings are stored in FULL-IMAGE pixel coords. Output: data/leeds/work/<sheet>.polys.json
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import cv2
cv2.setNumThreads(1)
from scipy import ndimage
from shapely.geometry import Polygon, Point
from shapely.prepared import prep
from shapely import STRtree
import config as C
sys.path.insert(0, os.path.dirname(C.PKG_DIR))
from shared.plat_cleanup import strip_bold_zoning_lines, drop_isolated_symbols, merge_watershed_across_band


def _meta(sheet):
    return json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))


def textblock_walls(ink, H, W, dpi):
    """Mask the title block (bottom-right) and legend / disclaimer strip (bottom-left)
    so dense text there is treated as a wall and never vectorizes into fake parcels.
    Restricting to the actual Sewall corner bands avoids masking real village lots
    such as Map 1 lots 40-1..40-5."""
    roi = np.zeros_like(ink)
    y_leg = int(0.89 * H)
    x_leg = int(0.46 * W)
    y_tb = int(0.86 * H)
    x_tb = int(0.72 * W)
    roi[y_leg:, :x_leg] = ink[y_leg:, :x_leg]
    roi[y_tb:, x_tb:] = ink[y_tb:, x_tb:]
    K = max(15, int(dpi * 0.55) | 1)
    dens = cv2.blur(roi.astype(np.float32), (K, K))
    mask = (dens > 0.14).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (K, K // 2 | 1)))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    min_block = int((0.55 * dpi) ** 2)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_block:
            keep[lbl == i] = 1
    keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (K // 3 | 1, K // 3 | 1)))
    return keep


def vectorize(sheet, dbg=False, work_dir=None, strip_zoning=True):
    work_dir = work_dir or C.WORK_DIR
    os.makedirs(work_dir, exist_ok=True)
    meta = _meta(sheet)
    dpi_full = meta["dpi"]
    x0, y0, x1, y1 = [int(v) for v in meta["neatline_px"]]
    ft_per_px_full = meta["ft_per_px"]
    gray_full = cv2.imread(C.raster_path(sheet), cv2.IMREAD_GRAYSCALE)
    pad = max(4, int(dpi_full / 90))
    ox, oy = x0 + pad, y0 + pad
    face_full = gray_full[oy:y1 - pad, ox:x1 - pad]
    Hf, Wf = face_full.shape

    # Detect bold Sewall zoning-overlay curves (LR/RR/PA/RP/GR/SP/250'/75'/500'/1000')
    # at FULL resolution, but KEEP them in place during watershed so crossing angles
    # never punch holes that leak rural/lakefront lots into the background! After
    # watershed seals every parcel, merge basins whose shared crack lies on `band`.
    ink_full = (face_full < C.INK_THRESH).astype(np.uint8)
    band_full = None
    zoning_removed_pct = 0.0
    if strip_zoning:
        cleaned_preview, band_full = strip_bold_zoning_lines(
            ink_full, dpi=dpi_full, core_dt_at_400dpi=6.0,
            dilate_pad_px=2, min_core_len_at_400dpi=40, bridge_crossings=False,
        )
        zoning_removed_pct = 100.0 * (int(ink_full.sum()) - int(cleaned_preview.sum())) / max(1, int(ink_full.sum()))

    # Run watershed at 200 dpi effective (sharper than 150 dpi for dense village lots
    # and Map 15 lakefront parcels); rings are scaled back to full-image pixel coords.
    work_scale = min(1.0, 200.0 / dpi_full)
    if work_scale < 0.99:
        W = int(round(Wf * work_scale))
        H = int(round(Hf * work_scale))
        ink = (cv2.resize(ink_full.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.09).astype(np.uint8)
        band_w = (cv2.resize(band_full.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.15).astype(np.uint8) if band_full is not None else None
        face = cv2.resize(face_full, (W, H), interpolation=cv2.INTER_AREA)
        dpi = dpi_full * work_scale
        ft_per_px = ft_per_px_full / work_scale
    else:
        face, H, W = face_full, Hf, Wf
        ink = ink_full
        band_w = band_full
        dpi = dpi_full
        ft_per_px = ft_per_px_full
    inv_sc = 1.0 / work_scale

    # clear tiny specks (text dots / noise) that fragment linework
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    speck = max(3, int((dpi / 300) ** 2 * 6))
    small = np.where(stats[1:, cv2.CC_STAT_AREA] < speck)[0] + 1
    if len(small):
        ink[np.isin(lbl, small)] = 0

    # Seal hairline + dashed frontage gaps (keep dpi/24 so dashed town/lot lines hold!)
    k = max(3, int(dpi / 90) | 1)
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    dash = max(7, int(dpi / 24) | 1)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (dash, 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, dash))
    walls = closed | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, hk) \
                   | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, vk)
    # Drop isolated swamp tufts, lot digits, and dimension text NOT attached to parcel lines
    walls = drop_isolated_symbols(
        walls,
        min_span_px=max(26, int(dpi * 0.24)),
        min_area_px=max(110, int(dpi * 1.0)),
    )
    # seal title block / legend so they don't become parcels
    tb = textblock_walls((face < C.INK_THRESH).astype(np.uint8), H, W, dpi)
    walls = walls | tb
    bg = (walls == 0).astype(np.uint8)

    # watershed: cores over the whole background -> markers -> tile the sheet
    D = cv2.distanceTransform(bg, cv2.DIST_L2, 5)
    neck = max(3, int(dpi / 50))
    cores = (D > neck).astype(np.uint8)
    ncores, cmark = cv2.connectedComponents(cores)
    markers = cmark.astype(np.int32)
    cv2.watershed(cv2.cvtColor((bg * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), markers)

    # Merge adjacent non-background basins split ONLY by a bold zoning-overlay curve!
    zmerged = 0
    if band_w is not None:
        markers, zmerged = merge_watershed_across_band(
            markers, band_w, max_basin_px=int(0.25 * H * W),
            shared_band_thresh=0.45, min_shared_px=5, dilate_px=7,
        )

    min_area = max(40, int(C.MIN_PARCEL_FT2 / (ft_per_px ** 2)))
    max_area = int(0.93 * H * W)
    min_inradius_px = (12.0 / 2.0) / ft_per_px

    polys = []
    rej = {"area": 0, "sliver": 0, "degenerate": 0, "road": 0, "textblock": 0}
    boxes = ndimage.find_objects(np.where(markers < 0, 0, markers))
    for i in range(1, ncores):
        sl = boxes[i - 1] if i - 1 < len(boxes) else None
        if sl is None:
            continue
        sub = (markers[sl] == i).astype(np.uint8)
        a = int(sub.sum())
        if a < min_area or a > max_area:
            rej["area"] += 1; continue
        # drop basins that are mostly inside a masked title/legend block
        oy2, ox2 = sl[0].start, sl[1].start
        if tb[sl][sub > 0].mean() > 0.5:
            rej["textblock"] += 1; continue
        dmax = float(cv2.distanceTransform(sub, cv2.DIST_L2, 3).max())  # max inscribed radius px
        if dmax < min_inradius_px:
            rej["sliver"] += 1; continue
        cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            rej["degenerate"] += 1; continue
        hier = hier[0]

        def simp(c):
            pts = cv2.approxPolyDP(c, max(0.8, 0.0014 * cv2.arcLength(c, True)),
                                   True).reshape(-1, 2).astype(np.float64)
            pts[:, 0] = (pts[:, 0] + ox2) * inv_sc + ox
            pts[:, 1] = (pts[:, 1] + oy2) * inv_sc + oy
            return np.round(pts, 1)
        outers = [m for m in range(len(cnts)) if hier[m][3] == -1]
        oi = max(outers, key=lambda m: cv2.contourArea(cnts[m]))
        ext = simp(cnts[oi])
        if len(ext) < 3:
            rej["degenerate"] += 1; continue
        # keep a hole only where ANOTHER parcel basin occupies it (avoid nesting overlap)
        min_hole = 0.5 * min_area
        holes = []
        m = hier[oi][2]
        while m != -1:
            ck = cnts[m]
            if cv2.contourArea(ck) > min_hole:
                M = cv2.moments(ck)
                if M["m00"] > 0:
                    hx = int(M["m10"] / M["m00"]) + ox2
                    hy = int(M["m01"] / M["m00"]) + oy2
                    mv = markers[hy, hx] if (0 <= hy < H and 0 <= hx < W) else -1
                    if 1 <= mv < ncores and mv != i:
                        h = simp(ck)
                        if len(h) >= 3:
                            holes.append(h.tolist())
            m = hier[m][0]
        rings = [ext.tolist()] + holes
        px_area_work = float(cv2.contourArea(cnts[oi])) - sum(
            cv2.contourArea(np.array(ck, np.float32)) for ck in [
                cnts[mm] for mm in range(len(cnts)) if hier[mm][3] == oi and cv2.contourArea(cnts[mm]) > min_hole
            ]
        )
        px_area = float(cv2.contourArea(ext.astype(np.float32))) - sum(
            cv2.contourArea(np.array(h, np.float32)) for h in holes
        )
        if px_area_work < min_area or px_area <= 0:
            rej["area"] += 1; continue
        bx, by, bw, bh = cv2.boundingRect(cnts[oi])
        bx_f = (bx + ox2) * inv_sc + ox
        by_f = (by + oy2) * inv_sc + oy
        bw_f = bw * inv_sc
        bh_f = bh * inv_sc
        touches = (bx + ox2 <= 1 or by + oy2 <= 1 or bx + ox2 + bw >= W - 1 or by + oy2 + bh >= H - 1)
        perim = sum(cv2.arcLength(np.array(r, np.float32), True) for r in rings)
        compact = float(4 * np.pi * px_area / (perim ** 2)) if perim > 0 else 0.0
        thinness = float(dmax * inv_sc * np.sqrt(np.pi / px_area)) if px_area > 0 else 0.0
        dmax_ft = dmax * ft_per_px
        if dmax_ft < C.ROAD_SLIVER_HALFWIDTH_FT or \
           (dmax_ft < C.ROAD_NARROW_HALFWIDTH_FT and compact < C.ROAD_NARROW_COMPACT):
            rej["road"] += 1; continue
        polys.append({"id": int(i), "rings": rings, "px_area": px_area,
                      "area_acres_scale": round(px_area * (ft_per_px_full ** 2) / 43560.0, 3),
                      "centroid_px": [round(float(bx_f + bw_f / 2), 1), round(float(by_f + bh_f / 2), 1)],
                      "n_vertices": int(len(ext)), "n_holes": len(holes),
                      "dmax_px": round(dmax * inv_sc, 1), "compact": round(compact, 3),
                      "thinness": round(thinness, 3), "edge_touch": bool(touches)})

    # CONTAINER filter: zoning-district boundary curves and block outlines close
    # into one big basin that ENCLOSES many real lots. Drop any basin whose polygon
    # contains the centroids of >= CONTAINER_MIN other basins (a real large rural lot
    # encloses 0; an inholding-bearing lot at most 1-2). The land they covered is
    # reclaimed by the downstream gap-fill into the inner/flanking lots.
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
                keep.append(polys[gi]); continue
            pg = prep(g)
            cand = tree.query(g)
            enclosed = [j for j in cand if j != gi and pg.contains(cents[j])]
            # Only drop true containers (sheet background / zoning rings where enclosed
            # parcels account for >= 25% of area or >= 10 child parcels) — never drop
            # a real 100-acre rural lot just because it contains 4 tiny swamp/cemetery loops!
            enc_area = sum(polys[j]["px_area"] for j in enclosed)
            if len(enclosed) >= C.CONTAINER_MIN_ENCLOSED and (enc_area >= 0.25 * polys[gi]["px_area"] or len(enclosed) >= 10):
                rej["container"] += 1
            else:
                keep.append(polys[gi])
        polys = keep

    out = {"sheet": sheet, "dpi": dpi_full, "work_dpi": dpi, "neatline_px": meta["neatline_px"],
           "face_origin_px": [ox, oy], "face_wh": [Wf, Hf], "ft_per_px": ft_per_px_full,
           "zoning_strip": bool(strip_zoning), "zoning_removed_pct": round(zoning_removed_pct, 1),
           "zoning_merges": int(zmerged),
           "n_parcels": len(polys),
           "total_acres": round(sum(p["area_acres_scale"] for p in polys), 1),
           "rejected": rej, "parcels": polys}
    with open(os.path.join(work_dir, f"{sheet}.polys.json"), "w") as f:
        json.dump(out, f)

    if dbg:
        prev = cv2.cvtColor(face, cv2.COLOR_GRAY2BGR)
        prev[tb > 0] = (255, 220, 180)
        for p in polys:
            for ri, ring in enumerate(p["rings"]):
                pts = ((np.array(ring, np.float64) - np.array([ox, oy])) * work_scale).astype(np.int32)
                cv2.polylines(prev, [pts], True, (0, 0, 255) if ri else (0, 160, 0), 2)
        sc = 1700 / max(H, W)
        prev = cv2.resize(prev, (int(W * sc), int(H * sc)))
        d = os.path.join(C.QA_DIR, "vectorize"); os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f"{sheet}.poly.png"), prev)
    return out


def main():
    args = sys.argv[1:]
    dbg = "--dbg" in args
    no_strip = "--no-strip-zoning" in args
    work_dir = None
    sheets = []
    i = 0
    while i < len(args):
        if args[i] == "--work-dir" and i + 1 < len(args):
            work_dir = args[i + 1]; i += 2
        elif args[i].startswith("--"):
            i += 1
        else:
            sheets.append(args[i]); i += 1
    sheets = sheets or C.PARCEL_SHEETS
    tot = 0
    for s in sheets:
        o = vectorize(s, dbg=dbg, work_dir=work_dir, strip_zoning=not no_strip)
        tot += o["n_parcels"]
        print(f"{s:>3} {o['n_parcels']:4d} parcels  ~{o['total_acres']:8.1f} ac  "
              f"ft/px={o['ft_per_px']:.4f}  zstrip={o['zoning_removed_pct']:.1f}%  zmerge={o['zoning_merges']}  rej={o['rejected']}", flush=True)
    print(f"TOTAL parcels (pre-assembly): {tot}", flush=True)


if __name__ == "__main__":
    main()
