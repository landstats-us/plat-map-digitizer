"""Stage 4: vectorize parcel polygons from each sheet's binary linework raster by
WATERSHED tiling (methodology proven on the neighbouring Parsonsfield maps).

Plain "enclosed white region = parcel, drop the largest background = road" loses
every large rural parcel whose boundary has a gap at a road frontage: it leaks into
the road/exterior network and is dropped (this is why coverage was ~44%). Instead:

  high-threshold binarize  ->  seal hairline/dashed/frontage gaps (close + bridge)
  ->  distance transform over the WHOLE background  ->  parcel CORES = D > neck
  ->  connected-component the cores as watershed markers  ->  cv2.watershed
  ->  KEEP ALL BASINS (full tiling; off-town basins are removed later by the cousub
      clip + the per-sheet Voronoi cell in georeference).

Each parcel interior is a distance-transform maximum; thin road corridors fall below
the core threshold, so every parcel seeds its own basin and the watershed tiles the
sheet edge-to-edge, absorbing road corridors to their centreline. Basins are DISJOINT
by construction (a partition of the image) -> no within-sheet overlaps. RETR_CCOMP
keeps holes so a parcel enclosing another doesn't overlap it.

Rings (exterior + holes) are stored in FULL-IMAGE pixel coords. Output: data/work/<sheet>.polys.json
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import cv2
from scipy import ndimage
import config as C


def _meta(sheet):
    ren = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.render.json")))
    cal = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.calib.json")))
    return ren, cal


def _run_watershed(face, dpi, thresh):
    H, W = face.shape
    ink = (face < thresh).astype(np.uint8)
    # clear tiny specks (text dots / noise) that fragment linework
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    speck = max(4, int((dpi / 400) ** 2 * 6))
    small = np.where(stats[1:, cv2.CC_STAT_AREA] < speck)[0] + 1
    if len(small):
        ink[np.isin(lbl, small)] = 0

    # seal boundary gaps so the watershed walls are continuous
    k = max(7, int(dpi / 45))
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    dash = max(19, int(dpi / 16))
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (dash, 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, dash))
    walls = closed | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, hk) \
                   | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, vk)
    bg = (walls == 0).astype(np.uint8)

    # watershed: cores over the whole background -> markers -> tile the sheet
    D = cv2.distanceTransform(bg, cv2.DIST_L2, 5)
    neck = max(6, int(dpi / 50))
    cores = (D > neck).astype(np.uint8)
    ncores, cmark = cv2.connectedComponents(cores)
    markers = cmark.astype(np.int32)
    cv2.watershed(cv2.cvtColor(face, cv2.COLOR_GRAY2BGR), markers)
    return ncores, markers


def vectorize(sheet, dbg=False):
    ren, cal = _meta(sheet)
    dpi = ren["dpi"]
    x0, y0, x1, y1 = [int(v) for v in ren["neatline_px"]]
    ft_per_px = cal["ft_per_px"]
    gray = cv2.imread(C.raster_path(sheet), cv2.IMREAD_GRAYSCALE)
    pad = max(4, int(dpi / 90))
    ox, oy = x0 + pad, y0 + pad
    face = gray[oy:y1 - pad, ox:x1 - pad]
    H, W = face.shape

    thresh_used = C.INK_THRESH
    ncores, markers = _run_watershed(face, dpi, thresh_used)
    # Faint scans can leak almost the entire face into one giant basin
    # that exceeds max_area. Automatically escalate the ink threshold if so.
    max_area = int(0.95 * H * W)
    for alt_th in (225, 232):
        sizes = np.bincount(np.where(markers > 0, markers, 0).ravel())
        top_frac = float(sizes[1:].max()) / (H * W) if len(sizes) > 1 else 1.0
        if top_frac <= 0.85:
            break
        ncores2, markers2 = _run_watershed(face, dpi, alt_th)
        sizes2 = np.bincount(np.where(markers2 > 0, markers2, 0).ravel())
        top_frac2 = float(sizes2[1:].max()) / (H * W) if len(sizes2) > 1 else 1.0
        if top_frac2 < top_frac:
            ncores, markers, thresh_used = ncores2, markers2, alt_th

    min_area = max(120, int(C.MIN_PARCEL_FT2 / (ft_per_px ** 2)))
    min_inradius_px = (12.0 / 2.0) / ft_per_px

    polys = []
    rej = {"area": 0, "sliver": 0, "degenerate": 0, "road": 0}
    boxes = ndimage.find_objects(np.where(markers < 0, 0, markers))
    for i in range(1, ncores):
        sl = boxes[i - 1] if i - 1 < len(boxes) else None
        if sl is None:
            continue
        sub = (markers[sl] == i).astype(np.uint8)
        a = int(sub.sum())
        if a < min_area or a > max_area:
            rej["area"] += 1; continue
        dmax = float(cv2.distanceTransform(sub, cv2.DIST_L2, 3).max())  # max inscribed radius px
        if dmax < min_inradius_px:
            rej["sliver"] += 1; continue
        cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            rej["degenerate"] += 1; continue
        hier = hier[0]
        oy2, ox2 = sl[0].start, sl[1].start

        def simp(c):
            return cv2.approxPolyDP(c, max(1.4, 0.0014 * cv2.arcLength(c, True)),
                                    True).reshape(-1, 2) + [ox2 + ox, oy2 + oy]
        outers = [m for m in range(len(cnts)) if hier[m][3] == -1]
        oi = max(outers, key=lambda m: cv2.contourArea(cnts[m]))
        ext = simp(cnts[oi])
        if len(ext) < 3:
            rej["degenerate"] += 1; continue
        # keep a hole only where ANOTHER parcel basin occupies it (avoid nesting overlap);
        # fill road/exterior/noise holes (coverage without overlap)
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
        px_area = float(cv2.contourArea(ext)) - sum(cv2.contourArea(np.array(h)) for h in holes)
        if px_area < min_area:
            rej["area"] += 1; continue
        bx, by, bw, bh = cv2.boundingRect(cnts[oi]); bx += ox2 + ox; by += oy2 + oy
        touches = (bx <= ox + 1 or by <= oy + 1 or bx + bw >= ox + W - 1 or by + bh >= oy + H - 1)
        perim = sum(cv2.arcLength(np.array(r, np.int32), True) for r in rings)
        compact = float(4 * np.pi * px_area / (perim ** 2)) if perim > 0 else 0.0
        # thinness = max inscribed radius / equivalent radius; ~1 for blobs, small for roads
        thinness = float(dmax * np.sqrt(np.pi / px_area)) if px_area > 0 else 0.0
        # reject road corridors / casing strips: a real lot is not a thin ribbon.
        # The land is reclaimed by the gap-fill (-> absorbed into flanking lots).
        dmax_ft = dmax * ft_per_px
        if dmax_ft < C.ROAD_SLIVER_HALFWIDTH_FT or \
           (dmax_ft < C.ROAD_NARROW_HALFWIDTH_FT and compact < C.ROAD_NARROW_COMPACT):
            rej["road"] += 1; continue
        polys.append({"id": int(i), "rings": rings, "px_area": px_area,
                      "area_acres_scale": round(px_area * (ft_per_px ** 2) / 43560.0, 3),
                      "centroid_px": [float(bx + bw / 2), float(by + bh / 2)],
                      "n_vertices": int(len(ext)), "n_holes": len(holes),
                      "dmax_px": round(dmax, 1), "compact": round(compact, 3),
                      "thinness": round(thinness, 3), "edge_touch": bool(touches)})

    out = {"sheet": sheet, "dpi": dpi, "neatline_px": ren["neatline_px"],
           "face_origin_px": [ox, oy], "face_wh": [W, H], "ft_per_px": ft_per_px,
           "ink_thresh": thresh_used,
           "n_parcels": len(polys),
           "total_acres": round(sum(p["area_acres_scale"] for p in polys), 1),
           "rejected": rej, "parcels": polys}
    with open(os.path.join(C.WORK_DIR, f"{sheet}.polys.json"), "w") as f:
        json.dump(out, f)

    if dbg:
        prev = cv2.cvtColor(face, cv2.COLOR_GRAY2BGR)
        for p in polys:
            for ri, ring in enumerate(p["rings"]):
                pts = (np.array(ring, np.int32) - np.array([ox, oy]))
                cv2.polylines(prev, [pts], True, (0, 0, 255) if ri else (0, 160, 0), 2)
        sc = 1600 / max(H, W)
        prev = cv2.resize(prev, (int(W * sc), int(H * sc)))
        d = os.path.join(C.QA_DIR, "vectorize"); os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f"{sheet}.poly.png"), prev)
    return out


def main():
    from concurrent.futures import ProcessPoolExecutor
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dbg = "--dbg" in sys.argv
    sheets = args or C.PARCEL_SHEETS
    tot = 0
    if len(sheets) > 4:
        with ProcessPoolExecutor(max_workers=6) as ex:
            results = list(ex.map(vectorize, sheets, [dbg] * len(sheets)))
    else:
        results = [vectorize(s, dbg=dbg) for s in sheets]
    for o in results:
        tot += o["n_parcels"]
        print(f"{o['sheet']:9} {o['n_parcels']:4d} parcels  ~{o['total_acres']:8.1f} ac  "
              f"th={o['ink_thresh']}  ft/px={o['ft_per_px']:.4f}  rej={o['rejected']}", flush=True)
    print(f"TOTAL parcels (pre-assembly): {tot}")


if __name__ == "__main__":
    main()
