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
from scipy import ndimage
from shapely.geometry import Polygon, Point
from shapely.prepared import prep
from shapely import STRtree
import config as C


def _meta(sheet):
    return json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))


def textblock_walls(ink, H, W, dpi):
    """Mask dense-text blocks (title block / legend) in the bottom band so they are
    treated as walls, not parcels. Title/legend text inks ~20-40% of its local area;
    open parcel linework is <~8%. Restrict to the bottom 24% where these blocks live."""
    band_top = int(0.76 * H)
    bottom = np.zeros_like(ink)
    bottom[band_top:, :] = ink[band_top:, :]
    K = max(15, int(dpi * 0.7) | 1)                      # ~0.7in local window (a few text lines)
    dens = cv2.blur(bottom.astype(np.float32), (K, K))
    mask = (dens > 0.20).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (K, K // 2 | 1)))
    # keep only sizable blocks (a title block is big); drop incidental dense lot clusters
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    min_block = int((0.9 * dpi) ** 2)                    # >~0.8 sq in of dense text
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_block:
            keep[lbl == i] = 1
    keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (K // 2 | 1, K // 2 | 1)))
    return keep


def vectorize(sheet, dbg=False):
    meta = _meta(sheet)
    dpi = meta["dpi"]
    x0, y0, x1, y1 = [int(v) for v in meta["neatline_px"]]
    ft_per_px = meta["ft_per_px"]
    gray = cv2.imread(C.raster_path(sheet), cv2.IMREAD_GRAYSCALE)
    pad = max(4, int(dpi / 90))
    ox, oy = x0 + pad, y0 + pad
    face = gray[oy:y1 - pad, ox:x1 - pad]
    H, W = face.shape

    ink = (face < C.INK_THRESH).astype(np.uint8)
    # clear tiny specks (text dots / noise) that fragment linework
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    speck = max(4, int((dpi / 300) ** 2 * 6))
    small = np.where(stats[1:, cv2.CC_STAT_AREA] < speck)[0] + 1
    if len(small):
        ink[np.isin(lbl, small)] = 0

    # seal boundary gaps so watershed walls are continuous
    k = max(5, int(dpi / 90))
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    dash = max(11, int(dpi / 26))
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (dash, 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, dash))
    walls = closed | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, hk) \
                   | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, vk)
    # seal title block / legend so they don't become parcels
    tb = textblock_walls(ink, H, W, dpi)
    walls = walls | tb
    bg = (walls == 0).astype(np.uint8)

    # watershed: cores over the whole background -> markers -> tile the sheet
    D = cv2.distanceTransform(bg, cv2.DIST_L2, 5)
    neck = max(4, int(dpi / 55))
    cores = (D > neck).astype(np.uint8)
    ncores, cmark = cv2.connectedComponents(cores)
    markers = cmark.astype(np.int32)
    cv2.watershed(cv2.cvtColor(face, cv2.COLOR_GRAY2BGR), markers)

    min_area = max(120, int(C.MIN_PARCEL_FT2 / (ft_per_px ** 2)))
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
        thinness = float(dmax * np.sqrt(np.pi / px_area)) if px_area > 0 else 0.0
        # reject road corridors / casing strips: a real lot is not a thin ribbon.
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
            cnt = sum(1 for j in cand if j != gi and pg.contains(cents[j]))
            if cnt >= C.CONTAINER_MIN_ENCLOSED:
                rej["container"] += 1
            else:
                keep.append(polys[gi])
        polys = keep

    out = {"sheet": sheet, "dpi": dpi, "neatline_px": meta["neatline_px"],
           "face_origin_px": [ox, oy], "face_wh": [W, H], "ft_per_px": ft_per_px,
           "n_parcels": len(polys),
           "total_acres": round(sum(p["area_acres_scale"] for p in polys), 1),
           "rejected": rej, "parcels": polys}
    with open(os.path.join(C.WORK_DIR, f"{sheet}.polys.json"), "w") as f:
        json.dump(out, f)

    if dbg:
        prev = cv2.cvtColor(face, cv2.COLOR_GRAY2BGR)
        prev[tb > 0] = (255, 220, 180)
        for p in polys:
            for ri, ring in enumerate(p["rings"]):
                pts = (np.array(ring, np.int32) - np.array([ox, oy]))
                cv2.polylines(prev, [pts], True, (0, 0, 255) if ri else (0, 160, 0), 2)
        sc = 1700 / max(H, W)
        prev = cv2.resize(prev, (int(W * sc), int(H * sc)))
        d = os.path.join(C.QA_DIR, "vectorize"); os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f"{sheet}.poly.png"), prev)
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dbg = "--dbg" in sys.argv
    sheets = args or C.PARCEL_SHEETS
    tot = 0
    for s in sheets:
        o = vectorize(s, dbg=dbg)
        tot += o["n_parcels"]
        print(f"{s:>3} {o['n_parcels']:4d} parcels  ~{o['total_acres']:8.1f} ac  "
              f"ft/px={o['ft_per_px']:.4f}  rej={o['rejected']}")
    print(f"TOTAL parcels (pre-assembly): {tot}")


if __name__ == "__main__":
    main()
