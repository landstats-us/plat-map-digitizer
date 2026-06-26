"""Stage 3: vectorize parcel polygons from each sheet's linework raster.

LOTS-TO-CENTRELINE WATERSHED (Newfield / Parsonsfield lineage). Chosen for Livermore
because the user requires BOTH >=90% town coverage AND that roads / alphanumeric
labels are never emitted as parcels:

  1. ink -> walls; bridge hairline + dashed gaps (morphological closing + a short
     directional close so dashed lot lines seal into continuous boundaries).
  2. free = ~walls. Distance-transform the free space; parcel CORES = connected
     components of (DT > CORE_RADIUS). The core radius is a touch above a drawn road
     half-width, so each lot's wide interior yields exactly one core while the narrow
     necks at boundary lines / road casings split neighbouring cores apart.
  3. WATERSHED floods every core back to the ink ridges. The whole face tiles into
     basins with watershed ridges 1 px wide -> regions are DISJOINT by construction.
     Basins carry holes (RETR_CCOMP) so an enclosing lot never overlaps an inner one.
  4. CLASSIFY each basin and keep LOTS only; reject
       ROAD     - long, narrow corridor (min-area-rect aspect high AND short side small)
       TEXT     - small, low-compactness snaking outline (a digit/word traced from ink)
       SLIVER   - max inscribed radius below a floor (road casing / stream trace)
       NOISE    - below the min-parcel area floor
     Rejected basins are NOT parcels; their land is reclaimed into the flanking lots by
     the per-cell gap-fill in georeference.py, so roads become part of adjacent lots
     (lots run to the road centreline) and coverage stays high.

Coordinates are cropped-frame pixels (origin = frame top-left, y-down). Real-world
area uses the calibrated plot scale. Output: data/livermore/work/<sheet>.polys.json
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import cv2
from scipy import ndimage
import config as C

CORE_RADIUS_FT = 16.0        # DT>this (ft) seeds a parcel core; ~just above a road half-width
MIN_PARCEL_ACRES = 0.04      # drop noise / tiny label loops
MIN_WIDTH_FT = 16.0          # max-inscribed-diameter floor (drops road casings / stream traces)
# reject features that are clearly NOT parcels:
ROAD_ASPECT = 5.0            # long:short of the min-area rect — a road corridor is elongated
ROAD_MAX_WIDTH_FT = 70.0     # ...and narrower than a parcel (drops road / ROW strips)
TEXT_MAX_COMPACT = 0.12      # Polsby-Popper 4*pi*A/P^2 — map lettering snakes (very low)
TEXT_MAX_ACRES = 1.0         # ...and is small; real lots this small are compact


def load_frame(sheet):
    with open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")) as f:
        return json.load(f)


def build_walls(face, dpi, flattened):
    thr = 165 if flattened else 135
    ink = (face < thr).astype(np.uint8)
    # remove isolated text/noise specks so they don't fragment line work
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    speck = max(4, int((dpi / 400) ** 2 * 6))
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < speck:
            ink[lbl == i] = 0
    # bridge hairline gaps
    k = max(3, int(dpi / 150))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, ker)
    # bridge dashed lot lines (short directional closes)
    dash = max(7, int(dpi / 45))
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (dash, 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, dash))
    wall = closed | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, hk) \
                  | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, vk)
    return wall


def _rings_from_mask(m):
    """Exterior ring + holes (RETR_CCOMP) of a single-basin mask, simplified."""
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts or hier is None:
        return None
    hier = hier[0]
    # largest top-level contour = exterior
    tops = [i for i in range(len(cnts)) if hier[i][3] == -1]
    if not tops:
        return None
    ei = max(tops, key=lambda i: cv2.contourArea(cnts[i]))
    ext = cnts[ei]
    peri = cv2.arcLength(ext, True)
    eps = max(1.5, 0.0012 * peri)

    def simp(c):
        a = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        return a
    ext_s = simp(ext)
    if len(ext_s) < 3:
        return None
    holes = []
    ch = hier[ei][2]
    while ch != -1:
        if cv2.contourArea(cnts[ch]) > 9:
            h = simp(cnts[ch])
            if len(h) >= 3:
                holes.append(h.tolist())
        ch = hier[ch][0]
    return ext_s, holes, ext


def vectorize(sheet, dbg=False):
    meta = load_frame(sheet)
    dpi = meta["dpi"]; fr = meta["frame_px"]
    gray = cv2.imread(os.path.join(C.RASTER_DIR, f"{sheet}.png"), cv2.IMREAD_GRAYSCALE)
    x0, y0, x1, y1 = fr; pad = max(3, int(dpi / 100))
    face = gray[y0 + pad:y1 - pad, x0 + pad:x1 - pad]
    H, W = face.shape
    ppi = (meta["ppi_x"] + meta["ppi_y"]) / 2.0
    ft_per_px = meta["scale_ft_per_in"] / ppi

    wall = build_walls(face, dpi, meta.get("flattened", False))
    free = (wall == 0).astype(np.uint8)
    dt = cv2.distanceTransform(free, cv2.DIST_L2, 5)

    core_px = max(3.0, CORE_RADIUS_FT / ft_per_px)
    cores = (dt > core_px).astype(np.uint8)
    ncc, markers = cv2.connectedComponents(cores, 8)
    markers = markers.astype(np.int32)
    # watershed floods 0-pixels (walls + necks) from the cores to the ink ridges
    cv2.watershed(cv2.cvtColor(face, cv2.COLOR_GRAY2BGR), markers)

    min_area_px = max(80, int(MIN_PARCEL_ACRES * 43560 / (ft_per_px ** 2)))
    max_area_px = 0.985 * H * W
    min_inradius = (MIN_WIDTH_FT / 2.0) / ft_per_px

    # one pass over the label image to get every basin's bounding slice (fast),
    # then process each basin cropped to its bbox (avoid full-frame ops per basin).
    slices = ndimage.find_objects(np.maximum(markers, 0))
    BORD = 2
    polys = []
    rej = {"area": 0, "sliver": 0, "road": 0, "text": 0, "degenerate": 0}
    for k_id in range(1, ncc):
        sl = slices[k_id - 1]
        if sl is None:
            continue
        ys, xs = sl
        oy = max(ys.start - BORD, 0); ox = max(xs.start - BORD, 0)
        oy1 = min(ys.stop + BORD, H); ox1 = min(xs.stop + BORD, W)
        sub = (markers[oy:oy1, ox:ox1] == k_id).astype(np.uint8)
        a_px0 = int(sub.sum())
        if a_px0 < min_area_px or a_px0 > max_area_px:
            rej["area"] += 1; continue
        # inscribed-radius sliver test (on the cropped basin)
        if cv2.distanceTransform(sub, cv2.DIST_L2, 3).max() < min_inradius:
            rej["sliver"] += 1; continue
        rings = _rings_from_mask(sub)
        if rings is None:
            rej["degenerate"] += 1; continue
        ext_s, holes, ext = rings   # local (cropped) coords
        px_area = float(cv2.contourArea(ext))
        hole_px = sum(cv2.contourArea(np.array(h, np.int32)) for h in holes)
        net_px = max(px_area - hole_px, 0.0)
        if net_px < min_area_px:
            rej["area"] += 1; continue
        peri = cv2.arcLength(ext, True)
        (rw, rh) = cv2.minAreaRect(ext)[1]
        short_ft = min(rw, rh) * ft_per_px
        aspect = max(rw, rh) / max(min(rw, rh), 1.0)
        compact = 4 * np.pi * px_area / (peri * peri) if peri > 0 else 0.0
        a_ac = net_px * ft_per_px ** 2 / 43560.0
        # ROAD: long narrow corridor (tie to a small width so big irregular lots survive)
        if aspect > ROAD_ASPECT and short_ft < ROAD_MAX_WIDTH_FT:
            rej["road"] += 1; continue
        # TEXT / lettering: small + low compactness (size cap protects big irregular lots)
        if compact < TEXT_MAX_COMPACT and a_ac < TEXT_MAX_ACRES:
            rej["text"] += 1; continue
        # shift local coords back to full-face px
        ext_s = ext_s + [ox, oy]
        holes = [(np.array(h, np.int32) + [ox, oy]).tolist() for h in holes]
        x, y, bw, bh = cv2.boundingRect(ext_s.astype(np.int32))
        touches = (x <= 1 or y <= 1 or x + bw >= W - 2 or y + bh >= H - 2)
        polys.append({
            "id": int(k_id),
            "ring_px": ext_s.tolist(),
            "rings": [ext_s.tolist()] + holes,
            "px_area": net_px,
            "perim_px": round(peri, 1),
            "area_acres_scale": round(a_ac, 3),
            "centroid_px": [float(x + bw / 2), float(y + bh / 2)],
            "bbox_px": [int(x), int(y), int(bw), int(bh)],
            "n_vertices": int(len(ext_s)),
            "compact": round(float(compact), 3),
            "edge_touch": bool(touches),
        })

    out = {
        "sheet": sheet, "dpi": dpi, "frame_px": fr,
        "face_wh": [W, H], "face_origin_px": [x0 + pad, y0 + pad], "ft_per_px": ft_per_px,
        "scale_ft_per_in": meta["scale_ft_per_in"], "flattened": meta.get("flattened", False),
        "core_radius_ft": CORE_RADIUS_FT,
        "n_parcels": len(polys),
        "total_acres": round(sum(p["area_acres_scale"] for p in polys), 1),
        "rejected": rej,
        "parcels": polys,
    }
    with open(os.path.join(C.WORK_DIR, f"{sheet}.polys.json"), "w") as f:
        json.dump(out, f)

    if dbg:
        prev = cv2.cvtColor(face, cv2.COLOR_GRAY2BGR)
        for p in polys:
            pts = np.array(p["ring_px"], np.int32)
            col = (0, 0, 255) if p["edge_touch"] else (0, 160, 0)
            cv2.polylines(prev, [pts], True, col, max(2, int(dpi / 250)))
            for h in p["rings"][1:]:
                cv2.polylines(prev, [np.array(h, np.int32)], True, (255, 0, 255), max(1, int(dpi / 350)))
        sc = 1900 / max(H, W)
        prev = cv2.resize(prev, (int(W * sc), int(H * sc)))
        os.makedirs(os.path.join(C.QA_DIR, "vectorize"), exist_ok=True)
        cv2.imwrite(os.path.join(C.QA_DIR, "vectorize", f"{sheet}.poly.png"), prev)
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dbg = "--dbg" in sys.argv
    sheets = args or C.PARCEL_SHEETS
    for s in sheets:
        o = vectorize(s, dbg=dbg)
        print(f"{s:5}: {o['n_parcels']:4d} parcels  total~{o['total_acres']:9.1f} ac  "
              f"ft/px={o['ft_per_px']:.4f}  {'FLAT' if o['flattened'] else '1bit'}  rej={o['rejected']}")


if __name__ == "__main__":
    main()
