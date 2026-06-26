"""Vectorize parcel polygons from a plat sheet's binary linework raster.

Region-based polygonization: parcel boundary lines act as walls; each enclosed
white region is a candidate parcel. The connected road/exterior network is the
single largest background region and is dropped. Hairline and dashed-line gaps
are bridged with morphological closing so parcels stay enclosed.

Coordinates are in *cropped-frame pixels* (origin = frame top-left). Real-world
area is derived later from the known plot scale (1in=400ft rural / 100ft urban).

Output: data/work/<sheet>.polys.json
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import cv2
import src.me_windsor.config as C


def load_frame(sheet):
    with open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")) as f:
        return json.load(f)


def vectorize(sheet, dbg=False):
    meta = load_frame(sheet)
    dpi = meta["dpi"]
    fr = meta["frame_px"]
    gray = cv2.imread(os.path.join(C.RASTER_DIR, f"{sheet}.png"), cv2.IMREAD_GRAYSCALE)
    x0, y0, x1, y1 = fr
    # inset a few px to drop the neatline itself
    pad = max(3, int(dpi / 100))
    face = gray[y0 + pad:y1 - pad, x0 + pad:x1 - pad]
    H, W = face.shape

    ink = (face < 128).astype(np.uint8)

    # --- remove isolated text specks so they don't fragment line work ---
    # (text inside a parcel only forms interior holes, which RETR_EXTERNAL ignores;
    #  here we just clear very small specks to reduce noise)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    speck = max(4, int((dpi / 400) ** 2 * 6))
    clean = ink.copy()
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < speck:
            clean[lbl == i] = 0

    # --- bridge gaps in boundary lines (hairline + dashed) ---
    # close with a modest kernel scaled to resolution
    k = max(3, int(dpi / 130))            # ~3px @400dpi
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)
    # dashed lines: additionally dilate then erode along axes to bridge dash gaps
    dash = max(7, int(dpi / 40))          # ~10px @400dpi bridge length
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (dash, 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, dash))
    bridged = closed | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, hk) \
                     | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, vk)
    walls = bridged

    # --- label background (white) regions; 4-connectivity so thin walls separate ---
    bg = (walls == 0).astype(np.uint8)
    ncomp, comp, cstats, _ = cv2.connectedComponentsWithStats(bg, 4)
    areas = cstats[:, cv2.CC_STAT_AREA]
    # largest background comp = road network + exterior -> not a parcel
    order = np.argsort(areas[1:])[::-1] + 1
    road_label = order[0] if len(order) else -1

    ppi = (meta["ppi_x"] + meta["ppi_y"]) / 2.0
    ft_per_px = meta["scale_ft_per_in"] / ppi
    # area filter (px) — scale-aware: parcels range widely; drop noise + page-size blobs
    min_area_ft2 = 0.02 * 43560.0                        # ~0.02 acre
    min_area = max(120, int(min_area_ft2 / (ft_per_px ** 2)))
    max_area = int(0.45 * H * W)
    # sliver filter: real parcels are at least this wide somewhere
    min_width_ft = 12.0
    min_inradius_px = (min_width_ft / 2.0) / ft_per_px

    polys = []
    rej = {"area": 0, "sliver": 0, "degenerate": 0}
    for i in range(1, ncomp):
        if i == road_label:
            continue
        a = areas[i]
        if a < min_area or a > max_area:
            rej["area"] += 1
            continue
        # crop region to its bbox for cheap distance-transform width test
        rx, ry, rw, rh = (cstats[i, cv2.CC_STAT_LEFT], cstats[i, cv2.CC_STAT_TOP],
                          cstats[i, cv2.CC_STAT_WIDTH], cstats[i, cv2.CC_STAT_HEIGHT])
        sub = (comp[ry:ry + rh, rx:rx + rw] == i).astype(np.uint8)
        dt = cv2.distanceTransform(sub, cv2.DIST_L2, 3)
        if dt.max() < min_inradius_px:           # too thin everywhere => sliver
            rej["sliver"] += 1
            continue
        mask = (comp == i).astype(np.uint8)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            rej["degenerate"] += 1
            continue
        c = max(cnts, key=cv2.contourArea)
        peri = cv2.arcLength(c, True)
        eps = max(1.5, 0.0015 * peri)
        approx = cv2.approxPolyDP(c, eps, True)
        if len(approx) < 3:
            continue
        pts = approx.reshape(-1, 2)
        px_area = float(cv2.contourArea(approx))
        hull = cv2.convexHull(approx)
        hull_area = float(cv2.contourArea(hull)) or 1.0
        solidity = px_area / hull_area
        x, y, bw, bh = cv2.boundingRect(c)
        touches = (x <= 1 or y <= 1 or x + bw >= W - 1 or y + bh >= H - 1)
        acres = px_area * (ft_per_px ** 2) / 43560.0
        polys.append({
            "id": i,
            "ring_px": pts.tolist(),           # frame-pixel coords
            "px_area": px_area,
            "area_acres_scale": round(acres, 3),
            "centroid_px": [float(x + bw / 2), float(y + bh / 2)],
            "bbox_px": [int(x), int(y), int(bw), int(bh)],
            "n_vertices": int(len(approx)),
            "solidity": round(solidity, 3),
            "edge_touch": bool(touches),
        })

    out = {
        "sheet": sheet, "dpi": dpi, "frame_px": fr,
        "face_wh": [W, H], "ft_per_px": ft_per_px,
        "scale_ft_per_in": meta["scale_ft_per_in"],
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
            cv2.polylines(prev, [pts], True, col, max(2, int(dpi / 200)))
        sc = 1600 / max(H, W)
        prev = cv2.resize(prev, (int(W * sc), int(H * sc)))
        os.makedirs(os.path.join(C.QA_DIR, "vectorize"), exist_ok=True)
        cv2.imwrite(os.path.join(C.QA_DIR, "vectorize", f"{sheet}.poly.png"), prev)
    return out


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dbg = "--dbg" in sys.argv
    sheets = args or C.PARCEL_SHEETS
    for s in sheets:
        o = vectorize(s, dbg=dbg)
        print(f"{s}: {o['n_parcels']:4d} parcels  total~{o['total_acres']:8.1f} ac  "
              f"ft/px={o['ft_per_px']:.4f}  rej={o['rejected']}")
