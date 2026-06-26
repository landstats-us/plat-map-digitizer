"""Stage 3: vectorize parcel polygons from each sheet's binary linework raster.

Region polygonization: parcel boundary lines are walls; each enclosed white region
is a candidate parcel. The connected road/exterior network is the single largest
background region and is dropped. Hairline + dashed-line gaps are bridged with
morphological closing so parcels stay enclosed (this is what protects large rural
parcels from "leaking" into the road network and being lost -> drives coverage).

Coordinates are in cropped-frame pixels (origin = frame top-left, y down). Sheet
real-world area uses the plot scale; final geodesic area is computed after georef.

Output: data/parsonsfield/work/<sheet>.polys.json
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import cv2
from scipy import ndimage
import config as C


def load_frame(sheet):
    return json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))


def vectorize(sheet, dbg=False):
    meta = load_frame(sheet)
    dpi = meta["dpi"]
    x0, y0, x1, y1 = meta["frame_px"]
    gray = cv2.imread(os.path.join(C.RASTER_DIR, f"{sheet}.png"), cv2.IMREAD_GRAYSCALE)
    pad = max(4, int(dpi / 90))                 # inset to drop the neatline itself
    face = gray[y0 + pad:y1 - pad, x0 + pad:x1 - pad]
    H, W = face.shape

    # The 1976 linework is faint/anti-aliased (page is 95% white; line pixels span
    # the whole gray range), so a strict <128 threshold leaves boundaries broken
    # and lets large parcels leak together into the road/exterior network. A high
    # threshold captures the faint gray, thickening lines into continuous walls.
    ink = (face < C.INK_THRESH).astype(np.uint8)

    # --- clear tiny specks (text dots, noise) that fragment line work ---
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    speck = max(4, int((dpi / 400) ** 2 * 6))
    clean = ink.copy()
    small = np.where(stats[1:, cv2.CC_STAT_AREA] < speck)[0] + 1
    if len(small):
        clean[np.isin(lbl, small)] = 0

    # --- seal boundary gaps so the exterior flood can't leak into parcel interiors
    #     (gappy parcels would otherwise be flooded as "exterior" and lost). Isotropic
    #     close + directional bridge seal hairline/dashed/road-frontage gaps; the
    #     watershed below re-separates any parcels these merge. ---
    k = max(7, int(dpi / 40))                   # ~10px @400dpi
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)
    dash = max(15, int(dpi / 13))               # ~30px directional bridge
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (dash, 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, dash))
    walls = closed | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, hk) \
                   | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, vk)
    bg = (walls == 0).astype(np.uint8)

    # --- EXCLUDE roads / water / blank margins, then separate the lots ---
    # Real lots are the white regions ENCLOSED by the drawn lot- and road-edge lines.
    # The road network, the river, blank sheet margins and the off-map exterior form
    # one white region that is connected to the sheet border -> we flood it from the
    # border and treat it as the single "exterior" (NOT a parcel). Each enclosed lot
    # is then a distance-transform core; the watershed grows lots up to the road-edge
    # line (lots stop at the road, the road is excluded) and re-separates lots that the
    # gap-bridging merged. Lots whose boundary has a gap to the road leak into the
    # exterior and are lost -> the honest cost of excluding roads (lower coverage).
    nbg, bglbl = cv2.connectedComponents(bg)
    border_labels = set(np.concatenate(
        [bglbl[0, :], bglbl[-1, :], bglbl[:, 0], bglbl[:, -1]]).tolist()) - {0}
    exterior = np.isin(bglbl, list(border_labels))
    interior = ((bg > 0) & (~exterior)).astype(np.uint8)
    D = cv2.distanceTransform(interior, cv2.DIST_L2, 5)
    neck = max(4, int(dpi / 55))                # ~7px @400dpi
    cores = (D > neck).astype(np.uint8)
    ncores, cmark = cv2.connectedComponents(cores)
    markers = cmark.astype(np.int32)            # lot cores: 1..ncores-1
    ext_id = ncores
    markers[exterior] = ext_id                  # roads/water/margins/exterior = sink
    cv2.watershed(cv2.cvtColor(face, cv2.COLOR_GRAY2BGR), markers)

    ppi = (meta["ppi_x"] + meta["ppi_y"]) / 2.0
    ft_per_px = meta["scale_ft_per_in"] / ppi
    min_area = max(120, int(0.02 * 43560.0 / (ft_per_px ** 2)))   # ~0.02 acre
    max_area = int(0.95 * H * W)        # keep large rural parcels (coverage)
    min_inradius_px = (12.0 / 2.0) / ft_per_px

    polys = []
    rej = {"area": 0, "sliver": 0, "degenerate": 0}
    boxes = ndimage.find_objects(np.where(markers < 0, 0, markers))
    for i in range(1, ncores):
        sl = boxes[i - 1]
        if sl is None:
            continue
        sub = (markers[sl] == i).astype(np.uint8)
        a = int(sub.sum())
        if a < min_area or a > max_area:
            rej["area"] += 1
            continue
        dt = cv2.distanceTransform(sub, cv2.DIST_L2, 3)
        if dt.max() < min_inradius_px:
            rej["sliver"] += 1
            continue
        # RETR_CCOMP -> exterior + holes. A basin that surrounds another parcel gets
        # a HOLE there, so polygons stay disjoint (no nesting overlap).
        cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            rej["degenerate"] += 1
            continue
        hier = hier[0]
        oy, ox = sl[0].start, sl[1].start

        def simp(c):
            return cv2.approxPolyDP(c, max(1.2, 0.0010 * cv2.arcLength(c, True)),
                                    True).reshape(-1, 2) + [ox, oy]
        outers = [k for k in range(len(cnts)) if hier[k][3] == -1]
        oi = max(outers, key=lambda k: cv2.contourArea(cnts[k]))
        ext = simp(cnts[oi])
        if len(ext) < 3:
            continue
        # Keep a hole ONLY when another parcel basin occupies it (prevents nesting
        # overlap); fill holes that are road/exterior/noise (boosts coverage without
        # overlap, since those areas belong to no other parcel).
        min_hole = 0.5 * min_area
        holes = []
        k = hier[oi][2]                                  # first child (hole)
        while k != -1:
            ck = cnts[k]
            if cv2.contourArea(ck) > min_hole:
                M = cv2.moments(ck)
                if M["m00"] > 0:
                    hx = int(M["m10"] / M["m00"]) + ox
                    hy = int(M["m01"] / M["m00"]) + oy
                    mv = markers[hy, hx] if (0 <= hy < H and 0 <= hx < W) else ext_id
                    if 1 <= mv < ncores and mv != i:     # occupied by another parcel
                        h = simp(ck)
                        if len(h) >= 3:
                            holes.append(h.tolist())
            k = hier[k][0]                               # next sibling
        rings = [ext.tolist()] + holes
        px_area = float(cv2.contourArea(ext)) - sum(cv2.contourArea(np.array(h)) for h in holes)
        if px_area < min_area:
            rej["area"] += 1
            continue
        x, y, bw, bh = cv2.boundingRect(cnts[oi]); x += ox; y += oy
        touches = (x <= 1 or y <= 1 or x + bw >= W - 1 or y + bh >= H - 1)
        polys.append({
            "id": int(i),
            "rings": rings,                              # [exterior, hole, ...]
            "px_area": px_area,
            "area_acres_scale": round(px_area * (ft_per_px ** 2) / 43560.0, 3),
            "centroid_px": [float(x + bw / 2), float(y + bh / 2)],
            "bbox_px": [int(x), int(y), int(bw), int(bh)],
            "n_vertices": int(len(ext)), "n_holes": len(holes),
            "edge_touch": bool(touches),
        })

    out = {
        "sheet": sheet, "dpi": dpi, "frame_px": meta["frame_px"],
        "face_wh": [W, H], "ft_per_px": ft_per_px,
        "scale_ft_per_in": meta["scale_ft_per_in"],
        "n_parcels": len(polys),
        "total_acres": round(sum(p["area_acres_scale"] for p in polys), 1),
        "rejected": rej, "parcels": polys,
    }
    json.dump(out, open(os.path.join(C.WORK_DIR, f"{sheet}.polys.json"), "w"))

    if dbg:
        prev = cv2.cvtColor(face, cv2.COLOR_GRAY2BGR)
        for p in polys:
            for ri, ring in enumerate(p["rings"]):
                pts = np.array(ring, np.int32)
                col = (0, 0, 255) if ri else (0, 160, 0)
                cv2.polylines(prev, [pts], True, col, max(2, int(dpi / 200)))
        sc = 1600 / max(H, W)
        prev = cv2.resize(prev, (int(W * sc), int(H * sc)))
        d = os.path.join(C.QA_DIR, "vectorize"); os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f"{sheet}.poly.png"), prev)
    return out


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dbg = "--dbg" in sys.argv
    sheets = args or C.PARCEL_SHEETS
    for s in sheets:
        o = vectorize(s, dbg=dbg)
        print(f"{s:4} {o['n_parcels']:4d} parcels  total~{o['total_acres']:8.1f} ac  "
              f"ft/px={o['ft_per_px']:.4f}  rej={o['rejected']}")
