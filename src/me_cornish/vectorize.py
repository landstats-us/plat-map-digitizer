"""Stage 3: vectorize parcel polygons from each sheet's linework raster.

The dominant coverage-loss mode in raster cadastral maps is ROAD LEAKAGE: every
parcel fronts a road, roads are drawn as double-line corridors whose white interior
connects through the whole network and out to the map edge, and where a parcel's
boundary has a gap at the road (driveways, intersections, dashed lot lines) the
parcel's interior merges into that giant background blob and is lost. Windsor's
"largest white region = road, drop it; keep the rest" approach loses every big
road-bounded rural parcel this way (Cornish lot 10A alone is 361 acres).

This vectorizer fixes that with a road-sealing watershed:

  1. ink -> walls; bridge hairline + dashed gaps (morphological closing).
  2. SEAL: any white pixel within R feet of a wall becomes wall too. This fills the
     thin road corridors and, crucially, the road INTERSECTIONS, so each parcel is
     now a disconnected white "core" (eroded inward by R), separated from its
     neighbours and from the exterior.
  3. EXTERIOR by flood-fill from the frame border through the cores (robust; not the
     fragile "largest component"): cores reachable from the border = outside-town +
     un-parcelled margins. The rest are parcel cores.
  4. WATERSHED: use the parcel + exterior cores as seeds and flood back to the
     ORIGINAL ink ridges. Parcels regrow to their drawn boundaries and meet
     neighbours at road midlines -> full coverage, ZERO overlaps by construction.
  5. drop slivers (rivers/streams trace as thin snaking basins) by in-radius +
     solidity; drop noise + page-size blobs by area.

Coordinates are *cropped-frame pixels* (origin = frame top-left). Real-world area
uses the calibrated plot scale (1in=500ft rural / 100ft urban).

Output: data/cornish/work/<sheet>.polys.json
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import cv2
import config as C

ROAD_SEAL_FT = 20.0          # half the typical drawn road corridor (rural ~33-50ft)
RECOVER_NECK_FT = 55.0       # half-width of the gap "necks" by which the exterior
                             # flood swallows interior parcels; cut them to recover
MIN_PARCEL_ACRES = 0.02      # drop noise basins
MIN_WIDTH_FT = 10.0          # in-radius sliver floor (drops thin river/stream traces)
MIN_SOLIDITY_BIG = 0.10      # large + very concave (snaking) => water trace, drop
# reject features that are clearly NOT parcels:
ROAD_ASPECT = 6.0            # long:short of the min-area rect — a road corridor is elongated
ROAD_MAX_WIDTH_FT = 80.0     # ...and narrower than a parcel (drops road/ROW strips)
TEXT_MAX_COMPACT = 0.11      # Polsby-Popper 4*pi*A/P^2 — map lettering snakes (very low)
TEXT_MAX_ACRES = 0.8         # ...and is small; real lots this small are compact


def load_frame(sheet):
    with open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")) as f:
        return json.load(f)


def build_walls(face, dpi, flattened):
    thr = 160 if flattened else 128
    ink = (face < thr).astype(np.uint8)
    # remove isolated text/noise specks so they don't fragment line work
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    speck = max(4, int((dpi / 400) ** 2 * 6))
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < speck:
            ink[lbl == i] = 0
    # bridge hairline + dashed gaps
    k = max(3, int(dpi / 130))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, ker)
    dash = max(7, int(dpi / 40))
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (dash, 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, dash))
    wall = closed | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, hk) \
                  | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, vk)
    return wall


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

    # SEAL roads/corridors: white within R px of a wall becomes wall.
    R = max(4, int(round(ROAD_SEAL_FT / ft_per_px)))
    white = (wall == 0).astype(np.uint8)
    dt = cv2.distanceTransform(white, cv2.DIST_L2, 5)
    sealed = wall | (dt <= R).astype(np.uint8)
    free = (sealed == 0).astype(np.uint8)

    # cores -> connected components; exterior = cores touching the frame border
    ncc, cc = cv2.connectedComponents(free, 4)
    border = np.concatenate([cc[0, :], cc[-1, :], cc[:, 0], cc[:, -1]])
    ext_ids = set(int(v) for v in np.unique(border) if v != 0)
    markers = cc.astype(np.int32)
    nextid = ncc

    # RECOVER interior parcels swallowed by the exterior flood. The flood basin reaches
    # them through thin gap "necks". Distance-transform the exterior and threshold
    # DT>neck to CUT the necks: the exterior core splits into the true exterior (the
    # largest piece) and the swallowed-parcel cores. Re-seed each parcel core that does
    # NOT touch the frame border as a fresh marker, blank the necks to unknown, and let
    # the single main watershed grow every seed to the ink ridges (fast: no per-lobe
    # dilation).
    if ext_ids:
        ext = np.isin(cc, list(ext_ids))
        neck = max(3, int(round(RECOVER_NECK_FT / ft_per_px)))
        dte = cv2.distanceTransform(ext.astype(np.uint8), cv2.DIST_L2, 5)
        core = ((dte > neck) & ext).astype(np.uint8)
        nl, ll, lst, _ = cv2.connectedComponentsWithStats(core, 8)
        if nl > 1:
            ext_seed = next(iter(ext_ids))                 # keep one id as the exterior
            markers[ext] = 0                                # necks/road in ext -> unknown
            true_ext = 1 + int(np.argmax(lst[1:, cv2.CC_STAT_AREA]))
            min_core = max(60, int(0.05 * 43560 / (ft_per_px ** 2)))   # ~0.05 ac core floor
            for i in range(1, nl):
                comp = ll == i
                if i == true_ext or lst[i, cv2.CC_STAT_AREA] < min_core:
                    markers[comp] = ext_seed                # too small -> leave as exterior
                    continue
                touches = (comp[0, :].any() or comp[-1, :].any()
                           or comp[:, 0].any() or comp[:, -1].any())
                if touches:
                    markers[comp] = ext_seed
                else:
                    markers[comp] = nextid; nextid += 1

    # WATERSHED: flood cores back to the original ink ridges (no overlaps).
    cv2.watershed(cv2.cvtColor(face, cv2.COLOR_GRAY2BGR), markers)

    min_area_px = max(120, int(MIN_PARCEL_ACRES * 43560 / (ft_per_px ** 2)))
    max_area_px = int(0.92 * H * W)
    min_inradius = (MIN_WIDTH_FT / 2.0) / ft_per_px

    polys = []
    rej = {"area": 0, "sliver": 0, "water": 0, "road": 0, "text": 0, "degenerate": 0}
    for k_id in range(1, nextid):
        if k_id < ncc and k_id in ext_ids:        # recovered lobes (>= ncc) are kept
            continue
        m = (markers == k_id).astype(np.uint8)
        if int(m.sum()) < min_area_px:
            rej["area"] += 1; continue
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            rej["degenerate"] += 1; continue
        c = max(cnts, key=cv2.contourArea)
        px_area = float(cv2.contourArea(c))
        if px_area < min_area_px or px_area > max_area_px:
            rej["area"] += 1; continue
        x, y, bw, bh = cv2.boundingRect(c)
        sub = m[y:y + bh, x:x + bw]
        if cv2.distanceTransform(sub, cv2.DIST_L2, 3).max() < min_inradius:
            rej["sliver"] += 1; continue
        hull_area = float(cv2.contourArea(cv2.convexHull(c))) or 1.0
        solidity = px_area / hull_area
        # large + very concave snaking outline = a river/stream trace, not a parcel
        if solidity < MIN_SOLIDITY_BIG and px_area > 80 * min_area_px:
            rej["water"] += 1; continue
        peri = cv2.arcLength(c, True)
        # --- reject ROADS and map LETTERING (they are not parcels) ---
        (rw, rh) = cv2.minAreaRect(c)[1]
        short_ft = min(rw, rh) * ft_per_px
        aspect = max(rw, rh) / max(min(rw, rh), 1.0)
        compact = 4 * np.pi * px_area / (peri * peri) if peri > 0 else 0.0   # Polsby-Popper
        a_ac = px_area * ft_per_px ** 2 / 43560.0
        # ROAD: a long, NARROW corridor. Tied to a small width so large irregular lots
        # (which can be elongated but are wide) are NOT mistaken for roads.
        if aspect > ROAD_ASPECT and short_ft < ROAD_MAX_WIDTH_FT:
            rej["road"] += 1; continue
        # TEXT / map lettering: a SMALL, low-compactness snaking outline (a digit/word
        # traced from the ink). The size cap protects large irregular real parcels,
        # which can also have low compactness (river-following lots, long panhandles).
        if compact < TEXT_MAX_COMPACT and a_ac < TEXT_MAX_ACRES:
            rej["text"] += 1; continue
        eps = max(1.5, 0.0012 * peri)
        approx = cv2.approxPolyDP(c, eps, True)
        if len(approx) < 3:
            rej["degenerate"] += 1; continue
        pts = approx.reshape(-1, 2)
        a_px = float(cv2.contourArea(approx))
        touches = (x <= 1 or y <= 1 or x + bw >= W - 1 or y + bh >= H - 1)
        polys.append({
            "id": int(k_id),
            "ring_px": pts.tolist(),
            "px_area": a_px,
            "perim_px": round(peri, 1),
            "area_acres_scale": round(a_px * ft_per_px ** 2 / 43560.0, 3),
            "centroid_px": [float(x + bw / 2), float(y + bh / 2)],
            "bbox_px": [int(x), int(y), int(bw), int(bh)],
            "n_vertices": int(len(approx)),
            "solidity": round(solidity, 3),
            "edge_touch": bool(touches),
        })

    out = {
        "sheet": sheet, "dpi": dpi, "frame_px": fr,
        "face_wh": [W, H], "ft_per_px": ft_per_px,
        "scale_ft_per_in": meta["scale_ft_per_in"], "flattened": meta.get("flattened", False),
        "road_seal_ft": ROAD_SEAL_FT,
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
        sc = 1700 / max(H, W)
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
        print(f"{s}: {o['n_parcels']:4d} parcels  total~{o['total_acres']:8.1f} ac  "
              f"ft/px={o['ft_per_px']:.4f}  {'FLAT' if o['flattened'] else '1bit'}  rej={o['rejected']}")


if __name__ == "__main__":
    main()
