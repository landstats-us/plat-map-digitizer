"""Stage 3: vectorize parcel polygons from each sheet's linework raster.

Clean-wall lots-to-centreline watershed (2026 upgrade for Livermore):
  1. ink -> walls; bridge hairline + dashed gaps (morphological closing + short H/V
     directional closes at ~150 dpi equiv so it stays fast on 9000x7200 scans!).
  2. Drop isolated small text / swamp-tuft / speck components from `wall_clean` AFTER
     directional dash bridging (dashed lot lines stay merged as long walls, whereas
     isolated lot digits / "44.07 AC" / swamp tufts disappear so they NEVER split a
     real lot into fragments or create fake 0.07-ac letter-box blobs!).
  3. Distance-transform `~wall_clean`; seed one core per lot (14 ft rural / 10 ft urban)
     and run cv2.watershed on the clean binary wall image (not the raw noisy text!).
  4. Reject road corridors, text outlines, slivers, and noise (<0.25 ac rural,
     <0.04 ac urban), while keeping real exterior+hole rings (RETR_CCOMP).
"""
from __future__ import annotations
import json
import os
import sys
import numpy as np
import cv2
from scipy import ndimage
import config as C

# Rural vs urban thresholds
CORE_RADIUS_FT_RURAL = 16.0
CORE_RADIUS_FT_URBAN = 10.0
MIN_PARCEL_ACRES_RURAL = 0.25
MIN_PARCEL_ACRES_URBAN = 0.04
MIN_WIDTH_FT_RURAL = 18.0
MIN_WIDTH_FT_URBAN = 12.0
ROAD_ASPECT = 5.0
ROAD_MAX_WIDTH_FT = 70.0
TEXT_MAX_COMPACT = 0.12
TEXT_MAX_ACRES = 1.0


def load_frame(sheet):
    with open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")) as f:
        return json.load(f)


def build_walls(face, dpi, flattened, is_urban=False):
    # Work at 2x smaller resolution? No, 150 dpi is 4x faster and preserves 1px lines via MIN pool!
    # Wait: use exact max-ink downsampling (min of 2x2 gray) so hairline 1px boundaries NEVER vanish.
    H, W = face.shape
    ds = 2 if max(H, W) > 5000 else 1
    if ds == 2:
        Hh, Wh = (H // 2) * 2, (W // 2) * 2
        f2 = face[:Hh, :Wh].reshape(Hh // 2, 2, Wh // 2, 2).min(axis=(1, 3))
        edpi = dpi / 2.0
    else:
        f2 = face
        edpi = dpi

    thr = 175 if flattened else 135
    ink = (f2 < thr).astype(np.uint8)
    # Remove tiny noise specks before closing
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    speck = max(2, int((edpi / 150) ** 2 * 2))
    lut = np.ones(n, dtype=np.uint8)
    lut[0] = 0
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < speck:
            lut[i] = 0
    ink = lut[lbl]

    # Bridge hairline gaps + dashed lot lines (H, V, and mild close)
    k = max(3, int(round(edpi / 75)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, ker)
    dash = max(5, int(round(edpi / 22)))
    if dash % 2 == 0:
        dash += 1
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (dash, 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, dash))
    wall = (
        closed
        | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, hk)
        | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, vk)
    )
    # Diagonal short close (fast at 150 dpi!) for slanted dashed lot lines
    dd = max(5, int(round(edpi / 28)))
    if dd % 2 == 0:
        dd += 1
    d1 = np.eye(dd, dtype=np.uint8)
    d2 = np.fliplr(d1)
    wall = wall | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, d1) | cv2.morphologyEx(closed, cv2.MORPH_CLOSE, d2)

    # Drop isolated text / digit / swamp-tuft blobs that are NOT connected to any wall line
    nC, lbl2, st, _ = cv2.connectedComponentsWithStats(wall, 8)
    lut2 = np.zeros(nC, dtype=np.uint8)
    min_span = int(edpi * (0.28 if is_urban else 0.24))
    min_area = int(edpi * (1.2 if is_urban else 0.9))
    for i in range(1, nC):
        bw = st[i, cv2.CC_STAT_WIDTH]
        bh = st[i, cv2.CC_STAT_HEIGHT]
        ar = st[i, cv2.CC_STAT_AREA]
        if max(bw, bh) >= min_span or ar >= min_area:
            lut2[i] = 1
    wall_clean = lut2[lbl2]
    return wall_clean, f2, ds


def _rings_from_mask(m, ds):
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts or hier is None:
        return None
    hier = hier[0]
    tops = [i for i in range(len(cnts)) if hier[i][3] == -1]
    if not tops:
        return None
    ei = max(tops, key=lambda i: cv2.contourArea(cnts[i]))
    ext = cnts[ei]
    peri = cv2.arcLength(ext, True)
    eps = max(1.0, 0.0012 * peri)

    def simp(c):
        a = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        return a * ds

    ext_s = simp(ext)
    if len(ext_s) < 3:
        return None
    holes = []
    ch = hier[ei][2]
    while ch != -1:
        if cv2.contourArea(cnts[ch]) * ds * ds > 16:
            h = simp(cnts[ch])
            if len(h) >= 3:
                holes.append(h.tolist())
        ch = hier[ch][0]
    return ext_s, holes, ext


def vectorize(sheet, dbg=False):
    meta = load_frame(sheet)
    dpi = meta["dpi"]
    fr = meta["frame_px"]
    is_urban = sheet.startswith("U")
    gray = cv2.imread(os.path.join(C.RASTER_DIR, f"{sheet}.png"), cv2.IMREAD_GRAYSCALE)
    x0, y0, x1, y1 = fr
    pad = max(3, int(dpi / 100))
    face = gray[y0 + pad:y1 - pad, x0 + pad:x1 - pad]
    H, W = face.shape
    ppi = (meta["ppi_x"] + meta["ppi_y"]) / 2.0
    ft_per_px = meta["scale_ft_per_in"] / ppi

    wall_clean, _, ds = build_walls(face, dpi, meta.get("flattened", False), is_urban=is_urban)
    h2, w2 = wall_clean.shape
    ft2 = ft_per_px * ds
    free = (wall_clean == 0).astype(np.uint8)
    dt = cv2.distanceTransform(free, cv2.DIST_L2, 5)

    core_ft = CORE_RADIUS_FT_URBAN if is_urban else CORE_RADIUS_FT_RURAL
    min_ac = MIN_PARCEL_ACRES_URBAN if is_urban else MIN_PARCEL_ACRES_RURAL
    min_w_ft = MIN_WIDTH_FT_URBAN if is_urban else MIN_WIDTH_FT_RURAL

    core_px = max(2.5, core_ft / ft2)
    cores = (dt > core_px).astype(np.uint8)
    ncc, markers = cv2.connectedComponents(cores, 8)
    markers = markers.astype(np.int32)
    bw_bgr = cv2.cvtColor(((1 - wall_clean) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.watershed(bw_bgr, markers)

    min_area_px = max(25, int(min_ac * 43560 / (ft2 ** 2)))
    max_area_px = 0.985 * h2 * w2
    min_inradius = (min_w_ft / 2.0) / ft2

    slices = ndimage.find_objects(np.maximum(markers, 0))
    BORD = 2
    polys = []
    rej = {"area": 0, "sliver": 0, "road": 0, "text": 0, "degenerate": 0}
    for k_id in range(1, ncc):
        sl = slices[k_id - 1]
        if sl is None:
            continue
        ys, xs = sl
        oy = max(ys.start - BORD, 0)
        ox = max(xs.start - BORD, 0)
        oy1 = min(ys.stop + BORD, h2)
        ox1 = min(xs.stop + BORD, w2)
        sub = (markers[oy:oy1, ox:ox1] == k_id).astype(np.uint8)
        a_px0 = int(sub.sum())
        if a_px0 < min_area_px or a_px0 > max_area_px:
            rej["area"] += 1
            continue
        if cv2.distanceTransform(sub, cv2.DIST_L2, 3).max() < min_inradius:
            rej["sliver"] += 1
            continue
        rings = _rings_from_mask(sub, ds)
        if rings is None:
            rej["degenerate"] += 1
            continue
        ext_s, holes, ext = rings
        px_area = float(cv2.contourArea(ext)) * ds * ds
        hole_px = sum(cv2.contourArea(np.array(h, np.int32)) for h in holes)
        net_px = max(px_area - hole_px, 0.0)
        if net_px < min_area_px * ds * ds:
            rej["area"] += 1
            continue
        peri = cv2.arcLength(ext, True) * ds
        (rw, rh) = cv2.minAreaRect(ext)[1]
        short_ft = min(rw, rh) * ft2
        aspect = max(rw, rh) / max(min(rw, rh), 1.0)
        compact = 4 * np.pi * px_area / (peri * peri) if peri > 0 else 0.0
        a_ac = net_px * ft_per_px ** 2 / 43560.0
        if aspect > ROAD_ASPECT and short_ft < ROAD_MAX_WIDTH_FT:
            rej["road"] += 1
            continue
        if compact < TEXT_MAX_COMPACT and a_ac < TEXT_MAX_ACRES:
            rej["text"] += 1
            continue
        ext_s = ext_s + [ox * ds, oy * ds]
        holes = [(np.array(h, np.int32) + [ox * ds, oy * ds]).tolist() for h in holes]
        x, y, bw, bh = cv2.boundingRect(ext_s.astype(np.int32))
        touches = (x <= ds + 1 or y <= ds + 1 or x + bw >= W - ds - 2 or y + bh >= H - ds - 2)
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
        "core_radius_ft": core_ft, "wall_ds": ds,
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
        print(
            f"{s:5}: {o['n_parcels']:4d} parcels  total~{o['total_acres']:9.1f} ac  "
            f"ft/px={o['ft_per_px']:.4f}  {'FLAT' if o['flattened'] else '1bit'}  rej={o['rejected']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
