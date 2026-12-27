"""Hybrid multi-scale region polygonizer for Windsor, ME tax maps.

Uses:
  1. Primary mask at 100 dpi (4x min-pool of 400 dpi raster) with Euclidean disk
     closing (r=2.5 px ~= 25 ft on rural, 5 ft on urban) so small lots stay crisp
     and separated.
  2. Leak-recovery mask at 50 dpi (8x min-pool) with Euclidean disk closing
     (r=1.5 px) ONLY inside the primary mask's exterior/road background component.
     This rescues large parcels whose dashed/brook/matchline boundaries leaked at
     higher resolution (e.g. R01-45, R04-6, R06-74, R07-23, R10-13, R11-5, R12-9/10)
     with ZERO overlap against the crisp 100-dpi parcels.
  3. Clean interior-hole handling (no sliver holes) and distance-transform width
     filtering to reject road ribbons and narrow slivers.

Coordinates stored in original 400-dpi face-pixel space so they align directly
with extract_labels.py and raster crops for glm-ocr.

Outputs:
  data/windsor/work/<sheet>.polys.json
  qa/windsor/vec_<sheet>.png
"""
from __future__ import annotations
import json
import os
import sys
import time
import cv2
import numpy as np

cv2.setNumThreads(1)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C


def disk_close(binary: np.ndarray, radius: float) -> np.ndarray:
    """Exact Euclidean disk closing via linear-time distanceTransform."""
    d1 = cv2.distanceTransform((binary == 0).astype(np.uint8), cv2.DIST_L2, 3)
    dil = (d1 <= radius).astype(np.uint8)
    d2 = cv2.distanceTransform(dil, cv2.DIST_L2, 3)
    return (d2 > radius).astype(np.uint8)


def remove_specks(ink: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 1:
        return ink
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    keep = np.ones(n, dtype=np.uint8)
    keep[0] = 0
    keep[1:][stats[1:, cv2.CC_STAT_AREA] < min_area] = 0
    return keep[lbl]


def extract_components(bg: np.ndarray, road_label: int, comp: np.ndarray, cstats: np.ndarray,
                       scale_factor: int, ft_per_px_full: float,
                       min_area_ac: float, max_area_frac: float, min_width_ft: float,
                       source_tag: str, start_id: int) -> tuple[list[dict], dict]:
    H, W = bg.shape
    ft_per_px = ft_per_px_full * scale_factor
    ac_per_px = (ft_per_px ** 2) / 43560.0
    min_area_px = max(8, int(min_area_ac / ac_per_px))
    max_area_px = int(max_area_frac * H * W)
    min_inradius_px = (min_width_ft / 2.0) / ft_per_px

    polys = []
    rej = {"area": 0, "sliver": 0, "degenerate": 0}
    nc = cstats.shape[0]
    nid = start_id
    for i in range(1, nc):
        if i == road_label:
            continue
        a = int(cstats[i, cv2.CC_STAT_AREA])
        if a < min_area_px or a > max_area_px:
            rej["area"] += 1
            continue
        rx, ry, rw, rh = (
            int(cstats[i, cv2.CC_STAT_LEFT]),
            int(cstats[i, cv2.CC_STAT_TOP]),
            int(cstats[i, cv2.CC_STAT_WIDTH]),
            int(cstats[i, cv2.CC_STAT_HEIGHT]),
        )
        # Skip huge full-edge rectangular artifacts that touch >= 3 frame borders
        touches_n = (rx <= 1) + (ry <= 1) + (rx + rw >= W - 1) + (ry + rh >= H - 1)
        if touches_n >= 3 and a > 0.25 * H * W:
            rej["area"] += 1
            continue
        sub = (comp[ry:ry + rh, rx:rx + rw] == i).astype(np.uint8)
        dt = cv2.distanceTransform(sub, cv2.DIST_L2, 3)
        if dt.max() < min_inradius_px:
            rej["sliver"] += 1
            continue
        # Pad 1px so contours touching the bbox edge stay intact
        sub_p = np.pad(sub, 1, mode="constant", constant_values=0)
        cnts, _ = cv2.findContours(sub_p, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            rej["degenerate"] += 1
            continue
        c = max(cnts, key=cv2.contourArea)
        # Offset back from padded sub-crop to face coordinates
        c = c - 1
        c[:, 0, 0] += rx
        c[:, 0, 1] += ry
        peri = cv2.arcLength(c, True)
        eps = max(0.8, 0.0012 * peri)
        approx = cv2.approxPolyDP(c, eps, True)
        if len(approx) < 3:
            rej["degenerate"] += 1
            continue
        pts_full = (approx.reshape(-1, 2).astype(float) + 0.5) * scale_factor
        px_area_ds = float(cv2.contourArea(approx))
        if px_area_ds <= 0:
            rej["degenerate"] += 1
            continue
        hull = cv2.convexHull(approx)
        hull_area = float(cv2.contourArea(hull)) or 1.0
        solidity = px_area_ds / hull_area
        acres = px_area_ds * ac_per_px
        touches = (rx <= 1 or ry <= 1 or rx + rw >= W - 1 or ry + rh >= H - 1)
        # Also compute interior point via max of distance transform (guaranteed inside concave lots!)
        _, _, _, max_loc = cv2.minMaxLoc(dt)
        in_x = (rx + max_loc[0] + 0.5) * scale_factor
        in_y = (ry + max_loc[1] + 0.5) * scale_factor
        # Compute centroid in full px
        M = cv2.moments(approx)
        if M["m00"] != 0:
            cx_f = (M["m10"] / M["m00"] + 0.5) * scale_factor
            cy_f = (M["m01"] / M["m00"] + 0.5) * scale_factor
        else:
            cx_f, cy_f = in_x, in_y

        polys.append({
            "id": nid,
            "ring_px": [[round(float(x), 1), round(float(y), 1)] for x, y in pts_full],
            "px_area": round(px_area_ds * (scale_factor ** 2), 1),
            "area_acres_scale": round(acres, 3),
            "centroid_px": [round(float(cx_f), 1), round(float(cy_f), 1)],
            "interior_px": [round(float(in_x), 1), round(float(in_y), 1)],
            "bbox_px": [
                rx * scale_factor,
                ry * scale_factor,
                rw * scale_factor,
                rh * scale_factor,
            ],
            "n_vertices": int(len(approx)),
            "solidity": round(solidity, 3),
            "edge_touch": bool(touches),
            "vec_source": source_tag,
        })
        nid += 1
    return polys, rej


def vectorize_sheet(sheet: str, save_qa: bool = True) -> dict:
    t0 = time.time()
    meta = json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))
    dpi = meta["dpi"]
    x0, y0, x1, y1 = meta["frame_px"]
    pad = max(3, int(dpi / 100))
    gray = cv2.imread(os.path.join(C.RASTER_DIR, f"{sheet}.png"), cv2.IMREAD_GRAYSCALE)
    face = gray[y0 + pad:y1 - pad, x0 + pad:x1 - pad]
    H, W = face.shape
    ppi = (meta["ppi_x"] + meta["ppi_y"]) / 2.0
    ft_per_px_full = meta["scale_ft_per_in"] / ppi
    is_urban = sheet.startswith("U")

    # --- Level 1: 4x min-pool (100 dpi) ---
    s1 = 4
    h4, w4 = H // s1, W // s1
    f4 = face[:h4 * s1, :w4 * s1].reshape(h4, s1, w4, s1).min(axis=(1, 3))
    ink4 = remove_specks((f4 < 180).astype(np.uint8), min_area=2)
    r1 = 2.0 if is_urban else 2.0
    walls4 = disk_close(ink4, r1)
    bg4 = (walls4 == 0).astype(np.uint8)
    nc4, comp4, cstats4, _ = cv2.connectedComponentsWithStats(bg4, 4)
    areas4 = cstats4[1:, cv2.CC_STAT_AREA]
    road4 = int(np.argmax(areas4)) + 1 if len(areas4) else -1

    min_ac = 0.02 if is_urban else 0.04
    min_w_ft = 10.0 if is_urban else 14.0
    polys1, rej1 = extract_components(
        bg4, road4, comp4, cstats4, s1, ft_per_px_full,
        min_area_ac=min_ac, max_area_frac=0.55, min_width_ft=min_w_ft,
        source_tag="f4", start_id=1,
    )

    # Track occupied mask at 8x (50 dpi) so Level 2 never overlaps Level 1 parcels
    s2 = 8
    h8, w8 = H // s2, W // s2
    occ8 = np.zeros((h8, w8), dtype=np.uint8)
    for p in polys1:
        pts8 = np.array(p["ring_px"], dtype=np.float32) / s2
        cv2.fillPoly(occ8, [np.round(pts8).astype(np.int32)], 1)

    # --- Level 2: 8x min-pool (50 dpi) for leak recovery (rural sheets + urban large edge lots) ---
    f8 = face[:h8 * s2, :w8 * s2].reshape(h8, s2, w8, s2).min(axis=(1, 3))
    ink8 = (f8 < 180).astype(np.uint8)
    r2 = 1.5
    walls8 = disk_close(ink8, r2)
    bg8 = (walls8 == 0).astype(np.uint8)
    nc8, comp8, cstats8, _ = cv2.connectedComponentsWithStats(bg8, 4)
    areas8 = cstats8[1:, cv2.CC_STAT_AREA]
    road8 = int(np.argmax(areas8)) + 1 if len(areas8) else -1

    # Keep only f8 components whose pixels are mostly unoccupied by f4 parcels
    polys2 = []
    rej2 = {"occupied": 0, "area": 0, "sliver": 0, "degenerate": 0}
    ft_per_px_8 = ft_per_px_full * s2
    ac_per_px_8 = (ft_per_px_8 ** 2) / 43560.0
    min_ac_2 = 0.25 if is_urban else 0.50
    min_area_px2 = max(10, int(min_ac_2 / ac_per_px_8))
    nid = len(polys1) + 1

    # Pre-check each component efficiently using its bbox
    for i in range(1, nc8):
        if i == road8:
            continue
        a = int(cstats8[i, cv2.CC_STAT_AREA])
        if a < min_area_px2 or a > int(0.65 * h8 * w8):
            continue
        rx, ry, rw, rh = (
            int(cstats8[i, cv2.CC_STAT_LEFT]),
            int(cstats8[i, cv2.CC_STAT_TOP]),
            int(cstats8[i, cv2.CC_STAT_WIDTH]),
            int(cstats8[i, cv2.CC_STAT_HEIGHT]),
        )
        cmask = (comp8[ry:ry + rh, rx:rx + rw] == i)
        occ_sub = occ8[ry:ry + rh, rx:rx + rw]
        unocc_frac = 1.0 - (occ_sub[cmask].sum() / float(a))
        if unocc_frac < 0.70:
            rej2["occupied"] += 1
            continue
        # Extract ONLY the unoccupied part so zero overlap is guaranteed even if partially merged
        # Wait: if a tiny corner of an f4 parcel touched it, subtracting occ_sub avoids overlap cleanly
        free_sub = (cmask & (occ_sub == 0)).astype(np.uint8)
        # Re-label free_sub to keep substantial pieces only
        fn, flbl, fstats, _ = cv2.connectedComponentsWithStats(free_sub, 4)
        for j in range(1, fn):
            fa = int(fstats[j, cv2.CC_STAT_AREA])
            if fa < min_area_px2:
                continue
            frx, fry, frw, frh = (
                int(fstats[j, cv2.CC_STAT_LEFT]),
                int(fstats[j, cv2.CC_STAT_TOP]),
                int(fstats[j, cv2.CC_STAT_WIDTH]),
                int(fstats[j, cv2.CC_STAT_HEIGHT]),
            )
            sub_j = (flbl[fry:fry + frh, frx:frx + frw] == j).astype(np.uint8)
            dt = cv2.distanceTransform(sub_j, cv2.DIST_L2, 3)
            if dt.max() < ((min_w_ft / 2.0) / ft_per_px_8):
                rej2["sliver"] += 1
                continue
            sub_p = np.pad(sub_j, 1, mode="constant", constant_values=0)
            cnts, _ = cv2.findContours(sub_p, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            c = max(cnts, key=cv2.contourArea) - 1
            c[:, 0, 0] += rx + frx
            c[:, 0, 1] += ry + fry
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, max(0.8, 0.0012 * peri), True)
            if len(approx) < 3:
                continue
            pts_full = (approx.reshape(-1, 2).astype(float) + 0.5) * s2
            px_area_ds = float(cv2.contourArea(approx))
            if px_area_ds <= 0:
                continue
            acres = px_area_ds * ac_per_px_8
            if acres < min_ac_2:
                continue
            hull = cv2.convexHull(approx)
            solidity = px_area_ds / (float(cv2.contourArea(hull)) or 1.0)
            _, _, _, max_loc = cv2.minMaxLoc(dt)
            in_x = (rx + frx + max_loc[0] + 0.5) * s2
            in_y = (ry + fry + max_loc[1] + 0.5) * s2
            M = cv2.moments(approx)
            cx_f = (M["m10"] / M["m00"] + 0.5) * s2 if M["m00"] else in_x
            cy_f = (M["m01"] / M["m00"] + 0.5) * s2 if M["m00"] else in_y
            touches = (rx + frx <= 1 or ry + fry <= 1 or rx + frx + frw >= w8 - 1 or ry + fry + frh >= h8 - 1)
            polys2.append({
                "id": nid,
                "ring_px": [[round(float(x), 1), round(float(y), 1)] for x, y in pts_full],
                "px_area": round(px_area_ds * (s2 ** 2), 1),
                "area_acres_scale": round(acres, 3),
                "centroid_px": [round(float(cx_f), 1), round(float(cy_f), 1)],
                "interior_px": [round(float(in_x), 1), round(float(in_y), 1)],
                "bbox_px": [(rx + frx) * s2, (ry + fry) * s2, frw * s2, frh * s2],
                "n_vertices": int(len(approx)),
                "solidity": round(solidity, 3),
                "edge_touch": bool(touches),
                "vec_source": "f8_rescue",
            })
            nid += 1

    polys = polys1 + polys2
    out = {
        "sheet": sheet,
        "dpi": dpi,
        "frame_px": [x0, y0, x1, y1],
        "pad_px": pad,
        "face_wh": [W, H],
        "ft_per_px": ft_per_px_full,
        "scale_ft_per_in": meta["scale_ft_per_in"],
        "n_parcels": len(polys),
        "n_f4": len(polys1),
        "n_f8_rescue": len(polys2),
        "total_acres": round(sum(p["area_acres_scale"] for p in polys), 1),
        "f8_rescue_acres": round(sum(p["area_acres_scale"] for p in polys2), 1),
        "rejected_f4": rej1,
        "rejected_f8": rej2,
        "parcels": polys,
    }
    with open(os.path.join(C.WORK_DIR, f"{sheet}.polys.json"), "w") as f:
        json.dump(out, f)

    if save_qa:
        prev = cv2.cvtColor(f8, cv2.COLOR_GRAY2BGR)
        for p in polys:
            pts = np.round(np.array(p["ring_px"], np.float32) / s2).astype(np.int32)
            col = (255, 140, 0) if p["vec_source"] == "f8_rescue" else (0, 180, 0)
            cv2.polylines(prev, [pts], True, col, 1)
        cv2.imwrite(os.path.join(C.QA_DIR, f"vec_{sheet}.png"), prev)

    dt_s = time.time() - t0
    print(f"{sheet:4s}: {len(polys):4d} polys (f4={len(polys1):3d}, f8={len(polys2):2d} +{out['f8_rescue_acres']:6.1f}ac)  "
          f"total={out['total_acres']:7.1f} ac  ({dt_s:.1f}s)", flush=True)
    return out


def main():
    sheets = sys.argv[1:] or C.PARCEL_SHEETS
    tot_n = 0
    tot_r = 0
    tot_ac = 0.0
    for s in sheets:
        o = vectorize_sheet(s, save_qa=True)
        tot_n += o["n_parcels"]
        tot_r += o["n_f8_rescue"]
        if s.startswith("R"):
            tot_ac += o["total_acres"]
    print(f"\nTOTAL: {tot_n} polys ({tot_r} rescued at f8), rural_acres={tot_ac:.1f}")


if __name__ == "__main__":
    main()
