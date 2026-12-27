"""Targeted second-pass glm-ocr refinement (<= 4 workers) for unmatched/missing lots.

Fixes two known v2 failure modes:
  1. Large rural lots (> 950 px) where single-cluster zoom picked a road/brook name
     ("Settlement Road", "St. Mary's Brook", "Cyr Road") instead of the bold lot number.
     We re-OCR the FULL masked polygon (resized to max 1024 px) AND up to 3 bold compact
     text clusters (skipping wide road-name strings).
  2. Small/medium polygons where a street/dimension text dominated the single OCR reply:
     we check ALL returned lines against the sheet's *missing* tax-roll lot numbers.

Updates data/vanburen/intermediate/labeled_polys/map_<S>.geojsonl in place and caches in
data/vanburen/intermediate/ocr_refine_cache.json.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import re
import time
import cv2
import numpy as np
from shapely.geometry import shape
import config as C
import geo_utils as G
import ocr_labels as OL

REFINE_CACHE = os.path.join(C.WORK_DIR, "ocr_refine_cache.json")


def _extract_candidates(raw: str) -> list[str]:
    if not raw:
        return []
    txt = raw.replace("```markdown", "").replace("```", "").strip().upper()
    if not txt or txt in ("---", "-", "?"):
        return []
    # Skip explicit cross-sheet cutouts!
    if any(ph in txt for ph in ("PART OF TAX MAP", "TAX MAP", "SEE TAX", "ST. JOHN", "ST JOHN")):
        return []
    out = []
    for line in txt.splitlines():
        ln = re.sub(r"\b\d+(?:\.\d+)?\s*['’′\"]", " ", line)
        for tok in ln.split():
            tok = tok.strip(".,;:()[]{}`\"*#_")
            if re.match(r"^\d{1,3}[A-Z]{0,2}$", tok):
                out.append(C.norm_lot(tok))
    return out


def _make_multi_crops(im: np.ndarray, geom_utm, tf: dict, is_rural: bool) -> list[np.ndarray]:
    H, W = im.shape
    polys = [geom_utm] if geom_utm.geom_type == "Polygon" else list(geom_utm.geoms)
    all_pts, poly_px, hole_px = [], [], []
    for p in polys:
        ext = G.utm_pts_to_px(np.asarray(p.exterior.coords, dtype=np.float64)[:, :2], tf)
        poly_px.append(ext.astype(np.int32)); all_pts.append(ext)
        for h in p.interiors:
            hole_px.append(G.utm_pts_to_px(np.asarray(h.coords, dtype=np.float64)[:, :2], tf).astype(np.int32))
    if not all_pts:
        return []
    cat = np.vstack(all_pts)
    pad = 14
    x0 = max(0, int(np.floor(cat[:, 0].min())) - pad)
    y0 = max(0, int(np.floor(cat[:, 1].min())) - pad)
    x1 = min(W, int(np.ceil(cat[:, 0].max())) + pad)
    y1 = min(H, int(np.ceil(cat[:, 1].max())) + pad)
    if x1 <= x0 + 6 or y1 <= y0 + 6:
        return []
    sub = im[y0:y1, x0:x1].copy()
    mask = np.zeros(sub.shape, dtype=np.uint8)
    for ext in poly_px:
        cv2.fillPoly(mask, [ext - np.array([x0, y0])], 255)
    for hp in hole_px:
        cv2.fillPoly(mask, [hp - np.array([x0, y0])], 0)
    sh, sw = mask.shape
    if max(sh, sw) <= 1800:
        ck = 25 if is_rural else 39
        cm = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck)))
        if int((cm > 0).sum()) <= max(1, int((mask > 0).sum())) * 2.1:
            mask = cm
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1) if min(sh, sw) > 20 else mask
    masked = np.full(sub.shape, 255, dtype=np.uint8)
    masked[mask > 0] = sub[mask > 0]
    ink = (masked < 180).astype(np.uint8)
    if int(ink.sum()) < 30:
        return []

    crops = []
    # Crop 1: FULL masked polygon resized to max 1024px (only if big enough to have missed text!)
    mh, mw = masked.shape
    sc = min(1024.0 / max(mh, mw), 1.0) if max(mh, mw) > 1024 else (220.0 / max(mh, mw) if max(mh, mw) < 160 else 1.0)
    full = cv2.resize(masked, (max(8, int(mw * sc)), max(8, int(mh * sc))),
                      interpolation=(cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC))
    crops.append(cv2.copyMakeBorder(full, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255))

    # Crops 2..4: top 3 compact bold clusters (aspect <= 3.2, skipping wide road labels!)
    if max(sh, sw) > 850:
        n, cc, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
        t_ink = np.zeros_like(ink)
        for i in range(1, n):
            a = stats[i, cv2.CC_STAT_AREA]
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            if 20 <= a <= 9000 and 8 <= w <= 160 and 12 <= h <= 160:
                t_ink[cc == i] = 1
        if t_ink.sum() >= 30:
            dil = cv2.dilate(t_ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (36, 26)))
            nd, ccd, std, _ = cv2.connectedComponentsWithStats(dil, 8)
            scored = []
            for i in range(1, nd):
                bw = int(std[i, cv2.CC_STAT_WIDTH])
                bh = int(std[i, cv2.CC_STAT_HEIGHT])
                bx = int(std[i, cv2.CC_STAT_LEFT])
                by = int(std[i, cv2.CC_STAT_TOP])
                asp = bw / max(1.0, bh)
                sc_i = int(t_ink[ccd == i].sum())
                if asp > 3.2 and bw > 220:
                    sc_i = int(sc_i * 0.25)  # demote long road names!
                if sc_i >= 40:
                    scored.append((sc_i, bx, by, bw, bh))
            scored.sort(reverse=True)
            for _, bx, by, bw, bh in scored[:3]:
                pd = 50
                sub_c = masked[max(0, by - pd):min(sh, by + bh + pd), max(0, bx - pd):min(sw, bx + bw + pd)]
                ch, cw = sub_c.shape
                if max(ch, cw) < 150:
                    r = 220.0 / max(ch, cw)
                    sub_c = cv2.resize(sub_c, (max(8, int(cw * r)), max(8, int(ch * r))), interpolation=cv2.INTER_CUBIC)
                elif max(ch, cw) > 700:
                    r = 700.0 / max(ch, cw)
                    sub_c = cv2.resize(sub_c, (max(8, int(cw * r)), max(8, int(ch * r))), interpolation=cv2.INTER_AREA)
                crops.append(cv2.copyMakeBorder(sub_c, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255))
    return crops


def main():
    t0 = time.time()
    tfs = G.load_transforms()
    tr = json.load(open(C.TAX_ROLL_JSON))
    valid_by_map: dict[str, set[str]] = {}
    for r in tr["records"]:
        if r["map"] and r["lot"]:
            valid_by_map.setdefault(r["map"], set()).add(r["lot"])

    cache = json.load(open(REFINE_CACHE)) if os.path.exists(REFINE_CACHE) else {}
    lab_dir = os.path.join(C.WORK_DIR, "labeled_polys")

    # Collect jobs for unmatched/unlabeled polygons on sheets with missing tax-roll lots
    jobs = []
    sheet_feats = {}
    missing_by_map = {}
    for s in C.ALL_SHEETS:
        feats = G.read_geojsonl(os.path.join(lab_dir, f"map_{s}.geojsonl"))
        sheet_feats[s] = feats
        vset = valid_by_map.get(s, set())
        matched = {f["properties"]["lot_norm"] for f in feats if f["properties"].get("in_tax_roll")}
        miss = vset - matched
        missing_by_map[s] = miss
        if not miss:
            continue
        im = cv2.imread(C.sheet_img_path(s), cv2.IMREAD_GRAYSCALE)
        tf = tfs[s]
        is_rural = s in C.RURAL_SHEETS
        for idx, ft in enumerate(feats):
            p = ft["properties"]
            if p.get("in_tax_roll"):
                continue
            if p.get("road_ov", 0.0) >= 0.72:
                continue
            # Also skip explicit "Part of Tax Map" cutouts already cleanly read
            if any(ph in (p.get("ocr_raw") or "").upper() for ph in ("PART OF TAX MAP", "TAX MAP", "SEE TAX")):
                continue
            # Only refine polygons big enough to possibly be a real lot
            if p["area_ac"] < (0.15 if is_rural else 0.03):
                continue
            crops = _make_multi_crops(im, shape(ft["geometry"]), tf, is_rural)
            for ci, crop in enumerate(crops):
                ck = f"r1:{s}:{p['poly_idx']}:{ci}:{p['area_px']}"
                if ck in cache:
                    continue
                jobs.append((ck, s, idx, ci, crop))

    print(f"Refine OCR jobs: {len(jobs)} (workers={C.OCR_WORKERS})")
    done = 0
    if jobs:
        with ThreadPoolExecutor(max_workers=C.OCR_WORKERS) as ex:
            futs = [ex.submit(lambda j: (j[0], OL._call_glm_ocr(j[4])), j) for j in jobs]
            for fut in as_completed(futs):
                ck, raw = fut.result()
                cache[ck] = raw.strip()
                done += 1
                if done % 200 == 0 or done == len(jobs):
                    print(f"  refine {done}/{len(jobs)} ({time.time() - t0:.1f}s)")
                    with open(REFINE_CACHE, "w") as f:
                        json.dump(cache, f)
    with open(REFINE_CACHE, "w") as f:
        json.dump(cache, f)

    # Apply newly discovered missing lots!
    upgraded = 0
    for s in C.ALL_SHEETS:
        feats = sheet_feats[s]
        vset = valid_by_map.get(s, set())
        miss = set(missing_by_map[s])
        if not miss:
            continue
        sheet_up = 0
        for ft in feats:
            p = ft["properties"]
            if p.get("in_tax_roll"):
                continue
            if any(ph in (p.get("ocr_raw") or "").upper() for ph in ("PART OF TAX MAP", "TAX MAP", "SEE TAX")):
                continue
            cands = []
            raws = []
            for ci in range(4):
                ck = f"r1:{s}:{p['poly_idx']}:{ci}:{p['area_px']}"
                if ck in cache:
                    raw = cache[ck]
                    raws.append(raw)
                    cands.extend(_extract_candidates(raw))
            # First prefer a candidate still in `miss`, then any candidate in `vset`
            hit = None
            for c in cands:
                if c in miss:
                    hit = c
                    break
            if hit is None:
                for c in cands:
                    if c in vset:
                        hit = c
                        break
            if hit is not None:
                p["ocr_lot"] = hit
                p["lot_norm"] = hit
                p["in_tax_roll"] = True
                p["ocr_raw"] = (p.get("ocr_raw") or "") + " | REF:" + ";".join(r[:30] for r in raws if r)
                miss.discard(hit)
                sheet_up += 1
                upgraded += 1
        if sheet_up > 0:
            G.write_geojsonl(os.path.join(lab_dir, f"map_{s}.geojsonl"), feats)
            print(f"  M{s:>3s}: +{sheet_up} recovered lots (still missing {len(miss)})")
    print(f"Total recovered in refine pass: +{upgraded} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
