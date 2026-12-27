"""Stage 5 (upgraded): roll-guided parcel labeling with cached OCR reuse and
targeted local glm-ocr (strictly <= 3 concurrent workers) for unlabeled parcels.

Design:
  1. Load valid (map, lot) catalog and deeded taxacres from tax_roll_2027.json.
  2. Reuse all existing PDF vector-text tokens + cached Tesseract tokens in
     data/otisfield/work/<sheet>.labels.json (fast, zero redundant OCR).
  3. Clean OCR noise strictly:
       - Ignore boilerplate / legend / dimension tokens (feet marks, road widths).
       - Reject implausible acreages (MAX_ACREAGE=1200 to allow R10-26 = 1043.88 ac
         and R08-15 = 668 ac; catch dropped decimals like U09 '52 AC' vs 0.52 ac).
       - Canonicalize lot keys by stripping hyphens & leading zeros ('014-L' -> '14L',
         '49-E' -> '49E') while mapping back to exact commitment-book parcelid/lot.
  4. Attach matching tokens to vectorized polygons by point-in-polygon (prefer
     exact tax-roll matches over non-roll tokens; disambiguate when acreage exists).
  5. For polygons still lacking a valid tax-roll lot match, crop the parcel bbox
     from the cached 300-dpi PNG and query local glm-ocr
     (http://localhost:8000/v1/chat/completions, model='glm-ocr', max_workers=3),
     caching raw responses in data/otisfield/work/<sheet>.glm_cache.json.
  6. Assign unclaimed tax-roll accounts ONLY if unique unambiguous match remains
     by (sheet, lot) — never invent fake geometry-to-account links!

Output: updates data/otisfield/work/<sheet>.polys.json (+ .labels_v2.json).
"""
from __future__ import annotations
import base64
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import sys
import time
import urllib.request
import cv2
import numpy as np
from shapely.geometry import Polygon, Point
from shapely.strtree import STRtree
import config as C

ROLL_JSON = os.path.join(C.WORK_DIR, "tax_roll_2027.json")
GLM_URL = "http://localhost:8000/v1/chat/completions"
GLM_MODEL = "glm-ocr"
GLM_WORKERS = 3            # strictly <= 3 concurrent workers (shared server)
MAX_ACREAGE = 1200.0       # R10-26 is 1043.88 ac, R08-15 is 668 ac

BOILERPLATE_RE = re.compile(
    r"(OTISFIELD|MAINE|DONNELL|AUBURN|PROPERTY|SCALE|FEET|NO\s*PARCEL|PARCELS|"
    r"THOMPSON|PLEASANT|SATURDAY|MOOSE|LITTLE|POND|LAKE|RIVER|BROOK|SWAMP|"
    r"ROAD|LANE|STREET|DRIVE|TRAIL|ROUTE|WAY|HILL|CEMETERY|INSERT|HARRISON|"
    r"NORWAY|OXFORD|POLAND|CASCO|NAPLES|C\.?M\.?P\.?|TRANSMISSION|PIPE\s*LINE)",
    re.I,
)
AC_INLINE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:AC\.?|ACRES?)\b", re.I)
# Match lot tokens like 51, 31A, 14-L, 49E, 18B, 35-006, 38.1, 6.2 etc.
LOT_TOK_RE = re.compile(r"\b(\d{1,3}(?:[-.]\d{1,3})?[A-Z]{0,2}(?:-\d{1,3}[A-Z]?)?)\b", re.I)


def canon_lot(s: str | None) -> str:
    """Canonical match key: uppercase, strip hyphens/spaces/leading zeros on base."""
    if not s:
        return ""
    u = str(s).strip().upper()
    # Replace dot with nothing only if it looks like a sublot? Wait: on R06 lot 31.1
    # vs tax roll 31-1 or 38.1 vs 38-001! Keep dots converted to hyphens first.
    u = u.replace(".", "-")
    parts = [p for p in re.split(r"[-\s]+", u) if p]
    out = []
    for p in parts:
        if p in ("TG", "OS", "FL", "FM", "LEASE"):
            continue
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        if m:
            out.append(m.group(1) + m.group(2))
        else:
            out.append(p)
    return "".join(out)


def load_roll_catalog():
    """Return {sheet: {canon_key: [roll_record, ...]}} and {sheet: {canon_key_dot}}."""
    roll = json.load(open(ROLL_JSON))
    cat = defaultdict(lambda: defaultdict(list))
    for r in roll:
        if not r.get("map") or not r.get("lot"):
            continue
        k = canon_lot(r["lot"])
        if k:
            cat[r["map"]][k].append(r)
        # Also index raw without leading zeros in case of e.g. '38-1' vs '38-001'
    return cat


def _ocr_crop_glm(img_bgr: np.ndarray) -> str:
    # Ensure readable max dimension (~560 px) and JPEG/PNG encode
    h, w = img_bgr.shape[:2]
    sc = min(1.0, 560.0 / max(h, w))
    if max(h, w) < 160:
        sc = min(2.0, 260.0 / max(h, w))
    if abs(sc - 1.0) > 0.05:
        interp = cv2.INTER_CUBIC if sc > 1.0 else cv2.INTER_AREA
        img_bgr = cv2.resize(img_bgr, (max(16, int(w * sc)), max(16, int(h * sc))), interpolation=interp)
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        return ""
    b64 = base64.b64encode(buf).decode()
    payload = json.dumps({
        "model": GLM_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Text Recognition:"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]}],
        "max_tokens": 128,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(GLM_URL, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read())
    return (data["choices"][0]["message"]["content"] or "").strip()


def _extract_candidates_from_text(text: str, sheet_cat: dict, area_scale: float):
    """Parse lot candidate(s) and acreage candidate from glm-ocr text."""
    # Remove feet dimensions like 150', 200.5', (100), B123P45
    clean = re.sub(r"\d+(?:\.\d+)?\s*['’′\"]", " ", text)
    clean = re.sub(r"\(\s*\d+(?:\.\d+)?\s*\)", " ", clean)
    clean = re.sub(r"\b[RU]\d{2}A?-\d+\w*\b", " ", clean, flags=re.I)  # cross-sheet ML refs like R-3-81!

    ac = None
    m_ac = AC_INLINE_RE.search(clean)
    if m_ac:
        v = float(m_ac.group(1))
        if 0 < v <= MAX_ACREAGE:
            # Guard dropped decimal (e.g. '52 AC' when polygon is 0.52 ac)
            if area_scale > 0 and v / area_scale > 30 and 0.3 <= (v / 100.0) / area_scale <= 3.0:
                v = round(v / 100.0, 2)
            elif area_scale > 0 and v / area_scale > 5.0 and 0.3 <= (v / 10.0) / area_scale <= 3.0:
                v = round(v / 10.0, 2)
            if area_scale <= 0 or (0.12 <= v / area_scale <= 8.0):
                ac = v
        # Remove the matched acreage substring so it isn't mistaken for a lot number
        clean = clean[: m_ac.start()] + " " + clean[m_ac.end() :]

    lot_hits = []
    # Scrub obvious boilerplate lines
    for line in clean.splitlines():
        if BOILERPLATE_RE.search(line) and not re.search(r"\b\d{1,3}[A-Z]?\b", line):
            continue
        for m in LOT_TOK_RE.finditer(line):
            raw_tok = m.group(1).upper()
            # Skip pure 3-digit numbers that look like footage unless in sheet catalog
            ck = canon_lot(raw_tok)
            if not ck:
                continue
            if ck in sheet_cat:
                lot_hits.append((ck, raw_tok, True))
            elif raw_tok.isdigit() and int(raw_tok) <= 99:
                lot_hits.append((ck, raw_tok, False))
    return lot_hits, ac


def label_sheet(sheet: str, sheet_cat: dict, use_glm: bool = True, max_glm_per_sheet: int = 360):
    pp = os.path.join(C.WORK_DIR, f"{sheet}.polys.json")
    poly_data = json.load(open(pp))
    parcels = poly_data["parcels"]

    # Reset labels cleanly before fusing cached tokens + glm-ocr
    for p in parcels:
        p["lot_id"] = None
        p["lot_canon"] = None
        p["lot_source"] = None
        p["acreage_label"] = None

    # Build polygon spatial index (use buffer(0) defensively)
    geoms, valid_idx = [], []
    for i, p in enumerate(parcels):
        try:
            g = Polygon(p["rings"][0], [r for r in p["rings"][1:]])
            if not g.is_valid:
                g = g.buffer(0)
            if g.is_valid and not g.is_empty and g.area > 0:
                geoms.append(g)
                valid_idx.append(i)
        except Exception:
            pass
    tree = STRtree(geoms) if geoms else None

    # Step 1: Attach cached PDF vector + Tesseract tokens from labels.json
    lp = os.path.join(C.WORK_DIR, f"{sheet}.labels.json")
    cached_tokens = json.load(open(lp))["tokens"] if os.path.exists(lp) else []
    # Also gather per-parcel candidate lists so we prefer tax-roll-valid matches!
    lot_cands = defaultdict(list)  # poly_idx -> list of (is_in_roll, ac_ok, canon, raw_val, src)
    ac_cands = defaultdict(list)

    if tree is not None:
        for t in cached_tokens:
            pt = Point(t["x"], t["y"])
            hits = tree.query(pt)
            for j in hits:
                j = int(j)
                if geoms[j].contains(pt):
                    pi = valid_idx[j]
                    ascale = parcels[pi]["area_acres_scale"]
                    if t["kind"] == "acreage":
                        v = float(t["val"])
                        if 0 < v <= MAX_ACREAGE:
                            # Dropped decimal guard
                            if ascale > 0 and v / ascale > 30 and 0.3 <= (v / 100.0) / ascale <= 3.0:
                                v = round(v / 100.0, 2)
                            if ascale <= 0 or (0.12 <= v / ascale <= 8.0):
                                ac_cands[pi].append(v)
                    elif t["kind"] == "lot":
                        ck = canon_lot(t["val"])
                        if ck:
                            in_roll = ck in sheet_cat
                            lot_cands[pi].append((in_roll, ck, str(t["val"]).upper(), "cached"))
                    break

    # First-pass assignment: take acreage, then best roll-matched lot!
    used_canon = set()
    for pi, acs in ac_cands.items():
        # Pick acreage closest to polygon area_acres_scale
        ascale = parcels[pi]["area_acres_scale"]
        best_ac = min(acs, key=lambda v: abs(np.log((v + 1e-4) / (ascale + 1e-4))))
        parcels[pi]["acreage_label"] = round(best_ac, 2)

    # First assign unambiguous tax-roll matches from cached tokens
    for pi, cands in lot_cands.items():
        roll_cands = [c for c in cands if c[0]]
        if not roll_cands:
            continue
        ac = parcels[pi]["acreage_label"]
        ascale = parcels[pi]["area_acres_scale"]
        ref_ac = ac if ac else ascale
        def score_cand(c):
            ck = c[1]
            recs = sheet_cat[ck]
            # Prefer exact acreage match to tax_roll taxacres when available!
            tax_ac = sum((r["taxacres"] or 0.0) for r in recs)
            if tax_ac > 0 and ref_ac > 0:
                err = abs(np.log((tax_ac + 0.01) / (ref_ac + 0.01)))
            else:
                err = 1.5
            return (0 if ck not in used_canon else 1, err)
        roll_cands.sort(key=score_cand)
        best = roll_cands[0]
        # Accept if reasonably plausible acreage (avoid mis-attaching adjacent lot number)
        recs = sheet_cat[best[1]]
        tax_ac = sum((r["taxacres"] or 0.0) for r in recs)
        # On urban sheets taxacres can be 0/None (e.g. U17 Heniger Park); only reject wild mismatch
        if tax_ac > 0 and ref_ac > 0:
            ratio = tax_ac / ref_ac
            if (ratio > 12.0 or ratio < 0.08) and parcels[pi]["acreage_label"] is None:
                continue
        parcels[pi]["lot_id"] = best[2]
        parcels[pi]["lot_canon"] = best[1]
        parcels[pi]["lot_source"] = "cached_roll"
        used_canon.add(best[1])

    # Step 2: Targeted local glm-ocr for parcels still lacking a valid roll match
    glm_cache_path = os.path.join(C.WORK_DIR, f"{sheet}.glm_cache.json")
    glm_cache = json.load(open(glm_cache_path)) if os.path.exists(glm_cache_path) else {}
    glm_calls = 0
    glm_hits = 0

    if use_glm and parcels:
        todo = []
        for i, p in enumerate(parcels):
            if p["lot_canon"] is not None:
                continue
            # Skip huge blank white-margin basins on small urban sheets
            if sheet.startswith("U") and sheet not in ("U20", "U21") and p.get("edge_touch") and p["area_acres_scale"] > 40.0:
                continue
            todo.append(i)
        # Prioritize larger parcels first (most acreage / value!)
        todo.sort(key=lambda i: -parcels[i]["area_acres_scale"])
        todo = todo[:max_glm_per_sheet]

        gray = None
        new_jobs = []
        for i in todo:
            p = parcels[i]
            key = f"{int(p['centroid_px'][0])}_{int(p['centroid_px'][1])}_{int(p['px_area'])}"
            if key not in glm_cache:
                if gray is None:
                    gray = cv2.imread(C.raster_path(sheet), cv2.IMREAD_GRAYSCALE)
                pts = np.array(p["rings"][0], float)
                H, W = gray.shape
                pad = 24
                x0 = max(0, int(pts[:, 0].min()) - pad)
                y0 = max(0, int(pts[:, 1].min()) - pad)
                x1 = min(W, int(pts[:, 0].max()) + pad)
                y1 = min(H, int(pts[:, 1].max()) + pad)
                if x1 - x0 < 20 or y1 - y0 < 20:
                    glm_cache[key] = ""
                    continue
                crop = gray[y0:y1, x0:x1].copy()
                # Softly lighten pixels outside polygon (+35px halo) to suppress neighbor lot numbers!
                mask = np.zeros(crop.shape, np.uint8)
                pts_loc = (pts - np.array([x0, y0])).astype(np.int32)
                cv2.fillPoly(mask, [pts_loc], 255)
                # Only mask out large interior holes (> 1.0 ac, real nested lots); never erase text-box holes!
                for h in p["rings"][1:]:
                    hpts = np.array(h, float)
                    h_ac = abs(cv2.contourArea(hpts.astype(np.float32))) * (poly_data["ft_per_px"] ** 2) / 43560.0
                    if h_ac >= 1.0:
                        cv2.fillPoly(mask, [(hpts - np.array([x0, y0])).astype(np.int32)], 0)
                mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
                crop[mask == 0] = 255
                new_jobs.append((key, cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)))

        if new_jobs:
            with ThreadPoolExecutor(max_workers=GLM_WORKERS) as ex:
                futs = {ex.submit(_ocr_crop_glm, img): k for k, img in new_jobs}
                for fut in as_completed(futs):
                    k = futs[fut]
                    try:
                        glm_cache[k] = fut.result()
                    except Exception:
                        glm_cache[k] = ""
                    glm_calls += 1
            json.dump(glm_cache, open(glm_cache_path, "w"))

        # Parse glm_cache for all todo parcels (sorted largest first)
        for i in todo:
            p = parcels[i]
            key = f"{int(p['centroid_px'][0])}_{int(p['centroid_px'][1])}_{int(p['px_area'])}"
            txt = glm_cache.get(key, "")
            if not txt:
                continue
            lhits, ac = _extract_candidates_from_text(txt, sheet_cat, p["area_acres_scale"])
            if ac is not None and p["acreage_label"] is None:
                p["acreage_label"] = round(ac, 2)
            roll_hits = [h for h in lhits if h[2]]
            if roll_hits:
                ref_ac = p["acreage_label"] or p["area_acres_scale"]
                def score_g(h):
                    ck = h[0]
                    tax_ac = sum((r["taxacres"] or 0.0) for r in sheet_cat[ck])
                    err = abs(np.log((tax_ac + 0.01) / (ref_ac + 0.01))) if (tax_ac > 0 and ref_ac > 0) else 1.5
                    return (0 if ck not in used_canon else 1, err)
                roll_hits.sort(key=score_g)
                best = roll_hits[0]
                tax_ac = sum((r["taxacres"] or 0.0) for r in sheet_cat[best[0]])
                if tax_ac > 0 and ref_ac > 0 and (tax_ac / ref_ac > 12.0 or tax_ac / ref_ac < 0.08) and p["acreage_label"] is None:
                    continue
                if best[0] in used_canon:
                    # Only allow duplicate if acreage doesn't wildly disagree AND no unused hit fits
                    continue
                p["lot_id"] = best[1]
                p["lot_canon"] = best[0]
                p["lot_source"] = "glm_ocr"
                used_canon.add(best[0])
                glm_hits += 1

    # Fallback: keep non-roll cached lot_id for display only (won't falsely join tax roll)
    for pi, cands in lot_cands.items():
        if parcels[pi]["lot_id"] is None:
            parcels[pi]["lot_id"] = cands[0][2]
            parcels[pi]["lot_source"] = "cached_unmatched"

    json.dump(poly_data, open(pp, "w"))
    n_roll = sum(1 for p in parcels if p.get("lot_canon"))
    n_ac = sum(1 for p in parcels if p.get("acreage_label"))
    print(f"{sheet:>4} polys={len(parcels):3d} roll_lots={len(sheet_cat):3d} "
          f"matched={n_roll:3d} ({100*n_roll/max(1,len(sheet_cat)):4.0f}%) "
          f"ac={n_ac:3d} glm_calls={glm_calls:3d} glm_hits={glm_hits:3d}", flush=True)
    return n_roll, len(sheet_cat), n_ac, glm_calls, glm_hits


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    use_glm = "--no-glm" not in sys.argv
    sheets = args or C.PARCEL_SHEETS
    cat = load_roll_catalog()
    t0 = time.time()
    tr = tc = ta = tg = th = 0
    for s in sheets:
        nr, nc, na, ng, nh = label_sheet(s, cat[s], use_glm=use_glm)
        tr += nr; tc += nc; ta += na; tg += ng; th += nh
    print(f"TOTAL roll_matched={tr}/{tc} ({100*tr/max(1,tc):.1f}%)  "
          f"with_ac={ta}  glm_calls={tg}  glm_hits={th}  elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
