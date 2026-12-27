"""Two-stage per-parcel OCR + 2026 tax-roll matcher for Newfield, ME.

Uses:
  1. Cached Tesseract tokens (data/newfield/work/<sheet>.ocr.json)
  2. Local glm-ocr (http://localhost:8000/v1/chat/completions, model='glm-ocr',
     strictly <= 3 concurrent workers) on white-masked single-parcel crops for
     parcels not already high-confidence matched by Stage A (cached per sheet in
     data/newfield/work/<sheet>.glm_labels.json).
  3. 2026 Real Estate Commitment Book (data/newfield/tax_roll/tax_roll_2026.json).

Outputs:
  data/newfield/work/<sheet>.glm_labels.json   (per-sheet cache)
  data/newfield/work/<sheet>.matched.json      (per-sheet poly_id -> label/account)
"""
from __future__ import annotations
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import sys
import time
import urllib.request
import cv2
import numpy as np
from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree
import config as C

GLM_URL = "http://localhost:8000/v1/chat/completions"
GLM_MODEL = "glm-ocr"
MAX_WORKERS = 3  # Hard cap: 23 sibling agents share local glm-ocr

ROLL_JSON = os.path.join(C.DATA_DIR, "tax_roll", "tax_roll_2026.json")
AC_PAT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:AC|A\.?C\.?|ACRES?)\b", re.I)
LOT_PAT = re.compile(r"(?<![0-9.])(\d{1,3}(?:[.\-]\d{1,2}){0,3}[A-Z]?)(?![0-9.'\"±])", re.I)
PURE_DIM_RE = re.compile(r"['\"±]")
BOILERPLATE_RE = re.compile(
    r"(PREPARED BY|JOHN E\.|O'DONNELL|AUBURN|ASSESSMENT PURPOSES|PROPERTY CONVEYANCES|"
    r"SCALE IN FEET|TAX MAP|NEWFIELD|MAINE|PARSONSFIELD|LIMERICK|WATERBORO|SHAPLEIGH|"
    r"ACTON|WAKEFIELD|NO PARCEL|MATCH LINE|M\.?\s*L\.?|CEMETERY|TREE GROWTH|POND|BROOK|RIVER|ROAD|STREET|LANE|DRIVE)",
    re.I,
)


def norm_lot(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip().upper().strip(".,:;()[]")
    if not s or PURE_DIM_RE.search(s):
        return None
    s = s.replace("_", "-").replace(".", "-")
    # Reject leading/trailing dashes or empty segments
    parts = s.split("-")
    norm_parts = []
    for p in parts:
        if not p:
            return None
        if re.fullmatch(r"[0-9]+", p):
            val = int(p)
            if val <= 0 and len(parts) == 1:
                return None
            norm_parts.append(str(val))
        else:
            m = re.match(r"^0*([0-9]+)([A-Z])$", p)
            if not m:
                return None
            norm_parts.append(f"{m.group(1)}{m.group(2)}")
    return "-".join(norm_parts)


def load_roll_by_map():
    data = json.load(open(ROLL_JSON))
    by_map: dict[int, dict[str, tuple[dict, bool]]] = {}
    for acct in data["accounts"]:
        if acct["map"] is None:
            continue
        mi = int(acct["map"])
        if mi == 0:
            continue
        d = by_map.setdefault(mi, {})
        for idx, pid in enumerate(acct.get("alias_parcelids") or [acct["parcelid"]]):
            lot_n = pid.split("-", 1)[1] if "-" in pid else pid
            # (account_rec, is_primary_alias)
            d[lot_n] = (acct, idx == 0)
    return by_map, data["summary"]


def crop_parcel_b64(gray: np.ndarray, rings: list, pad: int = 8) -> tuple[str | None, tuple[int, int]]:
    H, W = gray.shape
    ext = np.asarray(rings[0], dtype=np.int32)
    x0 = max(0, int(ext[:, 0].min()) - pad)
    y0 = max(0, int(ext[:, 1].min()) - pad)
    x1 = min(W, int(ext[:, 0].max()) + pad)
    y1 = min(H, int(ext[:, 1].max()) + pad)
    cw, ch = x1 - x0, y1 - y0
    if cw < 18 or ch < 18:
        return None, (cw, ch)

    crop = gray[y0:y1, x0:x1].copy()
    mask = np.zeros((ch, cw), dtype=np.uint8)
    cv2.fillPoly(mask, [ext - [x0, y0]], 255)
    for hr in rings[1:]:
        cv2.fillPoly(mask, [np.asarray(hr, dtype=np.int32) - [x0, y0]], 0)
    # Slight dilation so labels grazing polygon edge stay intact
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    crop[mask == 0] = 255

    # Ensure readable size without sending huge images
    max_dim = max(cw, ch)
    if max_dim > 768:
        sc = 768.0 / max_dim
        crop = cv2.resize(crop, (max(1, int(cw * sc)), max(1, int(ch * sc))), interpolation=cv2.INTER_AREA)
    elif max_dim < 180:
        sc = min(2.5, 220.0 / max_dim)
        crop = cv2.resize(crop, (int(cw * sc), int(ch * sc)), interpolation=cv2.INTER_CUBIC)

    ok, buf = cv2.imencode(".png", crop)
    if not ok:
        return None, (cw, ch)
    return base64.b64encode(buf.tobytes()).decode("ascii"), (cw, ch)


def call_glm_ocr(b64: str, retries: int = 2) -> str:
    payload = {
        "model": GLM_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": "Text Recognition:"},
            ],
        }],
        "max_tokens": 80,
        "temperature": 0.0,
    }
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                GLM_URL, data=body, headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            txt = out["choices"][0]["message"]["content"] or ""
            return txt.strip()
        except Exception as e:
            if attempt >= retries:
                return f"__ERR__: {e}"
            time.sleep(1.5 * (attempt + 1))
    return ""


def parse_glm_text(text: str, valid_lots: dict[str, tuple[dict, bool]]):
    if not text or text.startswith("__ERR__"):
        return [], [], None
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    # Deduplicate repeated lines (loop guard)
    seen = set()
    clean_lines = []
    for ln in lines:
        if ln in seen:
            continue
        seen.add(ln)
        if BOILERPLATE_RE.search(ln):
            continue
        clean_lines.append(ln)

    acreages = []
    for ln in clean_lines:
        for m in AC_PAT.finditer(ln):
            try:
                v = float(m.group(1))
                if 0.01 <= v <= 600.0:
                    acreages.append(v)
            except ValueError:
                pass

    valid_cands = []
    raw_cands = []
    for ln in clean_lines:
        # Remove known acreage substrings before scanning for lot ids so "5.04 AC" isn't lot "5-04"
        ln_noac = AC_PAT.sub(" ", ln)
        # Skip pure dimension lines containing ' or " or ±
        if PURE_DIM_RE.search(ln_noac):
            continue
        # Fix common OCR slip: spaces around dot/dash e.g. "8. 1. 3"
        ln_noac = re.sub(r"(\d)\s*\.\s*(\d)", r"\1.\2", ln_noac)
        for tok in re.split(r"[\s,;:/]+", ln_noac):
            if not tok or PURE_DIM_RE.search(tok):
                continue
            # Reject likely feet dimensions: decimal with 2 digits >= 20 (e.g. 290.44, 654.71) or plain integer >= 200
            if re.match(r"^\d{2,4}\.\d{2}$", tok) and float(tok) >= 30:
                continue
            lnorm = norm_lot(tok)
            if not lnorm:
                continue
            if lnorm in valid_lots:
                if lnorm not in valid_cands:
                    valid_cands.append(lnorm)
            elif re.match(r"^[0-9]{1,3}(?:-[0-9]{1,2}){0,3}[A-Z]?$", lnorm):
                # Keep reasonable non-dimension lot numbers for display
                first = int(re.match(r"^([0-9]+)", lnorm).group(1))
                if 1 <= first <= 180 and lnorm not in raw_cands:
                    raw_cands.append(lnorm)
    best_ac = acreages[0] if len(acreages) == 1 else (acreages[0] if acreages else None)
    return valid_cands, raw_cands, best_ac


def _ratio_score(dig: float, target: float | None) -> float:
    if not target or target <= 0 or dig <= 0:
        return 0.0
    r = dig / target
    err = abs(r - 1.0)
    if err <= 0.10:
        return 3.0
    if err <= 0.25:
        return 2.0
    if err <= 0.45:
        return 0.8
    if err <= 0.70:
        return 0.0
    if r > 5.0 or r < 0.2:
        return -4.0
    return -1.5


def _ac_label_score(ac_lab: float | None, target: float | None) -> float:
    if not ac_lab or not target or target <= 0:
        return 0.0
    err = abs(ac_lab - target) / target
    if err <= 0.03:
        return 5.0
    if err <= 0.10:
        return 3.5
    if err <= 0.25:
        return 1.5
    if err <= 0.50:
        return -0.5
    return -4.0


def stage_a_tesseract(sheet: str, polys: list[dict], valid_lots: dict[str, tuple[dict, bool]]):
    ocr_path = os.path.join(C.WORK_DIR, f"{sheet}.ocr.json")
    tokens = json.load(open(ocr_path))["tokens"] if os.path.exists(ocr_path) else []

    geoms = []
    for p in polys:
        try:
            g = Polygon(p["rings"][0], p["rings"][1:])
            if not g.is_valid:
                g = g.buffer(0)
        except Exception:
            g = Polygon()
        geoms.append(g)

    tree = STRtree(geoms)
    tess_by_poly: list[dict] = [
        {"valid_lots": {}, "acreages": [], "raw_lots": []} for _ in polys
    ]
    for tk in tokens:
        pt = Point(tk["x"], tk["y"])
        hit = None
        for j in tree.query(pt):
            j = int(j)
            if geoms[j].contains(pt):
                hit = j
                break
        if hit is None:
            continue
        if tk["kind"] == "acreage" and tk.get("val"):
            try:
                v = float(tk["val"])
                if 0.01 <= v <= 600.0:
                    tess_by_poly[hit]["acreages"].append((v, float(tk.get("conf", 0))))
            except ValueError:
                pass
        raw_t = str(tk.get("text", "")).strip()
        if PURE_DIM_RE.search(raw_t):
            continue
        lnorm = norm_lot(raw_t)
        if lnorm and lnorm in valid_lots:
            prev = tess_by_poly[hit]["valid_lots"].get(lnorm, 0.0)
            tess_by_poly[hit]["valid_lots"][lnorm] = max(prev, float(tk.get("conf", 0)))
        elif tk["kind"] == "lot" and lnorm and tk.get("h_px", 0) >= 16:
            first = int(re.match(r"^(\d+)", lnorm).group(1))
            if 1 <= first <= 180:
                tess_by_poly[hit]["raw_lots"].append(lnorm)
    return tess_by_poly


def match_sheet(sheet: str, valid_lots: dict[str, tuple[dict, bool]], use_glm: bool = True, max_glm: int | None = None):
    mnum = int(sheet.split("_")[1])
    pj = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.polys.json")))
    polys = pj["parcels"]
    tess = stage_a_tesseract(sheet, polys, valid_lots)

    # Identify which polygons already have high-confidence Stage A matches
    glm_cache_path = os.path.join(C.WORK_DIR, f"{sheet}.glm_labels.json")
    glm_cache = json.load(open(glm_cache_path)) if os.path.exists(glm_cache_path) else {}

    need_glm = []
    for idx, p in enumerate(polys):
        if not valid_lots:
            break
        if p["area_acres_scale"] < 0.08:
            continue
        td = tess[idx]
        hi_conf = False
        if len(td["valid_lots"]) == 1:
            lot_k, conf = next(iter(td["valid_lots"].items()))
            acct, _ = valid_lots[lot_k]
            ac_lab = td["acreages"][0][0] if td["acreages"] else None
            ac_ok = (ac_lab is not None and acct["taxacres"] and abs(ac_lab - acct["taxacres"]) / acct["taxacres"] <= 0.12)
            geom_ok = (acct["taxacres"] and abs(p["area_acres_scale"] - acct["taxacres"]) / acct["taxacres"] <= 0.30)
            if conf >= 65 and (ac_ok or geom_ok):
                hi_conf = True
        if not hi_conf and str(p["id"]) not in glm_cache:
            need_glm.append(idx)

    if use_glm and need_glm:
        if max_glm is not None:
            need_glm = need_glm[:max_glm]
        gray = cv2.imread(C.raster_path(sheet), cv2.IMREAD_GRAYSCALE)
        tasks = []
        for idx in need_glm:
            p = polys[idx]
            b64, sz = crop_parcel_b64(gray, p["rings"])
            if b64 is None:
                glm_cache[str(p["id"])] = {"raw": "", "skip": True}
            else:
                tasks.append((str(p["id"]), b64))
        if tasks:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futs = {ex.submit(call_glm_ocr, b64): pid for pid, b64 in tasks}
                for fut in as_completed(futs):
                    pid = futs[fut]
                    raw = fut.result()
                    glm_cache[pid] = {"raw": raw}
            with open(glm_cache_path, "w") as f:
                json.dump(glm_cache, f)

    # Stage C: Build scored candidate list and resolve 1-to-1 greedily
    candidates = []
    poly_meta = []
    for idx, p in enumerate(polys):
        td = tess[idx]
        gp = glm_cache.get(str(p["id"]), {})
        g_valid, g_raw, g_ac = parse_glm_text(gp.get("raw", ""), valid_lots)
        # Prefer glm-ocr acreage if present, else highest-conf tesseract acreage
        ac_lab = g_ac
        if ac_lab is None and td["acreages"]:
            # Pick acreage closest to geometric area if multiple
            ac_lab = min(td["acreages"], key=lambda x: abs(x[0] - p["area_acres_scale"]))[0]
        raw_lot = g_raw[0] if g_raw else (td["raw_lots"][0] if td["raw_lots"] else None)
        poly_meta.append({
            "poly_id": p["id"],
            "acreage_label": ac_lab,
            "raw_lot": raw_lot,
            "glm_raw": gp.get("raw"),
        })

        all_lots = set(td["valid_lots"].keys()) | set(g_valid)
        for lk in all_lots:
            acct, is_prim = valid_lots[lk]
            sc = 0.0
            src = []
            if lk in g_valid:
                sc += 5.0
                src.append("glm")
            if lk in td["valid_lots"]:
                sc += 3.0 + (1.0 if td["valid_lots"][lk] >= 75 else 0.0)
                src.append("tess")
            # Bonus if single valid candidate from either source
            if len(all_lots) == 1:
                sc += 1.0
            # Acreage label reconciliation
            if ac_lab is not None:
                sc += _ac_label_score(ac_lab, acct["taxacres"])
            # Geometric area reconciliation (fallback / guard against dimension false-positives)
            sc += _ratio_score(p["area_acres_scale"], acct["taxacres"])
            if p.get("edge_touch"):
                sc -= 0.4
            if not is_prim:
                sc -= 0.1
            candidates.append((sc, idx, lk, "+".join(src)))

    candidates.sort(key=lambda x: -x[0])
    used_poly = set()
    used_lot = set()
    assigned: dict[int, tuple[str, float, str]] = {}
    for sc, idx, lk, src in candidates:
        if idx in used_poly or lk in used_lot:
            continue
        if sc < 2.0:
            continue
        used_poly.add(idx)
        used_lot.add(lk)
        assigned[idx] = (lk, round(sc, 2), src)

    # Second pass: unique printed-acreage match (e.g. "53.6 AC" where tiny digit "1"
    # was missed by OCR). Only fires when exactly 1 unmatched roll lot matches within 2%
    # (and >= 0.5 ac to avoid common round 0.25/0.50 ac lot collisions).
    for idx, p in enumerate(polys):
        if idx in used_poly:
            continue
        ac_lab = poly_meta[idx]["acreage_label"]
        if not ac_lab or ac_lab < 0.5:
            continue
        ac_hits = []
        for lk, (acct, is_prim) in valid_lots.items():
            if lk in used_lot or not acct["taxacres"] or acct["taxacres"] <= 0:
                continue
            err = abs(ac_lab - acct["taxacres"]) / acct["taxacres"]
            if err <= 0.025:
                r_geom = p["area_acres_scale"] / acct["taxacres"]
                if 0.20 <= r_geom <= 3.5:
                    ac_hits.append((err, abs(r_geom - 1.0), lk))
        if len(ac_hits) == 1:
            err, _, lk = ac_hits[0]
            used_poly.add(idx)
            used_lot.add(lk)
            assigned[idx] = (lk, round(6.0 - err * 40.0, 2), "ac_unique")

    out = []
    for idx, p in enumerate(polys):
        pm = poly_meta[idx]
        rec = {
            "poly_id": p["id"],
            "acreage_label": pm["acreage_label"],
            "lot_raw": pm["raw_lot"],
            "matched_lot": None,
            "match_score": None,
            "match_src": None,
            "tax_account": None,
            "is_primary_alias": None,
        }
        if idx in assigned:
            lk, sc, src = assigned[idx]
            acct, is_prim = valid_lots[lk]
            rec.update({
                "matched_lot": lk,
                "lot_raw": lk,
                "match_score": sc,
                "match_src": src,
                "tax_account": acct["tax_account"],
                "is_primary_alias": is_prim,
            })
        out.append(rec)

    matched_path = os.path.join(C.WORK_DIR, f"{sheet}.matched.json")
    with open(matched_path, "w") as f:
        json.dump({"sheet": sheet, "n_polys": len(polys), "n_roll": len(valid_lots), "records": out}, f)
    n_ok = sum(1 for r in out if r["tax_account"] is not None)
    return n_ok, len(valid_lots), len(need_glm), len(polys)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    use_glm = "--no-glm" not in sys.argv
    sheets = args or C.PARCEL_SHEETS
    roll_by_map, _ = load_roll_by_map()
    t0 = time.time()
    tot_ok = tot_roll = tot_glm = 0
    for s in sheets:
        mnum = int(s.split("_")[1])
        v = roll_by_map.get(mnum, {})
        n_ok, n_roll, n_glm, n_poly = match_sheet(s, v, use_glm=use_glm)
        tot_ok += n_ok
        tot_roll += n_roll
        tot_glm += n_glm
        print(f"{s:7s} matched={n_ok:3d}/{n_roll:3d}  polys={n_poly:3d}  glm_calls={n_glm:3d}  elapsed={time.time()-t0:5.1f}s", flush=True)
    print(f"TOTAL matched={tot_ok}/{tot_roll} ({tot_ok/max(1,tot_roll)*100:.1f}%)  glm_calls={tot_glm}  elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
