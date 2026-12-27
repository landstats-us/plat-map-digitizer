"""Stage 3b: Combine glm-ocr guesses (lot + owner) with polygon UTM acreage to create
initial per-sheet label assignments (map_<k>.labels.json) and crisp verification QA
overlays (qa/chester/verify/map_<k>_verify.png) highlighting every match and mismatch.
"""
from __future__ import annotations
import json
import os
import re
from collections import defaultdict
import cv2
import numpy as np
import config as C


def _norm_lot(raw: str | None) -> str | None:
    if not raw:
        return None
    s = str(raw).strip().upper()
    s = re.sub(r"^(LOT|L)\s*", "", s)
    s = re.sub(r"\s*-\s*", "-", s)
    s = re.sub(r"[^0-9A-Z\-]", "", s)
    if not s or not re.match(r"^\d", s):
        return None
    parts = []
    for p in s.split("-"):
        if not p:
            continue
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        parts.append(f"{int(m.group(1))}{m.group(2)}" if m else p)
    return "-".join(parts) if parts else None


def _tokens(s: str | None) -> set[str]:
    if not s:
        return set()
    return {t for t in re.findall(r"[A-Z]{3,}", s.upper()) if t not in {"LLC", "INC", "CORP", "THE", "AND", "TRUST", "ESTATE", "MRS", "JR", "SR", "LAND", "COMPANY"}}


def match_sheet(sheet: str, tr_recs: list[dict]):
    pjson = json.load(open(os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")))
    ocr_path = os.path.join(C.WORK_DIR, f"map_{sheet}.ocr.json")
    ocr = json.load(open(ocr_path))["results"] if os.path.exists(ocr_path) else {}

    recs = [r for r in tr_recs if r["map"] == sheet]
    rec_by_lot = {r["lot"]: r for r in recs}

    # Score every (poly, rec) pair
    labels = {}
    used_lots = {}  # lot -> (poly_id, score)
    poly_cands = {}

    for p in pjson["parcels"]:
        pid = str(p["id"])
        ac = float(p["area_acres_utm"])
        orec = ocr.get(pid, {})
        lot_g = _norm_lot(orec.get("lot_ocr"))
        own_t = _tokens(orec.get("owner_ocr"))

        best = (0.0, None, "none")
        for r in recs:
            score = 0.0
            reason = []
            if lot_g and lot_g == r["lot"]:
                score += 5.0
                reason.append("lot")
            elif lot_g and r["lot"].startswith(lot_g + "-"):
                score += 0.5
            r_toks = _tokens(r["owner"])
            ov = len(own_t & r_toks)
            if ov >= 2:
                score += 4.5
                reason.append(f"own{ov}")
            elif ov == 1:
                score += 2.2
                reason.append("own1")
            if r["taxacres"] and r["taxacres"] > 0 and ac > 0:
                ratio = ac / r["taxacres"]
                if 0.80 <= ratio <= 1.25:
                    score += 2.0
                    reason.append("ac_tight")
                elif 0.60 <= ratio <= 1.60:
                    score += 0.8
                    reason.append("ac_ok")
                elif ratio < 0.25 or ratio > 4.0:
                    score -= 1.5
            if score > best[0]:
                best = (score, r, "+".join(reason))

        score, r, reason = best
        if r is not None and score >= 4.0:
            labels[pid] = {
                "label": r["lot"],
                "label_raw": orec.get("lot_ocr"),
                "owner_ocr": orec.get("owner_ocr"),
                "score": round(score, 2),
                "reason": reason,
                "taxacres": r["taxacres"],
                "area_acres_utm": ac,
                "verified": False,
            }
            used_lots.setdefault(r["lot"], []).append((pid, score, ac, r["taxacres"]))
        else:
            labels[pid] = {
                "label": None,
                "label_raw": orec.get("lot_ocr"),
                "owner_ocr": orec.get("owner_ocr"),
                "score": round(score, 2),
                "reason": f"best={r['lot'] if r else None}:{reason}",
                "taxacres": None,
                "area_acres_utm": ac,
                "verified": False,
            }

    # Resolve duplicate lot claims? Keep flag for visual review!
    dup_lots = {k: v for k, v in used_lots.items() if len(v) > 1}
    matched_lots = set(used_lots.keys())
    missing = [r for r in recs if r["lot"] not in matched_lots and not r["canonical_key"].endswith("-99")]

    out = {
        "sheet": sheet,
        "n_polys": len(pjson["parcels"]),
        "n_recs": len(recs),
        "n_matched": len(matched_lots),
        "n_dups": len(dup_lots),
        "n_missing_non99": len(missing),
        "labels": labels,
        "missing": [{"lot": r["lot"], "ac": r["taxacres"], "owner": r["owner"], "situs": r["situs_addr"]} for r in missing],
        "dup_lots": {k: v for k, v in dup_lots.items()},
    }
    with open(os.path.join(C.WORK_DIR, f"map_{sheet}.labels.json"), "w") as f:
        json.dump(out, f, indent=2)

    # Render QA verification image
    _render_verify_png(sheet, pjson, labels)
    print(
        f"MATCH map_{sheet:2s}: matched={len(matched_lots):2d}/{len(recs):2d} "
        f"(polys={len(pjson['parcels']):3d}, dups={len(dup_lots):2d}, missing={len(missing):2d})"
        + (f"  miss={[r['lot'] for r in missing[:12]]}" if missing else ""),
        flush=True,
    )
    return out


def _render_verify_png(sheet: str, pjson: dict, labels: dict):
    sg = json.load(open(os.path.join(C.WORK_DIR, "sheet_georef.json")))["sheets"][sheet]
    corners = np.asarray(sg["corners_map_px"], dtype=np.float64)
    img = cv2.imread(C.image_path(sheet), cv2.IMREAD_GRAYSCALE)
    H, W = img.shape
    pad = 40
    x0 = max(0, int(np.floor(corners[:, 0].min())) - pad)
    y0 = max(0, int(np.floor(corners[:, 1].min())) - pad)
    x1 = min(W, int(np.ceil(corners[:, 0].max())) + pad)
    y1 = min(H, int(np.ceil(corners[:, 1].max())) + pad)
    sub = img[y0:y1, x0:x1]
    sc = 2600.0 / max(sub.shape)
    vis = cv2.cvtColor(cv2.resize(sub, (int(sub.shape[1] * sc), int(sub.shape[0] * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()

    for p in pjson["parcels"]:
        pid = str(p["id"])
        li = labels.get(pid, {})
        lbl = li.get("label")
        score = li.get("score", 0.0)
        if lbl and score >= 6.5:
            col = (140, 225, 140)  # strong green
        elif lbl:
            col = (120, 200, 250)  # amber check
        else:
            col = (150, 150, 250)  # red/pink unmatched
        pts = np.round((np.asarray(p["rings_px"][0]) - np.array([x0, y0])) * sc).astype(np.int32)
        cv2.fillPoly(overlay, [pts], col)
        for hr in p["rings_px"][1:]:
            hpts = np.round((np.asarray(hr) - np.array([x0, y0])) * sc).astype(np.int32)
            cv2.fillPoly(overlay, [hpts], (255, 255, 255))
    vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)

    for p in pjson["parcels"]:
        pid = str(p["id"])
        li = labels.get(pid, {})
        pts = np.round((np.asarray(p["rings_px"][0]) - np.array([x0, y0])) * sc).astype(np.int32)
        cv2.polylines(vis, [pts], True, (0, 110, 0) if li.get("label") else (0, 0, 180), 1)
        px = int((p["pos_px"][0] - x0) * sc)
        py = int((p["pos_px"][1] - y0) * sc)
        txt = f"{pid}:{li['label']}" if li.get("label") else f"{pid}?"
        cv2.putText(vis, txt, (px - 18, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 140), 1, cv2.LINE_AA)

    d = os.path.join(C.QA_DIR, "verify")
    os.makedirs(d, exist_ok=True)
    cv2.imwrite(os.path.join(d, f"map_{sheet}_verify.png"), vis)


def main():
    import sys
    tr = json.load(open(C.TAX_ROLL_JSON))["records"]
    sheets = sys.argv[1:] or C.ALL_SHEETS
    for s in sheets:
        if os.path.exists(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")):
            match_sheet(s, tr)


if __name__ == "__main__":
    main()
