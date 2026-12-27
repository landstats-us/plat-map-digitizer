"""Smart tax-roll-guided label reconciliation for Stetson, ME.

Fixes the ~200 deterministic glm-ocr parsing glitches observed on pass 1:
  * Lot numbers fused with scaled dimensions ("27.06 3.1AC.200", "17 70", "8 60 60")
  * Alphanumeric sublots ("6D.01", "6D.02", "6D.03", "6E.1", "6E.2", "12A-1", "15A-1")
  * LaTeX / OCR-wrapped strings ("11-3\\n12.27 AC.", "15-1\\n3.58\\nAC.", "32.10\\n5.37 AC.")
  * Duplicate/shared key disambiguation using polygon calibrated area vs roll Acres
  * Drops non-parcel placeholders ("51-20", "53-42", road/stream/pond labels, lake polygons)

Does NOT overwrite any label already marked `verified: true`.
Generates per-sheet QA overlays in `qa/stetson/sheets/map_<s>_qa.png` for visual audit.
"""
from __future__ import annotations
from collections import defaultdict
import json
import os
import re
import sys
import cv2
import numpy as np
import config as C
from parse_tax_roll import TAX_ROLL_JSON, canonical_map_lot, loose_lot_key

_STOP_RE = re.compile(
    r"\b(PLEASANT|LAKE|ETNA|MUD|LOST|POND|STREAM|BROOK|BUZZELL|COBORO|LAPOINT|"
    r"MERRILL|BILLINGS|GOODWIN|CROSS|HUSHY|HURD|BOG|BLAISDELL|DELATE|WOLFBORO|"
    r"EVERETTS|JORDAN|BURLEIGH|SWEDEN|AMASA|PLACE|PINE|LOOP|PROPOSED|LANDING|"
    r"VILLAGE|ROUTE|ROAD|RD|NO\s+PARCEL|R/?[WM]|M\.?L\.?|MAIN|CENTRAL|CEMETERY)\b",
    re.I,
)
_TOKEN_CAND_RE = re.compile(r"\d+(?:[A-Z])?(?:[.\-]\d+[A-Z]?)*(?:[A-Z])?", re.I)
_AC_RE = re.compile(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)\s*A\.?C\.?", re.I)


def _norm_key_variants(sheet: str, tok: str) -> list[str]:
    """Generate canonical/loose key variants for a raw OCR token."""
    t = tok.strip().upper().replace(" ", "")
    if not t or not any(ch.isdigit() for ch in t):
        return []
    out = []
    # Raw
    for cand in (t,):
        lk = loose_lot_key(sheet, cand)
        if lk and lk not in out:
            out.append(lk)
    # Strip trailing '0' glitch on decimal? No — keep exact; try replacing I->1, O->0? handled upstream
    # Map '6D.01' <-> '6-D1', '6-D-1', '6.D.1', '6D1'
    m = re.fullmatch(r"(\d+)([A-Z])[.\-]?0*(\d+)", t)
    if m:
        num, let, sub = int(m.group(1)), m.group(2), int(m.group(3))
        for alt in (f"{num}-{let}{sub}", f"{num}-{let}.{sub}", f"{num}{let}.{sub}", f"{num}{let}{sub}"):
            lk = loose_lot_key(sheet, alt)
            if lk and lk not in out:
                out.append(lk)
    # Map '15-02' <-> '15-2' <-> '15.2' <-> '15.02'
    m2 = re.fullmatch(r"(\d+)[.\-]0*(\d+)([A-Z]?)", t)
    if m2:
        num, sub, suf = int(m2.group(1)), int(m2.group(2)), m2.group(3)
        for alt in (f"{num}.{sub}{suf}", f"{num}-{sub}{suf}", f"{num}-{sub:02d}{suf}"):
            lk = loose_lot_key(sheet, alt)
            if lk and lk not in out:
                out.append(lk)
    # Map '1-A' <-> '1A', '12-A-1' <-> '12A-1' <-> '12A1'
    m3 = re.fullmatch(r"(\d+)[.\-]?([A-Z])[.\-]?(\d+)[.\-]?([A-Z])", t)
    if m3:
        n1, l1, n2, l2 = int(m3.group(1)), m3.group(2), int(m3.group(3)), m3.group(4)
        for alt in (f"{n1}{l1}-{n2}{l2}", f"{n1}-{l1}{n2}{l2}"):
            lk = loose_lot_key(sheet, alt)
            if lk and lk not in out:
                out.append(lk)
    return out


def _extract_candidates(raw: str, current_lot: str | None) -> list[str]:
    """Extract ordered candidate lot tokens from raw glm-ocr output."""
    s = (raw or "").replace("\\textcircled", " ").replace("\\frac", " ").replace("$$", " ")
    s = re.sub(r"</?(?:table|tr|td|th|br|div|span)[^>]*>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    # Fix common single-char OCR typos inside lot labels
    s = re.sub(r"\bI([A-D])\b", r"1\1", s)        # IA -> 1A
    s = re.sub(r"\b([0-9]+)D\.0(\d)\b", r"\1D.0\2", s)
    s = re.sub(r"\bD\.0(\d)\b", r"6D.0\1", s)     # map_8/7 6D.06 clipped '6'
    s = re.sub(r"\b(\d+)\.\s*0?(\d+)\s*AC\b", r" \1.\2AC ", s, flags=re.I)
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s*['′]", " ", s)  # drop scaled dimensions like 200'

    cands = []
    if current_lot:
        cands.append(current_lot)

    # Remove explicit acreage expressions before scanning tokens
    ac_vals = set()
    for ma in _AC_RE.finditer(s):
        try:
            ac_vals.add(round(float(ma.group(1)), 3))
        except ValueError:
            pass
    s_no_ac = _AC_RE.sub(" ", s)
    for line in s_no_ac.splitlines():
        ls = line.strip()
        if not ls or _STOP_RE.search(ls):
            continue
        # Remove latex commands/braces
        ls = re.sub(r"\\[a-zA-Z]+|[{}^$]", " ", ls)
        # Keep space-separated tokens individually (fixes "27.06 200", "17 70", "8 60 60"!)
        for tok in _TOKEN_CAND_RE.findall(ls):
            tu = tok.upper().strip(".-")
            if not tu or tu in ("200", "100", "132", "165", "198", "250", "300", "400", "500", "600", "770", "810"):
                continue
            try:
                if float(tu) in ac_vals and "." in tu:
                    continue
            except ValueError:
                pass
            if tu not in cands:
                cands.append(tu)
    return cands


def _build_roll_lookup(tax_roll: dict, sheet: str):
    """Return dict mapping normalized variant key -> list of (canonical_display_lot, rec)."""
    lut = defaultdict(list)
    recs = [r for r in tax_roll["records"] if any(ml["map"] == sheet for ml in r["map_lots"])]
    for r in recs:
        for ml in r["map_lots"]:
            if ml["map"] != sheet:
                continue
            disp_lot = ml["lot"]
            for v in _norm_key_variants(sheet, disp_lot):
                lut[v].append((disp_lot, r))
            lk = ml["loose_key"]
            if lk:
                lut[lk].append((disp_lot, r))
    return lut, recs


def _render_qa_sheet(sheet: str, polys: list[dict], labels: dict, roll_lut: dict, out_path: str):
    gray = cv2.imread(C.raw_image_path(sheet), cv2.IMREAD_GRAYSCALE)
    H, W = gray.shape
    sc = 2200 / max(H, W)
    vis = cv2.resize(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), (int(W * sc), int(H * sc)))
    overlay = vis.copy()

    for p in polys:
        pid = str(p["id"])
        lbl = labels.get(pid, {})
        if lbl.get("drop"):
            continue
        lot = lbl.get("lot")
        pts = np.round(np.asarray(p["rings"][0], np.float64) * sc).astype(np.int32)
        if p["area_acres_scale"] > (100.0 if C.SHEETS[sheet]["kind"] == "urban" else 520.0):
            continue
        if lot and any(v in roll_lut for v in _norm_key_variants(sheet, lot)):
            col = (120, 220, 120)  # green = matched to tax roll
            tcol = (0, 90, 0)
        elif lot:
            col = (80, 210, 245)   # yellow = labeled, not in roll
            tcol = (0, 70, 150)
        else:
            col = (110, 110, 245)  # red = unlabeled
            tcol = (0, 0, 170)
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(vis, [pts], True, tcol, 1)
        px, py = int(round(p["pos_px"][0] * sc)), int(round(p["pos_px"][1] * sc))
        txt = f"{pid}:{lot}" if lot else f"{pid}:?"
        cv2.putText(vis, txt, (px - 14, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 2)
        cv2.putText(vis, txt, (px - 14, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, tcol, 1)

    vis = cv2.addWeighted(overlay, 0.32, vis, 0.68, 0)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, vis)


def reconcile_sheet(sheet: str, tax_roll: dict, render_qa: bool = True):
    is_urban = C.SHEETS[sheet]["kind"] == "urban"
    max_ac = 100.0 if is_urban else 520.0
    poly_data = json.load(open(os.path.join(C.WORK_DIR, f"map_{sheet}.polys.json")))
    lbl_path = os.path.join(C.WORK_DIR, f"map_{sheet}.labels.json")
    labels = json.load(open(lbl_path))
    roll_lut, roll_recs = _build_roll_lookup(tax_roll, sheet)

    changed = 0
    for p in poly_data["parcels"]:
        pid = str(p["id"])
        rec = labels.get(pid, {"lot": None, "acres": None, "raw": ""})
        if rec.get("verified") or rec.get("drop"):
            continue
        if p["area_acres_scale"] > max_ac:
            continue
        cur_lot = rec.get("lot")
        raw = rec.get("raw") or ""
        area_ac = p["area_acres_scale"]

        # Skip cutout placeholders
        if not is_urban and raw.strip() in ("51-20", "51\n51-20", "53-42", "54"):
            rec["lot"] = None
            labels[pid] = rec
            continue

        # Check if current lot already matches roll cleanly
        cur_hits = []
        if cur_lot:
            for v in _norm_key_variants(sheet, cur_lot):
                cur_hits.extend(roll_lut.get(v, []))
        if cur_hits:
            # Verify acreage isn't wildly off (e.g. dimension "12" matching lot "12" when real lot is "12A-1")
            best_disp, best_r = min(
                cur_hits,
                key=lambda dr: abs(np.log(max(0.05, area_ac) / max(0.05, dr[1]["taxacres"] or area_ac)))
            )
            tac = best_r["taxacres"]
            if tac is None or is_urban or (0.30 <= area_ac / max(0.05, tac) <= 3.3):
                # Normalize display lot to exact roll lot spelling (so exact match hits!)
                if best_disp != cur_lot:
                    rec["lot"] = best_disp
                    changed += 1
                labels[pid] = rec
                continue

        # Otherwise scan ALL candidate tokens from raw OCR output and score against roll!
        cands = _extract_candidates(raw, cur_lot)
        best = None
        for idx_c, tok in enumerate(cands):
            hits = []
            seen_accts = set()
            for v in _norm_key_variants(sheet, tok):
                for disp, r in roll_lut.get(v, []):
                    if r["account"] not in seen_accts:
                        seen_accts.add(r["account"])
                        hits.append((disp, r))
            if not hits:
                continue
            for disp, r in hits:
                tac = r["taxacres"]
                # Score: prefer decimal/hyphenated specific lot tokens + close acreage ratio!
                specificity = 0.0 if ("." in disp or "-" in disp or any(c.isalpha() for c in disp)) else 0.35
                if tac and tac > 0 and not is_urban:
                    ar_err = abs(np.log(max(0.05, area_ac) / max(0.05, tac)))
                    if ar_err > 1.35:  # >3.8x mismatch -> likely dimension coincidence!
                        continue
                elif tac and tac > 0 and is_urban:
                    # Urban 53/54 use placeholder Acres=1.00 on <0.25 ac lakefront camps!
                    ar_err = 0.0 if (sheet in ("53", "54") and tac == 1.0 and area_ac < 0.5) else abs(np.log(max(0.02, area_ac) / max(0.02, tac)))
                    if ar_err > 1.6 and not (sheet in ("53", "54") and tac == 1.0):
                        continue
                else:
                    ar_err = 0.5
                # If OCR also read acres and matches roll acres tightly, huge bonus!
                ocr_ac = rec.get("acres")
                if ocr_ac and tac and abs(ocr_ac - tac) / max(0.1, tac) < 0.08:
                    ar_err -= 0.8
                score = ar_err + specificity + 0.05 * idx_c
                if best is None or score < best[0]:
                    best = (score, disp, r)
        if best is not None:
            new_lot = best[1]
            if new_lot != cur_lot:
                rec["lot_orig_ocr"] = cur_lot
                rec["lot"] = new_lot
                rec["reconciled"] = True
                changed += 1
        labels[pid] = rec

    with open(lbl_path, "w") as f:
        json.dump(labels, f, indent=2)

    # Compute unique roll accounts matched on this sheet
    matched_accts = set()
    for p in poly_data["parcels"]:
        lot = labels.get(str(p["id"]), {}).get("lot")
        if not lot:
            continue
        for v in _norm_key_variants(sheet, lot):
            for _, r in roll_lut.get(v, []):
                matched_accts.add(r["account"])

    if render_qa:
        _render_qa_sheet(sheet, poly_data["parcels"], labels, roll_lut,
                         os.path.join(C.QA_DIR, "sheets", f"map_{sheet}_qa.png"))

    print(
        f"map_{sheet:2s}: changed={changed:3d}  matched_roll={len(matched_accts):3d}/{len(roll_recs):3d} "
        f"({100*len(matched_accts)/max(1,len(roll_recs)):5.1f}%)",
        flush=True,
    )
    return len(matched_accts), len(roll_recs)


def main():
    tax_roll = json.load(open(TAX_ROLL_JSON))
    sheets = [a for a in sys.argv[1:] if not a.startswith("--")] or C.ALL_SHEETS
    no_qa = "--no-qa" in sys.argv
    tot_m = tot_r = 0
    for s in sheets:
        m, r = reconcile_sheet(s, tax_roll, render_qa=not no_qa)
        tot_m += m
        tot_r += r
    print(f"TOTAL SHEET-ACCOUNT MATCHES: {tot_m}/{tot_r} ({100*tot_m/max(1,tot_r):.1f}%)")


if __name__ == "__main__":
    main()
