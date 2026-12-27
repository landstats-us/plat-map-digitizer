"""Print per-sheet audit of OCR labels vs 2025 tax roll and render labeled crops for fixing."""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
import config as C
from ocr_labels import lot_match_key


def audit_all():
    rep = json.load(open(os.path.join(C.QA_DIR, "validation_report.json")))
    print(f"=== AUDIT: {rep['parcel_count']} parcels | {rep['linked_accounts']}/{rep['total_ml_accounts']} ({rep['account_link_pct']}%) | area={rep['total_area_ac']:.1f} ac ({rep['coverage_pct_of_tiger']}%) ===")
    for s in C.ALL_SHEETS:
        info = rep["by_map"][s]
        if info["missing_lots"]:
            print(f"  M{s} ({info['parcels']:3d}p, {info['linked_accts']:3d}/{info['roll_accts']:3d}): missing={info['missing_lots']}")
        else:
            print(f"  M{s} ({info['parcels']:3d}p, {info['linked_accts']:3d}/{info['roll_accts']:3d}): PERFECT (0 missing!)")


def render_sheet_labels(sheet: str):
    raw = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.raw_polys.json")))
    lbl_p = os.path.join(C.WORK_DIR, f"{sheet}.labels.json")
    labels = json.load(open(lbl_p)) if os.path.exists(lbl_p) else {}
    im = cv2.imread(C.rect_path(sheet), cv2.IMREAD_GRAYSCALE)
    H, W = im.shape
    sc = 0.45
    vis = cv2.cvtColor(cv2.resize(im, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.expected_roll.json")))
    valid_keys = {lot_match_key(k) for k in exp["lots"]}
    for p in raw["polys"]:
        if p.get("is_bg") or p.get("likely_road"):
            continue
        pid = str(p["id"])
        lot = labels.get(pid, {}).get("lot")
        hit = bool(lot and lot_match_key(lot) in valid_keys)
        pts = np.array([[x * sc, y * sc] for x, y in p["rings"][0]], dtype=np.int32)
        col = (0, 140, 0) if hit else (0, 0, 220)
        cv2.polylines(vis, [pts], True, col, 1)
        cx, cy = int(p["rep_pt"][0] * sc), int(p["rep_pt"][1] * sc)
        tag = f"#{pid}:{lot or '?'}"
        cv2.putText(vis, tag, (max(2, cx - 22), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(vis, tag, (max(2, cx - 22), max(12, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
    out = os.path.join(C.QA_DIR, f"{sheet}_ocr_audit.png")
    cv2.imwrite(out, vis)
    print(f"Saved {out}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for s in sys.argv[1:]:
            render_sheet_labels(s)
    else:
        audit_all()
