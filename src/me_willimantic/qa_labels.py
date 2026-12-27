"""Render zoomed scan crops for visual QA of unlabeled, non-on-roll, duplicate, and outlier polygons."""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
import config as C

cv2.setNumThreads(1)


def main():
    args = sys.argv[1:]
    roll = json.load(open(C.TAX_ROLL_JSON))
    lots_by_map = {}
    for a in roll["accounts"]:
        m = a.get("map")
        if m and not a.get("is_utility") and int(m) <= 27:
            s = lots_by_map.setdefault(m, set())
            if a.get("lot_full"):
                s.add(a["lot_full"].upper())
            if a.get("lot"):
                s.add(a["lot"].upper())

    ov_path = os.path.join(C.PKG_DIR, "label_overrides.json")
    ov = json.load(open(ov_path)) if os.path.exists(ov_path) else {}
    drops = set(ov.get("_drop", []))
    lmap = ov.get("labels", {})

    sheets = args or C.ALL_SHEETS
    tiles = []
    for s in sheets:
        poly_path = os.path.join(C.WORK_DIR, f"map_{s}.polys.json")
        lbl_path = os.path.join(C.WORK_DIR, f"map_{s}.labels.json")
        if not os.path.exists(poly_path) or not os.path.exists(lbl_path):
            continue
        pdata = json.load(open(poly_path))
        ldata = json.load(open(lbl_path))
        valid = lots_by_map.get(s, set())
        flagged = []
        seen = {}
        for p in pdata["parcels"]:
            key = f"{s}:{p['id']}"
            if key in drops:
                continue
            lot = lmap.get(key, ldata.get(str(p["id"]), {}).get("lot"))
            reason = None
            if not lot:
                reason = "NOLOT"
            elif not str(lot).upper().startswith("P/O") and str(lot).upper() not in valid:
                reason = f"NOTROLL:{lot}"
            if lot:
                seen.setdefault(str(lot).upper(), []).append(p["id"])
            if reason:
                flagged.append((p, reason))
        for lot, pids in seen.items():
            if len(pids) > 1 and not lot.startswith("P/O"):
                for pid in pids:
                    p = next(x for x in pdata["parcels"] if x["id"] == pid)
                    if not any(fp["id"] == pid for fp, _ in flagged):
                        flagged.append((p, f"DUP:{lot}"))
        if not flagged:
            continue
        gray = cv2.imread(C.raw_image_path(s), cv2.IMREAD_GRAYSCALE)
        H, W = gray.shape
        for p, reason in flagged:
            bx, by, bw, bh = p["bbox_px"]
            pad = 40
            x0, y0 = max(0, bx - pad), max(0, by - pad)
            x1, y1 = min(W, bx + bw + pad), min(H, by + bh + pad)
            crop = cv2.cvtColor(gray[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
            ext = np.asarray(p["rings"][0], np.int32) - np.array([x0, y0])
            cv2.polylines(crop, [ext], True, (0, 0, 220), 2)
            sc = min(300.0 / max(1, crop.shape[1]), 220.0 / max(1, crop.shape[0]))
            th = cv2.resize(crop, (max(1, int(crop.shape[1] * sc)), max(1, int(crop.shape[0] * sc))))
            cell = np.full((260, 320, 3), 255, dtype=np.uint8)
            cell[36:36 + th.shape[0], 10:10 + th.shape[1]] = th
            cv2.putText(cell, f"{s}:{p['id']} {reason} {p['area_acres_scale']:.1f}ac", (4, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 180), 1)
            tiles.append(cell)

    if not tiles:
        print("No flagged polygons!")
        return
    cols = 5
    out_dir = os.path.join(C.QA_DIR, "audit")
    os.makedirs(out_dir, exist_ok=True)
    per_page = 30
    for pi in range(0, len(tiles), per_page):
        chunk = tiles[pi:pi + per_page]
        while len(chunk) % cols != 0:
            chunk.append(np.full((260, 320, 3), 255, dtype=np.uint8))
        rows = [np.hstack(chunk[r:r + cols]) for r in range(0, len(chunk), cols)]
        out_p = os.path.join(out_dir, f"audit_{pi // per_page + 1}.png")
        cv2.imwrite(out_p, np.vstack(rows))
        print(f"Wrote {out_p} ({len(tiles)} total flagged)")


if __name__ == "__main__":
    main()
