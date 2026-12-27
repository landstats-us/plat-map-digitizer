"""Apply surgical pixel seal lines to leaked Lowell, ME sheets, re-extract basins, and OCR new basins.

Reuses previous glm-ocr results whenever an unchanged polygon matches (IoU > 0.85).
Strictly caps glm-ocr at <= 4 workers.
"""
from __future__ import annotations
import concurrent.futures
import json
import os
import sys
import cv2
import numpy as np
from shapely.geometry import box
import config as C
import fix_helpers as FH
import ocr_labels as OCR

# Surgical (x0, y0, x1, y1) seal segments in 2640x2140 rectified px coords
SEALS: dict[str, list[tuple[int, int, int, int]]] = {
    "02": [
        # 7A outer left/top & 14 top & 60B top & 40 top-right
        (80, 215, 80, 755),
        (80, 215, 960, 215),
        (960, 215, 1595, 215),
        (1595, 215, 2100, 215),
        (2100, 215, 2100, 560),
        # 46 east edge & 32 bottom/east edge near SEE INSET
        (2100, 560, 2100, 960),
        (2558, 1550, 2558, 1938),
        (1375, 1938, 2558, 1938),
    ],
    "03": [
        # 60A bottom edge & 47 top edge
        (785, 1988, 1190, 1988),
        (2100, 100, 2180, 100),
        # Seal 16 / 19 seam tiny gaps
        (595, 1120, 925, 1120),
        (925, 1120, 925, 1345),
    ],
    "05": [
        # 12 left Passadumkeag edge & bottom edge
        (648, 282, 282, 1802),
        (282, 1802, 1280, 1802),
        # 15A left / top & 15 bottom
        (645, 282, 960, 282),
        (645, 535, 985, 535),
        (645, 1015, 985, 1015),
        # 21 top & 35 east/south
        (955, 282, 1315, 282),
        (1315, 282, 1315, 420),
        (1615, 920, 1615, 1270),
        # 2 & 1 bottom edge
        (1580, 1802, 2150, 1802),
    ],
    "06": [
        # 8 upper-left frame
        (1198, 412, 1450, 412),
        (1198, 412, 1198, 895),
    ],
    "08": [
        # 1/2/3 bottom edge
        (580, 2060, 760, 2060),
        # 21 top-right corner
        (1490, 100, 1885, 100),
    ],
    "09": [
        # Seal 10 dashed edge & 13-1..13-4 outer edge if open
        (1065, 1618, 1595, 1552),
    ],
    "10": [
        # Seal GREEN BUSH LANE between 24-2 and 24-1? No, check 25 shoreline & 13-4
        (218, 1345, 90, 1465),
        (90, 1465, 68, 1545),
        # 13-4 / 13-5 east border dashed line
        (1910, 995, 1910, 1285),
    ],
    "11": [
        # 20-10..20-16 bottom edge
        (1068, 1982, 1495, 1982),
        # 21C top-left corner
        (835, 1435, 895, 1435),
    ],
    "12": [
        # 14 left matchline
        (202, 745, 202, 938),
    ],
}

CLOSE_OVERRIDES = {
    "02": (3, 3),
    "03": (3, 3),
    "05": (3, 3),
    "06": (3, 3),
    "08": (3, 2),
    "09": (3, 3),
    "10": (3, 3),
    "11": (3, 3),
    "12": (3, 3),
}


def iou_bbox(a, b) -> float:
    ba = box(*a)
    bb = box(*b)
    inter = ba.intersection(bb).area
    if inter <= 0:
        return 0.0
    return inter / ba.union(bb).area


def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else sorted(SEALS.keys())
    for s in targets:
        ks, it = CLOSE_OVERRIDES.get(s, (3, 3))
        polys = FH.extract_with_seals(
            s,
            seals=SEALS.get(s, []),
            seal_thickness=4,
            close_ksize=ks,
            close_iters=it,
            min_face_px=100,
            max_hole_fill_px=2200,
            save_qa=True,
        )
        raw_prev = json.load(open(os.path.join(C.WORK_DIR, f"{s}.raw_polys.json")))
        ocr_prev = json.load(open(os.path.join(C.WORK_DIR, f"{s}.ocr.json")))
        exp = json.load(open(os.path.join(C.WORK_DIR, f"{s}.expected_roll.json")))
        exp_lots = set(exp["lots"].keys())

        # Index previous OCR results by bbox
        prev_by_id = {p["id"]: p for p in raw_prev["polys"]}
        ocr_by_id = {r["poly_id"]: r for r in ocr_prev["results"]}
        prev_items = [(prev_by_id[pid]["bbox"], ocr_by_id[pid]) for pid in ocr_by_id if pid in prev_by_id]

        H, W = 2140, 2640
        valid = [p for p in polys if p["area_px"] <= 0.25 * H * W and p["touches_edges"] < 2]
        reused = 0
        need_ocr = []
        results = {}
        for p in valid:
            best_iou, best_ocr = 0.0, None
            for pb, po in prev_items:
                v = iou_bbox(p["bbox"], pb)
                if v > best_iou:
                    best_iou, best_ocr = v, po
            if best_iou > 0.88 and best_ocr is not None:
                results[p["id"]] = dict(best_ocr, poly_id=p["id"], calc_acres=p["calc_acres_utm"])
                reused += 1
            else:
                need_ocr.append(p)

        if need_ocr:
            gray = cv2.imread(os.path.join(FH.RECT_DIR, f"map{s}.png"), cv2.IMREAD_GRAYSCALE)
            def _work(p):
                img = OCR.crop_poly(gray, p)
                txt = OCR.call_glm_ocr(img, OCR.PROMPT)
                lot, mac, cands = OCR.parse_candidates(txt, exp_lots)
                if lot is None and p["area_px"] >= 600:
                    txt2 = OCR.call_glm_ocr(img, OCR.RETRY_PROMPT)
                    lot2, mac2, cands2 = OCR.parse_candidates(txt2, exp_lots)
                    if lot2 is not None:
                        lot, mac, cands, txt = lot2, (mac2 or mac), cands2, txt2
                return {
                    "poly_id": p["id"],
                    "calc_acres": p["calc_acres_utm"],
                    "ocr_lot": lot,
                    "ocr_in_roll": lot in exp_lots if lot else False,
                    "map_acres": mac,
                    "cands": cands[:8],
                    "raw_text": txt[:200],
                }
            with concurrent.futures.ThreadPoolExecutor(max_workers=C.OCR_MAX_WORKERS) as ex:
                for r in ex.map(_work, need_ocr):
                    results[r["poly_id"]] = r

        res_list = [results[k] for k in sorted(results)]
        found = {r["ocr_lot"] for r in res_list if r["ocr_in_roll"]}
        with open(os.path.join(C.WORK_DIR, f"{s}.sealed_polys.json"), "w") as f:
            json.dump({"sheet": s, "polys": polys}, f)
        with open(os.path.join(C.WORK_DIR, f"{s}.sealed_ocr.json"), "w") as f:
            json.dump({
                "sheet": s, "tested": len(res_list), "reused": reused, "newly_ocred": len(need_ocr),
                "unique_roll_lots_found": len(found), "expected_roll_lots": len(exp_lots),
                "missing_roll_lots": sorted(exp_lots - found), "results": res_list,
            }, f, indent=2)
        print(f"sheet {s}: valid={len(valid):3d} (reused={reused:2d}, new_ocr={len(need_ocr):2d}) uniq={len(found):2d}/{len(exp_lots):2d} missing={len(exp_lots-found):2d}")


if __name__ == "__main__":
    main()
