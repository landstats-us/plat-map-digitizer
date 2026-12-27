"""Extract approximate UTM sheet-limit regions for Maps 1..27 from index.png - basemap.png.

Also lets us double-check the exact sheet centers for georef_sheets.py.
"""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
from shapely.geometry import Polygon, mapping
import config as C
import geo_utils as G


def px_to_utm(u, v, M):
    return (M[0][0] * u + M[0][1] * v + M[0][2],
            M[1][0] * u + M[1][1] * v + M[1][2])


def main():
    C.ensure_dirs()
    tf = json.load(open(os.path.join(C.WORK_DIR, "basemap_transform.json")))
    M = tf["affine"]["M_px_to_utm"]
    idx_im = cv2.imread(os.path.join(C.RENDERS_DIR, "index.png"), cv2.IMREAD_GRAYSCALE)
    bm_im = cv2.imread(os.path.join(C.RENDERS_DIR, "basemap.png"), cv2.IMREAD_GRAYSCALE)
    H, W = idx_im.shape

    # Mask out legend (left), title block (bottom right), photo center dots, north arrow
    mask = np.ones((H, W), dtype=np.uint8)
    mask[:35, :] = 0
    mask[-35:, :] = 0
    mask[:, :35] = 0
    mask[:, -35:] = 0
    mask[int(H * 0.72):, int(W * 0.70):] = 0
    mask[int(H * 0.40):int(H * 0.60), :int(W * 0.16)] = 0
    mask[:int(H * 0.22), :int(W * 0.20)] = 0

    # Extra ink present in index.png but NOT in basemap.png = sheet limit lines + sheet numbers!
    bm_dil = cv2.dilate((bm_im < 200).astype(np.uint8), np.ones((7, 7), np.uint8))
    diff = ((idx_im < 170) & (bm_dil == 0) & (mask > 0)).astype(np.uint8)
    # Remove thin specks/noise
    diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # Save diff image for visual inspection
    cv2.imwrite(os.path.join(C.QA_DIR, "index_diff_sheets.png"),
                cv2.resize((1 - diff) * 255, (1809, 1062), interpolation=cv2.INTER_NEAREST))
    # Also draw pixel coordinate grid on index_tiger_check to read any sheet label centers cleanly
    vis = cv2.cvtColor(cv2.resize(idx_im, (1809, 1062), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    for x in range(0, 3618, 200):
        cv2.line(vis, (x // 2, 0), (x // 2, 1062), (230, 230, 255), 1)
        cv2.putText(vis, str(x), (x // 2 + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 200), 1)
    for y in range(0, 2124, 200):
        cv2.line(vis, (0, y // 2), (1809, y // 2), (230, 230, 255), 1)
        cv2.putText(vis, str(y), (2, y // 2 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 200), 1)
    cv2.imwrite(os.path.join(C.QA_DIR, "index_grid.png"), vis)
    print("Saved qa/mexico/index_diff_sheets.png and index_grid.png")


if __name__ == "__main__":
    main()
