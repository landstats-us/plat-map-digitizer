"""Extract and vectorize the 6 inset subdivisions (all at 1"=200', 1.500 px/ft) as virtual sheets:
  * 10_i1: M10 Inset #1 (Foss Cemetery Sub Div, lots 35-50)
  * 11_i1: M11 Inset #1 (Little River Cove, lots 9, 10, 16-38)
  * 14_i1: M14 Inset #1 (G.P. Cedar Point Sub Div, lots 15-26)
  * 19_i1: M19 Inset #1 (G.P. Deering Lake Sub Div, lots 21-29)
  * 19_i2: M19 Inset #2 (Lakeville Shores, lots 30-36)
  * 19_i3: M19 Inset #3 (Deering Lake Acres, P/O 13-25A/B/C lots 1-8)

Outputs data/weston/raw/pages/map_<name>.png + data/weston/work/map_<name>.polys.json + qa/weston/vectorize/map_<name>.poly.png
"""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
import config as C
import vectorize as V

INSET_SPECS: dict[str, dict] = {
    "10_i1": {
        "parent": "10",
        "map": "10",
        "scale_ft_per_in": 200.0,
        "bbox": (8965, 1920, 10055, 6700),
        "poly": None,
        "extra_lines": [],
    },
    "11_i1": {
        "parent": "11",
        "map": "11",
        "scale_ft_per_in": 200.0,
        "bbox": (3460, 355, 6520, 6760),
        "poly": [(3910, 360), (6320, 360), (6510, 1840), (5460, 1950), (5620, 3820), (4100, 6750), (3470, 6500), (4130, 3450)],
        "extra_lines": [],
    },
    "14_i1": {
        "parent": "14",
        "map": "14",
        "scale_ft_per_in": 200.0,
        "bbox": (7750, 325, 10050, 2760),
        "poly": [(8280, 326), (10048, 326), (10048, 2750), (7760, 2600)],
        "extra_lines": [],
    },
    "19_i1": {
        "parent": "19",
        "map": "19",
        "scale_ft_per_in": 200.0,
        "bbox": (8820, 3450, 10040, 6685),
        "poly": None,
        "extra_lines": [],
    },
    "19_i2": {
        "parent": "19",
        "map": "19",
        "scale_ft_per_in": 200.0,
        "bbox": (8820, 330, 10040, 3450),
        "poly": None,
        "extra_lines": [],
    },
    "19_i3": {
        "parent": "19",
        "map": "13",
        "scale_ft_per_in": 200.0,
        "bbox": (1240, 2890, 3845, 6170),
        "poly": None,
        "extra_lines": [],
    },
}


def main():
    C.ensure_dirs()
    parent_cache: dict[str, np.ndarray] = {}
    cal = json.load(open(os.path.join(C.WORK_DIR, "calibration.json")))
    for name, sp in INSET_SPECS.items():
        par = sp["parent"]
        if par not in parent_cache:
            parent_cache[par] = cv2.imread(C.raw_image_path(par), cv2.IMREAD_GRAYSCALE)
        g = parent_cache[par]
        x0, y0, x1, y1 = sp["bbox"]
        crop = g[y0:y1, x0:x1].copy()
        if sp["poly"]:
            mask = np.zeros(crop.shape, dtype=np.uint8)
            pts = np.asarray(sp["poly"], dtype=np.int32) - np.array([x0, y0], dtype=np.int32)
            cv2.fillPoly(mask, [pts], 255)
            crop[mask == 0] = 255
        # Pad 40px white margin around crop so edge parcels don't clip neatline
        pad = 40
        padded = np.full((crop.shape[0] + 2 * pad, crop.shape[1] + 2 * pad), 255, dtype=np.uint8)
        padded[pad:pad + crop.shape[0], pad:pad + crop.shape[1]] = crop
        for (ax, ay), (bx, by) in sp["extra_lines"]:
            cv2.line(padded, (ax - x0 + pad, ay - y0 + pad), (bx - x0 + pad, by - y0 + pad), 0, 3)
        dst_img = os.path.join(C.RAW_PAGES_DIR, f"map_{name}.png")
        cv2.imwrite(dst_img, padded)

        # Register temporarily in config.SHEETS & cal for vectorize_sheet
        C.SHEETS[name] = {
            "file": C.SHEETS[par]["file"],
            "url": C.SHEETS[par]["url"],
            "page": C.SHEETS[par]["page"],
            "kind": "detail",
            "nominal_scale_ft_per_in": sp["scale_ft_per_in"],
        }
        cal["sheets"][name] = {
            "image_wh": [int(padded.shape[1]), int(padded.shape[0])],
            "neatline_px": [10, 10, int(padded.shape[1]) - 10, int(padded.shape[0]) - 10],
            "north_arrow": None,
            "nominal_scale_ft_per_in": sp["scale_ft_per_in"],
            "nominal_px_per_ft": C.RENDER_DPI / sp["scale_ft_per_in"],
        }
        out = V.vectorize_sheet(name, cal, dbg=True)
        print(f"inset {name:>5s} (map {sp['map']:>2s}): {out['n_parcels']:3d} parcels  {out['total_acres']:6.2f} ac  rej={out['rejected']}", flush=True)


if __name__ == "__main__":
    main()
