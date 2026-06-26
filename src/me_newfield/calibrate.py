"""Stage 2: read the printed "SCALE IN FEET  0-200-400" bar on each sheet to get
the authoritative ground scale (FEET PER PIXEL at RENDER_DPI). These PDFs carry no
/Measure dict (Windsor) or vector scale (Pittston), so the drawn bar is the ONLY
scale source. The bar is a graphic baked into the drawing, so its px length encodes
the true raster scale regardless of how the scan was rescaled into the PDF page.

Finding (measured across all 63 sheets): the bar is 269 +/- 2 px wide for 400 ft
=> ft_per_px = 1.487 at 300 dpi, IDENTICAL on every sheet. So all detail sheets
share one scale AND orientation (windows of one 1977 photogrammetric compilation);
sheet assembly is therefore pure translation + a single global fit to the cousub.

Output: data/work/<sheet>.calib.json  and a roll-up data/georef/scales.json
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import cv2
import config as C

BAR_FEET = 400.0          # the bar spans 0 -> 400 ft (tick at 0, 200, 400)


def measure_bar_px(gray):
    """Width in px of the scale-bar baseline (tick-0 to tick-400) in the title
    strip. Returns None if not found. We search the bottom-right title region,
    extract horizontal runs, and reject the full-width title-strip border line."""
    H, W = gray.shape
    x0, x1 = int(0.78 * W), int(0.93 * W)
    y0, y1 = int(0.905 * H), int(0.965 * H)
    rw = x1 - x0
    sub = (gray[y0:y1, x0:x1] < C.INK_THRESH).astype(np.uint8)
    hl = cv2.morphologyEx(sub, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (61, 1)))
    n, _, st, _ = cv2.connectedComponentsWithStats(hl, 8)
    cand = []
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        if w < 0.85 * rw and 150 < w < 360 and h < 25:   # exclude border; bar ~269px
            cand.append(int(w))
    return max(cand) if cand else None


def calibrate(sheet, fallback_px):
    gray = cv2.imread(C.raster_path(sheet), cv2.IMREAD_GRAYSCALE)
    bar_px = measure_bar_px(gray)
    used = bar_px if bar_px else fallback_px
    ft_per_px = BAR_FEET / used
    out = {"sheet": sheet, "dpi": C.RENDER_DPI, "bar_px": bar_px,
           "bar_px_used": used, "ft_per_px": round(ft_per_px, 5),
           "ft_per_inch": round(ft_per_px * C.RENDER_DPI, 1),
           "from_bar": bar_px is not None}
    with open(os.path.join(C.WORK_DIR, f"{sheet}.calib.json"), "w") as f:
        json.dump(out, f)
    return out


def main():
    sheets = sys.argv[1:] or C.PARCEL_SHEETS
    # first pass: measure all, get the robust median as the fallback for misses
    raw = {}
    for s in sheets:
        gray = cv2.imread(C.raster_path(s), cv2.IMREAD_GRAYSCALE)
        raw[s] = measure_bar_px(gray)
    med = float(np.median([v for v in raw.values() if v])) if any(raw.values()) else 269.0
    results = {}
    for s in sheets:
        o = calibrate(s, med)
        results[s] = o["ft_per_px"]
        flag = "" if o["from_bar"] else "  (fallback median)"
        print(f"{s:9} bar_px={str(o['bar_px']):>4}  ft/px={o['ft_per_px']:.4f}  "
              f"ft/in={o['ft_per_inch']:.0f}{flag}")
    vals = np.array(list(results.values()))
    summary = {"median_ft_per_px": round(float(np.median(vals)), 5),
               "std_ft_per_px": round(float(vals.std()), 5),
               "bar_feet": BAR_FEET, "dpi": C.RENDER_DPI,
               "median_bar_px": round(med, 1), "per_sheet": results}
    with open(os.path.join(C.GEOREF_DIR, "scales.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\nmedian ft/px = {summary['median_ft_per_px']} (std {summary['std_ft_per_px']}) "
          f"-> 1in = {summary['median_ft_per_px']*C.RENDER_DPI:.0f} ft; wrote georef/scales.json")


if __name__ == "__main__":
    main()
