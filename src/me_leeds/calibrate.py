"""Stage 2: calibrate each sheet's ground scale (feet of ground per render pixel).

Leeds sheets carry NO embedded /Measure dict and NO scale bar graphic — the only
scale statement is the printed "SCALE 1 INCH = 500 FEET" in every title block. So
the per-pixel scale is purely geometric: ft_per_px = plot_scale_ft_per_in / dpi.

The "+/-" in the plotted scale (photo-reduction wobble) and any anisotropy are
absorbed later by the global silhouette->cousub similarity ICP fit (georeference),
which solves the true ground scale + rotation. Writes ft_per_px into each
data/leeds/raster/<sheet>.frame.json.
"""
from __future__ import annotations
import json, os, sys
import config as C


def calibrate(sheet):
    fp = os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")
    meta = json.load(open(fp))
    dpi = meta["dpi"]
    ftin = C.scale_ft_per_in(sheet)
    ft_per_px = ftin / dpi
    meta["scale_ft_per_in"] = ftin
    meta["ft_per_px"] = ft_per_px
    meta["scale_source"] = "titleblock-nominal"
    json.dump(meta, open(fp, "w"), indent=2)
    return ftin, ft_per_px


def main():
    sheets = sys.argv[1:] or C.PARCEL_SHEETS
    for s in sheets:
        ftin, ftpx = calibrate(s)
        print(f"{s:>3}: 1in={ftin:.0f}ft  ->  ft/px={ftpx:.4f}")


if __name__ == "__main__":
    main()
