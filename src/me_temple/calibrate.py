"""Stage 2: calibrate each sheet's ground scale (feet of ground per render pixel).

Temple sheets carry NO embedded /Measure dict and NO scale-bar graphic -- the only
scale statement is the printed "Scale 1" = NNN'" in each title block, and it VARIES by
sheet (R1=500', R5=800', U6=100', ...). So the per-pixel scale is geometric:
    ft_per_px = scale_ft_per_in / dpi
read per-sheet from config.SHEET_SCALE_FT_PER_IN.

The printed title scale is cross-checked against the maps' OWN printed ACREAGES and
frontage DIMENSIONS by the global fit / validation (georeference.py, validate.py),
which can refine the true ground scale per sheet if the title is a slight misread.
Writes ft_per_px into each data/temple/raster/<sheet>.frame.json.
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
    meta["scale_source"] = "titleblock"
    json.dump(meta, open(fp, "w"), indent=2)
    return ftin, ft_per_px


def main():
    sheets = sys.argv[1:] or C.ALL_SHEETS
    for s in sheets:
        ftin, ftpx = calibrate(s)
        print(f"{s:>3}: 1in={ftin:.0f}ft  ->  ft/px={ftpx:.4f}")


if __name__ == "__main__":
    main()
