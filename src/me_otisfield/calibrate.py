"""Stage 2: calibrate each sheet's true plot scale from the embedded PDF /Measure
(rectilinear coordinate system) dict -- the authoritative scale.

Cornish rural sheets give C=6.94439 ft per page-point -> 1in=500ft; urban village
enlargements give C=1.38888 -> 1in=100ft. The flattened RGB sheets (R04,R07,U02,
U04,U06,U07) carry NO /Measure dict, so they fall back to the group scale (their
1-bit siblings prove rural=500 / urban=100 across the board).

Writes scale_ft_per_in (+ source) into each data/cornish/raster/<sheet>.frame.json.
"""
from __future__ import annotations
import json, os, re, sys
import fitz
import config as C


def measure_ft_per_in(sheet):
    d = fitz.open(C.pdf_path(sheet))
    out = (None, None)
    for xref in range(1, d.xref_length()):
        try:
            o = d.xref_object(xref, compressed=False)
        except Exception:
            continue
        if "/Measure" in o and "/RL" in o:
            m = re.search(r"/X\s*\[\s*<<\s*/C\s*([0-9.]+)", o)
            if m:
                c = float(m.group(1))
                ftin = c * 72.0                      # ft per page-point * 72 pt/in
                if ftin > 10:                        # reject degenerate identity (C=1/72)
                    out = (round(ftin, 1), "measure")
                    break
    d.close()
    return out


def calibrate(sheet):
    ftin, src = measure_ft_per_in(sheet)
    if ftin is None:
        if sheet in C.SCALE_OVERRIDES_FT_PER_IN:
            ftin = C.SCALE_OVERRIDES_FT_PER_IN[sheet]
            src = "scale_bar_verified"
        else:
            ftin = C.scale_ft_per_in(sheet)
            src = "fallback"
    fp = os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")
    meta = json.load(open(fp))
    meta["scale_ft_per_in"] = ftin
    meta["scale_source"] = src
    json.dump(meta, open(fp, "w"), indent=2)
    return ftin, src


def main():
    sheets = sys.argv[1:] or C.PARCEL_SHEETS
    for s in sheets:
        ftin, src = calibrate(s)
        print(f"{s}: scale = 1in={ftin:.0f}ft  ({src})")


if __name__ == "__main__":
    main()
