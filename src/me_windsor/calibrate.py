"""Calibrate each sheet's true plot scale from the embedded PDF /Measure
(rectilinear coordinate system) dictionary -- the authoritative scale, which
differs from the printed legend ("1in=400ft") for the rural sheets: the Measure
dict gives 1in=500ft (cross-validated by parcel area-vs-labeled-acreage).

Writes scale_ft_per_in (+ source) into each data/raster/<sheet>.frame.json.
"""
from __future__ import annotations
import json, os, re, sys
import fitz
import src.me_windsor.config as C

RURAL_FALLBACK = 500.0
URBAN_FALLBACK = 100.0


def measure_ft_per_in(sheet):
    d = fitz.open(C.pdf_path(sheet))
    for xref in range(1, d.xref_length()):
        try:
            o = d.xref_object(xref, compressed=False)
        except Exception:
            continue
        if "/Measure" in o and "/RL" in o:
            m = re.search(r"/X\s*\[\s*<<\s*/C\s*([0-9.]+)", o)
            if m:
                c = float(m.group(1))
                ftin = c * 72.0           # feet per page-point * 72 pt/in
                # reject degenerate identity measures (e.g. R06: C=1/72 -> 1 ft/in)
                if ftin > 10:
                    return round(ftin, 1), "measure"
    return None, None


def calibrate(sheet):
    ftin, src = measure_ft_per_in(sheet)
    if ftin is None:
        ftin = URBAN_FALLBACK if sheet.startswith("U") else RURAL_FALLBACK
        src = "fallback"
    fp = os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")
    meta = json.load(open(fp))
    meta["scale_ft_per_in"] = ftin
    meta["scale_source"] = src
    json.dump(meta, open(fp, "w"), indent=2)
    return ftin, src


if __name__ == "__main__":
    sheets = sys.argv[1:] or C.PARCEL_SHEETS
    for s in sheets:
        ftin, src = calibrate(s)
        print(f"{s}: scale = 1in={ftin:.0f}ft  ({src})")
