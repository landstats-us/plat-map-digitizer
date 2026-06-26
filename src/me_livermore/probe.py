"""One-off probe: characterize every Livermore PDF (page size, raster vs vector,
text layer, /Measure scale dict). Informs config (raster class + per-sheet scale)."""
from __future__ import annotations
import re, json
import fitz
import config as C


def measure_c(doc):
    for xref in range(1, doc.xref_length()):
        try:
            o = doc.xref_object(xref, compressed=False)
        except Exception:
            continue
        if "/Measure" in o and "/RL" in o:
            m = re.search(r"/X\s*\[\s*<<\s*/C\s*([0-9.]+)", o)
            if m:
                c = float(m.group(1))
                if c * 72.0 > 10:
                    return round(c, 5), round(c * 72.0, 1)
    return None, None


def probe(sheet):
    doc = fitz.open(C.pdf_path(sheet))
    pg = doc[0]
    w, h = pg.rect.width, pg.rect.height
    imgs = pg.get_images(full=True)
    # largest image dimensions
    maxpix = (0, 0)
    for im in imgs:
        xref = im[0]
        try:
            d = doc.extract_image(xref)
            if d["width"] * d["height"] > maxpix[0] * maxpix[1]:
                maxpix = (d["width"], d["height"])
        except Exception:
            pass
    draws = pg.get_drawings()
    txt = pg.get_text("words")
    c, ftin = measure_c(doc)
    doc.close()
    return {"sheet": sheet, "wpt": round(w), "hpt": round(h),
            "in": f'{w/72:.1f}x{h/72:.1f}', "n_img": len(imgs),
            "max_img": f"{maxpix[0]}x{maxpix[1]}", "n_draw": len(draws),
            "n_words": len(txt), "C": c, "ft_per_in": ftin}


def main():
    rows = [probe(s) for s in C.ALL_SHEETS]
    hdr = f'{"sheet":7}{"page_in":11}{"n_img":6}{"max_img":13}{"n_draw":8}{"n_words":8}{"ft/in":8}'
    print(hdr); print("-" * len(hdr))
    for r in rows:
        print(f'{r["sheet"]:7}{r["in"]:11}{r["n_img"]:<6}{r["max_img"]:13}'
              f'{r["n_draw"]:<8}{r["n_words"]:<8}{str(r["ft_per_in"]):8}')
    json.dump(rows, open("probe.json", "w"), indent=1)


if __name__ == "__main__":
    main()
