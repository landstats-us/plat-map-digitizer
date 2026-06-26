"""Probe each PDF: vector drawings vs embedded raster images vs text, page size,
and any /Measure scale dict. Decides whether Parsonsfield is a vector product
(read paths directly, like Pittston) or a raster plot (vectorize, like Windsor)."""
from __future__ import annotations
import sys, json
import fitz
import config as C


def probe(sheet):
    doc = fitz.open(C.pdf_path(sheet)); page = doc[0]
    W, H = page.rect.width, page.rect.height
    draws = page.get_drawings()
    n_fill = sum(1 for d in draws if d.get("fill") is not None)
    n_stroke = sum(1 for d in draws if d.get("color") is not None)
    n_items = sum(len(d["items"]) for d in draws)
    imgs = page.get_images(full=True)
    img_info = []
    for im in imgs:
        xref = im[0]
        try:
            pix_w, pix_h = im[2], im[3]
        except Exception:
            pix_w = pix_h = 0
        img_info.append((pix_w, pix_h, im[8] if len(im) > 8 else ""))
    text = page.get_text("text")
    n_textchars = len(text.strip())
    # raw /Measure
    measure = None
    try:
        raw = doc.xref_object(page.xref)
        if "/Measure" in raw:
            measure = "present"
    except Exception:
        pass
    doc.close()
    return {"sheet": sheet, "page_pt": (round(W), round(H)), "n_draws": len(draws),
            "n_fill": n_fill, "n_stroke": n_stroke, "n_path_items": n_items,
            "n_images": len(imgs), "max_img": max(img_info, default=(0, 0, "")),
            "text_chars": n_textchars, "measure": measure}


def main():
    sheets = sys.argv[1:] or C.PARCEL_SHEETS
    rows = []
    for s in sheets:
        r = probe(s)
        rows.append(r)
        print(f"{s:4} page={r['page_pt']} draws={r['n_draws']:5d} "
              f"(fill={r['n_fill']:4d} stroke={r['n_stroke']:5d} items={r['n_path_items']:6d}) "
              f"imgs={r['n_images']} max_img={r['max_img'][:2]} text={r['text_chars']:5d} "
              f"measure={r['measure']}")
    # summary verdict
    vec = sum(1 for r in rows if r["n_path_items"] > 500)
    ras = sum(1 for r in rows if r["n_images"] > 0 and r["max_img"][0] * r["max_img"][1] > 1_000_000)
    print(f"\n{len(rows)} sheets: vector-ish={vec}  big-raster={ras}")


if __name__ == "__main__":
    main()
