"""Stage 1: extract exact Esri GeoPDF affine transforms, extract exact sheet
polygons from Index_2026.pdf, render all 5 Belmont map sheets at 300 DPI,
and save QA overlay against TIGER cousub boundary.

Outputs:
  * data/belmont/work/georef.json         (PDF-pt & pixel -> UTM 19N affine coeffs)
  * data/belmont/work/sheet_polys.json    (exact Index_2026 Map polygons in UTM & px)
  * data/belmont/work/map_<i>_2026.png    (300 DPI RGB render of each map)
  * qa/belmont/georef_sheets_vs_tiger.png (visual verification overlay)
"""
from __future__ import annotations
import concurrent.futures
import json
import os
import re
import subprocess
import cv2
import numpy as np
import pymupdf
from pyproj import Transformer
from shapely.geometry import Point, Polygon, mapping
from shapely.ops import unary_union
import config as C
import geo_utils as G

_to_utm = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)


def parse_geopdf_transform(pdf_path: str) -> dict:
    """Parse the Esri ArcMap /VP /Layers /Measure /Subtype /GEO dictionary and
    fit exact affine transforms:
      pdf_pt (top-down PyMuPDF coords) -> UTM 19N (e, n)
      px (300 DPI render)              -> UTM 19N (e, n)
      UTM 19N (e, n)                   -> px (300 DPI render)
    """
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    page_w, page_h = float(pg.rect.width), float(pg.rect.height)
    page_obj = doc.xref_object(pg.xref, compressed=False)
    m_vp = re.search(
        r"/BBox\s*\[\s*([-\d.eE+\s]+)\]\s*/Name\s*<FEFF004C00610079006500720073>\s*/Measure\s*(\d+)\s+0\s+R",
        page_obj,
    )
    if not m_vp:
        raise RuntimeError(f"No ArcMap Layers GeoPDF viewport found in {pdf_path}")
    bbox = [float(x) for x in m_vp.group(1).split()]
    bx0, bx1 = min(bbox[0], bbox[2]), max(bbox[0], bbox[2])
    by0, by1 = min(bbox[1], bbox[3]), max(bbox[1], bbox[3])
    # ArcMap LPTS y=0 is TOP (north), y=1 is BOTTOM (south)
    top_mupdf = page_h - by1
    bot_mupdf = page_h - by0

    meas_obj = doc.xref_object(int(m_vp.group(2)), compressed=False)
    gpts = [float(x) for x in re.search(r"/GPTS\s*\[\s*([-\d.eE+\s]+)\]", meas_obj).group(1).split()]
    lpts = [float(x) for x in re.search(r"/LPTS\s*\[\s*([-\d.eE+\s]+)\]", meas_obj).group(1).split()]

    src_pt, dst_utm = [], []
    for k in range(0, len(gpts), 2):
        lat, lon = gpts[k], gpts[k + 1]
        lx, ly = lpts[k], lpts[k + 1]
        x_pt = bx0 + lx * (bx1 - bx0)
        y_pt = top_mupdf + ly * (bot_mupdf - top_mupdf)
        e, n = _to_utm.transform(lon, lat)
        src_pt.append([x_pt, y_pt, 1.0])
        dst_utm.append([e, n])

    A = np.array(src_pt, dtype=np.float64)
    B = np.array(dst_utm, dtype=np.float64)
    pt_to_utm, _, _, _ = np.linalg.lstsq(A, B, rcond=None)
    resid = np.linalg.norm(A @ pt_to_utm - B, axis=1)

    px_per_pt = C.RENDER_DPI / 72.0
    # [x_px, y_px, 1] -> [x_pt, y_pt, 1] -> [e, n]
    pt_scale = np.diag([1.0 / px_per_pt, 1.0 / px_per_pt, 1.0])
    px_to_utm = pt_scale @ pt_to_utm

    # Invert 3x3 affine for utm -> px
    M = np.eye(3, dtype=np.float64)
    M[:, :2] = px_to_utm
    utm_to_px = np.linalg.inv(M)[:, :2]

    sx_m_per_px = float(np.hypot(px_to_utm[0, 0], px_to_utm[0, 1]))
    sy_m_per_px = float(np.hypot(px_to_utm[1, 0], px_to_utm[1, 1]))
    m_per_px = 0.5 * (sx_m_per_px + sy_m_per_px)
    px_per_ft = C.M_PER_FT / m_per_px
    ft_per_in = float(np.hypot(pt_to_utm[0, 0], pt_to_utm[0, 1]) * 72.0 / C.M_PER_FT)

    return {
        "page_wh_pt": [page_w, page_h],
        "vp_bbox_pdf": [bx0, by0, bx1, by1],
        "vp_bbox_px": [
            bx0 * px_per_pt,
            (page_h - by1) * px_per_pt,
            bx1 * px_per_pt,
            (page_h - by0) * px_per_pt,
        ],
        "render_dpi": C.RENDER_DPI,
        "px_per_pt": px_per_pt,
        "pt_to_utm": pt_to_utm.tolist(),
        "px_to_utm": px_to_utm.tolist(),
        "utm_to_px": utm_to_px.tolist(),
        "m_per_px": m_per_px,
        "px_per_ft": float(px_per_ft),
        "ft_per_px": float(1.0 / px_per_ft),
        "ft_per_in": ft_per_in,
        "max_resid_m": float(resid.max()),
        "rms_resid_m": float(np.sqrt(np.mean(resid ** 2))),
    }


def extract_index_sheet_polygons(index_tr: dict) -> dict[str, Polygon]:
    """Extract the 5 exact vector sheet polygons from Index_2026.pdf layer 'Map'."""
    doc = pymupdf.open(C.INDEX_PDF)
    pg = doc[0]
    coeff = np.array(index_tr["pt_to_utm"], dtype=np.float64)

    digits = {}
    for b in pg.get_text("dict")["blocks"]:
        if b["type"] == 0:
            for l in b["lines"]:
                for s in l["spans"]:
                    t = s["text"].strip()
                    if t in C.ALL_SHEETS:
                        bb = s["bbox"]
                        u = np.array([(bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0, 1.0]) @ coeff
                        digits[t] = Point(float(u[0]), float(u[1]))

    sheets: dict[str, Polygon] = {}
    for d in pg.get_drawings():
        if d.get("layer") != "Map":
            continue
        pts = []
        for item in d["items"]:
            if item[0] == "l":
                if not pts:
                    pts.append((item[1].x, item[1].y))
                pts.append((item[2].x, item[2].y))
        if len(pts) < 3:
            continue
        arr = np.array([[x, y, 1.0] for x, y in pts], dtype=np.float64)
        poly = Polygon(arr @ coeff).buffer(0)
        lbl = next((k for k, pt in digits.items() if poly.contains(pt)), None)
        if lbl is None:
            raise RuntimeError(f"Could not match Map polygon at {poly.centroid} to a sheet digit")
        sheets[lbl] = poly
    if sorted(sheets.keys()) != C.ALL_SHEETS:
        raise RuntimeError(f"Expected sheets {C.ALL_SHEETS}, got {sorted(sheets.keys())}")
    return sheets


def utm_to_px_ring(coords, tr: dict) -> list[list[float]]:
    arr = np.asarray(coords, dtype=np.float64)[:, :2]
    hom = np.column_stack([arr, np.ones(len(arr))])
    px = hom @ np.array(tr["utm_to_px"], dtype=np.float64)
    return px.tolist()


def render_sheet(sheet: str) -> str:
    pdf_path = C.raw_pdf_path(sheet)
    out_prefix = os.path.join(C.WORK_DIR, f"map_{sheet}_2026")
    out_png = C.rendered_image_path(sheet)
    subprocess.check_call(
        ["pdftoppm", "-png", "-r", str(C.RENDER_DPI), "-singlefile", pdf_path, out_prefix]
    )
    if not os.path.exists(out_png):
        raise RuntimeError(f"Expected rendered PNG at {out_png}")
    return out_png


def plot_qa_overlay(sheet_polys: dict[str, Polygon], cousub_utm):
    all_g = unary_union(list(sheet_polys.values()) + [cousub_utm])
    minx, miny, maxx, maxy = all_g.bounds
    pad = 250.0
    minx -= pad; miny -= pad; maxx += pad; maxy += pad
    W = 1400
    scale = W / (maxx - minx)
    H = int(round((maxy - miny) * scale))
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)

    def to_img(coords):
        arr = np.asarray(coords, dtype=np.float64)
        xs = (arr[:, 0] - minx) * scale
        ys = H - (arr[:, 1] - miny) * scale
        return np.column_stack([xs, ys]).astype(np.int32)

    colors = {
        "1": (235, 190, 140),
        "2": (160, 220, 160),
        "3": (220, 175, 225),
        "4": (160, 215, 240),
        "5": (230, 220, 150),
    }
    for s, poly in sheet_polys.items():
        pts = to_img(list(poly.exterior.coords))
        cv2.fillPoly(canvas, [pts], colors[s])
        cv2.polylines(canvas, [pts], True, (60, 60, 60), 2)
        c = to_img([[poly.centroid.x, poly.centroid.y]])[0]
        cv2.putText(canvas, f"Map {s}", (int(c[0]) - 28, int(c[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)

    # TIGER cousub in red
    tpts = to_img(list(cousub_utm.exterior.coords))
    cv2.polylines(canvas, [tpts], True, (0, 0, 220), 3)
    out = os.path.join(C.QA_DIR, "georef_sheets_vs_tiger.png")
    cv2.imwrite(out, canvas)
    return out


def main():
    C.ensure_dirs()
    georef = {}
    georef["index"] = parse_geopdf_transform(C.INDEX_PDF)
    for s in C.ALL_SHEETS:
        georef[s] = parse_geopdf_transform(C.raw_pdf_path(s))
        print(
            f"map_{s}: max_resid={georef[s]['max_resid_m']:.3f}m  "
            f"scale=1\":{georef[s]['ft_per_in']:.2f}ft  "
            f"px/ft={georef[s]['px_per_ft']:.4f}",
            flush=True,
        )

    cousub_utm = G.load_cousub_utm()
    sheet_polys = extract_index_sheet_polygons(georef["index"])
    u = unary_union(list(sheet_polys.values()))
    iou = u.intersection(cousub_utm).area / u.union(cousub_utm).area
    print(
        f"Index sheets union: {u.area / 4046.8564224:.1f} ac vs TIGER {cousub_utm.area / 4046.8564224:.1f} ac  "
        f"(IoU={iou:.4f}, diff={cousub_utm.difference(u).area / 4046.8564224:.1f} ac Tilden Pond/edge)",
        flush=True,
    )

    sheet_data = {}
    for s in C.ALL_SHEETS:
        poly = sheet_polys[s]
        ext_px = utm_to_px_ring(list(poly.exterior.coords), georef[s])
        sheet_data[s] = {
            "area_acres": round(poly.area / 4046.8564224, 2),
            "inside_cousub_frac": round(poly.intersection(cousub_utm).area / poly.area, 4),
            "geometry_utm": mapping(poly),
            "exterior_px": ext_px,
        }

    with open(os.path.join(C.WORK_DIR, "georef.json"), "w") as f:
        json.dump(georef, f, indent=2)
    with open(os.path.join(C.WORK_DIR, "sheet_polys.json"), "w") as f:
        json.dump(sheet_data, f)

    qa_png = plot_qa_overlay(sheet_polys, cousub_utm)
    print(f"Wrote QA overlay: {qa_png}", flush=True)

    # Render all 5 sheets at 300 DPI in parallel
    with concurrent.futures.ProcessPoolExecutor(max_workers=5) as ex:
        futs = {ex.submit(render_sheet, s): s for s in C.ALL_SHEETS}
        for fut in concurrent.futures.as_completed(futs):
            s = futs[fut]
            out_png = fut.result()
            img = cv2.imread(out_png)
            print(f"Rendered map_{s}: {out_png} shape={img.shape}", flush=True)


if __name__ == "__main__":
    main()
