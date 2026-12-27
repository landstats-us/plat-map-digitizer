"""Stage 1: parse exact Esri ArcMap 10.7.1 GeoPDF affine transforms for Morrill
index and all 11 zone maps (mo1.pdf .. mo11.pdf).

Outputs:
  * data/morrill/work/georef.json
"""
from __future__ import annotations
import json
import os
import re
import numpy as np
import pymupdf
from pyproj import Transformer
import config as C

_to_utm = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)


def parse_geopdf_transform(pdf_path: str) -> dict:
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

    M = np.eye(3, dtype=np.float64)
    M[:, :2] = pt_to_utm
    utm_to_pt = np.linalg.inv(M)[:, :2]

    sx = float(np.hypot(pt_to_utm[0, 0], pt_to_utm[0, 1]))
    ft_per_in = float(sx * 72.0 / C.M_PER_FT)

    return {
        "page_wh_pt": [page_w, page_h],
        "vp_bbox_mupdf": [bx0, top_mupdf, bx1, bot_mupdf],
        "pt_to_utm": pt_to_utm.tolist(),
        "utm_to_pt": utm_to_pt.tolist(),
        "ft_per_in": ft_per_in,
        "max_resid_m": float(resid.max()),
        "rms_resid_m": float(np.sqrt(np.mean(resid ** 2))),
    }


def main():
    C.ensure_dirs()
    georef = {"index": parse_geopdf_transform(C.INDEX_PDF)}
    print(
        f"index : max_resid={georef['index']['max_resid_m']:.3f}m  "
        f"1\"={georef['index']['ft_per_in']:.2f}ft",
        flush=True,
    )
    for s in C.ALL_SHEETS:
        tr = parse_geopdf_transform(C.raw_pdf_path(s))
        georef[s] = tr
        print(
            f"mo{s:2s}  : max_resid={tr['max_resid_m']:.3f}m  1\"={tr['ft_per_in']:.2f}ft",
            flush=True,
        )
    out = os.path.join(C.WORK_DIR, "georef.json")
    with open(out, "w") as f:
        json.dump(georef, f, indent=2)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
