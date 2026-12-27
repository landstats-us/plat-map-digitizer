"""Stage 1: Parse exact Esri ArcGIS GeoPDF affine transforms for Embden Index.pdf
and all 35 tax map sheets (Map-01..Map-35) in EPSG:26919 (UTM 19N), plus extract
the 35 Map_Poly tile polygons from Index.pdf.

Outputs:
  * data/embden/work/georef.json
  * data/embden/work/map_index_tiles.json
"""
from __future__ import annotations
import json
import os
import re
import numpy as np
import pymupdf
from pyproj import Transformer
from shapely.geometry import Point, Polygon, mapping
from shapely.ops import unary_union
import config as C

_to_utm = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)


def parse_geopdf_transform(pdf_path: str, vp_name: str = "Layers") -> dict:
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    pw, ph = float(pg.rect.width), float(pg.rect.height)
    pobj = doc.xref_object(pg.xref, compressed=False)
    hex_name = "FEFF" + "".join(f"{ord(c):04X}" for c in vp_name)
    pat = (
        r"/BBox\s*\[\s*([-\d.eE+\s]+?)\s*\]\s*"
        r"/Measure\s*(\d+)\s*0\s*R\s*"
        r"/Name\s*<" + hex_name + r">"
    )
    m = re.search(pat, pobj, re.S | re.I)
    if not m:
        raise RuntimeError(f"GeoPDF viewport '{vp_name}' not found in {pdf_path}")
    bx0, by0, bx1, by1 = [float(x) for x in m.group(1).split()]
    meas = doc.xref_object(int(m.group(2)), compressed=False)
    gpts = [float(x) for x in re.search(r"/GPTS\s*\[\s*([-\d.eE+\s]+?)\s*\]", meas, re.S).group(1).split()]
    lpts = [float(x) for x in re.search(r"/LPTS\s*\[\s*([-\d.eE+\s]+?)\s*\]", meas, re.S).group(1).split()]

    # ArcGIS 10.x /BBox has [left, top, right, bottom] (by0 > by1).
    # LPTS ly=0 maps to by0 (top -> smallest y_mupdf), ly=1 maps to by1 (bottom -> largest y_mupdf).
    src_pt, dst_utm = [], []
    for k in range(0, len(gpts), 2):
        lat, lon = gpts[k], gpts[k + 1]
        lx, ly = lpts[k], lpts[k + 1]
        x_pt = bx0 + lx * (bx1 - bx0)
        y_mupdf = ph - (by0 + ly * (by1 - by0))
        e, n = _to_utm.transform(lon, lat)
        src_pt.append([x_pt, y_mupdf, 1.0])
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
    ang_deg = float(np.degrees(np.arctan2(pt_to_utm[0, 1], pt_to_utm[0, 0])))

    return {
        "page_wh_pt": [pw, ph],
        "vp_bbox_mupdf": [bx0, min(ph - by0, ph - by1), bx1, max(ph - by0, ph - by1)],
        "pt_to_utm": pt_to_utm.tolist(),
        "utm_to_pt": utm_to_pt.tolist(),
        "ft_per_in": round(ft_per_in, 3),
        "angle_deg": round(ang_deg, 3),
        "max_resid_m": float(resid.max()),
        "rms_resid_m": float(np.sqrt(np.mean(resid ** 2))),
    }


def parse_mc_polygons_utm(doc, pg, ocg_name: str, coeff: np.ndarray) -> list[dict]:
    """Parse exact straight-segment filled/stroked paths from an OCG content block.

    Returns list of dicts: {op, fill, stroke_w, poly_utm, n_rings}.
    Handles `q/Q`, `cm` affine stack, `rg`, `w`, `m`, `l`, `h`, `f`, `f*`, `S`, `s`.
    Converts PDF bottom-up coords (x, y_pdf) to MuPDF top-down (x, ph - y_pdf) before coeff.
    """
    ph = float(pg.rect.height)
    ocgs = doc.get_ocgs()
    pobj = doc.xref_object(pg.xref, compressed=False)
    pm = re.search(r"/Properties\s*<<(.*?)>>", pobj, re.S)
    props = {k: ocgs[int(v)]["name"] for k, v in re.findall(r"(/MC\d+)\s+(\d+)\s+0\s+R", pm.group(1))}
    target_mcs = {k for k, v in props.items() if v == ocg_name}
    if not target_mcs:
        return []

    full = b"".join(doc.xref_stream(xr) for xr in pg.get_contents()).decode("latin1")
    blocks = []
    for mc in target_mcs:
        for bm in re.finditer(r"/OC\s+" + re.escape(mc) + r"\s+BDC(.*?)EMC", full, re.S):
            blocks.append(bm.group(1))

    tok_re = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[A-Za-z*]+|/[A-Za-z0-9_.-]+")

    def mat_mul(a, b):
        return [
            a[0] * b[0] + a[1] * b[2],
            a[0] * b[1] + a[1] * b[3],
            a[2] * b[0] + a[3] * b[2],
            a[2] * b[1] + a[3] * b[3],
            a[4] * b[0] + a[5] * b[2] + b[4],
            a[4] * b[1] + a[5] * b[3] + b[5],
        ]

    def apply_pt(m, x, y):
        xp = m[0] * x + m[2] * y + m[4]
        yp = m[1] * x + m[3] * y + m[5]
        return (xp, ph - yp)

    def rings_to_geom(rings):
        valid_rings = []
        for r in rings:
            if len(r) < 3:
                continue
            pts = np.column_stack([np.array(r, dtype=np.float64), np.ones(len(r))]) @ coeff
            if np.hypot(pts[0, 0] - pts[-1, 0], pts[0, 1] - pts[-1, 1]) > 1e-3:
                pts = np.vstack([pts, pts[0]])
            if len(pts) < 4:
                continue
            p = Polygon(pts).buffer(0)
            if not p.is_empty and p.area > 1e-4:
                valid_rings.append(p)
        if not valid_rings:
            return None
        # Even-odd symmetric_difference handles arbitrary nested holes and islands cleanly!
        g = valid_rings[0]
        for vr in valid_rings[1:]:
            g = g.symmetric_difference(vr)
        g = g.buffer(0)
        return g if (not g.is_empty and g.area > 1e-4) else None

    out = []
    for blk in blocks:
        ctm = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        fill_rgb = None
        stroke_rgb = None
        stroke_w = None
        stack = []
        nums: list[float] = []
        rings: list[list[tuple[float, float]]] = []
        cur: list[tuple[float, float]] = []
        is_clip = False

        for tok in tok_re.findall(blk):
            c0 = tok[0]
            if c0 in "+-0123456789.":
                nums.append(float(tok))
                continue
            if tok == "q":
                stack.append((ctm[:], fill_rgb, stroke_rgb, stroke_w))
            elif tok == "Q":
                if stack:
                    ctm, fill_rgb, stroke_rgb, stroke_w = stack.pop()
            elif tok == "cm" and len(nums) >= 6:
                ctm = mat_mul(nums[-6:], ctm)
            elif tok == "rg" and len(nums) >= 3:
                fill_rgb = tuple(round(x, 3) for x in nums[-3:])
            elif tok == "RG" and len(nums) >= 3:
                stroke_rgb = tuple(round(x, 3) for x in nums[-3:])
            elif tok == "w" and len(nums) >= 1:
                # Transform stroke width by CTM scale
                sc = float(np.hypot(ctm[0], ctm[1]))
                stroke_w = round(nums[-1] * sc, 3)
            elif tok == "m" and len(nums) >= 2:
                if cur:
                    rings.append(cur)
                cur = [apply_pt(ctm, nums[-2], nums[-1])]
            elif tok == "l" and len(nums) >= 2:
                cur.append(apply_pt(ctm, nums[-2], nums[-1]))
            elif tok == "h":
                if cur:
                    rings.append(cur)
                    cur = []
            elif tok in ("W", "W*"):
                is_clip = True
            elif tok == "n":
                rings = []
                cur = []
                is_clip = False
            elif tok in ("S", "s", "f", "F", "f*", "B", "B*", "b", "b*"):
                if cur:
                    rings.append(cur)
                    cur = []
                if not is_clip and rings:
                    geom = rings_to_geom(rings)
                    if geom is not None:
                        out.append({
                            "op": tok,
                            "fill": fill_rgb if tok in ("f", "F", "f*", "B", "B*", "b", "b*") else None,
                            "stroke": stroke_rgb if tok in ("S", "s", "B", "B*", "b", "b*") else None,
                            "stroke_w": stroke_w if tok in ("S", "s", "B", "B*", "b", "b*") else None,
                            "geom": geom,
                            "n_rings": len(rings),
                        })
                rings = []
                cur = []
                is_clip = False
            nums = []
    return out


def extract_index_tiles(index_georef: dict) -> dict:
    coeff = np.array(index_georef["pt_to_utm"], dtype=np.float64)
    doc = pymupdf.open(C.INDEX_PDF)
    pg = doc[0]
    items = parse_mc_polygons_utm(doc, pg, "Map_Poly", coeff)
    filled = [it["geom"] for it in items if it["fill"] is not None and it["geom"].area > 5000.0]

    # Extract 36pt #a80000 sheet number labels
    labels = []
    for b in pg.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        for l in b["lines"]:
            for s in l["spans"]:
                t = s["text"].strip()
                if s["size"] >= 30.0 and s["color"] == 0xA80000 and t.isdigit():
                    bb = s["bbox"]
                    cx = 0.5 * (bb[0] + bb[2])
                    cy = 0.5 * (bb[1] + bb[3])
                    u = np.array([cx, cy, 1.0]) @ coeff
                    labels.append((str(int(t)), Point(float(u[0]), float(u[1]))))
    if len(labels) != 35:
        raise RuntimeError(f"Expected 35 sheet labels in Index.pdf, found {len(labels)}: {labels}")

    # One of the 36 filled polygons is probably a duplicate/background/sub-tile; match each label to smallest containing filled poly
    tiles = {}
    used = set()
    # Sort by area ascending of smallest containing polygon so smaller inset tiles claim first
    order = []
    for lbl, pt in labels:
        cands = [(g.area, i, g) for i, g in enumerate(filled) if g.contains(pt)]
        cands.sort(key=lambda x: x[0])
        if cands:
            order.append((0, cands[0][0], lbl, pt))
        else:
            dists = [(g.distance(pt), i, g) for i, g in enumerate(filled)]
            dists.sort(key=lambda x: x[0])
            order.append((1, dists[0][0], lbl, pt))
    order.sort()
    for kind, _, lbl, pt in order:
        if kind == 0:
            cands = [(g.area, i, g) for i, g in enumerate(filled) if i not in used and g.contains(pt)]
            cands.sort(key=lambda x: x[0])
            if not cands:
                cands = [(g.distance(pt), i, g) for i, g in enumerate(filled) if i not in used]
                cands.sort(key=lambda x: x[0])
        else:
            cands = [(g.distance(pt), i, g) for i, g in enumerate(filled) if i not in used]
            cands.sort(key=lambda x: x[0])
        _, bi, bg = cands[0]
        used.add(bi)
        tiles[lbl] = {
            "sheet": lbl,
            "area_acres": round(bg.area / 4046.8564224, 2),
            "geometry_utm": mapping(bg),
        }

    return dict(sorted(tiles.items(), key=lambda kv: int(kv[0])))


def main():
    C.ensure_dirs()
    georef = {"index": parse_geopdf_transform(C.INDEX_PDF, "Layers")}
    print(
        f"Index : max_resid={georef['index']['max_resid_m']:.3f}m  "
        f"1\"={georef['index']['ft_per_in']:7.2f}ft  ang={georef['index']['angle_deg']:6.2f}deg",
        flush=True,
    )
    for s in C.ALL_SHEETS:
        tr = parse_geopdf_transform(C.raw_pdf_path(s), "Layers")
        georef[s] = tr
        print(
            f"Map-{int(s):02d}: max_resid={tr['max_resid_m']:.3f}m  "
            f"1\"={tr['ft_per_in']:6.2f}ft  ang={tr['angle_deg']:6.2f}deg",
            flush=True,
        )
    out = os.path.join(C.WORK_DIR, "georef.json")
    with open(out, "w") as f:
        json.dump(georef, f, indent=2)
    print(f"Wrote {out}")

    tiles = extract_index_tiles(georef["index"])
    tiles_out = os.path.join(C.WORK_DIR, "map_index_tiles.json")
    with open(tiles_out, "w") as f:
        json.dump(tiles, f, indent=2)
    print(f"Extracted {len(tiles)} Map_Poly tiles -> {tiles_out}")
    for k, v in tiles.items():
        print(f"  tile {int(k):2d}: {v['area_acres']:8.2f} ac")


if __name__ == "__main__":
    main()
