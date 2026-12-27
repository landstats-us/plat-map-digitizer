"""Stage 1: Extract pure OCG-isolated vector parcel geometry, water/ROW boundaries,
hooks, townline, and vector lot labels directly into NAD83 / UTM zone 19N (EPSG:26919)
using each sheet's embedded Esri ArcMap GeoPDF /VP /BBox /Measure affine transform.

Per sheet, we isolate:
  - `Parcels_a`          : parcel lines, ROW-edge lines, townline (width > 1.5 pt)
  - `Lakes, ponds, rivers` & `ME_HYD24_A` : shoreline closing rings (lakefront lots)
  - `ROW`                : public road right-of-way fill polygons
  - `Hooks`              : survey hooks connecting multi-part parcels across roads/streams
  - `Lots_48h`/`Lots_12h`: vector lot-number labels
  - `Maps_48h`/`Maps_12h`: "See Map N" labels (used to sanity-check sheet layout)
  - `Towns_48h`/`Towns_12h`: neighbor town labels

Polygonization preserves interior rings (holes) and tags every parcel face with all
lot labels falling inside it.

Outputs:
  data/somerville/georef/geopdf_transforms.json
  data/somerville/work/<sheet>.utm.json
"""
from __future__ import annotations
import json, os, re, sys
import numpy as np
import pymupdf
import shapely
from shapely.geometry import LineString, Point, Polygon, MultiPolygon, mapping
from shapely.ops import unary_union, polygonize_full
from shapely.strtree import STRtree
import config as C
import geo_utils as G

LOT_RE = re.compile(r"^\d{1,4}[A-Z]{0,2}(?:-\d{1,4}[A-Z]{0,2})?$")


def _mc_to_name(doc, page) -> dict[str, str]:
    raw_p = doc.xref_object(page.xref)
    x2n = {k: v["name"].rstrip("\x00") for k, v in doc.get_ocgs().items()}
    pm = re.search(r"/Properties\s*<<([^>]+)>>", raw_p)
    if not pm:
        return {}
    return {
        m.group(1): x2n.get(int(m.group(2)), m.group(2))
        for m in re.finditer(r"/(MC\d+)\s+(\d+)\s+0\s+R", pm.group(1))
    }


def _extract_layer_data(pdf_path: str, keep_names: set[str], want_text: bool = False):
    """Filter the page content stream in memory to retain only the requested OCG layers,
    preserving exact ArcMap vector coordinates and text positions."""
    doc = pymupdf.open(pdf_path)
    p = doc[0]
    mc2n = _mc_to_name(doc, p)
    keep_mcs = {mc for mc, n in mc2n.items() if n in keep_names}
    if not keep_mcs:
        doc.close()
        return [], []
    cs = p.read_contents()
    toks = re.split(rb"(/OC\s+/MC\d+\s+BDC|\bBDC\b|\bBMC\b|\bEMC\b)", cs)
    out = []
    stack = []
    cur = "ROOT"
    for tok in toks:
        m = re.match(rb"/OC\s+/(MC\d+)\s+BDC", tok)
        if m:
            stack.append(cur)
            cur = m.group(1).decode()
            continue
        if tok in (b"BDC", b"BMC"):
            stack.append(cur)
            continue
        if tok == b"EMC":
            if stack:
                cur = stack.pop()
            continue
        if cur in keep_mcs:
            out.append(tok)
    xrefs = p.get_contents()
    doc.update_stream(xrefs[0], b" " + b"\n".join(out) + b" ")
    for xr in xrefs[1:]:
        doc.update_stream(xr, b"")
    ds = [] if want_text else p.get_drawings()
    txts = []
    if want_text:
        for b in p.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                for sp in l["spans"]:
                    t = sp["text"].strip()
                    if t:
                        x, y = sp["origin"]
                        sz = float(sp["size"])
                        # Span bbox center is more accurate for rotated/multi-char labels
                        bx0, by0, bx1, by1 = sp["bbox"]
                        txts.append({
                            "text": t,
                            "size": round(sz, 2),
                            "x": (bx0 + bx1) / 2.0,
                            "y": (by0 + by1) / 2.0,
                            "ox": x,
                            "oy": y,
                        })
    doc.close()
    return ds, txts


def _flatten_to_utm(d, coef) -> list[list[tuple[float, float]]]:
    """Return list of polylines in UTM 19N (beziers chorded into 4 segments)."""
    lines = []
    cur = []

    def pt(p):
        return G.apply_affine(coef, float(p.x), float(p.y))

    for it in d["items"]:
        op = it[0]
        if op == "l":
            p0, p1 = pt(it[1]), pt(it[2])
            if cur and abs(cur[-1][0] - p0[0]) < 0.05 and abs(cur[-1][1] - p0[1]) < 0.05:
                cur.append(p1)
            else:
                if len(cur) >= 2:
                    lines.append(cur)
                cur = [p0, p1]
        elif op == "c":
            # Cubic bezier chorded into 4 straight segments
            p0, p1, p2, p3 = it[1], it[2], it[3], it[4]
            pts = []
            for k in range(5):
                t = k / 4.0
                mt = 1.0 - t
                x = mt**3 * p0.x + 3 * mt**2 * t * p1.x + 3 * mt * t**2 * p2.x + t**3 * p3.x
                y = mt**3 * p0.y + 3 * mt**2 * t * p1.y + 3 * mt * t**2 * p2.y + t**3 * p3.y
                pts.append(G.apply_affine(coef, x, y))
            if cur and abs(cur[-1][0] - pts[0][0]) < 0.05 and abs(cur[-1][1] - pts[0][1]) < 0.05:
                cur.extend(pts[1:])
            else:
                if len(cur) >= 2:
                    lines.append(cur)
                cur = pts
        elif op == "re":
            if len(cur) >= 2:
                lines.append(cur)
                cur = []
            r = it[1]
            c = [
                G.apply_affine(coef, r.x0, r.y0),
                G.apply_affine(coef, r.x1, r.y0),
                G.apply_affine(coef, r.x1, r.y1),
                G.apply_affine(coef, r.x0, r.y1),
                G.apply_affine(coef, r.x0, r.y0),
            ]
            lines.append(c)
    if len(cur) >= 2:
        lines.append(cur)
    return lines


def _near(a, b, tol=C.COLOR_TOL):
    return a is not None and all(abs(a[i] - b[i]) <= tol for i in range(3))


def _poly_from_drawing(d, coef) -> list[Polygon]:
    polys = []
    for pl in _flatten_to_utm(d, coef):
        if len(pl) >= 3:
            if pl[0] != pl[-1]:
                pl = pl + [pl[0]]
            if len(pl) >= 4:
                try:
                    pg = Polygon(pl)
                    if not pg.is_valid:
                        pg = pg.buffer(0)
                    if isinstance(pg, Polygon) and pg.area > 1.0:
                        polys.append(pg)
                    elif isinstance(pg, MultiPolygon):
                        polys.extend([g for g in pg.geoms if g.area > 1.0])
                except Exception:
                    pass
    return polys


def extract_sheet(sheet: str) -> tuple[dict, dict]:
    pdf = C.pdf_path(sheet)
    gp = G.extract_geopdf_affine(pdf)
    coef = gp["coef"]
    n = C.sheet_num(sheet)
    lots_layer = "Lots_48h" if n <= 10 else "Lots_12h"
    maps_layer = "Maps_48h" if n <= 10 else "Maps_12h"

    ds_parc, _ = _extract_layer_data(pdf, {"Parcels_a"})
    ds_lakes, _ = _extract_layer_data(pdf, {"Lakes, ponds, rivers"})
    ds_streams, _ = _extract_layer_data(pdf, {"ME_HYD24_A"})
    ds_row, _ = _extract_layer_data(pdf, {"ROW"})
    ds_hooks, _ = _extract_layer_data(pdf, {"Hooks"})
    _, tx_lots = _extract_layer_data(pdf, {lots_layer}, want_text=True)
    _, tx_maps = _extract_layer_data(pdf, {maps_layer}, want_text=True)
    ds_water = ds_lakes  # only closed water bodies for polygonization (ME_HYD24_A has crossing streams)

    # Also build the data-frame clip box polygon in UTM from PDF /VP /BBox
    bb = gp["bbox_pdf"]
    W, H = gp["page_pts"]
    bb_utm = Polygon([
        G.apply_affine(coef, bb[0], H - bb[1]),
        G.apply_affine(coef, bb[2], H - bb[1]),
        G.apply_affine(coef, bb[2], H - bb[3]),
        G.apply_affine(coef, bb[0], H - bb[3]),
    ])

    segs: list[LineString] = []
    town_segs: list[list[list[float]]] = []
    row_lines: list[LineString] = []

    for d in ds_parc:
        col = d.get("color")
        w = d.get("width") or 0
        pls = _flatten_to_utm(d, coef)
        for pl in pls:
            ls = LineString(pl)
            if ls.length <= 0.01:
                continue
            segs.append(ls)
            if _near(col, C.COL_TOWNLINE) and w > C.TOWNLINE_MIN_WIDTH:
                town_segs.append([[round(x, 3), round(y, 3)] for x, y in pl])
            elif _near(col, (0.0, 0.0, 0.0)):
                row_lines.append(ls)

    # Add water/hydro lines & rings so lakefront parcels close cleanly!
    water_polys = []
    for d in ds_water:
        if d.get("fill") is not None:
            for pg in _poly_from_drawing(d, coef):
                water_polys.append(pg)
                segs.append(LineString(pg.exterior.coords))
                for ir in pg.interiors:
                    segs.append(LineString(ir.coords))
        else:
            for pl in _flatten_to_utm(d, coef):
                ls = LineString(pl)
                if ls.length > 0.01:
                    segs.append(ls)

    # Add ROW polygon boundaries too (rarely needed since Parcels_a has black ROW edges,
    # and we tag/filter out ROW faces if they happen to have no lot label)
    row_polys = []
    for d in ds_row:
        for pg in _poly_from_drawing(d, coef):
            row_polys.append(pg)

    # Add Hooks (survey hooks connecting split parcels across roads/streams)
    hooks = []
    for d in ds_hooks:
        for pl in _flatten_to_utm(d, coef):
            if len(pl) >= 2:
                hooks.append([[round(x, 3), round(y, 3)] for x, y in pl])

    # Lot labels -> UTM points
    labels = []
    non_lot_notes = []
    for tk in tx_lots:
        E, N = G.apply_affine(coef, tk["x"], tk["y"])
        txt = tk["text"].strip()
        if LOT_RE.match(txt):
            labels.append({"lot": txt, "x": round(E, 3), "y": round(N, 3), "size": tk["size"]})
        else:
            non_lot_notes.append({"text": txt, "x": round(E, 3), "y": round(N, 3)})

    # Polygonize pure parcel+water boundary network in UTM 19N
    # Note: clip? No, ArcMap already clips vectors to /VP /BBox, and we snap on 5 cm grid.
    merged = unary_union(segs)
    merged = shapely.set_precision(merged, C.SNAP_GRID_M)
    polys_gc, cuts, dangles, invalids = polygonize_full(merged)
    faces = [
        f for f in getattr(polys_gc, "geoms", [polys_gc])
        if isinstance(f, Polygon) and f.area >= C.MIN_PARCEL_M2
    ]

    # Assign each lot label to its containing face (preferring smallest containing face if nested!)
    ftree = STRtree(faces) if faces else None
    face_lots: dict[int, list[str]] = {}
    unmatched_labels = []
    for lb in labels:
        pt = Point(lb["x"], lb["y"])
        hits = []
        if ftree is not None:
            for j in ftree.query(pt):
                j = int(j)
                if faces[j].contains(pt):
                    hits.append((faces[j].area, j))
        if hits:
            hits.sort()
            j = hits[0][1]
            face_lots.setdefault(j, []).append(lb["lot"])
        else:
            # Try tiny 3m/10m fallback check for labels sitting just outside tiny slivers or narrow lakefront lots
            near_hits = []
            if ftree is not None:
                for j in ftree.query(pt.buffer(12.0)):
                    j = int(j)
                    d = faces[j].distance(pt)
                    if d <= 12.0:
                        near_hits.append((d, faces[j].area, j))
            if near_hits:
                near_hits.sort()
                j = near_hits[0][2]
                # Keep note of nearest distance for QA
                unmatched_labels.append({**lb, "nearest_face_m": round(near_hits[0][0], 2), "nearest_lots": face_lots.get(j, [])})
            else:
                unmatched_labels.append({**lb, "nearest_face_m": None})

    # Also keep unlabeled faces (useful to inspect missing parcels or interior holes!)
    parcels = []
    unlabeled_faces = []
    for j, f in enumerate(faces):
        rec = {
            "geometry": mapping(f),
            "area_m2": round(f.area, 2),
            "n_holes": len(f.interiors),
        }
        if j in face_lots:
            rec["lots"] = face_lots[j]
            parcels.append(rec)
        else:
            unlabeled_faces.append(rec)

    # Also keep raw Parcels_a linework + townline + water for multi-sheet debugging / cross-sheet polygonize!
    parc_lines = []
    for d in ds_parc:
        col = d.get("color")
        w = d.get("width") or 0
        kind = "town" if (_near(col, C.COL_TOWNLINE) and w > C.TOWNLINE_MIN_WIDTH) else ("row" if _near(col, (0.0, 0.0, 0.0)) else "parcel")
        for pl in _flatten_to_utm(d, coef):
            if len(pl) >= 2:
                parc_lines.append({"kind": kind, "coords": [[round(x, 3), round(y, 3)] for x, y in pl]})

    water_lines = []
    for d in ds_lakes:
        if d.get("fill") is not None:
            for pg in _poly_from_drawing(d, coef):
                water_lines.append([[round(x, 3), round(y, 3)] for x, y in pg.exterior.coords])
                for ir in pg.interiors:
                    water_lines.append([[round(x, 3), round(y, 3)] for x, y in ir.coords])
        else:
            for pl in _flatten_to_utm(d, coef):
                if len(pl) >= 2:
                    water_lines.append([[round(x, 3), round(y, 3)] for x, y in pl])

    stream_lines = []
    for d in ds_streams:
        for pl in _flatten_to_utm(d, coef):
            if len(pl) >= 2:
                stream_lines.append([[round(x, 3), round(y, 3)] for x, y in pl])

    # Check how many faces are completely inside ROW or water (diagnostic only)
    out = {
        "sheet": sheet,
        "map_num": n,
        "is_inset": n >= 11,
        "geopdf": gp,
        "bbox_utm": mapping(bb_utm),
        "n_parcels_a_drawings": len(ds_parc),
        "n_faces_total": len(faces),
        "n_faces_labeled": len(parcels),
        "n_labels": len(labels),
        "n_unmatched_labels": len(unmatched_labels),
        "n_dangles": len(getattr(dangles, "geoms", [dangles])) if not dangles.is_empty else 0,
        "n_hooks": len(hooks),
        "non_lot_notes": non_lot_notes,
        "unmatched_labels": unmatched_labels,
        "labels": labels,
        "hooks": hooks,
        "townline": town_segs,
        "parc_lines": parc_lines,
        "water_lines": water_lines,
        "stream_lines": stream_lines,
        "row_polys": [mapping(p) for p in row_polys],
        "parcels": parcels,
        "unlabeled_faces_count": len(unlabeled_faces),
        "unlabeled_area_ac": round(sum(u["area_m2"] for u in unlabeled_faces) * C.ACRES_PER_M2, 1),
    }
    with open(os.path.join(C.WORK_DIR, f"{sheet}.utm.json"), "w") as f:
        json.dump(out, f)
    return gp, out


def main():
    sheets = sys.argv[1:] or C.PARCEL_SHEETS
    transforms = {}
    tot_lbl = tot_face = tot_unm = tot_hooks = 0
    for s in sheets:
        gp, out = extract_sheet(s)
        transforms[s] = gp
        tot_lbl += out["n_labels"]
        tot_face += out["n_faces_labeled"]
        tot_unm += out["n_unmatched_labels"]
        tot_hooks += out["n_hooks"]
        print(
            f"{s:6s} scale={gp['scale_m_per_pt']:.5f}m/pt res={gp['max_residual_m']:.3f}m "
            f"faces={out['n_faces_total']:3d} labeled={out['n_faces_labeled']:3d} "
            f"labels={out['n_labels']:3d} unm={out['n_unmatched_labels']:2d} "
            f"dangles={out['n_dangles']:3d} hooks={out['n_hooks']} "
            f"unlab_ac={out['unlabeled_area_ac']:6.1f} notes={[x['text'] for x in out['non_lot_notes']]}"
        )
        if out["unmatched_labels"]:
            print("   UNMATCHED:", [(u["lot"], u.get("nearest_face_m"), u.get("nearest_lots")) for u in out["unmatched_labels"][:10]])
    if not sys.argv[1:]:
        with open(os.path.join(C.GEOREF_DIR, "geopdf_transforms.json"), "w") as f:
            json.dump(transforms, f, indent=2)
    print(f"TOTAL: labeled_faces={tot_face} labels={tot_lbl} unmatched_labels={tot_unm} hooks={tot_hooks}")


if __name__ == "__main__":
    main()
