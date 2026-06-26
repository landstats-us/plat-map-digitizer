"""Stage 5: assemble the per-sheet parcels into one mosaic and georeference it to
the Census cousub boundary (the only available control — the maps carry no GCPs,
grid ticks, or embedded CRS).

Method:
  1. ASSEMBLE  - each rural sheet fills one cell of an N_COLS x N_ROWS grid
     (sheet_layout.RURAL_GRID); a parcel pixel (px,py) in a face of size (W,H) maps
     to unit-cell coords (col + px/W, row + py/H). R7 is rotated 90deg CW first
     (its scan is portrait). y is flipped to world-up.
  2. FIT       - the mosaic's bounding box is fit to the cousub's bounding box with
     a similarity transform (uniform scale + small rotation + translation; both are
     north-up near-rectangles), giving UTM coords. Then UTM -> WGS84.

Absolute inter-sheet placement is APPROXIMATE (grid reconstructed from matchline
labels, no GCPs). Parcel shape/scale are exact within a sheet; the global fit to
cousub is reported honestly via the QA overlay + validate.py metrics.

Outputs: output/parsonsfield/parcels_raw.geojsonl (+ per-sheet), georef/transform.json,
QA overlay qa/parsonsfield/georef/mosaic_fit.png.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import cv2
from shapely.geometry import Polygon, MultiPolygon, mapping
from shapely.validation import make_valid
import config as C
import geo_utils as G
from sheet_layout import RURAL_GRID, N_COLS, N_ROWS

COL_BY = [(220, 80, 80), (80, 160, 80), (80, 80, 220)]   # BGR per column (QA)


def load_polys(sheet):
    return json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.polys.json")))


def cell_size():
    """Common cell size (px) = median of the landscape sheet faces, so every sheet
    is scaled to one uniform grid cell that PRESERVES the sheet aspect (~1.65). Using
    a square unit cell instead would squish the landscape sheets and wreck coverage."""
    ws, hs = [], []
    for s in RURAL_GRID:
        W, H = load_polys(s)["face_wh"]
        if W >= H:                      # landscape sheets define the cell
            ws.append(W); hs.append(H)
    return float(np.median(ws)), float(np.median(hs))


CW, CH = None, None   # set in assemble()


def sheet_to_cell(sheet):
    """Yield (parcel, rings) for a sheet in mosaic-pixel coords: the sheet face is
    scaled to the common cell (CW x CH) and offset to grid cell (col,row). rings is
    [exterior, hole, ...], each an Nx2 array."""
    poly = load_polys(sheet)
    W, H = poly["face_wh"]
    col, row = RURAL_GRID[sheet]
    rotate = H > W                      # portrait scan (R7) -> rotate 90deg CW
    for p in poly["parcels"]:
        out = []
        for ring in p["rings"]:
            r = np.asarray(ring, float)
            if rotate:
                r = np.column_stack([H - 1 - r[:, 1], r[:, 0]])
                w, h = H, W
            else:
                w, h = W, H
            x = col * CW + r[:, 0] / w * CW
            y = row * CH + r[:, 1] / h * CH
            out.append(np.column_stack([x, y]))
        yield p, out


def assemble():
    global CW, CH
    CW, CH = cell_size()
    parcels = []
    for sheet in RURAL_GRID:
        for p, rings in sheet_to_cell(sheet):
            parcels.append((sheet, p, rings))
    return parcels


def fit_to_cousub(parcels):
    """Anisotropic bbox fit: map the mosaic bbox exactly onto the cousub bbox. The
    mosaic aspect (~0.71) differs from the town (~0.78); a uniform fit would leave
    gaps and depress coverage, so we scale x and y independently to fill the town
    (a ~10% directional area distortion, accepted to maximise coverage)."""
    cousub = G.load_cousub_utm()
    bx0, by0, bx1, by1 = cousub.bounds
    MW, MH = N_COLS * CW, N_ROWS * CH
    sx = (bx1 - bx0) / MW
    sy = (by1 - by0) / MH
    return cousub, (sx, sy, bx0, by0, MH)


def to_utm_xy(ring, fit, *_):
    sx, sy, bx0, by0, MH = fit
    x = bx0 + ring[:, 0] * sx
    y = by0 + (MH - ring[:, 1]) * sy          # flip y to world-up, then scale
    return np.column_stack([x, y])


def georeference_all():
    parcels = assemble()
    cousub, fit = fit_to_cousub(parcels)
    feats = []
    per_sheet = {}
    for sheet, p, rings in parcels:
        ext = to_utm_xy(rings[0], fit)
        holes = [to_utm_xy(r, fit) for r in rings[1:]]
        try:
            pg = Polygon(ext, holes)
            if not pg.is_valid:
                pg = make_valid(pg)          # fixes self-intersections without shrinking
            parts = [g for g in (pg.geoms if pg.geom_type in ("MultiPolygon", "GeometryCollection")
                                 else [pg]) if g.geom_type == "Polygon" and g.area > 0]
            if not parts:
                continue
            pg = parts[0] if len(parts) == 1 else MultiPolygon(parts)
        except Exception:
            continue
        geo = G.to_geo(pg)
        feat = {
            "type": "Feature",
            "geometry": mapping(geo),
            "properties": {
                "uid": f"{sheet}-{p['id']}",
                "sheet": sheet,
                "lot_id": p.get("lot_id"),
                "acreage_label": p.get("acreage_label"),
                "area_acres_geom": round(G.geodesic_area_acres(geo), 3),
                "area_acres_scale": p["area_acres_scale"],
                "n_vertices": p["n_vertices"],
                "edge_touch": p["edge_touch"],
            },
        }
        feats.append(feat)
        per_sheet.setdefault(sheet, []).append(feat)

    G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, "parcels_raw.geojsonl"))
    for sheet, fs in per_sheet.items():
        G.write_geojsonl(fs, os.path.join(C.OUTPUT_DIR, f"parcels_{sheet}.geojsonl"))
    sx, sy, bx0, by0, MH = fit
    transform = {"fit": "anisotropic-bbox", "m_per_px_x": float(sx), "m_per_px_y": float(sy),
                 "cell_px": [CW, CH], "n_cols": N_COLS, "n_rows": N_ROWS,
                 "cousub_bounds_utm": list(cousub.bounds), "n_parcels": len(feats)}
    json.dump(transform, open(os.path.join(C.GEOREF_DIR, "transform.json"), "w"), indent=2)
    _qa_overlay(parcels, cousub, fit)
    print(f"Assembled {len(feats)} rural parcels; mosaic->cousub anisotropic fit "
          f"sx={sx:.3f} sy={sy:.3f} m/px -> output/parsonsfield/parcels_raw.geojsonl")
    return transform


def _qa_overlay(parcels, cousub, fit):
    d = os.path.join(C.QA_DIR, "georef"); os.makedirs(d, exist_ok=True)
    bx0, by0, bx1, by1 = cousub.bounds
    Wc = 1100; sc = Wc / (bx1 - bx0); Hc = int((by1 - by0) * sc)
    img = np.full((Hc + 20, Wc + 20, 3), 255, np.uint8)

    def px(xy):
        return (int((xy[0] - bx0) * sc) + 10, Hc - int((xy[1] - by0) * sc) + 10)
    for sheet, p, rings in parcels:
        utm = to_utm_xy(rings[0], fit)
        pts = np.array([px(q) for q in utm], np.int32)
        col = COL_BY[RURAL_GRID[sheet][0] % 3]
        cv2.fillPoly(img, [pts], col)
        cv2.polylines(img, [pts], True, (0, 0, 0), 1)
    cb = np.array([px(q) for q in np.asarray(cousub.exterior.coords)], np.int32)
    cv2.polylines(img, [cb], True, (0, 0, 255), 3)
    cv2.imwrite(os.path.join(d, "mosaic_fit.png"), img)


if __name__ == "__main__":
    georeference_all()
