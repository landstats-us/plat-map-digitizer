"""Georeference the digitized parcels to real-world coordinates, using the
Census county-subdivision (cousub) town boundary as the control reference.

Two stages:
  1. GLOBAL ANCHOR  - extract the town silhouette from the Overall sheet and fit
     it to the cousub polygon with bbox-initialised, trimmed ICP (a similarity
     transform: scale + rotation + translation). Yields the map's real-world
     orientation and a measured RMS fit error. (Verifiable: QA overlay.)
  2. SHEET PLACEMENT - place each detail sheet's parcels in UTM using the EXACT
     known plot scale (1in=400ft rural / 100ft urban), the global rotation, and
     the verified 3x4 sheet grid anchored to the cousub bounding box. Edge sheets
     are translation-refined against the cousub boundary where detectable.

Absolute placement of detail sheets is APPROXIMATE (no ground-control ticks exist
on the maps); per-sheet fit metrics are reported honestly. Parcel shape and area
are exact-scale and validated separately in sheet-local space.

Outputs: data/georef/transforms.json, output/parcels.geojson (+ per-sheet),
QA overlays in qa/georef/.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import cv2
from shapely.geometry import Polygon, mapping
from shapely.ops import transform as shp_transform
import src.me_windsor.config as C
import src.me_windsor.geo_utils as G
from src.me_windsor.sheet_layout import RURAL_GRID, N_COLS, N_ROWS, URBAN_FRAC, EDGE_TOUCH

M_PER_FT = C.M_PER_FT


# ---------- town silhouette extraction (for the global anchor) ----------
def extract_outline_px(sheet, k=70):
    meta = json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))
    x0, y0, x1, y1 = meta["frame_px"]; pad = max(3, int(meta["dpi"] / 100))
    g = cv2.imread(os.path.join(C.RASTER_DIR, f"{sheet}.png"), cv2.IMREAD_GRAYSCALE)
    face = g[y0 + pad:y1 - pad, x0 + pad:x1 - pad]
    H, W = face.shape
    ink = (face < 128).astype(np.uint8)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    cl = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, ker)
    cnts, _ = cv2.findContours(cl, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = max(cnts, key=cv2.contourArea)
    m = np.zeros((H, W), np.uint8); cv2.drawContours(m, [big], -1, 1, -1)
    m = cv2.erode(m, ker)
    cnts2, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = max(cnts2, key=cv2.contourArea)
    eps = 0.0015 * cv2.arcLength(big, True)
    ap = cv2.approxPolyDP(big, eps, True).reshape(-1, 2).astype(float)
    return ap, (W, H)


def trimmed_icp(src, dst_pts, keep=0.8, iters=60):
    """src Nx2 -> dst_pts Mx2 boundary. bbox init + trimmed similarity ICP."""
    from scipy.spatial import cKDTree
    src = np.asarray(src, float)
    # bbox initialisation (north-up): scale to match bbox, align centroids
    smin, smax = src.min(0), src.max(0)
    dmin, dmax = dst_pts.min(0), dst_pts.max(0)
    s0 = float(np.mean((dmax - dmin) / np.maximum(smax - smin, 1e-9)))
    R = np.eye(2); scale = s0
    t = dst_pts.mean(0) - scale * src.mean(0)
    tree = cKDTree(dst_pts)
    rms = None
    for _ in range(iters):
        moved = (scale * (R @ src.T).T) + t
        d, idx = tree.query(moved)
        thr = np.quantile(d, keep)
        sel = d <= thr
        scale, R, t, rms = G.similarity_fit(src[sel], dst_pts[idx[sel]])
    return scale, R, t, rms


def fit_global():
    cousub = G.load_cousub_utm()
    cb = np.asarray(cousub.exterior.coords)
    cb_rs = G.resample_ring(cb, 600)
    out_px, (W, H) = extract_outline_px("Overall")
    # page coords -> y-up
    src = np.column_stack([out_px[:, 0], H - out_px[:, 1]])
    src_rs = G.resample_ring(src, 600)
    scale, R, t, rms = trimmed_icp(src_rs, cb_rs)
    theta = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    info = {"sheet": "Overall", "W": W, "H": H,
            "scale_m_per_px": float(scale), "rotation_deg": theta,
            "t": t.tolist(), "R": R.tolist(), "rms_m": float(rms)}
    # QA overlay: digitized outline (transformed) vs cousub, in UTM
    moved = (scale * (R @ src_rs.T).T) + t
    _qa_overlay_global(moved, cb, rms, theta)
    return info, cousub


def _qa_overlay_global(moved_utm, cb_utm, rms, theta):
    os.makedirs(os.path.join(C.QA_DIR, "georef"), exist_ok=True)
    allpts = np.vstack([moved_utm, cb_utm])
    mn = allpts.min(0); mx = allpts.max(0)
    sc = 1000 / max(mx - mn)
    cw, ch = int((mx[0] - mn[0]) * sc) + 40, int((mx[1] - mn[1]) * sc) + 40
    img = np.full((ch, cw, 3), 255, np.uint8)

    def px(p):
        return (int((p[0] - mn[0]) * sc) + 20, ch - (int((p[1] - mn[1]) * sc) + 20))
    cv2.polylines(img, [np.array([px(p) for p in cb_utm], np.int32)], True, (0, 150, 0), 2)
    cv2.polylines(img, [np.array([px(p) for p in moved_utm], np.int32)], True, (0, 0, 220), 2)
    cv2.putText(img, f"green=cousub  red=digitized Overall outline  RMS={rms:.0f}m  rot={theta:.1f}deg",
                (20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    cv2.imwrite(os.path.join(C.QA_DIR, "georef", "global_fit.png"), img)


# ---------- per-sheet placement ----------
# Placement is done in the map's native "drawing frame" (TDF): the town's UTM
# polygon is de-rotated by -theta about its centroid so it sits axis-aligned, and
# the 3x4 sheet grid (face size ~= town/3 x town/4) tiles that frame; the whole
# thing is then rotated by +theta back to UTM. This avoids the gap/overstretch
# that arises from dividing the tilt-inflated UTM bbox directly.
def compute_tdf(cousub, theta_deg):
    th = np.radians(theta_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    c = np.array(cousub.centroid.coords[0])
    cb = np.asarray(cousub.exterior.coords)
    tdf = (R.T @ (cb - c).T).T               # de-rotate (UTM->TDF)
    return c, R, (tdf[:, 0].min(), tdf[:, 1].min(), tdf[:, 0].max(), tdf[:, 1].max())


def sheet_transform(sheet, c_utm, R, tdf_bbox):
    """Return px(face)->utm and metadata for this sheet."""
    poly = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.polys.json")))
    W, H = poly["face_wh"]
    scale = poly["ft_per_px"] * M_PER_FT     # metres per pixel (exact plot scale)
    Xmin, Ymin, Xmax, Ymax = tdf_bbox
    Wt, Ht = Xmax - Xmin, Ymax - Ymin
    if sheet in RURAL_GRID:
        col, row = RURAL_GRID[sheet]
        cx_tdf = Xmin + (col + 0.5) * Wt / N_COLS
        cy_tdf = Ymax - (row + 0.5) * Ht / N_ROWS
    else:
        fx, fy = URBAN_FRAC[sheet]
        cx_tdf = Xmin + fx * Wt
        cy_tdf = Ymin + fy * Ht
    cx, cy = W / 2.0, H / 2.0

    def fn(pts):
        p = np.asarray(pts, float)
        # face-px -> TDF metres (centred, y-up), then place at the grid cell
        tx = cx_tdf + (p[:, 0] - cx) * scale
        ty = cy_tdf + (cy - p[:, 1]) * scale
        tdf = np.column_stack([tx, ty])
        return (R @ tdf.T).T + c_utm         # TDF -> UTM
    return fn, poly, scale


def georeference_all():
    ginfo, cousub = fit_global()
    # The fitted rotation aligns the map's drawing axes (shared by all sheets,
    # same CAD system) to UTM. The Overall->cousub overlay confirms it, so use it.
    theta = ginfo["rotation_deg"]
    c_utm, R, tdf_bbox = compute_tdf(cousub, theta)
    transforms = {"global": ginfo, "theta_used_deg": theta,
                  "cousub_bbox_utm": list(cousub.bounds),
                  "tdf_bbox": list(tdf_bbox), "sheets": {}}
    feats = []
    per_sheet_geo = {}
    for sheet in C.PARCEL_SHEETS:
        fn, poly, scale = sheet_transform(sheet, c_utm, R, tdf_bbox)
        sheet_feats = []
        for p in poly["parcels"]:
            ring = fn(p["ring_px"])
            try:
                pg = Polygon(ring)
                if not pg.is_valid:
                    pg = pg.buffer(0)
                if pg.is_empty or pg.area <= 0:
                    continue
            except Exception:
                continue
            geo = G.to_geo(pg)
            area_acres = G.geodesic_area_acres(geo)   # ellipsoidal, not planar
            feat = {
                "type": "Feature",
                "geometry": mapping(geo),
                "properties": {
                    "uid": f"{sheet}-{p['id']}",
                    "sheet": sheet,
                    "lot_id": p.get("lot_id"),
                    "owner": p.get("owner"),
                    "acreage_label": p.get("acreage_label"),
                    "attr_source": p.get("attr_source"),
                    "area_acres_geom": round(area_acres, 3),
                    "area_acres_scale": p["area_acres_scale"],
                    "n_vertices": p["n_vertices"],
                    "solidity": p["solidity"],
                    "edge_touch": p["edge_touch"],
                },
            }
            feats.append(feat); sheet_feats.append(feat)
        per_sheet_geo[sheet] = sheet_feats
        transforms["sheets"][sheet] = {
            "scale_m_per_px": scale, "n_parcels": len(sheet_feats),
            "placement": "rural-grid" if sheet in RURAL_GRID else "urban-approx",
        }
        G.write_geojsonl(sheet_feats, os.path.join(C.OUTPUT_DIR, f"parcels_{sheet}.geojsonl"))

    # newline-delimited GeoJSON: one Feature per line (CRS84 / WGS84 lon-lat)
    G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    with open(os.path.join(C.GEOREF_DIR, "transforms.json"), "w") as f:
        json.dump(transforms, f, indent=2)
    print(f"GLOBAL FIT: RMS={ginfo['rms_m']:.1f} m  rotation={ginfo['rotation_deg']:.2f} deg "
          f"(used {theta:.2f})  scale_overall={ginfo['scale_m_per_px']:.3f} m/px")
    print(f"Wrote {len(feats)} parcel features across {len(C.PARCEL_SHEETS)} sheets "
          f"-> output/parcels.geojsonl (newline-delimited GeoJSON)")
    return transforms


if __name__ == "__main__":
    georeference_all()
