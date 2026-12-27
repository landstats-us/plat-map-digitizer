"""Extract closed parcel faces from Brighton Plantation 1-bit tax map scans.

Uses:
1. Block-min downsampling (default 2x) so thin 1-2px lines never break.
2. Small-speckle removal (removes scan pepper while preserving letters & lines).
3. Sheet-specific gap bridges (in native 10800x7250 coordinates) to close dashed
   roads / borders / faint pen gaps where needed.
4. Distance-transform Voronoi expansion into ink pixels so adjacent faces meet
   along the exact centerline of drawn boundary lines.
5. Sub-pixel-accurate Shapely polygons transformed to EPSG:26919.
"""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from shapely.geometry import Polygon, MultiPolygon
from shapely.validation import make_valid
import config as C
import geo_utils as G


# Optional manual gap bridges in NATIVE pixel coords (x1, y1, x2, y2, thickness)
# Added after inspecting initial face extraction overlays.
GAP_BRIDGES: dict[str, list[tuple[int, int, int, int, int]]] = {
    "1_main": [],
    "1_inset5": [],
    "1_inset7": [
        # Seal dashed divider between 7 and 8 / 7-1-1, and close outer edges of 8
        (5140, 1020, 4560, 1740, 6),
        (4810, 1665, 5255, 1665, 6),
        (5255, 1020, 5255, 1665, 6),
    ],
    "1_inset13": [],
    "2": [
        # Seal dashed top border of lot 42 (207.7 ac)
        (8235, 355, 8980, 355, 8),
    ],
    "3": [
        # Seal dashed 4th of July Rd along west edge of 35-1 and 9
        (4175, 4680, 4120, 5670, 8),
        (4120, 5670, 4870, 5665, 8),
        (4080, 5670, 4040, 6995, 8),
        (4040, 6990, 4430, 6990, 8),
        # Seal lot 19 / 18 / 17 boundaries (m3_se)
        (7180, 6280, 8450, 6285, 6),
        (7060, 6530, 8380, 6525, 6),
    ],
    "4": [
        # Seal Back Rd dashed north edge of 21-2, 22-1, 24-5, and bottom doorway of 31
        (5860, 4635, 6405, 4680, 8),
        (7150, 4640, 7710, 4635, 8),
        (7690, 4628, 7830, 4628, 8),
        (8150, 4620, 8550, 4620, 8),
        # Seal west edge of 21-2 (connecting from Back Rd down to lot 21 NW corner)
        (5890, 4635, 5715, 5600, 8),
        (5715, 5600, 5705, 6480, 8),
        # Seal 22-1 east/south corner to 30
        (7710, 4635, 7820, 5150, 8),
    ],
    "4_village": [
        # Seal faint 4px nick on horizontal line between lot 2 and lot 6
        (1880, 1802, 2850, 1796, 6),
    ],
}

# Bounding boxes (x0, y0, x1, y1) in native pixel coords for each region/inset
ROIS: dict[str, tuple[str, tuple[int, int, int, int]]] = {
    "1_main": ("1", (1400, 2100, 5500, 6220)),
    "1_inset5": ("1", (6900, 1980, 8650, 3650)),
    "1_inset7": ("1", (3680, 950, 5260, 1800)),
    "1_inset13": ("1", (2460, 3080, 2930, 4050)),
    "2": ("2", (900, 200, 9350, 7100)),
    "3": ("3", (950, 150, 9050, 7100)),
    "4": ("4", (2150, 3100, 10600, 7050)),
    "4_village": ("4", (600, 550, 3900, 3500)),
}


def load_downsampled(img_path: str, roi: tuple[int, int, int, int], ds: int = 2) -> np.ndarray:
    """Load ROI with block-min pooling so thin dark lines are preserved."""
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    x0, y0, x1, y1 = roi
    crop = img[y0:y1, x0:x1]
    h, w = crop.shape
    h2 = (h // ds) * ds
    w2 = (w // ds) * ds
    crop = crop[:h2, :w2]
    if ds > 1:
        small = crop.reshape(h2 // ds, ds, w2 // ds, ds).min(axis=(1, 3))
    else:
        small = crop
    return small


def _apply_bridges(ink: np.ndarray, key: str, roi: tuple[int, int, int, int], ds: int):
    x0, y0, _, _ = roi
    for bx1, by1, bx2, by2, thick in GAP_BRIDGES.get(key, []):
        p1 = ((bx1 - x0) // ds, (by1 - y0) // ds)
        p2 = ((bx2 - x0) // ds, (by2 - y0) // ds)
        cv2.line(ink, p1, p2, 255, max(2, thick // ds))


def _remove_speckles(ink: np.ndarray, min_px: int = 20) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
    return (keep[lab].astype(np.uint8)) * 255


def _remove_dashed_lines_or_close(ink: np.ndarray, close_k: int = 5, dilate_k: int = 3) -> np.ndarray:
    # Close tiny scan breaks, then lightly thicken so diagonally adjacent pixels are 4-connected
    if close_k > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k)
    if dilate_k > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k))
        ink = cv2.dilate(ink, k)
    return ink


def extract_faces(
    key: str,
    M: np.ndarray,
    ds: int = 2,
    close_k: int = 5,
    dilate_k: int = 3,
    min_face_px: int = 250,
    min_speckle_px: int = 16,
    bridge_dashed: bool = False,
) -> tuple[list[dict], np.ndarray, tuple[int, int, int, int]]:
    sheet, roi = ROIS[key]
    x0, y0, x1, y1 = roi
    gray = load_downsampled(C.native_image_path(sheet), roi, ds=ds)
    ink = (gray < 128).astype(np.uint8) * 255
    ink = _remove_speckles(ink, min_px=min_speckle_px)

    # Optionally keep only long/boundary ink before closing? No, closing text inside parcels
    # can trap tiny white loops (inside '0', '6', '8', 'A', 'P'), which min_face_px filters out!
    # First seal dashed line gaps if requested (medium close along horizontal/vertical/diag)
    if bridge_dashed:
        # Remove isolated small text BEFORE heavy closing so letters don't fuse into blobs?
        # Even better: only run medium close on medium-large ink components (> 120 px)
        # Wait: dashed road segments are often 40-150 px each, so keep >= 35 px!
        pass

    _apply_bridges(ink, key, roi, ds)
    closed = _remove_dashed_lines_or_close(ink.copy(), close_k=close_k, dilate_k=dilate_k)

    # Interior white components (4-connected so diagonal lines don't leak!)
    white = (closed == 0).astype(np.uint8)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(white, connectivity=4)
    H, W = white.shape

    # Identify exterior background component(s): any component touching the ROI border
    border_labels = set()
    border_labels.update(np.unique(lab[0, :]))
    border_labels.update(np.unique(lab[-1, :]))
    border_labels.update(np.unique(lab[:, 0]))
    border_labels.update(np.unique(lab[:, -1]))
    border_labels.discard(0)

    # Keep interior faces >= min_face_px (drop exterior background & tiny letter loops)
    keep_ids = []
    for cid in range(1, n):
        if cid in border_labels:
            continue
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area >= min_face_px:
            keep_ids.append(cid)

    # Expand kept interior faces ONLY into nearby closed-ink pixels (Voronoi centerline!)
    # Mark background as a barrier label (-1) so faces don't leak outside the map!
    seed_mask = np.zeros_like(lab, dtype=np.int32)
    for new_id, cid in enumerate(keep_ids, 1):
        seed_mask[lab == cid] = new_id
    # Also mark exterior border pixels as barrier (-1) so expansion stops at outer boundary centerline
    for bl in border_labels:
        seed_mask[lab == bl] = -1

    # Distance transform from non-zero seed pixels gives exact nearest face/background centerline
    # Limit expansion to pixels within `max_exp` of a seed (prevents swallowing huge open areas)
    max_exp = close_k + dilate_k + 8
    dist, idx = distance_transform_edt(seed_mask == 0, return_indices=True)
    nearest = seed_mask[idx[0], idx[1]]
    assigned = seed_mask.copy()
    fill_mask = (seed_mask == 0) & (dist <= max_exp) & (nearest > 0)
    assigned[fill_mask] = nearest[fill_mask]

    # Wait: what about small text holes inside parcels (closed letters like '0','8','A','P')?
    # They were `lab == cid` with `area < min_face_px`! If their nearest non-zero neighbor is the
    # enclosing parcel, filling them in cleanly removes text holes inside parcels!
    # So run the EDT using ALL remaining 0 pixels (only keep exterior=-1 as barrier)!
    tiny_hole_mask = (seed_mask == 0) & (dist <= 60) & (nearest > 0)
    assigned[tiny_hole_mask] = nearest[tiny_hole_mask]

    # Convert each face label to a Shapely polygon in EPSG:26919
    def px_to_utm(u_ds: float, v_ds: float) -> tuple[float, float]:
        u = x0 + u_ds * ds
        v = y0 + v_ds * ds
        return (float(M[0, 0] * u + M[0, 1] * v + M[0, 2]),
                float(M[1, 0] * u + M[1, 1] * v + M[1, 2]))

    faces = []
    for new_id in range(1, len(keep_ids) + 1):
        mask = (assigned == new_id).astype(np.uint8)
        cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            continue
        hier = hier[0]
        polys = []
        for i, c in enumerate(cnts):
            if hier[i][3] != -1:
                continue  # hole; handled below
            if len(c) < 4:
                continue
            ext = [px_to_utm(pt[0][0], pt[0][1]) for pt in c]
            holes = []
            ch = hier[i][2]
            while ch != -1:
                if len(cnts[ch]) >= 4:
                    hole_pts = [px_to_utm(pt[0][0], pt[0][1]) for pt in cnts[ch]]
                    # Only keep substantial holes (e.g., nested parcel islands or ponds)
                    if Polygon(hole_pts).area > 200.0:
                        holes.append(hole_pts)
                ch = hier[ch][0]
            try:
                p = Polygon(ext, holes)
                if not p.is_valid:
                    p = make_valid(p)
                mp = G.clean_polygonal(p, min_part_m2=50.0)
                if mp is not None:
                    polys.append(mp)
            except Exception:
                continue
        if not polys:
            continue
        geom = polys[0] if len(polys) == 1 else G.clean_polygonal(MultiPolygon([q for mp in polys for q in mp.geoms]))
        if geom is None:
            continue
        # Light simplify to smooth pixel staircase (~1.2m on detail sheets, ~4m on Map 1)
        tol = 4.0 if key == "1_main" else (0.5 if key in ("4_village", "1_inset5", "1_inset13") else 1.5)
        geom = G.clean_polygonal(geom.simplify(tol, preserve_topology=True), min_part_m2=50.0)
        if geom is None:
            continue
        area_ac = G.area_acres(geom)
        # Representative interior point in local downsampled pixels for label drawing
        cid = keep_ids[new_id - 1]
        cx_ds, cy_ds = float(cents[cid][0]), float(cents[cid][1])
        faces.append({
            "face_id": new_id,
            "sheet_key": key,
            "source_page": int(sheet),
            "area_px_ds": int(stats[cid, cv2.CC_STAT_AREA]),
            "area_acres": round(area_ac, 2),
            "centroid_native_px": [round(x0 + cx_ds * ds, 1), round(y0 + cy_ds * ds, 1)],
            "bbox_native_px": [
                int(x0 + stats[cid, cv2.CC_STAT_LEFT] * ds),
                int(y0 + stats[cid, cv2.CC_STAT_TOP] * ds),
                int(x0 + (stats[cid, cv2.CC_STAT_LEFT] + stats[cid, cv2.CC_STAT_WIDTH]) * ds),
                int(y0 + (stats[cid, cv2.CC_STAT_TOP] + stats[cid, cv2.CC_STAT_HEIGHT]) * ds),
            ],
            "geom": geom,
        })

    return faces, assigned, roi


def render_faces_preview(key: str, faces: list[dict], assigned: np.ndarray, roi: tuple[int, int, int, int], ds: int, out_path: str, show_ds: int = 2):
    H, W = assigned.shape
    sheet, _ = ROIS[key]
    gray = load_downsampled(C.native_image_path(sheet), roi, ds=ds)
    rng = np.random.default_rng(42)
    max_id = max((f["face_id"] for f in faces), default=1)
    palette = np.zeros((max_id + 2, 3), dtype=np.uint8)
    palette[0] = (255, 255, 255)
    for i in range(1, max_id + 1):
        palette[i] = rng.integers(130, 245, size=3, dtype=np.uint8)
    vis_id = np.clip(assigned, 0, max_id)
    color = palette[vis_id]
    # Overlay dark original ink lines cleanly on top
    ink = gray < 128
    color[ink] = (30, 30, 30)
    if show_ds > 1:
        color = cv2.resize(color, (W // show_ds, H // show_ds), interpolation=cv2.INTER_AREA)
    x0, y0, _, _ = roi
    for f in faces:
        cx = int(round((f["centroid_native_px"][0] - x0) / (ds * show_ds)))
        cy = int(round((f["centroid_native_px"][1] - y0) / (ds * show_ds)))
        txt = f"{f['face_id']}({f['area_acres']:.1f})"
        font_scale = 0.35 if f["area_acres"] < 5 else 0.45
        cv2.putText(color, txt, (cx - 18, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)
        cv2.putText(color, txt, (cx - 18, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (180, 0, 0), 1)
    cv2.putText(color, f"{key}: {len(faces)} faces", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 200), 2)
    cv2.imwrite(out_path, color)


def run_sheet(key: str, transforms: dict, ds: int = 2, close_k: int = 5, dilate_k: int = 3, min_face_px: int = 250):
    M = np.array(transforms[key]["matrix"], dtype=np.float64)
    faces, assigned, roi = extract_faces(key, M, ds=ds, close_k=close_k, dilate_k=dilate_k, min_face_px=min_face_px)
    # Save GeoJSONL in EPSG:26919 (or 4326!) — save 4326 so standard tools can inspect
    out_gj = os.path.join(C.WORK_DIR, f"faces_{key}.geojsonl")
    feats = []
    for f in faces:
        props = {k: v for k, v in f.items() if k != "geom"}
        feats.append({
            "type": "Feature",
            "properties": props,
            "geometry": G.geom_to_geojson(G.to_geo(f["geom"])),
        })
    G.write_geojsonl(out_gj, feats)
    show_ds = 1 if key in ("1_inset5", "1_inset7", "1_inset13", "4_village") else 2
    out_png = os.path.join(C.QA_DIR, f"faces_{key}.png")
    render_faces_preview(key, faces, assigned, roi, ds=ds, out_path=out_png, show_ds=show_ds)
    total_ac = sum(f["area_acres"] for f in faces)
    print(f"Sheet {key:10s}: {len(faces):3d} faces, sum={total_ac:9.1f} ac -> {out_png}")
    return faces


def main():
    C.ensure_dirs()
    with open(os.path.join(C.WORK_DIR, "transforms.json")) as f:
        transforms = json.load(f)
    targets = sys.argv[1:] if len(sys.argv) > 1 else list(ROIS.keys())
    for key in targets:
        # Tighter parameters on insets (smaller features, denser text)
        if key == "1_main":
            run_sheet(key, transforms, ds=2, close_k=5, dilate_k=3, min_face_px=300)
        elif key in ("1_inset5", "1_inset7", "1_inset13", "4_village"):
            run_sheet(key, transforms, ds=1, close_k=7, dilate_k=3, min_face_px=1500)
        else:
            run_sheet(key, transforms, ds=2, close_k=5, dilate_k=3, min_face_px=120)


if __name__ == "__main__":
    main()
