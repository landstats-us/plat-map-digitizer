"""Vectorize parcel polygons from Harmony, ME clean raster sheets.

Harmony's Paul Herrick / NKRPC maps are crisp black-ink-on-white 1-bit scans with zero stipple.
Strategy:
  1. 2x INTER_AREA downsample (rural ~1.34 m/px, village ~0.45 m/px).
  2. Build line wall mask:
     - Threshold ink (< 215).
     - Remove isolated tiny interior text specks that are NOT part of the line network AND
       not collinear dashes (so digits don't split narrow lots).
     - Bridge small gaps in dashed lot/match lines via directional+isotropic closing.
  3. Connected components of white regions (inverse of wall mask):
     - Drop exterior component(s) touching image border.
     - Drop tiny letter-counter holes / specks (< min_area_m2).
     - Measure TIGER road/stream/water overlap + compactness to flag roads/streams/ponds.
  4. Extract polygon rings in BOTH sheet-pixel coords (for OCR cropping!) and EPSG:26919 UTM.
  5. Save data/harmony/vector/map_<id>.json and qa/harmony/vec_overlays/map_<id>.png.
"""
from __future__ import annotations
import json
import math
import os
import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPolygon
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union
import config as C
from geo_utils import load_cousub_utm, to_utm


def _pix_to_utm_xy(pts: np.ndarray, tr: dict) -> np.ndarray:
    s = tr["scale_m_per_px"]
    th = math.radians(tr["theta_ccw_deg"])
    c, sn = math.cos(th), math.sin(th)
    X = tr["tx"] + s * (pts[:, 0] * c + pts[:, 1] * sn)
    Y = tr["ty"] + s * (pts[:, 0] * sn - pts[:, 1] * c)
    return np.column_stack([X, Y])


def _load_tiger_buffers():
    roads = []
    for ft in json.load(open(C.ROADS_GEO))["features"]:
        roads.append(to_utm(shape(ft["geometry"])).buffer(10.0))
    streams = []
    for ft in json.load(open(C.STREAMS_GEO))["features"]:
        streams.append(to_utm(shape(ft["geometry"])).buffer(8.0))
    water = []
    for ft in json.load(open(C.WATER_GEO))["features"]:
        water.append(to_utm(shape(ft["geometry"])))
    return (
        unary_union(roads) if roads else None,
        unary_union(streams) if streams else None,
        unary_union(water) if water else None,
    )


def _apply_seam_closures(walls: np.ndarray, sheet_id: str, ds: int, closures: dict) -> np.ndarray:
    for seg in closures.get(sheet_id, []):
        p0 = (int(round(seg["x0"] / ds)), int(round(seg["y0"] / ds)))
        p1 = (int(round(seg["x1"] / ds)), int(round(seg["y1"] / ds)))
        w = max(2, int(round(seg.get("width", 4) / ds)))
        cv2.line(walls, p0, p1, 255, thickness=w)
    return walls


def vectorize_sheet(sheet_id: str, meta: dict, tr: dict, tiger_bufs, closures: dict, out_ov_dir: str):
    road_u, stream_u, water_u = tiger_bufs
    role = meta["role"]
    gray = cv2.imread(meta["clean_path"], cv2.IMREAD_GRAYSCALE)
    ds = 2 if role != "village" else 2
    h0, w0 = gray.shape
    small = cv2.resize(gray, (w0 // ds, h0 // ds), interpolation=cv2.INTER_AREA)
    bw = (small < 215).astype(np.uint8) * 255

    # Remove tiny noise specks (< 12 px) and apply light close to heal hairline scan breaks
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    clean_bw = np.zeros_like(bw)
    # Keep: large connected lines (>= 120 px) OR thin elongated dash segments (aspect >= 2.2, max_dim >= 12)
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        bw_w = stats[i, cv2.CC_STAT_WIDTH]
        bw_h = stats[i, cv2.CC_STAT_HEIGHT]
        mx = max(bw_w, bw_h)
        mn = max(1, min(bw_w, bw_h))
        if area >= 120 or mx >= 35:
            clean_bw[labels == i] = 255
        elif mx >= 10 and (mx / mn >= 2.2 or area >= 25):
            # Preserve dashes (and compact sublot digits will only create tiny counter holes anyway)
            clean_bw[labels == i] = 255

    # Bridge small dash/line gaps without closing narrow roads!
    # Keep kernel small (3x3 close -> seals 2px breaks; 5x5 only for rural dashed match lines?)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5) if role == "rural" else (3, 3))
    walls = cv2.morphologyEx(clean_bw, cv2.MORPH_CLOSE, k_close)
    # Slightly dilate walls by 1px to catch diagonal 1px gaps
    walls = cv2.dilate(walls, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)), iterations=1)

    # Apply any manual seam closures (in full-res sheet pixel coords)
    walls = _apply_seam_closures(walls, sheet_id, ds, closures)

    # Dilate walls 1 more time only to find white interior regions? No — eroding white after extracting is cleaner,
    # and we dilate extracted polygon by ~0.7*ds px back to the centerline of the wall!
    white = (walls == 0).astype(np.uint8)
    num_w, lbl_w, st_w, _ = cv2.connectedComponentsWithStats(white, connectivity=4)

    # Identify exterior background components touching image border
    border_ids = set(np.unique(lbl_w[0, :])) | set(np.unique(lbl_w[-1, :])) | set(np.unique(lbl_w[:, 0])) | set(np.unique(lbl_w[:, -1]))
    border_ids.discard(0)

    px_area_m2 = (tr["scale_m_per_px"] * ds) ** 2
    min_area_m2 = 80.0 if role in ("village", "inset") else 250.0  # 0.02 ac village, 0.06 ac rural
    simp_m = 0.5 if role in ("village", "inset") else 1.2

    polys_out = []
    skipped = {"border": 0, "tiny": 0, "road_stream_water": 0, "slender": 0}
    poly_id = 0

    for i in range(1, num_w):
        if i in border_ids:
            skipped["border"] += 1
            continue
        area_px = int(st_w[i, cv2.CC_STAT_AREA])
        area_m2 = area_px * px_area_m2
        if area_m2 < min_area_m2:
            skipped["tiny"] += 1
            continue

        x, y, bw_w, bw_h = st_w[i, cv2.CC_STAT_LEFT], st_w[i, cv2.CC_STAT_TOP], st_w[i, cv2.CC_STAT_WIDTH], st_w[i, cv2.CC_STAT_HEIGHT]
        # Extract contour of this component (with 1px padding so edges stay closed)
        pad = 2
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(white.shape[1], x + bw_w + pad), min(white.shape[0], y + bw_h + pad)
        mask = (lbl_w[y0:y1, x0:x1] == i).astype(np.uint8) * 255
        # Grow by 1px back to ink centerline so adjacent parcels share tight boundaries
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)), iterations=1)
        cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        # Largest contour = exterior ring; direct children = holes
        ext_i = int(np.argmax([cv2.contourArea(c) for c in cnts]))
        ext = (cnts[ext_i][:, 0, :].astype(np.float64) + np.array([x0, y0])) * ds
        if len(ext) < 3:
            continue
        holes_px = []
        if hier is not None:
            for ci, hinfo in enumerate(hier[0]):
                if hinfo[3] == ext_i:
                    hc = cnts[ci][:, 0, :].astype(np.float64)
                    if len(hc) >= 3 and cv2.contourArea(cnts[ci]) * px_area_m2 >= 150.0:
                        holes_px.append((hc + np.array([x0, y0])) * ds)

        ext_utm = _pix_to_utm_xy(ext, tr)
        holes_utm = [_pix_to_utm_xy(hp, tr) for hp in holes_px]
        poly_u = Polygon(ext_utm, holes_utm)
        if not poly_u.is_valid:
            poly_u = poly_u.buffer(0)
        if poly_u.is_empty or poly_u.area < min_area_m2:
            skipped["tiny"] += 1
            continue
        # Keep Polygon (largest if MultiPolygon after buffer(0))
        if poly_u.geom_type == "MultiPolygon":
            poly_u = max(poly_u.geoms, key=lambda g: g.area)

        # Compactness / road-corridor filter
        perim = poly_u.length
        pp_ratio = (perim * perim) / max(poly_u.area, 1.0)
        # Check overlap with TIGER roads / streams / water
        rd_frac = poly_u.intersection(road_u).area / poly_u.area if road_u is not None else 0.0
        st_frac = poly_u.intersection(stream_u).area / poly_u.area if stream_u is not None else 0.0
        wt_frac = poly_u.intersection(water_u).area / poly_u.area if water_u is not None else 0.0

        # Flag obvious road ribbons / stream channels / lake polygons
        is_road = (rd_frac > 0.55 and pp_ratio > 60) or (rd_frac > 0.80 and poly_u.area < 40000)
        is_stream = (st_frac > 0.50 and pp_ratio > 70)
        is_water = (wt_frac > 0.65 and poly_u.area > 15000)
        if is_road or is_stream or is_water:
            skipped["road_stream_water"] += 1
            continue

        # Simplify gently in UTM for clean crisp shapes
        poly_simp = poly_u.simplify(simp_m, preserve_topology=True)
        if not poly_simp.is_valid or poly_simp.is_empty:
            poly_simp = poly_u
        if poly_simp.geom_type == "MultiPolygon":
            poly_simp = max(poly_simp.geoms, key=lambda g: g.area)

        poly_id += 1
        ac = poly_simp.area / 4046.8564224
        rp = poly_simp.representative_point()
        polys_out.append({
            "poly_id": poly_id,
            "sheet_id": sheet_id,
            "map": meta["map"],
            "area_m2": round(float(poly_simp.area), 1),
            "area_ac": round(float(ac), 3),
            "pp_ratio": round(float(pp_ratio), 1),
            "rd_frac": round(float(rd_frac), 3),
            "wt_frac": round(float(wt_frac), 3),
            "rep_utm": [round(rp.x, 2), round(rp.y, 2)],
            "px_ring": np.round(ext, 1).tolist(),
            "utm_ring": [[round(x, 2), round(y, 2)] for x, y in poly_simp.exterior.coords],
            "utm_holes": [[[round(x, 2), round(y, 2)] for x, y in r.coords] for r in poly_simp.interiors],
        })

    out_json = os.path.join(C.VEC_DIR, f"map_{sheet_id}.json")
    with open(out_json, "w") as f:
        json.dump({"sheet_id": sheet_id, "map": meta["map"], "count": len(polys_out), "skipped": skipped, "polygons": polys_out}, f)

    # Save visual overlay (in sheet pixel coords on top of faded sheet raster)
    fig, ax = plt.subplots(figsize=(12, 12), dpi=130)
    bg_ds = 4 if max(gray.shape) > 4000 else 2
    bg = cv2.resize(gray, (gray.shape[1] // bg_ds, gray.shape[0] // bg_ds), interpolation=cv2.INTER_AREA)
    ax.imshow(bg, cmap="gray", vmin=0, vmax=255, extent=[0, gray.shape[1], gray.shape[0], 0], alpha=0.55)
    cmap = plt.cm.tab20
    patches = []
    colors = []
    for p in polys_out:
        ring = np.asarray(p["px_ring"])
        patches.append(MplPolygon(ring, closed=True))
        colors.append(cmap(p["poly_id"] % 20))
        cx, cy = ring[:, 0].mean(), ring[:, 1].mean()
        # Use polygon area to pick font size
        if p["area_ac"] >= 0.4 or role in ("village", "inset"):
            ax.text(cx, cy, str(p["poly_id"]), fontsize=5.5 if len(polys_out) > 80 else 7,
                    color="#000080", ha="center", va="center", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.05", fc="white", alpha=0.65, ec="none"))
    if patches:
        ax.add_collection(PatchCollection(patches, facecolors=colors, edgecolors="#b30000", linewidth=0.5, alpha=0.35))
    ax.set_xlim(0, gray.shape[1])
    ax.set_ylim(gray.shape[0], 0)
    ax.set_title(f"map_{sheet_id}: {len(polys_out)} candidate polygons (skipped={skipped})")
    fig.tight_layout()
    fig.savefig(os.path.join(out_ov_dir, f"map_{sheet_id}.png"))
    plt.close(fig)
    print(f"VEC map_{sheet_id:8s}: {len(polys_out):3d} polys  total={sum(p['area_ac'] for p in polys_out):7.1f} ac  skipped={skipped}")


def main():
    C.ensure_dirs()
    out_ov = os.path.join(C.QA_DIR, "vec_overlays")
    os.makedirs(out_ov, exist_ok=True)
    manifest = json.load(open(C.MANIFEST_JSON))
    georef = json.load(open(C.GEOREF_JSON))
    closures_path = os.path.join(os.path.dirname(__file__), "seam_closures.json")
    closures = json.load(open(closures_path)) if os.path.exists(closures_path) else {}
    tiger_bufs = _load_tiger_buffers()
    targets = sys.argv[1:] if len(sys.argv) > 1 else [s["id"] for s in C.SHEET_DEFS]
    for sid in targets:
        if sid not in georef["sheets"]:
            print(f"Skip {sid}: not yet georeferenced")
            continue
        vectorize_sheet(sid, manifest["sheets"][sid], georef["sheets"][sid], tiger_bufs, closures, out_ov)


if __name__ == "__main__":
    main()
