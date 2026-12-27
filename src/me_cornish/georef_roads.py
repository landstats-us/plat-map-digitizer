"""Stage 4 (upgraded): georeference all 15 Cornish tax-map sheets (R01..R08, U01..U07)
directly against real-world Overture roads + TIGER hydrography (UTM 19N).

Why this beats the old assemble.py:
  - The old script matched against the coarse Overall sheet with theta in [-4, +4] deg,
    even though the actual sheets are rotated from -35 deg to +35 deg (verified from
    every sheet's north arrow!).
  - It dumped all 7 urban sheets (U01..U07) onto one single village center point.
  - Here, each sheet is anchored to the exact UTM centroid of its unique named roads
    (from combine.overturemaps_road clipped to Cornish + 150 m), then chamfer-matched
    over a wide rotation range (-50..+50 deg) and fine translation/rotation/scale
    against BOTH Overture roads and TIGER rivers/streams (Ossipee, Saco, Little River,
    Pease Brook, Haley Pond).

Output:
  data/cornish/georef/placement.json
  qa/cornish/georef/roads_fit_all.png
  qa/cornish/georef/roads_fit_urban.png
"""
from __future__ import annotations
import json, os, time
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import shape
from shapely.ops import unary_union
import config as C
import geo_utils as G

ROADS_PATH = os.path.join(C.REF_DIR, "overture_roads_utm19n.geojson")
HYDRO_PATH = os.path.join(C.REF_DIR, "tiger_hydro_utm19n.geojson")

# Unique road names present on each sheet (clipped to Cornish + 150 m).
SHEET_ANCHOR_ROADS = {
    "R01": ["Towles Hill Road", "Pendexter Road", "Pavilion Road", "Raven Road", "Fieldstone Ridge Drive", "Morrill Road"],
    "R02": ["Wadsworth Road", "Industrial Way", "Waterfront Drive", "Circle Drive", "Northwood Drive", "Level Acres Lane"],
    "R03": ["Pound Hill Road", "Pease Lane", "Merrifield Road", "Farm Lane", "Pease Hill Road"],
    "R04": ["Roland Day Road", "Long Pond Road", "Cote Lane", "Cassandra Ridge Drive", "Old Town Farm Road"],
    "R05": ["Sheehan Lane", "Hollyhock Farm Lane", "Berryvale Road", "Hessian Hill Road"],
    "R06": ["Apple Mountain Road", "Mountain Road", "Lowd Road", "Pease Hill Road"],
    "R07": ["Appaloosa Drive", "Haley Woods Road", "Kimball Hill Road", "Scott Lane"],
    "R08": ["Brackett Road", "Oliver Lane", "Moffitt Road", "Evergreen Drive", "Brown Brook Drive", "Jornat Drive", "Warren Drive"],
    "U01": ["Simard Drive", "Pumpkinville Road", "Clark Road"],
    "U02": ["Colcord Street", "Trafton Street", "King Street", "Back Street"],
    "U03": ["Fiddle Lane", "Thompson Street", "McCubrey Way", "Burnell Way", "Intervale Drive"],
    "U04": ["Grange Hall Road"],
    "U05": ["Oak Drive"],
    "U06": ["Rocky Hill Drive", "Ridgewood Road"],
    "U07": ["Saco Woods Drive"],
}

# Explicit exact UTM priors for sheets whose unique roads / intersections pin them tightly.
EXACT_PRIORS = {
    "R07": (355550.0, 4844550.0),
    "U01": (353680.0, 4851750.0),
    "U02": (354400.0, 4851730.0),
    "U03": (354960.0, 4851680.0),
    "U04": (355560.0, 4851750.0),
    "U05": (356220.0, 4851750.0),
    "U06": (356050.0, 4851240.0),
}

# Approximate initial rotation bounds (deg CCW in UTM y-up) — centered on each sheet's north arrow.
SHEET_THETA_RANGE = {
    "R01": (-15, 15), "R02": (-35, 5), "R03": (-25, 15), "R04": (-20, 20),
    "R05": (-20, 20), "R06": (-25, 15), "R07": (-10, 10), "R08": (-5, 35),
    "U01": (-2, 22), "U02": (5, 28), "U03": (18, 45), "U04": (-28, -2),
    "U05": (0, 26), "U06": (-52, -25), "U07": (-55, -25),
}


def load_ref_geoms():
    cou = G.load_cousub_utm()
    clip_buf = cou.buffer(300)
    rf = json.load(open(ROADS_PATH))["features"]
    hf = json.load(open(HYDRO_PATH))["features"]
    roads = []
    roads_by_name = {}
    for f in rf:
        g = shape(f["geometry"])
        if g.intersects(clip_buf):
            gc = g.intersection(cou.buffer(600))
            if not gc.is_empty:
                roads.append(gc)
                nm = f["properties"].get("name")
                if nm:
                    roads_by_name.setdefault(nm, []).append(g.intersection(cou.buffer(150)))
    hydro = []
    for f in hf:
        g = shape(f["geometry"])
        if g.intersects(clip_buf):
            gc = g.intersection(cou.buffer(600))
            if not gc.is_empty:
                hydro.append(gc)
    return cou, roads, roads_by_name, hydro


def _rasterize_lines(geoms, gx0, gy0, gw, gh, res, dilate_px=1):
    M = np.zeros((gh, gw), np.uint8)
    for g in geoms:
        parts = [g] if g.geom_type == "LineString" else (list(g.geoms) if hasattr(g, "geoms") else [])
        for ln in parts:
            if ln.geom_type != "LineString":
                continue
            coords = np.asarray(ln.coords, float)
            ix = ((coords[:, 0] - gx0) / res).astype(np.int32)
            iy = (gh - 1 - (coords[:, 1] - gy0) / res).astype(np.int32)
            pts = np.column_stack([ix, iy]).reshape(-1, 1, 2)
            cv2.polylines(M, [pts], False, 1, 1)
    if dilate_px > 0:
        M = cv2.dilate(M, np.ones((dilate_px, dilate_px), np.uint8))
    return M


def build_dt_grid(cou, roads, hydro, res, pad=1200, max_dist_m=250.0):
    b = cou.bounds
    gx0, gy0 = b[0] - pad, b[1] - pad
    gx1, gy1 = b[2] + pad, b[3] + pad
    gw = int(np.ceil((gx1 - gx0) / res))
    gh = int(np.ceil((gy1 - gy0) / res))
    M_road = _rasterize_lines(roads, gx0, gy0, gw, gh, res, dilate_px=1)
    M_hydro = _rasterize_lines(hydro, gx0, gy0, gw, gh, res, dilate_px=1)
    M_all = np.clip(M_road + M_hydro, 0, 1).astype(np.uint8)
    DT_all = np.clip(cv2.distanceTransform(1 - M_all, cv2.DIST_L2, 5) * res, 0, max_dist_m).astype(np.float32)
    DT_road = np.clip(cv2.distanceTransform(1 - M_road, cv2.DIST_L2, 5) * res, 0, max_dist_m).astype(np.float32)
    # Blend: strong reward for hitting either road or river, slightly extra for roads
    DT = 0.65 * DT_all + 0.35 * DT_road
    return {"M_road": M_road, "M_hydro": M_hydro, "DT": DT, "DT_road": DT_road,
            "gx0": gx0, "gy0": gy0, "GW": gw, "GH": gh, "res": res}


def extract_sheet_lines(sheet, anchor_m, n_pts=1400):
    """Extract road/river linework points in sheet meters (y-up), centered at anchor_m.
    Reads the already-rendered 400 dpi PNG in data/cornish/raster/ and downsamples fast.
    """
    meta = json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))
    gray = cv2.imread(os.path.join(C.RASTER_DIR, f"{sheet}.png"), cv2.IMREAD_GRAYSCALE)
    x0, y0, x1, y1 = meta["frame_px"]
    pad = max(3, int(meta["dpi"] / 100))
    face = gray[y0 + pad:y1 - pad, x0 + pad:x1 - pad]
    Hf, Wf = face.shape
    ft_per_px = meta["scale_ft_per_in"] / ((meta["ppi_x"] + meta["ppi_y"]) / 2.0)

    is_urban = sheet.startswith("U")
    # Downsample to ~10 m/px (rural) or ~2.5 m/px (urban)
    target_w = 1400
    sc = min(1.0, target_w / Wf)
    small = cv2.resize(face, (int(Wf * sc), int(Hf * sc)), interpolation=cv2.INTER_AREA)
    thr = 195 if meta.get("flattened") else 220
    # After AREA downsample, thin lines become mid-gray! Pick dark strokes
    ink = (small < thr).astype(np.uint8)
    # Keep long connected structures (roads, rivers, long lot lines)
    ncc, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    keep = np.zeros_like(ink)
    min_dim = 45 if is_urban else 35
    min_area = 120 if is_urban else 100
    for i in range(1, ncc):
        w, h, a = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT], st[i, cv2.CC_STAT_AREA]
        if max(w, h) >= min_dim and a >= min_area:
            keep[lab == i] = 1
    # Boost double-line road/river pixels by also detecting thick/dense corridors
    dens = cv2.boxFilter(ink.astype(np.float32), -1, (7, 7))
    corridor = ((dens > 0.16) & (keep > 0)).astype(np.uint8)
    # Combine: prefer corridor (double-line roads & rivers), fall back to keep if sparse
    if corridor.sum() >= 600:
        pts_mask = corridor
    else:
        pts_mask = keep
    ys, xs = np.where(pts_mask > 0)
    # Convert back to full-res face coords -> meters y-up -> subtract anchor_m
    fx = xs.astype(np.float32) / sc
    fy = ys.astype(np.float32) / sc
    pm = np.column_stack([fx, Hf - fy]) * (ft_per_px * C.M_PER_FT) - np.asarray(anchor_m, np.float32)
    if len(pm) > n_pts:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(pm), n_pts, replace=False)
        pm = pm[idx]
    return pm


def chamfer_cost(pm, cx, cy, theta_rad, scale, grid, keep_frac=0.55):
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    # Note: matches clip.py / georeference.py convention: q = pm @ [[c, s], [-s, c]]
    # (CCW rotation by +theta in (x east, y north) coordinates)
    qx = (pm[:, 0] * c - pm[:, 1] * s) * scale + cx
    qy = (pm[:, 0] * s + pm[:, 1] * c) * scale + cy
    ix = ((qx - grid["gx0"]) / grid["res"]).astype(np.int32)
    iy = (grid["GH"] - 1 - (qy - grid["gy0"]) / grid["res"]).astype(np.int32)
    m = (ix >= 0) & (ix < grid["GW"]) & (iy >= 0) & (iy < grid["GH"])
    nm = int(m.sum())
    if nm < len(pm) * 0.45:
        return 1e9
    d = grid["DT"][iy[m], ix[m]]
    k = max(1, int(nm * keep_frac))
    # np.partition is O(n) instead of sort O(n log n)
    part = np.partition(d, k)[:k]
    oob_pen = (len(pm) - nm) / len(pm) * 150.0
    return float(part.mean()) + oob_pen


def chamfer_cost_vec_xy(pm_rot, cxs, cys, grid, keep_frac=0.55):
    """Evaluate a grid of (cx, cy) offsets for a fixed rotated point cloud."""
    best = (1e9, cxs[0], cys[0])
    dt = grid["DT"]
    gx0, gy0, res = grid["gx0"], grid["gy0"], grid["res"]
    GW, GH = grid["GW"], grid["GH"]
    n = len(pm_rot)
    min_ok = int(n * 0.45)
    # Precompute relative pixel offsets
    rx = pm_rot[:, 0] / res
    ry = -pm_rot[:, 1] / res
    for cx in cxs:
        bx = (cx - gx0) / res
        ix = (rx + bx).astype(np.int32)
        mx = (ix >= 0) & (ix < GW)
        if int(mx.sum()) < min_ok:
            continue
        ix_m = ix[mx]
        ry_m = ry[mx]
        for cy in cys:
            by = GH - 1 - (cy - gy0) / res
            iy = (ry_m + by).astype(np.int32)
            my = (iy >= 0) & (iy < GH)
            nm = int(my.sum())
            if nm < min_ok:
                continue
            d = dt[iy[my], ix_m[my]]
            k = max(1, int(nm * keep_frac))
            part = np.partition(d, k)[:k]
            cost = float(part.mean()) + (n - nm) / n * 150.0
            if cost < best[0]:
                best = (cost, float(cx), float(cy))
    return best


def fit_sheet(sheet, pm, prior_xy, grid, theta_range, is_urban):
    px0, py0 = prior_xy
    tlo, thi = theta_range
    # Stage 1: tight coarse search around exact road-intersection prior
    win1 = 320 if is_urban else 600
    step1 = 22 if is_urban else 60
    dth1 = 2.0
    pm_c = pm[::2] if len(pm) > 700 else pm
    cxs1 = np.arange(px0 - win1, px0 + win1 + 1, step1)
    cys1 = np.arange(py0 - win1, py0 + win1 + 1, step1)
    best = (1e9, px0, py0, 0.0, 1.0)
    for th_deg in np.arange(tlo, thi + 0.1, dth1):
        th = np.radians(th_deg)
        c, s = np.cos(th), np.sin(th)
        pm_rot = np.column_stack([pm_c[:, 0] * c - pm_c[:, 1] * s, pm_c[:, 0] * s + pm_c[:, 1] * c])
        cost, bx, by = chamfer_cost_vec_xy(pm_rot, cxs1, cys1, grid, keep_frac=0.55)
        if cost < best[0]:
            best = (cost, bx, by, float(th_deg), 1.0)

    # Stage 2: medium refinement (full points)
    _, bx, by, bth, _ = best
    win2 = 120 if is_urban else 240
    step2 = 12 if is_urban else 30
    cxs2 = np.arange(bx - win2, bx + win2 + 1, step2)
    cys2 = np.arange(by - win2, by + win2 + 1, step2)
    best2 = (chamfer_cost(pm, bx, by, np.radians(bth), 1.0, grid), bx, by, bth, 1.0)
    for th_deg in np.arange(bth - 3.5, bth + 3.51, 1.0):
        th = np.radians(th_deg)
        c, s = np.cos(th), np.sin(th)
        pm_rot = np.column_stack([pm[:, 0] * c - pm[:, 1] * s, pm[:, 0] * s + pm[:, 1] * c])
        cost, cx, cy = chamfer_cost_vec_xy(pm_rot, cxs2, cys2, grid, keep_frac=0.60)
        if cost < best2[0]:
            best2 = (cost, cx, cy, float(th_deg), 1.0)

    # Stage 3: fine refinement (translation + theta + small scale check ±3% for flattened sheets)
    _, bx, by, bth, _ = best2
    scales = (0.97, 0.985, 1.0, 1.015, 1.03) if sheet in C.FLATTENED_SHEETS else (0.99, 1.0, 1.01)
    step3 = 3.0 if is_urban else 8.0
    win3 = 24.0 if is_urban else 60.0
    best3 = best2
    for sc in scales:
        for th_deg in np.arange(bth - 1.5, bth + 1.51, 0.5):
            th = np.radians(th_deg)
            c, s = np.cos(th), np.sin(th)
            pm_rot = np.column_stack([(pm[:, 0] * c - pm[:, 1] * s) * sc, (pm[:, 0] * s + pm[:, 1] * c) * sc])
            cxs3 = np.arange(bx - win3, bx + win3 + 0.1, step3)
            cys3 = np.arange(by - win3, by + win3 + 0.1, step3)
            cost, cx, cy = chamfer_cost_vec_xy(pm_rot, cxs3, cys3, grid, keep_frac=0.60)
            if cost < best3[0]:
                best3 = (cost, cx, cy, float(th_deg), float(sc))
    return best3


def prior_for_sheet(sheet, roads_by_name, cou):
    if sheet in EXACT_PRIORS:
        return EXACT_PRIORS[sheet]
    names = SHEET_ANCHOR_ROADS[sheet]
    gs = []
    for nm in names:
        gs.extend(roads_by_name.get(nm, []))
    if not gs:
        c = cou.centroid
        return (c.x, c.y)
    u = unary_union(gs)
    c = u.centroid
    return (float(c.x), float(c.y))


def main():
    import sys
    only = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    t0 = time.time()
    cou, roads, roads_by_name, hydro = load_ref_geoms()
    print(f"Loaded {len(roads)} Overture road segments, {len(hydro)} TIGER hydro segments")
    out_path = os.path.join(C.GEOREF_DIR, "placement.json")
    existing = json.load(open(out_path)) if (only and os.path.exists(out_path)) else None
    need_rural = (not only) or any(not s.startswith("U") for s in only)
    need_urban = (not only) or any(s.startswith("U") for s in only)
    grid_rural = build_dt_grid(cou, roads, hydro, res=8.0, pad=1800, max_dist_m=300.0) if need_rural else None
    grid_urban = build_dt_grid(cou, roads, hydro, res=2.5, pad=1200, max_dist_m=150.0) if need_urban else None
    print(f"Built needed DT grids in {time.time()-t0:.1f}s")

    placement = existing or {
        "frame": "UTM EPSG:26919",
        "method": "overture_roads + tiger_hydro chamfer match",
        "overall_fit": {"method": "overture_roads + tiger_hydro chamfer match"},
        "sheets": {},
    }
    qa_pts = {}

    for sheet in C.PARCEL_SHEETS:
        ts = time.time()
        is_urban = sheet.startswith("U")
        poly = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.polys.json")))
        anchor = G.parcel_anchor_m(poly)
        pm = extract_sheet_lines(sheet, anchor, n_pts=1400)
        if only and sheet not in only and sheet in placement["sheets"]:
            pinfo = placement["sheets"][sheet]
            qa_pts[sheet] = (pm, pinfo["center_utm"][0], pinfo["center_utm"][1], pinfo["theta_deg"], pinfo.get("scale_adj", 1.0))
            continue
        grid = grid_urban if is_urban else grid_rural
        prior = prior_for_sheet(sheet, roads_by_name, cou)
        trng = SHEET_THETA_RANGE[sheet]
        cost, cx, cy, th, sc = fit_sheet(sheet, pm, prior, grid, trng, is_urban)
        ftpx = poly["ft_per_px"]
        placement["sheets"][sheet] = {
            "center_utm": [round(cx, 1), round(cy, 1)],
            "theta_deg": round(th, 2),
            "scale_adj": round(sc, 4),
            "ft_per_px": ftpx,
            "anchor_m": [round(float(anchor[0]), 2), round(float(anchor[1]), 2)],
            "cost_m": round(cost, 2),
            "prior": [round(prior[0], 1), round(prior[1], 1)],
        }
        qa_pts[sheet] = (pm, cx, cy, th, sc)
        print(f"  {sheet}: cost={cost:5.1f}m  center=({cx:.0f},{cy:.0f})  theta={th:+6.2f}  sc={sc:.3f}  "
              f"dprior=({cx-prior[0]:+.0f},{cy-prior[1]:+.0f})  ({time.time()-ts:.1f}s)")

    with open(out_path, "w") as f:
        json.dump(placement, f, indent=1)
    print(f"Wrote {out_path} in {time.time()-t0:.1f}s")

    # Render QA overlays: full town + zoomed village
    os.makedirs(os.path.join(C.QA_DIR, "georef"), exist_ok=True)
    _plot_qa(cou, roads, hydro, qa_pts, os.path.join(C.QA_DIR, "georef", "roads_fit_all.png"), C.PARCEL_SHEETS)
    _plot_qa(cou, roads, hydro, qa_pts, os.path.join(C.QA_DIR, "georef", "roads_fit_urban.png"), C.URBAN_SHEETS, zoom_urban=True)


def _plot_qa(cou, roads, hydro, qa_pts, out_png, sheets, zoom_urban=False):
    fig, ax = plt.subplots(figsize=(12, 12) if not zoom_urban else (14, 9), dpi=140)
    # Cousub
    x, y = cou.exterior.xy
    ax.plot(x, y, color="#1b5e20", lw=1.8, zorder=1, label="TIGER cousub")
    # Roads + hydro
    for g in roads:
        parts = [g] if g.geom_type == "LineString" else getattr(g, "geoms", [])
        for ln in parts:
            if ln.geom_type == "LineString":
                xs, ys = ln.xy
                ax.plot(xs, ys, color="#222222", lw=0.7, alpha=0.75, zorder=2)
    for g in hydro:
        parts = [g] if g.geom_type == "LineString" else getattr(g, "geoms", [])
        for ln in parts:
            if ln.geom_type == "LineString":
                xs, ys = ln.xy
                ax.plot(xs, ys, color="#1565c0", lw=0.8, alpha=0.7, zorder=2)
    cmap = plt.get_cmap("tab20")
    for i, s in enumerate(sheets):
        pm, cx, cy, th, sc = qa_pts[s]
        c, sn = np.cos(np.radians(th)), np.sin(np.radians(th))
        qx = (pm[:, 0] * c - pm[:, 1] * sn) * sc + cx
        qy = (pm[:, 0] * sn + pm[:, 1] * c) * sc + cy
        ax.scatter(qx, qy, s=1.2, alpha=0.65, color=cmap(i % 20), label=f"{s} ({th:+.1f}°)", zorder=3)
    if zoom_urban:
        ax.set_xlim(353200, 357600)
        ax.set_ylim(4850300, 4852800)
    ax.set_aspect("equal")
    ax.legend(markerscale=5, fontsize=8, loc="lower right" if not zoom_urban else "lower left", ncol=2)
    ax.set_title("Cornish ME sheet road-line fit vs Overture roads (black) & TIGER hydro (blue)")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
