"""Precision helper CLI for direct Gemini plat-map digitization of Leeds, ME.

Subcommands:
  list_intersections <substr> [substr2]   List E911 road intersections (UTM19N)
  list_e911 <map_num|road_substr>         List Leeds E911 addresses (+ roll map/lot)
  crop <M> <x0> <y0> <x1> <y1> <tag>      Crop native 12200x10000 raw.png w/ fine grid
  fit_georef <M>                          Fit transform from direct/MXX/gcps.json
  snap_and_check <M> [--tiles]            Snap straight edges to ink, check roll & E911
"""
import json
import math
import os
import re
import sys
from collections import defaultdict

import cv2
import numpy as np
from pyproj import Geod, Transformer
from shapely.geometry import LineString, MultiPoint, Point, Polygon, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree

ROOT = "/mnt/big2/home/tjwebb/workspace/landstats/plat-map-digitizer"
REF_DIR = os.path.join(ROOT, "data/leeds/reference")
DIRECT_DIR = os.path.join(ROOT, "data/leeds/direct")
QA_DIR = os.path.join(ROOT, "qa/leeds/direct")
ROLL_PATH = os.path.join(ROOT, "data/leeds/tax_roll/roll_2027.json")

GEOD = Geod(ellps="GRS80")
TF_4326_UTM = Transformer.from_crs("EPSG:4326", "EPSG:26919", always_xy=True)
TF_UTM_4326 = Transformer.from_crs("EPSG:26919", "EPSG:4326", always_xy=True)

# 12200 px across 30.50 in = 400.0 px/in; 1 ft = 0.3048 m
def nominal_scale(m: int) -> float:
    return (200.0 * 0.3048 / 400.0) if m == 15 else (500.0 * 0.3048 / 400.0)


def norm_road(s: str) -> str:
    if not s:
        return ""
    s = s.upper().strip()
    s = re.sub(r"[^A-Z0-9 ]+", " ", s)
    repl = {
        "ROAD": "RD", "STREET": "ST", "AVENUE": "AVE", "DRIVE": "DR",
        "LANE": "LN", "COURT": "CT", "CIRCLE": "CIR", "HIGHWAY": "HWY",
        "ROUTE": "RT", "RTE": "RT", "TRAIL": "TRL", "PLACE": "PL",
        "TURNPIKE": "TPKE", "BOULEVARD": "BLVD", "WAY": "WAY",
    }
    toks = [repl.get(t, t) for t in s.split()]
    return " ".join(toks)


def norm_addr(s: str) -> str:
    if not s:
        return ""
    s = re.sub(r",.*$", "", s.upper())
    return norm_road(s)


def load_e911_addrs():
    fc = json.load(open(os.path.join(REF_DIR, "e911_addresses_leeds.geojson")))
    pts = []
    for f in fc["features"]:
        p = f["properties"]
        addr = p.get("FULL_ADDR") or p.get("ADDRESS") or f"{p.get('ADD_NUM','') or ''} {p.get('ST_NAME','') or ''} {p.get('ST_TYPE','') or ''}".strip()
        pts.append({
            "addr": addr,
            "addr_norm": norm_addr(addr),
            "utm_x": p["utm_x"],
            "utm_y": p["utm_y"],
            "props": p,
        })
    return pts


def load_e911_roads():
    fc = json.load(open(os.path.join(REF_DIR, "e911_roads_leeds.geojson")))
    segs = []
    for f in fc["features"]:
        g = f.get("geometry")
        if not g:
            continue
        sg = shape(g)
        coords_list = []
        if sg.geom_type == "LineString":
            coords_list = [list(sg.coords)]
        elif sg.geom_type == "MultiLineString":
            coords_list = [list(ls.coords) for ls in sg.geoms]
        p = f["properties"]
        name = p.get("FULLNAME") or p.get("RDNAME") or p.get("STREETNAME") or ""
        if not name:
            parts = [p.get("PREDIR"), p.get("RDNAME"), p.get("STREETTYPE"), p.get("SUFDIR")]
            name = " ".join(str(x) for x in parts if x)
        for cs in coords_list:
            ucs = [TF_4326_UTM.transform(x, y) for x, y in cs]
            segs.append((norm_road(name), name, LineString(ucs)))
    return segs


def cmd_list_intersections(args):
    a = norm_road(args[0]) if args else ""
    b = norm_road(args[1]) if len(args) > 1 else ""
    roads = load_e911_roads()
    by_name = defaultdict(list)
    for nn, raw, ls in roads:
        if nn:
            by_name[nn].append((raw, ls))
    if not b:
        names = sorted(k for k in by_name if a in k)
        print(f"Roads matching {a!r}: {names[:40]}")
        return
    ka = [k for k in by_name if a in k]
    kb = [k for k in by_name if b in k]
    seen = []
    for na in ka:
        ua = unary_union([ls for _, ls in by_name[na]])
        for nb in kb:
            if na == nb:
                continue
            ub = unary_union([ls for _, ls in by_name[nb]])
            inter = ua.intersection(ub)
            if inter.is_empty:
                continue
            geoms = list(inter.geoms) if hasattr(inter, "geoms") else [inter]
            for g in geoms:
                pt = g.centroid
                if not any(pt.distance(p) < 15 for _, _, p in seen):
                    seen.append((na, nb, pt))
    for na, nb, pt in seen:
        print(f"{na}  x  {nb}  ->  [{pt.x:.2f}, {pt.y:.2f}]")
    if not seen:
        print("No exact intersection found. Matching A:", ka, "Matching B:", kb)


def cmd_list_e911(args):
    q = args[0] if args else ""
    addrs = load_e911_addrs()
    roll = json.load(open(ROLL_PATH))["records"]
    by_addr = defaultdict(list)
    for r in roll:
        sa = norm_addr(r.get("situs_addr") or "")
        if sa:
            by_addr[sa].append(r)

    if q.isdigit():
        m = int(q)
        hits = []
        for a in addrs:
            recs = by_addr.get(a["addr_norm"], [])
            if any(str(r.get("map")) == str(m) for r in recs):
                for r in recs:
                    if str(r.get("map")) == str(m):
                        hits.append((r.get("base_parcelid") or "", a["addr"], a["utm_x"], a["utm_y"], r.get("owner")))
        hits.sort()
        print(f"Map {m}: {len(hits)} E911-matched roll addresses")
        for pid, ad, ux, uy, ow in hits:
            print(f"  {pid:12s} | [{ux:.2f}, {uy:.2f}] | {ad:30s} | {(ow or '')[:35]}")
    else:
        qn = norm_road(q)
        hits = [a for a in addrs if qn in a["addr_norm"]]
        print(f"Addresses matching {q!r}: {len(hits)}")
        for a in hits[:80]:
            recs = by_addr.get(a["addr_norm"], [])
            pids = ",".join(str(r.get("base_parcelid") or "") for r in recs)
            print(f"  {a['addr']:32s} | [{a['utm_x']:.2f}, {a['utm_y']:.2f}] | {pids}")


def cmd_crop(args):
    m = int(args[0])
    x0, y0, x1, y1 = map(int, args[1:5])
    tag = args[5]
    raw = cv2.imread(os.path.join(DIRECT_DIR, f"M{m:02d}/raw.png"), cv2.IMREAD_GRAYSCALE)
    H, W = raw.shape
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    crop = raw[y0:y1, x0:x1]
    out_w = min(2200, max(900, x1 - x0))
    scale = out_w / float(x1 - x0)
    out_h = max(1, int(round((y1 - y0) * scale)))
    small = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
    small = np.where(small < 245, np.clip(small.astype(np.float32) * 0.78, 0, 255).astype(np.uint8), 255)
    bgr = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    span = max(x1 - x0, y1 - y0)
    major = 100 if span <= 1200 else (200 if span <= 2500 else 500)
    minor = major // 4
    for gx in range((x0 // minor + 1) * minor, x1, minor):
        px = int(round((gx - x0) * scale))
        col = (180, 180, 245) if gx % major == 0 else (242, 226, 215)
        cv2.line(bgr, (px, 0), (px, out_h - 1), col, 1)
        if gx % major == 0:
            cv2.putText(bgr, str(gx), (max(2, px - 18), 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255,255,255), 3, cv2.LINE_AA)
            cv2.putText(bgr, str(gx), (max(2, px - 18), 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0,0,200), 1, cv2.LINE_AA)
    for gy in range((y0 // minor + 1) * minor, y1, minor):
        py = int(round((gy - y0) * scale))
        col = (180, 180, 245) if gy % major == 0 else (242, 226, 215)
        cv2.line(bgr, (0, py), (out_w - 1, py), col, 1)
        if gy % major == 0:
            cv2.putText(bgr, str(gy), (5, max(15, min(out_h - 5, py + 5))), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255,255,255), 3, cv2.LINE_AA)
            cv2.putText(bgr, str(gy), (5, max(15, min(out_h - 5, py + 5))), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0,0,200), 1, cv2.LINE_AA)
    os.makedirs(QA_DIR, exist_ok=True)
    out_path = os.path.join(QA_DIR, f"M{m:02d}_crop_{tag}.png")
    cv2.imwrite(out_path, bgr)
    print(f"Wrote {out_path} ({out_w}x{out_h}) covering x=[{x0},{x1}] y=[{y0},{y1}]")


def fit_similarity(src, dst):
    """Fit dst = s * R(theta) * src + t (Umeyama 2D similarity)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    sm, dm = src.mean(0), dst.mean(0)
    sc, dc = src - sm, dst - dm
    # Treat as complex: dst - dm = z * (src - sm)
    zs = sc[:, 0] + 1j * sc[:, 1]
    zd = dc[:, 0] + 1j * dc[:, 1]
    # Note: image y points DOWN, UTM y points NORTH! So fit reflection (y flipped) too.
    # Flip y in src first so both are right-handed:
    zsf = sc[:, 0] - 1j * sc[:, 1]
    z = np.vdot(zsf, zd) / np.vdot(zsf, zsf)
    s = abs(z)
    theta = math.atan2(z.imag, z.real)
    c, sn = math.cos(theta), math.sin(theta)
    M = np.array([[s * c, s * sn, 0.0],
                  [s * sn, -s * c, 0.0]])
    # Adjust translation for mean
    t = dm - (M[:, :2] @ sm)
    M[:, 2] = t
    return M, s, math.degrees(theta)


def fit_affine(src, dst):
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    A = np.hstack([src, np.ones((len(src), 1))])
    mx, *_ = np.linalg.lstsq(A, dst[:, 0], rcond=None)
    my, *_ = np.linalg.lstsq(A, dst[:, 1], rcond=None)
    return np.vstack([mx, my])


def apply_M(M, pts):
    p = np.asarray(pts, dtype=np.float64)
    return (p @ M[:, :2].T) + M[:, 2]


def invert_M(M):
    A = M[:, :2]
    b = M[:, 2]
    Ai = np.linalg.inv(A)
    return np.hstack([Ai, (-Ai @ b)[:, None]])


def resolve_gcps(m: int):
    gpath = os.path.join(DIRECT_DIR, f"M{m:02d}/gcps.json")
    raw = json.load(open(gpath))
    addrs = None
    out = []
    for g in raw:
        px = g["px"]
        if "utm" in g and g["utm"]:
            ux, uy = g["utm"]
            lbl = g.get("label", "")
        elif "e911_addr" in g:
            if addrs is None:
                addrs = {a["addr_norm"]: a for a in load_e911_addrs()}
            an = norm_addr(g["e911_addr"])
            if an not in addrs:
                print(f"WARNING: E911 address not found: {g['e911_addr']!r}")
                continue
            ux, uy = addrs[an]["utm_x"], addrs[an]["utm_y"]
            lbl = g.get("label", g["e911_addr"])
        else:
            continue
        out.append({"px": [float(px[0]), float(px[1])], "utm": [float(ux), float(uy)], "label": lbl})
    return out


def cmd_fit_georef(args):
    m = int(args[0])
    mode = "auto"
    if "--sim" in args:
        mode = "sim"
    elif "--affine" in args:
        mode = "affine"
    gcps = resolve_gcps(m)
    assert len(gcps) >= 3, f"Need >= 3 GCPs, got {len(gcps)}"
    src = np.array([g["px"] for g in gcps])
    dst = np.array([g["utm"] for g in gcps])

    M_sim, s_sim, th_sim = fit_similarity(src, dst)
    res_sim = np.linalg.norm(apply_M(M_sim, src) - dst, axis=1)
    nom = nominal_scale(m)

    M_aff = fit_affine(src, dst)
    res_aff = np.linalg.norm(apply_M(M_aff, src) - dst, axis=1)
    # Check affine scale anisotropy
    sx = math.hypot(M_aff[0, 0], M_aff[1, 0])
    sy = math.hypot(M_aff[0, 1], M_aff[1, 1])

    use_aff = False
    if mode == "affine":
        use_aff = True
    elif mode == "auto" and len(gcps) >= 5 and abs(sx / nom - 1) < 0.08 and abs(sy / nom - 1) < 0.08:
        if np.median(res_aff) < 0.65 * np.median(res_sim) and np.max(res_aff) < np.max(res_sim):
            use_aff = True

    M = M_aff if use_aff else M_sim
    res = res_aff if use_aff else res_sim
    print(f"M{m:02d} nominal scale: {nom:.5f} m/px")
    print(f"  Similarity: scale={s_sim:.5f} ({100*(s_sim/nom-1):+.2f}%), theta={th_sim:+.3f} deg, med={np.median(res_sim):.2f}m, max={np.max(res_sim):.2f}m")
    print(f"  Affine:     sx={sx:.5f} ({100*(sx/nom-1):+.2f}%), sy={sy:.5f} ({100*(sy/nom-1):+.2f}%), med={np.median(res_aff):.2f}m, max={np.max(res_aff):.2f}m")
    print(f"  USING: {'AFFINE' if use_aff else 'SIMILARITY'}")
    for g, r in zip(gcps, res):
        flag = "  <-- OUTLIER?" if r > max(18.0, 2.5 * np.median(res)) else ""
        print(f"    px={g['px']} -> {g['label'][:32]:32s} err={r:6.2f} m{flag}")

    tinfo = {
        "sheet": f"M{m:02d}",
        "map_num": m,
        "model": "affine" if use_aff else "similarity",
        "M": M.tolist(),
        "M_inv": invert_M(M).tolist(),
        "nominal_scale_m_px": nom,
        "scale_x": sx if use_aff else s_sim,
        "scale_y": sy if use_aff else s_sim,
        "theta_deg": th_sim,
        "n_gcps": len(gcps),
        "median_err_m": float(np.median(res)),
        "max_err_m": float(np.max(res)),
        "gcps": gcps,
    }
    tpath = os.path.join(DIRECT_DIR, f"M{m:02d}/transform.json")
    with open(tpath, "w") as fp:
        json.dump(tinfo, fp, indent=2)

    render_georef_qa(m, M, gcps)


def render_georef_qa(m: int, M, gcps):
    raw = cv2.imread(os.path.join(DIRECT_DIR, f"M{m:02d}/raw.png"), cv2.IMREAD_GRAYSCALE)
    H, W = raw.shape
    # Downsample to 2440x2000 for crisp overlay, keeping ink dark
    out_w = 2440
    sc = out_w / float(W)
    out_h = int(round(H * sc))
    small = cv2.resize(raw, (out_w, out_h), interpolation=cv2.INTER_AREA)
    small = np.where(small < 245, np.clip(small.astype(np.float32) * 0.72, 0, 255).astype(np.uint8), 255)
    bgr = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    # Soften black ink to medium gray-blue so colored reference overlays pop!
    bgr = np.where(bgr < 230, np.clip(bgr * 0.65 + 75, 0, 255).astype(np.uint8), 255)

    Minv = invert_M(M)
    def utm_to_disp(pts):
        p = apply_M(Minv, pts) * sc
        return np.round(p).astype(np.int32)

    # Water (light cyan-blue outline + light tint)
    wfc = json.load(open(os.path.join(REF_DIR, "leeds_water_utm19n.geojson")))
    wmask = np.zeros((out_h, out_w), dtype=np.uint8)
    for f in wfc["features"]:
        sg = shape(f["geometry"])
        polys = list(sg.geoms) if hasattr(sg, "geoms") else [sg]
        for pl in polys:
            ext = utm_to_disp(list(pl.exterior.coords))
            cv2.fillPoly(wmask, [ext], 1)
            cv2.polylines(bgr, [ext], True, (220, 140, 20), 2)
    bgr[wmask > 0] = (bgr[wmask > 0].astype(np.float32) * 0.78 + np.array([250, 220, 180]) * 0.22).astype(np.uint8)

    # Town boundary (bright green)
    bfc = json.load(open(os.path.join(REF_DIR, "leeds_utm19n.geojson")))
    for f in bfc["features"]:
        sg = shape(f["geometry"])
        polys = list(sg.geoms) if hasattr(sg, "geoms") else [sg]
        for pl in polys:
            ext = utm_to_disp(list(pl.exterior.coords))
            cv2.polylines(bgr, [ext], True, (0, 170, 0), 3)

    # TIGER railroad (purple)
    efc = json.load(open(os.path.join(REF_DIR, "leeds_edges_utm19n.geojson")))
    for f in efc["features"]:
        mtfcc = f["properties"].get("mtfcc", "")
        if mtfcc.startswith("R"):
            sg = shape(f["geometry"])
            lss = list(sg.geoms) if hasattr(sg, "geoms") else [sg]
            for ls in lss:
                cv2.polylines(bgr, [utm_to_disp(list(ls.coords))], False, (200, 0, 200), 3)

    # E911 roads (red)
    for _, _, ls in load_e911_roads():
        cv2.polylines(bgr, [utm_to_disp(list(ls.coords))], False, (20, 20, 230), 2)

    # E911 addresses (orange dots)
    for a in load_e911_addrs():
        px = utm_to_disp([[a["utm_x"], a["utm_y"]]])[0]
        if 0 <= px[0] < out_w and 0 <= px[1] < out_h:
            cv2.circle(bgr, (int(px[0]), int(px[1])), 4, (0, 130, 255), -1)

    # GCPs (bright cyan circles w/ white ring + label)
    for i, g in enumerate(gcps):
        p = (int(round(g["px"][0] * sc)), int(round(g["px"][1] * sc)))
        u = utm_to_disp([g["utm"]])[0]
        cv2.circle(bgr, p, 9, (255, 255, 0), 2)
        cv2.circle(bgr, (int(u[0]), int(u[1])), 5, (0, 0, 0), -1)
        cv2.line(bgr, p, (int(u[0]), int(u[1])), (255, 200, 0), 2)
        cv2.putText(bgr, f"G{i+1}", (p[0] + 10, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 100, 160), 2, cv2.LINE_AA)

    os.makedirs(QA_DIR, exist_ok=True)
    out = os.path.join(QA_DIR, f"M{m:02d}_georef.png")
    cv2.imwrite(out, bgr)
    print(f"Wrote {out}")


def build_thin_ink(raw):
    """Build ink score image that favors thin parcel lines over bold zoning lines."""
    ink = (raw < 128).astype(np.uint8)
    dt = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    # Thick zoning lines have dt >= 6.5 (width >= 13 px)
    thin = ((ink > 0) & (dt < 7.0)).astype(np.uint8)
    return ink, thin, dt


def fit_line_to_edge(p0, p1, thin, ink, half_win=26, max_angle_deg=5.0):
    """Snap straight segment p0->p1 to the strongest consistent ink line near it."""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    v = p1 - p0
    L = np.linalg.norm(v)
    if L < 25:
        return None
    t = v / L
    n = np.array([-t[1], t[0]])  # unit normal
    H, W = thin.shape
    nsamp = max(12, min(120, int(L / 18)))
    ts = np.linspace(0.08, 0.92, nsamp)
    hits = []
    for u in ts:
        c = p0 + u * v
        # Sample perpendicular offset [-half_win, +half_win]
        best_off = None
        best_val = 0
        for off in range(-half_win, half_win + 1):
            x = int(round(c[0] + off * n[0]))
            y = int(round(c[1] + off * n[1]))
            if 0 <= x < W and 0 <= y < H:
                if thin[y, x]:
                    # prefer closer offset on ties
                    score = 100 - abs(off) * 0.5
                    if score > best_val:
                        best_val = score
                        best_off = off
        if best_off is not None:
            hits.append((u * L, best_off))
    if len(hits) < max(5, int(0.35 * nsamp)):
        # Try fallback allowing thicker ink too (e.g. thick boundary lines)
        hits = []
        for u in ts:
            c = p0 + u * v
            offs = []
            for off in range(-half_win, half_win + 1):
                x = int(round(c[0] + off * n[0]))
                y = int(round(c[1] + off * n[1]))
                if 0 <= x < W and 0 <= y < H and ink[y, x]:
                    offs.append(off)
            if offs:
                # pick closest run center
                best_o = min(offs, key=lambda o: abs(o))
                hits.append((u * L, best_o))
    if len(hits) < max(5, int(0.35 * nsamp)):
        return None
    hs = np.array(hits, dtype=np.float64)
    # Robust RANSAC line fit in (s, offset) space
    best_inliers = None
    max_slope = math.tan(math.radians(max_angle_deg))
    rng = np.random.default_rng(0)
    n_iter = min(120, len(hs) * (len(hs) - 1) // 2)
    for _ in range(max(10, n_iter)):
        i, j = rng.choice(len(hs), 2, replace=False)
        ds = hs[j, 0] - hs[i, 0]
        if abs(ds) < L * 0.15:
            continue
        slope = (hs[j, 1] - hs[i, 1]) / ds
        if abs(slope) > max_slope:
            continue
        b = hs[i, 1] - slope * hs[i, 0]
        pred = slope * hs[:, 0] + b
        inl = np.abs(hs[:, 1] - pred) < 4.5
        if best_inliers is None or inl.sum() > best_inliers.sum():
            best_inliers = inl
    if best_inliers is None or best_inliers.sum() < max(5, int(0.35 * nsamp)):
        return None
    inl_pts = hs[best_inliers]
    A = np.vstack([inl_pts[:, 0], np.ones(len(inl_pts))]).T
    slope, b = np.linalg.lstsq(A, inl_pts[:, 1], rcond=None)[0]
    if abs(slope) > max_slope:
        return None
    # Convert back to line (point q0, unit dir td)
    q0 = p0 + b * n
    q1 = p0 + L * t + (slope * L + b) * n
    dq = q1 - q0
    td = dq / np.linalg.norm(dq)
    return (q0, td)


def intersect_lines(l1, l2):
    p1, d1 = l1
    p2, d2 = l2
    det = d1[0] * (-d2[1]) - d1[1] * (-d2[0])
    if abs(det) < 0.08:
        return None
    rhs = p2 - p1
    t = (rhs[0] * (-d2[1]) - rhs[1] * (-d2[0])) / det
    return p1 + t * d1


def cmd_snap_and_check(args):
    m = int(args[0])
    do_tiles = "--tiles" in args
    no_snap = "--nosnap" in args
    sdir = os.path.join(DIRECT_DIR, f"M{m:02d}")
    raw = cv2.imread(os.path.join(sdir, "raw.png"), cv2.IMREAD_GRAYSCALE)
    parcels = json.load(open(os.path.join(sdir, "parcels_raw.json")))
    tpath = os.path.join(sdir, "transform.json")
    M = np.array(json.load(open(tpath))["M"]) if os.path.exists(tpath) else None

    if not no_snap:
        ink, thin, _ = build_thin_ink(raw)
        snapped_count = 0
        total_edges = 0
        for p in parcels:
            verts = [np.array(v, dtype=np.float64) for v in p["vertices"]]
            curved = set(p.get("curved_edges") or [])
            nv = len(verts)
            if nv < 3:
                continue
            lines = [None] * nv
            for i in range(nv):
                if i in curved:
                    continue
                total_edges += 1
                ln = fit_line_to_edge(verts[i], verts[(i + 1) % nv], thin, ink)
                if ln is not None:
                    lines[i] = ln
                    snapped_count += 1
            new_verts = list(verts)
            for i in range(nv):
                lprev = lines[(i - 1) % nv]
                lnext = lines[i]
                if lprev is not None and lnext is not None:
                    ipt = intersect_lines(lprev, lnext)
                    if ipt is not None and np.linalg.norm(ipt - verts[i]) <= 36.0:
                        new_verts[i] = ipt
                elif lprev is not None:
                    # project vertex onto lprev
                    q0, td = lprev
                    cand = q0 + np.dot(verts[i] - q0, td) * td
                    if np.linalg.norm(cand - verts[i]) <= 28.0:
                        new_verts[i] = cand
                elif lnext is not None:
                    q0, td = lnext
                    cand = q0 + np.dot(verts[i] - q0, td) * td
                    if np.linalg.norm(cand - verts[i]) <= 28.0:
                        new_verts[i] = cand
            p["vertices_snapped"] = [[round(float(v[0]), 1), round(float(v[1]), 1)] for v in new_verts]
        print(f"Edge ink-snap: {snapped_count}/{total_edges} straight edges snapped")
    else:
        for p in parcels:
            p["vertices_snapped"] = [[round(float(v[0]), 1), round(float(v[1]), 1)] for v in p["vertices"]]

    # Shared-vertex node welding across neighboring parcels (<= 16 px)
    all_refs = []
    for pi, p in enumerate(parcels):
        for vi, v in enumerate(p["vertices_snapped"]):
            all_refs.append((pi, vi, np.array(v, dtype=np.float64)))
    if all_refs:
        pts = np.array([r[2] for r in all_refs])
        used = np.zeros(len(pts), dtype=bool)
        welds = 0
        for i in range(len(pts)):
            if used[i]:
                continue
            d = np.linalg.norm(pts - pts[i], axis=1)
            grp = np.where((~used) & (d <= 16.0))[0]
            if len(grp) > 1:
                mean_pt = pts[grp].mean(axis=0)
                for idx in grp:
                    pi, vi, _ = all_refs[idx]
                    parcels[pi]["vertices_snapped"][vi] = [round(float(mean_pt[0]), 1), round(float(mean_pt[1]), 1)]
                    used[idx] = True
                welds += len(grp) - 1
            else:
                used[i] = True
        print(f"Shared-vertex welds: {welds}")

    # Save snapped JSON
    out_json = os.path.join(sdir, "parcels_snapped.json")
    with open(out_json, "w") as fp:
        json.dump(parcels, fp, indent=2)

    # Check geometry validity, overlaps, roll reconciliation, E911 hits
    polys_px = []
    polys_utm = []
    invalid = 0
    for p in parcels:
        vs = p["vertices_snapped"]
        if len(vs) < 3:
            polys_px.append(None); polys_utm.append(None); invalid += 1; continue
        pg = Polygon(vs)
        if not pg.is_valid or pg.area < 1.0:
            invalid += 1
        polys_px.append(pg)
        if M is not None:
            uvs = apply_M(M, vs)
            polys_utm.append(Polygon(uvs))
        else:
            polys_utm.append(None)

    # Overlaps (only parcel kind)
    ov_pairs = []
    parcel_idxs = [i for i, p in enumerate(parcels) if p.get("kind", "parcel") in ("parcel", "exempt", "cemetery") and polys_px[i] is not None and polys_px[i].is_valid]
    if parcel_idxs:
        tree = STRtree([polys_px[i] for i in parcel_idxs])
        px_area_m2 = (nominal_scale(m) ** 2)
        for k, i in enumerate(parcel_idxs):
            for j_pos in tree.query(polys_px[i]):
                if j_pos <= k:
                    continue
                j = parcel_idxs[j_pos]
                a = polys_px[i].intersection(polys_px[j]).area * px_area_m2
                if a > 2.0:
                    ov_pairs.append((parcels[i].get("lot"), parcels[j].get("lot"), round(a, 1)))
    print(f"Polygons: {len(parcels)}  invalid: {invalid}  overlaps(>2m2): {len(ov_pairs)}")
    for l1, l2, a in sorted(ov_pairs, key=lambda x: -x[2])[:15]:
        print(f"  OVERLAP {l1} x {l2}: {a} m2")

    # Roll check
    if M is not None:
        roll = json.load(open(ROLL_PATH))["records"]
        mrecs = [r for r in roll if str(r.get("map")) == str(m)]
        # Group by canonical parcelid (base non-ON/SOLAR primary)
        by_pid = defaultdict(list)
        for r in mrecs:
            pid = str(r.get("base_parcelid") or "")
            by_pid[pid].append(r)
        # Also build lot-only key
        by_lot = defaultdict(list)
        for pid, rs in by_pid.items():
            # strip "<m>-"
            if pid.startswith(f"{m}-"):
                by_lot[pid[len(f"{m}-"):].upper()].extend(rs)
        addrs = load_e911_addrs()
        addr_map = {a["addr_norm"]: a for a in addrs}
        Minv = invert_M(M)

        matched_lots = set()
        unmatched_polys = []
        ratio_errs = []
        print(f"\n=== ROLL RECONCILIATION MAP {m} ({len(by_lot)} roll lots) ===")
        for i, p in enumerate(parcels):
            if p.get("kind", "parcel") not in ("parcel", "exempt", "cemetery"):
                continue
            lot = str(p.get("lot") or "").strip().upper()
            pg_u = polys_utm[i]
            calc_ac = pg_u.area / 4046.8564224 if pg_u is not None else 0.0
            if lot in by_lot:
                matched_lots.add(lot)
                rs = [r for r in by_lot[lot] if not r.get("is_on_account")] or by_lot[lot]
                tax_ac = sum(float(r.get("taxacres") or 0) for r in rs)
                if tax_ac > 0:
                    ratio = calc_ac / tax_ac
                    ratio_errs.append((ratio, lot, calc_ac, tax_ac))
                    if ratio < 0.65 or ratio > 1.50:
                        print(f"  RATIO? lot={lot:10s} calc={calc_ac:6.2f} tax={tax_ac:6.2f} ratio={ratio:.2f}  owner={(rs[0].get('owner') or '')[:30]}")
            elif lot and not lot.startswith("P/O"):
                unmatched_polys.append((lot, calc_ac))
        print(f"Matched roll lots: {len(matched_lots)} / {len(by_lot)} ({100*len(matched_lots)/max(1,len(by_lot)):.1f}%)")
        if ratio_errs:
            rs_only = [x[0] for x in ratio_errs]
            within25 = sum(0.75 <= x <= 1.25 for x in rs_only)
            print(f"Area ratio (n={len(rs_only)}): med={np.median(rs_only):.3f}  within+-25%={within25}/{len(rs_only)} ({100*within25/len(rs_only):.1f}%)")
        missing = sorted(set(by_lot.keys()) - matched_lots)
        print(f"Missing roll lots ({len(missing)}):")
        for lot in missing[:60]:
            rs = by_lot[lot]
            r0 = rs[0]
            sa = norm_addr(r0.get("situs_addr") or "")
            hint = ""
            if sa in addr_map:
                px = apply_M(Minv, [[addr_map[sa]["utm_x"], addr_map[sa]["utm_y"]]])[0]
                hint = f"  E911_px=({px[0]:.0f},{px[1]:.0f})"
            print(f"  {lot:12s} | ac={str(r0.get('taxacres') or '-'):6s} | ${(r0.get('total_value') or 0):>9,} | {(r0.get('owner') or '')[:26]:26s}{hint}")
        if unmatched_polys:
            print(f"Unmatched polygons ({len(unmatched_polys)}):", unmatched_polys[:40])

    # Render overlay directly on raw.png
    render_overlay(m, raw, parcels, do_tiles)


def render_overlay(m: int, raw, parcels, do_tiles: bool):
    H, W = raw.shape
    os.makedirs(QA_DIR, exist_ok=True)
    colors = [
        (80, 180, 80), (200, 130, 50), (180, 80, 180), (60, 160, 210),
        (100, 100, 220), (80, 200, 170), (210, 150, 90), (140, 100, 200),
    ]

    def draw_region(x0, y0, x1, y1, out_w, out_path):
        sc = out_w / float(x1 - x0)
        out_h = max(1, int(round((y1 - y0) * sc)))
        crop = cv2.resize(raw[y0:y1, x0:x1], (out_w, out_h), interpolation=cv2.INTER_AREA)
        crop = np.where(crop < 245, np.clip(crop.astype(np.float32) * 0.72, 0, 255).astype(np.uint8), 255)
        bgr = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        over = bgr.copy()
        for i, p in enumerate(parcels):
            vs = p["vertices_snapped"]
            if len(vs) < 3:
                continue
            pts = np.array([[(v[0] - x0) * sc, (v[1] - y0) * sc] for v in vs], dtype=np.int32)
            kind = p.get("kind", "parcel")
            col = (0, 200, 255) if kind == "exempt" else ((180, 180, 180) if kind != "parcel" else colors[i % len(colors)])
            cv2.fillPoly(over, [pts], col)
        bgr = cv2.addWeighted(over, 0.25, bgr, 0.75, 0)
        for i, p in enumerate(parcels):
            vs = p["vertices_snapped"]
            if len(vs) < 3:
                continue
            pts = np.array([[(v[0] - x0) * sc, (v[1] - y0) * sc] for v in vs], dtype=np.int32)
            cv2.polylines(bgr, [pts], True, (200, 0, 180), 2)
            # Label at centroid
            xs = [v[0] for v in vs]; ys = [v[1] for v in vs]
            cx, cy = (sum(xs) / len(xs) - x0) * sc, (sum(ys) / len(ys) - y0) * sc
            if 5 < cx < out_w - 5 and 5 < cy < out_h - 5:
                lbl = str(p.get("lot") or "?")
                cv2.putText(bgr, lbl, (int(cx) - 10, int(cy) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3, cv2.LINE_AA)
                cv2.putText(bgr, lbl, (int(cx) - 10, int(cy) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 100, 0), 1, cv2.LINE_AA)
        cv2.imwrite(out_path, bgr)

    draw_region(0, 0, W, H, 2440, os.path.join(QA_DIR, f"M{m:02d}_overlay.png"))
    print(f"Wrote qa/leeds/direct/M{m:02d}_overlay.png")
    if do_tiles:
        meta = json.load(open(os.path.join(DIRECT_DIR, f"M{m:02d}/meta.json")))
        for t in meta["tiles"]:
            tp = os.path.join(QA_DIR, f"M{m:02d}_ov_{t['r']}_{t['c']}.png")
            draw_region(t["x0"], t["y0"], t["x1"], t["y1"], 2000, tp)
        print(f"Wrote {len(meta['tiles'])} tile overlays for M{m:02d}")


def main():
    cmd = sys.argv[1]
    args = sys.argv[2:]
    if cmd == "list_intersections":
        cmd_list_intersections(args)
    elif cmd == "list_e911":
        cmd_list_e911(args)
    elif cmd == "crop":
        cmd_crop(args)
    elif cmd == "fit_georef":
        cmd_fit_georef(args)
    elif cmd == "snap_and_check":
        cmd_snap_and_check(args)
    else:
        raise SystemExit(f"Unknown cmd: {cmd}")


if __name__ == "__main__":
    main()
