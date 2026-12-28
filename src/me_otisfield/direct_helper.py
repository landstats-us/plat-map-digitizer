"""Precision helper CLI for direct Gemini plat-map digitization of Otisfield, ME."""
from __future__ import annotations

import json
import math
import os
import re
import sys
from collections import defaultdict

import cv2
import numpy as np
from pyproj import Transformer
from shapely.geometry import LineString, Polygon, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree

ROOT = "/mnt/big2/home/tjwebb/workspace/landstats/plat-map-digitizer"
REF_DIR = os.path.join(ROOT, "data/otisfield/reference")
DIRECT_DIR = os.path.join(ROOT, "data/otisfield/direct")
QA_DIR = os.path.join(ROOT, "qa/otisfield/direct")
ROLL_PATH = os.path.join(ROOT, "data/otisfield/work/tax_roll_2027.json")

TF_4326_UTM = Transformer.from_crs("EPSG:4326", "EPSG:26919", always_xy=True)


def nominal_scale(sheet: str) -> float:
    meta = json.load(open(os.path.join(DIRECT_DIR, sheet, "meta.json")))
    return (meta["scale_ft_in"] * 0.3048) / meta["dpi"]


def norm_road(s: str) -> str:
    if not s:
        return ""
    s = re.sub(r"[^A-Z0-9 ]+", " ", s.upper().strip())
    repl = {
        "ROAD": "RD", "STREET": "ST", "AVENUE": "AVE", "DRIVE": "DR",
        "LANE": "LN", "COURT": "CT", "CIRCLE": "CIR", "HIGHWAY": "HWY",
        "ROUTE": "RT", "RTE": "RT", "TRAIL": "TRL", "PLACE": "PL",
        "TURNPIKE": "TPKE", "BOULEVARD": "BLVD", "WAY": "WAY",
    }
    return " ".join(repl.get(t, t) for t in s.split())


def norm_addr(s: str) -> str:
    if not s:
        return ""
    return norm_road(re.sub(r",.*$", "", s.upper()))


def norm_lot(s: str | None) -> str:
    s = str(s or "").strip().upper()
    s = re.sub(r"\s+", "", s)
    return "".join(
        (tok.lstrip("0") or "0") if tok.isdigit() else re.sub(r"^0+(\d)", r"\1", tok)
        for tok in re.split(r"([-/.])", s)
    )


def load_e911_addrs():
    fc = json.load(open(os.path.join(REF_DIR, "e911_addresses_otisfield.geojson")))
    pts = []
    for f in fc["features"]:
        p = f["properties"]
        addr = p.get("ADDRESS") or f"{p.get('ADDNUMFULL','')} {p.get('RDNAME','')}".strip()
        pts.append({"addr": addr, "addr_norm": norm_addr(addr), "utm_x": p["utm_x"], "utm_y": p["utm_y"], "props": p})
    return pts


def load_e911_roads():
    fc = json.load(open(os.path.join(REF_DIR, "e911_roads_otisfield.geojson")))
    segs = []
    for f in fc["features"]:
        g = f.get("geometry")
        if not g:
            continue
        sg = shape(g)
        csets = [list(sg.coords)] if sg.geom_type == "LineString" else [list(ls.coords) for ls in getattr(sg, "geoms", [])]
        p = f["properties"]
        name = p.get("RDNAME") or p.get("MAP_LABEL") or p.get("ST_FULLNAME") or ""
        for cs in csets:
            segs.append((norm_road(name), name, LineString([TF_4326_UTM.transform(x, y) for x, y in cs])))
    return segs


def cmd_list_intersections(args):
    a = norm_road(args[0]) if args else ""
    b = norm_road(args[1]) if len(args) > 1 else ""
    by_name = defaultdict(list)
    for nn, raw, ls in load_e911_roads():
        if nn:
            by_name[nn].append((raw, ls))
    if not b:
        print(f"Roads matching {a!r}: {sorted(k for k in by_name if a in k)[:50]}")
        return
    ka = [k for k in by_name if a in k]
    kb = [k for k in by_name if b in k]
    seen = []
    for na in ka:
        ua = unary_union([ls for _, ls in by_name[na]])
        for nb in kb:
            if na == nb:
                continue
            inter = ua.intersection(unary_union([ls for _, ls in by_name[nb]]))
            if inter.is_empty:
                continue
            for g in (list(inter.geoms) if hasattr(inter, "geoms") else [inter]):
                pt = g.centroid
                if not any(pt.distance(p) < 15 for _, _, p in seen):
                    seen.append((na, nb, pt))
    for na, nb, pt in seen:
        print(f"{na}  x  {nb}  ->  [{pt.x:.2f}, {pt.y:.2f}]")
    if not seen:
        print("No exact intersection found. A:", ka, "B:", kb)


def cmd_list_e911(args):
    q = args[0].upper() if args else ""
    addrs = load_e911_addrs()
    roll = json.load(open(ROLL_PATH))
    by_addr = defaultdict(list)
    for r in roll:
        sa = norm_addr(r.get("situs_addr") or "")
        if sa:
            by_addr[sa].append(r)
    if re.match(r"^[RU]\d{2}A?$", q):
        hits = []
        for a in addrs:
            for r in by_addr.get(a["addr_norm"], []):
                if r.get("map") == q:
                    hits.append((r.get("parcelid") or "", a["addr"], a["utm_x"], a["utm_y"], r.get("owner") or ""))
        hits.sort()
        print(f"{q}: {len(hits)} E911-matched FY27 commitment addresses")
        for k, ad, ux, uy, ow in hits:
            print(f"  {k:12s} | [{ux:.2f}, {uy:.2f}] | {ad:30s} | {ow[:32]}")
    else:
        qn = norm_road(q)
        hits = [a for a in addrs if qn in a["addr_norm"]]
        print(f"Addresses matching {q!r}: {len(hits)}")
        for a in hits[:80]:
            keys = ",".join(str(r.get("parcelid") or "") for r in by_addr.get(a["addr_norm"], []))
            print(f"  {a['addr']:32s} | [{a['utm_x']:.2f}, {a['utm_y']:.2f}] | {keys}")


def cmd_crop(args):
    sheet = args[0].upper()
    x0, y0, x1, y1 = map(int, args[1:5])
    tag = args[5]
    raw = cv2.imread(os.path.join(DIRECT_DIR, sheet, "raw.png"), cv2.IMREAD_GRAYSCALE)
    H, W = raw.shape
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    out_w = min(2000, max(900, x1 - x0))
    sc = out_w / float(x1 - x0)
    out_h = max(1, int(round((y1 - y0) * sc)))
    small = cv2.resize(raw[y0:y1, x0:x1], (out_w, out_h), interpolation=cv2.INTER_AREA)
    small = np.where(small < 245, np.clip(small.astype(np.float32) * 0.72, 0, 255).astype(np.uint8), 255)
    bgr = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    span = max(x1 - x0, y1 - y0)
    major = 100 if span <= 1200 else (200 if span <= 2500 else 500)
    minor = major // 4
    for gx in range((x0 // minor + 1) * minor, x1, minor):
        px = int(round((gx - x0) * sc))
        cv2.line(bgr, (px, 0), (px, out_h - 1), (180, 180, 245) if gx % major == 0 else (242, 226, 215), 1)
        if gx % major == 0:
            cv2.putText(bgr, str(gx), (max(2, px - 18), 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(bgr, str(gx), (max(2, px - 18), 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 200), 1, cv2.LINE_AA)
    for gy in range((y0 // minor + 1) * minor, y1, minor):
        py = int(round((gy - y0) * sc))
        cv2.line(bgr, (0, py), (out_w - 1, py), (180, 180, 245) if gy % major == 0 else (242, 226, 215), 1)
        if gy % major == 0:
            cv2.putText(bgr, str(gy), (5, max(15, min(out_h - 5, py + 5))), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(bgr, str(gy), (5, max(15, min(out_h - 5, py + 5))), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 200), 1, cv2.LINE_AA)
    os.makedirs(QA_DIR, exist_ok=True)
    out = os.path.join(QA_DIR, f"{sheet}_crop_{tag}.png")
    cv2.imwrite(out, bgr)
    print(f"Wrote {out} ({out_w}x{out_h}) x=[{x0},{x1}] y=[{y0},{y1}]")


def fit_similarity(src, dst):
    src = np.asarray(src, dtype=np.float64); dst = np.asarray(dst, dtype=np.float64)
    sm, dm = src.mean(0), dst.mean(0)
    sc, dc = src - sm, dst - dm
    zsf = sc[:, 0] - 1j * sc[:, 1]
    zd = dc[:, 0] + 1j * dc[:, 1]
    z = np.vdot(zsf, zd) / np.vdot(zsf, zsf)
    s, th = abs(z), math.atan2(z.imag, z.real)
    c, sn = math.cos(th), math.sin(th)
    M = np.array([[s * c, s * sn, 0.0], [s * sn, -s * c, 0.0]])
    M[:, 2] = dm - (M[:, :2] @ sm)
    return M, s, math.degrees(th)


def fit_affine(src, dst):
    src = np.asarray(src, dtype=np.float64); dst = np.asarray(dst, dtype=np.float64)
    A = np.hstack([src, np.ones((len(src), 1))])
    return np.vstack([np.linalg.lstsq(A, dst[:, 0], rcond=None)[0], np.linalg.lstsq(A, dst[:, 1], rcond=None)[0]])


def apply_M(M, pts):
    return (np.asarray(pts, dtype=np.float64) @ M[:, :2].T) + M[:, 2]


def invert_M(M):
    Ai = np.linalg.inv(M[:, :2])
    return np.hstack([Ai, (-Ai @ M[:, 2])[:, None]])


def cmd_fit_georef(args):
    sheet = args[0].upper()
    mode = "sim" if "--sim" in args else ("affine" if "--affine" in args else "auto")
    raw_gcps = json.load(open(os.path.join(DIRECT_DIR, sheet, "gcps.json")))
    addrs = None
    gcps = []
    for g in raw_gcps:
        px = g["px"]
        if g.get("utm"):
            ux, uy = g["utm"]; lbl = g.get("label", "")
        elif g.get("e911_addr"):
            if addrs is None:
                addrs = {a["addr_norm"]: a for a in load_e911_addrs()}
            an = norm_addr(g["e911_addr"])
            if an not in addrs:
                print(f"WARNING: E911 addr not found: {g['e911_addr']!r}"); continue
            ux, uy = addrs[an]["utm_x"], addrs[an]["utm_y"]; lbl = g.get("label", g["e911_addr"])
        else:
            continue
        gcps.append({"px": [float(px[0]), float(px[1])], "utm": [float(ux), float(uy)], "label": lbl})
    assert len(gcps) >= 3, f"Need >=3 GCPs, got {len(gcps)}"
    src = np.array([g["px"] for g in gcps]); dst = np.array([g["utm"] for g in gcps])
    M_sim, s_sim, th_sim = fit_similarity(src, dst)
    res_sim = np.linalg.norm(apply_M(M_sim, src) - dst, axis=1)
    nom = nominal_scale(sheet)
    M_aff = fit_affine(src, dst)
    res_aff = np.linalg.norm(apply_M(M_aff, src) - dst, axis=1)
    sx, sy = math.hypot(M_aff[0, 0], M_aff[1, 0]), math.hypot(M_aff[0, 1], M_aff[1, 1])
    use_aff = (mode == "affine") or (
        mode == "auto" and len(gcps) >= 5 and abs(sx / nom - 1) < 0.08 and abs(sy / nom - 1) < 0.08
        and np.median(res_aff) < 0.65 * np.median(res_sim) and np.max(res_aff) < np.max(res_sim)
    )
    M, res = (M_aff, res_aff) if use_aff else (M_sim, res_sim)
    print(f"{sheet} nominal: {nom:.5f} m/px")
    print(f"  Similarity: scale={s_sim:.5f} ({100*(s_sim/nom-1):+.2f}%), theta={th_sim:+.3f} deg, med={np.median(res_sim):.2f}m, max={np.max(res_sim):.2f}m")
    print(f"  Affine:     sx={sx:.5f} ({100*(sx/nom-1):+.2f}%), sy={sy:.5f} ({100*(sy/nom-1):+.2f}%), med={np.median(res_aff):.2f}m, max={np.max(res_aff):.2f}m")
    print(f"  USING: {'AFFINE' if use_aff else 'SIMILARITY'}")
    for g, r in zip(gcps, res):
        flag = "  <-- OUTLIER?" if r > max(18.0, 2.5 * np.median(res)) else ""
        print(f"    px={g['px']} -> {g['label'][:32]:32s} err={r:6.2f} m{flag}")
    with open(os.path.join(DIRECT_DIR, sheet, "transform.json"), "w") as fp:
        json.dump({
            "sheet": sheet, "model": "affine" if use_aff else "similarity",
            "M": M.tolist(), "M_inv": invert_M(M).tolist(),
            "nominal_scale_m_px": nom, "theta_deg": th_sim,
            "n_gcps": len(gcps), "median_err_m": float(np.median(res)), "max_err_m": float(np.max(res)), "gcps": gcps,
        }, fp, indent=2)
    render_georef_qa(sheet, M, gcps)


def render_georef_qa(sheet, M, gcps):
    raw = cv2.imread(os.path.join(DIRECT_DIR, sheet, "raw.png"), cv2.IMREAD_GRAYSCALE)
    H, W = raw.shape
    out_w = 2250; sc = out_w / float(W); out_h = int(round(H * sc))
    small = cv2.resize(raw, (out_w, out_h), interpolation=cv2.INTER_AREA)
    small = np.where(small < 245, np.clip(small.astype(np.float32) * 0.72, 0, 255).astype(np.uint8), 255)
    bgr = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    bgr = np.where(bgr < 230, np.clip(bgr * 0.65 + 75, 0, 255).astype(np.uint8), 255)
    Minv = invert_M(M)
    to_disp = lambda pts: np.round(apply_M(Minv, pts) * sc).astype(np.int32)

    wfc = json.load(open(os.path.join(REF_DIR, "otisfield_water_utm19n.geojson")))
    wmask = np.zeros((out_h, out_w), dtype=np.uint8)
    for f in wfc["features"]:
        sg = shape(f["geometry"])
        for pl in (list(sg.geoms) if hasattr(sg, "geoms") else [sg]):
            ext = to_disp(list(pl.exterior.coords))
            cv2.fillPoly(wmask, [ext], 1); cv2.polylines(bgr, [ext], True, (220, 140, 20), 2)
    bgr[wmask > 0] = (bgr[wmask > 0].astype(np.float32) * 0.78 + np.array([250, 220, 180]) * 0.22).astype(np.uint8)

    bfc = json.load(open(os.path.join(REF_DIR, "otisfield_utm19n.geojson")))
    for f in bfc["features"]:
        sg = shape(f["geometry"])
        for pl in (list(sg.geoms) if hasattr(sg, "geoms") else [sg]):
            cv2.polylines(bgr, [to_disp(list(pl.exterior.coords))], True, (0, 170, 0), 3)

    for _, _, ls in load_e911_roads():
        cv2.polylines(bgr, [to_disp(list(ls.coords))], False, (20, 20, 230), 2)
    for a in load_e911_addrs():
        px = to_disp([[a["utm_x"], a["utm_y"]]])[0]
        if 0 <= px[0] < out_w and 0 <= px[1] < out_h:
            cv2.circle(bgr, (int(px[0]), int(px[1])), 4, (0, 130, 255), -1)
    for i, g in enumerate(gcps):
        p = (int(round(g["px"][0] * sc)), int(round(g["px"][1] * sc)))
        u = to_disp([g["utm"]])[0]
        cv2.circle(bgr, p, 9, (255, 255, 0), 2); cv2.circle(bgr, (int(u[0]), int(u[1])), 5, (0, 0, 0), -1)
        cv2.line(bgr, p, (int(u[0]), int(u[1])), (255, 200, 0), 2)
        cv2.putText(bgr, f"G{i+1}", (p[0] + 10, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 100, 160), 2, cv2.LINE_AA)
    os.makedirs(QA_DIR, exist_ok=True)
    out = os.path.join(QA_DIR, f"{sheet}_georef.png")
    cv2.imwrite(out, bgr)
    print(f"Wrote {out}")


def fit_line_to_edge(p0, p1, thin, ink, half_win=22, max_angle_deg=5.0):
    p0 = np.asarray(p0, dtype=np.float64); p1 = np.asarray(p1, dtype=np.float64)
    v = p1 - p0; L = np.linalg.norm(v)
    if L < 22:
        return None
    t = v / L; n = np.array([-t[1], t[0]]); H, W = thin.shape
    nsamp = max(12, min(110, int(L / 16)))
    ts = np.linspace(0.08, 0.92, nsamp)
    for src_m in (thin, ink):
        hits = []
        for u in ts:
            c = p0 + u * v
            offs = [off for off in range(-half_win, half_win + 1)
                    if 0 <= int(round(c[0] + off * n[0])) < W and 0 <= int(round(c[1] + off * n[1])) < H
                    and src_m[int(round(c[1] + off * n[1])), int(round(c[0] + off * n[0]))]]
            if offs:
                hits.append((u * L, min(offs, key=lambda o: abs(o))))
        if len(hits) >= max(5, int(0.35 * nsamp)):
            break
    if len(hits) < max(5, int(0.35 * nsamp)):
        return None
    hs = np.array(hits, dtype=np.float64)
    max_slope = math.tan(math.radians(max_angle_deg))
    rng = np.random.default_rng(0)
    best = None
    for _ in range(min(120, max(10, len(hs) * (len(hs) - 1) // 2))):
        i, j = rng.choice(len(hs), 2, replace=False)
        ds = hs[j, 0] - hs[i, 0]
        if abs(ds) < L * 0.15:
            continue
        sl = (hs[j, 1] - hs[i, 1]) / ds
        if abs(sl) > max_slope:
            continue
        b = hs[i, 1] - sl * hs[i, 0]
        inl = np.abs(hs[:, 1] - (sl * hs[:, 0] + b)) < 4.0
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < max(5, int(0.35 * nsamp)):
        return None
    inp = hs[best]
    sl, b = np.linalg.lstsq(np.vstack([inp[:, 0], np.ones(len(inp))]).T, inp[:, 1], rcond=None)[0]
    if abs(sl) > max_slope:
        return None
    q0 = p0 + b * n; q1 = p0 + L * t + (sl * L + b) * n
    dq = q1 - q0
    return (q0, dq / np.linalg.norm(dq))


def intersect_lines(l1, l2):
    p1, d1 = l1; p2, d2 = l2
    det = d1[0] * (-d2[1]) - d1[1] * (-d2[0])
    if abs(det) < 0.08:
        return None
    rhs = p2 - p1
    return p1 + ((rhs[0] * (-d2[1]) - rhs[1] * (-d2[0])) / det) * d1


def cmd_snap_and_check(args):
    sheet = args[0].upper()
    do_tiles = "--tiles" in args
    no_snap = "--nosnap" in args
    sdir = os.path.join(DIRECT_DIR, sheet)
    raw = cv2.imread(os.path.join(sdir, "raw.png"), cv2.IMREAD_GRAYSCALE)
    parcels = json.load(open(os.path.join(sdir, "parcels_raw.json")))
    tpath = os.path.join(sdir, "transform.json")
    M = np.array(json.load(open(tpath))["M"]) if os.path.exists(tpath) else None

    if not no_snap:
        ink = (raw < 128).astype(np.uint8)
        dt = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
        thin = ((ink > 0) & (dt < 6.0)).astype(np.uint8)
        sn = 0; tot = 0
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
                tot += 1
                ln = fit_line_to_edge(verts[i], verts[(i + 1) % nv], thin, ink)
                if ln is not None:
                    lines[i] = ln; sn += 1
            nvs = list(verts)
            for i in range(nv):
                lp, ln = lines[(i - 1) % nv], lines[i]
                if lp is not None and ln is not None:
                    ipt = intersect_lines(lp, ln)
                    if ipt is not None and np.linalg.norm(ipt - verts[i]) <= 32.0:
                        nvs[i] = ipt
                elif lp is not None:
                    cand = lp[0] + np.dot(verts[i] - lp[0], lp[1]) * lp[1]
                    if np.linalg.norm(cand - verts[i]) <= 24.0:
                        nvs[i] = cand
                elif ln is not None:
                    cand = ln[0] + np.dot(verts[i] - ln[0], ln[1]) * ln[1]
                    if np.linalg.norm(cand - verts[i]) <= 24.0:
                        nvs[i] = cand
            p["vertices_snapped"] = [[round(float(v[0]), 1), round(float(v[1]), 1)] for v in nvs]
        print(f"Edge ink-snap: {sn}/{tot} straight edges snapped")
    else:
        for p in parcels:
            p["vertices_snapped"] = [[round(float(v[0]), 1), round(float(v[1]), 1)] for v in p["vertices"]]

    refs = [(pi, vi, np.array(v, dtype=np.float64)) for pi, p in enumerate(parcels) for vi, v in enumerate(p["vertices_snapped"])]
    if refs:
        pts = np.array([r[2] for r in refs]); used = np.zeros(len(pts), dtype=bool); welds = 0
        for i in range(len(pts)):
            if used[i]:
                continue
            grp = np.where((~used) & (np.linalg.norm(pts - pts[i], axis=1) <= 14.0))[0]
            if len(grp) > 1:
                mp = pts[grp].mean(axis=0)
                for idx in grp:
                    pi, vi, _ = refs[idx]
                    parcels[pi]["vertices_snapped"][vi] = [round(float(mp[0]), 1), round(float(mp[1]), 1)]
                    used[idx] = True
                welds += len(grp) - 1
            else:
                used[i] = True
        print(f"Shared-vertex welds: {welds}")

    with open(os.path.join(sdir, "parcels_snapped.json"), "w") as fp:
        json.dump(parcels, fp, indent=2)

    polys_px = []; polys_utm = []; invalid = 0
    for p in parcels:
        vs = p["vertices_snapped"]
        if len(vs) < 3:
            polys_px.append(None); polys_utm.append(None); invalid += 1; continue
        pg = Polygon(vs)
        if not pg.is_valid or pg.area < 1.0:
            invalid += 1
        polys_px.append(pg)
        polys_utm.append(Polygon(apply_M(M, vs)) if M is not None else None)

    pidxs = [i for i, p in enumerate(parcels) if p.get("kind", "parcel") in ("parcel", "exempt", "cemetery") and polys_px[i] is not None and polys_px[i].is_valid]
    ovs = []
    if pidxs:
        tree = STRtree([polys_px[i] for i in pidxs])
        pa = nominal_scale(sheet) ** 2
        for k, i in enumerate(pidxs):
            for jp in tree.query(polys_px[i]):
                if jp <= k:
                    continue
                j = pidxs[jp]
                a = polys_px[i].intersection(polys_px[j]).area * pa
                if a > 2.0:
                    ovs.append((parcels[i].get("lot"), parcels[j].get("lot"), round(a, 1)))
    print(f"Polygons: {len(parcels)}  invalid: {invalid}  overlaps(>2m2): {len(ovs)}")
    for l1, l2, a in sorted(ovs, key=lambda x: -x[2])[:15]:
        print(f"  OVERLAP {l1} x {l2}: {a} m2")

    if M is not None:
        roll = [r for r in json.load(open(ROLL_PATH)) if r.get("map") == sheet]
        by_nl = defaultdict(list)
        for r in roll:
            by_nl[norm_lot(r.get("lot"))].append(r)

        addr_map = {a["addr_norm"]: a for a in load_e911_addrs()}
        Minv = invert_M(M)
        matched = set(); unmatched_p = []; ratios = []
        print(f"\n=== ROLL RECONCILIATION {sheet} ({len(by_nl)} lots) ===")
        for i, p in enumerate(parcels):
            if p.get("kind", "parcel") not in ("parcel", "exempt", "cemetery"):
                continue
            nl = norm_lot(p.get("lot"))
            ac = polys_utm[i].area / 4046.8564224 if polys_utm[i] is not None else 0.0
            if nl in by_nl:
                matched.add(nl)
                rs = by_nl[nl]
                tac = sum(float(r.get("taxacres") or 0) for r in rs)
                if tac > 0:
                    rat = ac / tac; ratios.append(rat)
                    if rat < 0.65 or rat > 1.50:
                        print(f"  RATIO? lot={p.get('lot'):10s} calc={ac:6.2f} tax={tac:6.2f} ratio={rat:.2f} owner={(rs[0].get('owner') or '')[:28]}")
            elif nl and not nl.startswith("P/O"):
                unmatched_p.append((p.get("lot"), round(ac, 2)))
        print(f"Matched roll lots: {len(matched)} / {len(by_nl)} ({100*len(matched)/max(1,len(by_nl)):.1f}%)")
        if ratios:
            w25 = sum(0.75 <= x <= 1.25 for x in ratios)
            print(f"Area ratio (n={len(ratios)}): med={np.median(ratios):.3f}  within+-25%={w25}/{len(ratios)} ({100*w25/len(ratios):.1f}%)")
        missing = sorted(set(by_nl.keys()) - matched)
        print(f"Missing roll lots ({len(missing)}):")
        for nl in missing[:50]:
            r0 = by_nl[nl][0]
            sa = norm_addr(r0.get("situs_addr") or "")
            hint = ""
            if sa in addr_map:
                px = apply_M(Minv, [[addr_map[sa]["utm_x"], addr_map[sa]["utm_y"]]])[0]
                hint = f"  E911_px=({px[0]:.0f},{px[1]:.0f})"
            print(f"  {r0.get('lot'):12s} | ac={str(r0.get('taxacres') or '-'):6s} | ${(r0.get('total_value') or 0):>9,} | {(r0.get('owner') or '')[:26]:26s}{hint}")
        if unmatched_p:
            print(f"Unmatched polygons ({len(unmatched_p)}):", unmatched_p[:35])

    render_overlay(sheet, raw, parcels, do_tiles)


def render_overlay(sheet, raw, parcels, do_tiles):
    H, W = raw.shape; os.makedirs(QA_DIR, exist_ok=True)
    cols = [(80, 180, 80), (200, 130, 50), (180, 80, 180), (60, 160, 210), (100, 100, 220), (80, 200, 170), (210, 150, 90), (140, 100, 200)]

    def draw_reg(x0, y0, x1, y1, out_w, out_path):
        sc = out_w / float(x1 - x0); out_h = max(1, int(round((y1 - y0) * sc)))
        crop = cv2.resize(raw[y0:y1, x0:x1], (out_w, out_h), interpolation=cv2.INTER_AREA)
        crop = np.where(crop < 245, np.clip(crop.astype(np.float32) * 0.72, 0, 255).astype(np.uint8), 255)
        bgr = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR); over = bgr.copy()
        for i, p in enumerate(parcels):
            vs = p["vertices_snapped"]
            if len(vs) < 3:
                continue
            pts = np.array([[(v[0] - x0) * sc, (v[1] - y0) * sc] for v in vs], dtype=np.int32)
            k = p.get("kind", "parcel")
            cv2.fillPoly(over, [pts], (0, 200, 255) if k == "exempt" else ((180, 180, 180) if k != "parcel" else cols[i % len(cols)]))
        bgr = cv2.addWeighted(over, 0.25, bgr, 0.75, 0)
        for i, p in enumerate(parcels):
            vs = p["vertices_snapped"]
            if len(vs) < 3:
                continue
            pts = np.array([[(v[0] - x0) * sc, (v[1] - y0) * sc] for v in vs], dtype=np.int32)
            cv2.polylines(bgr, [pts], True, (200, 0, 180), 2)
            cx = (sum(v[0] for v in vs) / len(vs) - x0) * sc; cy = (sum(v[1] for v in vs) / len(vs) - y0) * sc
            if 5 < cx < out_w - 5 and 5 < cy < out_h - 5:
                lbl = str(p.get("lot") or "?")
                cv2.putText(bgr, lbl, (int(cx) - 10, int(cy) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3, cv2.LINE_AA)
                cv2.putText(bgr, lbl, (int(cx) - 10, int(cy) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 100, 0), 1, cv2.LINE_AA)
        cv2.imwrite(out_path, bgr)

    draw_reg(0, 0, W, H, 2250, os.path.join(QA_DIR, f"{sheet}_overlay.png"))
    print(f"Wrote qa/otisfield/direct/{sheet}_overlay.png")
    if do_tiles:
        meta = json.load(open(os.path.join(DIRECT_DIR, sheet, "meta.json")))
        for t in meta["tiles"]:
            draw_reg(t["x0"], t["y0"], t["x1"], t["y1"], 2000, os.path.join(QA_DIR, f"{sheet}_ov_{t['r']}_{t['c']}.png"))
        print(f"Wrote {len(meta['tiles'])} tile overlays for {sheet}")


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    {"list_intersections": cmd_list_intersections, "list_e911": cmd_list_e911, "crop": cmd_crop, "fit_georef": cmd_fit_georef, "snap_and_check": cmd_snap_and_check}[cmd](args)


if __name__ == "__main__":
    main()
