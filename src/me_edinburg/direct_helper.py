"""Precision helper CLI for direct Gemini plat-map digitization of Edinburg, ME."""
from __future__ import annotations

import json, math, os, re, sys
from collections import defaultdict

import cv2
import numpy as np
from pyproj import Transformer
from shapely.geometry import LineString, Point, Polygon, shape
from shapely.ops import transform as shp_tf, unary_union
from shapely.strtree import STRtree

ROOT = "/mnt/big2/home/tjwebb/workspace/landstats/plat-map-digitizer"
REF_DIR = os.path.join(ROOT, "data/edinburg/reference")
DIRECT_DIR = os.path.join(ROOT, "data/edinburg/direct")
QA_DIR = os.path.join(ROOT, "qa/edinburg/direct")
ROLL_PATH = os.path.join(ROOT, "data/edinburg/work/tax_roll_2026.json")
LANDCARDS_PATH = os.path.join(ROOT, "data/edinburg/work/landcards_2026.json")
TF_4326_UTM = Transformer.from_crs("EPSG:4326", "EPSG:26919", always_xy=True)


def load_roll_list():
    return json.load(open(ROLL_PATH))["accounts"]


def nominal_scale(sheet: str) -> float:
    return float(json.load(open(os.path.join(DIRECT_DIR, str(sheet), "meta.json")))["nominal_m_px"])


def norm_road(s: str) -> str:
    if not s:
        return ""
    s = re.sub(r"[^A-Z0-9 ]+", " ", s.upper().strip())
    repl = {
        "ROAD": "RD", "STREET": "ST", "AVENUE": "AVE", "DRIVE": "DR", "LANE": "LN",
        "COURT": "CT", "CIRCLE": "CIR", "HIGHWAY": "HWY", "ROUTE": "RT", "RTE": "RT",
        "TRAIL": "TRL", "PLACE": "PL",
    }
    return " ".join(repl.get(t, t) for t in s.split())


def norm_addr(s: str) -> str:
    return norm_road(re.sub(r",.*$", "", (s or "").upper()))


def norm_lot(s: str | None) -> str:
    s = re.sub(r"\s+", "", str(s or "").strip().upper())
    out = "".join((t.lstrip("0") or "0") if t.isdigit() else re.sub(r"^0+(\d)", r"\1", t) for t in re.split(r"([-/.])", s))
    return re.sub(r"-0?([A-Z])$", r"\1", out)


def load_town_bdy():
    fc = json.load(open(os.path.join(REF_DIR, "edinburg_boundary.geojson")))
    return unary_union([shp_tf(TF_4326_UTM.transform, shape(f["geometry"])) for f in fc["features"]])


def load_e911_addrs():
    fc = json.load(open(os.path.join(REF_DIR, "e911_addresses_edinburg.geojson")))
    out = []
    for f in fc["features"]:
        p = f["properties"]
        if "utm_x" not in p:
            continue
        addr = p.get("ADDRESS") or f"{p.get('ADDNUMFULL', '')} {p.get('RDNAME', '')}".strip()
        out.append({"addr": addr, "addr_norm": norm_addr(addr), "utm_x": p["utm_x"], "utm_y": p["utm_y"]})
    return out


def load_e911_roads():
    fc = json.load(open(os.path.join(REF_DIR, "e911_roads_edinburg.geojson")))
    segs = []
    for f in fc["features"]:
        g = f.get("geometry")
        if not g:
            continue
        sg = shape(g)
        csets = [list(sg.coords)] if sg.geom_type == "LineString" else [list(ls.coords) for ls in getattr(sg, "geoms", [])]
        name = f["properties"].get("RDNAME") or f["properties"].get("MAP_LABEL") or ""
        for cs in csets:
            segs.append((norm_road(name), name, LineString([TF_4326_UTM.transform(x, y) for x, y in cs])))
    return segs


def load_tiger_edges():
    fc = json.load(open(os.path.join(REF_DIR, "edinburg_edges.geojson")))
    roads, hydro = [], []
    for f in fc["features"]:
        g = f.get("geometry")
        if not g:
            continue
        p = f["properties"]
        sg = shape(g)
        csets = [list(sg.coords)] if sg.geom_type == "LineString" else [list(ls.coords) for ls in getattr(sg, "geoms", [])]
        for cs in csets:
            ls = LineString([TF_4326_UTM.transform(x, y) for x, y in cs])
            if p.get("roadflg") == "Y":
                roads.append((p.get("fullname") or "", ls))
            if p.get("hydroflg") == "Y":
                hydro.append((p.get("fullname") or "", ls))
    return roads, hydro


def apply_M(M, pts):
    return (np.asarray(pts, float) @ M[:, :2].T) + M[:, 2]


def invert_M(M):
    Ainv = np.linalg.inv(M[:, :2])
    return np.hstack([Ainv, -(Ainv @ M[:, 2:3])])


def fit_similarity(src_px, dst_utm, lock_scale=None):
    src = np.asarray(src_px, float)
    dst = np.asarray(dst_utm, float)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    # y-flip reflection because image y increases downward while UTM northing increases upward
    sc_f = np.column_stack([sc[:, 0], -sc[:, 1]])
    H = sc_f.T @ dc
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    scale = float(lock_scale) if lock_scale is not None else float(S.sum() / max(1e-9, (sc_f ** 2).sum()))
    A = scale * (R @ np.array([[1.0, 0.0], [0.0, -1.0]]))
    t = mu_d - A @ mu_s
    return np.hstack([A, t[:, None]])


def fit_affine(src_px, dst_utm):
    src = np.asarray(src_px, float)
    dst = np.asarray(dst_utm, float)
    X = np.column_stack([src, np.ones(len(src))])
    coef, _, _, _ = np.linalg.lstsq(X, dst, rcond=None)
    return coef.T


def cmd_crop(args):
    sheet = str(args[0])
    x0, y0, x1, y1 = map(int, args[1:5])
    tag = args[5]
    raw = cv2.imread(os.path.join(DIRECT_DIR, sheet, "raw.png"), cv2.IMREAD_COLOR)
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    out_w = min(2200, max(1000, x1 - x0))
    sc = out_w / float(x1 - x0)
    out_h = max(1, int(round((y1 - y0) * sc)))
    bgr = cv2.resize(raw[y0:y1, x0:x1], (out_w, out_h), interpolation=cv2.INTER_AREA)
    span = max(x1 - x0, y1 - y0)
    major = 100 if span <= 800 else (250 if span <= 2000 else 500)
    minor = major // 5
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
    os.makedirs(os.path.join(QA_DIR, sheet), exist_ok=True)
    out_p = os.path.join(QA_DIR, sheet, f"crop_{tag}.png")
    cv2.imwrite(out_p, bgr)
    print(f"Wrote {out_p} ({out_w}x{out_h})")


def cmd_overlay(args):
    """Render existing georef transform + TIGER boundary + E911 roads/addresses on raw sheet."""
    sheet = str(args[0])
    tag = args[1] if len(args) > 1 else "ref"
    sdir = os.path.join(DIRECT_DIR, sheet)
    tp = os.path.join(sdir, "transform.json")
    if os.path.exists(tp):
        M = np.array(json.load(open(tp))["M"], float)
    else:
        M = np.array(json.load(open(os.path.join(sdir, "meta.json")))["existing_M_px_to_utm"], float)
    Minv = invert_M(M)
    raw = cv2.imread(os.path.join(sdir, "raw.png"), cv2.IMREAD_COLOR)
    H, W = raw.shape[:2]
    out_w = 2200
    sc = out_w / float(W)
    out_h = int(round(H * sc))
    bgr = cv2.resize(raw, (out_w, out_h), interpolation=cv2.INTER_AREA)

    def to_disp(coords):
        px = apply_M(Minv, coords)
        return np.round(px * sc).astype(np.int32)

    # TIGER boundary (green)
    bdy = load_town_bdy()
    for pl in ([bdy] if bdy.geom_type == "Polygon" else bdy.geoms):
        cv2.polylines(bgr, [to_disp(list(pl.exterior.coords))], True, (0, 160, 0), 3)
    # TIGER hydro (blue)
    _, hydro = load_tiger_edges()
    for _, ls in hydro:
        cv2.polylines(bgr, [to_disp(list(ls.coords))], False, (220, 120, 0), 1)
    # E911 roads (red)
    for _, _, ls in load_e911_roads():
        cv2.polylines(bgr, [to_disp(list(ls.coords))], False, (20, 20, 220), 2)
    # E911 addresses (magenta dots + label)
    for a in load_e911_addrs():
        pt = to_disp([[a["utm_x"], a["utm_y"]]])[0]
        if 0 <= pt[0] < out_w and 0 <= pt[1] < out_h:
            cv2.circle(bgr, (int(pt[0]), int(pt[1])), 5, (255, 0, 255), -1)
            cv2.circle(bgr, (int(pt[0]), int(pt[1])), 5, (255, 255, 255), 1)
    # Pixel grid
    for gx in range(0, W + 1, 1000):
        px = int(round(gx * sc))
        cv2.line(bgr, (px, 0), (px, out_h - 1), (180, 180, 240), 1)
        cv2.putText(bgr, str(gx), (max(2, px - 18), 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 180), 1, cv2.LINE_AA)
    for gy in range(0, H + 1, 1000):
        py = int(round(gy * sc))
        cv2.line(bgr, (0, py), (out_w - 1, py), (180, 180, 240), 1)
        cv2.putText(bgr, str(gy), (4, max(16, min(out_h - 6, py + 5))), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 180), 1, cv2.LINE_AA)

    os.makedirs(os.path.join(QA_DIR, sheet), exist_ok=True)
    out_p = os.path.join(QA_DIR, sheet, f"overlay_{tag}.png")
    cv2.imwrite(out_p, bgr)
    print(f"Wrote {out_p}")


def cmd_list_e911(args):
    addrs = load_e911_addrs()
    roll = load_roll_list()
    lc_by_acct = {}
    if os.path.exists(LANDCARDS_PATH):
        for c in json.load(open(LANDCARDS_PATH))["cards"]:
            if c.get("situs_addr"):
                lc_by_acct[c["account_num"]] = c["situs_addr"]
    by_addr = defaultdict(list)
    for r in roll:
        sa = norm_addr(r.get("situs_addr") or "")
        if sa:
            by_addr[sa].append(r)
    q = args[0] if args else ""
    print(f"Total E911 points: {len(addrs)}")
    for a in sorted(addrs, key=lambda x: x["addr_norm"]):
        hits = by_addr.get(a["addr_norm"], [])
        if q and q not in ",".join(str(r.get("map")) for r in hits) and norm_road(q) not in a["addr_norm"]:
            continue
        keys = ",".join(f"{r.get('map')}-{r.get('lot_full')}" for r in hits)
        print(f"  {a['addr']:28s} | [{a['utm_x']:.2f}, {a['utm_y']:.2f}] | {keys}")


def cmd_verify_polygons(args):
    """Draw snapped polygons for a sheet on top of raw.png + E911 + TIGER boundary."""
    sheet = str(args[0])
    tag = args[1] if len(args) > 1 else "poly"
    sdir = os.path.join(DIRECT_DIR, sheet)
    tp = os.path.join(sdir, "transform.json")
    pp = os.path.join(sdir, "parcels_raw.json")
    M = np.array(json.load(open(tp))["M"], float)
    Minv = invert_M(M)
    raw = cv2.imread(os.path.join(sdir, "raw.png"), cv2.IMREAD_COLOR)
    H, W = raw.shape[:2]
    if len(args) >= 6:
        x0, y0, x1, y1 = map(int, args[2:6])
    else:
        x0, y0, x1, y1 = 0, 0, W, H
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    out_w = 2200
    sc = out_w / float(x1 - x0)
    out_h = max(1, int(round((y1 - y0) * sc)))
    bgr = cv2.resize(raw[y0:y1, x0:x1], (out_w, out_h), interpolation=cv2.INTER_AREA)
    overlay = bgr.copy()

    def to_d(px_pts):
        arr = np.asarray(px_pts, float)
        return np.round((arr - np.array([x0, y0])) * sc).astype(np.int32)

    def utm_to_d(utm_pts):
        return to_d(apply_M(Minv, utm_pts))

    # TIGER boundary
    bdy = load_town_bdy()
    for pl in ([bdy] if bdy.geom_type == "Polygon" else bdy.geoms):
        cv2.polylines(bgr, [utm_to_d(list(pl.exterior.coords))], True, (0, 140, 0), 2)
    # E911 roads
    for _, _, ls in load_e911_roads():
        cv2.polylines(bgr, [utm_to_d(list(ls.coords))], False, (0, 0, 220), 1)
    # Polygons
    polys = json.load(open(pp))
    for i, p in enumerate(polys):
        vs = p.get("vertices") or []
        if len(vs) < 3:
            continue
        pts = to_d(vs)
        color = (80, 200, 80) if p.get("kind", "parcel") == "parcel" else (80, 190, 255)
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(bgr, [pts], True, (180, 0, 180), 2)
        c = pts.mean(axis=0).astype(int)
        if 0 <= c[0] < out_w and 0 <= c[1] < out_h:
            lbl = str(p.get("lot") or f"?{i}")
            cv2.putText(bgr, lbl, (int(c[0]) - 15, int(c[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(bgr, lbl, (int(c[0]) - 15, int(c[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 0, 120), 1, cv2.LINE_AA)
    out = cv2.addWeighted(overlay, 0.25, bgr, 0.75, 0)
    # E911 points
    for a in load_e911_addrs():
        pt = utm_to_d([[a["utm_x"], a["utm_y"]]])[0]
        if 0 <= pt[0] < out_w and 0 <= pt[1] < out_h:
            cv2.circle(out, (int(pt[0]), int(pt[1])), 4, (255, 0, 0), -1)
    os.makedirs(os.path.join(QA_DIR, sheet), exist_ok=True)
    out_p = os.path.join(QA_DIR, sheet, f"verify_{tag}.png")
    cv2.imwrite(out_p, out)
    print(f"Wrote {out_p} ({len(polys)} polys)")


if __name__ == "__main__":
    {
        "crop": cmd_crop,
        "overlay": cmd_overlay,
        "list_e911": cmd_list_e911,
        "verify": cmd_verify_polygons,
    }[sys.argv[1]](sys.argv[2:])
