"""Prepare 300-DPI gridded images + E911 addresses/roads + water for direct
Gemini plat-map reading of Sangerville, ME (23 sheets: 1..12 rural, 13..23 village/lakefront).
"""
from __future__ import annotations

import json, math, os, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from pyproj import Transformer

ROOT = "/mnt/big2/home/tjwebb/workspace/landstats/plat-map-digitizer"
IMG_DIR = os.path.join(ROOT, "data/sangerville/images")
REF_DIR = os.path.join(ROOT, "data/sangerville/reference")
GEOREF_PATH = os.path.join(ROOT, "data/sangerville/work/georef.json")
DIRECT_DIR = os.path.join(ROOT, "data/sangerville/direct")

SHEETS = [str(i) for i in range(1, 24)]
DENSE_SHEETS = {"4", "7", "10", "11", "13", "15", "16", "17", "21", "22", "23"}
TOWN_QUERY = "Sangerville"


def fetch_json(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "landstats-digitizer/1.0"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def download_e911():
    os.makedirs(REF_DIR, exist_ok=True)
    tf = Transformer.from_crs("EPSG:4326", "EPSG:26919", always_xy=True)
    addr_path = os.path.join(REF_DIR, "e911_addresses_sangerville.geojson")
    if not os.path.exists(addr_path):
        feats, offset = [], 0
        base = "https://services1.arcgis.com/RbMX0mRVOFNTdLzd/ArcGIS/rest/services/Maine_E911_Addresses_Feature/FeatureServer/0/query"
        while True:
            q = urllib.parse.urlencode({"where": f"TOWN='{TOWN_QUERY}'", "outFields": "*", "outSR": "4326", "f": "geojson", "resultOffset": offset, "resultRecordCount": 1000})
            batch = fetch_json(f"{base}?{q}").get("features", [])
            feats.extend(batch)
            if len(batch) < 1000: break
            offset += 1000
        for f in feats:
            g = f.get("geometry")
            if g and g.get("type") == "Point":
                x, y = tf.transform(g["coordinates"][0], g["coordinates"][1])
                f["properties"]["utm_x"] = round(x, 2); f["properties"]["utm_y"] = round(y, 2)
        json.dump({"type": "FeatureCollection", "features": feats}, open(addr_path, "w"))
        print(f"Downloaded E911 addresses: {len(feats)} pts", flush=True)
    bdy = json.load(open(os.path.join(REF_DIR, "sangerville_boundary.geojson")))
    xs, ys = [], []
    def walk(c):
        if isinstance(c[0], (int, float)): xs.append(c[0]); ys.append(c[1])
        else:
            for cc in c: walk(cc)
    for f in bdy["features"]: walk(f["geometry"]["coordinates"])
    env = f"{min(xs)-0.01},{min(ys)-0.01},{max(xs)+0.01},{max(ys)+0.01}"
    road_path = os.path.join(REF_DIR, "e911_roads_sangerville.geojson")
    if not os.path.exists(road_path):
        base = "https://services1.arcgis.com/RbMX0mRVOFNTdLzd/ArcGIS/rest/services/Maine_E911_Roads_Feature/FeatureServer/0/query"
        feats, offset = [], 0
        while True:
            q = urllib.parse.urlencode({"where": "1=1", "geometry": env, "geometryType": "esriGeometryEnvelope", "inSR": "4326", "spatialRel": "esriSpatialRelIntersects", "outFields": "*", "outSR": "4326", "f": "geojson", "resultOffset": offset, "resultRecordCount": 1000})
            batch = fetch_json(f"{base}?{q}").get("features", [])
            feats.extend(batch)
            if len(batch) < 1000: break
            offset += 1000
        json.dump({"type": "FeatureCollection", "features": feats}, open(road_path, "w"))
        print(f"Downloaded E911 roads: {len(feats)} features", flush=True)
    water_path = os.path.join(REF_DIR, "sangerville_water.geojson")
    if not os.path.exists(water_path):
        try:
            base = "https://services1.arcgis.com/RbMX0mRVOFNTdLzd/ArcGIS/rest/services/Lakes_and_Ponds_Maine/FeatureServer/0/query"
            q = urllib.parse.urlencode({"where": "1=1", "geometry": env, "geometryType": "esriGeometryEnvelope", "inSR": "4326", "spatialRel": "esriSpatialRelIntersects", "outFields": "GNIS_NAME,AREAACRES", "outSR": "4326", "f": "geojson"})
            w = fetch_json(f"{base}?{q}")
            json.dump(w, open(water_path, "w"))
            print(f"Downloaded water polygons: {len(w.get('features', []))}", flush=True)
        except Exception as e:
            print(f"Water fetch skipped: {e}", flush=True)


def tr_to_M(tr: dict):
    th = math.radians(tr["theta_ccw_deg"])
    ct, st = math.cos(th), math.sin(th)
    s = float(tr["scale_m_per_px"])
    cx, cy = float(tr["cx_px"]), float(tr["cy_px"])
    e0, n0 = float(tr["e0"]), float(tr["n0"])
    return [[ct * s, st * s, e0 - ct * s * cx - st * s * cy],
            [st * s, -ct * s, n0 - st * s * cx + ct * s * cy]]


def draw_coord_grid(bgr_src, x0, y0, x1, y1, major_step, minor_step, out_w):
    crop = bgr_src[y0:y1, x0:x1]; h, w = crop.shape[:2]; sc = out_w / float(w); out_h = max(1, int(round(h * sc)))
    bgr = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
    for gx in range((x0 // minor_step + 1) * minor_step, x1, minor_step):
        if gx % major_step == 0: continue
        cv2.line(bgr, (int(round((gx - x0) * sc)), 0), (int(round((gx - x0) * sc)), out_h - 1), (245, 225, 210), 1)
    for gy in range((y0 // minor_step + 1) * minor_step, y1, minor_step):
        if gy % major_step == 0: continue
        cv2.line(bgr, (0, int(round((gy - y0) * sc))), (out_w - 1, int(round((gy - y0) * sc))), (245, 225, 210), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX; fs = 0.50 if out_w >= 2000 else 0.44
    for gx in range((x0 // major_step) * major_step, x1 + 1, major_step):
        if gx < x0 or gx > x1: continue
        px = int(round((gx - x0) * sc)); cv2.line(bgr, (px, 0), (px, out_h - 1), (180, 180, 245), 1)
        for yy in (20, out_h - 8):
            cv2.putText(bgr, str(gx), (max(2, px - 22), yy), font, fs, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(bgr, str(gx), (max(2, px - 22), yy), font, fs, (0, 0, 210), 1, cv2.LINE_AA)
    for gy in range((y0 // major_step) * major_step, y1 + 1, major_step):
        if gy < y0 or gy > y1: continue
        py = int(round((gy - y0) * sc)); cv2.line(bgr, (0, py), (out_w - 1, py), (180, 180, 245), 1)
        for xx in (6, out_w - 64):
            cv2.putText(bgr, str(gy), (xx, max(16, min(out_h - 6, py + 5))), font, fs, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(bgr, str(gy), (xx, max(16, min(out_h - 6, py + 5))), font, fs, (0, 0, 210), 1, cv2.LINE_AA)
    return bgr


def prep_sheet(sheet: str, georef: dict):
    sdir = os.path.join(DIRECT_DIR, sheet); os.makedirs(sdir, exist_ok=True)
    src_path = os.path.join(IMG_DIR, f"map_{sheet}.png")
    raw_path = os.path.join(sdir, "raw.png")
    if not os.path.exists(raw_path):
        os.symlink(src_path, raw_path)
    bgr = cv2.imread(raw_path, cv2.IMREAD_COLOR)
    H, W = bgr.shape[:2]
    cv2.imwrite(os.path.join(sdir, "overview.png"), draw_coord_grid(bgr, 0, 0, W, H, 1000, 250, 2200))
    n = 3 if sheet in DENSE_SHEETS else 2; ov = 420; tiles = []
    for r in range(n):
        for c in range(n):
            x0 = max(0, int(round(c * W / n)) - (ov if c > 0 else 0))
            x1 = min(W, int(round((c + 1) * W / n)) + (ov if c < n - 1 else 0))
            y0 = max(0, int(round(r * H / n)) - (ov if r > 0 else 0))
            y1 = min(H, int(round((r + 1) * H / n)) + (ov if r < n - 1 else 0))
            tname = f"tile_{r}_{c}.png"
            cv2.imwrite(os.path.join(sdir, tname), draw_coord_grid(bgr, x0, y0, x1, y1, 500, 100, 2000))
            tiles.append({"name": tname, "r": r, "c": c, "x0": x0, "y0": y0, "x1": x1, "y1": y1})
    ginfo = georef.get(sheet, {})
    m_px = float(ginfo.get("scale_m_per_px", 0.508 if int(sheet) <= 12 else 0.1016))
    json.dump({"sheet": sheet, "width": W, "height": H, "dpi": 300, "nominal_m_px": round(m_px, 6), "grid_n": n, "tiles": tiles,
               "existing_M_px_to_utm": tr_to_M(ginfo) if ginfo else None, "existing_georef": ginfo},
              open(os.path.join(sdir, "meta.json"), "w"), indent=2)
    return f"map_{sheet}: {W}x{H}, {m_px:.4f} m/px, {n}x{n}"


def main():
    download_e911()
    georef = json.load(open(GEOREF_PATH))
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(lambda s: prep_sheet(s, georef), SHEETS):
            print(res, flush=True)


if __name__ == "__main__":
    main()
