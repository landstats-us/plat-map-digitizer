"""Prepare 300-DPI gridded images + E911 addresses/roads + water for direct
Gemini plat-map reading of Garland, ME (13 sheets: 1..13, reusing cached
LatLong Logic / Sewall RGB PNGs in data/garland/work/sheets/).
"""
from __future__ import annotations

import json, os, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from pyproj import Transformer

ROOT = "/mnt/big2/home/tjwebb/workspace/landstats/plat-map-digitizer"
SHEETS_DIR = os.path.join(ROOT, "data/garland/work/sheets")
REF_DIR = os.path.join(ROOT, "data/garland/reference")
GEOREF_PATH = os.path.join(ROOT, "data/garland/work/georef.json")
DIRECT_DIR = os.path.join(ROOT, "data/garland/direct")

SHEETS = [str(i) for i in range(1, 14)]
DENSE_SHEETS = {"1", "2", "3", "6", "13"}


def fetch_json(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "landstats-digitizer/1.0"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def download_e911():
    os.makedirs(REF_DIR, exist_ok=True)
    tf = Transformer.from_crs("EPSG:4326", "EPSG:26919", always_xy=True)
    addr_path = os.path.join(REF_DIR, "e911_addresses_garland.geojson")
    if not os.path.exists(addr_path):
        feats, offset = [], 0
        base = "https://services1.arcgis.com/RbMX0mRVOFNTdLzd/ArcGIS/rest/services/Maine_E911_Addresses_Feature/FeatureServer/0/query"
        while True:
            q = urllib.parse.urlencode({"where": "TOWN='Garland'", "outFields": "*", "outSR": "4326", "f": "geojson", "resultOffset": offset, "resultRecordCount": 1000})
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
    road_path = os.path.join(REF_DIR, "e911_roads_garland.geojson")
    if not os.path.exists(road_path):
        bdy = json.load(open(os.path.join(REF_DIR, "garland_boundary.geojson")))
        xs, ys = [], []
        def walk(c):
            if isinstance(c[0], (int, float)): xs.append(c[0]); ys.append(c[1])
            else:
                for cc in c: walk(cc)
        for f in bdy["features"]: walk(f["geometry"]["coordinates"])
        env = f"{min(xs)-0.01},{min(ys)-0.01},{max(xs)+0.01},{max(ys)+0.01}"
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
    src_path = os.path.join(SHEETS_DIR, f"map_{sheet}.png")
    bgr = cv2.imread(src_path, cv2.IMREAD_COLOR)
    raw_path = os.path.join(sdir, "raw.png")
    if not os.path.exists(raw_path):
        cv2.imwrite(raw_path, bgr)  # keep full color so red labels & blue lines pop!
    H, W = bgr.shape[:2]
    cv2.imwrite(os.path.join(sdir, "overview.png"), draw_coord_grid(bgr, 0, 0, W, H, 500, 100, 2200))
    n = 3 if sheet in DENSE_SHEETS else 2; ov = 280; tiles = []
    for r in range(n):
        for c in range(n):
            x0 = max(0, int(round(c * W / n)) - (ov if c > 0 else 0))
            x1 = min(W, int(round((c + 1) * W / n)) + (ov if c < n - 1 else 0))
            y0 = max(0, int(round(r * H / n)) - (ov if r > 0 else 0))
            y1 = min(H, int(round((r + 1) * H / n)) + (ov if r < n - 1 else 0))
            tname = f"tile_{r}_{c}.png"
            cv2.imwrite(os.path.join(sdir, tname), draw_coord_grid(bgr, x0, y0, x1, y1, 250, 50, 2000))
            tiles.append({"name": tname, "r": r, "c": c, "x0": x0, "y0": y0, "x1": x1, "y1": y1})
    ginfo = georef.get(sheet, {})
    m_px = float(ginfo.get("ft_per_px", 3.68)) * 0.3048
    json.dump({"sheet": sheet, "width": W, "height": H, "dpi": 300, "nominal_m_px": round(m_px, 6), "grid_n": n, "tiles": tiles,
               "existing_M_px_to_utm": ginfo.get("M_px_to_utm"), "frame_xyxy": ginfo.get("frame_xyxy")},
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
