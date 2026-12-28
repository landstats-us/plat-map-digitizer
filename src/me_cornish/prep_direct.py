"""Prepare 300-DPI gridded images + E911 addresses/roads + TIGER AREAWATER
for direct Gemini plat-map reading of Cornish, ME (15 sheets: R01-R08, U01-U07).
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pymupdf
from pyproj import Transformer
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

ROOT = "/mnt/big2/home/tjwebb/workspace/landstats/plat-map-digitizer"
PDF_DIR = os.path.join(ROOT, "data/cornish/pdfs")
REF_DIR = os.path.join(ROOT, "data/cornish/reference")
SHARED_REF_DIR = os.path.join(ROOT, "data/reference")
DIRECT_DIR = os.path.join(ROOT, "data/cornish/direct")

SHEETS = [f"R{i:02d}" for i in range(1, 9)] + [f"U{i:02d}" for i in range(1, 8)]
DENSE_SHEETS = {"R01", "R02", "R08", "U02", "U03"}


def fetch_json(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "landstats-digitizer/1.0"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def extract_areawater():
    out_path = os.path.join(REF_DIR, "cornish_water_utm19n.geojson")
    if os.path.exists(out_path):
        return
    os.makedirs(SHARED_REF_DIR, exist_ok=True)
    shp = os.path.join(SHARED_REF_DIR, "tl_2024_23031_areawater.shp")
    if not os.path.exists(shp):
        zpath = os.path.join(SHARED_REF_DIR, "tl_2024_23031_areawater.zip")
        if not os.path.exists(zpath):
            url = "https://www2.census.gov/geo/tiger/TIGER2024/AREAWATER/tl_2024_23031_areawater.zip"
            urllib.request.urlretrieve(url, zpath)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(SHARED_REF_DIR)
    import fiona
    tf = Transformer.from_crs("EPSG:4269", "EPSG:26919", always_xy=True)
    bdy = unary_union([shape(f["geometry"]) for f in json.load(open(os.path.join(REF_DIR, "cornish_utm19n.geojson")))["features"]])
    feats = []
    with fiona.open(shp) as src:
        for rec in src:
            from shapely.ops import transform as shp_tf
            g = shp_tf(tf.transform, shape(rec["geometry"]))
            if g.intersects(bdy):
                gi = g.intersection(bdy)
                if not gi.is_empty and gi.area > 100.0:
                    feats.append({"type": "Feature", "properties": {"FULLNAME": rec["properties"].get("FULLNAME")}, "geometry": mapping(gi)})
    with open(out_path, "w") as fp:
        json.dump({"type": "FeatureCollection", "features": feats}, fp)
    print(f"Extracted Cornish water polygons: {len(feats)}", flush=True)


def download_e911():
    os.makedirs(REF_DIR, exist_ok=True)
    tf = Transformer.from_crs("EPSG:4326", "EPSG:26919", always_xy=True)
    addr_path = os.path.join(REF_DIR, "e911_addresses_cornish.geojson")
    if not os.path.exists(addr_path):
        feats, offset = [], 0
        base = "https://services1.arcgis.com/RbMX0mRVOFNTdLzd/ArcGIS/rest/services/Maine_E911_Addresses_Feature/FeatureServer/0/query"
        while True:
            q = urllib.parse.urlencode({"where": "TOWN='Cornish'", "outFields": "*", "outSR": "4326", "f": "geojson", "resultOffset": offset, "resultRecordCount": 1000})
            batch = fetch_json(f"{base}?{q}").get("features", [])
            feats.extend(batch)
            if len(batch) < 1000:
                break
            offset += 1000
        for f in feats:
            g = f.get("geometry")
            if g and g.get("type") == "Point":
                x, y = tf.transform(g["coordinates"][0], g["coordinates"][1])
                f["properties"]["utm_x"] = round(x, 2)
                f["properties"]["utm_y"] = round(y, 2)
        with open(addr_path, "w") as fp:
            json.dump({"type": "FeatureCollection", "features": feats}, fp)
        print(f"Downloaded E911 addresses: {len(feats)} pts", flush=True)
    else:
        print(f"Cached E911 addresses: {len(json.load(open(addr_path))['features'])} pts", flush=True)

    road_path = os.path.join(REF_DIR, "e911_roads_cornish.geojson")
    if not os.path.exists(road_path):
        bdy = json.load(open(os.path.join(REF_DIR, "cornish_4326.geojson")))
        xs, ys = [], []
        def walk(c):
            if isinstance(c[0], (int, float)):
                xs.append(c[0]); ys.append(c[1])
            else:
                for cc in c:
                    walk(cc)
        for f in bdy["features"]:
            walk(f["geometry"]["coordinates"])
        env = f"{min(xs)-0.01},{min(ys)-0.01},{max(xs)+0.01},{max(ys)+0.01}"
        base = "https://services1.arcgis.com/RbMX0mRVOFNTdLzd/ArcGIS/rest/services/Maine_E911_Roads_Feature/FeatureServer/0/query"
        feats, offset = [], 0
        while True:
            q = urllib.parse.urlencode({"where": "1=1", "geometry": env, "geometryType": "esriGeometryEnvelope", "inSR": "4326", "spatialRel": "esriSpatialRelIntersects", "outFields": "*", "outSR": "4326", "f": "geojson", "resultOffset": offset, "resultRecordCount": 1000})
            batch = fetch_json(f"{base}?{q}").get("features", [])
            feats.extend(batch)
            if len(batch) < 1000:
                break
            offset += 1000
        with open(road_path, "w") as fp:
            json.dump({"type": "FeatureCollection", "features": feats}, fp)
        print(f"Downloaded E911 roads: {len(feats)} features", flush=True)
    else:
        print(f"Cached E911 roads: {len(json.load(open(road_path))['features'])} features", flush=True)


def draw_coord_grid(gray, x0, y0, x1, y1, major_step, minor_step, out_w):
    crop = gray[y0:y1, x0:x1]
    h, w = crop.shape
    sc = out_w / float(w)
    out_h = max(1, int(round(h * sc)))
    small = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
    small = np.where(small < 245, np.clip(small.astype(np.float32) * 0.72, 0, 255).astype(np.uint8), 255)
    bgr = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    for gx in range((x0 // minor_step + 1) * minor_step, x1, minor_step):
        if gx % major_step == 0: continue
        cv2.line(bgr, (int(round((gx - x0) * sc)), 0), (int(round((gx - x0) * sc)), out_h - 1), (245, 225, 210), 1)
    for gy in range((y0 // minor_step + 1) * minor_step, y1, minor_step):
        if gy % major_step == 0: continue
        cv2.line(bgr, (0, int(round((gy - y0) * sc))), (out_w - 1, int(round((gy - y0) * sc))), (245, 225, 210), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = 0.52 if out_w >= 2000 else 0.44
    for gx in range((x0 // major_step) * major_step, x1 + 1, major_step):
        if gx < x0 or gx > x1: continue
        px = int(round((gx - x0) * sc))
        cv2.line(bgr, (px, 0), (px, out_h - 1), (180, 180, 245), 1)
        for yy in (20, out_h - 8):
            cv2.putText(bgr, str(gx), (max(2, px - 22), yy), font, fs, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(bgr, str(gx), (max(2, px - 22), yy), font, fs, (0, 0, 210), 1, cv2.LINE_AA)
    for gy in range((y0 // major_step) * major_step, y1 + 1, major_step):
        if gy < y0 or gy > y1: continue
        py = int(round((gy - y0) * sc))
        cv2.line(bgr, (0, py), (out_w - 1, py), (180, 180, 245), 1)
        for xx in (6, out_w - 64):
            cv2.putText(bgr, str(gy), (xx, max(16, min(out_h - 6, py + 5))), font, fs, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(bgr, str(gy), (xx, max(16, min(out_h - 6, py + 5))), font, fs, (0, 0, 210), 1, cv2.LINE_AA)
    return bgr


def prep_sheet(sheet: str):
    sdir = os.path.join(DIRECT_DIR, sheet)
    os.makedirs(sdir, exist_ok=True)
    raw_path = os.path.join(sdir, "raw.png")
    pdf_path = os.path.join(PDF_DIR, f"Cornish-2024-{sheet}.pdf")
    dpi = 300
    if not os.path.exists(raw_path):
        doc = pymupdf.open(pdf_path)
        pix = doc[0].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        bw = np.where(arr < 215, 0, 255).astype(np.uint8)
        cv2.imwrite(raw_path, bw)
    else:
        bw = cv2.imread(raw_path, cv2.IMREAD_GRAYSCALE)
    H, W = bw.shape
    cv2.imwrite(os.path.join(sdir, "overview.png"), draw_coord_grid(bw, 0, 0, W, H, 1000, 250, 2250))
    n = 3 if sheet in DENSE_SHEETS else 2
    ov = 360
    tiles = []
    for r in range(n):
        for c in range(n):
            x0 = max(0, int(round(c * W / n)) - (ov if c > 0 else 0))
            x1 = min(W, int(round((c + 1) * W / n)) + (ov if c < n - 1 else 0))
            y0 = max(0, int(round(r * H / n)) - (ov if r > 0 else 0))
            y1 = min(H, int(round((r + 1) * H / n)) + (ov if r < n - 1 else 0))
            tname = f"tile_{r}_{c}.png"
            cv2.imwrite(os.path.join(sdir, tname), draw_coord_grid(bw, x0, y0, x1, y1, 500, 100, 2000))
            tiles.append({"name": tname, "r": r, "c": c, "x0": x0, "y0": y0, "x1": x1, "y1": y1})
    scale_ft = 500.0 if sheet.startswith("R") else 100.0
    json.dump({"sheet": sheet, "pdf": os.path.basename(pdf_path), "width": W, "height": H, "dpi": dpi, "scale_ft_in": scale_ft, "grid_n": n, "tiles": tiles},
              open(os.path.join(sdir, "meta.json"), "w"), indent=2)
    return f"{sheet}: {W}x{H}, {scale_ft:.0f} ft/in, {n}x{n} tiles"


def main():
    download_e911()
    extract_areawater()
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(prep_sheet, SHEETS):
            print(res, flush=True)


if __name__ == "__main__":
    main()
