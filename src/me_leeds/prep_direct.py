"""Extract native 12200x10000 1-bit PNGs from Leeds MAP-1..15.pdf, download
Maine E911 Addresses & Roads for Leeds, and render coordinate-gridded overview
+ overlapping high-res tiles so Gemini subagents can read every plat directly
with exact native pixel coordinates.
"""
import json
import os
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pymupdf
from pyproj import Transformer

ROOT = "/mnt/big2/home/tjwebb/workspace/landstats/plat-map-digitizer"
PDF_DIR = os.path.join(ROOT, "data/leeds/pdfs_2026")
REF_DIR = os.path.join(ROOT, "data/leeds/reference")
DIRECT_DIR = os.path.join(ROOT, "data/leeds/direct")

SPARSE_SHEETS = {2, 5, 10, 14}  # 2x2 tiles; all others 3x3 overlapping tiles


def fetch_json(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "landstats-digitizer/1.0"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def download_e911():
    os.makedirs(REF_DIR, exist_ok=True)
    tf = Transformer.from_crs("EPSG:4326", "EPSG:26919", always_xy=True)

    # 1. E911 Addresses
    addr_path = os.path.join(REF_DIR, "e911_addresses_leeds.geojson")
    if not os.path.exists(addr_path):
        feats = []
        offset = 0
        base = "https://services1.arcgis.com/RbMX0mRVOFNTdLzd/ArcGIS/rest/services/Maine_E911_Addresses_Feature/FeatureServer/0/query"
        while True:
            q = urllib.parse.urlencode({
                "where": "TOWN='Leeds'",
                "outFields": "*",
                "outSR": "4326",
                "f": "geojson",
                "resultOffset": offset,
                "resultRecordCount": 1000,
            })
            data = fetch_json(f"{base}?{q}")
            batch = data.get("features", [])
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
        print(f"Downloaded E911 addresses: {len(feats)} pts -> {addr_path}")
    else:
        n = len(json.load(open(addr_path))["features"])
        print(f"Cached E911 addresses: {n} pts")

    # 2. E911 Roads (bbox of leeds_4326.geojson + 0.01 deg buffer)
    road_path = os.path.join(REF_DIR, "e911_roads_leeds.geojson")
    if not os.path.exists(road_path):
        bdy = json.load(open(os.path.join(REF_DIR, "leeds_4326.geojson")))
        xs, ys = [], []
        def walk(c):
            if isinstance(c[0], (int, float)):
                xs.append(c[0]); ys.append(c[1])
            else:
                for cc in c: walk(cc)
        for f in bdy["features"]:
            walk(f["geometry"]["coordinates"])
        geom_env = f"{min(xs)-0.01},{min(ys)-0.01},{max(xs)+0.01},{max(ys)+0.01}"
        base = "https://services1.arcgis.com/RbMX0mRVOFNTdLzd/ArcGIS/rest/services/Maine_E911_Roads_Feature/FeatureServer/0/query"
        feats = []
        offset = 0
        while True:
            q = urllib.parse.urlencode({
                "where": "1=1",
                "geometry": geom_env,
                "geometryType": "esriGeometryEnvelope",
                "inSR": "4326",
                "spatialRel": "esriSpatialRelIntersects",
                "outFields": "OBJECTID,FULLNAME,SPEED,ROADCLASS,L_TOWN,R_TOWN,RDNAME,PREDIR,STREETTYPE,SUFDIR",
                "outSR": "4326",
                "f": "geojson",
                "resultOffset": offset,
                "resultRecordCount": 1000,
            })
            data = fetch_json(f"{base}?{q}")
            if "error" in data:
                # retry with outFields=*
                q = urllib.parse.urlencode({
                    "where": "1=1",
                    "geometry": geom_env,
                    "geometryType": "esriGeometryEnvelope",
                    "inSR": "4326",
                    "spatialRel": "esriSpatialRelIntersects",
                    "outFields": "*",
                    "outSR": "4326",
                    "f": "geojson",
                    "resultOffset": offset,
                    "resultRecordCount": 1000,
                })
                data = fetch_json(f"{base}?{q}")
            batch = data.get("features", [])
            feats.extend(batch)
            if len(batch) < 1000:
                break
            offset += 1000
        with open(road_path, "w") as fp:
            json.dump({"type": "FeatureCollection", "features": feats}, fp)
        print(f"Downloaded E911 roads: {len(feats)} features -> {road_path}")
    else:
        print(f"Cached E911 roads: {len(json.load(open(road_path))['features'])} features")


def draw_coord_grid(gray, x0, y0, x1, y1, major_step, minor_step, out_w):
    """Crop [y0:y1, x0:x1], downsample to out_w, draw crisp red/cyan coord grid
    labeled in NATIVE 12200x10000 pixel coordinates."""
    crop = gray[y0:y1, x0:x1]
    h, w = crop.shape
    scale = out_w / float(w)
    out_h = max(1, int(round(h * scale)))
    # Use INTER_AREA to keep thin 1-bit ink lines sharp & dark!
    small = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
    # Darken faint anti-aliased thin lines slightly for visual crispness
    small = np.where(small < 245, np.clip((small.astype(np.float32) * 0.78), 0, 255).astype(np.uint8), 255)
    bgr = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)

    # Minor lines (light blue-gray)
    for gx in range((x0 // minor_step + 1) * minor_step, x1, minor_step):
        if gx % major_step == 0:
            continue
        px = int(round((gx - x0) * scale))
        cv2.line(bgr, (px, 0), (px, out_h - 1), (245, 225, 210), 1)
    for gy in range((y0 // minor_step + 1) * minor_step, y1, minor_step):
        if gy % major_step == 0:
            continue
        py = int(round((gy - y0) * scale))
        cv2.line(bgr, (0, py), (out_w - 1, py), (245, 225, 210), 1)

    # Major lines (light red) + bold labeled ticks along top & left & bottom & right
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = 0.55 if out_w >= 2000 else 0.45
    for gx in range((x0 // major_step) * major_step, x1 + 1, major_step):
        if gx < x0 or gx > x1:
            continue
        px = int(round((gx - x0) * scale))
        cv2.line(bgr, (px, 0), (px, out_h - 1), (180, 180, 245), 1)
        lbl = str(gx)
        cv2.putText(bgr, lbl, (max(2, px - 22), 20), font, fs, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(bgr, lbl, (max(2, px - 22), 20), font, fs, (0, 0, 210), 1, cv2.LINE_AA)
        cv2.putText(bgr, lbl, (max(2, px - 22), out_h - 8), font, fs, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(bgr, lbl, (max(2, px - 22), out_h - 8), font, fs, (0, 0, 210), 1, cv2.LINE_AA)
    for gy in range((y0 // major_step) * major_step, y1 + 1, major_step):
        if gy < y0 or gy > y1:
            continue
        py = int(round((gy - y0) * scale))
        cv2.line(bgr, (0, py), (out_w - 1, py), (180, 180, 245), 1)
        lbl = str(gy)
        cv2.putText(bgr, lbl, (6, max(16, min(out_h - 6, py + 5))), font, fs, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(bgr, lbl, (6, max(16, min(out_h - 6, py + 5))), font, fs, (0, 0, 210), 1, cv2.LINE_AA)
        cv2.putText(bgr, lbl, (out_w - 64, max(16, min(out_h - 6, py + 5))), font, fs, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(bgr, lbl, (out_w - 64, max(16, min(out_h - 6, py + 5))), font, fs, (0, 0, 210), 1, cv2.LINE_AA)
    return bgr


def prep_sheet(m):
    sdir = os.path.join(DIRECT_DIR, f"M{m:02d}")
    os.makedirs(sdir, exist_ok=True)
    raw_path = os.path.join(sdir, "raw.png")
    doc = pymupdf.open(os.path.join(PDF_DIR, f"MAP-{m}.pdf"))
    page = doc[0]
    xref = page.get_images(full=True)[0][0]
    base = doc.extract_image(xref)
    arr = cv2.imdecode(np.frombuffer(base["image"], np.uint8), cv2.IMREAD_GRAYSCALE)
    if not os.path.exists(raw_path):
        cv2.imwrite(raw_path, arr)
    H, W = arr.shape

    # Save overview (2440x2000) with 1000px major / 500px minor grid
    ov = draw_coord_grid(arr, 0, 0, W, H, 1000, 500, 2440)
    cv2.imwrite(os.path.join(sdir, "overview.png"), ov)

    # Generate overlapping tiles (2x2 for sparse, 3x3 for dense)
    n = 2 if m in SPARSE_SHEETS else 3
    overlap = 450
    tiles = []
    for r in range(n):
        for c in range(n):
            x0 = max(0, int(round(c * W / n)) - (overlap if c > 0 else 0))
            x1 = min(W, int(round((c + 1) * W / n)) + (overlap if c < n - 1 else 0))
            y0 = max(0, int(round(r * H / n)) - (overlap if r > 0 else 0))
            y1 = min(H, int(round((r + 1) * H / n)) + (overlap if r < n - 1 else 0))
            tname = f"tile_{r}_{c}.png"
            tbgr = draw_coord_grid(arr, x0, y0, x1, y1, 500, 100, 2200)
            cv2.imwrite(os.path.join(sdir, tname), tbgr)
            tiles.append({"name": tname, "r": r, "c": c, "x0": x0, "y0": y0, "x1": x1, "y1": y1})

    meta = {"sheet": f"M{m:02d}", "map_num": m, "width": W, "height": H, "grid_n": n, "tiles": tiles}
    with open(os.path.join(sdir, "meta.json"), "w") as fp:
        json.dump(meta, fp, indent=2)
    return f"M{m:02d}: {W}x{H}, {n}x{n} tiles"


def main():
    download_e911()
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(prep_sheet, range(1, 16)):
            print(res)


if __name__ == "__main__":
    main()
