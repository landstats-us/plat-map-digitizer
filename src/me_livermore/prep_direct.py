"""Render crisp 300-DPI (9000x7200) PNGs from all 42 Livermore 2026 PDFs
(preserving overlaid 2026 AutoCAD vector edits!), download Maine E911 Addresses
and Roads for Livermore, and render coordinate-gridded overviews + overlapping
tiles for direct Gemini plat reading.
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
PDF_DIR = os.path.join(ROOT, "data/livermore/pdfs")
REF_DIR = os.path.join(ROOT, "data/livermore/reference")
DIRECT_DIR = os.path.join(ROOT, "data/livermore/direct")

SHEETS = [f"R{i:02d}" for i in range(1, 15)] + [f"U{i:02d}" for i in range(1, 29)]
DENSE_SHEETS = {"R01", "R02", "R03", "R06", "R07", "R08", "R09", "R10", "R11", "R12", "U08", "U11", "U13", "U21", "U27"}


def fetch_json(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "landstats-digitizer/1.0"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def download_e911():
    os.makedirs(REF_DIR, exist_ok=True)
    tf = Transformer.from_crs("EPSG:4326", "EPSG:26919", always_xy=True)

    addr_path = os.path.join(REF_DIR, "e911_addresses_livermore.geojson")
    if not os.path.exists(addr_path):
        feats = []
        offset = 0
        base = "https://services1.arcgis.com/RbMX0mRVOFNTdLzd/ArcGIS/rest/services/Maine_E911_Addresses_Feature/FeatureServer/0/query"
        while True:
            q = urllib.parse.urlencode({
                "where": "TOWN='Livermore'",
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
        print(f"Downloaded E911 addresses: {len(feats)} pts")
    else:
        print(f"Cached E911 addresses: {len(json.load(open(addr_path))['features'])} pts")

    road_path = os.path.join(REF_DIR, "e911_roads_livermore.geojson")
    if not os.path.exists(road_path):
        bdy = json.load(open(os.path.join(REF_DIR, "livermore_4326.geojson")))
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
        print(f"Downloaded E911 roads: {len(feats)} features")
    else:
        print(f"Cached E911 roads: {len(json.load(open(road_path))['features'])} features")


def draw_coord_grid(gray, x0, y0, x1, y1, major_step, minor_step, out_w):
    crop = gray[y0:y1, x0:x1]
    h, w = crop.shape
    scale = out_w / float(w)
    out_h = max(1, int(round(h * scale)))
    small = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
    small = np.where(small < 245, np.clip(small.astype(np.float32) * 0.72, 0, 255).astype(np.uint8), 255)
    bgr = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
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
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = 0.52 if out_w >= 2000 else 0.44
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


def prep_sheet(sheet):
    sdir = os.path.join(DIRECT_DIR, sheet)
    os.makedirs(sdir, exist_ok=True)
    raw_path = os.path.join(sdir, "raw.png")
    pdf_path = os.path.join(PDF_DIR, f"Livermore 2026 {sheet}.pdf")
    if not os.path.exists(pdf_path):
        pdf_path = os.path.join(PDF_DIR, f"Livermore 2025 {sheet}.pdf")
    doc = pymupdf.open(pdf_path)
    page = doc[0]
    dpi = 300
    if not os.path.exists(raw_path):
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        bw = np.where(arr < 215, 0, 255).astype(np.uint8)
        cv2.imwrite(raw_path, bw)
    else:
        bw = cv2.imread(raw_path, cv2.IMREAD_GRAYSCALE)
    H, W = bw.shape

    ov = draw_coord_grid(bw, 0, 0, W, H, 1000, 250, 2250)
    cv2.imwrite(os.path.join(sdir, "overview.png"), ov)

    n = 3 if sheet in DENSE_SHEETS else 2
    overlap = 360
    tiles = []
    for r in range(n):
        for c in range(n):
            x0 = max(0, int(round(c * W / n)) - (overlap if c > 0 else 0))
            x1 = min(W, int(round((c + 1) * W / n)) + (overlap if c < n - 1 else 0))
            y0 = max(0, int(round(r * H / n)) - (overlap if r > 0 else 0))
            y1 = min(H, int(round((r + 1) * H / n)) + (overlap if r < n - 1 else 0))
            tname = f"tile_{r}_{c}.png"
            tbgr = draw_coord_grid(bw, x0, y0, x1, y1, 500, 100, 2000)
            cv2.imwrite(os.path.join(sdir, tname), tbgr)
            tiles.append({"name": tname, "r": r, "c": c, "x0": x0, "y0": y0, "x1": x1, "y1": y1})

    meta = {
        "sheet": sheet,
        "pdf": os.path.basename(pdf_path),
        "width": W,
        "height": H,
        "dpi": dpi,
        "scale_ft_in": 500.0 if sheet.startswith("R") else 100.0,
        "grid_n": n,
        "tiles": tiles,
    }
    with open(os.path.join(sdir, "meta.json"), "w") as fp:
        json.dump(meta, fp, indent=2)
    return f"{sheet}: {W}x{H}, {n}x{n} tiles ({os.path.basename(pdf_path)})"


def main():
    download_e911()
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(prep_sheet, SHEETS):
            print(res)


if __name__ == "__main__":
    main()
