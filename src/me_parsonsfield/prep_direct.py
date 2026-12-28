"""Prepare 400-DPI gridded panel images (reusing cached rasters incl. R7_upright
and cropping dual-inset U6a/U6b, U7a/U7b) + E911 addresses/roads + water for
direct Gemini plat-map reading of Parsonsfield, ME (37 panels).
"""
from __future__ import annotations

import json, os, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from pyproj import Transformer
from shapely.geometry import mapping, shape
from shapely.ops import transform as shp_tf, unary_union

ROOT = "/mnt/big2/home/tjwebb/workspace/landstats/plat-map-digitizer"
RASTER_DIR = os.path.join(ROOT, "data/parsonsfield/raster")
REF_DIR = os.path.join(ROOT, "data/parsonsfield/reference")
TF_V2 = os.path.join(ROOT, "data/parsonsfield/georef/transforms_v2.json")
DIRECT_DIR = os.path.join(ROOT, "data/parsonsfield/direct")

PANELS = [f"R{i}" for i in range(1, 22)] + [f"U{i}" for i in range(1, 6)] + ["U6a", "U6b", "U7a", "U7b"] + [f"U{i}" for i in range(8, 15)]
DENSE_PANELS = {"R1", "R2", "R3", "R5", "R6", "R7", "R8", "R13", "R18", "R19", "R20", "R21", "U2", "U3", "U4", "U11", "U12"}


def fetch_json(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "landstats-digitizer/1.0"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def prep_refs():
    tf = Transformer.from_crs("EPSG:4326", "EPSG:26919", always_xy=True)
    # 1. Convert cached E911 addresses to include utm_x, utm_y
    ap_out = os.path.join(REF_DIR, "e911_addresses_parsonsfield.geojson")
    if not os.path.exists(ap_out):
        fc = json.load(open(os.path.join(REF_DIR, "e911_addresses_4326.geojson")))
        for f in fc["features"]:
            g = f.get("geometry")
            if g and g.get("type") == "Point":
                x, y = tf.transform(g["coordinates"][0], g["coordinates"][1])
                f["properties"]["utm_x"] = round(x, 2); f["properties"]["utm_y"] = round(y, 2)
        json.dump(fc, open(ap_out, "w"))
        print(f"Prepared E911 addresses: {len(fc['features'])} pts", flush=True)

    # 2. Download Maine E911 Roads (better street names than TIGER)
    rp_out = os.path.join(REF_DIR, "e911_roads_parsonsfield.geojson")
    if not os.path.exists(rp_out):
        bdy = json.load(open(os.path.join(REF_DIR, "parsonsfield_4326.geojson")))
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
        json.dump({"type": "FeatureCollection", "features": feats}, open(rp_out, "w"))
        print(f"Downloaded E911 roads: {len(feats)} features", flush=True)

    # 3. Convert cached lakes_4326.geojson clipped to cousub into UTM water geojson
    wp_out = os.path.join(REF_DIR, "parsonsfield_water_utm19n.geojson")
    if not os.path.exists(wp_out):
        bdy = unary_union([shape(f["geometry"]) for f in json.load(open(os.path.join(REF_DIR, "parsonsfield_utm19n.geojson")))["features"]])
        feats = []
        for fn in ("lakes_4326.geojson", "tiger_hydro_polys_4326.geojson"):
            p = os.path.join(REF_DIR, fn)
            if not os.path.exists(p): continue
            for f in json.load(open(p))["features"]:
                g = shp_tf(tf.transform, shape(f["geometry"]))
                if not g.is_valid: g = g.buffer(0)
                if g.intersects(bdy):
                    gi = g.intersection(bdy)
                    if not gi.is_empty and gi.area > 500.0:
                        feats.append({"type": "Feature", "properties": {}, "geometry": mapping(gi)})
        u = unary_union([shape(f["geometry"]) for f in feats]) if feats else None
        out_fs = [{"type": "Feature", "properties": {}, "geometry": mapping(u)}] if u else []
        json.dump({"type": "FeatureCollection", "features": out_fs}, open(wp_out, "w"))
        print(f"Prepared Parsonsfield water: {round((u.area if u else 0)/4046.8564224, 1)} ac", flush=True)


def draw_coord_grid(gray, x0, y0, x1, y1, major_step, minor_step, out_w):
    crop = gray[y0:y1, x0:x1]; h, w = crop.shape; sc = out_w / float(w); out_h = max(1, int(round(h * sc)))
    small = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
    small = np.where(small < 245, np.clip(small.astype(np.float32) * 0.78, 0, 255).astype(np.uint8), 255)
    bgr = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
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


def prep_panel(panel: str, tf_v2: dict):
    sdir = os.path.join(DIRECT_DIR, panel); os.makedirs(sdir, exist_ok=True)
    raw_path = os.path.join(sdir, "raw.png")
    sheet = panel.rstrip("ab")
    src_name = "R7_upright.png" if panel == "R7" else f"{sheet}.png"
    src_path = os.path.join(RASTER_DIR, src_name)
    tinfo = tf_v2.get(panel, {})
    if not os.path.exists(raw_path):
        img = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
        if panel in ("U6a", "U6b", "U7a", "U7b") and tinfo.get("box_px"):
            x0, y0, x1, y1 = tinfo["box_px"]
            pad = 120
            img = img[max(0, y0 - pad):min(img.shape[0], y1 + pad), max(0, x0 - pad):min(img.shape[1], x1 + pad)]
        cv2.imwrite(raw_path, img)
    else:
        img = cv2.imread(raw_path, cv2.IMREAD_GRAYSCALE)
    H, W = img.shape
    cv2.imwrite(os.path.join(sdir, "overview.png"), draw_coord_grid(img, 0, 0, W, H, 500, 100, 2200))
    n = 3 if panel in DENSE_PANELS else 2; ov = 280; tiles = []
    for r in range(n):
        for c in range(n):
            x0 = max(0, int(round(c * W / n)) - (ov if c > 0 else 0))
            x1 = min(W, int(round((c + 1) * W / n)) + (ov if c < n - 1 else 0))
            y0 = max(0, int(round(r * H / n)) - (ov if r > 0 else 0))
            y1 = min(H, int(round((r + 1) * H / n)) + (ov if r < n - 1 else 0))
            tname = f"tile_{r}_{c}.png"
            cv2.imwrite(os.path.join(sdir, tname), draw_coord_grid(img, x0, y0, x1, y1, 500 if W > 4500 else 250, 100 if W > 4500 else 50, 2000))
            tiles.append({"name": tname, "r": r, "c": c, "x0": x0, "y0": y0, "x1": x1, "y1": y1})
    nom_m_px = float(tinfo.get("scale_m_per_px") or (0.868 if panel.startswith("R") else 0.174))
    json.dump({"panel": panel, "sheet": sheet, "width": W, "height": H, "dpi": 400, "nominal_m_px": round(nom_m_px, 6), "grid_n": n, "tiles": tiles,
               "v2_hint_rot_deg": tinfo.get("rot_deg"), "v2_hint_t": tinfo.get("t")},
              open(os.path.join(sdir, "meta.json"), "w"), indent=2)
    return f"{panel}: {W}x{H}, ~{nom_m_px:.4f} m/px, {n}x{n}"


def main():
    prep_refs()
    tf_v2 = json.load(open(TF_V2)) if os.path.exists(TF_V2) else {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(lambda p: prep_panel(p, tf_v2), PANELS):
            print(res, flush=True)


if __name__ == "__main__":
    main()
