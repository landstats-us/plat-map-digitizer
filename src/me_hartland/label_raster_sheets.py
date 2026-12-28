"""Label CAD polygons falling on Hartland's 10 raster CAD plots (11 map panels:
2, 4, 6, 8, 10, 18, 19, 20, 23, 24, 25) using single-polygon yellow-tint crops
sent to the local vision LLM (`http://localhost:8000/v1/chat/completions`),
constrained and cross-checked against `tax_roll_2027.json`.

Resumable: saves results incrementally to `data/me_hartland/work/raster_labels.json`.
"""
from __future__ import annotations

import base64
import concurrent.futures
import json
import os
import re
import sys
import time
import urllib.request
from collections import defaultdict

import cv2
import numpy as np
import pymupdf
from pyproj import Transformer
from shapely.affinity import affine_transform
from shapely.geometry import shape
from shapely.ops import transform as shp_transform

import config as C

LLM_URL = os.environ.get("HARTLAND_VL_URL", "http://localhost:8000/v1/chat/completions")
LLM_MODEL = os.environ.get("HARTLAND_VL_MODEL", "qwen4-nothink")
CONCURRENCY = int(os.environ.get("HARTLAND_VL_CONCURRENCY", "12"))
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

_LOT_NORM_RE = re.compile(r"^\d{1,3}(?:-\d{1,2}(?:-\d{1,2})?)?(?:-[A-Z]+)?$")


def _norm_lot(s: str | None) -> str | None:
    if not s:
        return None
    s = str(s).strip().upper().replace(" ", "").replace("_", "-")
    if s in ("NULL", "NONE", "N/A", "WATER", "ROAD", "UNKNOWN", ""):
        return None
    s = re.sub(r"^LOT[-:#.]*", "", s)
    if not _LOT_NORM_RE.match(s):
        return None
    parts = [str(int(p)) if p.isdigit() else p for p in s.split("-")]
    return "-".join(parts)


def _extract_1bit_image(pdf_path: str) -> np.ndarray:
    with pymupdf.open(pdf_path) as doc:
        p = doc[0]
        xref = p.get_images(full=True)[0][0]
        pix = pymupdf.Pixmap(doc, xref)
        if pix.n > 1:
            pix = pymupdf.Pixmap(pymupdf.csGRAY, pix)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        return (arr < 128).astype(np.uint8)


def _make_crop_png_b64(ink_full: np.ndarray, poly_px, pad_min: int = 130, max_dim: int = 960) -> str | None:
    H, W = ink_full.shape
    bx0, by0, bx1, by1 = poly_px.bounds
    bw, bh = bx1 - bx0, by1 - by0
    pad = max(pad_min, int(0.30 * max(bw, bh)))
    x0 = max(0, int(bx0 - pad))
    y0 = max(0, int(by0 - pad))
    x1 = min(W, int(bx1 + pad))
    y1 = min(H, int(by1 + pad))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    sub = ink_full[y0:y1, x0:x1]
    sc = min(1.0, max_dim / max(sub.shape))
    dw, dh = max(20, int(sub.shape[1] * sc)), max(20, int(sub.shape[0] * sc))
    gray = cv2.resize((1 - sub) * 255, (dw, dh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    overlay = vis.copy()

    ps = [poly_px] if poly_px.geom_type == "Polygon" else list(poly_px.geoms)
    for p in ps:
        arr = np.asarray(p.exterior.coords, dtype=np.float64)
        px = np.column_stack([(arr[:, 0] - x0) * sc, (arr[:, 1] - y0) * sc]).round().astype(np.int32)
        cv2.fillPoly(overlay, [px], (0, 255, 255))
        for hr in p.interiors:
            ha = np.asarray(hr.coords, dtype=np.float64)
            hx = np.column_stack([(ha[:, 0] - x0) * sc, (ha[:, 1] - y0) * sc]).round().astype(np.int32)
            cv2.fillPoly(overlay, [hx], (255, 255, 255))
    # Multiply-like translucent tint so black digits stay pitch-black!
    tinted = (vis.astype(np.float32) * 0.78 + overlay.astype(np.float32) * 0.22).astype(np.uint8)
    for p in ps:
        arr = np.asarray(p.exterior.coords, dtype=np.float64)
        px = np.column_stack([(arr[:, 0] - x0) * sc, (arr[:, 1] - y0) * sc]).round().astype(np.int32)
        cv2.polylines(tinted, [px], True, (255, 60, 0), 2)
    ok, buf = cv2.imencode(".png", tinted)
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _ask_vl(b64_png: str, map_num: str, calc_ac: float, candidate_lots: list[str]) -> dict:
    cand_txt = ", ".join(candidate_lots[:60]) if candidate_lots else "(none)"
    prompt = (
        f"This is a cropped Maine tax map (Hartland Map {map_num}). "
        f"ONE parcel is shaded light yellow with a thin blue border (approx {calc_ac:.2f} acres). "
        "Read the bold parcel LOT NUMBER printed INSIDE (or pointed to by a short leader line from) "
        "the yellow-shaded parcel. Ignore dimension numbers (feet like 200', 145's), road names, "
        "'TG' (Tree Growth), circled adjacent map numbers, and lot numbers labeled 'MAP X' for a "
        f"different map number than {map_num}. "
        f"Valid roll lot numbers near this size on Map {map_num}: [{cand_txt}]. "
        "If the yellow area is a road, water, swamp/river, empty/unlabeled, or clearly belongs to a different MAP number, "
        'return {"lot": null, "note": "reason"}. '
        "If the lot has a hook ('combines lot into an account') pointing to another lot number, note it in \"hook\". "
        'Answer ONLY with a JSON object: {"lot": "12-3" or null, "hook": null or "12", "note": ""}'
    )
    payload = {
        "model": LLM_MODEL,
        "temperature": 0,
        "max_tokens": 300,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
            ],
        }],
    }
    req = urllib.request.Request(
        LLM_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    for attempt in range(3):
        try:
            with _OPENER.open(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            txt = msg.get("content") or msg.get("reasoning_content") or ""
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            m = re.search(r"\{.*\}", txt, re.S)
            if not m:
                if attempt < 2:
                    continue
                return {"lot": None, "hook": None, "note": f"unparseable:{txt[:40]}"}
            obj = json.loads(m.group(0))
            return {
                "lot": _norm_lot(obj.get("lot")),
                "hook": _norm_lot(obj.get("hook")),
                "note": str(obj.get("note") or "")[:60],
            }
        except Exception as e:
            if attempt == 2:
                return {"lot": None, "hook": None, "note": f"err:{type(e).__name__}:{str(e)[:40]}"}
            time.sleep(1.5 * (attempt + 1))
    return {"lot": None, "hook": None, "note": "failed"}


def main():
    only_maps = set(sys.argv[1:]) if len(sys.argv) > 1 else None

    reg_path = os.path.join(C.WORK_DIR, "raster_reg.json")
    with open(reg_path) as f:
        reg = json.load(f)

    to_utm = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True).transform
    with open(C.CAD_POLYS_GEOJSON) as f:
        fc = json.load(f)
    fids = [ft["properties"]["fid"] for ft in fc["features"]]
    polys_utm = [shp_transform(to_utm, shape(ft["geometry"])) for ft in fc["features"]]

    # Track fids already labeled cleanly (in_roll) by vector sheets!
    with open(C.VECTOR_LABELS_JSON) as f:
        vl = json.load(f)
    vec_claimed = set()
    for m, d in vl.items():
        for lb in d["labels"]:
            if lb["fid"] is not None and lb["in_roll"]:
                vec_claimed.add(lb["fid"])

    with open(C.TAX_ROLL_JSON) as f:
        roll = json.load(f)
    roll_by_map = defaultdict(list)
    roll_by_pid = {}
    for r in roll:
        roll_by_map[r["map"]].append(r)
        roll_by_pid[r["parcelid"]] = r

    # Load existing resumable cache
    out = {}
    if os.path.exists(C.RASTER_LABELS_JSON):
        with open(C.RASTER_LABELS_JSON) as f:
            out = json.load(f)

    img_cache: dict[str, np.ndarray] = {}
    for key in ["4", "6", "8", "10", "2", "18", "19", "20", "23", "24", "25"]:
        if only_maps and key not in only_maps:
            continue
        meta = reg[key]
        fn = meta["file"]
        if fn not in img_cache:
            img_cache[fn] = _extract_1bit_image(os.path.join(C.DATA_DIR, fn))
        ink = img_cache[fn]
        H, W = ink.shape
        cx0, cy0, cx1, cy1 = meta["crop"][0] * W, meta["crop"][1] * H, meta["crop"][2] * W, meta["crop"][3] * H
        inv = meta["utm_to_px"]

        # Select candidate CAD polygons whose representative point falls inside this sheet's crop
        # and area >= 0.02 ac (skip tiny road triangles), and NOT already vector-claimed.
        # Note: for Map 24/25, crop cleanly separates left/right panels!
        # Also exclude polygons on the far border whose area > 0 and already in out with valid in_roll hit!
        sheet_out = out.setdefault(key, {})
        tasks = []
        for fid, g_utm in zip(fids, polys_utm):
            if fid in vec_claimed:
                continue
            ac = g_utm.area * C.ACRES_PER_M2
            if ac < 0.02:
                continue
            gp = affine_transform(g_utm, inv)
            rp = gp.representative_point()
            if not (cx0 + 15 <= rp.x <= cx1 - 15 and cy0 + 15 <= rp.y <= cy1 - 15):
                continue
            prev = sheet_out.get(str(fid))
            if prev is not None and not str(prev.get("note", "")).startswith(("err:", "unparseable:")):
                continue
            # Filter candidate roll lots by loose area ratio (0.15x .. 6.0x) so VLM sees compact list
            cands = []
            for r in roll_by_map[key]:
                ta = r["taxacres"]
                if ta is None or ta <= 0 or (0.15 <= ac / ta <= 6.0):
                    cands.append(r["lot"])
            cands.sort(key=lambda x: [int(p) if p.isdigit() else p for p in x.split("-")])
            tasks.append((fid, gp, ac, cands))

        if not tasks:
            print(f"Map {key:>2s}: 0 new tasks (cached={len(sheet_out)})")
            continue

        print(f"Map {key:>2s}: sending {len(tasks)} polygon crops to {LLM_MODEL} (conc={CONCURRENCY})...")
        t0 = time.time()

        def worker(item):
            fid, gp, ac, cands = item
            b64 = _make_crop_png_b64(ink, gp)
            if not b64:
                return fid, {"lot": None, "hook": None, "note": "empty_crop", "calc_ac": round(ac, 3)}
            ans = _ask_vl(b64, key, ac, cands)
            ans["calc_ac"] = round(ac, 3)
            if ans["lot"]:
                pid = f"{key}-{ans['lot']}"
                ans["parcelid"] = pid
                ans["in_roll"] = pid in roll_by_pid
                if ans["in_roll"]:
                    ta = roll_by_pid[pid]["taxacres"]
                    ans["tax_ac"] = ta
                    ans["area_ratio"] = round(ac / ta, 2) if (ta and ta > 0) else None
            return fid, ans

        with concurrent.futures.ThreadPoolExecutor(max_workers=CONCURRENCY) as ex:
            for fid, ans in ex.map(worker, tasks):
                sheet_out[str(fid)] = ans

        with open(C.RASTER_LABELS_JSON, "w") as f:
            json.dump(out, f, indent=2)

        n_hit = sum(1 for v in sheet_out.values() if v.get("in_roll"))
        good_ratio = sum(1 for v in sheet_out.values() if v.get("in_roll") and v.get("area_ratio") and 0.55 <= v["area_ratio"] <= 1.80)
        uniq_pids = len({v["parcelid"] for v in sheet_out.values() if v.get("in_roll")})
        print(
            f"  Map {key:>2s} done in {time.time()-t0:.1f}s: total={len(sheet_out)} "
            f"in_roll={n_hit} (uniq={uniq_pids}/{len(roll_by_map[key])}) good_ratio={good_ratio}"
        )


if __name__ == "__main__":
    main()
