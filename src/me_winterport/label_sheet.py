"""Extract red parcel numbers from Winterport, ME AutoCAD vector PDFs and assign
them to the extracted vector parcel polygons.

Because Aerial Survey & Photo (2023) draws ALL parcel numbers in pure red
(color=(1,0,0), w=0.48), horizontally oriented, we can isolate the red vector
layer (dropping long red road/border lines & north arrow & scale bar), render
it at high resolution as crisp black-on-white text, cluster into word blobs,
run Tesseract with a digit/lot whitelist, and cross-validate against the
reconciled commitment book (`{sheet}.expected_roll.json`).
"""
from __future__ import annotations
import argparse
import json
import math
import os
import re
import subprocess
from collections import Counter, defaultdict
import cv2
import numpy as np
import pymupdf
from shapely.geometry import Polygon, Point
from shapely import STRtree
import config as C
import extract_sheet as ES


LOT_CLEAN_RE = re.compile(r"^(\d{1,4})(?:[.\-](\d{1,3}))?([A-Z]{0,2})$")


def _norm_ocr_lot(raw: str) -> str | None:
    s = raw.strip().upper().replace(" ", "").replace(",", ".").replace("_", "-")
    # Common single-char OCR confusions on clean CAD digits
    s = s.replace("O", "0").replace("l", "1").replace("I", "1")
    # Remove stray leading/trailing punctuation
    s = s.strip(".-:/|")
    m = LOT_CLEAN_RE.match(s)
    if not m:
        return None
    num = str(int(m.group(1)))
    sub = m.group(2)
    suf = m.group(3)
    if suf and suf not in ("A", "B", "C", "D", "E", "TG", "ON", "FM", "T"):
        return None
    if sub is not None:
        return f"{num}.{int(sub)}{suf}"
    return f"{num}{suf}"


def _build_roll_lookup(sheet: str) -> dict:
    """Map possible printed map label strings -> canonical roll lot entry list."""
    p = os.path.join(C.WORK_DIR, f"{sheet}.expected_roll.json")
    if not os.path.exists(p):
        return {}
    exp = json.load(open(p))
    lut = defaultdict(list)
    for lot_norm, recs in exp["lots"].items():
        # Exact canonical (e.g. "12", "133-4", "87A")
        lut[lot_norm.upper()].append((lot_norm, recs))
        # Dot form ("133.4") for dash sublots
        if "-" in lot_norm:
            lut[lot_norm.replace("-", ".").upper()].append((lot_norm, recs))
        for r in recs:
            dl = r.get("dot_lot")
            if dl:
                lut[dl.upper()].append((lot_norm, recs))
            # Also try zero-padded? No, printed map numbers have no leading zeros.
    return lut


def _render_red_glyph_mask(pdf_path: str, scale: float = 4.0) -> tuple[np.ndarray, float, float, dict | None]:
    """Render ONLY compact pure-red vector strokes (parcel numbers) to a binary mask
    (255 = ink, 0 = background) at `scale` px/pt (4.0 => 288 dpi)."""
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    rot = pg.rotation_matrix
    pw, ph = pg.rect.width, pg.rect.height
    north = ES._detect_north_arrow(pg)

    W, H = int(math.ceil(pw * scale)), int(math.ceil(ph * scale))
    mask = np.zeros((H, W), dtype=np.uint8)

    # First collect all compact red glyph drawings
    for d in pg.get_drawings():
        if ES._color_kind(d.get("color")) != "red":
            continue
        w = float(d.get("width") or 0.0)
        if w > 0.65:
            continue
        r = d["rect"] * rot
        if ES._in_margin_or_title(r, pw, ph):
            continue
        if north is not None:
            nb = north["bbox"]
            if r.x0 >= nb[0] and r.y0 >= nb[1] and r.x1 <= nb[2] and r.y1 <= nb[3]:
                continue
        # Exclude long horizontal/diagonal lines (road borders, scale ticks)
        if max(r.width, r.height) > 30:
            continue
        segs = ES._extract_items_as_segs(d.get("items") or [], rot)
        # Skip single straight lines longer than 10 pt (leader lines / pointers)
        if len(segs) == 1:
            a, b = segs[0]
            if math.hypot(b[0] - a[0], b[1] - a[1]) > 10.5:
                continue
        thickness = max(1, int(round(max(0.45, w) * scale * 1.15)))
        for a, b in segs:
            p1 = (int(round(a[0] * scale)), int(round(a[1] * scale)))
            p2 = (int(round(b[0] * scale)), int(round(b[1] * scale)))
            cv2.line(mask, p1, p2, 255, thickness, cv2.LINE_AA)

    return mask, pw, ph, north


def _extract_label_crops(mask: np.ndarray, scale: float, is_urban: bool) -> list[dict]:
    """Group individual red digit strokes into compact horizontal label crops."""
    # Dilate horizontally to join digits of a single lot number ("133.4", "211.2"),
    # barely vertically so stacked lines stay separate!
    kx = int(round((2.6 if is_urban else 2.0) * scale))
    ky = int(round((0.6 if is_urban else 0.5) * scale))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, kx), max(2, ky)))
    dil = cv2.dilate((mask > 80).astype(np.uint8) * 255, kernel, iterations=1)

    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(dil, connectivity=8)
    crops = []
    # Height of real AutoCAD parcel numbers in PDF points:
    #   rural: ~3.5-8.5 pt; urban: ~5.5-14 pt
    min_h_pt = 2.6 if not is_urban else 3.2
    max_h_pt = 12.0 if not is_urban else 18.0
    max_w_pt = 34.0 if not is_urban else 42.0

    for i in range(1, n_lbl):
        x, y, w, h, area = stats[i]
        w_pt, h_pt = w / scale, h / scale
        if h_pt < min_h_pt or h_pt > max_h_pt:
            continue
        if w_pt < 1.2 or w_pt > max_w_pt:
            continue
        # Reject super-wide flat strings (road names)
        if w_pt / max(0.1, h_pt) > 5.8:
            continue
        # Tight crop of ORIGINAL un-dilated mask with white padding
        pad = int(round(1.8 * scale))
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(mask.shape[1], x + w + pad)
        y1 = min(mask.shape[0], y + h + pad)
        crop = mask[y0:y1, x0:x1]
        # Skip nearly empty blobs
        if int((crop > 80).sum()) < 10:
            continue
        # Also skip diagonal rotated text (road name fragments):
        # check pixel bounding box orientation via moments? Easy: keep all compact ones, OCR filters words!
        cx_pt = (x + w / 2.0) / scale
        cy_pt = (y + h / 2.0) / scale
        crops.append({
            "cx": round(cx_pt, 2),
            "cy": round(cy_pt, 2),
            "bbox_pt": [round(x0 / scale, 2), round(y0 / scale, 2), round(x1 / scale, 2), round(y1 / scale, 2)],
            "h_pt": round(h_pt, 2),
            "w_pt": round(w_pt, 2),
            "crop": crop,
        })
    return crops


import base64
import urllib.request
from concurrent.futures import ThreadPoolExecutor

OCR_URL = os.environ.get("OCR_URL", "http://localhost:8000/v1/chat/completions")
OCR_MODEL = os.environ.get("OCR_MODEL", "glm-ocr")
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_OCR_PROMPT = "Text Recognition:\nPreserve spaces and line breaks."


def _ocr_crop_glm(crop_mask: np.ndarray) -> tuple[str, float]:
    """Run local glm-ocr on a single pure-red vector mask crop (black text on white bg)."""
    h, w = crop_mask.shape
    zoom = max(1.5, 48.0 / max(8.0, h))
    resized = cv2.resize(crop_mask, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    inv = 255 - resized
    inv = cv2.copyMakeBorder(inv, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
    _, bw = cv2.threshold(inv, 180, 255, cv2.THRESH_BINARY)
    ok, buf = cv2.imencode(".png", bw)
    if not ok:
        return "", 0.0
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    payload = {
        "model": OCR_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _OCR_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        "max_tokens": 24,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        OCR_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with _OPENER.open(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        txt = (data["choices"][0]["message"]["content"] or "").strip()
        # Strip occasional markdown / latex wrappers
        txt = re.sub(r"[`$\\]", "", txt).replace("\n", " ").strip()
        return txt, 90.0 if txt else 0.0
    except Exception:
        return "", 0.0


def _ocr_crops_montage(crops: list[dict], batch_size: int = 40) -> list[tuple[str, float]]:
    """Run local glm-ocr concurrently on pure-red vector crops."""
    def _work(c):
        return _ocr_crop_glm(c["crop"])

    with ThreadPoolExecutor(max_workers=24) as ex:
        return list(ex.map(_work, crops))


def label_sheet(sheet: str, scale: float = 4.0):
    info = C.SHEETS[sheet]
    is_urban = info["kind"] == "urban"
    raw_path = os.path.join(C.WORK_DIR, f"{sheet}.raw_polys.json")
    raw = json.load(open(raw_path))
    polys = [Polygon(p["rings"][0], p["rings"][1:]) for p in raw["parcels"]]
    tree = STRtree(polys)
    roll_lut = _build_roll_lookup(sheet)

    mask, pw, ph, north = _render_red_glyph_mask(C.pdf_path(sheet), scale=scale)
    crops = _extract_label_crops(mask, scale=scale, is_urban=is_urban)
    ocr_res = _ocr_crops_montage(crops)

    labels = []
    for c, (txt, conf) in zip(crops, ocr_res):
        norm = _norm_ocr_lot(txt)
        if not norm:
            continue
        # Reject single-digit tiny artifacts with low confidence
        if len(norm) == 1 and conf < 40:
            continue
        in_roll = norm in roll_lut or norm.replace(".", "-") in roll_lut
        # Filter obviously bogus long numbers that aren't in the roll (e.g. "2023")
        if not in_roll and re.match(r"^\d+$", norm) and int(norm) > 500:
            continue
        labels.append({
            "cx": c["cx"],
            "cy": c["cy"],
            "bbox_pt": c["bbox_pt"],
            "ocr_raw": txt,
            "lot_norm": norm,
            "conf": round(conf, 1),
            "in_roll": in_roll,
        })

    # Assign labels to containing polygons
    poly_cands = defaultdict(list)
    unassigned = []
    for lbl in labels:
        pt = Point(lbl["cx"], lbl["cy"])
        hits = [int(i) for i in tree.query(pt) if polys[int(i)].contains(pt)]
        if hits:
            # Prefer smallest containing polygon (handles nested lots!)
            best_i = min(hits, key=lambda i: polys[i].area)
            poly_cands[best_i].append(lbl)
        else:
            unassigned.append(lbl)

    # For each polygon with candidates, pick the best lot label (roll match > confidence > compact)
    assigned = {}
    used_lots = Counter()
    for pi, cands in poly_cands.items():
        # Sort: in_roll first, then conf descending, then preferring dotted/numeric
        cands.sort(key=lambda l: (1 if l["in_roll"] else 0, l["conf"], 1 if "." in l["lot_norm"] else 0), reverse=True)
        best = cands[0]
        assigned[pi] = best
        used_lots[best["lot_norm"]] += 1

    # Second pass: for unassigned polygons that have a nearby unassigned in-roll label (e.g. tiny lot with leader line!)
    for lbl in unassigned:
        if not lbl["in_roll"]:
            continue
        if lbl["lot_norm"] in used_lots:
            continue
        pt = Point(lbl["cx"], lbl["cy"])
        best_pi = None
        best_d = 18.0 if is_urban else 12.0
        for ci in tree.query(pt.buffer(best_d)):
            ci = int(ci)
            if ci in assigned:
                continue
            d = polys[ci].distance(pt)
            if d < best_d:
                best_d = d
                best_pi = ci
        if best_pi is not None:
            assigned[best_pi] = {**lbl, "via_leader": True}
            used_lots[lbl["lot_norm"]] += 1

    # Compute summary stats and write annotated QA PNG
    n_labeled = len(assigned)
    n_in_roll = sum(1 for v in assigned.values() if v["in_roll"])
    n_total = len(polys)

    # Save labeled JSON
    out_parcels = []
    for i, p in enumerate(raw["parcels"]):
        lbl = assigned.get(i)
        out_p = dict(p)
        if lbl:
            canon = None
            if lbl["lot_norm"] in roll_lut:
                canon = roll_lut[lbl["lot_norm"]][0][0]
            elif lbl["lot_norm"].replace(".", "-") in roll_lut:
                canon = roll_lut[lbl["lot_norm"].replace(".", "-")][0][0]
            out_p["lot_ocr"] = lbl["lot_norm"]
            out_p["lot_raw"] = lbl["ocr_raw"]
            out_p["lot_conf"] = lbl["conf"]
            out_p["lot_in_roll"] = lbl["in_roll"]
            out_p["lot_canon"] = canon or lbl["lot_norm"].replace(".", "-")
            out_p["lot_via_leader"] = bool(lbl.get("via_leader", False))
        else:
            out_p["lot_ocr"] = None
            out_p["lot_canon"] = None
            out_p["lot_in_roll"] = False
        out_parcels.append(out_p)

    out_path = os.path.join(C.WORK_DIR, f"{sheet}.labeled.json")
    with open(out_path, "w") as f:
        json.dump({
            "sheet": sheet,
            "map_code": raw["map_code"],
            "kind": raw["kind"],
            "ft_per_pt": raw["ft_per_pt"],
            "m_per_pt": raw["m_per_pt"],
            "north_arrow": raw["north_arrow"],
            "counts": {
                "polys": n_total,
                "labeled": n_labeled,
                "in_roll": n_in_roll,
                "expected_roll": raw["counts"]["expected_roll_lots"],
                "raw_crops": len(crops),
                "parsed_labels": len(labels),
            },
            "town_lines": raw["town_lines"],
            "road_lines": raw["road_lines"],
            "water_lines": raw["water_lines"],
            "gray_lines": raw["gray_lines"],
            "parcels": out_parcels,
        }, f)

    # Render QA label overlay
    doc = pymupdf.open(C.pdf_path(sheet))
    pg = doc[0]
    qa_sc = 2.0
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(qa_sc, qa_sc))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    overlay = img.copy()
    for p in out_parcels:
        pts = np.array([[x * qa_sc, y * qa_sc] for x, y in p["rings"][0]], dtype=np.int32)
        if p["lot_in_roll"]:
            col = (110, 210, 110)   # green = verified in roll!
        elif p["lot_ocr"]:
            col = (90, 200, 255)    # yellow = OCR'd, not in roll
        else:
            col = (120, 120, 240)   # red = unlabeled
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(img, [pts], True, (120, 40, 0), 1)
    blended = cv2.addWeighted(overlay, 0.28, img, 0.72, 0)
    for p in out_parcels:
        if p["lot_canon"]:
            cx, cy = int(p["rep_pt"][0] * qa_sc), int(p["rep_pt"][1] * qa_sc)
            txt = p["lot_canon"]
            cv2.putText(blended, txt, (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 180), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(C.QA_DIR, f"{sheet}_labeled.png"), blended)

    print(
        f"{sheet}: labeled={n_labeled:3d}/{n_total:3d} ({100*n_labeled/max(1,n_total):4.1f}%) "
        f"in_roll={n_in_roll:3d} / roll={raw['counts']['expected_roll_lots']:3d} "
        f"(crops={len(crops):3d} parsed={len(labels):3d})"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sheets", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--scale", type=float, default=4.0)
    args = ap.parse_args()
    targets = C.ALL_SHEETS if args.all else [s.upper() for s in args.sheets]
    for s in targets:
        label_sheet(s, scale=args.scale)


if __name__ == "__main__":
    main()
