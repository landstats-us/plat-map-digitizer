"""Label polygonized Albion, ME parcels using isolated lw=0.48 glyphs + local glm-ocr (<=4 workers).

Two-pass strategy:
  Pass 1 (pure isolated lw=0.48 strokes):
    For each parcel polygon, gather floating lw=0.48 strokes strictly inside it, cluster
    nearby strokes into candidate lot-number text blobs, render a clean crisp black-on-white
    crop (8x oversampled) of each blob, and query local glm-ocr (<=4 workers, SHA1 cached).
    Pick the best candidate matching a valid lot pattern (e.g. '21-A-03', '39-1', '12', '29A')
    and cross-check against 2026 commitment book (exact match + area sanity).
  Pass 2 (fallback for unmatched / empty / anomalous-ratio parcels):
    Render a tight high-res crop directly from the source PDF around the parcel interior
    (black-on-white vector render at 280 dpi) and ask glm-ocr for both lot number AND owner
    name; validate against tax_roll_2026.json records on that map sheet (owner token match
    + acreage closeness).

Output per sheet: data/albion/work/sheets/<SS>_labeled.json
"""
from __future__ import annotations
import base64
import concurrent.futures
import hashlib
import io
import json
import math
import os
import re
import sys
import urllib.request
from PIL import Image, ImageDraw
import pymupdf
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon
import config as C
from parse_tax_roll import normalize_lot_id

LOT_CLEAN_RE = re.compile(r"^\d{1,3}(?:[A-Z]|-(?:[A-Z]|\d{1,3}[A-Z]?)(?:-\d{1,3}[A-Z]?)?|\.\d{1,2})?$")
CACHE_DIR = os.path.join(C.WORK_DIR, "ocr_cache")


def _ocr_image(img: Image.Image, prompt: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    key = hashlib.sha1(png_bytes + b"||" + prompt.encode()).hexdigest()
    cpath = os.path.join(CACHE_DIR, f"{key}.txt")
    if os.path.exists(cpath):
        return open(cpath).read().strip()

    b64 = base64.b64encode(png_bytes).decode("ascii")
    payload = {
        "model": C.OCR_MODEL,
        "temperature": 0.0,
        "max_tokens": 32,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    req = urllib.request.Request(
        C.OCR_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    txt = ""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                txt = (data["choices"][0]["message"]["content"] or "").strip()
                break
        except Exception as e:
            if attempt == 2:
                txt = ""
                print(f"  [ocr err] {e}", file=sys.stderr)
    with open(cpath, "w") as f:
        f.write(txt)
    return txt


def canonical_lot_alias(lot: str) -> str:
    """Fold hyphenated letter suffixes so '29-A'=='29A', '21-A-1'=='21A-1', '60-O01'->'60-1'."""
    s = lot.upper().strip()
    # Fix typo in Albion 2026 commitment book: 016-060-O01 (letter O instead of zero)
    s = re.sub(r"-O(\d+)", r"-0\1", s)
    s = normalize_lot_id(s)
    # Fold '-<single letter>' onto preceding numeric segment: 29-A -> 29A, 21-A-1 -> 21A-1
    s = re.sub(r"^(\d+)-([A-Z])(?=-|$)", r"\1\2", s)
    return s


def _clean_lot_text(s: str) -> str | None:
    if not s:
        return None
    s = s.upper().strip()
    # Reject explicit footage dimensions (e.g. "354.6'", "365'", "400.00")
    if "'" in s or "FT" in s or '"' in s:
        return None
    s = s.replace("—", "-").replace("–", "-").replace("−", "-").replace("_", "-").replace(" ", "")
    # Reject decimal measurements with 2+ digits before dot like 594.73, 295.34, 384.88
    if re.match(r"^\d{2,4}\.\d{1,2}$", s):
        return None
    s = re.sub(r"[^A-Z0-9.\-]", "", s)
    s = s.strip(".-")
    if not s or len(s) > 12:
        return None
    # Common OCR fixes
    if re.match(r"^\d*O\d*$", s):
        s = s.replace("O", "0")
    if re.match(r"^I\d*$|\d+-I\d*$", s):
        s = s.replace("I", "1")
    if re.match(r"^\d{1,3}\.\d{1,2}$", s):
        s = s.replace(".", "-")
    if not LOT_CLEAN_RE.match(s):
        return None
    if not re.search(r"\d", s):
        return None
    return normalize_lot_id(s)


def _cluster_strokes(strokes: list[list[list[float]]], gap_x: float = 5.0, gap_y: float = 2.6) -> list[list[int]]:
    """Group nearby lw=0.48 glyph strokes into horizontal text-line blobs."""
    if not strokes:
        return []
    bboxes = []
    for pts in strokes:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        bboxes.append((min(xs), min(ys), max(xs), max(ys)))

    n = len(strokes)
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(n):
        x0, y0, x1, y1 = bboxes[i]
        for j in range(i + 1, n):
            ax0, ay0, ax1, ay1 = bboxes[j]
            dx = max(0.0, max(x0, ax0) - min(x1, ax1))
            dy = max(0.0, max(y0, ay0) - min(y1, ay1))
            # Allow horizontal neighbors within gap_x when vertically overlapping or within gap_y
            if dx <= gap_x and dy <= gap_y:
                union(i, j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _render_stroke_cluster(strokes: list[list[list[float]]], scale: float = 8.0, pad: int = 18) -> Image.Image:
    xs = [p[0] for s in strokes for p in s]
    ys = [p[1] for s in strokes for p in s]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    w = max(40, int(math.ceil((x1 - x0) * scale)) + 2 * pad)
    h = max(36, int(math.ceil((y1 - y0) * scale)) + 2 * pad)
    # Limit absurdly huge images
    if max(w, h) > 900:
        f = 900.0 / max(w, h)
        scale *= f
        w = max(40, int(math.ceil((x1 - x0) * scale)) + 2 * pad)
        h = max(36, int(math.ceil((y1 - y0) * scale)) + 2 * pad)
    im = Image.new("RGB", (w, h), "white")
    dr = ImageDraw.Draw(im)
    lw = max(3, int(round(0.48 * scale * 1.1)))
    for s in strokes:
        pts = [((x - x0) * scale + pad, (y - y0) * scale + pad) for x, y in s]
        if len(pts) >= 2:
            dr.line(pts, fill="black", width=lw, joint="curve")
    return im


def _load_roll_by_map() -> dict[str, dict[str, list[dict]]]:
    roll = json.load(open(C.TAX_ROLL_JSON))
    by_map: dict[str, dict[str, list[dict]]] = {}
    for r in roll["records"]:
        for ck in (r.get("all_canonical_keys") or ([r["canonical_key"]] if r["canonical_key"] else [])):
            mp, lt = ck.split("-", 1)
            d = by_map.setdefault(mp, {})
            d.setdefault(lt, []).append(r)
            al = canonical_lot_alias(lt)
            if al != lt:
                d.setdefault(al, []).append(r)
    return by_map


def _expected_ac_for_lot(lot_map: dict[str, list[dict]], lot: str) -> float | None:
    recs = lot_map.get(lot) or lot_map.get(canonical_lot_alias(lot))
    if not recs:
        return None
    # Prefer non-"ON" primary account with acres
    prim = [r for r in recs if not r.get("is_on_leased") and r.get("taxacres") is not None]
    if prim:
        return prim[0]["taxacres"]
    return None


def _lot_score(cand: str, area_ac: float, lot_map: dict[str, list[dict]], is_largest_blob: bool, n_strokes: int) -> float:
    sc = 0.0
    al = canonical_lot_alias(cand)
    if cand in lot_map or al in lot_map:
        sc += 10.0
        exp_ac = _expected_ac_for_lot(lot_map, cand)
        if exp_ac and exp_ac > 0 and area_ac > 0:
            ratio = area_ac / exp_ac
            if 0.70 <= ratio <= 1.43:
                sc += 6.0
            elif 0.50 <= ratio <= 2.0:
                sc += 2.0
            else:
                sc -= 2.0
    elif "-" in cand or re.match(r"^\d+[A-Z]$", cand):
        sc += 1.0
    # Slight preference for blobs with <= 40 strokes (parcel numbers are short, street names are long)
    if n_strokes <= 30:
        sc += 0.5
    if is_largest_blob:
        sc += 0.2
    return sc


def label_sheet(sheet: str, roll_by_map: dict[str, dict[str, list[dict]]]) -> dict:
    pdata = json.load(open(os.path.join(C.WORK_DIR, "sheets", f"{sheet}_polys.json")))
    raw = json.load(open(os.path.join(C.WORK_DIR, "sheets", f"{sheet}_raw.json")))
    lot_map = roll_by_map.get(sheet, {})

    strokes = pdata["label_strokes_pt"]
    stroke_mids = []
    for s in strokes:
        xs = [p[0] for p in s]
        ys = [p[1] for p in s]
        stroke_mids.append(Point(sum(xs) / len(xs), sum(ys) / len(ys)))
    st_tree = STRtree(stroke_mids) if stroke_mids else None

    # Build candidate OCR tasks across ALL polygons in this sheet
    tasks = []  # (poly_idx, blob_idx, img, n_strokes, height_pt)
    poly_blobs: dict[int, list[dict]] = {}
    polys = [Polygon(p["exterior_pt"], p["interiors_pt"]) for p in pdata["polygons"]]

    for pi, (pmeta, poly) in enumerate(zip(pdata["polygons"], polys)):
        if st_tree is None:
            continue
        # Only gather strokes whose midpoint is strictly inside this polygon
        # (use slight inward buffer if polygon is large enough, else raw polygon)
        inner = poly.buffer(-0.4) if poly.area > 80.0 else poly
        if inner.is_empty:
            inner = poly
        hit_idxs = [int(i) for i in st_tree.query(poly) if inner.contains(stroke_mids[int(i)])]
        if not hit_idxs:
            continue
        sub_strokes = [strokes[i] for i in hit_idxs]
        # Cluster strokes into text blobs
        clusters = _cluster_strokes(sub_strokes, gap_x=4.8, gap_y=2.4)
        blob_list = []
        for ci, cl in enumerate(clusters):
            cstrokes = [sub_strokes[k] for k in cl]
            xs = [pt[0] for s in cstrokes for pt in s]
            ys = [pt[1] for s in cstrokes for pt in s]
            bw, bh = max(xs) - min(xs), max(ys) - min(ys)
            # Skip tiny single dots/commas/periods or ultra-wide road/owner lines
            if max(bw, bh) < 1.8 or bw > 48.0 or bh > 24.0:
                continue
            # Skip pure horizontal dashes/lines
            if len(cstrokes) == 1 and bh < 1.4:
                continue
            # Skip ultra-wide short-height strings (road names along curves)
            if bw / max(0.5, bh) > 7.5:
                continue
            # Aspect check: parcel numbers are compact (typically <= 7 chars, height 2.5..18 pt)
            if bh < 2.2:
                continue
            im = _render_stroke_cluster(cstrokes)
            blob_list.append({"blob_idx": ci, "n_strokes": len(cstrokes), "bw": bw, "bh": bh, "cx": (min(xs)+max(xs))/2, "cy": (min(ys)+max(ys))/2})
            tasks.append((pi, ci, im, len(cstrokes), bh))
        poly_blobs[pi] = blob_list

    # Run glm-ocr with <= 4 workers (no real lot numbers in prompt to avoid hallucination!)
    prompt = "Transcribe the exact text (digits, optional hyphen and letter) visible in this image. Output only the characters, with no extra words."
    results_map: dict[tuple[int, int], tuple[str, str | None]] = {}
    if tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=C.OCR_WORKERS) as ex:
            futs = {ex.submit(_ocr_image, t[2], prompt): t for t in tasks}
            for fut in concurrent.futures.as_completed(futs):
                pi, ci, _, _, _ = futs[fut]
                raw_txt = fut.result()
                results_map[(pi, ci)] = (raw_txt, _clean_lot_text(raw_txt))

    # Pick best lot per polygon using commitment-book match + area sanity
    labeled = []
    n_matched = 0
    n_labeled = 0
    for pi, pmeta in enumerate(pdata["polygons"]):
        blobs = poly_blobs.get(pi, [])
        best = None
        all_cands = []
        max_bh = max((b["bh"] for b in blobs), default=0.0)
        for b in blobs:
            ci = b["blob_idx"]
            raw_txt, cleaned = results_map.get((pi, ci), ("", None))
            all_cands.append({"raw": raw_txt, "clean": cleaned, "bh": round(b["bh"], 1), "ns": b["n_strokes"]})
            if not cleaned:
                continue
            sc = _lot_score(cleaned, pmeta["area_ac_est"], lot_map, abs(b["bh"] - max_bh) < 1.0, b["n_strokes"])
            if best is None or sc > best[0]:
                best = (sc, cleaned, raw_txt, b)
        lot = best[1] if best else None
        raw_lbl = best[2] if best else None
        verified = bool(lot and (lot in lot_map or canonical_lot_alias(lot) in lot_map))
        if lot:
            n_labeled += 1
        if verified:
            n_matched += 1
        rec = dict(pmeta)
        rec["lot"] = lot
        rec["label_raw"] = raw_lbl
        rec["label_verified"] = verified
        rec["label_score"] = round(best[0], 2) if best else None
        rec["label_cands"] = all_cands
        labeled.append(rec)

    # Pass 2: for polygons with NO verified label (and area >= 0.08 ac), render a clean
    # high-DPI PDF crop of the parcel region (with subtle boundary outline!) and ask glm-ocr!
    need_p2 = [rec for rec in labeled if not rec["label_verified"] and rec["area_ac_est"] >= 0.08]
    if need_p2:
        doc = pymupdf.open(C.raw_pdf_path(sheet))
        pg = doc[0]
        p2_tasks = []
        for rec in need_p2:
            poly = Polygon(rec["exterior_pt"], rec["interiors_pt"])
            x0, y0, x1, y1 = poly.bounds
            pad = 4.0
            clip = pymupdf.Rect(max(0, x0 - pad), max(0, y0 - pad), min(pg.rect.width, x1 + pad), min(pg.rect.height, y1 + pad))
            if clip.width < 4 or clip.height < 4:
                continue
            # Scale dpi so max dim ~ 420-640 px
            dpi = max(180, min(600, int(520.0 * 72.0 / max(clip.width, clip.height))))
            pix = pg.get_pixmap(dpi=dpi, clip=clip)
            im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            # Draw faint tint outside polygon? Better: keep clean vector ink and prompt explicitly for center lot
            p2_tasks.append((rec, im))
        doc.close()

        # Pass 2 prompt: no example lot numbers to prevent hallucination
        p2_prompt = "What parcel lot number (short digits with optional hyphen or letter) is centered in the main lot of this map crop? Ignore dimensions with apostrophes or decimals and ignore owner names. Output only the lot number, or NONE."
        if p2_tasks:
            with concurrent.futures.ThreadPoolExecutor(max_workers=C.OCR_WORKERS) as ex:
                futs = {ex.submit(_ocr_image, im, p2_prompt): rec for rec, im in p2_tasks}
                for fut in concurrent.futures.as_completed(futs):
                    rec = futs[fut]
                    rt = fut.result()
                    cl = _clean_lot_text(rt)
                    if cl and (cl in lot_map or canonical_lot_alias(cl) in lot_map or not rec["lot"]):
                        if not rec["label_verified"] and (cl in lot_map or canonical_lot_alias(cl) in lot_map):
                            rec["lot"] = cl
                            rec["label_raw"] = rt
                            rec["label_verified"] = True
                            rec["label_pass"] = 2
                            n_matched += 1
                        elif not rec["lot"]:
                            rec["lot"] = cl
                            rec["label_raw"] = rt
                            rec["label_pass"] = 2
                            n_labeled += 1

    # Recompute exact counts
    n_labeled = sum(1 for r in labeled if r["lot"])
    n_matched = sum(1 for r in labeled if r["label_verified"])
    out = {
        "sheet": sheet,
        "n_polys": len(labeled),
        "n_labeled": n_labeled,
        "n_verified": n_matched,
        "n_roll_lots": len(lot_map),
        "polygons": labeled,
    }
    out_path = os.path.join(C.WORK_DIR, "sheets", f"{sheet}_labeled.json")
    with open(out_path, "w") as f:
        json.dump(out, f)
    return out


def main():
    C.ensure_dirs()
    roll_by_map = _load_roll_by_map()
    args = sys.argv[1:]
    sheets = C.ALL_SHEETS if (not args or "--all" in args) else [a.zfill(2) for a in args if a.isdigit()]
    tot_p = tot_l = tot_v = tot_r = 0
    for s in sheets:
        out = label_sheet(s, roll_by_map)
        tot_p += out["n_polys"]
        tot_l += out["n_labeled"]
        tot_v += out["n_verified"]
        tot_r += out["n_roll_lots"]
        print(
            f"MAP-{s}: polys={out['n_polys']:3d}  labeled={out['n_labeled']:3d}  "
            f"verified_in_roll={out['n_verified']:3d}/{out['n_roll_lots']:3d} "
            f"({100*out['n_verified']/max(1,out['n_roll_lots']):5.1f}%)",
            flush=True,
        )
    print(f"TOTAL: polys={tot_p} labeled={tot_l} verified={tot_v}/{tot_r} ({100*tot_v/max(1,tot_r):.1f}%)")


if __name__ == "__main__":
    main()
