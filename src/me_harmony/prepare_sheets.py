"""Extract full-res 1-bit/grayscale rasters from Harmony PDFs, split multi-map sheets & insets,
mask out legends/titles/north-arrows/neighbor labels, and measure each sheet's north-arrow angle.

Outputs:
  * data/harmony/sheets/index.png
  * data/harmony/sheets/map_<id>.png         (raw cropped full-res grayscale)
  * data/harmony/sheets/map_<id>_clean.png   (with border/legend/title/arrow/inset masked white)
  * data/harmony/sheets/manifest.json
"""
from __future__ import annotations
import json
import math
import os
import cv2
import numpy as np
import pymupdf
from PIL import Image
import config as C


def extract_pdf_gray(pdf_path: str) -> np.ndarray:
    doc = pymupdf.open(pdf_path)
    pg = doc[0]
    xref = pg.get_images(full=True)[0][0]
    pix = pymupdf.Pixmap(doc, xref)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
    doc.close()
    # Ensure white background (> 127) and dark ink (< 127)
    if arr.mean() < 127:
        arr = 255 - arr
    return arr


def measure_north_arrow(gray: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> dict:
    """Measure the CW tilt angle (degrees from straight up) of the drafted north arrow shaft."""
    h, w = gray.shape
    if roi is None:
        # Check typical top-left or bottom-left quadrant (on Map 4 it's bottom-left; Map 17 it's middle!)
        candidates = [
            (0, 0, int(w * 0.25), int(h * 0.40)),
            (0, int(h * 0.50), int(w * 0.22), int(h * 0.90)),
            (int(w * 0.35), int(h * 0.30), int(w * 0.55), int(h * 0.65)),
        ]
    else:
        candidates = [roi]

    best = {"angle_cw_deg": None, "length_px": 0, "bbox": None}
    for x0, y0, x1, y1 in candidates:
        sub = (gray[y0:y1, x0:x1] < 128).astype(np.uint8)
        # Keep connected components large enough to be the north arrow
        num, labels, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
        for i in range(1, num):
            x, y, bw, bh, area = stats[i]
            # Tall, slender, high-aspect shape (~500..2200 px tall, aspect >= 3)
            if bh < 450 or bh > 2800 or bw > 600 or bh / max(bw, 1) < 2.2:
                continue
            if area < 1500:
                continue
            comp = (labels == i).astype(np.uint8)
            # Fit PCA / minAreaRect or HoughLinesP to find dominant shaft angle
            ys, xs = np.where(comp > 0)
            pts = np.column_stack([xs, ys]).astype(np.float32)
            # Use endpoints of top-20% and bottom-20% centroids to get exact shaft angle
            top_cut = ys.min() + 0.15 * (ys.max() - ys.min())
            bot_cut = ys.max() - 0.15 * (ys.max() - ys.min())
            tx = xs[ys <= top_cut].mean()
            ty = ys[ys <= top_cut].mean()
            bx = xs[ys >= bot_cut].mean()
            by = ys[ys >= bot_cut].mean()
            # Vector pointing UP (from bottom to top)
            dx = tx - bx
            dy = by - ty  # positive upward
            ang_cw = math.degrees(math.atan2(dx, dy))
            # Refine with median angle of Hough lines inside component
            lines = cv2.HoughLinesP(comp * 255, 1, np.pi / 720, 120, minLineLength=300, maxLineGap=25)
            h_angs = []
            if lines is not None:
                for lx0, ly0, lx1, ly1 in lines[:, 0]:
                    if ly1 > ly0:
                        lx0, ly0, lx1, ly1 = lx1, ly1, lx0, ly0
                    dx2 = lx1 - lx0
                    dy2 = ly0 - ly1
                    if dy2 > 0:
                        a2 = math.degrees(math.atan2(dx2, dy2))
                        if abs(a2 - ang_cw) < 5.0:
                            h_angs.append(a2)
            if h_angs:
                ang_cw = float(np.median(h_angs))
            length = math.hypot(bx - tx, by - ty)
            if length > best["length_px"] and abs(ang_cw) < 30.0:
                best = {
                    "angle_cw_deg": round(ang_cw, 3),
                    "length_px": round(length, 1),
                    "bbox": [int(x0 + x), int(y0 + y), int(x0 + x + bw), int(y0 + y + bh)],
                }
    return best


def mask_non_map(gray: np.ndarray, sheet_id: str, arrow_bbox=None) -> np.ndarray:
    """Return a copy of sheet grayscale with outer frame, title block, legend, north arrow,
    and any inset box masked to white (255)."""
    out = gray.copy()
    h, w = out.shape

    # Remove outer printed page neatline frame on full-page sheets without touching map interior
    if sheet_id not in ("6", "11", "16", "17", "10_inset", "17_inset"):
        ink = (out < 128)
        rs = ink.sum(axis=1)
        cs = ink.sum(axis=0)
        # Top/bottom frame lines (within outer 350 px)
        top = np.where(rs[:350] > w * 0.45)[0]
        if len(top):
            out[:int(top.max()) + 18, :] = 255
        else:
            out[:100, :] = 255
        bot = np.where(rs[h - 350:] > w * 0.45)[0]
        if len(bot):
            out[h - 350 + int(bot.min()) - 18:, :] = 255
        else:
            out[h - 100:, :] = 255
        # Left/right frame lines (within outer 350 px)
        lft = np.where(cs[:350] > h * 0.45)[0]
        if len(lft):
            out[:, :int(lft.max()) + 18] = 255
        else:
            out[:, :100] = 255
        rgt = np.where(cs[w - 350:] > h * 0.45)[0]
        if len(rgt):
            out[:, w - 350 + int(rgt.min()) - 18:] = 255
        else:
            out[:, w - 100:] = 255
    elif sheet_id in ("6", "11"):
        # Remove left/right page frame remnants on split Map 6 / 11
        ink = (out < 128)
        cs = ink.sum(axis=0)
        lft = np.where(cs[:350] > h * 0.45)[0]
        if len(lft):
            out[:, :int(lft.max()) + 18] = 255
        rgt = np.where(cs[w - 350:] > h * 0.45)[0]
        if len(rgt):
            out[:, w - 350 + int(rgt.min()) - 18:] = 255
        if sheet_id == "11":
            rs = ink.sum(axis=1)
            top = np.where(rs[:350] > w * 0.45)[0]
            if len(top):
                out[:int(top.max()) + 18, :] = 255
        if sheet_id == "6":
            rs = ink.sum(axis=1)
            bot = np.where(rs[h - 350:] > w * 0.45)[0]
            if len(bot):
                out[h - 350 + int(bot.min()) - 18:, :] = 255
    elif sheet_id in ("16", "17"):
        ink = (out < 128)
        rs = ink.sum(axis=1)
        cs = ink.sum(axis=0)
        top = np.where(rs[:350] > w * 0.45)[0]
        if len(top):
            out[:int(top.max()) + 18, :] = 255
        if sheet_id == "16":
            lft = np.where(cs[:350] > h * 0.45)[0]
            if len(lft):
                out[:, :int(lft.max()) + 18] = 255
            bot = np.where(rs[h - 350:] > w * 0.45)[0]
            if len(bot):
                out[h - 350 + int(bot.min()) - 18:, :] = 255
        if sheet_id == "17":
            rgt = np.where(cs[w - 350:] > h * 0.45)[0]
            if len(rgt):
                out[:, w - 350 + int(rgt.min()) - 18:] = 255

    # Mask north arrow bbox with padding
    if arrow_bbox is not None:
        x0, y0, x1, y1 = arrow_bbox
        pad = 25
        out[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)] = 255

    # Full-page sheets have legend bottom-left and title block bottom-right
    if sheet_id not in ("6", "11", "16", "17", "10_inset", "17_inset"):
        if sheet_id != "18":
            out[int(h * 0.89):, :int(w * 0.25)] = 255
        else:
            out[int(h * 0.92):, :int(w * 0.20)] = 255
        out[int(h * 0.86):, int(w * 0.68):] = 255

    if sheet_id == "index":
        out[int(h * 0.88):, :int(w * 0.25)] = 255
        out[int(h * 0.84):, int(w * 0.72):] = 255
        # Remove left north arrow region
        out[:int(h * 0.35), :int(w * 0.25)] = 255
    elif sheet_id == "1":
        # North arrow top-left
        out[:int(h * 0.28), :int(w * 0.22)] = 255
    elif sheet_id == "2":
        out[:int(h * 0.22), :int(w * 0.22)] = 255
    elif sheet_id == "3":
        out[:int(h * 0.28), :int(w * 0.22)] = 255
    elif sheet_id == "4":
        out[int(h * 0.50):, :int(w * 0.14)] = 255
    elif sheet_id == "5":
        out[:int(h * 0.28), :int(w * 0.14)] = 255
    elif sheet_id == "6":
        out[int(h * 0.85):, int(w * 0.65):] = 255
        out[int(h * 0.75):, :int(w * 0.20)] = 255
        # Mask "MAP 6" caption
        out[int(h * 0.68):int(h * 0.88), int(w * 0.72):int(w * 0.92)] = 255
    elif sheet_id == "8":
        out[:int(h * 0.30), :int(w * 0.24)] = 255
    elif sheet_id == "9":
        out[:int(h * 0.30), :int(w * 0.15)] = 255
    elif sheet_id == "10":
        # Mask north arrow (upper-right) and inset box (bottom-right)
        out[:int(h * 0.30), int(w * 0.65):int(w * 0.85)] = 255
        out[5180:6680, 4080:5780] = 255
    elif sheet_id == "11":
        out[:int(h * 0.12), :] = 255
        out[:, :int(w * 0.08)] = 255
        out[:, int(w * 0.88):] = 255
    elif sheet_id == "12":
        out[:int(h * 0.32), :int(w * 0.16)] = 255
    elif sheet_id == "13":
        out[:int(h * 0.28), :int(w * 0.16)] = 255
    elif sheet_id == "14":
        out[:int(h * 0.28), :int(w * 0.18)] = 255
    elif sheet_id == "16":
        out[:int(h * 0.05), :] = 255
        out[int(h * 0.88):, :] = 255
        out[:, :int(w * 0.05)] = 255
        # Mask "MAP 16" label bottom right of crop
        out[int(h * 0.82):, int(w * 0.65):] = 255
        # Clip vertical slice of north arrow if any leaked into right edge
        out[int(h * 0.36):int(h * 0.65), int(w * 0.90):] = 255
    elif sheet_id == "17":
        out[:int(h * 0.05), :] = 255
        out[:, int(w * 0.92):] = 255
        # Mask north arrow on left edge of Map 17 crop (which sits between Map 16 & 17)
        out[int(h * 0.40):int(h * 0.80), :int(w * 0.16)] = 255
        # Mask "MAP 17" text and bottom inset overlap
        out[int(h * 0.90):, :int(w * 0.60)] = 255
    elif sheet_id == "17_inset":
        out[int(h * 0.65):, int(w * 0.72):] = 255  # "PROPERTY MAPS" title block corner
    elif sheet_id == "18":
        out[:int(h * 0.28), :int(w * 0.12)] = 255

    return out


def main():
    C.ensure_dirs()
    pdf_cache = {}
    manifest = {"sheets": {}}

    # Extract INDEX first
    idx_gray = extract_pdf_gray(os.path.join(C.RAW_MAPS_DIR, "INDEX.pdf"))
    idx_arrow = measure_north_arrow(idx_gray)
    cv2.imwrite(os.path.join(C.SHEETS_DIR, "index.png"), idx_gray)
    idx_clean = mask_non_map(idx_gray, "index", idx_arrow["bbox"])
    cv2.imwrite(os.path.join(C.SHEETS_DIR, "index_clean.png"), idx_clean)
    manifest["index"] = {
        "width": int(idx_gray.shape[1]),
        "height": int(idx_gray.shape[0]),
        "north_arrow": idx_arrow,
    }
    print(f"index     {idx_gray.shape[1]}x{idx_gray.shape[0]}  arrow={idx_arrow}")

    for sdef in C.SHEET_DEFS:
        sid = sdef["id"]
        pdf_name = sdef["source_pdf"]
        if pdf_name not in pdf_cache:
            pdf_cache[pdf_name] = extract_pdf_gray(os.path.join(C.RAW_MAPS_DIR, pdf_name))
        full = pdf_cache[pdf_name]
        crop = sdef["crop"]
        if crop is not None:
            x0, y0, x1, y1 = crop
            arr = full[y0:y1, x0:x1].copy()
        else:
            arr = full.copy()

        # Measure north arrow using safe margin ROIs ONLY (never touch map interior)
        SAFE_ARROW_ROIS = {
            "1": (500, 200, 1300, 1900),
            "2": (0, 0, 1200, 1500),
            "3": (400, 200, 1100, 1900),
            "4": (300, 4800, 1100, 6700),
            "5": (200, 200, 1000, 1900),
            "8": (400, 200, 1600, 2100),
            "9": (100, 200, 1000, 2000),
            "10": (4900, 300, 6000, 2200),
            "12": (200, 500, 1200, 2400),
            "13": (200, 200, 1100, 1900),
            "14": (400, 200, 1300, 1900),
            "18": (100, 200, 900, 2000),
        }
        if sid in ("10_inset", "17_inset", "6", "11"):
            arrow = {"angle_cw_deg": None, "length_px": 0, "bbox": None}
        elif sid in ("16", "17"):
            arrow = measure_north_arrow(full, roi=(2700, 2600, 3450, 4600))
        elif sid in SAFE_ARROW_ROIS:
            arrow = measure_north_arrow(arr, roi=SAFE_ARROW_ROIS[sid])
        else:
            arrow = {"angle_cw_deg": None, "length_px": 0, "bbox": None}

        raw_path = os.path.join(C.SHEETS_DIR, f"map_{sid}.png")
        clean_path = os.path.join(C.SHEETS_DIR, f"map_{sid}_clean.png")
        cv2.imwrite(raw_path, arr)
        local_bbox = arrow["bbox"] if (crop is None or sid == "10") and (arrow["angle_cw_deg"] is not None and 8.0 <= arrow["angle_cw_deg"] <= 18.0 and 900 <= arrow["length_px"] <= 1300) else None
        clean = mask_non_map(arr, sid, local_bbox)
        cv2.imwrite(clean_path, clean)

        manifest["sheets"][sid] = {
            **sdef,
            "width": int(arr.shape[1]),
            "height": int(arr.shape[0]),
            "raw_path": raw_path,
            "clean_path": clean_path,
            "north_arrow": arrow,
        }
        print(f"map_{sid:8s} {arr.shape[1]:4d}x{arr.shape[0]:4d}  scale={sdef['scale_m_per_px']:.4f} m/px  arrow={arrow['angle_cw_deg']}° (len={arrow['length_px']})")

    with open(C.MANIFEST_JSON, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote {C.MANIFEST_JSON}")


if __name__ == "__main__":
    main()
