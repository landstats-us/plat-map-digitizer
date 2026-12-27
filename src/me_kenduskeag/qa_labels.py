"""Render contact sheets of unmatched/non-on-roll parcels for fast visual OCR verification."""
from __future__ import annotations
import json
import os
import sys
import cv2
import numpy as np
import config as C


def render_unmatched_sheets(sheets=None, cols=5, tile_w=360, tile_h=280):
    sheets = sheets or C.ALL_SHEETS
    out_dir = os.path.join(C.QA_DIR, "ocr_audit")
    os.makedirs(out_dir, exist_ok=True)
    for s in sheets:
        data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
        labels = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.labels.json")))
        gray = cv2.imread(C.raw_image_path(s), cv2.IMREAD_GRAYSCALE)
        H, W = gray.shape
        items = []
        for p in data["parcels"]:
            rec = labels.get(str(p["id"]), {})
            if not rec.get("on_roll"):
                items.append((p, rec))
        if not items:
            continue
        tiles = []
        for p, rec in items:
            bx, by, bw, bh = p["bbox_px"]
            pad = 25
            x0, y0 = max(0, bx - pad), max(0, by - pad)
            x1, y1 = min(W, bx + bw + pad), min(H, by + bh + pad)
            crop = gray[y0:y1, x0:x1].copy()
            # Draw green outline of parcel
            vis = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
            pts = np.array(p["rings"][0], np.int32) - np.array([x0, y0])
            cv2.polylines(vis, [pts], True, (0, 170, 0), max(2, int(max(bw, bh) / 180)))
            # Fit inside tile
            sc = min((tile_w - 8) / max(1, vis.shape[1]), (tile_h - 38) / max(1, vis.shape[0]))
            rs = cv2.resize(vis, (max(1, int(vis.shape[1] * sc)), max(1, int(vis.shape[0] * sc))),
                            interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
            tile = np.full((tile_h, tile_w, 3), 245, dtype=np.uint8)
            oy = 32 + (tile_h - 34 - rs.shape[0]) // 2
            ox = (tile_w - rs.shape[1]) // 2
            tile[oy:oy + rs.shape[0], ox:ox + rs.shape[1]] = rs
            hdr = f"{s}:{p['id']} ({p['area_acres_scale']:.2f}ac) ocr={rec.get('lot')}"
            cv2.rectangle(tile, (0, 0), (tile_w, 28), (30, 30, 30), -1)
            cv2.putText(tile, hdr[:34], (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
            tiles.append(tile)
        rows = (len(tiles) + cols - 1) // cols
        grid = np.full((rows * tile_h, cols * tile_w, 3), 230, dtype=np.uint8)
        for idx, t in enumerate(tiles):
            r, c = divmod(idx, cols)
            grid[r * tile_h:(r + 1) * tile_h, c * tile_w:(c + 1) * tile_w] = t
        p_out = os.path.join(out_dir, f"map_{s}_audit.png")
        cv2.imwrite(p_out, grid)
        print(f"map_{s:>2s}: {len(items):2d} non-on-roll parcels -> {p_out}")


if __name__ == "__main__":
    render_unmatched_sheets(sys.argv[1:] or None)
