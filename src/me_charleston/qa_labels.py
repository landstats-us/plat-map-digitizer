"""Generate zoomed labeled contact sheets of any unlinked/collision/outlier parcels for visual QA."""
from __future__ import annotations
import json
import os
import sys
from collections import Counter
import cv2
import numpy as np
import config as C


def render_crops(items: list[tuple[str, int, str]], out_path: str, cols: int = 5, tile: int = 340):
    if not items:
        return
    imgs_cache = {}
    polys_cache = {}
    tiles = []
    for s, pid, tag in items:
        if s not in imgs_cache:
            imgs_cache[s] = cv2.imread(C.raw_image_path(s), cv2.IMREAD_GRAYSCALE)
            polys_cache[s] = {p["id"]: p for p in json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))["parcels"]}
        gray = imgs_cache[s]
        p = polys_cache[s].get(pid)
        if not p:
            continue
        H, W = gray.shape
        bx, by, bw, bh = p["bbox_px"]
        pad = max(35, int(0.18 * max(bw, bh)))
        x0, y0 = max(0, bx - pad), max(0, by - pad)
        x1, y1 = min(W, bx + bw + pad), min(H, by + bh + pad)
        sub = cv2.cvtColor(gray[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
        ext = np.array(p["rings"][0], np.int32) - np.array([x0, y0])
        cv2.polylines(sub, [ext], True, (0, 140, 0), max(2, int(max(bw, bh) / 220)))
        sh, sw = sub.shape[:2]
        sc = (tile - 28) / max(sh, sw)
        res = cv2.resize(sub, (max(1, int(sw * sc)), max(1, int(sh * sc))), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
        canvas = np.full((tile, tile, 3), 245, dtype=np.uint8)
        ox = (tile - res.shape[1]) // 2
        oy = 26 + (tile - 26 - res.shape[0]) // 2
        canvas[oy:oy + res.shape[0], ox:ox + res.shape[1]] = res
        cv2.putText(canvas, tag[:28], (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 180), 1, cv2.LINE_AA)
        tiles.append(canvas)
    rows = []
    for r in range(0, len(tiles), cols):
        chunk = tiles[r:r + cols]
        while len(chunk) < cols:
            chunk.append(np.full((tile, tile, 3), 255, dtype=np.uint8))
        rows.append(np.hstack(chunk))
    cv2.imwrite(out_path, np.vstack(rows))
    print(f"Saved {len(tiles)} tiles -> {out_path}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "issues"
    ov_path = os.path.join(C.PKG_DIR, "label_overrides.json")
    ov = json.load(open(ov_path)) if os.path.exists(ov_path) else {}
    drops = set(ov.get("_drop", []))
    lmap = ov.get("labels", {})
    if mode == "issues":
        items = []
        for s in C.ALL_SHEETS:
            data = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.polys.json")))
            lbls = json.load(open(os.path.join(C.WORK_DIR, f"map_{s}.labels.json")))
            counts = Counter()
            for p in data["parcels"]:
                k = f"{s}:{p['id']}"
                if k in drops:
                    continue
                lt = lmap[k] if k in lmap else lbls.get(str(p["id"]), {}).get("lot")
                if lt:
                    counts[lt] += 1
            for p in data["parcels"]:
                k = f"{s}:{p['id']}"
                if k in drops:
                    continue
                rec = lbls.get(str(p["id"]), {})
                lt = lmap[k] if k in lmap else rec.get("lot")
                on_roll = rec.get("on_roll") or (k in lmap)
                if lt is None or (not on_roll and not str(lt).startswith("P/O")) or (lt and counts[lt] > 1 and not str(lt).startswith("P/O")):
                    reason = "NIL" if lt is None else ("DUP" if counts[lt] > 1 else "OFF")
                    items.append((s, p["id"], f"{k} {reason}={lt} {p['area_acres_scale']:.1f}a"))
        print(f"Total flagged parcels: {len(items)}")
        # Paginate at 50 per contact sheet so text stays crystal clear
        for i in range(0, min(len(items), 250), 50):
            chunk = items[i:i + 50]
            render_crops(chunk, os.path.join(C.QA_DIR, f"qa_issues_{i // 50 + 1}.png"), cols=5, tile=320)


if __name__ == "__main__":
    main()
