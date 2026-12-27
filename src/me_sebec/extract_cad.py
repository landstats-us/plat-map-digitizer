"""Stage 1: Extract pure-vector CAD linework and text labels from sebec_tax_map_full_map_key-2026-model.pdf.

Outputs (in CAD y-flipped coordinates: x, H - y):
  * data/sebec/intermediate/cad_segments.json
  * data/sebec/intermediate/cad_labels.json
"""
from __future__ import annotations
import json
import math
import os
import pymupdf
import config as C

LAYER_GROUP = {
    "L-PARCEL": "parcel",
    "L-ROAD": "road",
    "L-RIVER": "water",
    "L-RIVER (BOLD)": "water",
    "L-WATER": "water",
    "L-WATER (BOLD)": "water",
    "HIGH WATER MARK": "water",
    "SECTION LINE": "section",
    "L-SECTION LINE": "section",
    "TOWN LINE": "town",
    "MATCH LINE": "match",
    "E-LINE": "eline",
}


def flatten_cubic(p0, p1, p2, p3, H: float, n_steps: int = 8):
    pts = []
    for i in range(n_steps + 1):
        t = i / n_steps
        mt = 1.0 - t
        x = mt**3 * p0.x + 3 * mt**2 * t * p1.x + 3 * mt * t**2 * p2.x + t**3 * p3.x
        y = H - (mt**3 * p0.y + 3 * mt**2 * t * p1.y + 3 * mt * t**2 * p2.y + t**3 * p3.y)
        pts.append((round(x, 3), round(y, 3)))
    return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]


def main():
    C.ensure_dirs()
    doc = pymupdf.open(C.FULL_MAP_PDF)
    page = doc[0]
    H = float(page.rect.height)
    W = float(page.rect.width)

    by_group: dict[str, list[list[float]]] = {}
    for d in page.get_drawings():
        lyr = d.get("layer") or ""
        grp = LAYER_GROUP.get(lyr)
        if not grp:
            continue
        segs = by_group.setdefault(grp, [])
        for it in d["items"]:
            op = it[0]
            if op == "l":
                p1, p2 = it[1], it[2]
                x1, y1 = round(float(p1.x), 3), round(H - float(p1.y), 3)
                x2, y2 = round(float(p2.x), 3), round(H - float(p2.y), 3)
                if math.hypot(x2 - x1, y2 - y1) > 1e-4:
                    segs.append([x1, y1, x2, y2])
            elif op == "re":
                r = it[1]
                pts = [
                    (round(float(r.x0), 3), round(H - float(r.y0), 3)),
                    (round(float(r.x1), 3), round(H - float(r.y0), 3)),
                    (round(float(r.x1), 3), round(H - float(r.y1), 3)),
                    (round(float(r.x0), 3), round(H - float(r.y1), 3)),
                ]
                for i in range(4):
                    a, b = pts[i], pts[(i + 1) % 4]
                    if math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-4:
                        segs.append([a[0], a[1], b[0], b[1]])
            elif op == "c":
                for a, b in flatten_cubic(it[1], it[2], it[3], it[4], H, n_steps=6):
                    if math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-4:
                        segs.append([a[0], a[1], b[0], b[1]])

    # Also extract text spans & lines (in y-flipped coordinates)
    td = page.get_text("dict")
    labels = []
    for b in td["blocks"]:
        if b.get("type") != 0:
            continue
        for l in b.get("lines", []):
            dx, dy = l.get("dir", (1.0, 0.0))
            angle_deg = round(math.degrees(math.atan2(-dy, dx)), 1)
            for s in l.get("spans", []):
                txt = s["text"].strip()
                if not txt:
                    continue
                x0, y0, x1, y1 = s["bbox"]
                cx = round((x0 + x1) * 0.5, 3)
                cy = round(H - (y0 + y1) * 0.5, 3)
                labels.append({
                    "text": txt,
                    "x": cx,
                    "y": cy,
                    "bbox": [round(x0, 2), round(H - y1, 2), round(x1, 2), round(H - y0, 2)],
                    "size": round(float(s["size"]), 2),
                    "angle": angle_deg,
                })

    seg_path = os.path.join(C.WORK_DIR, "cad_segments.json")
    lbl_path = os.path.join(C.WORK_DIR, "cad_labels.json")
    with open(seg_path, "w") as f:
        json.dump({"width": W, "height": H, "groups": by_group}, f)
    with open(lbl_path, "w") as f:
        json.dump({"width": W, "height": H, "labels": labels}, f)

    print(f"Page {W:.1f} x {H:.1f}")
    for k, v in sorted(by_group.items()):
        print(f"  {k:10s}: {len(v):6d} segments")
    print(f"  labels    : {len(labels):6d} spans")
    print(f"Wrote {seg_path} and {lbl_path}")


if __name__ == "__main__":
    main()
