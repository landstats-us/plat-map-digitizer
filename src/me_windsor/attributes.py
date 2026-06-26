"""Assign parcel attributes (lot id, labeled acreage, owner) to vectorized
polygons by point-in-polygon matching of the harvested label tokens.

Label sources, in priority order:
  1. vector text layer (extract_labels)  - high confidence, exact coords
  2. OCR of the rasterized labels (ocr)   - fills the majority not in vector text

Coordinates are unified to face-pixel space (the polygon coordinate frame).
Enriches data/work/<sheet>.polys.json in place with lot_id / acreage_label /
owner / attr_source per parcel.
"""
from __future__ import annotations
import json, os, sys, re
import numpy as np
from shapely.geometry import Polygon, Point
from shapely.strtree import STRtree
import src.me_windsor.config as C

AC_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(?:AC|A\.?C\.?|ACRES?)$", re.I)


def pt_to_facepx(cx, cy, meta):
    """PDF-point coords -> face-pixel coords (matching vectorize crop)."""
    dpi = meta["dpi"]; x0, y0, _, _ = meta["frame_px"]; pad = max(3, int(dpi / 100))
    fx = cx * dpi / 72.0 - (x0 + pad)
    fy = cy * dpi / 72.0 - (y0 + pad)
    return fx, fy


def load_labels(sheet, meta):
    """Return list of {kind, text, value, x, y, source} in face-px."""
    labels = []
    # vector text
    vp = os.path.join(C.WORK_DIR, f"{sheet}.labels.json")
    if os.path.exists(vp):
        vd = json.load(open(vp))
        for t in vd["tokens"]:
            fx, fy = pt_to_facepx(t["cx"], t["cy"], meta)
            txt = t["text"]; sz = t["size"]
            up = txt.upper().replace(",", "")
            if AC_RE.match(up):
                kind, val = "acreage", float(AC_RE.match(up).group(1))
            elif sz >= C.FONT_LOT_MIN and re.match(r"^\d{1,4}[A-Z]{0,2}(?:-\d{1,3}[A-Z]{0,2})?$", up):
                kind, val = "lot", txt
            elif sz <= C.FONT_ROAD_MAX:
                kind, val = "road", txt
            else:
                kind, val = "owner", txt
            labels.append({"kind": kind, "text": txt, "value": val,
                           "x": fx, "y": fy, "source": "vector"})
    # OCR (already face-px)
    op = os.path.join(C.WORK_DIR, f"{sheet}.ocr.json")
    if os.path.exists(op):
        od = json.load(open(op))
        for t in od["tokens"]:
            kind = t["kind"]
            if kind == "lot":
                val = t["text"]
            elif kind == "acreage":
                m = AC_RE.match(t["text"].upper().replace(",", ""))
                val = float(m.group(1)) if m else None
            elif kind == "owner":
                val = t["text"]
            else:
                continue
            labels.append({"kind": kind, "text": t["text"], "value": val,
                           "x": t["cx"], "y": t["cy"], "source": "ocr",
                           "conf": t.get("conf", 0)})
    return labels


def assign(sheet):
    meta = json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))
    poly = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.polys.json")))
    labels = load_labels(sheet, meta)

    geoms, idx = [], []
    for i, p in enumerate(poly["parcels"]):
        try:
            g = Polygon(p["ring_px"])
            if g.is_valid and g.area > 0:
                geoms.append(g); idx.append(i)
        except Exception:
            pass
    tree = STRtree(geoms)

    # bucket labels by parcel
    buckets = {i: {"lot": [], "acreage": [], "owner": []} for i in range(len(poly["parcels"]))}
    for lb in labels:
        if lb["kind"] not in ("lot", "acreage", "owner"):
            continue
        pt = Point(lb["x"], lb["y"])
        hits = tree.query(pt)
        for h in hits:
            gi = int(h)
            if geoms[gi].contains(pt):
                buckets[idx[gi]][lb["kind"]].append(lb)
                break

    n_lot = n_ac = n_own = 0
    for i, p in enumerate(poly["parcels"]):
        b = buckets[i]
        cx, cy = p["centroid_px"]

        def pick(items):
            if not items:
                return None
            items.sort(key=lambda l: (0 if l["source"] == "vector" else 1,
                                      (l["x"] - cx) ** 2 + (l["y"] - cy) ** 2))
            return items[0]
        lot = pick(b["lot"]); ac = pick(b["acreage"]); ow = pick(b["owner"])
        p["lot_id"] = lot["value"] if lot else None
        p["acreage_label"] = ac["value"] if ac else None
        p["owner"] = ow["value"] if ow else None
        srcs = {x["source"] for x in (lot, ac, ow) if x}
        p["attr_source"] = "+".join(sorted(srcs)) if srcs else None
        n_lot += bool(lot); n_ac += bool(ac); n_own += bool(ow)

    poly["attr_stats"] = {"with_lot": n_lot, "with_acreage": n_ac, "with_owner": n_own,
                          "n_labels": len(labels)}
    with open(os.path.join(C.WORK_DIR, f"{sheet}.polys.json"), "w") as f:
        json.dump(poly, f)
    return poly


if __name__ == "__main__":
    sheets = sys.argv[1:] or C.PARCEL_SHEETS
    tl = ta = to = tp = 0
    print(f"{'sheet':6} {'parcels':>7} {'lot':>5} {'acre':>5} {'owner':>6}")
    for s in sheets:
        o = assign(s)
        st = o["attr_stats"]; n = o["n_parcels"]
        print(f"{s:6} {n:7d} {st['with_lot']:5d} {st['with_acreage']:5d} {st['with_owner']:6d}")
        tl += st["with_lot"]; ta += st["with_acreage"]; to += st["with_owner"]; tp += n
    print(f"\nTOTAL {tp} parcels: {tl} with lot_id, {ta} with acreage, {to} with owner")
