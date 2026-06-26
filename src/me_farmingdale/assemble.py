"""Stage 2: assemble the per-sheet parcels into ONE common ground-feet frame.

The sheets are tiles of a single GIS layout, all north-up in Maine State Plane West,
so two sheets that overlap differ by a PURE TRANSLATION. We recover that translation
from the parcels they share (RANSAC over area+perimeter-matched parcel-centroid
offsets), build a max-support spanning forest, and place every connected sheet in a
common feet frame.

Sheets that don't share enough parcels with the others stay in their own component;
georeference.py anchors each component to the cousub. Scale groups (200ft vs 100ft)
are handled transparently because each sheet's parcels are already in ground feet.

Output: data/georef/offsets.json  (per-sheet [dx,dy] in common feet + components)
"""
from __future__ import annotations
import json, os
from collections import defaultdict
import numpy as np
from shapely.geometry import Polygon
import config as C

MIN_SUPPORT = 5          # matched parcels required to trust a stitch edge
AREA_TOL = 0.02
PERIM_TOL = 0.04
PAGE_H = 792.0


def load_local(sheet):
    """Parcel centroids (Nx2), areas, perims in local ground feet (north-up)."""
    ex = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.extract.json")))
    ftpt = ex["ft_per_pt"]
    cx, cy, ar, pe = [], [], [], []
    for p in ex["parcels"]:
        ring = [(x * ftpt, (PAGE_H - y) * ftpt) for x, y in p["rings"][0]]
        try:
            g = Polygon(ring)
            if not g.is_valid or g.area <= 0:
                continue
        except Exception:
            continue
        c = g.centroid
        cx.append(c.x); cy.append(c.y); ar.append(g.area); pe.append(g.length)
    return (np.array([cx, cy]).T.reshape(-1, 2), np.array(ar), np.array(pe))


def stitch(A, B):
    """Translation t with A ~= B + t from shared parcels. Returns (t, support, ncand)."""
    (ca, aa, pa) = A; (cb, ab, pb) = B
    if len(aa) == 0 or len(ab) == 0:
        return None, 0, 0
    order = np.argsort(ab); ab_s = ab[order]
    import bisect
    deltas = []
    for i in range(len(aa)):
        lo = bisect.bisect_left(ab_s, aa[i] * (1 - AREA_TOL))
        hi = bisect.bisect_right(ab_s, aa[i] * (1 + AREA_TOL))
        for k in order[lo:hi]:
            if abs(pa[i] - pb[k]) <= PERIM_TOL * max(pa[i], pb[k]):
                deltas.append(ca[i] - cb[k])
    if not deltas:
        return None, 0, 0
    deltas = np.array(deltas)
    keys = np.round(deltas / 25.0).astype(int)
    uniq, counts = np.unique(keys, axis=0, return_counts=True)
    best = uniq[np.argmax(counts)] * 25.0
    inl = deltas[np.linalg.norm(deltas - best, axis=1) < 50]
    if len(inl) < 2:
        return None, 0, len(deltas)
    return inl.mean(0), len(inl), len(deltas)


def build():
    sheets = C.PARCEL_SHEETS
    data = {s: load_local(s) for s in sheets}
    edges = {}
    for i, a in enumerate(sheets):
        for b in sheets[i + 1:]:
            t, sup, cand = stitch(data[a], data[b])
            if sup >= MIN_SUPPORT:
                edges[(a, b)] = (t, sup)
    adj = defaultdict(list)
    for (a, b), (t, sup) in edges.items():
        adj[a].append((b, t, sup)); adj[b].append((a, -t, sup))

    # max-support spanning forest -> components, each in its own feet frame
    offsets = {}; comp = {}; cid = 0
    for root in sorted(sheets, key=lambda s: -sum(x[2] for x in adj[s])):
        if root in offsets:
            continue
        offsets[root] = np.array([0.0, 0.0]); comp[root] = cid
        frontier = [(sup, root, nb, t) for nb, t, sup in adj[root]]
        while frontier:
            frontier.sort(key=lambda e: -e[0])
            sup, par, nb, t = frontier.pop(0)
            if nb in offsets:
                continue
            offsets[nb] = offsets[par] + t; comp[nb] = cid
            for nb2, t2, sup2 in adj[nb]:
                if nb2 not in offsets:
                    frontier.append((sup2, nb, nb2, t2))
        cid += 1

    comps = defaultdict(list)
    for s, c in comp.items():
        comps[c].append(s)
    out = {"frame": "common ground feet (north-up, per component)",
           "offsets": {s: offsets[s].tolist() for s in offsets},
           "components": {str(c): sorted(v, key=lambda s: int(s[3:]))
                          for c, v in comps.items()},
           "edges": {f"{a}|{b}": [list(t), sup] for (a, b), (t, sup) in edges.items()},
           "n_components": cid}
    with open(os.path.join(C.GEOREF_DIR, "offsets.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"Stitch edges (support>={MIN_SUPPORT}): {len(edges)}")
    print(f"Components: {cid}")
    for c, v in sorted(comps.items(), key=lambda kv: -len(kv[1])):
        print(f"  comp {c}: {len(v)} sheets -> {sorted(v, key=lambda s: int(s[3:]))}")
    return out


if __name__ == "__main__":
    build()
