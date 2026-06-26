"""Stage 3: assemble the per-sheet parcels into ONE common ground-feet frame.

The sheets are tiles of a single GIS layout: within a scale group (R = 1in:500ft,
U = 1in:100ft) every sheet shares scale AND orientation, so two sheets differ by
a PURE TRANSLATION. We recover that translation from the parcels they share (each
parcel is drawn on its home sheet and as a tan "adjacent" copy on its neighbours):
RANSAC over area-matched parcel-centroid offsets gives a clean, loop-consistent
translation (verified: R-1->R-2->R-7 == R-1->R-7 exactly).

Algorithm:
  1. each sheet's parcels -> local ground feet  (gx = x*ftpt, gy = (H-y)*ftpt)
  2. pairwise stitch within the R group and within the U group
  3. max-support spanning tree per group -> a per-sheet offset O_s (group frame)
  4. link the U group frame to the R group frame via cross-matched parcels
The R group frame becomes the common "town local feet" frame (north up).

Output: data/georef/offsets.json
"""
from __future__ import annotations
import json, os, bisect
from collections import defaultdict
import numpy as np
from shapely.geometry import Polygon
import config as C

MIN_SUPPORT = 4          # matched parcels required to trust a stitch edge
AREA_TOL = 0.02          # relative area equality for a candidate parcel match
PERIM_TOL = 0.04


def load_local(sheet):
    """Return arrays: centroids (Nx2), areas (N), perims (N) in local ground feet."""
    ex = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.extract.json")))
    H = ex["page_pts"][1]; ftpt = ex["ft_per_pt"]
    cx, cy, ar, pe = [], [], [], []
    for p in ex["parcels"]:
        ring = [(x * ftpt, (H - y) * ftpt) for x, y in p["rings"][0]]
        try:
            g = Polygon(ring)
            if not g.is_valid or g.area <= 0:
                continue
        except Exception:
            continue
        c = g.centroid
        cx.append(c.x); cy.append(c.y); ar.append(g.area); pe.append(g.length)
    return (np.array([cx, cy]).T, np.array(ar), np.array(pe))


def stitch(A, B):
    """Find translation t with A ~= B + t from shared parcels (area+perimeter match,
    RANSAC on centroid deltas). Returns (t(2,), support, n_candidates).
    Sign: t = mean(centroid_A - centroid_B) over inliers (i.e. local_A - local_B)."""
    (ca, aa, pa) = A; (cb, ab, pb) = B
    if len(aa) == 0 or len(ab) == 0:
        return None, 0, 0
    order = np.argsort(ab)
    ab_s = ab[order]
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
    # mode on a 25 ft grid, then mean of the inliers near the mode
    keys = np.round(deltas / 25.0).astype(int)
    uniq, counts = np.unique(keys, axis=0, return_counts=True)
    best = uniq[np.argmax(counts)] * 25.0
    inl = deltas[np.linalg.norm(deltas - best, axis=1) < 60]
    return inl.mean(0), len(inl), len(deltas)


def group_offsets(sheets):
    """Pairwise-stitch a scale group and place each sheet by a max-support spanning
    tree. Returns (offsets{sheet:[dx,dy]}, edges, placed_sheets, unplaced)."""
    data = {s: load_local(s) for s in sheets}
    edges = {}
    for i, a in enumerate(sheets):
        for b in sheets[i + 1:]:
            t, sup, cand = stitch(data[a], data[b])
            if sup >= MIN_SUPPORT:
                edges[(a, b)] = (t, sup)
    # adjacency with support weights
    adj = defaultdict(list)
    for (a, b), (t, sup) in edges.items():
        adj[a].append((b, t, sup))
        adj[b].append((a, -t, sup))
    # Prim's max-support spanning tree from the most-connected sheet
    deg = {s: sum(sup for _, _, sup in adj[s]) for s in sheets}
    root = max(sheets, key=lambda s: deg.get(s, 0))
    offsets = {root: np.array([0.0, 0.0])}
    frontier = [(sup, root, nb, t) for nb, t, sup in adj[root]]
    while frontier:
        frontier.sort(key=lambda e: -e[0])
        sup, par, nb, t = frontier.pop(0)
        if nb in offsets:
            continue
        offsets[nb] = offsets[par] + t       # O_nb = O_par + (local_par - local_nb)
        for nb2, t2, sup2 in adj[nb]:
            if nb2 not in offsets:
                frontier.append((sup2, nb, nb2, t2))
    placed = list(offsets.keys())
    unplaced = [s for s in sheets if s not in offsets]
    return ({s: offsets[s].tolist() for s in offsets},
            {f"{a}|{b}": [t.tolist(), sup] for (a, b), (t, sup) in edges.items()},
            placed, unplaced)


def placed_arrays(placed_offsets):
    """Stack ALL parcels of the placed sheets into the common frame."""
    cs, ars, pes = [], [], []
    for s, off in placed_offsets.items():
        c, a, p = load_local(s)
        if len(a) == 0:
            continue
        cs.append(c + np.array(off)); ars.append(a); pes.append(p)
    if not cs:
        return (np.empty((0, 2)), np.empty(0), np.empty(0))
    return np.vstack(cs), np.concatenate(ars), np.concatenate(pes)


def main():
    R = C.RURAL_SHEETS; U = C.URBAN_SHEETS
    MIN_UR = 3

    # 1) place the R group (a complete town cover) via its spanning tree.
    r_off, r_edges, r_placed, r_un = group_offsets(R)
    print(f"R group: placed {len(r_placed)}/{len(R)}  unplaced={r_un}")

    # 2) the common frame = R frame. Place every other sheet by stitching it to the
    #    growing set of already-placed parcels (R parcels + placed U parcels). U
    #    tiles barely overlap each other but each overlaps the R coverage, so this
    #    grows to cover them all. Place the best-supported sheet each round.
    offsets = {s: np.array(off) for s, off in r_off.items()}
    local = {s: load_local(s) for s in C.PARCEL_SHEETS}
    remaining = [s for s in C.PARCEL_SHEETS if s not in offsets]
    support = {}
    while remaining:
        common = placed_arrays(offsets)
        best = None
        for s in remaining:
            t, sup, cand = stitch(common, local[s])    # t = O_s in common frame
            if t is not None and sup >= MIN_UR and (best is None or sup > best[1]):
                best = (s, sup, t)
        if best is None:
            break
        s, sup, t = best
        offsets[s] = t; support[s] = sup; remaining.remove(s)
        print(f"  placed {s:5} support={sup}")
    unplaced = remaining
    print(f"placed {len(offsets)}/{len(C.PARCEL_SHEETS)} sheets; unplaced={unplaced}")

    out = {"frame": "town_local_feet (north up; common = R-group frame, feet)",
           "offsets": {s: offsets[s].tolist() for s in offsets},
           "support": support,
           "r_root_placed": r_placed, "unplaced": unplaced,
           "r_edges": r_edges}
    with open(os.path.join(C.GEOREF_DIR, "offsets.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("Wrote data/georef/offsets.json")


if __name__ == "__main__":
    main()
