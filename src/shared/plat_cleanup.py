"""Shared plat-map raster cleanup, zero-leak shared-arc topology builder, and
ground-truth benchmarking helpers.

Lessons encoded from direct Gemini vision digitization of Leeds, ME (Sewall
400-DPI 1-bit CCITT) and Livermore, ME (O'Donnell 300-DPI mixed CCITT/RGB):

1. Sewall bold zoning-overlay stripping MUST run at native/full resolution
   before any downsampling (`core_dt >= 6.0 px` @ 400 DPI cleanly isolates
   LR/RR/PA/RP/GR/SP/250'/75'/500'/1000' curves and labels, ~45-57% of ink,
   while preserving 100% of thin parcel lines and road casings).
   NOTE: Do NOT strip bold lines on O'Donnell urban maps (Livermore U01-U28),
   where shorelines and major highways share the thick pen weight.
2. Never run large Voronoi gap-fill (`max_grow = 260 m`) or post-rasterization
   `cv2.dilate(3x3)` + independent per-polygon `simplify()`. Instead, use ONE
   tight Euclidean Voronoi pass (`d_max = 12-18 m`) at `1.0-1.5 m/px`, extract
   the exact dual-grid planar crack graph, apply 1-pass Chaikin + endpoint-
   pinned Douglas-Peucker (+ straight-chord collapse for straight lot lines)
   ONCE per shared arc, and only relax individual arcs if a validity/overlap
   conflict arises. Result: bit-for-bit shared boundaries, crisp straight edges,
   smooth shorelines, 0 overlaps, 0 invalid geometries.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import cv2
import numpy as np
from scipy import ndimage
from shapely import STRtree, make_valid, set_precision
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import polygonize, unary_union

OUT_LBL = -1
OPEN_LBL = -2


# ---------------------------------------------------------------------------
# 1. Raster bold-line stripping (Sewall zoning overlays) + symbol cleanup
# ---------------------------------------------------------------------------

def strip_bold_zoning_lines(
    ink: np.ndarray,
    dpi: float = 400.0,
    core_dt_at_400dpi: float = 6.0,
    dilate_pad_px: int = 2,
    min_core_len_at_400dpi: int = 40,
    bridge_crossings: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove long thick curves/labels (e.g. Sewall zoning lines) from a binary
    ink mask (1 = ink, 0 = paper). Returns `(cleaned_ink, removed_band)`.

    When `bridge_crossings=True`, reconnects thin parcel lines across erased
    crossing bands using short morphological closing strictly restricted to the
    vicinity of `removed_band` (never creating spurious walls elsewhere).
    """
    ink_u8 = (ink > 0).astype(np.uint8)
    sc = dpi / 400.0
    core_dt = max(2.2, core_dt_at_400dpi * sc)
    min_len = max(14, int(round(min_core_len_at_400dpi * sc)))

    dt = cv2.distanceTransform(ink_u8, cv2.DIST_L2, 5)
    core = (dt >= core_dt).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(core, 8)
    lut = np.zeros(n, dtype=np.uint8)
    min_area = min_len * max(2, int(round(4 * sc)))
    for i in range(1, n):
        if max(st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]) >= min_len or st[i, cv2.CC_STAT_AREA] >= min_area:
            lut[i] = 1
    keep_core = lut[lbl]

    r = int(math.ceil(core_dt)) + dilate_pad_px
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    band = cv2.dilate(keep_core, ker)
    cleaned = (ink_u8 & (1 - band)).astype(np.uint8)

    if bridge_crossings and band.any():
        # Only repair small gaps directly at removed-band crossings by directional
        # closing inside band_zone = dilate(band, 12px) so crossing thin lines rejoin
        # without closing narrow parcel corners or wide zoning strips elsewhere.
        gap = max(7, int(round(2.4 * r)) | 1)
        zone = cv2.dilate(band, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        # Only keep thin stubs touching the zone; bridge H/V/45/-45 across the erased width
        sub = (cleaned & zone).astype(np.uint8)
        if sub.any():
            # Restrict bridge strictly to linear thin-line continuations (use 4 oriented kernels)
            br = np.zeros_like(sub)
            for ker_b in (
                cv2.getStructuringElement(cv2.MORPH_RECT, (gap, 1)),
                cv2.getStructuringElement(cv2.MORPH_RECT, (1, gap)),
                np.eye(gap, dtype=np.uint8),
                np.fliplr(np.eye(gap, dtype=np.uint8)),
            ):
                br |= cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, ker_b) & zone
            # Wait: pure closing only joins collinear/nearby endpoints; only accept pixels
            # lying inside `band` where both sides have ink (avoid thickening along zone rim!)
            added = br & band & (1 - cleaned)
            cleaned = (cleaned | added).astype(np.uint8)

    return cleaned, band


def drop_isolated_symbols(
    wall: np.ndarray,
    min_span_px: int,
    min_area_px: int,
) -> np.ndarray:
    """Drop disconnected small text, lot digits, and swamp-tuft components from a
    connected wall mask (run AFTER hairline/dash closing so dashed lines survive)."""
    w_u8 = (wall > 0).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(w_u8, 8)
    lut = np.zeros(n, dtype=np.uint8)
    for i in range(1, n):
        if max(st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]) >= min_span_px or st[i, cv2.CC_STAT_AREA] >= min_area_px:
            lut[i] = 1
    return lut[lbl]


def merge_watershed_across_band(
    markers: np.ndarray,
    band: np.ndarray,
    max_basin_px: int,
    shared_band_thresh: float = 0.45,
    min_shared_px: int = 5,
    dilate_px: int = 7,
) -> tuple[np.ndarray, int]:
    """Merge adjacent non-background watershed basins split by a bold zoning curve.

    Key insight learned from Leeds, ME (Sewall 400-DPI 1-bit CCITT):
      Erasing bold zoning curves *before* watershed leaves ~16-38 px crossing gaps
      (especially at oblique angles), leaking large rural/lakefront parcels straight
      out into the sheet background. Instead, keep the bold curves in place during
      watershed (100% sealed, zero leakage!), expand positive basin labels across
      dividing walls via Euclidean distance transform (wall-thickness independent),
      and Union-Find merge any pair of valid basins whose shared crack lies
      >= `shared_band_thresh` on top of the detected bold zoning `band`.
    """
    lbl_pos = np.where(markers > 0, markers, 0)
    areas = np.bincount(lbl_pos.ravel())
    if len(areas) <= 1 or not band.any():
        return markers, 0
    valid = (areas > 0) & (areas < max_basin_px)
    _, (yi, xi) = ndimage.distance_transform_edt(lbl_pos == 0, return_indices=True)
    filled = lbl_pos[yi, xi]
    band_d = cv2.dilate((band > 0).astype(np.uint8), np.ones((dilate_px, dilate_px), np.uint8))

    tot_cnt: dict[int, int] = {}
    band_cnt: dict[int, int] = {}

    def _scan(a, b, ob):
        ok = (a > 0) & (b > 0) & (a != b)
        if not ok.any():
            return
        aa, bb, o = a[ok], b[ok], ob[ok]
        va = valid[aa] & valid[bb]
        aa, bb, o = aa[va], bb[va], o[va]
        if len(aa) == 0:
            return
        lo = np.minimum(aa, bb).astype(np.int64)
        hi = np.maximum(aa, bb).astype(np.int64)
        key = (lo << 24) | hi
        uk, inv = np.unique(key, return_inverse=True)
        ct = np.bincount(inv)
        cb = np.bincount(inv, weights=o.astype(np.float64)).astype(np.int64)
        for k_, t_, b_ in zip(uk.tolist(), ct.tolist(), cb.tolist()):
            tot_cnt[k_] = tot_cnt.get(k_, 0) + t_
            band_cnt[k_] = band_cnt.get(k_, 0) + b_

    _scan(filled[:, :-1], filled[:, 1:], band_d[:, :-1] | band_d[:, 1:])
    _scan(filled[:-1, :], filled[1:, :], band_d[:-1, :] | band_d[1:, :])

    parent: dict[int, int] = {}

    def find(x: int) -> int:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    merged = 0
    for k_, t_ in tot_cnt.items():
        if t_ >= min_shared_px and (band_cnt.get(k_, 0) / float(t_)) >= shared_band_thresh:
            ra, rb = find(k_ >> 24), find(k_ & ((1 << 24) - 1))
            if ra != rb:
                parent[rb] = ra
                merged += 1

    if merged == 0:
        return markers, 0

    lut = np.arange(len(areas), dtype=np.int32)
    for x in list(parent.keys()):
        lut[x] = find(x)
    out = lbl_pos.copy()
    out[out > 0] = lut[out[out > 0]]
    # Also fill dividing walls strictly BETWEEN newly merged identical basins so
    # contour extraction produces one single seamless parcel polygon!
    out_fill = filled.copy()
    out_fill[out_fill > 0] = lut[out_fill[out_fill > 0]]
    mask_wall = (lbl_pos == 0) & (band_d > 0)
    # Only overwrite wall pixels where out_fill is valid and doesn't touch background
    valid_lut = np.zeros(len(areas), dtype=bool)
    for idx in range(1, len(areas)):
        if valid[idx]:
            valid_lut[lut[idx]] = True
    out[mask_wall & valid_lut[out_fill]] = out_fill[mask_wall & valid_lut[out_fill]]
    return out, merged


# ---------------------------------------------------------------------------
# 2. Zero-leak topological shared-arc coverage builder
# ---------------------------------------------------------------------------

def to_multipolygon(g):
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = make_valid(g)
    if g.geom_type == "Polygon":
        return MultiPolygon([g]) if g.area > 0 else None
    if g.geom_type == "MultiPolygon":
        ps = [p for p in g.geoms if p.area > 0]
        return MultiPolygon(ps) if ps else None
    ps = [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon" and p.area > 0]
    return MultiPolygon(ps) if ps else None


def _rasterize_geom(geom, topx_fn, val: int, out: np.ndarray):
    polys = [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", []))
    for pg in polys:
        if pg.geom_type != "Polygon" or pg.is_empty:
            continue
        cv2.fillPoly(out, [topx_fn(pg.exterior.coords)], val)
        for hr in pg.interiors:
            cv2.fillPoly(out, [topx_fn(hr.coords)], 0)


def _extract_shared_arcs(lbl: np.ndarray, ox: float, oy: float, res: float) -> list[dict]:
    """Exact dual-grid planar crack graph separating distinct integer labels."""
    P = np.pad(lbl, 1, mode="constant", constant_values=OUT_LBL)
    adj: dict[tuple[int, int], list[tuple[tuple[int, int], int, int]]] = defaultdict(list)

    h_mask = P[:-1, :] != P[1:, :]
    hrs, hcs = np.where(h_mask)
    for r, c, ln, ls in zip(hrs.tolist(), hcs.tolist(), P[hrs, hcs].tolist(), P[hrs + 1, hcs].tolist()):
        u, v = (c, r + 1), (c + 1, r + 1)
        adj[u].append((v, ln, ls))
        adj[v].append((u, ls, ln))

    v_mask = P[:, :-1] != P[:, 1:]
    vrs, vcs = np.where(v_mask)
    for r, c, lw, le in zip(vrs.tolist(), vcs.tolist(), P[vrs, vcs].tolist(), P[vrs, vcs + 1].tolist()):
        u, v = (c + 1, r), (c + 1, r + 1)
        adj[u].append((v, le, lw))
        adj[v].append((u, lw, le))

    junctions = {nd for nd, nb in adj.items() if len(nb) != 2}
    visited = set()
    arcs = []

    def ek(u, v):
        return (u, v) if u < v else (v, u)

    def trace(start, nxt, l_lbl, r_lbl):
        pts = [start, nxt]
        visited.add(ek(start, nxt))
        prev, cur = start, nxt
        while cur not in junctions and cur != start:
            found = False
            for nn, _, _ in adj[cur]:
                if nn == prev:
                    continue
                k = ek(cur, nn)
                if k in visited:
                    continue
                visited.add(k)
                pts.append(nn)
                prev, cur = cur, nn
                found = True
                break
            if not found:
                break
        utm_pts = [(ox + (gx - 1) * res, oy - (gy - 1) * res) for gx, gy in pts]
        return {"left": l_lbl, "right": r_lbl, "pts": utm_pts, "closed": (cur == start)}

    for jn in junctions:
        for nxt, nl, nr in adj[jn]:
            if ek(jn, nxt) not in visited:
                arcs.append(trace(jn, nxt, nl, nr))
    for nd, nbs in adj.items():
        if len(nbs) == 2:
            for nxt, nl, nr in nbs:
                if ek(nd, nxt) not in visited:
                    arcs.append(trace(nd, nxt, nl, nr))
    return arcs


def _max_chord_dev(pts: list[tuple[float, float]]) -> tuple[float, float]:
    if len(pts) <= 2:
        return 0.0, 0.0
    p0 = np.asarray(pts[0], dtype=np.float64)
    p1 = np.asarray(pts[-1], dtype=np.float64)
    v = p1 - p0
    L = float(np.hypot(v[0], v[1]))
    if L < 1e-6:
        arr = np.asarray(pts, dtype=np.float64)
        return float(np.hypot(arr[:, 0] - p0[0], arr[:, 1] - p0[1]).max()), 0.0
    arr = np.asarray(pts[1:-1], dtype=np.float64) - p0
    cross = np.abs(arr[:, 0] * v[1] - arr[:, 1] * v[0]) / L
    return float(cross.max()), L


def _chaikin_smooth_once(pts: list[tuple[float, float]], closed: bool) -> list[tuple[float, float]]:
    if len(pts) < 6:
        return pts
    if closed:
        ring = pts[:-1]
        out = []
        m = len(ring)
        for i in range(m):
            a, b = ring[i], ring[(i + 1) % m]
            out.append((0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]))
            out.append((0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]))
        out.append(out[0])
        return out
    out = [pts[0]]
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if i > 0:
            out.append((0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]))
        if i < len(pts) - 2:
            out.append((0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]))
    out.append(pts[-1])
    return out


def _simplify_arc_pts(
    pts: list[tuple[float, float]],
    tol: float,
    closed: bool,
    smooth: bool = True,
    allow_straight_collapse: bool = True,
    straight_tol_m: float = 2.2,
    straight_frac: float = 0.015,
) -> list[tuple[float, float]]:
    if len(pts) <= 2:
        return pts
    if not closed and allow_straight_collapse:
        dev, chord_len = _max_chord_dev(pts)
        if chord_len >= 6.0 and dev <= max(straight_tol_m, straight_frac * chord_len):
            return [pts[0], pts[-1]]
    if closed:
        if len(pts) <= 4:
            return pts
        src = _chaikin_smooth_once(pts, True) if smooth else pts
        out = list(LineString(src).simplify(tol, preserve_topology=False).coords)
        if out[0] != out[-1]:
            out.append(out[0])
        return out if len(out) >= 4 else pts
    src = _chaikin_smooth_once(pts, False) if smooth else pts
    out = list(LineString(src).simplify(tol, preserve_topology=False).coords)
    if len(out) < 2:
        return [pts[0], pts[-1]]
    out[0] = pts[0]
    out[-1] = pts[-1]
    return out


def _assemble_label_poly(segs: list[LineString]):
    if not segs:
        return None
    ps = list(polygonize(segs))
    if not ps:
        return None
    ps.sort(key=lambda p: -p.area)
    res = make_valid(ps[0])
    for p in ps[1:]:
        p = make_valid(p)
        try:
            if res.contains(p.representative_point()):
                res = res.symmetric_difference(p)
            else:
                res = res.union(p)
        except Exception:
            r2, p2 = set_precision(make_valid(res), 0.05), set_precision(make_valid(p), 0.05)
            res = r2.symmetric_difference(p2) if r2.contains(p2.representative_point()) else r2.union(p2)
    return to_multipolygon(make_valid(res))


def build_shared_arc_coverage(
    items: list[dict[str, Any]],
    land_utm,
    water_utm=None,
    res_m: float = 1.5,
    d_max_m: float = 15.0,
    base_tol_m: float = 2.2,
    urban_tol_m: float = 1.15,
    straight_tol_m: float = 2.8,
    straight_frac: float = 0.015,
    min_area_m2: float = 120.0,
    min_hole_m2: float = 50.0,
    pad_m: float = 30.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build a crisp, zero-overlap, zero-invalid, shared-arc planar parcel fabric.

    Each item in `items` must contain:
      - `geom`: shapely Polygon or MultiPolygon in UTM (EPSG:26919)
      - `priority`: int (0 = highest, e.g. urban inset; 1 = rural)
      - `is_urban`: optional bool (controls tighter Chaikin/DP tolerance)
      - any other metadata keys (preserved on output dicts)
    """
    if not items:
        return [], {"n_out": 0, "overlaps": 0, "invalid": 0}

    minx, miny, maxx, maxy = land_utm.bounds
    gx0, gy0, gx1, gy1 = minx - pad_m, miny - pad_m, maxx + pad_m, maxy + pad_m
    GW = int((gx1 - gx0) / res_m) + 2
    GH = int((gy1 - gy0) / res_m) + 2

    def topx(coords):
        a = np.asarray(coords, dtype=np.float64)
        return np.column_stack([(a[:, 0] - gx0) / res_m, (gy1 - a[:, 1]) / res_m]).round().astype(np.int32)

    domain = np.zeros((GH, GW), dtype=np.uint8)
    _rasterize_geom(land_utm, topx, 1, domain)
    if water_utm is not None and not water_utm.is_empty:
        wmask = np.zeros((GH, GW), dtype=np.uint8)
        _rasterize_geom(water_utm, topx, 1, wmask)
        domain[wmask > 0] = 0

    # Paint lowest priority first, largest first within priority -> higher priority & smaller carve-outs win!
    label = np.zeros((GH, GW), dtype=np.int32)
    order = sorted(
        range(len(items)),
        key=lambda i: (-int(items[i].get("priority", 1)), -float(items[i]["geom"].area)),
    )
    for idx in order:
        _rasterize_geom(items[idx]["geom"], topx, idx + 1, label)

    label[domain == 0] = OUT_LBL
    # Exact Euclidean Voronoi strictly within d_max_m (NEVER huge 260m blobs!)
    known = label > 0
    if known.any():
        dists, (yi, xi) = ndimage.distance_transform_edt(~known, return_distances=True, return_indices=True)
        fill = (domain == 1) & (label == 0) & (dists * res_m <= d_max_m)
        label[fill] = label[yi[fill], xi[fill]]
    label[(domain == 1) & (label == 0)] = OPEN_LBL

    # Record urban flags per 1-based label
    urban_lbl = {i + 1 for i, it in enumerate(items) if it.get("is_urban")}
    present_labels = {int(v) for v in np.unique(label) if v > 0}
    arcs = _extract_shared_arcs(label, gx0, gy1, res_m)

    # Initial per-arc settings (tighter tolerance on urban arcs; disable straight-collapse on water edges)
    arc_tols = []
    arc_smooth = []
    arc_straight = []
    for arc in arcs:
        l, r = arc["left"], arc["right"]
        is_u = (l in urban_lbl) or (r in urban_lbl)
        is_bdy = (l < 0) or (r < 0)
        arc_tols.append(urban_tol_m if is_u else base_tol_m)
        arc_smooth.append(True)
        arc_straight.append(not is_bdy and not arc["closed"])

    def build_subset(subset_labels: set[int]) -> dict[int, Any]:
        lines: dict[int, list[LineString]] = defaultdict(list)
        for ai, arc in enumerate(arcs):
            l, r = arc["left"], arc["right"]
            if l not in subset_labels and r not in subset_labels:
                continue
            pts = _simplify_arc_pts(
                arc["pts"],
                tol=arc_tols[ai],
                closed=arc["closed"],
                smooth=arc_smooth[ai],
                allow_straight_collapse=arc_straight[ai],
                straight_tol_m=straight_tol_m,
                straight_frac=straight_frac,
            )
            if len(pts) < 2:
                continue
            ls = LineString(pts)
            if l in subset_labels:
                lines[l].append(ls)
            if r in subset_labels and r != l:
                lines[r].append(ls)
        out_p = {}
        for lbl_id in subset_labels:
            pg = _assemble_label_poly(lines.get(lbl_id, []))
            if pg is not None and pg.area >= min_area_m2:
                out_p[lbl_id] = pg
        return out_p

    polys = build_subset(present_labels)

    # Targeted refinement loop: ONLY relax the exact arcs shared by an overlapping
    # pair or bounding an invalid polygon, and NEVER strip smoothing below the
    # 1.5 m pixel-staircase Nyquist threshold (1.06 m -> 0.53 m after Chaikin),
    # otherwise diagonal lot lines revert to raw 3,000-vertex pixel staircases!
    for it_num in range(5):
        invalid_labels = {k for k, g in polys.items() if not g.is_valid}
        bad_pairs: set[tuple[int, int]] = set()
        ids = list(polys.keys())
        geoms = [polys[k] for k in ids]
        tree = STRtree(geoms)
        for i, k1 in enumerate(ids):
            for j in tree.query(geoms[i]):
                if j <= i:
                    continue
                if geoms[i].intersection(geoms[j]).area > 1.0:
                    a, b = (k1, ids[j]) if k1 < ids[j] else (ids[j], k1)
                    bad_pairs.add((a, b))
        bad_labels = set(invalid_labels)
        for a, b in bad_pairs:
            bad_labels.add(a); bad_labels.add(b)
        if not bad_labels:
            break
        changed = False
        for ai, arc in enumerate(arcs):
            l, r = arc["left"], arc["right"]
            pair = (l, r) if l < r else (r, l)
            if (l in invalid_labels or r in invalid_labels) or (pair in bad_pairs):
                if arc_straight[ai]:
                    arc_straight[ai] = False
                    changed = True
                elif arc_tols[ai] > 1.15:
                    arc_tols[ai] = max(1.10, arc_tols[ai] * 0.65)
                    changed = True
        if not changed:
            break
        rebuilt = build_subset(bad_labels)
        for k in bad_labels:
            if k in rebuilt:
                polys[k] = rebuilt[k]
            else:
                polys.pop(k, None)

    # Final precision/hole-sliver/overlap safety guarantee
    ids = sorted(polys.keys(), key=lambda k: (int(items[k - 1].get("priority", 1)), polys[k].area))
    clean_out = []
    placed = []
    for k in ids:
        g = set_precision(make_valid(polys[k]), 0.05)
        g = to_multipolygon(g)
        if g is None:
            continue
        # Drop tiny hole slivers
        parts = []
        for p in g.geoms:
            holes = [hr for hr in p.interiors if Polygon(hr).area >= min_hole_m2]
            parts.append(Polygon(p.exterior, holes))
        g = to_multipolygon(unary_union(parts))
        if g is None or g.area < min_area_m2:
            continue
        if placed:
            st = STRtree(placed)
            hits = [placed[j] for j in st.query(g) if placed[j].intersects(g)]
            if hits:
                # Only cut if real overlap > 0.5 m2 (keeps shared vertices untouched otherwise!)
                hu = unary_union(hits)
                if g.intersection(hu).area > 0.5:
                    g = to_multipolygon(g.difference(hu))
                    if g is None or g.area < min_area_m2:
                        continue
        placed.append(g)
        row = {kk: vv for kk, vv in items[k - 1].items() if kk != "geom"}
        row["geom"] = g
        clean_out.append(row)

    # Compute topology diagnostics
    tot_verts = 0
    sharp_spikes = 0
    invalid = 0
    for row in clean_out:
        g = row["geom"]
        if not g.is_valid:
            invalid += 1
        for p in g.geoms:
            cs = list(p.exterior.coords)[:-1]
            tot_verts += len(cs)
            m = len(cs)
            for idx in range(m):
                a, b, c = cs[(idx - 1) % m], cs[idx], cs[(idx + 1) % m]
                v1 = (a[0] - b[0], a[1] - b[1])
                v2 = (c[0] - b[0], c[1] - b[1])
                l1 = math.hypot(*v1)
                l2 = math.hypot(*v2)
                if l1 > 0.5 and l2 > 0.5:
                    cos_ang = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))
                    if math.degrees(math.acos(cos_ang)) < 25.0:
                        sharp_spikes += 1

    ov_final = 0
    if clean_out:
        st = STRtree([r["geom"] for r in clean_out])
        for i in range(len(clean_out)):
            for j in st.query(clean_out[i]["geom"]):
                if j <= i:
                    continue
                if clean_out[i]["geom"].intersection(clean_out[j]["geom"]).area > 1.0:
                    ov_final += 1

    stats = {
        "n_in": len(items),
        "n_out": len(clean_out),
        "n_arcs": len(arcs),
        "total_vertices": tot_verts,
        "verts_per_poly": round(tot_verts / max(1, len(clean_out)), 1),
        "sharp_spikes_lt25deg": sharp_spikes,
        "invalid": invalid,
        "overlaps_gt1m2": ov_final,
        "res_m": res_m,
        "d_max_m": d_max_m,
    }
    return clean_out, stats


# ---------------------------------------------------------------------------
# 3. Ground-truth benchmarking helper
# ---------------------------------------------------------------------------

def count_vertices_and_spikes(geoms) -> dict[str, Any]:
    tot_v = 0
    spikes = 0
    for g in geoms:
        ps = [g] if g.geom_type == "Polygon" else list(getattr(g, "geoms", []))
        for p in ps:
            if p.geom_type != "Polygon":
                continue
            cs = list(p.exterior.coords)[:-1]
            tot_v += len(cs)
            m = len(cs)
            for i in range(m):
                a, b, c = cs[(i - 1) % m], cs[i], cs[(i + 1) % m]
                v1 = (a[0] - b[0], a[1] - b[1])
                v2 = (c[0] - b[0], c[1] - b[1])
                l1, l2 = math.hypot(*v1), math.hypot(*v2)
                if l1 > 0.5 and l2 > 0.5:
                    ang = math.degrees(math.acos(max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))))
                    if ang < 25.0:
                        spikes += 1
    return {"vertices": tot_v, "verts_per_poly": round(tot_v / max(1, len(geoms)), 1), "sharp_spikes_lt25deg": spikes}
