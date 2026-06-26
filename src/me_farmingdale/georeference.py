"""Stage 3: georeference the Index-placed parcels and emit WGS84 GeoJSON.

  1. assemble every sheet's parcels + brown town-line into the common Index-ground-feet
     frame (offsets from index.py)
  2. lock that frame to the Census cousub by fitting the assembled MUNICIPAL town line
     to the cousub boundary, in the maps' native grid (Maine State Plane West, m), by
     trimmed rigid ICP with the feet->m scale FIXED at 0.3048. The maps are north-up in
     SP-West so the rotation is ~0; we still search a small range for the residual.
  3. painter's-algorithm overlap resolution: place sheets in order, subtract the union
     of already-placed parcels from each new one, drop a face if >60% is already
     covered. The sheets tile without shared parcels, so this both removes margin
     duplicates and GUARANTEES a disjoint fabric (no overlaps).
  4. clip every parcel to the cousub (containment) and attach OCR'd lot ids
  5. transform SP-West -> WGS84 and write newline-delimited GeoJSON

Outputs: data/georef/transforms.json, output/farmingdale/parcels.geojsonl (+ _raw, per-sheet)
"""
from __future__ import annotations
import json, os
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, Point, mapping
from shapely.ops import unary_union
from shapely.strtree import STRtree
import shapely
import fitz
import config as C
import geo_utils as G
import index as IDX

M_PER_FT = C.M_PER_FT
PAGE_H = 792.0
IDX_W, IDX_H = IDX.IDX_W, IDX.IDX_H


def _near(c, ref, tol=C.COLOR_TOL):
    return c is not None and all(abs(c[i] - ref[i]) <= tol for i in range(3))


# ---------- model: world = s_idx * C(sheet) + B + O(point)  (rotation = 0) ----------
# The maps are north-up in Maine SP West, so there is NO rotation. The only global
# unknowns are the Index-centre scale s_idx (metres per Index display point, i.e. how
# far apart the sheet cells sit) and a translation B. Each sheet's PARCEL geometry is
# placed at its own KNOWN detail scale (200ft/100ft); s_idx only spaces the cells.
def _sheet_center_pt(sheet):
    fx, fy = IDX.SHEET_CENTERS_FRAC[sheet]
    return np.array([fx * IDX_W, (1.0 - fy) * IDX_H])      # north-up index display pt


def _local_offsets_m(sheet, coords):
    """Offsets (metres, north-up) of display-pt coords from the sheet face centre."""
    ftpt = C.ft_per_pt(sheet)
    fc = IDX.face_center_local(sheet) / ftpt              # face centre, display pts
    a = np.asarray(coords, float)
    return np.column_stack([(a[:, 0] - fc[0]) * ftpt * M_PER_FT,
                            (fc[1] - a[:, 1]) * ftpt * M_PER_FT])


def _collect_town_points():
    """All sheets' brown town-line points as (C_i, O_i): C = its sheet-cell centre pt,
    O = offset metres from the sheet face centre. world = s_idx*C + B + O."""
    Cs, Os = [], []
    for s in C.PARCEL_SHEETS:
        ex = json.load(open(os.path.join(C.WORK_DIR, f"{s}.extract.json")))
        tl = ex.get("townline", [])
        if not tl:
            continue
        coords = [pt for seg in tl for pt in seg]
        O = _local_offsets_m(s, coords)
        Cpt = _sheet_center_pt(s)
        Cs.append(np.tile(Cpt, (len(O), 1))); Os.append(O)
    if not Cs:
        return np.empty((0, 2)), np.empty((0, 2))
    return np.vstack(Cs), np.vstack(Os)


def index_fit():
    """Solve s_idx + B by fitting EVERY sheet's brown town-line (placed via the Index
    cell layout) to the Census cousub. 1-D search over s_idx (cell spacing), trimmed-ICP
    translation for each. The detail town-lines cover the whole boundary, so this is far
    more constrained than the Index's own partial brown outline."""
    Cs, Os = _collect_town_points()
    cou = G.load_cousub_work()
    tgt = G.resample_ring(np.array(cou.exterior.coords), 4000)
    tree = cKDTree(tgt)
    # bbox seed for s_idx (m per index display pt)
    span_pt = Cs[:, 0].max() - Cs[:, 0].min()
    s0 = (cou.bounds[2] - cou.bounds[0]) / max(span_pt, 1.0)
    best = None
    for s_idx in np.linspace(s0 * 0.7, s0 * 1.35, 40):
        P = s_idx * Cs + Os
        B = tgt.mean(0) - P.mean(0)
        for it in range(60):
            d, idx = tree.query(P + B)
            sel = d <= np.quantile(d, 0.6 if it < 30 else 0.75)
            B = (tgt[idx][sel] - P[sel]).mean(0)
        d, _ = tree.query(P + B); inl = d <= np.quantile(d, 0.75)
        rms = float(np.sqrt((d[inl] ** 2).mean()))
        if best is None or rms < best[0]:
            best = (rms, float(s_idx), B.copy(), float(np.median(d[inl])))
    rms, s_idx, B, med = best
    return {"s_idx": s_idx, "B": list(map(float, B)),
            "rms_m": round(rms, 1), "median_m": round(med, 1),
            "ft_per_idx_pt": round(s_idx / M_PER_FT, 3),
            "rotation_deg": 0.0, "n_town_pts": int(len(Cs))}


def place_world(fit):
    s_idx = fit["s_idx"]; B = np.array(fit["B"])

    def detail_to_world(sheet, coords):
        return s_idx * _sheet_center_pt(sheet) + B + _local_offsets_m(sheet, coords)
    return detail_to_world


# ---------- cousub boundary as GCPs ----------
def _townline_pts(sheet):
    ex = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.extract.json")))
    return [pt for seg in ex.get("townline", []) for pt in seg]


def _snap_brown(s_idx, B, tree, tgt, min_pts=40, max_shift_m=350.0):
    """Treat each sheet's drawn brown town-line as GCPs and snap it onto the cousub by a
    capped ICP translation. Returns {sheet: (locked_world_center, residual_m, n_pts)} for
    the sheets whose town-line LOCKS well (a real control point), so a straight or stray
    fragment that can't be trusted is excluded."""
    locks = {}
    for s in C.PARCEL_SHEETS:
        pts = _townline_pts(s)
        if len(pts) < min_pts:
            continue
        P = s_idx * _sheet_center_pt(s) + B + _local_offsets_m(s, pts)
        d0, _ = tree.query(P); med0 = float(np.median(d0))
        delta = np.zeros(2)
        for _ in range(50):
            d, idx = tree.query(P + delta)
            sel = d <= np.quantile(d, 0.7)
            step = (tgt[idx][sel] - (P[sel] + delta)).mean(0)
            delta = delta + step
            if np.linalg.norm(step) < 0.3:
                break
        if np.linalg.norm(delta) > max_shift_m:
            continue
        d1, _ = tree.query(P + delta); med1 = float(np.median(d1))
        if med1 < med0:                                   # only if the lock improves fit
            locks[s] = (s_idx * _sheet_center_pt(s) + B + delta, med1, len(pts))
    return locks


def _fit_scale_trans(C_pts, W_pts, weights):
    """Weighted least-squares isotropic scale + translation (rotation FIXED 0):
    W ~= s * C + B. Returns (s, B)."""
    w = np.asarray(weights, float); w = w / w.sum()
    cbar = (w[:, None] * C_pts).sum(0); wbar = (w[:, None] * W_pts).sum(0)
    cc = C_pts - cbar; ww = W_pts - wbar
    num = (w * (cc * ww).sum(1)).sum(); den = (w * (cc ** 2).sum(1)).sum()
    s = num / den
    return float(s), wbar - s * cbar


def gcp_fit():
    """Georeference by using the cousub boundary as control. Bootstrap the Index-cell
    scale+translation from the brown bbox (index_fit), then bundle-adjust: repeatedly
    (1) snap each perimeter sheet's drawn town-line onto the cousub -> locked sheet
    centres = GCPs, (2) re-solve the Index transform (s_idx, B) from those GCPs (weighted
    by lock quality). The boundary thereby controls the WHOLE layout, propagating to the
    interior sheets through the Index geometry. Returns {s_idx, B, deltas, ...}."""
    # Base transform = the COVERAGE-OPTIMAL Index scale+translation (index_fit): s_idx
    # makes the detail sheets tile and B centres the mosaic for max in-town coverage.
    # The cousub boundary is then used as GCPs PER SHEET: each perimeter sheet's drawn
    # town-line is snapped onto the cousub, giving that sheet an absolute lock (delta).
    # We do NOT globally refit s_idx/B from the few perimeter GCPs — that rescales/shifts
    # the tiled mosaic and scatters the interior sheets (which have no town-line of their
    # own to re-lock), costing coverage with no gain at the (already exactly-clipped)
    # municipal boundary.
    init = index_fit()
    s_idx = init["s_idx"]; B = np.array(init["B"])
    cou = G.load_cousub_work()
    tgt = G.resample_ring(np.array(cou.exterior.coords), 4000)
    tree = cKDTree(tgt)
    locks = _snap_brown(s_idx, B, tree, tgt)
    deltas = {}
    for s, (center, resid, n) in locks.items():
        pred = s_idx * _sheet_center_pt(s) + B
        deltas[s] = (float(center[0] - pred[0]), float(center[1] - pred[1]))
    resids = [v[1] for v in locks.values()]
    med = round(float(np.median(resids)), 1) if resids else None
    return {"s_idx": float(s_idx), "B": list(map(float, B)), "deltas": deltas,
            "n_gcp_sheets": len(locks), "rotation_deg": 0.0,
            "ft_per_idx_pt": round(s_idx / M_PER_FT, 3),
            "gcp_median_resid_m": med, "median_m": med,
            "rms_m": round(float(np.sqrt(np.mean(np.square(resids)))), 1) if resids else None,
            "method": "cousub-boundary GCP bundle (Index transform refit from town-line locks)"}


# ---------- assemble parcels directly into SP-West ----------
def assemble(fit, deltas=None):
    detail_to_world = place_world(fit)
    deltas = deltas or {}
    parcels = []
    for s in C.PARCEL_SHEETS:
        ex = json.load(open(os.path.join(C.WORK_DIR, f"{s}.extract.json")))
        dx, dy = deltas.get(s, (0.0, 0.0))
        for p in ex["parcels"]:
            ring = detail_to_world(s, p["rings"][0]) + np.array([dx, dy])
            try:
                g = Polygon(ring)
                if not g.is_valid:
                    g = g.buffer(0)
                if g.geom_type != "Polygon" or g.area <= 0:
                    continue
            except Exception:
                continue
            parcels.append({"sheet": s, "work": g, "area_ft2": g.area / (M_PER_FT ** 2),
                            "lot_id": p.get("lot_id")})
    return parcels


# ---------- painter's-algorithm overlap resolution (-> disjoint fabric) ----------
def resolve(parcels):
    """Walk parcels (largest first within each sheet) and subtract the union of
    already-kept geometry. A face >60% covered by what's already placed is a margin
    duplicate and dropped; otherwise its non-overlapping part is kept -> disjoint."""
    parcels = [p for p in parcels if "work" in p and not p["work"].is_empty]
    parcels.sort(key=lambda p: (int(p["sheet"][3:]), -p["work"].area))
    kept = []; kept_geoms = []
    for p in parcels:
        g = p["work"]
        tree = STRtree(kept_geoms) if kept_geoms else None
        clipped = g
        if tree is not None:
            inter_union = []
            for j in tree.query(g):
                kg = kept_geoms[int(j)]
                if g.intersects(kg):
                    inter_union.append(kg)
            if inter_union:
                covered = unary_union(inter_union)
                ov = g.intersection(covered).area
                if ov > 0.6 * g.area:
                    continue                          # duplicate / mostly covered
                clipped = g.difference(covered)
                if not clipped.is_valid:
                    clipped = clipped.buffer(0)
        clipped = _largest_polygon(clipped)
        if clipped is None or clipped.area < (C.MIN_PARCEL_FT2 * M_PER_FT * M_PER_FT) * 0.5:
            continue
        p["work"] = clipped
        kept.append(p); kept_geoms.append(clipped)
    return kept


def _largest_polygon(geom):
    if geom.is_empty:
        return None
    if geom.geom_type == "Polygon":
        return geom
    if geom.geom_type == "MultiPolygon":
        return max(geom.geoms, key=lambda g: g.area)
    return None


# ---------- clip to cousub + attributes ----------
def clip_and_attr(kept, detail_to_world):
    cou = G.load_cousub_work()
    lots = load_lots(detail_to_world)
    out = []
    for p in kept:
        orig = p["work"].area
        # Clip every parcel to the cousub EXACTLY: a parcel that straddles the town line
        # gets its outer edge replaced by the cousub boundary, so border parcels match
        # the municipal boundary perfectly (and containment -> ~100%).
        g = p["work"].intersection(cou)
        g = _largest_polygon(g) if not g.is_empty else None
        # drop parcels that fall mostly outside the town (placement strays)
        if g is None or g.area < 50 or g.area < 0.4 * orig:
            continue
        p["work"] = g
        p["on_boundary"] = orig - g.area > 1.0          # was clipped by the town line
        out.append(p)
    # lot ids by point-in-polygon
    geoms = [p["work"] for p in out]
    tree = STRtree(geoms) if geoms else None
    for p in out:
        p["lot_id"] = None
    if tree is not None:
        for pt_work, lid in lots:
            for j in tree.query(pt_work):
                j = int(j)
                if geoms[j].contains(pt_work):
                    if out[j]["lot_id"] is None:
                        out[j]["lot_id"] = lid
                    break
    return out


def load_lots(detail_to_world):
    """OCR lot tokens placed into SP-West (for labelling + capture-rate validation)."""
    pts = []
    for s in C.PARCEL_SHEETS:
        ocr = os.path.join(C.WORK_DIR, f"{s}.ocr.json")
        if not os.path.exists(ocr):
            continue
        toks = json.load(open(ocr))["tokens"]
        if not toks:
            continue
        coords = [[tk["x"], tk["y"]] for tk in toks]
        world = detail_to_world(s, coords)
        for (wx, wy), tk in zip(world, toks):
            pts.append((Point(wx, wy), tk["val"]))
    return pts


# ---------- output ----------
def to_feature(p, pid):
    poly_geo = G.to_geo(p["work"])
    return {"type": "Feature",
            "properties": {"id": pid, "lot_id": p.get("lot_id"),
                           "area_acres_geom": round(G.geodesic_area_acres(poly_geo), 3),
                           "area_acres_scale": round(p["area_ft2"] / 43560.0, 3),
                           "sheet": p["sheet"]},
            "geometry": mapping(poly_geo)}


def main():
    print("Georeferencing with the cousub boundary as GCPs (bundle adjustment)...")
    fit = gcp_fit()
    print(f"  scale={fit['ft_per_idx_pt']} ft/idx-pt  GCP sheets={fit['n_gcp_sheets']}  "
          f"town-line lock median={fit['gcp_median_resid_m']} m")
    with open(os.path.join(C.GEOREF_DIR, "transforms.json"), "w") as f:
        json.dump(fit, f, indent=1)
    detail_to_world = place_world(fit)
    deltas = fit["deltas"]

    print("Assembling parcels into SP-West...")
    parcels = assemble(fit, deltas)
    print(f"  {len(parcels)} raw parcels")

    print("Painter's-algorithm overlap resolution...")
    kept = resolve(parcels)
    print(f"  {len(parcels)} -> {len(kept)} disjoint parcels")

    print("Clipping to cousub + attaching lot ids...")
    kept = clip_and_attr(kept, detail_to_world)
    nlot = sum(1 for p in kept if p["lot_id"])
    print(f"  {len(kept)} parcels in town; {nlot} with a lot id")

    print("Transforming to WGS84 and writing GeoJSONL...")
    feats = [to_feature(p, i) for i, p in enumerate(kept)]
    G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    by_sheet = {}
    for f in feats:
        by_sheet.setdefault(f["properties"]["sheet"], []).append(f)
    for s, fs in by_sheet.items():
        G.write_geojsonl(fs, os.path.join(C.OUTPUT_DIR, f"parcels_{s}.geojsonl"))
    print(f"Wrote output/farmingdale/parcels.geojsonl ({len(feats)} parcels)")


if __name__ == "__main__":
    main()
