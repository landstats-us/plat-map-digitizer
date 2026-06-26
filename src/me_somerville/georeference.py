"""Stage 4: georeference the assembled parcels and emit world-coordinate GeoJSON.

  1. assemble every sheet's parcels + town line into the common feet frame
     (using the offsets from assemble.py)
  2. fit the assembled MUNICIPAL town line to the Census cousub boundary by
     trimmed rigid ICP with the scale FIXED at 0.3048 m/ft (we know feet->meters
     exactly; only the small map-north vs UTM-north rotation + the translation are
     unknown). Trimming rejects stray magenta segments / seam mis-stitches.
  3. de-duplicate parcels drawn on more than one sheet (own copy preferred over the
     tan "adjacent map parcel" copy) by polygon overlap
  4. attach lot id + labeled acreage from OCR (point-in-polygon)
  5. transform to UTM 19N -> WGS84 and write newline-delimited GeoJSON

Outputs: data/georef/transforms.json, output/somerville/parcels.geojsonl (+ _raw, per-sheet)
"""
from __future__ import annotations
import json, os
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, Point, mapping
from shapely.strtree import STRtree
import config as C
import geo_utils as G

M_PER_FT = C.M_PER_FT


# ---------- assemble common-frame geometry ----------
def assemble():
    off = json.load(open(os.path.join(C.GEOREF_DIR, "offsets.json")))["offsets"]
    parcels = []; townline = []
    for s, (ox, oy) in off.items():
        ex = json.load(open(os.path.join(C.WORK_DIR, f"{s}.extract.json")))
        H = ex["page_pts"][1]; ftpt = ex["ft_per_pt"]
        for p in ex["parcels"]:
            ring = [(x * ftpt + ox, (H - y) * ftpt + oy) for x, y in p["rings"][0]]
            try:
                g = Polygon(ring)
                if not g.is_valid:
                    g = g.buffer(0)
                if g.geom_type != "Polygon" or g.area <= 0:
                    continue
            except Exception:
                continue
            parcels.append({"sheet": s, "origin": p["origin"], "poly": g,
                            "area_ft2": g.area})
        for pl in ex["townline"]:
            for x, y in pl:
                townline.append((x * ftpt + ox, (H - y) * ftpt + oy))
    return parcels, np.array(townline), off


# ---------- fit town line -> cousub (trimmed rigid ICP, fixed scale) ----------
def _rigid(A, B):
    mA, mB = A.mean(0), B.mean(0)
    M = (A - mA).T @ (B - mB)
    U, S, Vt = np.linalg.svd(M)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1; R = Vt.T @ U.T
    return R, mB - R @ mA


def fit_cousub(townline_ft):
    src = townline_ft * M_PER_FT                      # feet -> meters (scale fixed)
    cou = G.load_cousub_utm()
    tgt = G.resample_ring(np.array(cou.exterior.coords), 2000)
    tree = cKDTree(tgt)

    def tricp(R, t, iters=60, keep=0.75):
        for _ in range(iters):
            m = (R @ src.T).T + t
            d, idx = tree.query(m)
            thr = np.quantile(d, keep); sel = d <= thr
            R, t = _rigid(src[sel], tgt[idx][sel])
        m = (R @ src.T).T + t; d, idx = tree.query(m)
        inl = d <= np.quantile(d, keep)
        return R, t, float(np.sqrt((d[inl] ** 2).mean())), float(np.median(d))

    mu_s, mu_t = src.mean(0), tgt.mean(0)
    best = None
    for deg in range(-25, 26, 2):
        th = np.radians(deg); c, sn = np.cos(th), np.sin(th)
        R0 = np.array([[c, -sn], [sn, c]])
        R, t, rms, med = tricp(R0, mu_t - R0 @ mu_s, 50)
        if best is None or rms < best[2]:
            best = (R, t, rms, med, deg)
    R, t, rms, med, deg0 = best
    return {"R": R.tolist(), "t": t.tolist(), "scale_m_per_ft": M_PER_FT,
            "rms_m": round(rms, 1), "median_m": round(med, 1),
            "rotation_deg": round(G.rotation_angle_deg(R), 3),
            "n_townline_pts": len(src)}


def make_transform(fit):
    R = np.array(fit["R"]); t = np.array(fit["t"]); s = fit["scale_m_per_ft"]

    def ft_to_utm(coords):
        a = np.asarray(coords, float) * s
        return (R @ a.T).T + t
    return ft_to_utm


# ---------- de-duplicate cross-sheet copies ----------
COVER_FRAC = 0.35        # drop a copy if >35% of it is already covered by kept parcels


def dedup(parcels):
    """Greedy coverage-based de-duplication. Process the most authoritative/complete
    copies first (own before adjacent, then largest first) and keep a growing set of
    near-disjoint parcels: a candidate is dropped if the kept set already covers more
    than COVER_FRAC of its area, OR it is a shape fingerprint (≈equal area+perimeter,
    nearby centroid) of a kept parcel. This collapses the coarse-R/fine-U copies of
    the same lot — even when they are offset by stitch error and only partially
    overlap — while abutting *distinct* neighbours (≈0 overlap) are all kept."""
    for p in parcels:
        p["perim_ft"] = p["poly"].length
        p["cent"] = p["poly"].centroid
    order = sorted(range(len(parcels)),
                   key=lambda i: (parcels[i]["origin"] != "own", -parcels[i]["area_ft2"]))
    kept = []; kept_geoms = []
    kb = np.empty((0, 4))                     # bounds of kept geoms for fast prefilter
    for i in order:
        p = parcels[i]; g = p["poly"]; b = g.bounds; ga = g.area
        dup_of = None; covered = 0.0
        if len(kept):
            hit = ((kb[:, 0] <= b[2]) & (kb[:, 2] >= b[0]) &
                   (kb[:, 1] <= b[3]) & (kb[:, 3] >= b[1])).nonzero()[0]
            for j in hit:
                kp = kept[j]
                if (abs(ga - kp["area_ft2"]) < 0.06 * max(ga, kp["area_ft2"]) and
                        abs(p["perim_ft"] - kp["perim_ft"]) < 0.10 * max(p["perim_ft"], kp["perim_ft"]) and
                        p["cent"].distance(kp["cent"]) < 500):
                    dup_of = j; break
                inter = g.intersection(kept_geoms[j]).area
                covered += inter
                if covered > COVER_FRAC * ga:
                    dup_of = j; break
        if dup_of is None:
            p["dup_sheets"] = [p["sheet"]]
            kept.append(p); kept_geoms.append(g)
            kb = np.vstack([kb, np.array(b)])
        else:
            kept[dup_of]["dup_sheets"].append(p["sheet"])
    return kept


# ---------- drop non-parcel artifacts (roads / streams / labels) ----------
def drop_artifacts(kept):
    """Remove things that are not real parcels: thin slivers left by a doubled
    boundary line or a road/stream traced as a loop (very low compactness), and
    tiny boxes / character-outline fragments (very small area). Only UNLABELED
    candidates are eligible — a parcel with a lot id is real. Compactness is judged
    on the PRE-CLIP geometry (clipping a parcel to the wiggly town line legitimately
    makes it thin, so the clipped shape must not be used here)."""
    out = []; dropped = []
    for p in kept:
        g = p["poly"]
        comp = 4 * 3.141592653589793 * g.area / (g.length ** 2) if g.length else 1.0
        ac = p["area_ft2"] / 43560.0
        if p.get("lot_id") is None and (comp < 0.12 or ac < 0.05):
            dropped.append((p["sheet"], round(ac, 3), round(comp, 3)))
            continue
        out.append(p)
    return out, dropped


# ---------- attributes from OCR (common feet frame) ----------
def load_tokens_common(off):
    """OCR tokens (lot/acreage) placed into the common feet frame."""
    lots = []; acres = []
    for s, (ox, oy) in off.items():
        path = os.path.join(C.WORK_DIR, f"{s}.ocr.json")
        if not os.path.exists(path):
            continue
        ex = json.load(open(os.path.join(C.WORK_DIR, f"{s}.extract.json")))
        H = ex["page_pts"][1]; ftpt = ex["ft_per_pt"]
        for tk in json.load(open(path))["tokens"]:
            X = tk["x"] * ftpt + ox; Y = (H - tk["y"]) * ftpt + oy
            if tk["kind"] == "lot":
                lots.append((Point(X, Y), tk["val"], s))
            elif tk["kind"] == "acreage":
                acres.append((Point(X, Y), float(tk["val"]), s))
    return lots, acres


def assign_attributes(kept, off):
    lots, acres = load_tokens_common(off)
    geoms = [p["poly"] for p in kept]
    tree = STRtree(geoms)
    for p in kept:
        p["lot_id"] = None; p["acreage_label"] = None
    # acreage: token must lie in the parcel
    for pt, val, sheet in acres:
        for j in tree.query(pt):
            j = int(j)
            if geoms[j].contains(pt):
                # prefer a token from the parcel's own/home sheet set
                if kept[j]["acreage_label"] is None or sheet in kept[j]["dup_sheets"]:
                    kept[j]["acreage_label"] = val
                break
    for pt, val, sheet in lots:
        for j in tree.query(pt):
            j = int(j)
            if geoms[j].contains(pt):
                if kept[j]["lot_id"] is None or sheet in kept[j]["dup_sheets"]:
                    kept[j]["lot_id"] = val
                break
    return kept


# ---------- output ----------
def to_feature(p, ft_to_utm, pid, cousub_utm):
    """Transform a parcel to UTM, CLIP it to the cousub boundary so parcels along the
    town line follow it exactly (and neighbour-town overhang is removed), then emit
    WGS84. Returns None if the parcel is essentially outside the town."""
    poly_utm = Polygon(ft_to_utm(list(p["poly"].exterior.coords)))
    if not poly_utm.is_valid:
        poly_utm = poly_utm.buffer(0)
    full_ac = poly_utm.area / 4046.8564224
    clipped = poly_utm.intersection(cousub_utm)
    if clipped.is_empty or clipped.area < max(100.0, 0.02 * poly_utm.area):
        return None
    was_clipped = clipped.area < 0.999 * poly_utm.area
    poly_geo = G.to_geo(clipped)
    props = {"id": pid, "lot_id": p.get("lot_id"),
             "acreage_label": p.get("acreage_label"),
             "area_acres_geom": round(G.geodesic_area_acres(poly_geo), 3),
             "area_acres_scale": round(p["area_ft2"] / 43560.0, 3),
             "area_acres_full": round(full_ac, 3),
             "sheet": p["sheet"], "origin": p["origin"],
             "clipped": was_clipped, "n_sheets": len(set(p["dup_sheets"]))}
    return {"type": "Feature", "properties": props, "geometry": mapping(poly_geo)}


def main():
    print("Assembling common-frame parcels + town line...")
    parcels, townline, off = assemble()
    print(f"  {len(parcels)} raw parcels, {len(townline)} town-line points")

    print("Fitting town line -> cousub (trimmed rigid ICP, fixed feet->m scale)...")
    fit = fit_cousub(townline)
    print(f"  rms={fit['rms_m']} m  median={fit['median_m']} m  rotation={fit['rotation_deg']} deg")
    with open(os.path.join(C.GEOREF_DIR, "transforms.json"), "w") as f:
        json.dump(fit, f, indent=1)
    ft_to_utm = make_transform(fit)

    print("De-duplicating cross-sheet parcel copies...")
    kept = dedup(parcels)
    print(f"  {len(parcels)} -> {len(kept)} unique parcels")

    print("Assigning lot id / acreage from OCR...")
    kept = assign_attributes(kept, off)
    nlot = sum(1 for p in kept if p["lot_id"])
    nac = sum(1 for p in kept if p["acreage_label"])
    print(f"  {nlot} with lot id, {nac} with labeled acreage")

    print("Dropping non-parcel artifacts (roads/streams/labels: unlabeled thin/tiny)...")
    kept, dropped = drop_artifacts(kept)
    print(f"  dropped {len(dropped)}: {dropped}")
    print(f"  {len(kept)} parcels remain")

    print("Transforming to WGS84, clipping to the cousub boundary, writing GeoJSONL...")
    cousub_utm = G.load_cousub_utm()
    if not cousub_utm.is_valid:
        cousub_utm = cousub_utm.buffer(0)
    feats = []
    for p in kept:
        f = to_feature(p, ft_to_utm, len(feats), cousub_utm)
        if f is not None:
            feats.append(f)
    print(f"  {len(kept)} -> {len(feats)} parcels after clipping to the town boundary")
    G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    # per-sheet (by home sheet)
    by_sheet = {}
    for f in feats:
        by_sheet.setdefault(f["properties"]["sheet"], []).append(f)
    for s, fs in by_sheet.items():
        G.write_geojsonl(fs, os.path.join(C.OUTPUT_DIR, f"parcels_{s}.geojsonl"))
    print(f"Wrote output/somerville/parcels.geojsonl ({len(feats)} parcels) + {len(by_sheet)} per-sheet files")


if __name__ == "__main__":
    main()
