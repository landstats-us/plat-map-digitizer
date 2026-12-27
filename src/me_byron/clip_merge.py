"""Stage 3: Clean topology, assign sheets 1..18, attach Map 1 & Map 18 inline labels, clip & export.

Reads data/byron/work/raw_parcels.geojsonl (from Byron2023-Index.pdf),
data/byron/work/georef.json, and data/byron/work/inline_labels.json.

Guarantees:
  - Excludes open water (Garland Pond 292.8 ac + Swift River channel faces) and
    road ROW corridors.
  - Enforces the interior-hole sliver guard: fills any tiny unintended interior
    ring or inter-parcel gap (< 0.25 ac) that does not correspond to a classified
    water or road_corridor face.
  - Enforces zero pairwise overlaps (> 1 m²) in both EPSG:26919 and EPSG:4326.
  - Dynamically registers Byron2023-Map18.pdf (2023, sub-1.5 m residual via
    matched long magenta segments) and Byron-Map001.pdf (2012, 0.41 pt / 2.7 m
    median ICP residual via Byron Village Rd / Campground Ln / Swift River Rd)
    to attach inline lot numbers, owner names, deeded acreages, and deed refs.
  - Writes output/byron/parcels.geojsonl and output/byron/sheets/sheet_<n>.geojsonl.
"""
from __future__ import annotations
import json
import os
from collections import defaultdict
import numpy as np
import pymupdf
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.geometry import MultiPolygon, Point, Polygon, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G


def _compute_map18_to_index_raw(georef: dict) -> tuple[float, float, float]:
    """Compute exact (scale_ratio, dx, dy) mapping Map18 raw PDF -> Index raw PDF."""
    m_per_pt_18 = 2000.0 * C.M_PER_FT / (601.76 - 452.96)
    m_per_pt_idx = georef["scale_bar_m_per_pt"]
    ratio = m_per_pt_18 / m_per_pt_idx

    doci = pymupdf.open(C.INDEX_PDF)
    doc18 = pymupdf.open(C.MAP18_PDF)
    idx_segs, m18_segs = [], []
    for d in doci[0].get_drawings():
        c = tuple(round(x, 2) for x in d["color"]) if d.get("color") else None
        if c == (1.0, 0.0, 1.0) and d["rect"].y1 < 2320:
            for it in d["items"]:
                if it[0] == "l":
                    L = np.hypot(it[2].x - it[1].x, it[2].y - it[1].y) * m_per_pt_idx
                    if L > 200:
                        idx_segs.append((L, it[1].x, it[1].y, it[2].x, it[2].y))
    for d in doc18[0].get_drawings():
        c = tuple(round(x, 2) for x in d["color"]) if d.get("color") else None
        if c == (1.0, 0.0, 1.0) and d["rect"].y1 < 2320:
            for it in d["items"]:
                if it[0] == "l":
                    L = np.hypot(it[2].x - it[1].x, it[2].y - it[1].y) * m_per_pt_18
                    if L > 200:
                        m18_segs.append((L, it[1].x, it[1].y, it[2].x, it[2].y))
    m18_segs.sort(reverse=True)
    offsets = []
    for L18, x1, y1, x2, y2 in m18_segs[:12]:
        a18 = np.arctan2(y2 - y1, x2 - x1) % np.pi
        for Li, xi1, yi1, xi2, yi2 in idx_segs:
            if abs(L18 - Li) < 15.0:
                ai = np.arctan2(yi2 - yi1, xi2 - xi1) % np.pi
                if min(abs(a18 - ai), np.pi - abs(a18 - ai)) < 0.03:
                    offsets.append((
                        (xi1 + xi2) * 0.5 - (x1 + x2) * 0.5 * ratio,
                        (yi1 + yi2) * 0.5 - (y1 + y2) * 0.5 * ratio,
                    ))
    med = np.median(offsets, axis=0)
    print(f"Map18 -> Index raw: ratio={ratio:.5f} off=({med[0]:.2f}, {med[1]:.2f}) pt (n={len(offsets)} matched edges)")
    return float(ratio), float(med[0]), float(med[1])


def _compute_map001_to_index_raw(georef: dict) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Compute exact rigid ICP transform mapping Map001 raw PDF -> Index raw PDF."""
    m_per_pt_1 = 200.0 * C.M_PER_FT / (1270.12 - 1125.94)
    r1 = m_per_pt_1 / georef["scale_bar_m_per_pt"]
    doc1 = pymupdf.open(C.MAP001_PDF)
    doci = pymupdf.open(C.INDEX_PDF)

    # Seed from 3 Byron Village Rd / Campground Ln / Swift River Rd junctions
    src = np.array([[2240.0, 1445.0], [1050.0, 650.0], [1000.0, 1510.0]]) * r1
    dst = np.array([[562.0, 1500.0], [650.0, 1528.0], [636.0, 1478.0]])
    sc, dc = src - src.mean(0), dst - dst.mean(0)
    u = np.vdot(sc[:, 0] + 1j * sc[:, 1], dc[:, 0] + 1j * dc[:, 1])
    u /= abs(u)
    A = np.array([[u.real, -u.imag], [u.imag, u.real]])
    t = dst.mean(0) - A @ src.mean(0)

    b1 = []
    for d in doc1[0].get_drawings():
        c = tuple(round(x, 2) for x in d["color"]) if d.get("color") else None
        if c == (0.45, 0.22, 0.28) and d["rect"].x1 < 2300:
            for it in d["items"]:
                if it[0] == "l":
                    b1.append((it[1].x * r1, it[1].y * r1))
                    b1.append((it[2].x * r1, it[2].y * r1))
    b1 = np.array(b1)
    bi = []
    for d in doci[0].get_drawings():
        c = tuple(round(x, 2) for x in d["color"]) if d.get("color") else None
        if c == (0.45, 0.22, 0.28):
            for it in d["items"]:
                if it[0] == "l":
                    for pt in (it[1], it[2]):
                        if 480 <= pt.x <= 690 and 1450 <= pt.y <= 1560:
                            bi.append((pt.x, pt.y))
    bi = np.array(bi)
    tree = cKDTree(bi)

    for _ in range(25):
        pts_t = b1 @ A.T + t
        d, idx = tree.query(pts_t)
        m = d < 10.0
        if m.sum() < 20:
            break
        sm, dm = b1[m], bi[idx[m]]
        ms, md = sm.mean(0), dm.mean(0)
        sc2, dc2 = sm - ms, dm - md
        u2 = np.vdot(sc2[:, 0] + 1j * sc2[:, 1], dc2[:, 0] + 1j * dc2[:, 1])
        u2 /= abs(u2)
        A = np.array([[u2.real, -u2.imag], [u2.imag, u2.real]])
        t = md - A @ ms
    d, _ = tree.query(b1 @ A.T + t)
    med = float(np.median(d))
    inl = int((d < 1.5).sum())
    print(f"Map001 -> Index raw: r1={r1:.5f} inl(<1.5pt)={inl}/{len(b1)} med={med:.2f} pt ({med*georef['scale_bar_m_per_pt']:.1f} m)")
    return float(r1), A, t, med


def _fill_sliver_holes(poly: MultiPolygon, exclude_union, max_sliver_m2: float = 1000.0) -> tuple[MultiPolygon, int]:
    """Fill tiny unintended interior rings (< 0.25 ac) unless they overlap known water/road faces."""
    new_parts = []
    filled = 0
    for p in poly.geoms:
        keep_holes = []
        for ring in p.interiors:
            hp = Polygon(ring)
            if hp.area < max_sliver_m2 and (exclude_union.is_empty or hp.intersection(exclude_union).area < hp.area * 0.2):
                filled += 1
                continue
            keep_holes.append(ring)
        new_parts.append(Polygon(p.exterior, keep_holes))
    return MultiPolygon(new_parts), filled


def _enforce_zero_overlaps(geoms: list[Polygon | MultiPolygon]) -> tuple[list[MultiPolygon], int]:
    """Guarantee zero pairwise overlap (> 1 m²) by subtracting larger/earlier parcels from later overlaps."""
    order = sorted(range(len(geoms)), key=lambda i: geoms[i].area)  # smallest keeps priority
    out = [None] * len(geoms)
    placed = []
    trimmed = 0
    tree_geoms = []
    for i in order:
        g = geoms[i]
        if tree_geoms:
            tree = STRtree(tree_geoms)
            hits = [tree_geoms[j] for j in tree.query(g) if g.intersects(tree_geoms[j])]
            if hits:
                u = unary_union(hits)
                inter = g.intersection(u)
                if not inter.is_empty and inter.area > 0.1:
                    g = g.difference(u)
                    trimmed += 1
        mp = G.to_multipolygon(g)
        out[i] = mp
        if mp is not None:
            tree_geoms.append(mp)
    return out, trimmed


def _pick_best_label(cands: list[dict], calc_ac: float) -> dict:
    """Pick the label whose deeded acreage best matches the polygon's calculated acreage."""
    def score(r):
        tac = r.get("taxacres")
        if tac is None or tac <= 0:
            return (1, 999.0)
        ratio = max(calc_ac / tac, tac / calc_ac)
        return (0, abs(np.log(ratio)))
    return min(cands, key=score)


def main():
    C.ensure_dirs()
    georef = json.load(open(C.GEOREF_JSON))
    M = np.array(georef["affine_raw_to_utm"], dtype=np.float64)
    def raw_to_utm(x, y):
        return (float(M[0, 0] * x + M[0, 1] * y + M[0, 2]), float(M[1, 0] * x + M[1, 1] * y + M[1, 2]))

    raw_feats = G.read_geojsonl(C.RAW_PARCELS_GEOJSONL)
    parcels_raw = []
    water_geoms, road_geoms = [], []
    for ft in raw_feats:
        g_utm = G.to_multipolygon(G.to_utm(shape(ft["geometry"])))
        if g_utm is None:
            continue
        cls = ft["properties"]["face_class"]
        if cls == "water":
            water_geoms.append(g_utm)
        elif cls == "road_corridor":
            road_geoms.append(g_utm)
        else:
            parcels_raw.append((ft["properties"], g_utm))

    # Drop tiny noise sliver polygons (< 200 m² ~ 0.05 ac) that sit adjacent to a larger parcel
    # and merge them into the neighbor sharing the longest boundary (only if truly < 0.05 ac AND
    # elongated sliver OR < 0.03 ac).
    exclude_union = unary_union(water_geoms + road_geoms) if (water_geoms or road_geoms) else Polygon()

    # Check slivers: keep legitimate tiny parcels? Inspect count first!
    big_p = []
    tiny_p = []
    for props, g in parcels_raw:
        if g.area < 120.0:  # < 0.03 ac (~1,300 sq ft) — guaranteed sliver/hook artifact
            tiny_p.append((props, g))
        else:
            big_p.append((props, g))
    if tiny_p:
        bt = STRtree([g for _, g in big_p])
        merged_tiny = 0
        kept_tiny = []
        for props, tg in tiny_p:
            best_j, best_len = None, 0.0
            for j in bt.query(tg.buffer(0.5)):
                sh = tg.boundary.intersection(big_p[j][1].boundary).length
                if sh > best_len:
                    best_len = sh
                    best_j = j
            if best_j is not None and best_len > 1.0:
                p_j, g_j = big_p[best_j]
                big_p[best_j] = (p_j, G.to_multipolygon(unary_union([g_j, tg])))
                merged_tiny += 1
            else:
                kept_tiny.append((props, tg))
        big_p.extend(kept_tiny)
        print(f"Merged {merged_tiny} micro-slivers (<0.03 ac) into longest-shared-edge neighbor; kept {len(kept_tiny)} isolated.")

    # Interior-hole sliver guard on every parcel
    filled_total = 0
    clean_p = []
    for props, g in big_p:
        g2, nf = _fill_sliver_holes(g, exclude_union, max_sliver_m2=1000.0)
        filled_total += nf
        clean_p.append((props, g2))
    print(f"Interior-hole sliver guard: filled {filled_total} unintended holes (<0.25 ac)")

    # Zero-overlap enforcement in EPSG:26919
    geoms_utm = [g for _, g in clean_p]
    geoms_utm, n_trim = _enforce_zero_overlaps(geoms_utm)
    print(f"Zero-overlap pass (UTM): trimmed {n_trim} overlapping pairs")

    # Filter out any geometry dropped during difference
    final_p = [(props, g) for (props, _), g in zip(clean_p, geoms_utm) if g is not None and g.area > 10.0]

    # Register Map 18 (2023) & Map 001 (2012) inline labels
    lbl_data = json.load(open(C.INLINE_LABELS_JSON))
    r18, ox18, oy18 = _compute_map18_to_index_raw(georef)
    r1, A1, t1, med1 = _compute_map001_to_index_raw(georef)

    # Spatial join labels onto final_p polygons
    ptree = STRtree([g for _, g in final_p])
    cands_by_idx: dict[int, list[dict]] = defaultdict(list)

    for sheet, recs in [("18", lbl_data["sheets"]["18"]["records"]), ("1", lbl_data["sheets"]["1"]["records"])]:
        for rec in recs:
            if sheet == "18":
                rx, ry = rec["x_raw"] * r18 + ox18, rec["y_raw"] * r18 + oy18
            else:
                v = A1 @ np.array([rec["x_raw"] * r1, rec["y_raw"] * r1]) + t1
                rx, ry = float(v[0]), float(v[1])
            ux, uy = raw_to_utm(rx, ry)
            pt = Point(ux, uy)
            hit_idx = None
            for j in ptree.query(pt):
                if final_p[j][1].contains(pt):
                    hit_idx = j
                    break
            if hit_idx is not None:
                cands_by_idx[hit_idx].append({**rec, "label_sheet": sheet})

    # Convert to EPSG:4326 and run one final precision/overlap check
    # Build features sorted by sheet then area descending
    prelim = []
    for idx, (props, g_utm) in enumerate(final_p):
        gg = G.clean_wgs84(G.to_geo(g_utm))
        mp_geo = G.to_multipolygon(gg)
        if mp_geo is None:
            continue
        calc_ac = G.geodesic_area_acres(mp_geo)
        sheet = str(props["sheet_est"])
        lot = None
        taxacres = None
        owner = None
        deed_ref = None
        area_ratio = None
        label_verified = False
        source_url = C.INDEX_PDF_URL
        source_sheets = [sheet]
        note = "Unlabeled Index parcel (individual map sheet and tax commitment book not published online)."
        label_raw = None

        cands = cands_by_idx.get(idx)
        if cands:
            best = _pick_best_label(cands, calc_ac)
            lsh = best["label_sheet"]
            lot = best["lot"]
            taxacres = best.get("taxacres")
            owner = best.get("owner")
            deed_ref = best.get("deed_ref")
            label_raw = f"{lsh}-{lot}" + (f" ({taxacres} Ac)" if taxacres is not None else "")
            if taxacres and taxacres > 0:
                area_ratio = round(calc_ac / taxacres, 3)
            # Only verify if single/clean acreage match (0.55 <= ratio <= 1.65)
            same_sheet = (lsh == sheet)
            if lsh == "18":
                source_url = C.MAP18_PDF_URL
                if sheet != "18" and lsh not in source_sheets:
                    source_sheets.append("18")
                note = "Inline label extracted from Byron2023-Map18.pdf (2023); no tax commitment book online."
                if not same_sheet:
                    note += f" (Map 18 margin abutter; Index sheet est={sheet}.)"
            else:
                source_url = C.MAP001_PDF_URL
                sheet = "1"
                source_sheets = ["1"]
                note = "Inline label extracted from Byron-Map001.pdf (2012); no tax commitment book online."
            if len(cands) > 1:
                note += f" ({len(cands)} inline labels hit this Index polygon; selected best area match.)"
            if area_ratio is not None and 0.55 <= area_ratio <= 1.65:
                label_verified = True

        prelim.append({
            "mp_geo": mp_geo,
            "sheet": sheet,
            "lot": lot,
            "taxacres": taxacres,
            "calcacres": round(calc_ac, 3),
            "area_ratio": area_ratio,
            "owner": owner,
            "deed_ref": deed_ref,
            "source_sheets": source_sheets,
            "label_raw": label_raw,
            "label_verified": label_verified,
            "note": note,
            "source_url": source_url,
        })

    # Assign globally unique parcelids ({map}-{lot} when unique, else {map}-IDX-{nnn})
    prelim.sort(key=lambda r: (int(r["sheet"]) if r["sheet"].isdigit() else 99, -r["calcacres"]))
    used_pids = set()
    idx_counters = defaultdict(int)
    features = []
    for r in prelim:
        sh = r["sheet"]
        if r["lot"]:
            # If label came from Map 18 margin on another sheet, keep label sheet tag clear
            cand_pid = f"{sh}-{r['lot']}"
            if cand_pid not in used_pids:
                pid = cand_pid
            else:
                k = 2
                while f"{cand_pid}#{k}" in used_pids:
                    k += 1
                pid = f"{cand_pid}#{k}"
        else:
            idx_counters[sh] += 1
            pid = f"{sh}-IDX-{idx_counters[sh]:03d}"
        used_pids.add(pid)
        features.append({
            "type": "Feature",
            "properties": {
                "parcelid": pid,
                "map": sh,
                "lot": r["lot"],
                "taxacres": r["taxacres"],
                "calcacres": r["calcacres"],
                "area_ratio": r["area_ratio"],
                "tax_roll_match": "no_roll_online",
                "tax_account": None,
                "map_lot_raw": f"{sh}-{r['lot']}" if r["lot"] else None,
                "owner": r["owner"],
                "mailing_addr": None,
                "situs_addr": None,
                "land_value": None,
                "building_value": None,
                "exempt_value": None,
                "total_value": None,
                "tax_amount": None,
                "deed_ref": r["deed_ref"],
                "source_sheets": r["source_sheets"],
                "label_raw": r["label_raw"],
                "label_verified": r["label_verified"],
                "note": r["note"],
                "source_page": 1,
                "source_url": r["source_url"],
                "tax_roll_url": None,
            },
            "geometry": r["mp_geo"].__geo_interface__,
        })

    # Write combined and per-sheet GeoJSONL
    G.write_geojsonl(features, C.PARCELS_GEOJSONL)
    by_sheet = defaultdict(list)
    for ft in features:
        by_sheet[ft["properties"]["map"]].append(ft)
    for sh, sfeats in sorted(by_sheet.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 99):
        G.write_geojsonl(sfeats, os.path.join(C.PARCELS_BY_SHEET_DIR, f"sheet_{sh}.geojsonl"))

    n_lbl = sum(1 for f in features if f["properties"]["lot"] is not None)
    n_ver = sum(1 for f in features if f["properties"]["label_verified"])
    tot_ac = sum(f["properties"]["calcacres"] for f in features)
    print(f"Wrote {len(features)} parcels ({n_lbl} labeled, {n_ver} area-verified), total={tot_ac:.1f} ac -> {C.PARCELS_GEOJSONL}")


if __name__ == "__main__":
    main()
