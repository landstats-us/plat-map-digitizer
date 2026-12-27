"""Stage 6: place every sheet's watershed parcels into world coordinates, attach
tax-roll matches from Map_N.matched.json BEFORE gap-fill (so attributes follow
each polygon losslessly), partition the town into one non-overlapping mosaic via
Voronoi cells from the verified Index sheet centres, and emit WGS84 GeoJSONL.

All real-world areas are GEODESIC (GRS80).
Outputs:
  output/newfield/parcels.geojsonl
  output/newfield/parcels_raw.geojsonl
  output/newfield/parcels_Map_<N>.geojsonl
"""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects
import shapely
from shapely.geometry import MultiPoint, Polygon, Point, mapping
from shapely.strtree import STRtree
import config as C
import geo_utils as G

M_PER_FT = C.M_PER_FT
MIN_PIECE_M2 = 200.0       # drop tiny Voronoi-cut slivers
MIN_HOLE_M2 = 20.0         # drop tiny interior-hole slivers
FILL_RES_M = 3.0           # raster resolution (m/px) for the gap-fill grow step
ROLL_JSON = os.path.join(C.DATA_DIR, "tax_roll", "tax_roll_2026.json")
MANIFEST_TSV = os.path.join(C.DATA_DIR, "pdf_manifest.tsv")


def sheet_num(sheet):
    return int(sheet.split("_")[1])


def load_index():
    idx = json.load(open(os.path.join(C.GEOREF_DIR, "index.json")))
    R = np.array(idx["fit"]["R"])
    centers = {int(k): np.array(v) for k, v in idx["centers_utm"].items()}
    return idx, R, centers


def load_manifest_urls():
    urls = {}
    if os.path.exists(MANIFEST_TSV):
        for line in open(MANIFEST_TSV):
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                urls[parts[0]] = parts[2]
    return urls


def neatline_center(sheet):
    ren = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.render.json")))
    x0, y0, x1, y1 = ren["neatline_px"]
    return np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0])


def make_to_utm(sheet, R, centers):
    nc = neatline_center(sheet)
    Cs = centers[sheet_num(sheet)]
    cal = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.calib.json")))
    m_per_px = cal["ft_per_px"] * M_PER_FT

    def to_utm(pts_px):
        a = np.asarray(pts_px, float).reshape(-1, 2)
        q = np.column_stack([a[:, 0] - nc[0], nc[1] - a[:, 1]])     # centered, y-up
        return (R @ (q * m_per_px).T).T + Cs
    return to_utm


def voronoi_cells(centers, cousub):
    nums = sorted(centers.keys())
    pts = [Point(centers[n]) for n in nums]
    env = cousub.buffer(3000).envelope
    cells = shapely.voronoi_polygons(MultiPoint([centers[n] for n in nums]), extend_to=env)
    cell_list = list(cells.geoms)
    ptree = STRtree(pts)
    cell_by_num = {}
    for cell in cell_list:
        hit = [int(j) for j in ptree.query(cell) if cell.contains(pts[int(j)])]
        if len(hit) == 1:
            n = nums[hit[0]]
            cell_by_num[n] = cell.intersection(cousub)
    return cell_by_num


def _clean_holes(poly: Polygon, min_hole_m2: float = MIN_HOLE_M2) -> Polygon:
    if not poly.interiors:
        return poly
    keep = [r for r in poly.interiors if Polygon(r).area >= min_hole_m2]
    if len(keep) == len(poly.interiors):
        return poly
    g = Polygon(poly.exterior, keep)
    return g if g.is_valid else g.buffer(0)


def _within_sheet_disjoint(items):
    # Prioritize matched parcels over unmatched noise/label fragments, then smallest first
    items.sort(key=lambda it: (0 if it[1].get("tax_account") is not None else 1, it[0].area))
    geoms = [it[0] for it in items]
    tree = STRtree(geoms)
    kept_flag = [False] * len(items)
    out = []
    for i, (g, props) in enumerate(items):
        nbr = [int(j) for j in tree.query(g) if kept_flag[int(j)] and int(j) != i]
        ov = [geoms[j] for j in nbr if geoms[j].intersects(g)]
        rem = g
        if ov:
            try:
                rem = g.difference(shapely.union_all(ov))
            except Exception:
                rem = g.buffer(0).difference(shapely.union_all(ov).buffer(0))
        if rem.is_empty or rem.area < MIN_PIECE_M2:
            continue
        if rem.geom_type == "MultiPolygon":
            rem = max(rem.geoms, key=lambda gg: gg.area)
        if rem.geom_type != "Polygon" or rem.area <= 0:
            continue
        rem = _clean_holes(rem)
        if rem.geom_type == "MultiPolygon":
            rem = max(rem.geoms, key=lambda gg: gg.area)
        geoms[i] = rem
        kept_flag[i] = True
        out.append((rem, props))
    return out


def assemble(R, centers, cell_by_num, cousub):
    parcels = []
    for s in C.PARCEL_SHEETS:
        num = sheet_num(s)
        cell = cell_by_num.get(num)
        if cell is None or cell.is_empty:
            continue
        to_utm = make_to_utm(s, R, centers)
        pj = json.load(open(os.path.join(C.WORK_DIR, f"{s}.polys.json")))
        match_path = os.path.join(C.WORK_DIR, f"{s}.matched.json")
        matched_by_pid = {}
        if os.path.exists(match_path):
            md = json.load(open(match_path))
            matched_by_pid = {r["poly_id"]: r for r in md["records"]}

        items = []
        for p in pj["parcels"]:
            try:
                g = Polygon(to_utm(p["rings"][0]), [to_utm(r) for r in p["rings"][1:]])
                if not g.is_valid:
                    g = g.buffer(0)
            except Exception:
                continue
            if g.is_empty or g.geom_type not in ("Polygon", "MultiPolygon") or g.area <= 0:
                continue
            if g.geom_type == "MultiPolygon":
                g = max(g.geoms, key=lambda gg: gg.area)
            mr = matched_by_pid.get(p["id"], {})
            items.append((g, {
                "sheet": s,
                "num": num,
                "poly_id": p["id"],
                "area_acres_scale": p["area_acres_scale"],
                "edge_touch": p.get("edge_touch", False),
                "acreage_label": mr.get("acreage_label"),
                "lot_raw": mr.get("lot_raw"),
                "matched_lot": mr.get("matched_lot"),
                "match_score": mr.get("match_score"),
                "match_src": mr.get("match_src"),
                "tax_account": mr.get("tax_account"),
                "is_primary_alias": mr.get("is_primary_alias"),
            }))

        items = _within_sheet_disjoint(items)
        for g, props in items:
            # Keep matched tax-roll parcels whole (clipped only to cousub, NOT sliced by
            # approximate Voronoi bisectors where a neighbor sheet only drew blank margin).
            # Only clip unmatched polygons to this sheet's exclusive Voronoi cell.
            clip_target = cousub if (props.get("tax_account") is not None and not props.get("edge_touch")) else cell
            try:
                gc = g.intersection(clip_target)
            except Exception:
                continue
            if gc.is_empty or gc.area < MIN_PIECE_M2:
                continue
            if gc.geom_type == "MultiPolygon":
                gc = max(gc.geoms, key=lambda gg: gg.area)
            if gc.geom_type != "Polygon" or gc.area <= 0:
                continue
            gc = _clean_holes(gc)
            if gc.geom_type == "MultiPolygon":
                gc = max(gc.geoms, key=lambda gg: gg.area)
            parcels.append({**props, "poly": gc})
    # Resolve cross-sheet overlaps before gap-fill, prioritizing matched parcels
    parcels = resolve_strict_disjoint(parcels, min_area_m2=MIN_PIECE_M2)
    return parcels


def fill_gaps(parcels, cousub, res=FILL_RES_M):
    if not parcels:
        return parcels
    minx, miny, maxx, maxy = cousub.bounds
    W = int((maxx - minx) / res) + 2
    H = int((maxy - miny) / res) + 2

    def to_px(coords):
        a = np.asarray(coords, float)
        return np.column_stack([(a[:, 0] - minx) / res, (maxy - a[:, 1]) / res]).astype(np.int32)

    coumask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(coumask, [to_px(cousub.exterior.coords)], 1)
    for r in cousub.interiors:
        cv2.fillPoly(coumask, [to_px(r.coords)], 0)

    label = np.zeros((H, W), np.int32)
    order = sorted(range(len(parcels)), key=lambda i: -parcels[i]["poly"].area)
    for i in order:
        g = parcels[i]["poly"]
        cv2.fillPoly(label, [to_px(g.exterior.coords)], i + 1)
        for r in g.interiors:
            cv2.fillPoly(label, [to_px(r.coords)], 0)
    label[coumask == 0] = -1

    known = label > 0
    ind = distance_transform_edt(~known, return_distances=False, return_indices=True)
    grown = label[tuple(ind)]
    final = np.where((coumask == 1) & (label <= 0), grown, label)
    final[coumask == 0] = 0

    # Carve a 1px wall between differently-labelled neighbours so re-vectorized
    # parcels never overlap by ~1px -> strictly disjoint fabric (0 overlaps >1 m2).
    diff = np.zeros((H, W), bool)
    diff[:, :-1] |= final[:, :-1] != final[:, 1:]
    diff[:-1, :] |= final[:-1, :] != final[1:, :]
    final[diff & (final > 0)] = 0

    boxes = find_objects(np.where(final < 0, 0, final))
    out = []
    for i, p in enumerate(parcels):
        sl = boxes[i] if i < len(boxes) else None
        if sl is None:
            continue
        sub = (final[sl] == (i + 1)).astype(np.uint8)
        if int(sub.sum()) < MIN_PIECE_M2 / (res * res):
            continue
        cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            continue
        hier = hier[0]
        oy, ox = sl[0].start, sl[1].start

        def topoly(c):
            cc = cv2.approxPolyDP(c, 1.2, True).reshape(-1, 2).astype(float)
            xs = minx + (cc[:, 0] + ox) * res
            ys = maxy - (cc[:, 1] + oy) * res
            return np.column_stack([xs, ys])

        outers = [k for k in range(len(cnts)) if hier[k][3] == -1]
        if not outers:
            continue
        oi = max(outers, key=lambda k: cv2.contourArea(cnts[k]))
        ext = topoly(cnts[oi])
        if len(ext) < 3:
            continue
        holes = []
        k = hier[oi][2]
        while k != -1:
            if cv2.contourArea(cnts[k]) > (MIN_PIECE_M2 / (res * res)):
                h = topoly(cnts[k])
                if len(h) >= 3:
                    holes.append(h)
            k = hier[k][0]
        try:
            g = Polygon(ext, holes)
            if not g.is_valid:
                g = g.buffer(0)
        except Exception:
            continue
        if g.is_empty or g.geom_type not in ("Polygon", "MultiPolygon") or g.area <= 0:
            continue
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda gg: gg.area)
        g = _clean_holes(g)
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda gg: gg.area)
        out.append({**{kk: vv for kk, vv in p.items() if kk != "poly"}, "poly": g})
    return out


def resolve_strict_disjoint(parcels, min_area_m2=MIN_PIECE_M2):
    """Guarantee 0 overlaps > 1 m2 after assembly/vectorization, keeping matched
    tax-roll parcels whole ahead of unmatched margin polygons."""
    parcels.sort(key=lambda p: (
        0 if p.get("tax_account") is not None else 1,
        -(p.get("match_score") or 0.0),
        p["poly"].area,
    ))
    geoms = [p["poly"] for p in parcels]
    tree = STRtree(geoms)
    kept = []
    kept_flag = [False] * len(parcels)
    for i, p in enumerate(parcels):
        g = geoms[i]
        nbr = [int(j) for j in tree.query(g) if kept_flag[int(j)] and int(j) != i]
        ov = [geoms[j] for j in nbr if geoms[j].intersects(g)]
        if ov:
            u = shapely.union_all(ov)
            try:
                inter = g.intersection(u)
                if not inter.is_empty and inter.area > 0.25:
                    g = g.difference(u)
            except Exception:
                g = g.buffer(0).difference(u.buffer(0))
        if g.is_empty or g.area < min_area_m2:
            continue
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda gg: gg.area)
        if g.geom_type != "Polygon" or g.area < min_area_m2:
            continue
        if not g.is_valid:
            g = g.buffer(0)
        g = _clean_holes(g)
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda gg: gg.area)
        geoms[i] = g
        kept_flag[i] = True
        p["poly"] = g
        kept.append(p)
    return kept


def attach_tax_roll_and_build_features(parcels):
    roll_data = json.load(open(ROLL_JSON)) if os.path.exists(ROLL_JSON) else None
    roll_by_acct = {}
    roll_url = None
    tax_year = None
    if roll_data:
        roll_by_acct = {a["tax_account"]: a for a in roll_data["accounts"]}
        roll_url = roll_data["summary"]["source_url"]
        tax_year = roll_data["summary"]["tax_year"]
    manifest_urls = load_manifest_urls()

    # Deduplicate tax_account globally across sheets (if two Voronoi-clipped pieces
    # accidentally referenced the same tax_account, keep the highest-scoring / closest-area one)
    acct_claims: dict[int, list[int]] = {}
    for i, p in enumerate(parcels):
        ta = p.get("tax_account")
        if ta is not None and p.get("is_primary_alias", True):
            acct_claims.setdefault(ta, []).append(i)

    primary_winner = {}
    for ta, idxs in acct_claims.items():
        if len(idxs) == 1:
            primary_winner[ta] = idxs[0]
        else:
            acct = roll_by_acct[ta]
            tac = acct.get("taxacres") or 0.0
            def rank_fn(i):
                pp = parcels[i]
                sc = pp.get("match_score") or 0.0
                err = abs(pp["area_acres_scale"] - tac) / tac if tac > 0 else 9.0
                return (sc, -err, -pp["poly"].area)
            primary_winner[ta] = max(idxs, key=rank_fn)

    feats = []
    for pid, p in enumerate(parcels):
        poly_geo = G.to_geo(p["poly"])
        calcacres = round(G.geodesic_area_acres(poly_geo), 4)
        map_acres = round(float(p["area_acres_scale"]), 3)
        mnum = p["num"]
        mp_2d = str(mnum).zfill(2)
        sheet = p["sheet"]
        source_url = manifest_urls.get(sheet, "https://newfieldme.org/tax_maps.php")

        ta = p.get("tax_account")
        acct = roll_by_acct.get(ta) if ta is not None else None
        is_prim_winner = (ta is not None and p.get("is_primary_alias", True) and primary_winner.get(ta) == pid)

        props = {
            "id": pid,
            "parcelid": None,
            "map": mp_2d,
            "lot": p.get("matched_lot") or p.get("lot_raw"),
            "lot_id": p.get("matched_lot") or p.get("lot_raw"),
            "lot_raw": p.get("lot_raw"),
            "is_partial": bool(p.get("edge_touch", False)),
            "acreage_label": p.get("acreage_label"),
            "area_acres_geom": round(calcacres, 3),
            "area_acres_scale": map_acres,
            "calcacres": calcacres,
            "map_acres": map_acres,
            "taxacres": None,
            "area_ratio": None,
            "tax_roll_match": "unmatched",
            "tax_account": None,
            "map_lot_raw": None,
            "taxyear": tax_year,
            "owner": None,
            "mailing_addr": None,
            "owner_city": None,
            "owner_state": None,
            "owner_zip": None,
            "situs_addr": None,
            "land_value": None,
            "building_value": None,
            "exempt_value": None,
            "total_value": None,
            "tax_amount": None,
            "exemptions": None,
            "deed_ref": None,
            "book": None,
            "page": None,
            "sale_date": None,
            "secondary_accounts": None,
            "sheet": sheet,
            "source_sheet": f"M{mp_2d}",
            "source_url": source_url,
            "tax_roll_url": roll_url,
            "edge_touch": bool(p.get("edge_touch", False)),
            "note": None,
        }

        if acct and is_prim_winner:
            tac = acct.get("taxacres")
            props.update({
                "parcelid": acct["parcelid"],
                "map": acct["map"],
                "lot": acct["lot"],
                "lot_id": acct["lot"],
                "taxacres": tac,
                "area_ratio": round(calcacres / tac, 3) if tac and tac > 0 else None,
                "tax_roll_match": "exact",
                "tax_account": acct["tax_account"],
                "map_lot_raw": acct["map_lot_raw"],
                "taxyear": acct["taxyear"],
                "owner": acct["owner"],
                "mailing_addr": acct["mailing_addr"],
                "owner_city": acct["owner_city"],
                "owner_state": acct["owner_state"],
                "owner_zip": acct["owner_zip"],
                "situs_addr": acct["situs_addr"],
                "land_value": acct["land_value"],
                "building_value": acct["building_value"],
                "exempt_value": acct["exempt_value"],
                "total_value": acct["total_value"],
                "tax_amount": acct["tax_amount"],
                "exemptions": acct["exemptions"],
                "deed_ref": acct["deed_ref"],
                "book": acct["book"],
                "page": acct["page"],
                "sale_date": acct["sale_date"],
                "note": f"matched via {p.get('match_src')} (score={p.get('match_score')})",
            })
        elif acct and not p.get("is_primary_alias", True):
            # Secondary lot of a combined assessment (e.g., '02-004 & 005'):
            # store owner/situs/parcelid alias WITHOUT double-counting tax_account or assessed value
            lot_n = p.get("matched_lot")
            props.update({
                "parcelid": f"{int(acct['map'])}-{lot_n}" if lot_n else None,
                "map": acct["map"],
                "lot": lot_n,
                "lot_id": lot_n,
                "tax_roll_match": "combined_alias",
                "map_lot_raw": acct["map_lot_raw"],
                "owner": acct["owner"],
                "situs_addr": acct["situs_addr"],
                "note": f"combined assessment with {acct['parcelid']} (acct {acct['tax_account']}); value not duplicated",
            })
        elif acct and not is_prim_winner:
            # Duplicate claim on same account (split/matchline copy) — keep geometry & note, avoid double-counting value
            props.update({
                "tax_roll_match": "duplicate_unclaimed",
                "lot": p.get("matched_lot"),
                "lot_id": p.get("matched_lot"),
                "note": f"secondary polygon matching {acct['parcelid']} (acct {acct['tax_account']}); value assigned to primary polygon",
            })
        elif p.get("lot_raw"):
            # Unmatched polygon with an OCR'd raw lot number
            props["lot"] = p["lot_raw"]
            props["lot_id"] = p["lot_raw"]

        feats.append({"type": "Feature", "properties": props, "geometry": mapping(poly_geo)})
    return feats


def main():
    idx, R, centers = load_index()
    cousub = G.load_cousub_utm()
    print(f"Index fit: rms={idx['fit']['rms_m']}m rotation={idx['fit']['rotation_deg']}deg")
    print("Building Voronoi cells from verified sheet centres...")
    cell_by_num = voronoi_cells(centers, cousub)
    print(f"  {len(cell_by_num)} sheet cells (intersected with cousub)")
    print("Assembling watershed parcels + attaching pre-gap-fill OCR/tax-roll matches...")
    parcels = assemble(R, centers, cell_by_num, cousub)
    print(f"  {len(parcels)} parcels in the disjoint mosaic")
    print("Filling inter-sheet gaps (grow parcels to fill the town)...")
    parcels = fill_gaps(parcels, cousub)
    print(f"  {len(parcels)} parcels after gap-fill")
    print("Ensuring strict disjointness (0 overlaps > 1 m2)...")
    parcels = resolve_strict_disjoint(parcels)
    print(f"  {len(parcels)} parcels after strict disjoint pass")
    print("Attaching 2026 tax-roll attributes & writing WGS84 GeoJSONL...")
    feats = attach_tax_roll_and_build_features(parcels)

    G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, "parcels_raw.geojsonl"))
    by_sheet = {}
    for f in feats:
        by_sheet.setdefault(f["properties"]["sheet"], []).append(f)
    for s, fs in by_sheet.items():
        G.write_geojsonl(fs, os.path.join(C.OUTPUT_DIR, f"parcels_{s}.geojsonl"))

    n_linked = sum(1 for f in feats if f["properties"]["tax_account"] is not None)
    n_alias = sum(1 for f in feats if f["properties"]["tax_roll_match"] == "combined_alias")
    n_lot = sum(1 for f in feats if f["properties"]["lot"] is not None)
    n_ac = sum(1 for f in feats if f["properties"]["acreage_label"] is not None)
    val = sum(int(f["properties"]["total_value"] or 0) for f in feats if f["properties"]["tax_account"] is not None)
    print(f"  {n_lot} with lot, {n_ac} with acreage_label, linked={n_linked}, combined_alias={n_alias}, total_value=${val:,}")
    json.dump({
        "n_parcels": len(feats), "n_cells": len(cell_by_num),
        "n_with_acreage": n_ac, "n_with_lot": n_lot,
        "n_linked_accounts": n_linked, "n_combined_alias": n_alias,
        "linked_value": val,
    }, open(os.path.join(C.GEOREF_DIR, "placed.json"), "w"), indent=1)
    print(f"Wrote output/newfield/parcels.geojsonl ({len(feats)}) + {len(by_sheet)} per-sheet files")


if __name__ == "__main__":
    main()
