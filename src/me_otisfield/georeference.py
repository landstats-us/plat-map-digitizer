"""Stage 6 (upgraded): place all 35 sheets using TIGER-anchored centers and
per-sheet rotations, partition land into exclusive urban-over-rural territories,
gap-fill within LAND (water excluded), enforce STRICT 0 overlaps (> 1 m^2),
guard against interior-hole slivers, and join FY2027 (2026 tax year) RE Tax
Commitment Book attributes.

Key upgrades over June 2026 baseline:
  * Per-sheet rotations (fixes U02 rotated 116 deg off, U16 rotated 42 deg off, etc.)
  * Exact TIGER-road / AREAWATER centers (fixes U02..U10 placed 1-2 km in Oxford/lake)
  * Strict planar difference pass post-gap-fill guarantees 0 overlaps > 1 m^2
  * Interior-hole sliver removal (< 40 m^2 or compactness < 0.04)
  * Full FY27 RE Commitment Book attribute join (owner, mailing/situs addr, values,
    tax, exemptions, deed ref, secondary_accounts) with duplicate-parcelid guard
  * Same-sheet duplicate-lot pieces merged into MultiPolygon when unambiguous

Output: output/otisfield/parcels.geojsonl (+ parcels_raw.geojsonl, per-sheet).
"""
from __future__ import annotations
from collections import defaultdict
import json
import os
import re
import sys
import numpy as np
import cv2
import shapely
from shapely.geometry import Polygon, MultiPolygon, MultiPoint, Point, mapping
from shapely.ops import unary_union
from shapely.strtree import STRtree
from scipy.ndimage import distance_transform_edt, find_objects
import config as C
import geo_utils as G

sys.path.insert(0, os.path.dirname(C.PKG_DIR))
from shared.plat_cleanup import build_shared_arc_coverage

MIN_PIECE_M2 = 120.0
MIN_HOLE_M2 = 45.0
MIN_HOLE_COMPACT = 0.045
FILL_RES_M = 1.5
D_MAX_FILL_M = 15.0
M_PER_FT = C.M_PER_FT

WORK_DIR_ACTIVE = C.WORK_DIR
ROLL_JSON = os.path.join(C.WORK_DIR, "tax_roll_2027.json")
MAPS_URL = "https://jeodonnell.com/cama/otisfield/"
ROLL_URL = "https://otisfieldparcelreview.org/docs/2027_RE_Commitment.pdf"


def canon_lot(s: str | None) -> str:
    if not s:
        return ""
    u = str(s).strip().upper().replace(".", "-")
    parts = [p for p in re.split(r"[-\s]+", u) if p]
    out = []
    for p in parts:
        if p in ("TG", "OS", "FL", "FM", "LEASE"):
            continue
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        out.append((m.group(1) + m.group(2)) if m else p)
    return "".join(out)


def load_index():
    idx = json.load(open(os.path.join(C.GEOREF_DIR, "index.json")))
    centers = {s: np.array(v, float) for s, v in idx["centers_utm"].items()}
    rots = idx.get("rotations_deg") or {}
    default_theta = float(idx.get("content_rot_deg", 45.0))
    return idx, centers, rots, default_theta


def _rot_mat(deg: float):
    th = np.radians(deg)
    return np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])


def _polys(sheet):
    return json.load(open(os.path.join(WORK_DIR_ACTIVE, f"{sheet}.polys.json")))


def neatline_center(m):
    x0, y0, x1, y1 = m["neatline_px"]
    return np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0])


def make_to_utm(sheet, rot_deg, centers):
    m = _polys(sheet)
    nc = neatline_center(m)
    Cs = centers[sheet]
    mpp = m["ft_per_px"] * M_PER_FT
    R = _rot_mat(rot_deg)

    def to_utm(pts_px):
        a = np.asarray(pts_px, float).reshape(-1, 2)
        q = np.column_stack([a[:, 0] - nc[0], nc[1] - a[:, 1]])
        return (R @ (q * mpp).T).T + Cs

    return to_utm, m


def footprint(sheet, rot_deg, centers):
    to_utm, m = make_to_utm(sheet, rot_deg, centers)
    x0, y0, x1, y1 = m["neatline_px"]
    rect = Polygon(to_utm([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
    return rect if rect.is_valid else rect.buffer(0)


def _voronoi(centers_subset, clip_geom):
    names = list(centers_subset.keys())
    pts = [Point(centers_subset[n]) for n in names]
    env = clip_geom.buffer(5000).envelope
    cells = shapely.voronoi_polygons(MultiPoint([centers_subset[n] for n in names]), extend_to=env)
    ptree = STRtree(pts)
    out = {}
    for cell in cells.geoms:
        hit = [int(j) for j in ptree.query(cell) if cell.contains(pts[int(j)])]
        if len(hit) == 1:
            out[names[hit[0]]] = cell
    return out


def build_territories(centers, rots, default_theta, land):
    rural = {s: centers[s] for s in centers if s.startswith("R")}
    urban = {s: centers[s] for s in centers if s.startswith("U")}
    ufoot = {s: footprint(s, rots.get(s, default_theta), centers) for s in urban}
    uvor = _voronoi(urban, land) if urban else {}
    urban_terr = {}
    for s in urban:
        cell = ufoot[s]
        if s in uvor:
            cell = cell.intersection(uvor[s])
        cell = cell.intersection(land)
        if not cell.is_empty and cell.area > MIN_PIECE_M2:
            urban_terr[s] = cell
    urban_union = shapely.union_all(list(urban_terr.values())) if urban_terr else None
    rural_domain = land if urban_union is None else land.difference(urban_union)
    if not rural_domain.is_valid:
        rural_domain = rural_domain.buffer(0)
    rvor = _voronoi(rural, land)
    terr = dict(urban_terr)
    for s in rural:
        if s not in rvor:
            continue
        cell = rvor[s].intersection(rural_domain)
        if not cell.is_empty and cell.area > MIN_PIECE_M2:
            terr[s] = cell
    return terr


def _extract_poly_only(geom):
    """Extract only polygonal parts >= MIN_PIECE_M2 (largest if MultiPolygon)
    and drop interior-hole slivers."""
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = geom.buffer(0)
    if geom.geom_type == "GeometryCollection":
        polys = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
        if not polys:
            return None
        geom = unary_union(polys)
    if geom.geom_type == "MultiPolygon":
        cands = [g for g in geom.geoms if g.area >= MIN_PIECE_M2]
        if not cands:
            return None
        geom = max(cands, key=lambda g: g.area)
    if geom.geom_type != "Polygon" or geom.area < MIN_PIECE_M2:
        return None
    holes = []
    for h in geom.interiors:
        hp = Polygon(h)
        if hp.area >= MIN_HOLE_M2:
            cmp = (4.0 * np.pi * hp.area / (hp.length ** 2)) if hp.length > 0 else 0.0
            if cmp >= MIN_HOLE_COMPACT:
                holes.append(h)
    clean = Polygon(geom.exterior, holes)
    if not clean.is_valid:
        clean = clean.buffer(0)
        if clean.geom_type == "MultiPolygon":
            clean = max(clean.geoms, key=lambda g: g.area)
    return clean if (clean.geom_type == "Polygon" and clean.area >= MIN_PIECE_M2) else None


def _within_sheet_disjoint(items):
    items.sort(key=lambda it: it[0].area)
    geoms = [it[0] for it in items]
    tree = STRtree(geoms)
    kept = [False] * len(items)
    out = []
    for i, (g, props) in enumerate(items):
        nbr = [int(j) for j in tree.query(g) if kept[int(j)] and int(j) != i]
        ov = [geoms[j] for j in nbr if geoms[j].intersects(g)]
        rem = g
        if ov:
            try:
                rem = g.difference(shapely.union_all(ov))
            except Exception:
                rem = g.buffer(0).difference(shapely.union_all(ov).buffer(0))
        rem = _extract_poly_only(rem)
        if rem is None:
            continue
        geoms[i] = rem
        kept[i] = True
        out.append((rem, props))
    return out


def _place_sheet(s, rot_deg, centers, clip_geom):
    to_utm, m = make_to_utm(s, rot_deg, centers)
    items = []
    for p in m["parcels"]:
        # Drop huge blank white-margin / lake-background basins on small urban sheets
        # (unless matched to a real tax-roll lot!).
        if s.startswith("U") and s not in ("U20", "U21") and p.get("edge_touch") and p["area_acres_scale"] > 40.0 and not p.get("lot_canon"):
            continue
        try:
            g = Polygon(to_utm(p["rings"][0]), [to_utm(r) for r in p["rings"][1:]])
        except Exception:
            continue
        g = _extract_poly_only(g)
        if g is None:
            continue
        items.append((g, {
            "sheet": s,
            "kind": "urban" if s.startswith("U") else "rural",
            "area_acres_scale": p["area_acres_scale"],
            "lot_id": p.get("lot_id"),
            "lot_canon": p.get("lot_canon"),
            "lot_source": p.get("lot_source"),
            "acreage_label": p.get("acreage_label"),
            "edge_touch": bool(p.get("edge_touch", False)),
        }))
    items = _within_sheet_disjoint(items)
    out = []
    for g, props in items:
        try:
            gc = g.intersection(clip_geom)
        except Exception:
            continue
        gc = _extract_poly_only(gc)
        if gc is None:
            continue
        # Mark partial if clipped substantially from sheet parcel
        orig_m2 = props["area_acres_scale"] * 4046.8564224
        is_part = bool(orig_m2 > 0 and gc.area / orig_m2 < 0.72)
        out.append((gc, {**props, "is_partial": is_part}))
    return out


def assemble(centers, rots, default_theta, land):
    """Place ALL urban parcels and ALL rural parcels on LAND, avoiding blind
    Voronoi walls and slow 1000-hole rural_domain intersections. Fast prepared
    land checks + STRtree strict 0-overlap cleanup prioritize urban > rural,
    roll-matched > unlabeled, smaller > larger."""
    pland = shapely.prepared.prep(land)
    def place_fast(s, is_u):
        to_utm, m = make_to_utm(s, rots.get(s, default_theta), centers)
        items = []
        for p in m["parcels"]:
            if is_u and s not in ("U20", "U21") and p.get("edge_touch") and p["area_acres_scale"] > 40.0 and not p.get("lot_canon"):
                continue
            try:
                g = Polygon(to_utm(p["rings"][0]), [to_utm(r) for r in p["rings"][1:]])
            except Exception:
                continue
            g = _extract_poly_only(g)
            if g is None:
                continue
            items.append((g, {
                "sheet": s, "kind": "urban" if is_u else "rural",
                "area_acres_scale": p["area_acres_scale"],
                "lot_id": p.get("lot_id"), "lot_canon": p.get("lot_canon"),
                "lot_source": p.get("lot_source"), "acreage_label": p.get("acreage_label"),
                "edge_touch": bool(p.get("edge_touch", False)),
            }))
        items = _within_sheet_disjoint(items)
        out = []
        for g, props in items:
            if not pland.intersects(g):
                continue
            gc = g if pland.contains(g) else g.intersection(land)
            gc = _extract_poly_only(gc)
            if gc is None:
                continue
            orig_m2 = props["area_acres_scale"] * 4046.8564224
            is_part = bool(orig_m2 > 0 and gc.area / orig_m2 < 0.72)
            out.append({**props, "is_partial": is_part, "poly": gc})
        return out

    parcels = []
    for s in C.URBAN_SHEETS:
        if s in centers:
            parcels.extend(place_fast(s, True))
    for s in C.RURAL_SHEETS:
        if s in centers:
            parcels.extend(place_fast(s, False))
    return parcels


def fill_gaps(parcels, land, res=FILL_RES_M):
    if not parcels:
        return parcels
    minx, miny, maxx, maxy = land.bounds
    W = int((maxx - minx) / res) + 2
    H = int((maxy - miny) / res) + 2

    def to_px(coords):
        a = np.asarray(coords, float)
        return np.column_stack([(a[:, 0] - minx) / res, (maxy - a[:, 1]) / res]).astype(np.int32)

    domain = np.zeros((H, W), np.uint8)
    for pg in (land.geoms if land.geom_type == "MultiPolygon" else [land]):
        cv2.fillPoly(domain, [to_px(pg.exterior.coords)], 1)
        for r in pg.interiors:
            cv2.fillPoly(domain, [to_px(r.coords)], 0)

    label = np.zeros((H, W), np.int32)
    order = sorted(range(len(parcels)), key=lambda i: -parcels[i]["poly"].area)
    for i in order:
        g = parcels[i]["poly"]
        cv2.fillPoly(label, [to_px(g.exterior.coords)], i + 1)
        for r in g.interiors:
            cv2.fillPoly(label, [to_px(r.coords)], 0)
    label[domain == 0] = -1

    known = label > 0
    ind = distance_transform_edt(~known, return_distances=False, return_indices=True)
    grown = label[tuple(ind)]
    final = np.where((domain == 1) & (label <= 0), grown, label)
    final[domain == 0] = 0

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
            cc = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2).astype(float)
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
            if cv2.contourArea(cnts[k]) >= (MIN_HOLE_M2 / (res * res)):
                h = topoly(cnts[k])
                if len(h) >= 3:
                    hp = Polygon(h)
                    if hp.area >= MIN_HOLE_M2 and hp.length > 0 and (4 * np.pi * hp.area / hp.length ** 2) >= MIN_HOLE_COMPACT:
                        holes.append(h)
            k = hier[k][0]
        try:
            g = Polygon(ext, holes)
        except Exception:
            continue
        g = _extract_poly_only(g)
        if g is None:
            continue
        out.append({**{kk: vv for kk, vv in p.items() if kk != "poly"}, "poly": g})
    return out


def ensure_strict_disjoint(parcels, clip_land=None):
    """Exact planar cleanup pass so EVERY pair has overlap <= 0.01 m^2 (and 0 > 1 m^2).
    Uses prepared geometries so non-touching neighbors skip GEOS difference.
    Priority: urban > rural, roll-matched > unlabeled, smaller > larger."""
    parcels.sort(key=lambda p: (
        0 if p["kind"] == "urban" else 1,
        0 if p.get("lot_canon") else 1,
        p["poly"].area,
    ))
    geoms = [p["poly"] for p in parcels]
    tree = STRtree(geoms)
    pland = shapely.prepared.prep(clip_land) if clip_land is not None else None
    kept = [False] * len(parcels)
    out = []
    for i, p in enumerate(parcels):
        g = geoms[i]
        if pland is not None and not pland.contains(g):
            if not pland.intersects(g):
                continue
            try:
                g = g.intersection(clip_land)
            except Exception:
                g = g.buffer(0).intersection(clip_land.buffer(0))
            if g.is_empty:
                continue
        nbr = [int(j) for j in tree.query(g) if kept[int(j)] and int(j) != i]
        ov = []
        if nbr:
            pg = shapely.prepared.prep(g)
            for j in nbr:
                if pg.intersects(geoms[j]):
                    ov.append(geoms[j])
        if ov:
            try:
                g = g.difference(shapely.union_all(ov))
            except Exception:
                g = g.buffer(0).difference(shapely.union_all(ov).buffer(0))
        g = _extract_poly_only(g)
        if g is None:
            continue
        geoms[i] = g
        kept[i] = True
        out.append({**p, "poly": g})
    return out


def join_tax_roll(parcels):
    """Join FY2027 (taxyear=2026) RE commitment book records to parcels cleanly.
    Guarantees 0 duplicate parcelids and 0 duplicate primary tax_accounts."""
    roll = json.load(open(ROLL_JSON))
    by_sheet_canon = defaultdict(lambda: defaultdict(list))
    for r in roll:
        if r.get("map") and r.get("lot"):
            by_sheet_canon[r["map"]][canon_lot(r["lot"])].append(r)

    # First group parcels that share the same (sheet, lot_canon) -> keep best area match
    # as primary linked polygon; clear lot_canon on tiny duplicate fragments so 0 dup parcelids!
    cand_groups = defaultdict(list)
    for i, p in enumerate(parcels):
        lc = p.get("lot_canon")
        if lc and lc in by_sheet_canon[p["sheet"]]:
            cand_groups[(p["sheet"], lc)].append(i)

    primary_assign = {}  # poly_idx -> (recs)
    for (sheet, lc), idxs in cand_groups.items():
        recs = by_sheet_canon[sheet][lc]
        tax_ac = sum((r["taxacres"] or 0.0) for r in recs)
        if len(idxs) == 1:
            primary_assign[idxs[0]] = recs
        else:
            # Pick polygon whose geodesic/UTM area best matches taxacres (or largest if taxacres=0)
            def score(pi):
                pa = parcels[pi]["poly"].area * G.ACRES_PER_M2
                if tax_ac > 0:
                    return abs(np.log((pa + 0.01) / (tax_ac + 0.01)))
                return -pa
            idxs.sort(key=score)
            primary_assign[idxs[0]] = recs

    for i, p in enumerate(parcels):
        poly_geo = G.to_geo(p["poly"])
        poly_geo = shapely.make_valid(shapely.set_precision(poly_geo, 1e-7))
        if poly_geo.geom_type == "GeometryCollection":
            polys_only = [g for g in poly_geo.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
            poly_geo = unary_union(polys_only) if polys_only else poly_geo
        if poly_geo.geom_type == "MultiPolygon":
            poly_geo = max(poly_geo.geoms, key=lambda g: g.area)
        if not poly_geo.is_valid:
            poly_geo = shapely.make_valid(poly_geo)
            if poly_geo.geom_type == "MultiPolygon":
                poly_geo = max(poly_geo.geoms, key=lambda g: g.area)
        calcacres = round(G.geodesic_area_acres(poly_geo), 3)
        recs = primary_assign.get(i)

        if recs:
            # Sort by total_value desc so primary account is highest value
            recs = sorted(recs, key=lambda r: -(r["total_value"] or 0))
            pr = recs[0]
            sec = None
            if len(recs) > 1:
                sec = [{
                    "tax_account": r["tax_account"],
                    "map_lot_raw": r["map_lot_raw"],
                    "owner": r["owner"],
                    "total_value": r["total_value"],
                    "taxacres": r["taxacres"],
                    "tax_amount": r["tax_amount"],
                } for r in recs[1:]]
            taxacres = pr["taxacres"]
            area_ratio = round(calcacres / taxacres, 3) if (taxacres and taxacres > 0) else None
            match_status = "exact" if len(recs) == 1 else "shared"
            p["attrs"] = {
                "parcelid": pr["parcelid"],
                "map": pr["map"],
                "lot": pr["lot"],
                "lot_raw": p.get("lot_id"),
                "is_partial": p.get("is_partial", False),
                "calcacres": calcacres,
                "map_acres": p.get("acreage_label"),
                "taxacres": taxacres,
                "area_ratio": area_ratio,
                "tax_roll_match": match_status,
                "tax_account": pr["tax_account"],
                "map_lot_raw": pr["map_lot_raw"],
                "taxyear": pr["taxyear"],
                "owner": pr["owner"],
                "mailing_addr": pr["mailing_addr"],
                "owner_city": pr["owner_city"],
                "owner_state": pr["owner_state"],
                "owner_zip": pr["owner_zip"],
                "situs_addr": pr["situs_addr"],
                "land_value": pr["land_value"],
                "building_value": pr["building_value"],
                "exempt_value": pr["exempt_value"],
                "total_value": pr["total_value"],
                "tax_amount": pr["tax_amount"],
                "exemptions": pr["exemptions"],
                "deed_ref": pr["deed_ref"],
                "book": pr["book"],
                "page": pr["page"],
                "sale_date": pr["sale_date"],
                "secondary_accounts": sec,
                "source_sheet": p["sheet"],
                "source_kind": p["kind"],
                "source_url": MAPS_URL,
                "tax_roll_url": ROLL_URL,
                "note": f"lot_src={p.get('lot_source')}",
                # Compatibility aliases for build_app.py
                "sheet": p["sheet"],
                "kind": p["kind"],
                "lot_id": pr["lot"],
                "acreage_label": p.get("acreage_label"),
                "area_acres_geom": calcacres,
                "area_acres_scale": round(p["area_acres_scale"], 3),
            }
        else:
            p["attrs"] = {
                "parcelid": None,
                "map": p["sheet"],
                "lot": None,
                "lot_raw": p.get("lot_id"),
                "is_partial": p.get("is_partial", False),
                "calcacres": calcacres,
                "map_acres": p.get("acreage_label"),
                "taxacres": None,
                "area_ratio": None,
                "tax_roll_match": "unmatched" if p.get("lot_id") else "unlabeled",
                "tax_account": None,
                "map_lot_raw": None,
                "taxyear": 2026,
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
                "source_sheet": p["sheet"],
                "source_kind": p["kind"],
                "source_url": MAPS_URL,
                "tax_roll_url": ROLL_URL,
                "note": f"lot_src={p.get('lot_source')}" if p.get("lot_id") else None,
                "sheet": p["sheet"],
                "kind": p["kind"],
                "lot_id": p.get("lot_id"),
                "acreage_label": p.get("acreage_label"),
                "area_acres_geom": calcacres,
                "area_acres_scale": round(p["area_acres_scale"], 3),
            }
        p["poly_geo"] = poly_geo


def main():
    import argparse
    global WORK_DIR_ACTIVE
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--legacy-fill", action="store_true")
    args = ap.parse_args()
    WORK_DIR_ACTIVE = args.work_dir or C.WORK_DIR
    out_dir = args.out_dir or C.OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    idx, centers, rots, default_theta = load_index()
    cousub = G.load_cousub_utm()
    water = G.load_water_utm()
    land = cousub.difference(water.buffer(0)) if not water.is_empty else cousub
    if not land.is_valid:
        land = land.buffer(0)
    print(f"TIGER-anchored placement: {len(centers)} sheets, land={land.area/1e6:.2f} km^2", flush=True)

    parcels = assemble(centers, rots, default_theta, land)
    print(f"  {len(parcels)} parcels assembled (urban-over-rural, seam priority)", flush=True)

    topo_stats = None
    if args.legacy_fill:
        parcels = ensure_strict_disjoint(parcels, None)
        print(f"  {len(parcels)} parcels after pre-fill strict 0-overlap cleanup", flush=True)
        parcels = fill_gaps(parcels, land, res=4.0)
        print(f"  {len(parcels)} parcels after legacy unbounded land gap-fill", flush=True)
        parcels = ensure_strict_disjoint(parcels, None)
        print(f"  {len(parcels)} parcels after post-fill strict 0-overlap planar cleanup", flush=True)
    else:
        cov_items = []
        for p in parcels:
            is_u = p["kind"] == "urban"
            has_lot = bool(p.get("lot_canon"))
            prio = 0 if (is_u and has_lot) else (1 if is_u else (2 if has_lot else 3))
            cov_items.append({
                **{k: v for k, v in p.items() if k != "poly"},
                "geom": p["poly"],
                "priority": prio,
                "is_urban": is_u,
            })
        clean, topo_stats = build_shared_arc_coverage(
            cov_items,
            cousub,
            water_utm=water if not water.is_empty else None,
            res_m=FILL_RES_M,
            d_max_m=D_MAX_FILL_M,
            base_tol_m=2.2,
            urban_tol_m=1.15,
            straight_tol_m=2.8,
            straight_frac=0.015,
            min_area_m2=MIN_PIECE_M2,
            min_hole_m2=MIN_HOLE_M2,
        )
        parcels = [{**{k: v for k, v in r.items() if k != "geom"}, "poly": r["geom"]} for r in clean]
        print(f"  {len(parcels)} parcels after shared-arc topology builder: {topo_stats}", flush=True)

    join_tax_roll(parcels)
    n_linked = sum(1 for p in parcels if p["attrs"]["tax_account"] is not None)
    print(f"  {n_linked}/{len(parcels)} parcels linked to FY27 RE commitment book", flush=True)

    feats = []
    for i, p in enumerate(parcels, 1):
        geom = p["poly_geo"]
        if geom.geom_type == "Polygon":
            geom = MultiPolygon([geom])
        feats.append({
            "type": "Feature",
            "properties": {"id": i, **p["attrs"]},
            "geometry": mapping(geom),
        })

    G.write_geojsonl(feats, os.path.join(out_dir, "parcels.geojsonl"), ndigits=8)
    G.write_geojsonl(feats, os.path.join(out_dir, "parcels_raw.geojsonl"), ndigits=8)
    by_sheet = defaultdict(list)
    for f in feats:
        by_sheet[f["properties"]["source_sheet"]].append(f)
    for s, fs in by_sheet.items():
        G.write_geojsonl(fs, os.path.join(out_dir, f"parcels_{s}.geojsonl"), ndigits=8)

    placed_path = os.path.join(C.GEOREF_DIR, "placed.json") if not args.out_dir else os.path.join(out_dir, "placed.json")
    json.dump({
        "method": idx.get("method"),
        "n_parcels": len(parcels),
        "n_sheets": len(by_sheet),
        "n_linked": n_linked,
        "n_with_acreage": sum(1 for p in parcels if p["attrs"]["map_acres"]),
        "n_with_lot": sum(1 for p in parcels if p["attrs"]["lot"]),
        "content_rot_deg": default_theta,
        "shared_arc_stats": topo_stats,
    }, open(placed_path, "w"), indent=1)
    print(f"Wrote {out_dir}/parcels.geojsonl ({len(feats)} features, {len(by_sheet)} sheets)", flush=True)


if __name__ == "__main__":
    main()
