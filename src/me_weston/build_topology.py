"""Stage 5: Zero-leak topological shared-arc parcel builder for Town of Weston, ME.

Priority order:
  1. 6 inset subdivisions (10_i1, 11_i1, 14_i1, 19_i1, 19_i2, 19_i3) — 1"=200'
  2. 4 detail sheets (13A, 17, 18, 19) — 1"=200'
  3. 16 rural sheets (1-16) — 1"=400'

Cross-sheet P/O parcels dissolve cleanly into their canonical (map, lot).
Enforces:
  * zero pairwise overlaps > 1.0 m²
  * interior-hole sliver guard (runs BEFORE final WGS84 zero-overlap subtraction!)
"""
from __future__ import annotations
import json
import os
import re
import time
from collections import defaultdict
import cv2
import numpy as np
from scipy import ndimage
from shapely.geometry import Polygon, LineString, mapping
from shapely.ops import polygonize, unary_union
from shapely import STRtree, make_valid, union_all, difference
import config as C
import geo_utils as G

OPEN_LBL = -2
OUT_LBL = -1
RES_M = 1.5
D_MAX_M = 4.0

INSET_MAP = {
    "10_i1": "10",
    "11_i1": "11",
    "14_i1": "14",
    "19_i1": "19",
    "19_i2": "19",
    "19_i3": "13",
}


def _sheet_to_map(s: str) -> str:
    return INSET_MAP.get(s, s)


def _sheet_meta(s: str) -> tuple[int, str]:
    par = s.split("_")[0] if "_" in s else s
    info = C.SHEETS[par]
    return info["page"], info["url"]


def _map_sort_key(m: str):
    mm = re.fullmatch(r"(\d+)([A-Z]?)", str(m))
    return (int(mm.group(1)), mm.group(2)) if mm else (999, str(m))


def _tx_ring_px_to_utm(ring_px, tr):
    arr = np.asarray(ring_px, dtype=np.float64)
    th = np.radians(tr["theta_ccw_deg"])
    ct, st = np.cos(th), np.sin(th)
    xr = (arr[:, 0] - tr["cx_px"]) * tr["scale_m_per_px"]
    yr = (tr["cy_px"] - arr[:, 1]) * tr["scale_m_per_px"]
    e = ct * xr - st * yr + tr["e0"]
    n = st * xr + ct * yr + tr["n0"]
    return list(zip(e.tolist(), n.tolist()))


def _norm_lot_key(lot: str | None) -> str | None:
    if not lot:
        return None
    s = str(lot).strip().upper()
    s = re.sub(r"^P\s*\.?\s*/?\s*[O0]\s*\.?\s*", "", s)
    s = re.sub(r"\s+", "", s)
    parts = []
    for seg in s.split("-"):
        m = re.fullmatch(r"0*(\d+)(\.\d+)?([A-Z]*)", seg)
        if m:
            parts.append(f"{int(m.group(1))}{m.group(2) or ''}{m.group(3)}")
        else:
            parts.append(seg)
    out = "-".join(parts)
    while out.endswith("-0") and "-" in out:
        out = out[:-2]
    # Normalize '15-B' -> '15B' so OCR '15B' and roll '015-B' match consistently
    out = re.sub(r"-0?([A-Z])$", r"\1", out)
    # Normalize '5-1' vs '5.1' kept distinct unless fallback needed
    return out


def _canonical_target(sheet: str, lot: str | None):
    tgt_map = _sheet_to_map(sheet)
    if not lot:
        return tgt_map, None
    s = str(lot).strip().upper()
    if re.search(r"(INSET|MAP)\s*#?\s*\d+", s) and not re.search(r"MAP\s*\d+\s*LOT\s*[0-9]", s):
        return tgt_map, None
    m_ml = re.search(r"MAP\s*(\d+[A-Z]?)\s*LOT\s*([0-9A-Z.\-]+)", s)
    if m_ml:
        mm = re.fullmatch(r"0*(\d+)([A-Z]?)", m_ml.group(1))
        cm = f"{int(mm.group(1))}{mm.group(2)}" if mm else m_ml.group(1)
        return cm, _norm_lot_key(m_ml.group(2))
    m = re.fullmatch(r"P\s*\.?\s*/?\s*[O0]\s*\.?\s*0*(\d+[A-Z]?)\s*-\s*([0-9A-Z.\-]+)", s)
    if m:
        mm = re.fullmatch(r"0*(\d+)([A-Z]?)", m.group(1))
        cm = f"{int(mm.group(1))}{mm.group(2)}" if mm else m.group(1)
        return cm, _norm_lot_key(m.group(2))
    return tgt_map, _norm_lot_key(s)


def _build_tax_roll_index(tax_roll: dict):
    exact: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_alt: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for acct in tax_roll["accounts"]:
        m = acct.get("map")
        if not m or acct.get("is_utility"):
            continue
        for lt in acct.get("lots") or []:
            if ":" in lt:
                cm, cl = lt.split(":", 1)
                lk = _norm_lot_key(cl)
                if lk:
                    exact[(cm, lk)].append(acct)
                continue
            lk = _norm_lot_key(lt)
            if lk:
                exact[(m, lk)].append(acct)
                # Range like '31-33' expands to 31, 32, 33
                mr = re.fullmatch(r"(\d+)-(\d+)", lk)
                if mr and int(mr.group(2)) > int(mr.group(1)) and int(mr.group(2)) - int(mr.group(1)) <= 5:
                    for k in range(int(mr.group(1)), int(mr.group(2)) + 1):
                        by_alt[(m, str(k))].append(acct)
                # Dot vs dash (e.g. 5.1 <-> 5-1)
                if "." in lk:
                    by_alt[(m, lk.replace(".", "-"))].append(acct)
                # Letter suffix with trailing digits e.g. 13-008-A -> 8A
                m_let = re.fullmatch(r"(\d+[A-Z])", lk)
                if m_let:
                    pass
                # Drop trailing -ON
                if lk.endswith("-ON"):
                    by_alt[(m, lk[:-3])].append(acct)

    def sort_key(r):
        mlr = (r.get("map_lot_raw") or "").upper()
        is_on = 1 if mlr.endswith("-ON") else 0
        return (is_on, -(r.get("land_value") or 0), -(r.get("total_value") or 0), r["account"])

    for d in (exact, by_alt):
        for k in d:
            # Deduplicate by account
            seen = set()
            uniq = []
            for r in d[k]:
                if r["account"] not in seen:
                    seen.add(r["account"])
                    uniq.append(r)
            uniq.sort(key=sort_key)
            d[k] = uniq
    return exact, by_alt


def _collect_matching_accounts(sheet_map: str, lot: str | None, exact, by_alt):
    if not lot:
        return "unmatched", []
    lk = _norm_lot_key(lot)
    recs = []
    seen = set()

    def add(lst):
        for r in lst:
            if r["account"] not in seen:
                seen.add(r["account"])
                recs.append(r)

    kind = "unmatched"
    if (sheet_map, lk) in exact:
        add(exact[(sheet_map, lk)])
        kind = "exact"
    if (sheet_map, lk) in by_alt:
        add(by_alt[(sheet_map, lk)])
        if kind == "unmatched":
            kind = "alt_exact"
    # Normalize OCR dot/dash confusion (e.g. '5-1' vs '5.1')
    if kind == "unmatched" and "-" in lk:
        alt = lk.replace("-", ".")
        if (sheet_map, alt) in exact:
            add(exact[(sheet_map, alt)])
            kind = "dot_match"
    if kind == "unmatched":
        # Check -ON sub-accounts or parent letter (e.g. 12A -> 12 only if exact not present)
        m_let = re.fullmatch(r"(\d+(?:-\d+)*)[A-Z]", lk)
        if m_let:
            pk = m_let.group(1)
            if (sheet_map, pk) in exact:
                add(exact[(sheet_map, pk)])
                kind = "letter_parent"
    return kind, recs


def _attach_unmatched_sub_accounts(features: list[dict], tax_roll: dict, matched_accounts: set[int]):
    by_key = {}
    for f in features:
        p = f["properties"]
        if p.get("lot"):
            by_key[(p["map"], _norm_lot_key(p["lot"]))] = f
    real_accts = [a for a in tax_roll["accounts"] if a.get("map_lot_raw") and not a.get("is_utility")]
    attached = 0
    for a in real_accts:
        if a["account"] in matched_accounts:
            continue
        m = a["map"]
        lf = _norm_lot_key(a.get("lot_full"))
        if not lf:
            continue
        # Only auto-attach explicit sub-accounts (-ON, -001/-002.. under big parent, or letter/dash sub of a big matched parent)
        is_on = lf.endswith("-ON")
        parts = lf.split("-")
        parent_ft = None
        if is_on:
            base = lf[:-3]
            parent_ft = by_key.get((m, base))
        elif len(parts) >= 2:
            for k in range(len(parts) - 1, 0, -1):
                pk = "-".join(parts[:k])
                if (m, pk) in by_key:
                    # Only attach if it's a sub-number like -001 or -A or -B or -9x on a parent parcel
                    if parts[-1].isdigit() or re.fullmatch(r"[A-Z]", parts[-1]):
                        parent_ft = by_key[(m, pk)]
                        break
        if parent_ft is None:
            continue
        pp = parent_ft["properties"]
        sec = pp.get("secondary_accounts") or []
        sec.append({
            "account": a["account"],
            "owner": a["owner"],
            "map_lot_raw": a["map_lot_raw"],
            "land_value": a["land_value"],
            "building_value": a["building_value"],
            "exempt_value": a["exempt_value"],
            "total_value": a["total_value"],
            "tax_amount": a["tax_amount"],
            "taxacres": a["acres"],
            "deed_ref": a["deed_ref"],
        })
        pp["secondary_accounts"] = sec
        pp["is_multi_lot"] = True
        matched_accounts.add(a["account"])
        attached += 1
    return attached


def _drop_spurious_holes(geoms_list):
    pts = [g.representative_point() for g in geoms_list]
    pt_tree = STRtree(pts)
    out = []
    dropped = 0
    for i, g in enumerate(geoms_list):
        parts = []
        for p in g.geoms:
            keep_h = []
            for h in p.interiors:
                hp = Polygon(h)
                if any(j != i and hp.contains(pts[j]) for j in pt_tree.query(hp)):
                    keep_h.append(h)
                else:
                    dropped += 1
            parts.append(Polygon(p.exterior, keep_h))
        out.append(G.to_multipolygon(make_valid(unary_union(parts))) or g)
    return out, dropped


def _load_seed_parcels(georef: dict, cousub_utm):
    ov_path = os.path.join(C.PKG_DIR, "label_overrides.json")
    overrides = json.load(open(ov_path)) if os.path.exists(ov_path) else {}
    drop_ids = set(overrides.get("_drop", []))
    label_map = overrides.get("labels", {})
    acres_map = overrides.get("acres", {})

    # Priority: 6 insets -> 4 detail sheets -> 16 rural sheets
    order = ["10_i1", "11_i1", "14_i1", "19_i1", "19_i2", "19_i3", "13A", "17", "18", "19"] + [str(i) for i in range(1, 17)]
    raw_items = []
    for s in order:
        if s not in georef:
            continue
        ppath = os.path.join(C.WORK_DIR, f"map_{s}.polys.json")
        if not os.path.exists(ppath):
            continue
        data = json.load(open(ppath))
        lbl_path = os.path.join(C.WORK_DIR, f"map_{s}.labels.json")
        labels = json.load(open(lbl_path)) if os.path.exists(lbl_path) else {}
        tr = georef[s]
        is_detail = (s in C.DETAIL_SHEETS) or ("_" in s)
        spage, surl = _sheet_meta(s)
        for p in data["parcels"]:
            key = f"{s}:{p['id']}"
            if key in drop_ids:
                continue
            ext = _tx_ring_px_to_utm(p["rings"][0], tr)
            holes = [_tx_ring_px_to_utm(hr, tr) for hr in p["rings"][1:]]
            try:
                g = Polygon(ext, holes)
                g = g.simplify(0.6 if is_detail else 1.5, preserve_topology=True)
                if not g.is_valid:
                    g = make_valid(g)
            except Exception:
                continue
            g = G.to_multipolygon(g)
            if g is None:
                continue
            gc = G.to_multipolygon(make_valid(g.intersection(cousub_utm.buffer(5.0))))
            if gc is None or gc.area < 80.0:
                continue
            lbl = labels.get(str(p["id"]), {})
            lot_raw = label_map[key] if key in label_map else lbl.get("lot")
            # Drop M11 Inset #1 & #2 dummy mask boxes
            if s == "11" and p["area_acres_scale"] > 120 and p["bbox_px"][0] > 8700:
                continue
            if s == "11" and p["bbox_px"][0] >= 3450 and p["bbox_px"][2] <= 3100 and p["bbox_px"][1] < 450:
                continue
            # Drop explicit 'P/O MAP 17/18/19' or 'INSET' cutout placeholders on rural sheets
            if not is_detail and lot_raw and re.search(r"INSET\s*#?\s*\d+", str(lot_raw), re.I):
                continue
            verified = (key in label_map) or bool(lbl.get("verified", False))
            map_ac = acres_map.get(key, lbl.get("acres"))
            if not lot_raw and p.get("dmax_ft", 99) < 35.0 and p.get("compact", 1.0) < 0.25:
                continue
            if not lot_raw and gc.area < 600.0:
                continue
            tgt_map, tgt_lot = _canonical_target(s, lot_raw)
            # For unlabeled parcels on rural sheets like M8 (Norway Point), map 8 has 0 accounts -> treat as M11? Leave raw map
            raw_items.append({
                "src_sheet": s,
                "src_id": p["id"],
                "sheet": tgt_map,
                "lot": tgt_lot,
                "is_detail": is_detail,
                "geom_utm": gc,
                "orig_area": gc.area,
                "map_acres": map_ac,
                "label_raw": lbl.get("raw", ""),
                "label_verified": verified,
                "source_page": spage,
                "source_url": surl,
            })

    # Disjoint placement: detail/insets first, then labeled before unlabeled, smallest-first
    raw_items.sort(key=lambda r: (0 if r["is_detail"] else 1, 0 if r["lot"] else 1, r["orig_area"]))
    kept = []
    placed = []
    tree_dirty = True
    st = None
    for item in raw_items:
        g = item["geom_utm"]
        if placed:
            if tree_dirty:
                st = STRtree(placed)
                tree_dirty = False
            hits = [placed[k] for k in st.query(g) if placed[k].intersects(g)]
            if hits:
                g2 = G.to_multipolygon(make_valid(g.difference(unary_union(hits))))
                if g2 is None or g2.area < 120.0:
                    continue
                if g2.area < 0.15 * item["orig_area"] and g2.area < 800.0:
                    continue
                g = g2
        item["geom_utm"] = g
        kept.append(item)
        placed.append(g)
        tree_dirty = True

    dissolved = []
    by_lot = defaultdict(list)
    for item in kept:
        if item["lot"]:
            by_lot[(item["sheet"], item["lot"])].append(item)
        else:
            dissolved.append(item)
    for (s, lot), group in by_lot.items():
        if len(group) == 1:
            dissolved.append(group[0])
        else:
            u = G.to_multipolygon(make_valid(unary_union([x["geom_utm"] for x in group])))
            if u is None:
                continue
            rep = max(group, key=lambda x: (1 if _sheet_to_map(x["src_sheet"]) == s else 0, 1 if x["map_acres"] is not None else 0, x["geom_utm"].area))
            raws = " | ".join(dict.fromkeys(x["label_raw"] for x in group if x["label_raw"]))
            dissolved.append({
                **rep,
                "geom_utm": u,
                "orig_area": u.area,
                "label_raw": raws,
                "label_verified": any(x["label_verified"] for x in group),
            })

    cleaned_geoms, n_dropped = _drop_spurious_holes([it["geom_utm"] for it in dissolved])
    for it, cg in zip(dissolved, cleaned_geoms):
        it["geom_utm"] = cg
    print(f"  Dropped {n_dropped} spurious interior holes on seed polygons", flush=True)
    return dissolved


def _extract_shared_arcs(lbl: np.ndarray, ox: float, oy: float, res: float):
    P = np.pad(lbl, 1, mode="constant", constant_values=OUT_LBL)
    adj = defaultdict(list)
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


def _simplify_arc_pts(pts, tol: float, closed: bool, smooth: bool = True):
    if len(pts) <= 2:
        return pts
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
    res = ps[0]
    for p in ps[1:]:
        if res.contains(p.representative_point()):
            res = res.symmetric_difference(p)
        else:
            res = res.union(p)
    return G.to_multipolygon(make_valid(res))


def _build_clean_coverage(arcs: list[dict], target_labels: set[int], detail_labels: set[int],
                          rural_tol: float = 2.0, detail_tol: float = 0.9):
    arc_tols = [
        detail_tol if (a["left"] in detail_labels or a["right"] in detail_labels) else rural_tol
        for a in arcs
    ]
    arc_smooth = [True] * len(arcs)

    def build_for(subset_labels: set[int], polys_cur: dict):
        lines = defaultdict(list)
        for ai, arc in enumerate(arcs):
            l, r = arc["left"], arc["right"]
            if l not in subset_labels and r not in subset_labels:
                continue
            sp = _simplify_arc_pts(arc["pts"], tol=arc_tols[ai], closed=arc["closed"], smooth=arc_smooth[ai])
            if len(sp) < 2:
                continue
            seg = LineString(sp)
            if seg.length < 1e-6:
                continue
            if l in subset_labels:
                lines[l].append(seg)
            if r in subset_labels:
                lines[r].append(seg)
        for lid in subset_labels:
            mp = _assemble_label_poly(lines.get(lid, []))
            if mp is not None:
                polys_cur[lid] = mp
        return polys_cur

    polys = build_for(target_labels, {})
    for fallback_tol in (0.6, 0.35):
        bad_labels = set()
        bad_pairs = set()
        ids = sorted(polys.keys())
        gs = [polys[k] for k in ids]
        tree = STRtree(gs)
        for i, lid in enumerate(ids):
            g = gs[i]
            if not g.is_valid or g.is_empty:
                bad_labels.add(lid)
                continue
            for j in tree.query(g):
                if j <= i:
                    continue
                inter = g.intersection(gs[j])
                if not inter.is_empty and inter.area > 0.25:
                    bad_pairs.add((lid, ids[j]))
                    bad_pairs.add((ids[j], lid))
        if not bad_labels and not bad_pairs:
            break
        touched = set(bad_labels)
        for ai, arc in enumerate(arcs):
            l, r = arc["left"], arc["right"]
            if l in bad_labels or r in bad_labels or (l, r) in bad_pairs:
                arc_tols[ai] = min(arc_tols[ai], fallback_tol)
                arc_smooth[ai] = False
                if l in target_labels:
                    touched.add(l)
                if r in target_labels:
                    touched.add(r)
        polys = build_for(touched, polys)
        print(f"  refined {len(touched)} labels at tol={fallback_tol}m (bad_pairs={len(bad_pairs)//2})", flush=True)
    return polys


def run(res: float = RES_M, d_max_m: float = D_MAX_M):
    t0 = time.time()
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    tax_roll = json.load(open(C.TAX_ROLL_JSON))
    exact, by_alt = _build_tax_roll_index(tax_roll)
    cousub_utm = G.load_cousub_utm()
    cousub_geo = G.load_cousub_geo()

    items = _load_seed_parcels(georef, cousub_utm)
    n = len(items)
    print(f"[{time.time()-t0:5.1f}s] Loaded {n} clean seed parcels (dissolved by (map, lot))", flush=True)

    minx, miny, maxx, maxy = cousub_utm.bounds
    pad = 25.0
    ox = float(np.floor(minx - pad))
    oy = float(np.ceil(maxy + pad))
    W = int(np.ceil((maxx + pad - ox) / res))
    H = int(np.ceil((oy - (miny - pad)) / res))

    def to_rc(coords):
        arr = np.asarray(coords, dtype=np.float64)
        c = np.round((arr[:, 0] - ox) / res).astype(np.int32)
        r = np.round((oy - arr[:, 1]) / res).astype(np.int32)
        return np.column_stack([c, r])

    town_mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(town_mask, [to_rc(cousub_utm.exterior.coords)], 1)

    labels_grid = np.zeros((H, W), dtype=np.int32)
    paint_order = sorted(range(n), key=lambda i: -items[i]["geom_utm"].area)
    for i in paint_order:
        pid_int = i + 1
        for p in items[i]["geom_utm"].geoms:
            cv2.fillPoly(labels_grid, [to_rc(p.exterior.coords)], pid_int)
            for hr in p.interiors:
                cv2.fillPoly(labels_grid, [to_rc(hr.coords)], 0)

    for i in range(n):
        pid_int = i + 1
        if not np.any(labels_grid == pid_int):
            rp = items[i]["geom_utm"].representative_point()
            c, r = to_rc([[rp.x, rp.y]])[0]
            if 0 <= r < H and 0 <= c < W:
                labels_grid[r, c] = pid_int

    empty_mask = labels_grid == 0
    dist_px, idxs = ndimage.distance_transform_edt(empty_mask, return_indices=True)
    vor = labels_grid[idxs[0], idxs[1]]
    vor[dist_px * res > d_max_m] = OPEN_LBL
    vor[town_mask == 0] = OUT_LBL
    print(f"[{time.time()-t0:5.1f}s] Voronoi complete ({W}x{H} @ {res}m/px, d_max={d_max_m}m)", flush=True)

    arcs = _extract_shared_arcs(vor, ox, oy, res)
    target_labels = set(range(1, n + 1))
    detail_labels = {i + 1 for i, it in enumerate(items) if it["is_detail"]}
    polys = _build_clean_coverage(arcs, target_labels, detail_labels)
    # Guard against polygonize dropping a large disjoint/pinched part (e.g. multi-sheet 15-29!)
    recovered = 0
    for i, it in enumerate(items):
        lid = i + 1
        seed_a = it["geom_utm"].area
        built = polys.get(lid)
        if built is None or (seed_a > 50000.0 and built.area < 0.70 * seed_a):
            polys[lid] = G.to_multipolygon(make_valid(it["geom_utm"].intersection(cousub_utm)))
            recovered += 1
    if recovered:
        print(f"  Recovered {recovered} parcel(s) where polygonize lost >30% area", flush=True)
    print(f"[{time.time()-t0:5.1f}s] Built {len(polys)}/{n} clean shared-arc parcels", flush=True)

    wgs_items = []
    for i, it in enumerate(items):
        mp_utm = polys.get(i + 1)
        if mp_utm is None or mp_utm.is_empty:
            continue
        g_geo = G.clean_wgs84(G.to_geo(mp_utm))
        g_geo = G.clean_wgs84(g_geo.intersection(cousub_geo))
        mp = G.to_multipolygon(g_geo)
        if mp is None:
            continue
        wgs_items.append((it, mp))

    # Interior-hole sliver guard BEFORE final WGS84 zero-overlap subtraction
    valid_indices = [i for i in range(len(wgs_items)) if wgs_items[i][1] is not None]
    wgs_geoms_clean, n_post_holes = _drop_spurious_holes([wgs_items[i][1] for i in valid_indices])
    print(f"  Post-WGS84 hole guard dropped {n_post_holes} spurious interior holes", flush=True)
    for idx_pos, i in enumerate(valid_indices):
        wgs_items[i] = (wgs_items[i][0], wgs_geoms_clean[idx_pos])

    # Strict zero-overlap guard post-WGS84 (area-ascending so enclaves survive)
    wgs_order = sorted(range(len(wgs_items)), key=lambda i: (wgs_items[i][1].area, 0 if wgs_items[i][0]["lot"] else 1))
    placed_wgs = []
    final_wgs = [None] * len(wgs_items)
    for i in wgs_order:
        g = wgs_items[i][1]
        if placed_wgs:
            wt = STRtree(placed_wgs)
            hits = [placed_wgs[k] for k in wt.query(g) if placed_wgs[k].intersects(g)]
            if hits:
                uh = G.to_multipolygon(make_valid(union_all(hits)))
                if uh is not None:
                    g2 = G.to_multipolygon(make_valid(difference(g, uh)))
                    g = g2 if (g2 is not None and not g2.is_empty) else None
        if g is not None:
            final_wgs[i] = g
            placed_wgs.append(g)

    features = []
    by_sheet = defaultdict(list)
    unlabeled_seq = {}
    matched_accounts = set()

    for (item, _), mp in zip(wgs_items, final_wgs):
        if mp is None or mp.is_empty:
            continue
        # Drop microscopic (< ~25 m^2) subtraction dust fragments inside MultiPolygons
        big_parts = [pt for pt in mp.geoms if pt.area > 3e-9]
        if not big_parts:
            continue
        mp = G.to_multipolygon(make_valid(unary_union(big_parts)))
        if mp is None or mp.is_empty:
            continue
        s = item["sheet"]
        calc_ac = G.geodesic_area_acres(mp)
        if calc_ac < 0.03:
            continue
        lot = item["lot"]
        map_ac = item["map_acres"]
        match_kind, recs = _collect_matching_accounts(s, lot, exact, by_alt)
        primary = recs[0] if recs else None
        secondary = [
            {
                "account": r["account"],
                "owner": r["owner"],
                "map_lot_raw": r["map_lot_raw"],
                "land_value": r["land_value"],
                "building_value": r["building_value"],
                "exempt_value": r["exempt_value"],
                "total_value": r["total_value"],
                "tax_amount": r["tax_amount"],
                "taxacres": r["acres"],
                "deed_ref": r["deed_ref"],
            }
            for r in recs[1:]
        ]
        for r in recs:
            matched_accounts.add(r["account"])

        book_ac = primary["acres"] if primary else None
        tax_ac = book_ac if book_ac is not None else map_ac
        ratio = round(calc_ac / tax_ac, 4) if (tax_ac is not None and tax_ac > 0) else None
        if lot:
            parcelid = f"{s}-{lot}"
        else:
            unlabeled_seq[s] = unlabeled_seq.get(s, 0) + 1
            parcelid = f"{s}-U{unlabeled_seq[s]}"

        ft = {
            "type": "Feature",
            "properties": {
                "parcelid": parcelid,
                "map": s,
                "lot": lot,
                "taxacres": tax_ac,
                "map_acres": map_ac,
                "calcacres": round(calc_ac, 3),
                "area_ratio": ratio,
                "tax_roll_match": match_kind,
                "tax_account": primary["account"] if primary else None,
                "map_lot_raw": primary["map_lot_raw"] if primary else None,
                "is_multi_lot": bool(len(recs) > 1),
                "owner": primary["owner"] if primary else None,
                "mailing_addr": primary["mailing_addr"] if primary else None,
                "situs_addr": primary["situs_addr"] if primary else None,
                "land_value": primary["land_value"] if primary else None,
                "building_value": primary["building_value"] if primary else None,
                "exempt_value": primary["exempt_value"] if primary else None,
                "total_value": primary["total_value"] if primary else None,
                "tax_amount": primary["tax_amount"] if primary else None,
                "exemptions": primary["exemptions"] if primary else None,
                "deed_ref": primary["deed_ref"] if primary else None,
                "secondary_accounts": secondary if secondary else None,
                "label_raw": item["label_raw"],
                "label_verified": item["label_verified"],
                "source_page": item["source_page"],
                "source_url": item["source_url"],
                "tax_roll_url": tax_roll["source_url"],
            },
            "geometry": mapping(mp),
        }
        features.append(ft)
        by_sheet[s].append(ft)

    n_sub = _attach_unmatched_sub_accounts(features, tax_roll, matched_accounts)
    print(f"  Attached {n_sub} unmatched sub/-ON accounts onto parent polygons", flush=True)

    features.sort(key=lambda f: (_map_sort_key(f["properties"]["map"]), f["properties"]["parcelid"]))
    G.write_geojsonl(features, C.PARCELS_GEOJSONL)
    for s, sfs in by_sheet.items():
        G.write_geojsonl(sfs, os.path.join(C.BY_SHEET_DIR, f"map_{s}.geojsonl"))

    real_accts = [a for a in tax_roll["accounts"] if a.get("map_lot_raw") and not a.get("is_utility")]
    unlinked = [a for a in real_accts if a["account"] not in matched_accounts]
    linked_val = sum(a["total_value"] for a in real_accts if a["account"] in matched_accounts)
    total_val = sum(a["total_value"] for a in real_accts)
    recon = {
        "n_features": len(features),
        "n_real_accounts": len(real_accts),
        "n_linked_accounts": len(matched_accounts),
        "n_unlinked_accounts": len(unlinked),
        "linked_value": linked_val,
        "total_real_value": total_val,
        "pct_value_linked": round(100.0 * linked_val / max(1, total_val), 2),
        "unlinked_accounts": [
            {
                "account": a["account"],
                "map": a["map"],
                "map_lot_raw": a["map_lot_raw"],
                "lot_full": a["lot_full"],
                "owner": a["owner"],
                "situs_addr": a["situs_addr"],
                "acres": a["acres"],
                "total_value": a["total_value"],
            }
            for a in sorted(unlinked, key=lambda r: (_map_sort_key(r["map"]), r["map_lot_raw"]))
        ],
    }
    recon_path = os.path.join(C.OUTPUT_DIR, "reconciliation_2026.json")
    with open(recon_path, "w") as f:
        json.dump(recon, f, indent=2)

    tot_ac = sum(f["properties"]["calcacres"] for f in features)
    n_linked = sum(1 for f in features if f["properties"]["tax_account"] is not None)
    print(
        f"[{time.time()-t0:5.1f}s] Wrote {len(features)} features ({tot_ac:.1f} ac) -> {C.PARCELS_GEOJSONL}\n"
        f"  Linked parcels: {n_linked}/{len(features)} | Accounts: {len(matched_accounts)}/{len(real_accts)} "
        f"({100*len(matched_accounts)/max(1,len(real_accts)):.1f}%) | Value: ${linked_val:,}/${total_val:,} ({recon['pct_value_linked']:.2f}%)",
        flush=True,
    )


if __name__ == "__main__":
    run()
