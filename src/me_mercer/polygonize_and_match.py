"""Stage 4-5: Polygonize each SHEET-1..15 PDF natively in its own vector CAD frame
(augmented with the closed town boundary from TOWN-OF-MERCER-INDEX.pdf so edge parcels
always seal cleanly), assign that sheet's own OCR red lot labels, match to the 2026
commitment book, transform all 15 sheets into EPSG:26919 (NAD83 / UTM 19N), clip to TIGER,
enforce zero-overlap + interior-hole sliver guard, and write output/mercer/parcels.geojsonl.

Why per-sheet native polygonization instead of polygonizing TOWN-OF-MERCER-INDEX.pdf?
The index map omits many interior subdivision lot lines (e.g. Map 1 lots 16..16-4, 7..9-2,
2..4), whereas SHEET-1..15 contain 100% of parcel boundaries at 1"=500' (Maps 1-10) and
1"=100' (Maps 11-15) with crisp red lot numbers on every single parcel.

Outputs:
  * data/mercer/intermediate/labeled_parcels.geojsonl
  * output/mercer/parcels.geojsonl
"""
from __future__ import annotations
from collections import Counter, defaultdict
import json
import math
import os
import re
import numpy as np
import shapely
from shapely import STRtree, make_valid
from shapely.geometry import LineString, MultiLineString, Point, Polygon, mapping
from shapely.ops import nearest_points, polygonize, unary_union
import config as C
import geo_utils as G
from georeference import apply_affine, apply_sim
from parse_tax_roll import _normalize_lot_tokens


def _norm_ocr_lot(raw: str | None) -> str | None:
    if not raw:
        return None
    s = re.sub(r"\s+", "", str(raw).strip().upper())
    s = re.sub(r"[^0-9A-Z-]", "", s)
    if not s:
        return None
    toks = [t for t in s.split("-") if t]
    if not toks or not re.match(r"^\d+", toks[0]):
        return None
    lot_lbl, _, _ = _normalize_lot_tokens(toks)
    return lot_lbl


def _idx_to_utm(geom, g_idx: dict):
    fn = apply_affine if g_idx["method"] == "affine" else apply_sim
    params = g_idx[g_idx["method"]]

    def _xf(x, y, z=None):
        pts = np.column_stack([np.asarray(x, dtype=float), np.asarray(y, dtype=float)])
        out = fn(pts, params)
        return out[:, 0], out[:, 1]

    return shapely.ops.transform(_xf, geom)


def _sheet_to_idx(geom, gs: dict):
    def _xf(x, y, z=None):
        pts = np.column_stack([np.asarray(x, dtype=float), np.asarray(y, dtype=float)])
        out = apply_sim(pts, gs)
        return out[:, 0], out[:, 1]

    return shapely.ops.transform(_xf, geom)


def _idx_to_sheet_pts(pts: np.ndarray, gs: dict) -> np.ndarray:
    s = gs["scale"]
    th = math.radians(gs["theta_deg"])
    c, sn = math.cos(th), math.sin(th)
    R = np.array([[c, -sn], [sn, c]])
    t = np.array([gs["tx"], gs["ty"]])
    return ((pts - t) @ R) / s


def _build_closed_index_town_lines(cad_idx: dict) -> list[list[float]]:
    """Close dash-dot gaps in INDEX `town` boundary (med=1.72 pt, p99=5.19 pt) for clean walling."""
    segs = list(cad_idx["groups"]["town"])
    # Exclude stray neighbor stub ticks far from town perimeter? Keep all near main loop;
    # bridge deg-1 town endpoints to nearest other town endpoint/segment within 6.5 pt.
    ls_list = [LineString([(x1, y1), (x2, y2)]) for x1, y1, x2, y2 in segs if math.hypot(x2 - x1, y2 - y1) > 1e-4]
    deg = Counter()
    for ls in ls_list:
        for p in (ls.coords[0], ls.coords[-1]):
            deg[(round(p[0], 2), round(p[1], 2))] += 1
    tree = STRtree(ls_list)
    bridges = []
    for i, ls in enumerate(ls_list):
        for ep in (ls.coords[0], ls.coords[-1]):
            if deg[(round(ep[0], 2), round(ep[1], 2))] > 1:
                continue
            pt = Point(ep)
            best_d = 6.5
            best_q = None
            for j in tree.query(pt.buffer(6.5)):
                if j == i:
                    continue
                q = nearest_points(pt, ls_list[j])[1]
                d = pt.distance(q)
                if 1e-3 < d < best_d:
                    best_d = d
                    best_q = q
            if best_q is not None:
                bridges.append([ep[0], ep[1], best_q.x, best_q.y])
    return segs + bridges


def _is_sheet_frame_line(x1: float, y1: float, x2: float, y2: float, W: float, H: float) -> bool:
    """Filter out straight plot-viewport / match-line border bars crossing a sheet."""
    dx, dy = abs(x2 - x1), abs(y2 - y1)
    L = math.hypot(dx, dy)
    if L > 650.0:
        return True
    # Outer vertical/horizontal margin border lines
    if dx < 1.0 and L > 200.0 and (x1 < 75.0 or x1 > W - 75.0):
        return True
    if dy < 1.0 and L > 200.0 and (y1 < 95.0 or y1 > H - 45.0):
        return True
    return False


def _polygonize_sheet(sheet: str, info: dict, gs: dict, idx_town_segs: list[list[float]], g_idx: dict):
    """Polygonize one sheet in its own native CAD coords, with INDEX town line walling."""
    g = info["groups"]
    W, H = info["width"], info["height"]
    max_gap = 4.2 if int(sheet) <= 10 else 6.0
    town_gap = 10.0 if int(sheet) <= 10 else 12.0

    layer_lines: dict[str, list[LineString]] = {"parcel": [], "road": [], "town": [], "water": []}
    all_ls = []
    all_g = []
    deg = Counter()

    for k in ("parcel", "road", "town", "water"):
        for x1, y1, x2, y2 in g[k]:
            L = math.hypot(x2 - x1, y2 - y1)
            if L < 1e-3:
                continue
            if k == "town" and _is_sheet_frame_line(x1, y1, x2, y2, W, H):
                continue
            ls = LineString([(x1, y1), (x2, y2)])
            layer_lines[k].append(ls)
            all_ls.append(ls)
            all_g.append(k)
            deg[(round(x1, 1), round(y1, 1))] += 1
            deg[(round(x2, 1), round(y2, 1))] += 1

    # Add closed INDEX town boundary lines transformed into this sheet's frame (seals edge lots!)
    t_arr = np.array(idx_town_segs, dtype=float)
    tp1 = _idx_to_sheet_pts(t_arr[:, :2], gs)
    tp2 = _idx_to_sheet_pts(t_arr[:, 2:], gs)
    for a, b in zip(tp1, tp2):
        # Keep only segments near the sheet's active map box
        if max(a[0], b[0]) < -50 or min(a[0], b[0]) > W + 50 or max(a[1], b[1]) < -50 or min(a[1], b[1]) > H + 50:
            continue
        ls = LineString([(float(a[0]), float(a[1])), (float(b[0]), float(b[1]))])
        if ls.length < 1e-3:
            continue
        layer_lines["town"].append(ls)
        all_ls.append(ls)
        all_g.append("town")
        deg[(round(a[0], 1), round(a[1], 1))] += 1
        deg[(round(b[0], 1), round(b[1], 1))] += 1

    # Also bridge dangling degree-1 endpoints within each sheet
    tree = STRtree(all_ls)
    bridges = []
    seen_b = set()
    for i, (ls, k) in enumerate(zip(all_ls, all_g)):
        if k == "water" and ls.length < 0.45:
            continue
        lim = town_gap if k == "town" else (3.5 if k == "water" else max_gap)
        for ep in (ls.coords[0], ls.coords[-1]):
            if deg[(round(ep[0], 1), round(ep[1], 1))] > 1:
                continue
            pt = Point(ep)
            bd = lim + 1e-6
            bq = None
            for j in tree.query(pt.buffer(lim)):
                if j == i:
                    continue
                if k == "town" and all_g[j] != "town":
                    l2 = 4.2
                elif k == "water" and all_g[j] == "water" and all_ls[j].length < 0.35:
                    continue
                else:
                    l2 = lim
                q = nearest_points(pt, all_ls[j])[1]
                d = pt.distance(q)
                if 1e-7 < d < min(bd, l2):
                    bd = d
                    bq = q
            if bq is not None:
                bk = tuple(sorted([(round(ep[0], 1), round(ep[1], 1)), (round(bq.x, 1), round(bq.y, 1))]))
                if bk not in seen_b:
                    seen_b.add(bk)
                    # Overshoot target segment by 0.12 pt so GEOS unary_union guarantees a crossing node
                    # (no floating-point T-junction miss; tiny dangling overshoot is ignored by polygonize).
                    vx, vy = bq.x - ep[0], bq.y - ep[1]
                    vl = math.hypot(vx, vy)
                    if vl > 1e-8:
                        ov = 0.12
                        ex, ey = bq.x + ov * vx / vl, bq.y + ov * vy / vl
                        sx, sy = ep[0] - 0.02 * vx / vl, ep[1] - 0.02 * vy / vl
                        bridges.append(LineString([(sx, sy), (ex, ey)]))

    # Exact floating-point unary_union (DO NOT call set_precision here — snapping a bridge endpoint
    # onto a coarse grid pulls it off sloped target segments and breaks T-junctions!).
    noded = unary_union(all_ls + bridges)
    faces = list(polygonize(noded))

    # Perimeter layer fractions per face
    trees = {k: STRtree(layer_lines[k]) for k in ("parcel", "road", "town", "water") if layer_lines[k]}
    recs = []
    for fid, poly in enumerate(faces):
        if poly.is_empty or poly.area < 0.8:
            continue
        bdry = poly.boundary
        perim = max(bdry.length, 1e-9)
        fracs = {}
        buf = bdry.buffer(0.35 if int(sheet) <= 10 else 0.7)
        for k in ("parcel", "road", "town", "water"):
            if k not in trees:
                fracs[k] = 0.0
                continue
            hlen = 0.0
            for h in trees[k].query(buf):
                inter = layer_lines[k][h].intersection(buf)
                if not inter.is_empty:
                    hlen += inter.length
            fracs[k] = min(1.0, hlen / perim)
        geom_utm = _idx_to_utm(_sheet_to_idx(poly, gs), g_idx)
        if not geom_utm.is_valid:
            geom_utm = make_valid(geom_utm)
        if geom_utm.is_empty or geom_utm.area < 15.0:
            continue
        recs.append({
            "sheet": sheet,
            "fid": fid,
            "poly_sh": poly,
            "geom_utm": geom_utm,
            "calc_ac": geom_utm.area * G.ACRES_PER_M2,
            "f_parcel": fracs["parcel"],
            "f_road": fracs["road"],
            "f_town": fracs["town"],
            "f_water": fracs["water"],
            "ocr_tokens": [],
        })
    return recs


def _area_score(calc_ac: float, ref_ac: float | None) -> float:
    if ref_ac is None or ref_ac <= 0 or calc_ac <= 0:
        return 0.75
    return abs(math.log(calc_ac / ref_ac))


def _load_tax_lookups(tax_roll: dict):
    by_ck: dict[str, list[dict]] = defaultdict(list)
    by_lk: dict[str, list[dict]] = defaultdict(list)
    by_map: dict[str, list[dict]] = defaultdict(list)
    for r in tax_roll["records"]:
        if r.get("is_utility"):
            continue
        ck = r["canonical_key"]
        if not ck:
            continue
        by_ck[ck].append(r)
        if r["loose_key"]:
            by_lk[r["loose_key"]].append(r)
        by_map[r["map"]].append(r)
    return by_ck, by_lk, by_map


def _resolve_key(map_s: str, lot_raw: str, by_ck, by_lk, allow_digit_sub: bool = False):
    lot_norm = _norm_ocr_lot(lot_raw)
    if not lot_norm:
        return None
    ck = f"{map_s}-{lot_norm}"
    if ck in by_ck:
        recs = by_ck[ck]
        pri = next((r for r in recs if not r["is_unit_only"]), recs[0])
        return ck, "exact", pri
    lk = ck.replace("-", "")
    if lk in by_lk:
        recs = by_lk[lk]
        pri = next((r for r in recs if not r["is_unit_only"]), recs[0])
        return pri["canonical_key"], "loose", pri
    # Single-character OCR confusion fallback (e.g., AutoCAD flat-topped '3' <-> '8', '6' <-> '8', '1' <-> '7')
    if allow_digit_sub:
        confusions = {
            "8": ("3", "6", "9", "5"),
            "3": ("8", "5", "2"),
            "6": ("8", "5"),
            "5": ("3", "6", "8"),
            "1": ("7", "4", "I"),
            "7": ("1", "2"),
            "2": ("7", "3", "Z"),
            "0": ("8", "6", "9"),
            "9": ("8", "3", "0"),
            "O": ("0",),
            "I": ("1",),
            "B": ("8", "3"),
            "S": ("5", "3"),
            "Z": ("2",),
        }
        hits = []
        for idx, ch in enumerate(lot_norm):
            for rep in confusions.get(ch, ()):
                cand_lot = lot_norm[:idx] + rep + lot_norm[idx + 1:]
                cand_ck = f"{map_s}-{cand_lot}"
                if cand_ck in by_ck:
                    recs = by_ck[cand_ck]
                    pri = next((r for r in recs if not r["is_unit_only"]), recs[0])
                    hits.append((cand_ck, "loose", pri))
        if hits:
            return hits
    return None


def _expand_and_merge_ocr(ocr_items: list[dict]) -> list[dict]:
    """Repair OCR tokens split horizontally across narrow hyphens ('7-' + '-3' / '1-' + '3')
    and expand multi-line crops ('13-4\\n13-3\\n1-2') without calling glm-ocr again.
    """
    out = list(ocr_items)
    # 1) Merge trailing-'-' tokens with immediately right-adjacent digit/sublot tokens (dy <= 1.8 pt)
    used_left = set()
    used_right = set()
    for i, a in enumerate(ocr_items):
        ra = (a.get("raw") or "").strip().upper().replace("—", "-").replace("–", "-")
        if not ra.endswith("-") or len(ra) > 8:
            continue
        best_j = None
        best_dx = 999.0
        for j, b in enumerate(ocr_items):
            if i == j:
                continue
            dx = b["cx"] - a["cx"]
            dy = abs(b["cy"] - a["cy"])
            if dy <= 1.8 and 0.0 < dx <= 16.0 and dx < best_dx:
                rb = (b.get("raw") or "").strip().upper().replace("—", "-").replace("–", "-")
                rb_clean = re.sub(r"[^0-9A-Z-]", "", rb).lstrip("-")
                if re.match(r"^\d+[A-Z]?$", rb_clean):
                    best_dx = dx
                    best_j = j
        if best_j is not None:
            b = ocr_items[best_j]
            rb = (b.get("raw") or "").strip().upper().replace("—", "-").replace("–", "-")
            rb_clean = re.sub(r"[^0-9A-Z-]", "", rb).lstrip("-")
            merged = ra.rstrip("-") + "-" + rb_clean
            used_left.add(i)
            used_right.add(best_j)
            out.append({
                "cx": 0.5 * (a["cx"] + b["cx"]),
                "cy": 0.5 * (a["cy"] + b["cy"]),
                "w_pt": a["w_pt"] + b["w_pt"],
                "h_pt": max(a["h_pt"], b["h_pt"]),
                "raw": f"{ra}+{rb}->{merged}",
                "lot": merged,
            })

    # 2) Expand multi-line OCR strings ('13-4\n13-3\n1-2') and unparsed '1-B-1' -> '1B-1'
    extra = []
    for idx, it in enumerate(ocr_items):
        if idx in used_left or idx in used_right:
            continue
        raw = (it.get("raw") or "").strip().upper()
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        if len(lines) > 1:
            for ln in lines:
                ln_c = re.sub(r"[^0-9A-Z-]", "", ln.replace("—", "-").replace("–", "-"))
                if re.fullmatch(r"\d{1,3}[A-Z]?(?:-[0-9A-Z]{1,3}){0,4}", ln_c):
                    if ln_c != it.get("lot"):
                        extra.append({**it, "lot": ln_c, "raw": raw})
        elif not it.get("lot"):
            s = re.sub(r"[^0-9A-Z-]", "", raw.replace("—", "-").replace("–", "-"))
            if re.fullmatch(r"\d{1,3}(?:-[0-9A-Z]{1,3}){1,4}", s) and re.search(r"\d", s):
                extra.append({**it, "lot": s, "raw": raw})
    out.extend(extra)
    return out


def _match_sheet_faces(sheet: str, faces: list[dict], ocr_items: list[dict], by_ck, by_lk, claimed_global: set[str]):
    """Place OCR labels first so valid tax lots are never dropped by road/water heuristics."""
    if not faces:
        return [], {}
    ocr_items = _expand_and_merge_ocr(ocr_items)
    sh_polys_all = [f["poly_sh"] for f in faces]
    tr_all = STRtree(sh_polys_all)
    has_valid_tok = [False] * len(faces)
    for lb in ocr_items:
        lot = lb.get("lot")
        if not lot:
            continue
        if not _resolve_key(sheet, lot, by_ck, by_lk, allow_digit_sub=False):
            continue
        pt = Point(lb["cx"], lb["cy"])
        cont = [h for h in tr_all.query(pt) if sh_polys_all[h].contains(pt)]
        if cont:
            h_best = min(cont, key=lambda idx: sh_polys_all[idx].area)
            has_valid_tok[h_best] = True

    keep = []
    sh_polys = []
    for idx_f, f in enumerate(faces):
        # Never discard a face that contains a valid OCR tax lot label for this sheet!
        if not has_valid_tok[idx_f]:
            if f["f_water"] >= 0.65 and f["f_parcel"] < 0.25 and f["f_town"] < 0.20:
                continue
            perim = max(f["geom_utm"].boundary.length, 1e-9)
            thinness = 4.0 * math.pi * f["geom_utm"].area / (perim ** 2)
            if f["f_road"] >= 0.58 and f["f_parcel"] < 0.28:
                continue
            if f["f_road"] >= 0.72 and thinness < 0.06:
                continue
        keep.append(f)
        sh_polys.append(f["poly_sh"])

    if not keep:
        return [], {}

    tree = STRtree(sh_polys)
    unplaced = []
    for lb in ocr_items:
        lot = lb.get("lot")
        if not lot:
            continue
        pt = Point(lb["cx"], lb["cy"])
        containers = [h for h in tree.query(pt) if sh_polys[h].contains(pt)]
        tok = {"lot_raw": lot, "raw": lb.get("raw"), "x": lb["cx"], "y": lb["cy"]}
        if containers:
            h_best = min(containers, key=lambda idx: sh_polys[idx].area)
            keep[h_best]["ocr_tokens"].append(tok)
        else:
            unplaced.append(tok)

    # Pass 1: exact & loose contained OCR matches
    cands = []
    for fi, f in enumerate(keep):
        for tok in f["ocr_tokens"]:
            res = _resolve_key(sheet, tok["lot_raw"], by_ck, by_lk, allow_digit_sub=False)
            if not res:
                continue
            ck, mt, pri = res
            a_pen = _area_score(f["calc_ac"], pri["taxacres"])
            mt_pen = 0.0 if mt == "exact" else 0.15
            # Gentler penalty when face is smaller than taxacres (road-split or multi-part lot!)
            split_pen = 0.50 * a_pen if (pri["taxacres"] and f["calc_ac"] < pri["taxacres"]) else a_pen
            cands.append((mt_pen + split_pen, fi, ck, mt, pri, tok["raw"], a_pen))

    cands.sort(key=lambda c: c[0])
    assigned: dict[int, dict] = {}
    claimed_sh: set[str] = set()

    for score, fi, ck, mt, pri, raw_lbl, a_pen in cands:
        if fi in assigned or ck in claimed_sh or ck in claimed_global:
            continue
        if a_pen <= 2.2 or mt == "exact":
            assigned[fi] = {"ck": ck, "match_type": mt, "pri": pri, "raw": f"M{sheet}:{raw_lbl}", "sheet": sheet}
            claimed_sh.add(ck)

    # Pass 1b: multi-face same ck carrying identical OCR label (road/stream split!)
    for score, fi, ck, mt, pri, raw_lbl, a_pen in cands:
        if fi in assigned:
            continue
        if ck in claimed_sh and pri["taxacres"] and pri["taxacres"] > 0:
            cur_ac = sum(keep[k]["calc_ac"] for k, v in assigned.items() if v["ck"] == ck)
            new_ac = cur_ac + keep[fi]["calc_ac"]
            if _area_score(new_ac, pri["taxacres"]) < _area_score(cur_ac, pri["taxacres"]) + 0.15:
                assigned[fi] = {"ck": ck, "match_type": mt, "pri": pri, "raw": f"M{sheet}:{raw_lbl}", "sheet": sheet}

    # Pass 2: single-digit OCR confusion fallback on UNASSIGNED faces against UNCLAIMED keys!
    sub_cands = []
    for fi, f in enumerate(keep):
        if fi in assigned:
            continue
        for tok in f["ocr_tokens"]:
            hits = _resolve_key(sheet, tok["lot_raw"], by_ck, by_lk, allow_digit_sub=True)
            if not isinstance(hits, list):
                continue
            for ck, mt, pri in hits:
                if ck in claimed_sh or ck in claimed_global:
                    continue
                a_pen = _area_score(f["calc_ac"], pri["taxacres"])
                if a_pen <= 0.65:  # within ~1.9x area (strict guard against false substitution!)
                    sub_cands.append((a_pen, fi, ck, "loose", pri, f"{tok['raw']}->{ck.split('-',1)[1]}", sheet))
    sub_cands.sort(key=lambda c: c[0])
    for a_pen, fi, ck, mt, pri, raw_lbl, sh in sub_cands:
        if fi in assigned or ck in claimed_sh or ck in claimed_global:
            continue
        assigned[fi] = {"ck": ck, "match_type": mt, "pri": pri, "raw": f"M{sheet}:{raw_lbl}", "sheet": sheet}
        claimed_sh.add(ck)

    # Pass 3: nearby unplaced OCR labels (for narrow village/shoreline lots whose label nudged onto a line)
    near_tol = 18.0 if int(sheet) <= 10 else 35.0
    near_cands = []
    for tok in unplaced:
        res = _resolve_key(sheet, tok["lot_raw"], by_ck, by_lk, allow_digit_sub=False)
        if not res:
            continue
        ck, mt, pri = res
        if ck in claimed_sh or ck in claimed_global:
            continue
        pt = Point(tok["x"], tok["y"])
        for fi in tree.query(pt.buffer(near_tol)):
            if fi in assigned:
                continue
            d = sh_polys[fi].distance(pt)
            if d > near_tol:
                continue
            a_pen = _area_score(keep[fi]["calc_ac"], pri["taxacres"])
            if a_pen <= 1.2:
                near_cands.append((d * 0.08 + a_pen, fi, ck, mt, pri, f"{tok['raw']} (near)"))
    near_cands.sort(key=lambda c: c[0])
    for _, fi, ck, mt, pri, raw_lbl in near_cands:
        if fi in assigned or ck in claimed_sh or ck in claimed_global:
            continue
        assigned[fi] = {"ck": ck, "match_type": mt, "pri": pri, "raw": f"M{sheet}:{raw_lbl}", "sheet": sheet}
        claimed_sh.add(ck)

    # Pass 4: road-split unlabeled complement touching an assigned undersized lot
    utm_list = [f["geom_utm"] for f in keep]
    utree = STRtree(utm_list)
    for ck in list(claimed_sh):
        pri = next((r for r in by_ck[ck] if not r["is_unit_only"]), by_ck[ck][0])
        tac = pri["taxacres"]
        if not tac or tac < 1.0:
            continue
        cur_ac = sum(keep[k]["calc_ac"] for k, v in assigned.items() if v["ck"] == ck)
        if cur_ac >= 0.72 * tac:
            continue
        ck_fis = [k for k, v in assigned.items() if v["ck"] == ck]
        best_fi = None
        best_err = _area_score(cur_ac, tac)
        for k in ck_fis:
            for fi in utree.query(utm_list[k].buffer(22.0)):
                if fi in assigned or keep[fi]["f_road"] >= 0.65:
                    continue
                cand_ac = cur_ac + keep[fi]["calc_ac"]
                err = _area_score(cand_ac, tac)
                if err < 0.22 and err < best_err - 0.35:
                    best_err = err
                    best_fi = fi
        if best_fi is not None:
            assigned[best_fi] = {"ck": ck, "match_type": "inferred", "pri": pri, "raw": f"split_of_{ck}", "sheet": sheet}

    return keep, assigned


def _enforce_zero_overlaps(items: list[dict]) -> list[dict]:
    """Subtract any pairwise overlap > 0.05 m^2 from lower-priority geometry."""
    prio = {"exact": 0, "loose": 1, "inferred": 2, "unmatched": 3}
    # Inset maps 11-15 have 5x higher drafting precision and always win overlaps against parent maps!
    items.sort(key=lambda d: (
        prio.get(d["tax_roll_match"], 9),
        0 if (d["map"].isdigit() and int(d["map"]) >= 11) else 1,
        -d["geom_utm"].area,
    ))
    geoms = [d["geom_utm"] for d in items]
    tree = STRtree(geoms)
    n_fix = 0
    for i in range(len(items)):
        gi = geoms[i]
        if gi is None or gi.is_empty:
            continue
        for j in tree.query(gi):
            if j <= i:
                continue
            gj = geoms[j]
            if gj is None or gj.is_empty:
                continue
            inter = gi.intersection(gj)
            if not inter.is_empty and inter.area > 0.05:
                diff = gj.difference(gi)
                diff = make_valid(diff) if not diff.is_valid else diff
                mp = G.to_multipolygon(diff)
                geoms[j] = mp
                items[j]["geom_utm"] = mp
                n_fix += 1
    out = [d for d in items if d["geom_utm"] is not None and not d["geom_utm"].is_empty and d["geom_utm"].area >= 1.0]
    print(f"Overlap guard: resolved {n_fix} pairwise overlaps -> {len(out)} features")
    return out


def _fill_sliver_holes(items: list[dict], max_hole_m2: float = 25.0) -> list[dict]:
    """Assign any interior sliver hole <= max_hole_m2 to the adjacent parcel sharing the longest edge."""
    geoms = [d["geom_utm"] for d in items]
    u = unary_union([make_valid(g) if not g.is_valid else g for g in geoms])
    polys = [u] if u.geom_type == "Polygon" else list(u.geoms)
    holes = []
    for p in polys:
        for ring in p.interiors:
            hp = Polygon(ring)
            if 0.0 < hp.area <= max_hole_m2:
                holes.append(hp)
    if not holes:
        print(f"Interior-hole sliver guard (<= {max_hole_m2} m2): 0 slivers found")
        return items
    tree = STRtree(geoms)
    filled = 0
    for hp in holes:
        hb = hp.buffer(0.25)
        best_j = None
        best_len = 0.0
        for j in tree.query(hb):
            gj = geoms[j]
            if gj is None or gj.is_empty:
                continue
            shared = gj.boundary.intersection(hp.boundary.buffer(0.35))
            slen = shared.length if not shared.is_empty else 0.0
            if slen > best_len:
                best_len = slen
                best_j = j
        if best_j is not None:
            merged = unary_union([geoms[best_j], hp])
            merged = make_valid(merged) if not merged.is_valid else merged
            mp = G.to_multipolygon(merged)
            if mp is not None:
                geoms[best_j] = mp
                items[best_j]["geom_utm"] = mp
                filled += 1
    print(f"Interior-hole sliver guard (<= {max_hole_m2} m2): filled {filled}/{len(holes)} sliver holes")
    return items


def main() -> None:
    C.ensure_dirs()
    cad_idx = json.load(open(C.CAD_INDEX_JSON))
    cad_sheets = json.load(open(C.CAD_SHEETS_JSON))
    g_idx = json.load(open(C.GEOREF_INDEX_JSON))
    g_sheets = json.load(open(C.GEOREF_SHEETS_JSON))
    ocr = json.load(open(C.OCR_LABELS_JSON))
    tax_roll = json.load(open(C.TAX_ROLL_JSON))
    cousub_utm = G.load_cousub_utm()
    by_ck, by_lk, by_map = _load_tax_lookups(tax_roll)

    idx_town_closed = _build_closed_index_town_lines(cad_idx)
    print(f"Closed INDEX town segments: {len(idx_town_closed)}")

    # Process inset sheets 11..15 FIRST so they claim their village/shoreline lots cleanly,
    # then process main sheets 1..10!
    order = [str(i) for i in range(11, 16)] + [str(i) for i in range(1, 11)]
    claimed_global: set[str] = set()
    by_key_geoms: dict[str, list[dict]] = defaultdict(list)
    unmatched_raw: list[dict] = []

    for s in order:
        raw_faces = _polygonize_sheet(s, cad_sheets[s], g_sheets[s], idx_town_closed, g_idx)
        keep, assigned = _match_sheet_faces(s, raw_faces, ocr[s], by_ck, by_lk, claimed_global)
        n_tax = len({r["canonical_key"] for r in by_map.get(s, [])})
        sh_keys = set()
        for fi, f in enumerate(keep):
            if fi in assigned:
                info = assigned[fi]
                ck = info["ck"]
                sh_keys.add(ck)
                claimed_global.add(ck)
                by_key_geoms[ck].append({**info, "geom_utm": f["geom_utm"]})
            else:
                unmatched_raw.append(f)
        print(f"SHEET-{s:>2s}: raw={len(raw_faces):3d} keep={len(keep):3d} matched_lots={len(sh_keys):3d}/{n_tax:3d}")

    # Assemble dissolved matched parcel items
    items = []
    for ck, grp in sorted(by_key_geoms.items()):
        pri = grp[0]["pri"]
        mts = {g["match_type"] for g in grp}
        mt = "exact" if "exact" in mts else ("loose" if "loose" in mts else "inferred")
        u_geom = unary_union([g["geom_utm"] for g in grp])
        u_geom = u_geom.intersection(cousub_utm)
        u_geom = make_valid(u_geom) if not u_geom.is_valid else u_geom
        mp_utm = G.to_multipolygon(u_geom)
        if mp_utm is None or mp_utm.area < 5.0:
            continue
        all_recs = by_ck[ck]
        sec_recs = [
            {
                "account": r["account"],
                "map_lot_raw": r["map_lot_raw"],
                "owner": r["owner"],
                "total_value": r["total_value"],
                "tax_amount": r["tax_amount"],
                "unit": r["unit"],
            }
            for r in all_recs
            if r["account"] != pri["account"]
        ]
        sheets = sorted({g["sheet"] for g in grp}, key=lambda x: int(x))
        raw_lbls = sorted({g["raw"] for g in grp if g["raw"]})
        items.append({
            "parcelid": f"{pri['map']}-{pri['lot']}",
            "map": str(pri["map"]),
            "lot": pri["lot"],
            "taxacres": pri["taxacres"],
            "tax_roll_match": mt,
            "tax_account": pri["account"],
            "map_lot_raw": pri["map_lot_raw"],
            "owner": pri["owner"],
            "mailing_addr": pri["mailing_addr"],
            "situs_addr": pri["situs_addr"],
            "land_value": pri["land_value"],
            "building_value": pri["building_value"],
            "exempt_value": pri["exempt_value"],
            "total_value": pri["total_value"],
            "tax_amount": pri["tax_amount"],
            "exemptions": pri["exemptions"],
            "deed_ref": pri["deed_ref"],
            "secondary_accounts": sec_recs or None,
            "source_sheets": sheets,
            "label_raw": " | ".join(raw_lbls) if raw_lbls else None,
            "note": "dissolved_split" if len(grp) > 1 else None,
            "source_page": int(pri["map"]),
            "source_url": C.sheet_pdf_url(pri["map"]),
            "tax_roll_url": C.COMMITMENT_URL,
            "geom_utm": mp_utm,
        })

    # Keep unmatched faces ONLY where NOT already covered (> 40%) by a matched parcel!
    matched_union = unary_union([it["geom_utm"] for it in items])
    m_tree = STRtree([it["geom_utm"] for it in items])
    kept_unmatched = 0
    for f in unmatched_raw:
        u_geom = f["geom_utm"].intersection(cousub_utm)
        if u_geom.is_empty:
            continue
        u_geom = make_valid(u_geom) if not u_geom.is_valid else u_geom
        mp_utm = G.to_multipolygon(u_geom)
        if mp_utm is None or mp_utm.area * G.ACRES_PER_M2 < 0.08:
            continue
        if f["f_water"] >= 0.55 and f["f_parcel"] < 0.25:
            continue
        if f["f_road"] >= 0.55 and mp_utm.area * G.ACRES_PER_M2 < 0.6:
            continue
        # Skip duplicate neighbor-sheet bleed faces (M3/M2 blank reference areas drawn on Sheet 1!)
        # If >= 25% overlaps an already-matched parcel OR has NO OCR tokens and > 80 ac -> skip!
        ov_area = 0.0
        for h in m_tree.query(mp_utm):
            ov = mp_utm.intersection(items[h]["geom_utm"])
            if not ov.is_empty:
                ov_area += ov.area
        if ov_area / mp_utm.area >= 0.25:
            continue
        toks = f["ocr_tokens"]
        if not toks and mp_utm.area * G.ACRES_PER_M2 > 120.0:
            continue
        sh = f["sheet"]
        raw_lbl = " | ".join(f"M{sh}:{t['raw']}" for t in toks[:4]) if toks else None
        lot_guess = _norm_ocr_lot(toks[0]["lot_raw"]) if toks else None
        kept_unmatched += 1
        items.append({
            "parcelid": f"U-{sh}-{f['fid']}",
            "map": sh,
            "lot": lot_guess,
            "taxacres": None,
            "tax_roll_match": "unmatched",
            "tax_account": None,
            "map_lot_raw": None,
            "owner": None,
            "mailing_addr": None,
            "situs_addr": None,
            "land_value": None,
            "building_value": None,
            "exempt_value": None,
            "total_value": None,
            "tax_amount": None,
            "exemptions": None,
            "deed_ref": None,
            "secondary_accounts": None,
            "source_sheets": [sh],
            "label_raw": raw_lbl,
            "note": f"f_p={f['f_parcel']:.2f},f_r={f['f_road']:.2f},f_w={f['f_water']:.2f}",
            "source_page": int(sh),
            "source_url": C.sheet_pdf_url(sh),
            "tax_roll_url": C.COMMITMENT_URL,
            "geom_utm": mp_utm,
        })
    print(f"Matched dissolved parcels: {len(items) - kept_unmatched}, kept unmatched faces: {kept_unmatched}")

    # Enforce zero overlaps + interior-hole sliver guard in UTM, then round-trip check
    # after WGS84 serialization precision (1e-7 deg) so final GeoJSONL passes with 0 & 0!
    items = _enforce_zero_overlaps(items)
    items = _fill_sliver_holes(items, max_hole_m2=25.0)
    items = _enforce_zero_overlaps(items)

    # Convert to WGS84, re-check overlaps/holes in UTM after 1e-7 deg snapping, and write GeoJSONL
    for _pass in range(2):
        cleaned = []
        for d in items:
            g_geo = G.clean_wgs84(G.to_geo(d["geom_utm"]))
            g_mp = G.to_multipolygon(g_geo)
            if g_mp is None:
                continue
            d = dict(d)
            d["geom_geo"] = g_mp
            d["geom_utm"] = G.to_utm(g_mp)
            cleaned.append(d)
        items = _enforce_zero_overlaps(cleaned)
        items = _fill_sliver_holes(items, max_hole_m2=25.0)
        items = _enforce_zero_overlaps(items)

    # Final overlap pass directly in EPSG:4326 so validate.py sees strictly 0 overlaps > 1 m^2
    # after 1e-7 deg coordinate precision!
    final_items = sorted(
        items,
        key=lambda d: (
            0 if d["tax_roll_match"] == "exact" else (1 if d["tax_roll_match"] == "loose" else (2 if d["tax_roll_match"] == "inferred" else 3)),
            0 if (d["map"].isdigit() and int(d["map"]) >= 11) else 1,
            -d["geom_utm"].area,
        ),
    )
    pairs_fg = []
    for d in final_items:
        g = G.to_multipolygon(G.clean_wgs84(G.to_geo(d["geom_utm"])))
        if g is not None and not g.is_empty:
            pairs_fg.append((d, g))
    final_items = [p[0] for p in pairs_fg]
    geo_geoms = [p[1] for p in pairs_fg]
    gtree = STRtree(geo_geoms)
    n_geo_fix = 0
    for i in range(len(geo_geoms)):
        gi = geo_geoms[i]
        if gi is None or gi.is_empty:
            continue
        for j in gtree.query(gi):
            if j <= i:
                continue
            gj = geo_geoms[j]
            if gj is None or gj.is_empty:
                continue
            inter = gi.intersection(gj)
            if not inter.is_empty and G.geodesic_area_m2(inter) > 0.2:
                diff = gj.difference(gi)
                geo_geoms[j] = G.to_multipolygon(G.clean_wgs84(diff))
                n_geo_fix += 1
    if n_geo_fix:
        print(f"Final WGS84 overlap guard: resolved {n_geo_fix} rounding overlaps")

    features = []
    for d, g_mp in sorted(
        zip(final_items, geo_geoms),
        key=lambda x: (0 if x[0]["tax_account"] else 1, int(x[0]["map"]) if x[0]["map"].isdigit() else 99, x[0]["parcelid"]),
    ):
        if g_mp is None or g_mp.is_empty:
            continue
        calc_ac = G.geodesic_area_acres(g_mp)
        tax_ac = d["taxacres"]
        area_ratio = round(calc_ac / tax_ac, 4) if (tax_ac and tax_ac > 0) else None
        props = {k: v for k, v in d.items() if k not in ("geom_utm", "geom_geo")}
        props["calcacres"] = round(calc_ac, 3)
        props["area_ratio"] = area_ratio
        props["label_verified"] = bool(
            props["tax_roll_match"] == "exact" and area_ratio is not None and 0.65 <= area_ratio <= 1.50
        )
        features.append({"type": "Feature", "properties": props, "geometry": mapping(g_mp)})

    G.write_geojsonl(features, C.LABELED_GEOJSONL)
    G.write_geojsonl(features, C.PARCELS_GEOJSONL)
    n_lk = sum(1 for f in features if f["properties"]["tax_account"] is not None)
    tot_ac = sum(f["properties"]["calcacres"] for f in features)
    print(f"Wrote {len(features)} features ({n_lk} tax-linked, {tot_ac:,.1f} ac) -> {C.PARCELS_GEOJSONL}")


if __name__ == "__main__":
    main()
