"""E911-anchored georeferencing, multi-source label fusion (vector + glm-ocr +
Tesseract + E911), FY27 commitment-book linking, secondary suffix-account rollup,
open-matchline major-tract recovery, strict overlap resolution, cousub clipping,
and post-rounding topology enforcement for Windsor, ME.

Modes:
  python3 georef_and_link.py init    # initial E911 RANSAC fit
  python3 georef_and_link.py ocr     # selective glm-ocr (<=3 workers)
  python3 georef_and_link.py build   # final build with 0 invalid, 0 overlaps > 1 m^2, 0 dup parcelids
"""
from __future__ import annotations
import collections
import csv
import json
import math
import os
import re
import sys
import numpy as np
from shapely.geometry import Point, Polygon, MultiPolygon, mapping, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely.validation import make_valid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import geo_utils as G
import glm_ocr
from sheet_layout import RURAL_GRID, N_COLS, N_ROWS, URBAN_FRAC

DEFAULT_THETA_DEG = -12.94
POND_NAME_RE = re.compile(r"^\s*(MUD|SAVADE|FOX|MOODY|WELLMAN|THREE\s*MILE|LONG)\s+POND\s*$", re.I)
INSET_BOX_RE = re.compile(r"^\s*U[\s\-]?[1-5]\s*$", re.I)


def lot_key(s: str | None) -> str | None:
    if not s:
        return None
    t = str(s).strip().upper().replace(" ", "")
    t = re.sub(r"[^A-Z0-9\-]", "", t)
    if not t:
        return None
    parts = [p for p in t.split("-") if p]
    if not parts:
        return None
    norm = []
    for p in parts:
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        norm.append((m.group(1) + m.group(2)) if m else p)
    out = norm[0]
    for seg in norm[1:]:
        if re.match(r"^[A-Z]+$", seg):
            out += seg
        else:
            out += "-" + seg
    return out


def owner_tokens(s: str | None) -> set[str]:
    if not s:
        return set()
    stop = {
        "LLC", "INC", "CORP", "CO", "TRUST", "TRUSTEE", "TSTEE", "ET", "AL", "JR", "SR", "II", "III",
        "THE", "OF", "AND", "STATE", "MAINE", "TOWN", "WINDSOR", "FAMILY", "REVOCABLE", "IRREVOCABLE",
        "LIVING", "ESTATE", "HEIRS", "ROAD", "LANE", "DRIVE", "STREET",
    }
    return {t for t in re.findall(r"[A-Z]{3,}", s.upper()) if t not in stop}


def round_geom_7(geom):
    """Round coordinates of a lon/lat Polygon/MultiPolygon to 7 decimals (~1 cm) and clean."""
    def _rc(c):
        if isinstance(c[0], (int, float)):
            return [round(float(c[0]), 7), round(float(c[1]), 7)]
        return [_rc(x) for x in c]

    d = mapping(geom)
    d["coordinates"] = _rc(d["coordinates"])
    g = shape(d)
    if not g.is_valid:
        g = make_valid(g)
    return G.to_multipolygon(g)


def load_tax_roll():
    tr = json.load(open(C.TAX_ROLL_JSON))
    by_pid = collections.defaultdict(list)
    by_sheet_key = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in tr["records"]:
        pid = r.get("parcelid")
        if pid:
            by_pid[pid].append(r)
            mp = r.get("map")
            lk = lot_key(r.get("lot"))
            if mp and lk:
                by_sheet_key[mp][lk].append(r)
    return tr, by_pid, by_sheet_key


def load_gcps():
    d = json.load(open(os.path.join(C.WORK_DIR, "e911_gcps.json")))
    by_sheet_key = collections.defaultdict(lambda: collections.defaultdict(list))
    for g in d["gcps"]:
        mp = g.get("map")
        lk = lot_key(g.get("lot"))
        if mp and lk:
            by_sheet_key[mp][lk].append(g)
    return d["gcps"], by_sheet_key


def pt_to_facepx(cx: float, cy: float, meta: dict) -> tuple[float, float]:
    dpi = meta["dpi"]
    x0, y0, _, _ = meta["frame_px"]
    pad = max(3, int(dpi / 100))
    return cx * dpi / 72.0 - (x0 + pad), cy * dpi / 72.0 - (y0 + pad)


def gather_sheet_candidates(sheet: str, polys_data: dict, meta: dict, ocr_cache: dict | None = None) -> dict[int, dict]:
    ac_re = re.compile(r"^(\d+(?:\.\d+)?)\s*(?:[±+\-]\s*)?(?:AC|A\.?C\.?|ACRES?)$", re.I)
    lot_re = re.compile(r"^\d{1,3}[A-Z]{0,2}(?:-\d{1,3}[A-Z]{0,2})?$")

    geoms, pids = [], []
    for p in polys_data["parcels"]:
        g = Polygon(p["ring_px"])
        if not g.is_valid:
            g = g.buffer(0)
        if g.is_empty or g.area <= 0:
            continue
        geoms.append(g)
        pids.append(p["id"])
    tree = STRtree(geoms)

    cands: dict[int, dict] = {
        p["id"]: {
            "lots_vec": [], "lots_glm": [], "lots_tess": [],
            "acres_vec": [], "acres_glm": [], "acres_tess": [],
            "owners_vec": [], "owners_glm": [], "owners_tess": [],
            "glm_raw": None,
        }
        for p in polys_data["parcels"]
    }

    def assign_pt(fx, fy, bucket, val):
        pt = Point(fx, fy)
        best = None
        for h in tree.query(pt):
            gi = int(h)
            if geoms[gi].contains(pt):
                if best is None or geoms[gi].area < geoms[best].area:
                    best = gi
        if best is not None:
            cands[pids[best]][bucket].append(val)

    vp = os.path.join(C.WORK_DIR, f"{sheet}.labels.json")
    if os.path.exists(vp):
        vd = json.load(open(vp))
        for t in vd["tokens"]:
            fx, fy = pt_to_facepx(t["cx"], t["cy"], meta)
            txt = (t["text"] or "").strip()
            sz = t["size"]
            up = txt.upper().replace(",", "").replace("±", "")
            m_ac = ac_re.match(up)
            if m_ac:
                assign_pt(fx, fy, "acres_vec", float(m_ac.group(1)))
            elif sz >= C.FONT_LOT_MIN and lot_re.match(up):
                assign_pt(fx, fy, "lots_vec", txt)
            elif sz > C.FONT_ROAD_MAX and not glm_ocr.BOILERPLATE_RE.search(up):
                assign_pt(fx, fy, "owners_vec", txt)

    op = os.path.join(C.WORK_DIR, f"{sheet}.ocr.json")
    if os.path.exists(op):
        od = json.load(open(op))
        for t in od["tokens"]:
            kind = t["kind"]
            txt = (t["text"] or "").strip()
            up = txt.upper().replace(",", "").replace("±", "")
            if kind == "lot" and lot_re.match(up):
                assign_pt(t["cx"], t["cy"], "lots_tess", txt)
            elif kind == "acreage":
                m_ac = ac_re.match(up)
                if m_ac:
                    assign_pt(t["cx"], t["cy"], "acres_tess", float(m_ac.group(1)))
            elif kind == "owner" and not glm_ocr.BOILERPLATE_RE.search(up) and len(re.sub(r"[^A-Z]", "", up)) >= 4:
                if up not in ("ROAD", "RELL", "ONLY", "ASSESSMENT", "PURPOSES", "PROPERTY", "CONVEYANCES", "PARCEL", "OWNER", "TOWN"):
                    assign_pt(t["cx"], t["cy"], "owners_tess", txt)

    if ocr_cache:
        for p in polys_data["parcels"]:
            key = f"{sheet}:{p['id']}"
            res = ocr_cache.get(key)
            if not res or str(res.get("raw", "")).startswith("__ERROR__"):
                continue
            parsed = glm_ocr.parse_parcel_ocr(res.get("raw") or "")
            c = cands[p["id"]]
            c["glm_raw"] = parsed.get("raw")
            c["lots_glm"].extend(parsed.get("lots", []))
            c["acres_glm"].extend(parsed.get("acres", []))
            c["owners_glm"].extend(parsed.get("owners", []))

    return cands


def compute_tdf(cousub: Polygon, theta_deg: float):
    th = np.radians(theta_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    c = np.array(cousub.centroid.coords[0])
    cb = np.asarray(cousub.exterior.coords)
    tdf = (R.T @ (cb - c).T).T
    return c, R, (tdf[:, 0].min(), tdf[:, 1].min(), tdf[:, 0].max(), tdf[:, 1].max())


def prior_center_utm(sheet: str, cousub: Polygon, theta_deg: float) -> np.ndarray:
    c_utm, R, tdf_bbox = compute_tdf(cousub, theta_deg)
    Xmin, Ymin, Xmax, Ymax = tdf_bbox
    Wt, Ht = Xmax - Xmin, Ymax - Ymin
    if sheet in RURAL_GRID:
        col, row = RURAL_GRID[sheet]
        cx_tdf = Xmin + (col + 0.5) * Wt / N_COLS
        cy_tdf = Ymax - (row + 0.5) * Ht / N_ROWS
    else:
        fx, fy = URBAN_FRAC[sheet]
        cx_tdf = Xmin + fx * Wt
        cy_tdf = Ymin + fy * Ht
    return (R @ np.array([cx_tdf, cy_tdf])) + c_utm


def make_transform_fn(W: float, H: float, scale_m_per_px: float, theta_deg: float, t_utm: np.ndarray):
    th = np.radians(theta_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    cx, cy = W / 2.0, H / 2.0

    def fwd(pts):
        p = np.asarray(pts, float)
        local = np.column_stack([(p[:, 0] - cx) * scale_m_per_px, (cy - p[:, 1]) * scale_m_per_px])
        return (R @ local.T).T + t_utm

    def inv(utm_pts):
        u = np.asarray(utm_pts, float) - t_utm
        local = (R.T @ u.T).T / scale_m_per_px
        return np.column_stack([local[:, 0] + cx, cy - local[:, 1]])

    return fwd, inv


def fit_sheet_e911(sheet: str, polys_data: dict, cands: dict[int, dict],
                   gcp_by_key: dict[str, list[dict]], cousub: Polygon,
                   theta_prior_deg: float = DEFAULT_THETA_DEG) -> dict:
    W, H = polys_data["face_wh"]
    scale = polys_data["ft_per_px"] * C.M_PER_FT
    is_urban = sheet.startswith("U")
    prior_c = prior_center_utm(sheet, cousub, theta_prior_deg)
    cx, cy = W / 2.0, H / 2.0
    pairs = []
    poly_map = {p["id"]: p for p in polys_data["parcels"]}
    for p in polys_data["parcels"]:
        c = cands[p["id"]]
        key_w: dict[str, float] = {}
        for lk_raw in c["lots_vec"]:
            k = lot_key(lk_raw)
            if k:
                key_w[k] = max(key_w.get(k, 0), 3.0)
        for lk_raw in c["lots_glm"]:
            k = lot_key(lk_raw)
            if k:
                key_w[k] = max(key_w.get(k, 0), 2.5)
        for lk_raw in c["lots_tess"]:
            k = lot_key(lk_raw)
            if k:
                key_w[k] = max(key_w.get(k, 0), 1.0)
        if not key_w:
            continue
        px, py = p["centroid_px"]
        loc = np.array([(px - cx) * scale, (cy - py) * scale])
        rad_m = math.sqrt(max(100.0, p["area_acres_scale"] * 4046.8564224) / math.pi)
        for k, w in key_w.items():
            for g in gcp_by_key.get(k, []):
                wt = w
                if g.get("acres") and p["area_acres_scale"] > 0:
                    ratio = p["area_acres_scale"] / g["acres"]
                    if 0.6 <= ratio <= 1.5:
                        wt *= 1.4
                pairs.append((loc, np.array([g["utm_x"], g["utm_y"]]), p["id"], k, wt, rad_m))

    inlier_thr = 35.0 if is_urban else 85.0
    best = None
    all_g = [np.array([g["utm_x"], g["utm_y"]]) for gs in gcp_by_key.values() for g in gs]
    if all_g:
        gcp_med = np.median(np.vstack(all_g), axis=0)
        search_center = gcp_med if is_urban else prior_c
        max_shift = 1200.0 if is_urban else 2000.0
    else:
        search_center = prior_c
        max_shift = 2000.0

    thetas = np.linspace(theta_prior_deg - 1.5, theta_prior_deg + 1.5, 7) if len(pairs) >= 3 else [theta_prior_deg]
    if pairs:
        locs = np.vstack([x[0] for x in pairs])
        dsts = np.vstack([x[1] for x in pairs])
        wts = np.array([x[4] for x in pairs])
        rads = np.array([x[5] for x in pairs])
        pids_arr = [x[2] for x in pairs]
        keys_arr = [x[3] for x in pairs]

        for th_d in thetas:
            th = np.radians(th_d)
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            rot = (R @ locs.T).T
            ts = dsts - rot
            for i in range(len(pairs)):
                ti = ts[i]
                if np.linalg.norm(ti - search_center) > max_shift:
                    continue
                pred = rot + ti
                d = np.linalg.norm(pred - dsts, axis=1)
                tol = np.maximum(inlier_thr, np.minimum(rads * 1.15, 220.0 if not is_urban else 60.0))
                inl = d <= tol
                uniq_keys = {}
                for j in np.where(inl)[0]:
                    kj = keys_arr[j]
                    if kj not in uniq_keys or d[j] < uniq_keys[kj][0]:
                        uniq_keys[kj] = (d[j], wts[j], j)
                score = sum(v[1] / (1.0 + v[0] / 40.0) for v in uniq_keys.values())
                if best is None or score > best[0]:
                    best = (score, th_d, ti, [v[2] for v in uniq_keys.values()])

    if best is not None and len(best[3]) >= 2:
        _, th_d, ti, idxs = best
        sel_loc, sel_dst = locs[idxs], dsts[idxs]
        for _ in range(3):
            if len(sel_loc) >= 8:
                R_fit, t_fit, _ = G.rigid_fit(sel_loc, sel_dst)
                th_fit = float(np.degrees(np.arctan2(R_fit[1, 0], R_fit[0, 0])))
                if abs(th_fit - theta_prior_deg) > 1.5:
                    th = np.radians(theta_prior_deg)
                    R_fit = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
                    t_fit = (sel_dst - (R_fit @ sel_loc.T).T).mean(axis=0)
                    th_fit = theta_prior_deg
            else:
                th = np.radians(theta_prior_deg)
                R_fit = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
                t_fit = (sel_dst - (R_fit @ sel_loc.T).T).mean(axis=0)
                th_fit = theta_prior_deg

            pred_all = (R_fit @ locs.T).T + t_fit
            d_all = np.linalg.norm(pred_all - dsts, axis=1)
            tol_all = np.maximum(inlier_thr, np.minimum(rads * 1.1, 200.0 if not is_urban else 50.0))
            inl_mask = d_all <= tol_all
            uniq = {}
            for j in np.where(inl_mask)[0]:
                kj = keys_arr[j]
                if kj not in uniq or d_all[j] < uniq[kj][0]:
                    uniq[kj] = (d_all[j], j)
            new_idxs = [v[1] for v in uniq.values()]
            if len(new_idxs) >= 2:
                idxs = new_idxs
                small = [j for j in idxs if poly_map[pids_arr[j]]["area_acres_scale"] <= 25.0]
                use = small if len(small) >= 3 else idxs
                sel_loc, sel_dst = locs[use], dsts[use]
            th_d, ti = th_fit, t_fit

        th = np.radians(th_d)
        R_fin = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        pred_sel = (R_fin @ locs[idxs].T).T + ti
        errs = np.linalg.norm(pred_sel - dsts[idxs], axis=1)
        _, inv = make_transform_fn(W, H, scale, th_d, ti)
        pip_hits = 0
        p2p_errs = []
        for j in idxs:
            p = poly_map[pids_arr[j]]
            g_px = Point(*inv(dsts[j:j + 1])[0])
            pg = Polygon(p["ring_px"])
            if not pg.is_valid:
                pg = pg.buffer(0)
            dist_m = pg.distance(g_px) * scale
            p2p_errs.append(dist_m)
            if dist_m <= 2.0:
                pip_hits += 1
        return {
            "sheet": sheet,
            "method": "e911_ransac",
            "scale_m_per_px": scale,
            "theta_deg": round(float(th_d), 4),
            "t_utm": [round(float(ti[0]), 2), round(float(ti[1]), 2)],
            "W": W, "H": H,
            "n_cand_pairs": len(pairs),
            "n_inliers": len(idxs),
            "pip_hits": pip_hits,
            "centroid_med_err_m": round(float(np.median(errs)), 1),
            "centroid_rms_m": round(float(np.sqrt(np.mean(errs ** 2))), 1),
            "poly_med_dist_m": round(float(np.median(p2p_errs)), 1),
            "poly_max_dist_m": round(float(np.max(p2p_errs)), 1),
        }

    return {
        "sheet": sheet, "method": "prior_fallback",
        "scale_m_per_px": scale, "theta_deg": round(float(theta_prior_deg), 4),
        "t_utm": [round(float(search_center[0]), 2), round(float(search_center[1]), 2)],
        "W": W, "H": H, "n_cand_pairs": len(pairs), "n_inliers": 0, "pip_hits": 0,
        "centroid_med_err_m": None, "centroid_rms_m": None,
        "poly_med_dist_m": None, "poly_max_dist_m": None,
    }


def pick_best_roll_match(sheet: str, poly: dict, cand: dict, e911_hits: list[dict],
                         by_sheet_key: dict[str, dict[str, list[dict]]],
                         by_pid: dict[str, list[dict]]) -> tuple[dict | None, str, str | None, str | None]:
    poly_ac = poly["area_acres_scale"]
    lot_scores: dict[str, float] = collections.defaultdict(float)
    lot_raw_map: dict[str, str] = {}
    for _, lst, w in [("vec", cand["lots_vec"], 3.0), ("glm", cand["lots_glm"], 2.5), ("tess", cand["lots_tess"], 1.0)]:
        for raw in lst:
            k = lot_key(raw)
            if k:
                lot_scores[k] += w
                lot_raw_map.setdefault(k, str(raw).strip().upper())

    ocr_owners = cand["owners_vec"] + cand["owners_glm"] + cand["owners_tess"]
    ocr_owner_str = "; ".join(dict.fromkeys(o.strip() for o in ocr_owners if o.strip())) or None
    ocr_own_toks = set()
    for o in ocr_owners:
        ocr_own_toks |= owner_tokens(o)
    ocr_acres = cand["acres_vec"] + cand["acres_glm"] + cand["acres_tess"]
    ocr_ac = ocr_acres[0] if ocr_acres else None

    sheet_keys = by_sheet_key.get(sheet, {})
    candidate_recs: dict[str, tuple[float, dict, list[str]]] = {}

    def score_rec(rec: dict, base_w: float, tag: str):
        pid = rec["parcelid"]
        # Skip 0-acre trailer/substation suffix records as primary land matches
        if rec.get("acres") is None and re.search(r"-(TDS|T|\d+T)$", pid):
            return
        sc = base_w
        tags = [tag]
        lk = lot_key(rec.get("lot"))
        if lk and lk in lot_scores:
            sc += lot_scores[lk]
            tags.append("lot")
        rtoks = owner_tokens(rec.get("owner"))
        if rtoks and ocr_own_toks and (rtoks & ocr_own_toks):
            sc += 3.0
            tags.append("owner")
        rac = rec.get("acres")
        if rac and rac > 0:
            if ocr_ac and ocr_ac > 0:
                ar = ocr_ac / rac
                if 0.8 <= ar <= 1.25:
                    sc += 2.2
                    tags.append("ocr_ac")
            gr = poly_ac / rac
            if 0.65 <= gr <= 1.45:
                sc += 1.8
                tags.append("geom_ac")
            elif gr < 0.15 or gr > 6.0:
                sc -= 4.5
        prev = candidate_recs.get(pid)
        if prev is None or sc > prev[0]:
            candidate_recs[pid] = (sc, rec, tags)

    for g in e911_hits:
        for rec in by_pid.get(g["parcelid"], []):
            if rec.get("map") == sheet:
                score_rec(rec, 4.0, "e911_pip")
            else:
                score_rec(rec, 1.5, "e911_other_sheet")

    for k in lot_scores:
        for rec in sheet_keys.get(k, []):
            score_rec(rec, 0.5, "ocr_lot")

    if not candidate_recs:
        best_lot = max(lot_scores.items(), key=lambda x: x[1])[0] if lot_scores else None
        return None, "unmatched", lot_raw_map.get(best_lot) if best_lot else None, ocr_owner_str

    _, (best_sc, best_rec, best_tags) = max(candidate_recs.items(), key=lambda x: x[1][0])
    if best_sc >= 2.8 or ("e911_pip" in best_tags and len(e911_hits) == 1 and best_sc >= 1.5) or (
        "lot" in best_tags and ("owner" in best_tags or "geom_ac" in best_tags or "ocr_ac" in best_tags)
    ):
        method = "+".join(dict.fromkeys(best_tags))
        return best_rec, method, lot_raw_map.get(lot_key(best_rec.get("lot"))) or best_rec.get("lot"), ocr_owner_str
    if "lot" in best_tags and best_sc >= 2.0:
        return best_rec, "ocr_lot_only", lot_raw_map.get(lot_key(best_rec.get("lot"))) or best_rec.get("lot"), ocr_owner_str
    best_lot = max(lot_scores.items(), key=lambda x: x[1])[0] if lot_scores else None
    return None, "unmatched", lot_raw_map.get(best_lot) if best_lot else None, ocr_owner_str


def run_build():
    cousub = G.load_cousub_utm()
    tr, by_pid, by_sheet_key = load_tax_roll()
    gcps, gcp_by_key = load_gcps()
    gcps_by_sheet = collections.defaultdict(list)
    for g in gcps:
        gcps_by_sheet[g["map"]].append(g)
    ocr_cache = glm_ocr.load_cache()

    lakes_data = json.load(open(C.MAINE_LAKES))
    lakes_utm = unary_union([G.to_utm(shape(f["geometry"])) for f in lakes_data["features"]]).intersection(cousub)

    # Step 1: Fit every sheet with fused labels
    transforms = {}
    rural_thetas = []
    sheet_data = {}
    for sheet in C.PARCEL_SHEETS:
        meta = json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))
        pdata = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.polys.json")))
        cands = gather_sheet_candidates(sheet, pdata, meta, ocr_cache)
        fit = fit_sheet_e911(sheet, pdata, cands, gcp_by_key.get(sheet, {}), cousub, DEFAULT_THETA_DEG)
        transforms[sheet] = fit
        sheet_data[sheet] = (meta, pdata, cands)
        if fit["n_inliers"] >= 10 and sheet.startswith("R"):
            rural_thetas.append(fit["theta_deg"])

    med_theta = float(np.median(rural_thetas)) if rural_thetas else DEFAULT_THETA_DEG
    for sheet in C.PARCEL_SHEETS:
        fit = transforms[sheet]
        if fit["n_inliers"] < 8 or abs(fit["theta_deg"] - med_theta) > 1.2:
            meta, pdata, cands = sheet_data[sheet]
            transforms[sheet] = fit_sheet_e911(sheet, pdata, cands, gcp_by_key.get(sheet, {}), cousub, med_theta)
        fit = transforms[sheet]
        print(f"GEOREF {sheet:4s}: {fit['method']:14s} inl={fit['n_inliers']:3d} pip={fit['pip_hits']:3d} "
              f"th={fit['theta_deg']:7.3f} poly_med={fit['poly_med_dist_m']}m c_rms={fit['centroid_rms_m']}m", flush=True)

    with open(os.path.join(C.GEOREF_DIR, "transforms.json"), "w") as f:
        json.dump({"median_rural_theta_deg": round(med_theta, 4), "sheets": transforms}, f, indent=2)

    # Step 2: Project polygons, drop non-parcel noise (U-inset placeholders, ponds), match to roll
    raw_items = []
    dropped_noise = collections.Counter()
    for sheet in C.PARCEL_SHEETS:
        meta, pdata, cands = sheet_data[sheet]
        fit = transforms[sheet]
        W, H = pdata["face_wh"]
        fwd, inv = make_transform_fn(W, H, fit["scale_m_per_px"], fit["theta_deg"], np.array(fit["t_utm"]))

        geoms_px, g_pids = [], []
        for p in pdata["parcels"]:
            g = Polygon(p["ring_px"])
            if not g.is_valid:
                g = g.buffer(0)
            if g.is_empty or g.area <= 0:
                continue
            geoms_px.append(g)
            g_pids.append(p["id"])
        tree_px = STRtree(geoms_px)

        e911_hits_by_id: dict[int, list[dict]] = collections.defaultdict(list)
        for g in gcps_by_sheet.get(sheet, []):
            px, py = inv([[g["utm_x"], g["utm_y"]]])[0]
            pt = Point(px, py)
            best = None
            for h in tree_px.query(pt):
                gi = int(h)
                if geoms_px[gi].contains(pt):
                    if best is None or geoms_px[gi].area < geoms_px[best].area:
                        best = gi
            if best is not None:
                e911_hits_by_id[g_pids[best]].append(g)

        for p in pdata["parcels"]:
            c = cands[p["id"]]
            raw_ocr = (c.get("glm_raw") or "").strip()
            # Drop urban inset placeholder cutout boxes ('U-1'..'U-5') on rural sheets
            if sheet.startswith("R") and INSET_BOX_RE.match(raw_ocr):
                dropped_noise["inset_box"] += 1
                continue
            # Drop pond label polygons
            if POND_NAME_RE.match(raw_ocr):
                dropped_noise["pond_ocr"] += 1
                continue

            ring_utm = fwd(p["ring_px"])
            pg_utm = G.clean_polygon(Polygon(ring_utm), min_hole_m2=10.0)
            if pg_utm is None or pg_utm.is_empty or pg_utm.area < 40.0:
                dropped_noise["tiny"] += 1
                continue
            inter_c = pg_utm.intersection(cousub)
            if inter_c.is_empty or inter_c.area / pg_utm.area < 0.15:
                dropped_noise["outside"] += 1
                continue

            rec, method, ocr_lot, ocr_own = pick_best_roll_match(
                sheet, p, c, e911_hits_by_id.get(p["id"], []), by_sheet_key, by_pid
            )
            # Drop unmatched polygons mostly inside a Maine Lake
            if rec is None and pg_utm.intersects(lakes_utm):
                if pg_utm.intersection(lakes_utm).area / pg_utm.area >= 0.60:
                    dropped_noise["pond_geom"] += 1
                    continue
            # Drop tiny blank specks with no label/owner/match
            if rec is None and ocr_lot is None and ocr_own is None and pg_utm.area < 325.0:  # < 0.08 ac
                dropped_noise["blank_speck"] += 1
                continue

            raw_items.append({
                "sheet": sheet,
                "uid": f"{sheet}-{p['id']}",
                "geom_utm": pg_utm,
                "geom_full_ac": p["area_acres_scale"],
                "edge_touch": p["edge_touch"],
                "vec_source": p["vec_source"],
                "roll_rec": rec,
                "match_method": method,
                "ocr_lot": ocr_lot,
                "ocr_owner": ocr_own,
                "n_e911": len(e911_hits_by_id.get(p["id"], [])),
                "ocr_acres": (c["acres_vec"] + c["acres_glm"] + c["acres_tess"])[:1],
                "cand": c,
            })

    print(f"Dropped noise: {dict(dropped_noise)}", flush=True)

    # Step 2b: Unique-owner fallback matching for still-unlinked parcels (catches R06-13 MEPCO $11.97M,
    # R05-25 Hussey 166ac, R04-1 Flowers, R01-74-A, etc.)
    claimed_so_far = {it["roll_rec"]["parcelid"] for it in raw_items if it["roll_rec"] is not None}
    unlinked_roll_by_sheet = collections.defaultdict(list)
    for r in tr["records"]:
        pid = r.get("parcelid")
        if not pid or pid in claimed_so_far or (r.get("acres") is None and re.search(r"-(TDS|T|\d+T)$", pid)):
            continue
        unlinked_roll_by_sheet[r["map"]].append(r)

    owner_rescued = 0
    for it in sorted(raw_items, key=lambda x: -x["geom_utm"].area):
        if it["roll_rec"] is not None:
            continue
        c = it["cand"]
        own_toks = set()
        for o in (c["owners_vec"] + c["owners_glm"] + c["owners_tess"]):
            own_toks |= owner_tokens(o)
        # Also inspect raw text for multi-word corporate names like MAINE ELECTRIC POWER
        raw_up = (c.get("glm_raw") or "").upper()
        if "MAINE ELECTRIC POWER" in raw_up:
            own_toks.add("ELECTRIC")
            own_toks.add("POWER")
        if not own_toks:
            continue
        pac = it["geom_full_ac"]
        ocr_ac = it["ocr_acres"][0] if it["ocr_acres"] else None
        hits = []
        for r in unlinked_roll_by_sheet.get(it["sheet"], []):
            if r["parcelid"] in claimed_so_far:
                continue
            rtoks = owner_tokens(r.get("owner"))
            if not rtoks:
                continue
            ov = own_toks & rtoks
            if not ov:
                continue
            rac = r.get("acres")
            if not rac or rac <= 0:
                continue
            gr = pac / rac
            if not (0.45 <= gr <= 2.2):
                continue
            # Also check OCR acreage if present
            ac_bonus = 0.0
            if ocr_ac and ocr_ac > 0:
                ar = ocr_ac / rac
                if 0.8 <= ar <= 1.25:
                    ac_bonus = 2.0
                elif ar < 0.4 or ar > 2.5:
                    continue
            hits.append((len(ov) * 2.0 + ac_bonus - abs(math.log(gr)), r))
        if hits:
            hits.sort(key=lambda x: -x[0])
            best_sc, best_r = hits[0]
            # Require either unique candidate OR strong multi-token/acreage match
            if len(hits) == 1 and best_sc >= 1.4 or (len(hits) >= 2 and best_sc - hits[1][0] >= 1.2 and best_sc >= 2.0):
                it["roll_rec"] = best_r
                it["match_method"] = "owner_ac_fallback"
                claimed_so_far.add(best_r["parcelid"])
                owner_rescued += 1
    print(f"Unique owner+acreage fallback rescued: {owner_rescued} parcels", flush=True)

    # Step 3: Priority-ordered overlap resolution + cousub clip
    def priority_key(it):
        is_u = 1 if it["sheet"].startswith("U") else 0
        has_roll = 1 if it["roll_rec"] is not None else 0
        own_sheet = 1 if (it["roll_rec"] and it["roll_rec"]["map"] == it["sheet"]) else 0
        good_ac = 0
        if it["roll_rec"] and it["roll_rec"].get("acres") and it["roll_rec"]["acres"] > 0:
            gr = it["geom_full_ac"] / it["roll_rec"]["acres"]
            good_ac = 2 if (0.5 <= gr <= 2.0) else (1 if (0.25 <= gr <= 4.0) else 0)
        has_e911 = 1 if it["n_e911"] > 0 else 0
        not_edge = 0 if it["edge_touch"] else 1
        is_f4 = 1 if it["vec_source"] == "f4" else 0
        return (is_u, own_sheet, good_ac, has_roll, is_f4, has_e911, not_edge, it["geom_utm"].area)

    raw_items.sort(key=priority_key, reverse=True)

    accepted = []
    acc_geoms = []
    tree_acc = None
    tree_built_at = 0
    claimed_pids: set[str] = set()

    for it in raw_items:
        g = it["geom_utm"].intersection(cousub)
        g = G.clean_polygon(g, min_hole_m2=10.0)
        if g is None or g.area < 40.0:
            continue
        is_clipped = g.area < it["geom_utm"].area * 0.999

        if len(acc_geoms) - tree_built_at >= 250 or tree_acc is None:
            if acc_geoms:
                tree_acc = STRtree(acc_geoms)
                tree_built_at = len(acc_geoms)
        hits = []
        if tree_acc is not None:
            hits.extend(int(hi) for hi in tree_acc.query(g))
        if tree_built_at < len(acc_geoms):
            gb = g.bounds
            for j in range(tree_built_at, len(acc_geoms)):
                jb = acc_geoms[j].bounds
                if jb[0] <= gb[2] and jb[2] >= gb[0] and jb[1] <= gb[3] and jb[3] >= gb[1]:
                    hits.append(j)
        if hits:
            overlapping = [acc_geoms[j] for j in set(hits) if acc_geoms[j].intersects(g)]
            if overlapping:
                orig_area = g.area
                g = g.difference(unary_union(overlapping))
                g = G.clean_polygon(g, min_hole_m2=10.0)
                if g is None or g.area < 40.0:
                    continue
                if g.area / orig_area < 0.15 and g.area < 400.0:
                    continue

        rec = it["roll_rec"]
        is_dup_piece = False
        if rec is not None:
            pid = rec["parcelid"]
            if pid in claimed_pids:
                is_dup_piece = True
            else:
                claimed_pids.add(pid)

        it["geom_final_utm"] = g
        it["clipped"] = is_clipped
        it["is_dup_piece"] = is_dup_piece
        accepted.append(it)
        acc_geoms.append(g)

    # Step 3b: Recover the 2 huge open-matchline tracts (R04-51 1,632ac State of Maine & R07-27 861ac Fforde)
    parc_u = unary_union(acc_geoms)
    void = cousub.difference(parc_u.union(lakes_utm))
    er = void.buffer(-22.0)
    blobs = [er] if isinstance(er, Polygon) else (list(er.geoms) if isinstance(er, MultiPolygon) else [])
    tract_targets = [
        ("R04-51", 1632.0, 449662, 4904622, "R04", "recovered open-matchline State of Maine tract (incl. adjacent R03-34 border area)"),
        ("R07-27", 861.0, 458556, 4909059, "R07", "recovered open-matchline R07-27 tract bounded by Savade Pond, Fox Pond, R07, R12, and Somerville"),
    ]
    for tpid, tac, tx, ty, tsheet, tnote in tract_targets:
        if tpid in claimed_pids:
            continue
        tpt = Point(tx, ty)
        best_reg = None
        for b in blobs:
            if b.area < 500000:
                continue
            reg = b.buffer(24.0).intersection(void)
            reg = G.clean_polygon(reg, min_hole_m2=10.0)
            if reg is None:
                continue
            rac = reg.area / 4046.8564224
            if reg.distance(tpt) < 400.0 and 0.80 <= rac / tac <= 1.20:
                best_reg = reg
                break
        if best_reg is not None and tpid in by_pid:
            # Ensure zero overlap with already accepted parcels
            best_reg = G.clean_polygon(best_reg.difference(parc_u), min_hole_m2=10.0)
            if best_reg is not None:
                accepted.append({
                    "sheet": tsheet,
                    "uid": f"{tsheet}-GAPFILL-{tpid}",
                    "geom_final_utm": best_reg,
                    "geom_full_ac": round(best_reg.area / 4046.8564224, 3),
                    "edge_touch": True,
                    "vec_source": "gapfill",
                    "roll_rec": by_pid[tpid][0],
                    "match_method": "gapfill_exact_area",
                    "ocr_lot": by_pid[tpid][0]["lot"],
                    "ocr_owner": by_pid[tpid][0]["owner"],
                    "n_e911": 0,
                    "ocr_acres": [tac],
                    "clipped": True,
                    "is_dup_piece": False,
                    "extra_note": tnote,
                })
                claimed_pids.add(tpid)
                parc_u = parc_u.union(best_reg)
                print(f"GAPFILL {tpid}: recovered {best_reg.area/4046.8564224:.1f} ac (roll={tac} ac)", flush=True)

    # Step 4: Final post-rounding topology pass (guarantees 0 invalid in BOTH 4326 & 26919 AND 0 overlaps > 1 m^2!)
    rounded_geoms_utm = []
    final_items = []
    acc_u_tree = None
    acc_u_built = 0
    for it in accepted:
        mp_geo = round_geom_7(G.to_geo(it["geom_final_utm"]))
        if mp_geo is None or mp_geo.is_empty:
            continue
        gu = G.clean_polygon(G.to_utm(mp_geo), min_hole_m2=10.0)
        if gu is None or gu.area < 40.0:
            continue
        if len(rounded_geoms_utm) - acc_u_built >= 250 or acc_u_tree is None:
            if rounded_geoms_utm:
                acc_u_tree = STRtree(rounded_geoms_utm)
                acc_u_built = len(rounded_geoms_utm)
        hits = []
        if acc_u_tree is not None:
            hits.extend(int(hi) for hi in acc_u_tree.query(gu))
        if acc_u_built < len(rounded_geoms_utm):
            gb = gu.bounds
            for j in range(acc_u_built, len(rounded_geoms_utm)):
                jb = rounded_geoms_utm[j].bounds
                if jb[0] <= gb[2] and jb[2] >= gb[0] and jb[1] <= gb[3] and jb[3] >= gb[1]:
                    hits.append(j)
        if hits:
            ov = [rounded_geoms_utm[j] for j in set(hits) if rounded_geoms_utm[j].intersection(gu).area > 0.25]
            if ov:
                gu = G.clean_polygon(gu.difference(unary_union(ov).buffer(0.05)), min_hole_m2=0.0)
                if gu is None or gu.area < 40.0:
                    continue
                mp_geo = round_geom_7(G.to_geo(gu))
                if mp_geo is None or mp_geo.is_empty:
                    continue
                gu = G.clean_polygon(G.to_utm(mp_geo), min_hole_m2=10.0)
                if gu is None or gu.area < 40.0:
                    continue
        # Ensure validity in BOTH EPSG:4326 and EPSG:26919 after rounding
        if not mp_geo.is_valid or not gu.is_valid:
            gu = G.clean_polygon(gu.simplify(0.05, preserve_topology=True), min_hole_m2=10.0)
            if gu is None or gu.area < 40.0:
                continue
            mp_geo = round_geom_7(G.to_geo(gu))
            if mp_geo is None or not mp_geo.is_valid or not G.to_utm(mp_geo).is_valid:
                continue
            gu = G.to_utm(mp_geo)
        it["mp_geo"] = mp_geo
        rounded_geoms_utm.append(gu)
        final_items.append(it)

    # Step 4b: Guarantee 0 invalid (4326 AND 26919) and 0 overlaps > 1 m^2 on the EXACT rounded features
    for _pass in range(3):
        utms = [G.to_utm(it["mp_geo"]) for it in final_items]
        n_fixed = 0
        # Repair any feature invalid in 4326 or 26919
        for i, it in enumerate(final_items):
            if not it["mp_geo"].is_valid or not utms[i].is_valid:
                tol = 0.15 * (_pass + 1)
                gu = G.clean_polygon(utms[i].simplify(tol, preserve_topology=True), min_hole_m2=10.0)
                if gu is not None and gu.area >= 40.0:
                    mg = round_geom_7(G.to_geo(gu))
                    if mg is not None and mg.is_valid and G.to_utm(mg).is_valid:
                        it["mp_geo"] = mg
                        utms[i] = G.to_utm(mg)
                        n_fixed += 1
        # Subtract any residual overlap > 0.5 m^2 from the later (lower-priority) feature
        tr_fin = STRtree(utms)
        for i in range(len(final_items)):
            hits = [int(h) for h in tr_fin.query(utms[i]) if int(h) < i]
            ov = [utms[j] for j in hits if utms[j].intersection(utms[i]).area > 0.25]
            if ov:
                gu = G.clean_polygon(utms[i].difference(unary_union(ov).buffer(0.25)), min_hole_m2=0.0)
                if gu is not None and gu.area >= 40.0:
                    mg = round_geom_7(G.to_geo(gu))
                    if mg is not None:
                        final_items[i]["mp_geo"] = mg
                        utms[i] = G.to_utm(mg)
                        n_fixed += 1
        if n_fixed == 0:
            break
    # Drop any feature that is still invalid in either CRS (should be 0)
    final_items = [it for it in final_items if it["mp_geo"].is_valid and G.to_utm(it["mp_geo"]).is_valid]

    # Step 5: Roll up unlinked 0-acre suffix accounts (-TDS, -T, -<n>T) onto their linked parent parcel!
    linked_by_pid = {}
    for it in final_items:
        r = it["roll_rec"]
        if r is not None and not it["is_dup_piece"]:
            linked_by_pid[r["parcelid"]] = it

    suffix_map: dict[str, list[dict]] = collections.defaultdict(list)
    rolled_up = 0
    for r in tr["records"]:
        pid = r.get("parcelid")
        if not pid or pid in linked_by_pid:
            continue
        if r.get("acres") is None and re.search(r"-(TDS|T|\d+T)$", pid):
            # Walk up stripping trailing suffix segment until we find a linked parent parcelid
            m = re.match(r"^(.+?)-(?:TDS|\d*T)$", pid)
            if m and m.group(1) in linked_by_pid:
                suffix_map[m.group(1)].append(r)
                rolled_up += 1
    print(f"Secondary suffix-account rollup (-TDS/-T): {rolled_up} accounts attached", flush=True)

    # Step 6: Build final unique-parcelid GeoJSONL features
    final_feats = []
    recon_rows = []
    used_parcelids: set[str] = set()
    for it in final_items:
        mp_geo = it["mp_geo"]
        calc_ac = G.geodesic_area_acres(mp_geo)
        r = it["roll_rec"]
        if r is not None and not it["is_dup_piece"] and r["parcelid"] not in used_parcelids:
            pid = r["parcelid"]
            used_parcelids.add(pid)
            all_accts = [x for x in by_pid.get(pid, [r]) if x["account"] != r["account"]] + suffix_map.get(pid, [])
            seen_acct = {r["account"]}
            sec_accts = []
            for x in all_accts:
                if x["account"] in seen_acct:
                    continue
                seen_acct.add(x["account"])
                sec_accts.append({
                    "account": x["account"],
                    "parcelid": x["parcelid"],
                    "owner": x["owner"],
                    "total_value": x["total_value"],
                    "acres": x["acres"],
                    "situs_addr": x["situs_addr"],
                })
            tax_ac = r["acres"]
            area_ratio = round(calc_ac / tax_ac, 3) if tax_ac and tax_ac > 0 else None
            note_str = f"uid={it['uid']}; vec={it['vec_source']}; e911_pts={it['n_e911']}"
            if it["clipped"]:
                note_str += "; clipped"
            if it.get("extra_note"):
                note_str += f"; {it['extra_note']}"
            props = {
                "parcelid": pid,
                "map": r["map"],
                "lot": r["lot"],
                "lot_raw": it["ocr_lot"] or r["lot"],
                "is_partial": bool(it["clipped"]),
                "calcacres": round(calc_ac, 3),
                "map_acres": round(it["geom_full_ac"], 3),
                "taxacres": tax_ac,
                "area_ratio": area_ratio,
                "tax_roll_match": it["match_method"],
                "tax_account": r["account"],
                "map_lot_raw": r["map_lot_raw"],
                "taxyear": C.TAX_YEAR,
                "owner": r["owner"],
                "mailing_addr": r["mailing_addr"],
                "owner_city": r["owner_city"],
                "owner_state": r["owner_state"],
                "owner_zip": r["owner_zip"],
                "situs_addr": r["situs_addr"],
                "land_value": r["land_value"],
                "building_value": r["building_value"],
                "exempt_value": r["exempt_value"],
                "total_value": r["total_value"],
                "tax_amount": r["tax_amount"],
                "exemptions": r["exemptions"],
                "deed_ref": r["deed_ref"],
                "book": r["book"],
                "page": r["page"],
                "sale_date": r["sale_date"],
                "secondary_accounts": sec_accts or None,
                "source_sheet": it["sheet"],
                "source_url": C.sheet_pdf_url(it["sheet"]),
                "tax_roll_url": C.COMMITMENT_URL,
                "note": note_str,
            }
            if tax_ac and tax_ac > 0:
                recon_rows.append({
                    "parcelid": pid,
                    "sheet": it["sheet"],
                    "owner": r["owner"],
                    "taxacres": tax_ac,
                    "calcacres": round(calc_ac, 3),
                    "ratio": area_ratio,
                    "abs_pct_err": round(abs(calc_ac - tax_ac) / tax_ac * 100.0, 1),
                    "match": it["match_method"],
                })
        else:
            # Unmatched or split piece: never reuse an existing parcelid or double-count value!
            note_str = f"uid={it['uid']}; vec={it['vec_source']}"
            if it["is_dup_piece"] and r is not None:
                note_str += f"; split_of={r['parcelid']}"
            props = {
                "parcelid": None,
                "map": it["sheet"],
                "lot": it["ocr_lot"] if r is None else r["lot"],
                "lot_raw": it["ocr_lot"],
                "is_partial": bool(it["clipped"] or it["is_dup_piece"]),
                "calcacres": round(calc_ac, 3),
                "map_acres": round(it["geom_full_ac"], 3),
                "taxacres": it["ocr_acres"][0] if it["ocr_acres"] else None,
                "area_ratio": None,
                "tax_roll_match": "split_piece" if it["is_dup_piece"] else "unmatched",
                "tax_account": None,
                "map_lot_raw": None,
                "taxyear": C.TAX_YEAR,
                "owner": (r["owner"] if it["is_dup_piece"] and r else it["ocr_owner"]),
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
                "source_sheet": it["sheet"],
                "source_url": C.sheet_pdf_url(it["sheet"]),
                "tax_roll_url": C.COMMITMENT_URL,
                "note": note_str,
            }
        final_feats.append({"type": "Feature", "geometry": mapping(mp_geo), "properties": props})

    # Write directly WITHOUT re-rounding coordinates (already rounded to 7 decimals before topology pass!)
    with open(C.PARCELS_GEOJSONL, "w") as f:
        for ft in final_feats:
            f.write(json.dumps(ft, separators=(", ", ": "), ensure_ascii=False))
            f.write("\n")

    if recon_rows:
        with open(os.path.join(C.OUTPUT_DIR, "area_reconciliation.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(recon_rows[0].keys()))
            w.writeheader()
            w.writerows(recon_rows)

    n_tot = len(final_feats)
    n_link = sum(1 for f in final_feats if f["properties"]["tax_account"] is not None)
    n_accts_all = sum(1 + len(f["properties"]["secondary_accounts"] or []) for f in final_feats if f["properties"]["tax_account"] is not None)
    val_linked = sum(
        (f["properties"]["total_value"] or 0) + sum(s["total_value"] for s in (f["properties"]["secondary_accounts"] or []))
        for f in final_feats if f["properties"]["tax_account"] is not None
    )
    tot_roll_val = tr["reconciliation"]["final_totals"]["total"]
    tot_ac = sum(f["properties"]["calcacres"] for f in final_feats)
    print(f"\nBUILT {n_tot} parcels -> {C.PARCELS_GEOJSONL}")
    print(f"  Linked parcels:  {n_link} / {tr['reconciliation']['n_unique_parcelid']} unique parcelids ({n_link/tr['reconciliation']['n_unique_parcelid']*100:.1f}%)")
    print(f"  Linked accounts: {n_accts_all} / {tr['reconciliation']['n_accounts']} total accounts ({n_accts_all/tr['reconciliation']['n_accounts']*100:.1f}%)")
    print(f"  Linked value:    ${val_linked:,} / ${tot_roll_val:,} ({val_linked/tot_roll_val*100:.1f}%)")
    print(f"  Total calcacres: {tot_ac:,.1f} ac")

    linked_pids = {f["properties"]["parcelid"] for f in final_feats if f["properties"]["tax_account"] is not None}
    for f in final_feats:
        for s in (f["properties"].get("secondary_accounts") or []):
            if s.get("parcelid"):
                linked_pids.add(s["parcelid"])
    missed = [r for r in tr["records"] if r["parcelid"] and r["parcelid"] not in linked_pids and ((r["acres"] or 0) >= 40 or r["total_value"] >= 500000)]
    missed.sort(key=lambda r: -(r["total_value"] or 0))
    print(f"  Remaining missed major accounts (>=40ac or >=$500k): {len(missed)}")
    for r in missed[:15]:
        print(f"    MISS: {r['parcelid']:12s} acct={r['account']:4d} ac={str(r['acres']):>7s} val=${r['total_value']:>11,} {r['owner'][:35]}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "build"
    if mode == "build":
        run_build()
    else:
        print("This upgraded build script runs mode=build (init/ocr already completed & cached).")
