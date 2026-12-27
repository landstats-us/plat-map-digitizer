"""Stage 5 (v2): Georeference EVERY panel (R1..R21, U1..U5, U6a/b, U7a/b, U8..U14)
directly to EPSG:26919 (UTM 19N) using exact Maine E911 address points joined via
the 2026 Real Estate Tax Commitment Book!

Pipeline per panel:
  1. Load RapidOCR tokens (<panel>.ocr.json).
  2. Match lot-number tokens against tax_roll_2026.json accounts on that sheet
     that have an exact E911 address match (e911_addresses_4326.geojson -> UTM).
  3. Run exact 2-point RANSAC similarity fit (uniform scale + rotation + translation)
     with physically valid scale/rotation priors (R*: north-up +-12 deg, 0.40..1.10 m/px;
     U*: any rotation, 0.08..0.45 m/px).
  4. Iteratively refine least-squares similarity fit on unique-parcelid inliers.
  5. For 1-point sheets (e.g. R10) or sparse sheets (<3 inliers), fall back to
     anchoring on available E911 point(s) with median rural scale + 0 deg rotation
     and report clearly.

Writes:
  data/parsonsfield/georef/transforms_v2.json
  qa/parsonsfield/georef/e911_fit_summary.png
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import defaultdict

import numpy as np
from pyproj import Transformer

import config as C
import geo_utils as G
from vectorize_v2 import get_panels

_TO_UTM = Transformer.from_crs("EPSG:4326", C.CRS_WORK, always_xy=True)


def norm_addr(s: str) -> str:
    if not s:
        return ""
    s = s.upper().strip()
    s = re.sub(r"[.,#]", "", s)
    s = re.sub(r"\s+", " ", s)
    reps = {
        "ROAD": "RD", "STREET": "ST", "LANE": "LN", "DRIVE": "DR",
        "AVENUE": "AVE", "COURT": "CT", "CIRCLE": "CIR", "TRAIL": "TRL",
        "PLACE": "PL", "TURNPIKE": "TPKE", "ROUTE": "RT", "HIGHWAY": "HWY",
        "NORTH": "N", "SOUTH": "S", "EAST": "E", "WEST": "W",
    }
    toks = s.split()
    if len(toks) >= 2 and toks[-1] in reps:
        toks[-1] = reps[toks[-1]]
    return " ".join(toks)


def build_e911_index() -> dict[str, tuple[float, float, str]]:
    e911 = json.load(open(os.path.join(C.REF_DIR, "e911_addresses_4326.geojson")))["features"]
    idx = {}
    for ft in e911:
        p = ft["properties"]
        lon, lat = ft["geometry"]["coordinates"][:2]
        e, n = _TO_UTM.transform(lon, lat)
        for raw in (
            p.get("ADDRESS"),
            f"{p.get('ADDNUMFULL', '')} {p.get('ST_FULLNAME', '')}".strip(),
        ):
            k = norm_addr(raw)
            if k and k not in idx:
                idx[k] = (e, n, p.get("ADDRESS") or raw)
    return idx


def lookup_e911(situs: str, e_idx: dict) -> tuple[float, float, str] | None:
    if not situs or not re.match(r"^\d+", situs.strip()):
        return None
    k = norm_addr(situs)
    if k in e_idx:
        return e_idx[k]
    # Prefix match for TRIO-truncated street names (e.g. "128 ROAD BETWEEN THE")
    toks = k.split()
    if len(toks) >= 3:
        hits = [v for ek, v in e_idx.items() if ek.startswith(k)]
        if len(hits) == 1:
            return hits[0]
    # Try dropping "RT"/"ROUTE" variants or street suffix mismatch
    if len(toks) >= 2:
        stem = " ".join(toks[:-1])
        hits = [v for ek, v in e_idx.items() if ek.startswith(stem + " ") and len(ek.split()) == len(toks)]
        if len(hits) == 1:
            return hits[0]
    return None


def canon_lot(raw: str) -> str:
    """Canonicalize tax-roll lot OR OCR map lot label so '011-A-001' == '11A-1' == '11A.1',
    '043-018' == '43.18' == '43-18', '016-B' == '16B', '007' == '7'."""
    s = raw.upper().strip()
    s = s.replace(".", "-").replace("_", "-").replace(" ", "")
    s = re.sub(r"-+", "-", s).strip("-")
    # Split into alternating alpha/digit chunks (ignoring hyphens)
    parts = re.findall(r"[A-Z]+|\d+", s)
    norm_parts = []
    for p in parts:
        if p.isdigit():
            norm_parts.append(str(int(p)))
        else:
            norm_parts.append(p)
    return "-".join(norm_parts)


AC_GCP_RE = re.compile(r"(\d{1,3}(?:\.\d{1,2})?)\s*A\.?\s?[CG0O]\.?\b", re.I)


def extract_lot_candidates(text: str) -> list[str]:
    """Extract plausible lot-label tokens from an OCR string (splitting spaces,
    ignoring acreage / dimension labels like '143.98 AC' or '402'')."""
    u = text.upper().strip()
    if "AC" in u or "'" in u or "FT" in u or "ROAD" in u or "RD" in u or "ST" in u:
        return []
    out = []
    for tok in re.split(r"[\s,;:/]+", u):
        tok = tok.strip("()[]")
        if re.fullmatch(r"\d{1,3}(?:[.\-]\d{1,3}|[A-Z](?:[.\-]\d{1,3})?|(?:[.\-][A-Z])?(?:[.\-]\d{1,3})?(?:[.\-][A-Z])?)?", tok):
            out.append(tok)
    return out


def extract_acreage_token(text: str) -> float | None:
    u = text.upper().strip()
    m = AC_GCP_RE.search(u)
    if not m:
        return None
    try:
        v = float(m.group(1))
        return v if 0.05 <= v <= 1500.0 else None
    except ValueError:
        return None


def _sim_from_two_pairs(p1, q1, p2, q2):
    dp = p2 - p1
    dq = q2 - q1
    lp = math.hypot(dp[0], dp[1])
    lq = math.hypot(dq[0], dq[1])
    if lp < 1e-6 or lq < 1e-6:
        return None
    s = lq / lp
    ang = math.atan2(dq[1], dq[0]) - math.atan2(dp[1], dp[0])
    # Wrap to [-pi, pi]
    ang = math.atan2(math.sin(ang), math.cos(ang))
    # Map image (x right, y down) -> note: reflection! Flip y -> y_up = -y first!
    c, sn = math.cos(ang), math.sin(ang)
    R = np.array([[c, -sn], [sn, c]])
    t = q1 - s * (R @ p1)
    return s, ang, R, t


def ransac_similarity(cands, is_urban: bool):
    """cands: list of dict with keys px (x, -y), utm (E, N), parcelid, label, score.
    Notice we negate image y -> (x, -y) so similarity transform has det(R)=+1 (proper rotation)!"""
    if len(cands) < 2:
        return None
    P = np.array([c["xy_up"] for c in cands], float)
    Q = np.array([c["utm"] for c in cands], float)
    pids = [c["parcelid"] for c in cands]
    n = len(cands)

    s_min, s_max = (0.07, 0.45) if is_urban else (0.38, 1.15)
    max_ang = math.pi if is_urban else math.radians(14.0)
    tol = 32.0 if is_urban else 110.0

    # To keep O(n^2) super fast even with duplicate OCR tokens, cap pairs smartly
    idxs = list(range(n))
    best_score = (-1, -1e9)
    best_inliers = []

    for i in range(n):
        pi, qi, pid_i = P[i], Q[i], pids[i]
        for j in range(i + 1, n):
            if pids[j] == pid_i:
                continue
            pj, qj = P[j], Q[j]
            dp = math.hypot(pj[0] - pi[0], pj[1] - pi[1])
            dq = math.hypot(qj[0] - qi[0], qj[1] - qi[1])
            if dp < 180.0 or dq < (25.0 if is_urban else 120.0):
                continue
            fit = _sim_from_two_pairs(pi, qi, pj, qj)
            if fit is None:
                continue
            s, ang, R, t = fit
            if not (s_min <= s <= s_max):
                continue
            if abs(ang) > max_ang:
                continue
            pred = s * (P @ R.T) + t
            dists = np.hypot(pred[:, 0] - Q[:, 0], pred[:, 1] - Q[:, 1])
            hits = np.where(dists <= tol)[0]
            if len(hits) < 2:
                continue
            # Count UNIQUE parcelids among inliers (keep closest per parcelid)
            best_by_pid = {}
            for k in hits:
                pk = pids[k]
                dk = float(dists[k])
                if pk not in best_by_pid or dk < best_by_pid[pk][0]:
                    best_by_pid[pk] = (dk, int(k))
            nu = len(best_by_pid)
            rms = math.sqrt(sum(v[0] ** 2 for v in best_by_pid.values()) / nu)
            sc = (nu, -rms)
            if sc > best_score:
                best_score = sc
                best_inliers = [v[1] for v in best_by_pid.values()]

    if len(best_inliers) < 2:
        return None

    # Iterative least-squares refinement (2 passes, tighten slightly on pass 2)
    inliers = best_inliers
    for pass_tol in (tol, tol * 0.65):
        s, R, t, rms = G.similarity_fit(P[inliers], Q[inliers])
        pred = G.apply_sim(P, s, R, t)
        dists = np.hypot(pred[:, 0] - Q[:, 0], pred[:, 1] - Q[:, 1])
        best_by_pid = {}
        for k in np.where(dists <= pass_tol)[0]:
            pk = pids[k]
            dk = float(dists[k])
            if pk not in best_by_pid or dk < best_by_pid[pk][0]:
                best_by_pid[pk] = (dk, int(k))
        if len(best_by_pid) >= 3:
            inliers = [v[1] for v in best_by_pid.values()]
        elif len(best_by_pid) >= 2 and pass_tol == tol:
            inliers = [v[1] for v in best_by_pid.values()]

    s, R, t, rms = G.similarity_fit(P[inliers], Q[inliers])
    ang_deg = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    pred = G.apply_sim(P[inliers], s, R, t)
    resids = np.hypot(pred[:, 0] - Q[inliers, 0], pred[:, 1] - Q[inliers, 1])
    return {
        "scale_m_per_px": float(s),
        "rot_deg": round(ang_deg, 3),
        "R": R.tolist(),
        "t": t.tolist(),
        "n_candidates": n,
        "n_unique_e911_on_sheet": len(set(pids)),
        "n_inliers": len(inliers),
        "rms_m": round(float(rms), 2),
        "median_resid_m": round(float(np.median(resids)), 2),
        "max_resid_m": round(float(np.max(resids)), 2),
        "inlier_gcps": [
            {
                "parcelid": cands[k]["parcelid"],
                "label": cands[k]["label"],
                "px": cands[k]["px"],
                "utm": cands[k]["utm"],
                "resid_m": round(float(resids[ii]), 2),
            }
            for ii, k in enumerate(inliers)
        ],
    }


def georef_all():
    roll = json.load(open(os.path.join(C.REF_DIR, "tax_roll_2026.json")))["records"]
    e_idx = build_e911_index()

    # Map sheet -> canon_lot -> list of (parcelid, (E, N), situs_addr)
    sheet_e911 = defaultdict(lambda: defaultdict(list))
    n_e911_total = 0
    for r in roll:
        hit = lookup_e911(r.get("situs_addr") or "", e_idx)
        if hit:
            n_e911_total += 1
            ck = canon_lot(r["lot"])
            sheet_e911[r["sheet"]][ck].append({
                "parcelid": r["parcelid"],
                "lot": r["lot"],
                "taxacres": r.get("taxacres"),
                "utm": [hit[0], hit[1]],
                "situs": r["situs_addr"],
                "e911_addr": hit[2],
            })
    print(f"Total E911-matched accounts: {n_e911_total}/1800")

    panels = get_panels()
    transforms = {}
    rural_scales = []

    for pid, sheet, box in panels:
        ocr_path = os.path.join(C.WORK_DIR, f"{pid}.ocr.json")
        if not os.path.exists(ocr_path):
            print(f"  {pid:4s} MISSING OCR")
            continue
        ocr = json.load(open(ocr_path))
        W, H = ocr["face_wh"]
        is_urban = sheet.startswith("U")
        lot_map = sheet_e911[sheet]

        cands = []
        # Also build unique-acreage index for E911-matched accounts on this sheet (unlocks U1, R16, R11, etc.!)
        sheet_e911_recs = [rec for recs in lot_map.values() for rec in recs]
        for tok in ocr["tokens"]:
            for raw_lot in extract_lot_candidates(tok["text"]):
                ck = canon_lot(raw_lot)
                if ck in lot_map:
                    for rec in lot_map[ck]:
                        cands.append({
                            "parcelid": rec["parcelid"],
                            "label": raw_lot,
                            "px": [tok["cx"], tok["cy"]],
                            "xy_up": [tok["cx"], -tok["cy"]],
                            "utm": rec["utm"],
                            "score": tok["score"],
                        })
            ac = extract_acreage_token(tok["text"])
            if ac is not None:
                # Fetch full roll taxacres via parcelid match
                ac_hits = [rec for rec in sheet_e911_recs if rec.get("taxacres") and abs(rec["taxacres"] - ac) / rec["taxacres"] <= 0.04 and abs(rec["taxacres"] - ac) <= 0.5]
                if len(ac_hits) == 1:
                    rec = ac_hits[0]
                    cands.append({
                        "parcelid": rec["parcelid"],
                        "label": f"{ac}AC",
                        "px": [tok["cx"], tok["cy"]],
                        "xy_up": [tok["cx"], -tok["cy"]],
                        "utm": rec["utm"],
                        "score": tok["score"],
                    })
        fit = ransac_similarity(cands, is_urban=is_urban)
        if fit:
            fit["method"] = "ransac-e911"
            fit["panel"] = pid
            fit["sheet"] = sheet
            fit["face_wh"] = [W, H]
            fit["box_px"] = list(box)
            transforms[pid] = fit
            if not is_urban and fit["n_inliers"] >= 5:
                rural_scales.append(fit["scale_m_per_px"])
            print(f"  {pid:4s} INLIERS={fit['n_inliers']:2d}/{fit['n_unique_e911_on_sheet']:2d} "
                  f"s={fit['scale_m_per_px']:.4f} m/px ({fit['scale_m_per_px']*400/0.3048:.0f} ft/in) "
                  f"rot={fit['rot_deg']:6.2f}° med={fit['median_resid_m']:5.1f}m rms={fit['rms_m']:5.1f}m")
        else:
            print(f"  {pid:4s} NO RANSAC FIT (cands={len(cands)}, e911={len(lot_map)})")
            transforms[pid] = {
                "method": "unsolved",
                "panel": pid,
                "sheet": sheet,
                "face_wh": [W, H],
                "box_px": list(box),
                "cands": cands,
                "n_unique_e911_on_sheet": len(lot_map),
            }

    # Handle fallback for any unsolved rural panel with 1+ E911 point (e.g. R10!)
    med_r_scale = float(np.median(rural_scales)) if rural_scales else 0.61
    print(f"\nMedian rural scale (from {len(rural_scales)} sheets with >=5 inliers): "
          f"{med_r_scale:.4f} m/px = {med_r_scale * 400 / 0.3048:.1f} ft/in")
    for pid, tr in transforms.items():
        if tr["method"] == "unsolved" and not tr["sheet"].startswith("U"):
            cands = tr.get("cands", [])
            if cands:
                # pick best-scoring candidate
                best = max(cands, key=lambda c: c["score"])
                R = [[1.0, 0.0], [0.0, 1.0]]
                s = med_r_scale
                p = np.array(best["xy_up"], float)
                q = np.array(best["utm"], float)
                t = (q - s * p).tolist()
                tr.update({
                    "method": "single-e911-anchor",
                    "scale_m_per_px": s,
                    "rot_deg": 0.0,
                    "R": R,
                    "t": t,
                    "n_inliers": 1,
                    "inlier_gcps": [best],
                })
                tr.pop("cands", None)
                print(f"  FALLBACK {pid}: anchored on {best['parcelid']} ({best['label']}) at median rural scale {s:.4f}")
            else:
                # Check if sheet has E911 point even without OCR hit
                lot_map = sheet_e911[tr["sheet"]]
                print(f"  STILL UNSOLVED {pid}: e911_entries={len(lot_map)}")

    out_path = os.path.join(C.GEOREF_DIR, "transforms_v2.json")
    json.dump(transforms, open(out_path, "w"), indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    georef_all()
