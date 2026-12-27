"""Stage 6 (v2): Build the final georeferenced, topology-clean, 2026-tax-roll-joined
Parsonsfield parcel layer from all 37 panels (R1..R21 + U1..U14 with U6a/b, U7a/b).

Order of precedence (prevents overlap while keeping highest-res linework):
  1. Urban inset panels (U1..U14; 4x higher scale than rural)
  2. Rural panels (R1..R21), sorted by E911 inlier count / lowest RMS

Every polygon is:
  - projected to EPSG:26919 (UTM 19N) via its E911 RANSAC similarity transform
  - matched to tax_roll_2026.json via:
      Tier 1: OCR lot label inside polygon -> exact canon_lot on sheet
      Tier 2: E911 exact house GPS point inside polygon -> exact parcelid on sheet
      Tier 3: OCR acreage label inside polygon -> unique unmatched account (+-12%)
  - deduplicated / difference-clipped against higher-precedence union -> 0 overlaps > 1 m^2
  - clipped cleanly to TIGER cousubfp=56870 boundary (parsonsfield_utm19n.geojson)
  - interior-hole sliver guarded, snapped to 1e-7 deg precision, re-validated
  - exported to output/parsonsfield/parcels.geojsonl (+ raw, view, per-sheet)

Also renders qa/parsonsfield/final_parcels_vs_tiger.png using matplotlib
PathPatch + Path([exterior, *interiors]) so holes render accurately, and writes
qa/parsonsfield/validation_report.json.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely.validation import make_valid

import config as C
import geo_utils as G
from georef_e911 import build_e911_index, canon_lot, extract_lot_candidates, lookup_e911

TAX_YEAR = 2026
SHEET_PAGE_URLS = {}  # populated from 2025-tax-maps index if saved
TAX_MAP_PAGE = "https://www.parsonsfield.org/1208/2025-Tax-Maps"
TAX_ROLL_URL = "https://www.parsonsfield.org/DocumentCenter/View/1736/Real-Estate-Commitment-Book-2026"
OUT_GRID = 1e-7
MIN_POLY_M2 = 25.0
AC_RE = re.compile(r"(\d{1,3}(?:[.,]\d{1,2})?)\s*A\.?\s?[CG0O]\.?\b", re.I)


def _extract_acres(text: str) -> float | None:
    u = text.upper().strip()
    m = AC_RE.search(u)
    if not m:
        return None
    raw = m.group(1).replace(",", ".")
    try:
        v = float(raw)
        if 0.01 <= v <= 1500.0:
            return v
    except ValueError:
        pass
    return None


def _lot_strip_tag(lot: str) -> str:
    """Strip common Parsonsfield tax-roll suffixes (-W, -COM, -TW, -E, -L) that are not printed on the map."""
    return re.sub(r"-(?:W|COM|TW|EX|E|L)$", "", lot.upper().strip())


def _polys(geom):
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom] if geom.area > 0 else []
    if geom.geom_type in ("MultiPolygon", "GeometryCollection"):
        return [g for g in geom.geoms if g.geom_type == "Polygon" and g.area > 0]
    return []


def _clean_mp(geom, min_part_m2: float = 10.0, min_hole_area: float = 2.0):
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = make_valid(geom)
    parts = [p for p in _polys(geom) if p.area >= min_part_m2]
    if not parts:
        return None
    # Strip tiny sliver interior holes (< min_hole_area) in UTM; pass min_hole_area=0.0 in degrees!
    cleaned_parts = []
    for p in parts:
        holes = [r for r in p.interiors if Polygon(r).area >= min_hole_area] if min_hole_area > 0 else list(p.interiors)
        cp = Polygon(p.exterior, holes)
        if not cp.is_valid:
            cp = make_valid(cp)
            cleaned_parts.extend([q for q in _polys(cp) if q.area >= min_part_m2])
        elif cp.area >= min_part_m2:
            cleaned_parts.append(cp)
    if not cleaned_parts:
        return None
    return cleaned_parts[0] if len(cleaned_parts) == 1 else MultiPolygon(cleaned_parts)


def _to_utm_rings(rings, tr):
    s = float(tr["scale_m_per_px"])
    R = np.asarray(tr["R"], float)
    t = np.asarray(tr["t"], float)
    out = []
    for ring in rings:
        pts = np.asarray(ring, float)
        pts_up = np.column_stack([pts[:, 0], -pts[:, 1]])
        utm = s * (pts_up @ R.T) + t
        out.append(utm)
    return out


def _px_to_utm(cx, cy, tr):
    s = float(tr["scale_m_per_px"])
    R = np.asarray(tr["R"], float)
    t = np.asarray(tr["t"], float)
    p = np.array([cx, -cy], float)
    q = s * (R @ p) + t
    return float(q[0]), float(q[1])


def _fuzzy_lot_match(raw_lot: str, lot_map: dict) -> list[dict]:
    """Exact canon_lot first; fallback single-char OCR confusion if UNIQUE."""
    ck = canon_lot(raw_lot)
    if ck in lot_map:
        return lot_map[ck]
    # Try common OCR single-character confusions
    swaps = {"8": "B", "B": "8", "0": "O", "O": "0", "5": "S", "S": "5",
             "1": "I", "I": "1", "6": "G", "2": "Z"}
    u = raw_lot.upper().strip()
    hits = {}
    for i, ch in enumerate(u):
        if ch in swaps:
            cand = u[:i] + swaps[ch] + u[i + 1:]
            cc = canon_lot(cand)
            if cc in lot_map:
                for rec in lot_map[cc]:
                    hits[rec["parcelid"]] = rec
    return list(hits.values()) if len(hits) == 1 else []


def _parse_map_urls():
    """Fetch per-sheet PDF URLs from 2025-Tax-Maps if cached JSON missing."""
    cache = os.path.join(C.REF_DIR, "sheet_urls.json")
    if os.path.exists(cache):
        return json.load(open(cache))
    return {}


def _poly_to_mpl_path(poly: Polygon) -> MplPath:
    verts = []
    codes = []
    for ring in [poly.exterior, *poly.interiors]:
        coords = np.asarray(ring.coords, float)
        if len(coords) < 3:
            continue
        verts.append(coords)
        c = np.full(len(coords), MplPath.LINETO, dtype=np.uint8)
        c[0] = MplPath.MOVETO
        c[-1] = MplPath.CLOSEPOLY
        codes.append(c)
    return MplPath(np.vstack(verts), np.concatenate(codes))


def _render_qa_png(final_feats, cousub_geo, e911_pts, tiger_roads, report, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(18, 10), dpi=140)

    def draw_boundary_and_roads(ax):
        cb = np.asarray(cousub_geo.exterior.coords)
        ax.plot(cb[:, 0], cb[:, 1], color="#d62728", linewidth=1.8, zorder=10, label="TIGER cousub")
        for rft in tiger_roads:
            g = shape(rft["geometry"])
            lines = g.geoms if g.geom_type == "MultiLineString" else [g]
            for ln in lines:
                c = np.asarray(ln.coords)
                ax.plot(c[:, 0], c[:, 1], color="#555555", linewidth=0.35, alpha=0.45, zorder=2)

    # Left: matched vs unmatched + holes rendered cleanly via PathPatch
    ax = axes[0]
    ax.set_title(
        f"Parsonsfield, ME — {report['n_parcels']} Parcels (2026 Roll)\n"
        f"Matched: {report['linked_accounts']}/{report['roll_total_accounts']} accts "
        f"({report['linked_value_pct']:.1f}% val) | Coverage: {report['acres_vs_aland_pct']:.1f}% ALAND",
        fontsize=11,
    )
    for ft in final_feats:
        g = shape(ft["geometry"])
        mt = ft["properties"].get("tax_roll_match", "unmatched")
        sheet = ft["properties"].get("sheet", "")
        if mt == "unmatched":
            fc = "#d9d9d9"
        elif sheet.startswith("U"):
            fc = "#ff9f1c"
        else:
            fc = "#4c9a2a"
        for p in _polys(g):
            path = _poly_to_mpl_path(p)
            ax.add_patch(PathPatch(path, facecolor=fc, edgecolor="#222222", linewidth=0.22, alpha=0.78, zorder=4))
    bx0, by0, bx1, by1 = cousub_geo.bounds
    pad_x = (bx1 - bx0) * 0.08
    pad_y = (by1 - by0) * 0.07
    draw_boundary_and_roads(ax)
    ax.set_xlim(bx0 - pad_x, bx1 + pad_x)
    ax.set_ylim(by0 - pad_y, by1 + pad_y)
    ax.set_aspect(1.0 / math.cos(math.radians(43.74)))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, linestyle=":", linewidth=0.4, alpha=0.5)

    # Legend patches
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor="#4c9a2a", edgecolor="#222", alpha=0.78, label="Rural matched (R1-R21)"),
        Patch(facecolor="#ff9f1c", edgecolor="#222", alpha=0.78, label="Urban matched (U1-U14)"),
        Patch(facecolor="#d9d9d9", edgecolor="#222", alpha=0.78, label="Unmatched polygon"),
        plt.Line2D([0], [0], color="#d62728", lw=1.8, label="TIGER cousub (56870)"),
    ], loc="lower left", fontsize=8.5)

    # Right: sheet precedence + E911 overlay
    ax = axes[1]
    ax.set_title(
        f"E911 Alignment & Sheet Precedence (Overlaps >1m²: {report['overlaps_gt_1m2']}, "
        f"Invalid: {report['invalid_geoms']})",
        fontsize=11,
    )
    cmap = plt.get_cmap("tab20")
    sheets = sorted({ft["properties"]["sheet"] for ft in final_feats})
    scol = {s: cmap(i % 20) for i, s in enumerate(sheets)}
    for ft in final_feats:
        g = shape(ft["geometry"])
        fc = scol[ft["properties"]["sheet"]]
        for p in _polys(g):
            ax.add_patch(PathPatch(_poly_to_mpl_path(p), facecolor=fc, edgecolor="#111111", linewidth=0.2, alpha=0.62, zorder=4))
    draw_boundary_and_roads(ax)
    if e911_pts:
        arr = np.asarray(e911_pts)
        ax.scatter(arr[:, 0], arr[:, 1], s=2.2, c="#0000cc", alpha=0.55, zorder=9, label="Maine E911 pts")
    ax.set_xlim(bx0 - pad_x, bx1 + pad_x)
    ax.set_ylim(by0 - pad_y, by1 + pad_y)
    ax.set_aspect(1.0 / math.cos(math.radians(43.74)))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, linestyle=":", linewidth=0.4, alpha=0.5)
    # Annotate sheet labels at sheet median centroid
    by_s_pts = defaultdict(list)
    for ft in final_feats:
        c = shape(ft["geometry"]).representative_point()
        by_s_pts[ft["properties"]["sheet"]].append((c.x, c.y))
    for s, pts in by_s_pts.items():
        if s.startswith("R"):
            mx = float(np.median([q[0] for q in pts]))
            my = float(np.median([q[1] for q in pts]))
            ax.text(mx, my, s, fontsize=7.5, fontweight="bold", ha="center", va="center",
                    color="#000", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.72), zorder=12)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote QA plot -> {out_path}")


def build():
    transforms = json.load(open(os.path.join(C.GEOREF_DIR, "transforms_v2.json")))
    roll = json.load(open(os.path.join(C.REF_DIR, "tax_roll_2026.json")))["records"]
    roll_summary = json.load(open(os.path.join(C.REF_DIR, "tax_roll_2026.json")))["summary"]
    e_idx = build_e911_index()
    sheet_urls = _parse_map_urls()

    cousub_utm = _clean_mp(G.load_cousub_utm())
    cousub_geo = G.load_cousub_geo()
    cousub_geod_m2 = G.geodesic_area_m2(cousub_geo)
    cousub_geod_ac = cousub_geod_m2 * G.ACRES_PER_M2
    aland_ac = C.ALAND_M2 * G.ACRES_PER_M2

    # Load waterbody polygons (lakes/ponds/river) so enclosed lakes (Long Pond, West Pond,
    # Randall Pond, etc.) are excluded from parcel output (never emitted as unmatched parcels).
    water_utms = []
    for wfn in ("lakes_4326.geojson", "tiger_hydro_polys_4326.geojson"):
        wp = os.path.join(C.REF_DIR, wfn)
        if os.path.exists(wp):
            for ft in json.load(open(wp)).get("features", []):
                try:
                    wg = G.to_utm(shape(ft["geometry"]))
                    if not wg.is_valid:
                        wg = make_valid(wg)
                    water_utms.extend([p for p in _polys(wg) if p.area > 5000.0])
                except Exception:
                    pass
    water_union = unary_union(water_utms) if water_utms else None
    if water_union is not None:
        print(f"Loaded {len(water_utms)} waterbody polygons ({water_union.area * G.ACRES_PER_M2:.1f} ac)")

    # Index roll records by sheet -> canon_lot, and build E911 list per sheet
    roll_by_pid = {r["parcelid"]: r for r in roll}
    roll_by_sheet_lot = defaultdict(lambda: defaultdict(list))
    e911_by_sheet = defaultdict(list)
    e911_all_lonlat = []
    for r in roll:
        ck = canon_lot(r["lot"])
        roll_by_sheet_lot[r["sheet"]][ck].append(r)
        stripped = canon_lot(_lot_strip_tag(r["lot"]))
        if stripped != ck:
            roll_by_sheet_lot[r["sheet"]][stripped].append(r)
        hit = lookup_e911(r.get("situs_addr") or "", e_idx)
        if hit:
            e911_by_sheet[r["sheet"]].append((r, hit[0], hit[1]))
    for ft in json.load(open(os.path.join(C.REF_DIR, "e911_addresses_4326.geojson")))["features"]:
        e911_all_lonlat.append(ft["geometry"]["coordinates"][:2])

    # Sort panels: U* FIRST (highest res), then R* ordered by best E911 fit
    def panel_order(item):
        pid, tr = item
        is_u = 0 if tr["sheet"].startswith("U") else 1
        return (is_u, -tr.get("n_inliers", 0), tr.get("rms_m", 9999.0), pid)

    solved = [(pid, tr) for pid, tr in transforms.items() if tr.get("method") != "unsolved"]
    solved.sort(key=panel_order)
    unsolved = [pid for pid, tr in transforms.items() if tr.get("method") == "unsolved"]
    print(f"Building from {len(solved)} solved panels (unsolved: {unsolved})")

    raw_items = []   # dicts before overlap subtraction
    for pid, tr in solved:
        sheet = tr["sheet"]
        poly_path = os.path.join(C.WORK_DIR, f"{pid}.polys_v2.json")
        ocr_path = os.path.join(C.WORK_DIR, f"{pid}.ocr.json")
        if not os.path.exists(poly_path):
            print(f"  SKIP {pid}: missing {poly_path}")
            continue
        pdata = json.load(open(poly_path))
        odata = json.load(open(ocr_path)) if os.path.exists(ocr_path) else {"tokens": []}
        s_val = float(tr["scale_m_per_px"])

        # Convert polygons to UTM
        p_geoms = []
        p_meta = []
        for p in pdata["parcels"]:
            rings_utm = _to_utm_rings(p["rings"], tr)
            try:
                pg = _clean_mp(Polygon(rings_utm[0], rings_utm[1:]), min_part_m2=MIN_POLY_M2)
            except Exception:
                continue
            if pg is None:
                continue
            p_geoms.append(pg)
            p_meta.append(p)
        if not p_geoms:
            continue

        # Prepare STRtree for token & E911 point-in-polygon matching on this panel
        tree = STRtree(p_geoms)
        lot_map = roll_by_sheet_lot[sheet]

        # Collect OCR lot candidates and acreage labels per polygon
        cand_lots = defaultdict(list)     # poly_idx -> [(rec, score, raw_lot)]
        cand_acres = defaultdict(list)    # poly_idx -> [float]
        cand_raw_lbl = defaultdict(list)
        for tok in odata["tokens"]:
            ux, uy = _px_to_utm(tok["cx"], tok["cy"], tr)
            pt = Point(ux, uy)
            hit_idx = None
            for k in tree.query(pt):
                if p_geoms[int(k)].contains(pt):
                    hit_idx = int(k)
                    break
            if hit_idx is None:
                continue
            ac = _extract_acres(tok["text"])
            if ac is not None:
                cand_acres[hit_idx].append(ac)
                # Also allow missing decimal dot on 4-digit rural acreages (e.g. '1023AC' -> 10.23)
                if ac >= 100.0 and "." not in tok["text"] and "," not in tok["text"]:
                    cand_acres[hit_idx].append(ac / 100.0)
            for raw_lot in extract_lot_candidates(tok["text"]):
                recs = _fuzzy_lot_match(raw_lot, lot_map)
                if recs:
                    for rec in recs:
                        cand_lots[hit_idx].append((rec, float(tok["score"]), raw_lot))
                    cand_raw_lbl[hit_idx].append(raw_lot)

        # E911 GPS points belonging to this sheet falling inside a polygon
        cand_e911 = defaultdict(list)     # poly_idx -> [(rec, dist_m)]
        for rec, ex, ey in e911_by_sheet[sheet]:
            pt = Point(ex, ey)
            for k in tree.query(pt):
                k = int(k)
                if p_geoms[k].contains(pt):
                    cand_e911[k].append((rec, 0.0))

        # Score candidate (poly_idx, parcelid) assignments cleanly
        # Priority: both OCR+E911 > OCR exact > E911 point-in-poly
        # Deduplicate within panel so each parcelid goes to its best-matching polygon!
        poly_assign = {}  # poly_idx -> (rec, match_method, raw_lbl)
        claimed_pids = {} # pid -> (poly_idx, score_tuple)

        scored_links = []
        for idx, pg in enumerate(p_geoms):
            geom_ac = pg.area * G.ACRES_PER_M2
            ocr_pids = {r["parcelid"]: (r, sc, rl) for r, sc, rl in cand_lots[idx]}
            e9_pids = {r["parcelid"]: r for r, _ in cand_e911[idx]}
            all_pids = set(ocr_pids) | set(e9_pids)
            for parcelid in all_pids:
                rec = roll_by_pid[parcelid]
                in_ocr = parcelid in ocr_pids
                in_e9 = parcelid in e9_pids
                tier = 3 if (in_ocr and in_e9) else (2 if in_ocr else 1)
                tac = rec.get("taxacres") or 0.0
                ratio = (geom_ac / tac) if tac > 0 else 1.0
                area_pen = -abs(math.log(max(ratio, 0.02))) if tac > 0 else -1.0
                ocr_sc = ocr_pids[parcelid][1] if in_ocr else 0.0
                rl = ocr_pids[parcelid][2] if in_ocr else None
                mtype = "ocr+e911" if (in_ocr and in_e9) else ("ocr_exact" if in_ocr else "e911_pip")
                scored_links.append(((tier, round(area_pen, 3), ocr_sc), idx, parcelid, mtype, rl))

        scored_links.sort(key=lambda x: x[0], reverse=True)
        used_idx = set()
        used_pid = set()
        for sc, idx, parcelid, mtype, rl in scored_links:
            if idx in used_idx or parcelid in used_pid:
                continue
            used_idx.add(idx)
            used_pid.add(parcelid)
            poly_assign[idx] = (roll_by_pid[parcelid], mtype, rl)

        # Tier 3: unmatched polygons with acreage label matching a single unmatched roll account (+-15%)
        unmatched_recs = [r for recs in lot_map.values() for r in recs if r["parcelid"] not in used_pid]
        # deduplicate unmatched_recs by parcelid (since stripped tags add aliases)
        seen_um = set()
        dedup_um = []
        for r in unmatched_recs:
            if r["parcelid"] not in seen_um:
                seen_um.add(r["parcelid"])
                dedup_um.append(r)
        unmatched_recs = dedup_um
        for idx, pg in enumerate(p_geoms):
            if idx in poly_assign or not cand_acres[idx]:
                continue
            geom_ac = pg.area * G.ACRES_PER_M2
            matched_ac = None
            for lab_ac in cand_acres[idx]:
                cands = [r for r in unmatched_recs if r["parcelid"] not in used_pid and (r.get("taxacres") or 0) > 0
                         and abs((r["taxacres"] - lab_ac) / r["taxacres"]) <= 0.12
                         and abs((geom_ac - r["taxacres"]) / r["taxacres"]) <= 0.40]
                if len(cands) == 1:
                    matched_ac = (cands[0], lab_ac)
                    break
            if matched_ac is not None:
                rec, lab_ac = matched_ac
                used_pid.add(rec["parcelid"])
                poly_assign[idx] = (rec, "acreage_match", f"{lab_ac} AC")

        # Tier 4: remaining E911 point slightly outside lot boundary (within 15m urban / 22m rural)
        near_tol = 15.0 if sheet.startswith("U") else 22.0
        for rec, ex, ey in e911_by_sheet[sheet]:
            if rec["parcelid"] in used_pid:
                continue
            pt = Point(ex, ey)
            best_k, best_d = None, near_tol
            for k in tree.query(pt.buffer(near_tol)):
                k = int(k)
                if k in used_idx:
                    continue
                d = p_geoms[k].distance(pt)
                if d < best_d:
                    best_d, best_k = d, k
            if best_k is not None:
                tac = rec.get("taxacres") or 0.0
                gac = p_geoms[best_k].area * G.ACRES_PER_M2
                # guard against snapping a house onto an absurdly tiny sliver or giant neighbor
                if tac <= 0 or (0.20 <= gac / tac <= 4.0):
                    used_idx.add(best_k)
                    used_pid.add(rec["parcelid"])
                    poly_assign[best_k] = (rec, "e911_near", None)

        for idx, pg in enumerate(p_geoms):
            rec, mtype, rl = poly_assign.get(idx, (None, "unmatched", None))
            ac_lbl = cand_acres[idx][0] if cand_acres[idx] else None
            # Exclude enclosed lakes/ponds (e.g., Long Pond, West Pond) when unmatched and >55% water
            if water_union is not None and rec is None and pg.area > 4000.0:
                if pg.intersection(water_union).area / pg.area > 0.55:
                    continue
            # Also exclude pure inset placeholder stubs (e.g. blank "U-12" / "U-13" cutout when empty)
            raw_items.append({
                "panel": pid,
                "sheet": sheet,
                "is_urban": sheet.startswith("U"),
                "geom_utm": pg,
                "rec": rec,
                "match_type": mtype,
                "label_raw": rl,
                "map_acres": ac_lbl,
                "e911_in_poly": [r["parcelid"] for r, _ in cand_e911[idx]],
            })

    # Measure raw containment before clipping
    raw_total_m2 = sum(it["geom_utm"].area for it in raw_items)
    raw_in_m2 = sum(it["geom_utm"].intersection(cousub_utm).area for it in raw_items)
    raw_containment_pct = (raw_in_m2 / raw_total_m2 * 100.0) if raw_total_m2 else 0.0

    # ---- Overlap elimination in precedence order (U* first, then best R*) ----
    # Also resolve duplicate parcelids across panels (keep highest-precedence match,
    # e.g., U-sheet lot beats R-sheet copy of the same lot!).
    claimed_global_pids = set()
    kept_utms = []
    final_items = []
    kept_tree_parts = []   # list of individual polygons for fast intersection checks

    # Use spatial chunks: index accepted geometries dynamically via batch per panel
    by_panel = defaultdict(list)
    for it in raw_items:
        by_panel[it["panel"]].append(it)

    accepted_geoms = []
    for pid, _tr in solved:
        panel_items = by_panel.get(pid, [])
        if not panel_items:
            continue
        # Subtract previously accepted panels' union (if any) in one fast STRtree query
        prev_tree = STRtree(accepted_geoms) if accepted_geoms else None
        panel_new_geoms = []
        for it in panel_items:
            g = it["geom_utm"].intersection(cousub_utm)
            g = _clean_mp(g, min_part_m2=MIN_POLY_M2)
            if g is None:
                continue
            if prev_tree is not None:
                hits = [accepted_geoms[int(j)] for j in prev_tree.query(g) if accepted_geoms[int(j)].intersects(g)]
                if hits:
                    u_prev = unary_union(hits)
                    g = _clean_mp(g.difference(u_prev), min_part_m2=MIN_POLY_M2)
                    if g is None:
                        continue
            # If parcelid already claimed by a higher-precedence sheet (e.g. U-sheet vs R-sheet),
            # drop duplicate attribution (keep geometry if substantial & distinct? Usually it's a remnant sliver)
            rec = it["rec"]
            if rec is not None and rec["parcelid"] in claimed_global_pids:
                # Re-check: if this remnant is tiny (< 25% of taxacres and < 200 m^2), skip
                if g.area < 200.0:
                    continue
                it = dict(it)
                it["rec"] = None
                it["match_type"] = "unmatched"
            elif rec is not None:
                claimed_global_pids.add(rec["parcelid"])

            it = dict(it)
            it["geom_utm"] = g
            final_items.append(it)
            panel_new_geoms.append(g)
        accepted_geoms.extend(panel_new_geoms)

    # ---- Snap to EPSG:4326 1e-7 deg grid (PRESERVE holes: min_hole_area=0.0 in deg!) ----
    # Drop tiny unmatched noise specks (< 160 m^2 ~ 0.04 ac) to keep parcel fabric clean
    snapped_items = []
    for it in final_items:
        if it["rec"] is None and it["geom_utm"].area < 160.0:
            continue
        geo = _clean_mp(shapely.set_precision(G.to_geo(it["geom_utm"]), OUT_GRID), min_part_m2=0.0, min_hole_area=0.0)
        if geo is None:
            continue
        if geo.geom_type == "Polygon":
            geo = MultiPolygon([geo])
        u = _clean_mp(G.to_utm(geo), min_part_m2=MIN_POLY_M2, min_hole_area=2.0)
        if u is None:
            continue
        it["geom_geo"] = geo
        it["geom_utm"] = u
        snapped_items.append(it)

    # Final iterative overlap sweep in UTM (preserving EPSG:4326 holes!) until 0 overlaps > 1 m^2
    total_trimmed = 0
    for sweep in range(4):
        u_geoms = [it["geom_utm"] for it in snapped_items]
        tree = STRtree(u_geoms)
        n_trimmed = 0
        for i in range(len(snapped_items)):
            gi = u_geoms[i]
            if gi.is_empty:
                continue
            for j in tree.query(gi):
                j = int(j)
                if j <= i:
                    continue
                gj = u_geoms[j]
                if gj.is_empty or not gi.intersects(gj):
                    continue
                inter = gi.intersection(gj)
                if inter.area > 0.5:
                    new_gj = _clean_mp(gj.difference(gi), min_part_m2=1.0, min_hole_area=2.0)
                    if new_gj is None:
                        u_geoms[j] = Polygon()
                    else:
                        ggeo = _clean_mp(shapely.set_precision(G.to_geo(new_gj), OUT_GRID), min_part_m2=0.0, min_hole_area=0.0)
                        if ggeo is None:
                            u_geoms[j] = Polygon()
                        else:
                            ggeo = MultiPolygon([ggeo]) if ggeo.geom_type == "Polygon" else ggeo
                            snapped_items[j]["geom_geo"] = ggeo
                            u_geoms[j] = _clean_mp(G.to_utm(ggeo), min_part_m2=1.0, min_hole_area=2.0) or Polygon()
                    n_trimmed += 1
        total_trimmed += n_trimmed
        snapped_items = [it for i, it in enumerate(snapped_items) if not u_geoms[i].is_empty and u_geoms[i].area >= MIN_POLY_M2]
        for i, it in enumerate(snapped_items):
            pass
        # re-sync geom_utm for next pass
        for it in snapped_items:
            it["geom_utm"] = _clean_mp(G.to_utm(it["geom_geo"]), min_part_m2=1.0, min_hole_area=2.0) or Polygon()
        if n_trimmed == 0:
            break
    print(f"Final overlap trim adjusted {total_trimmed} polygons in {sweep+1} pass(es); kept {len(snapped_items)}")

    # ---- Build output GeoJSONL features ----
    final_feats = []
    per_sheet = defaultdict(list)
    linked_accts = 0
    linked_val = 0
    linked_taxacres = 0.0
    unmatched_seq = Counter()

    for idx, it in enumerate(snapped_items, start=1):
        geo = it["geom_geo"]
        rec = it["rec"]
        sheet = it["sheet"]
        map_code = f"{sheet[0]}{int(sheet[1:]):02d}"
        calc_ac = round(G.geodesic_area_acres(geo), 4)
        src_url = sheet_urls.get(sheet, TAX_MAP_PAGE)

        if rec is not None:
            parcelid = rec["parcelid"]
            lot = rec["lot"]
            taxacres = rec.get("taxacres")
            ratio = round(calc_ac / taxacres, 3) if (taxacres and taxacres > 0) else None
            linked_accts += 1
            linked_val += rec["total_value"]
            linked_taxacres += taxacres or 0.0
            props = {
                "id": idx,
                "parcelid": parcelid,
                "map": rec["map"],
                "lot": lot,
                "lot_raw": it["label_raw"] or lot,
                "is_partial": False,
                "calcacres": calc_ac,
                "map_acres": it["map_acres"],
                "taxacres": taxacres,
                "area_ratio": ratio,
                "tax_roll_match": it["match_type"],
                "tax_account": rec["tax_account"],
                "map_lot_raw": rec["map_lot_raw"],
                "taxyear": TAX_YEAR,
                "owner": rec["owner"],
                "mailing_addr": rec["mailing_addr"],
                "owner_city": rec["owner_city"],
                "owner_state": rec["owner_state"],
                "owner_zip": rec["owner_zip"],
                "situs_addr": rec["situs_addr"],
                "land_value": rec["land_value"],
                "building_value": rec["building_value"],
                "exempt_value": rec["exempt_value"],
                "total_value": rec["total_value"],
                "tax_amount": rec["tax_amount"],
                "exemptions": rec["exemptions"],
                "deed_ref": rec["deed_ref"],
                "book": rec["book"],
                "page": rec["page"],
                "sale_date": rec["sale_date"],
                "secondary_accounts": None,
                "source_sheet": it["panel"],
                "sheet": sheet,
                "source_url": src_url,
                "tax_roll_url": TAX_ROLL_URL,
                "note": None,
            }
        else:
            unmatched_seq[sheet] += 1
            props = {
                "id": idx,
                "parcelid": f"{map_code}-U{unmatched_seq[sheet]:03d}",
                "map": map_code,
                "lot": None,
                "lot_raw": it["label_raw"],
                "is_partial": False,
                "calcacres": calc_ac,
                "map_acres": it["map_acres"],
                "taxacres": None,
                "area_ratio": None,
                "tax_roll_match": "unmatched",
                "tax_account": None,
                "map_lot_raw": None,
                "taxyear": TAX_YEAR,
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
                "source_sheet": it["panel"],
                "sheet": sheet,
                "source_url": src_url,
                "tax_roll_url": TAX_ROLL_URL,
                "note": "Digitized polygon not matched to a 2026 commitment account",
            }
        ft = {"type": "Feature", "geometry": mapping(geo), "properties": props}
        final_feats.append(ft)
        per_sheet[sheet].append(ft)

    G.write_geojsonl(final_feats, os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    for s, fs in per_sheet.items():
        G.write_geojsonl(fs, os.path.join(C.OUTPUT_DIR, f"parcels_{s}.geojsonl"))
    json.dump({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": "Parsonsfield", "cousubfp": C.COUSUBFP},
         "geometry": mapping(G.to_geo(cousub_utm))}]},
        open(os.path.join(C.OUTPUT_DIR, "parsonsfield_boundary.geojson"), "w"))

    # ---- Independent Validation ----
    f_utms = [G.to_utm(shape(ft["geometry"])) for ft in final_feats]
    f_geos = [shape(ft["geometry"]) for ft in final_feats]
    n_invalid = sum(1 for g in f_geos if not g.is_valid)
    t_final = STRtree(f_utms)
    ov_pairs = 0
    ov_area = 0.0
    for i, gi in enumerate(f_utms):
        for j in t_final.query(gi):
            j = int(j)
            if j <= i:
                continue
            inter = gi.intersection(f_utms[j])
            if not inter.is_empty and inter.area > 1.0:
                ov_pairs += 1
                ov_area += inter.area

    total_geod_ac = sum(ft["properties"]["calcacres"] for ft in final_feats)
    clip_in_m2 = sum(g.intersection(cousub_utm).area for g in f_utms)
    clip_tot_m2 = sum(g.area for g in f_utms)
    clip_contain_pct = clip_in_m2 / clip_tot_m2 * 100.0 if clip_tot_m2 else 0.0
    union_in = unary_union(f_utms).intersection(cousub_utm)
    cov_pct = union_in.area / cousub_utm.area * 100.0

    # Area ratio median across matched parcels with taxacres >= 0.1
    ratios = [ft["properties"]["area_ratio"] for ft in final_feats
              if ft["properties"]["area_ratio"] is not None and (ft["properties"]["taxacres"] or 0) >= 0.1]

    roll_total_val = roll_summary["computed_totals"]["total_value"]
    roll_total_accts = roll_summary["n_accounts"]
    dup_pids = {k: v for k, v in Counter(ft["properties"]["parcelid"] for ft in final_feats).items() if v > 1}

    report = {
        "cousub_geoid": C.GEOID,
        "cousub_area_m2": round(cousub_geod_m2, 2),
        "cousub_area_acres": round(cousub_geod_ac, 1),
        "tiger_aland_acres": round(aland_ac, 1),
        "n_parcels": len(final_feats),
        "n_unmatched_polygons": len(final_feats) - linked_accts,
        "digitized_area_acres_geodesic": round(total_geod_ac, 1),
        "acres_vs_aland_pct": round(total_geod_ac / aland_ac * 100.0, 2),
        "coverage_pct_of_cousub": round(cov_pct, 2),
        "containment_raw_pct": round(raw_containment_pct, 2),
        "containment_clipped_pct": round(clip_contain_pct, 2),
        "overlaps_gt_1m2": ov_pairs,
        "overlap_area_m2": round(ov_area, 2),
        "invalid_geoms": n_invalid,
        "duplicate_parcelids": dup_pids,
        "tax_year": TAX_YEAR,
        "roll_total_accounts": roll_total_accts,
        "roll_total_value": roll_total_val,
        "roll_reconciled": roll_summary["reconciled"],
        "linked_accounts": linked_accts,
        "linked_accounts_pct": round(linked_accts / roll_total_accts * 100.0, 2),
        "linked_value": linked_val,
        "linked_value_pct": round(linked_val / roll_total_val * 100.0, 2),
        "linked_taxacres": round(linked_taxacres, 1),
        "area_ratio_median": round(float(np.median(ratios)), 3) if ratios else None,
        "area_ratio_within_25pct": round(float(np.mean([abs(r - 1.0) <= 0.25 for r in ratios])) * 100.0, 1) if ratios else None,
        "match_breakdown": dict(Counter(ft["properties"]["tax_roll_match"] for ft in final_feats)),
        "solved_panels": len(solved),
        "unsolved_panels": unsolved,
    }
    json.dump(report, open(os.path.join(C.QA_DIR, "validation_report.json"), "w"), indent=2)
    print("\n=== VALIDATION REPORT ===")
    print(json.dumps(report, indent=2))

    # Render QA plot
    roads_path = os.path.join(C.REF_DIR, "tiger_roads_4326.geojson")
    tiger_roads = json.load(open(roads_path))["features"] if os.path.exists(roads_path) else []
    _render_qa_png(
        final_feats, cousub_geo, e911_all_lonlat, tiger_roads, report,
        os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png"),
    )


if __name__ == "__main__":
    build()
