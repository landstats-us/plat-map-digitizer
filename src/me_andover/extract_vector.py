"""Stage 2: Pure-vector TaxPar polygon, TieBar, and ArialMT label extraction
from Andover's April 1, 2026 ArcMap GeoPDF sheets (001..017) with IndexMap
fallback solely for giant parcels clipped by every single detail-sheet frame.

Zero rasterization for geometry, zero OCR — 100% vector precision!
(Low-DPI pixel sampling is used ONLY to distinguish unshaded active sheet
parcels from uniform light-gray (225,225,225) neighboring-map masks.)
"""
from __future__ import annotations
import json
import os
import re
import numpy as np
import pymupdf
from shapely import STRtree
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, mapping
from shapely.ops import unary_union
import config as C
import geo_utils as G
from parse_tax_roll import canonical_map_lot, normalize_lot_label

_RE_AC = re.compile(r"^([\d,]+(?:\.\d+)?)\s*Ac\.?$", re.I)
_RE_AC_ANY = re.compile(r"([\d,]+(?:\.\d+)?)\s*Ac\.?$", re.I)
_RE_LOT = re.compile(r"^[0-9]+(?:-[A-Za-z0-9]+)*[A-Za-z]?$|^L\d+[A-Za-z0-9-]*$", re.I)


def _extract_outline_utm(georef: dict) -> Polygon:
    doc = pymupdf.open(C.INDEX_PDF)
    ci = georef["index"]["pt_to_utm"]
    pts = []
    for d in doc[0].get_drawings():
        if d.get("layer") == "14153_METWP24_Andover_Outline_SP":
            cur = []
            for it in d["items"]:
                if it[0] == "l":
                    if not cur:
                        cur.append((it[1].x, it[1].y))
                    cur.append((it[2].x, it[2].y))
            if len(cur) > len(pts):
                pts = cur
    doc.close()
    arr = G.apply_affine(pts, ci)
    poly = Polygon(arr).buffer(0)
    return poly


def _drawing_to_rings_pt(d: dict) -> list[list[tuple[float, float]]]:
    rings: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []

    def add(x: float, y: float):
        if not cur or np.hypot(x - cur[-1][0], y - cur[-1][1]) > 1e-4:
            cur.append((x, y))

    for it in d["items"]:
        op = it[0]
        if op == "l":
            p1, p2 = it[1], it[2]
            if cur and np.hypot(p1.x - cur[-1][0], p1.y - cur[-1][1]) > 0.25:
                if len(cur) >= 2:
                    rings.append(cur)
                cur = []
            add(p1.x, p1.y)
            add(p2.x, p2.y)
        elif op == "c":
            p0, p1, p2, p3 = it[1], it[2], it[3], it[4]
            if cur and np.hypot(p0.x - cur[-1][0], p0.y - cur[-1][1]) > 0.25:
                if len(cur) >= 2:
                    rings.append(cur)
                cur = []
            for t in np.linspace(0.0, 1.0, 9):
                mt = 1.0 - t
                add(
                    mt ** 3 * p0.x + 3 * mt ** 2 * t * p1.x + 3 * mt * t ** 2 * p2.x + t ** 3 * p3.x,
                    mt ** 3 * p0.y + 3 * mt ** 2 * t * p1.y + 3 * mt * t ** 2 * p2.y + t ** 3 * p3.y,
                )
        elif op == "qu":
            if len(cur) >= 2:
                rings.append(cur)
                cur = []
            q = it[1]
            rings.append([(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y), (q.ul.x, q.ul.y)])
        elif op == "re":
            if len(cur) >= 2:
                rings.append(cur)
                cur = []
            r = it[1]
            rings.append([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1), (r.x0, r.y0)])
    if len(cur) >= 2:
        rings.append(cur)
    return rings


def _stitch_open_rings_pt(open_rings: list[list[tuple[float, float]]], tol_pt: float = 0.5) -> list[list[tuple[float, float]]]:
    """Stitch ArcMap 1024-vertex-split open path segments back into closed rings."""
    if not open_rings:
        return []
    pool = [list(r) for r in open_rings]
    closed = []
    changed = True
    while changed and pool:
        changed = False
        base = pool.pop(0)
        while np.hypot(base[0][0] - base[-1][0], base[0][1] - base[-1][1]) > tol_pt:
            matched = False
            for i, cand in enumerate(pool):
                if np.hypot(base[-1][0] - cand[0][0], base[-1][1] - cand[0][1]) <= tol_pt:
                    base.extend(cand[1:])
                    pool.pop(i)
                    matched = True
                    changed = True
                    break
                if np.hypot(base[-1][0] - cand[-1][0], base[-1][1] - cand[-1][1]) <= tol_pt:
                    base.extend(reversed(cand[:-1]))
                    pool.pop(i)
                    matched = True
                    changed = True
                    break
                if np.hypot(base[0][0] - cand[-1][0], base[0][1] - cand[-1][1]) <= tol_pt:
                    base = cand[:-1] + base
                    pool.pop(i)
                    matched = True
                    changed = True
                    break
                if np.hypot(base[0][0] - cand[0][0], base[0][1] - cand[0][1]) <= tol_pt:
                    base = list(reversed(cand[1:])) + base
                    pool.pop(i)
                    matched = True
                    changed = True
                    break
            if not matched:
                break
        if np.hypot(base[0][0] - base[-1][0], base[0][1] - base[-1][1]) <= tol_pt:
            closed.append(base)
    return closed


def _rings_to_multipoly_utm(rings_pt: list[list[tuple[float, float]]], coeff: list) -> MultiPolygon | None:
    polys = []
    for r in rings_pt:
        if len(r) < 3:
            continue
        a = G.apply_affine(r, coeff)
        if np.hypot(a[0, 0] - a[-1, 0], a[0, 1] - a[-1, 1]) > 1.0:
            continue
        if len(a) < 4:
            a = np.vstack([a, a[0]])
        g = Polygon(a)
        if not g.is_valid:
            g = g.buffer(0)
        mp = G.to_multipolygon(g)
        if mp:
            polys.extend(mp.geoms)
    if not polys:
        return None
    polys.sort(key=lambda x: -x.area)
    acc = polys[0]
    for g in polys[1:]:
        acc = acc.symmetric_difference(g)
    return G.to_multipolygon(acc.buffer(0))


def _extract_closed_taxpar(pdf_path: str, tr: dict, check_active: bool = False) -> tuple[list[dict], int]:
    """Return list of closed direct TaxPar MultiPolygons in UTM + count of still-open drawings."""
    doc = pymupdf.open(pdf_path)
    p = doc[0]
    W, H = float(p.rect.width), float(p.rect.height)
    bb = tr["bbox_pdf"]
    fx0, fx1 = min(bb[0], bb[2]), max(bb[0], bb[2])
    fy0, fy1 = H - max(bb[1], bb[3]), H - min(bb[1], bb[3])
    coeff = tr["pt_to_utm"]
    inv = tr["utm_to_pt"]

    arr = None
    sx = sy = 1.0
    if check_active:
        pix = p.get_pixmap(dpi=24)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
        sx, sy = pix.width / W, pix.height / H

    def is_poly_active(mp: MultiPolygon) -> tuple[bool, float]:
        if arr is None:
            return True, 1.0
        # Sample up to 9 interior points across the largest part (avoid black text/lines)
        part = max(mp.geoms, key=lambda g: g.area)
        pts = [part.representative_point()]
        minx, miny, maxx, maxy = part.bounds
        for fx in (0.25, 0.5, 0.75):
            for fy in (0.25, 0.5, 0.75):
                cp = Point(minx + fx * (maxx - minx), miny + fy * (maxy - miny))
                if part.contains(cp):
                    pts.append(cp)
        n_act = 0
        n_gray = 0
        for pt in pts:
            px, py = G.apply_affine([[pt.x, pt.y]], inv)[0]
            if px < fx0 - 1 or px > fx1 + 1 or py < fy0 - 1 or py > fy1 + 1:
                continue
            ix, iy = int(px * sx), int(py * sy)
            win = arr[max(0, iy - 3):iy + 4, max(0, ix - 3):ix + 4].reshape(-1, 3)
            if win.size == 0:
                continue
            mc = win.mean(axis=1)
            sat = win.max(axis=1) - win.min(axis=1)
            n_gray += int(np.sum((mc >= 210) & (mc <= 236) & (sat <= 8)))
            n_act += int(np.sum((mc >= 242) | ((sat > 15) & (mc > 120))))
        tot = n_act + n_gray
        if tot == 0:
            return False, 0.0
        frac = n_act / tot
        return frac >= 0.5, frac

    # Collect per-drawing rings; also stitch open rings across consecutive >1024-vertex ArcMap chunks!
    recs = []
    open_pool = []
    for d in p.get_drawings():
        if d.get("layer") != "TaxPar":
            continue
        rings = _drawing_to_rings_pt(d)
        closed_rings = []
        for r in rings:
            if np.hypot(r[0][0] - r[-1][0], r[0][1] - r[-1][1]) <= 0.5:
                closed_rings.append(r)
            else:
                open_pool.append(r)
        if closed_rings:
            mp = _rings_to_multipoly_utm(closed_rings, coeff)
            if mp and mp.area >= 40.0:
                act, frac = is_poly_active(mp)
                recs.append({"geom": mp, "is_active": act, "active_frac": round(frac, 3), "m_per_pt": tr["m_per_pt"], "has_open_sibling": False})

    # Stitch any ArcMap 1024-vertex-split open rings (interior splits, not frame clips)
    stitched = _stitch_open_rings_pt(open_pool, tol_pt=0.5)
    n_still_open = max(0, len(open_pool) - sum(1 for _ in stitched) * 2)  # approximate
    if stitched:
        for r in stitched:
            mp = _rings_to_multipoly_utm([r], coeff)
            if mp and mp.area >= 40.0:
                act, frac = is_poly_active(mp)
                recs.append({"geom": mp, "is_active": act, "active_frac": round(frac, 3), "m_per_pt": tr["m_per_pt"], "stitched": True})

    # Better count of truly unclosed endpoints away from sheet frame
    still_open_interior = 0
    for r in open_pool:
        d0 = min(abs(r[0][0] - fx0), abs(r[0][0] - fx1), abs(r[0][1] - fy0), abs(r[0][1] - fy1))
        d1 = min(abs(r[-1][0] - fx0), abs(r[-1][0] - fx1), abs(r[-1][1] - fy0), abs(r[-1][1] - fy1))
        if d0 >= 5.0 or d1 >= 5.0:
            still_open_interior += 1
    doc.close()
    return recs, still_open_interior


def _extract_tiebars_utm(pdf_path: str, tr: dict) -> list[tuple[Point, Point]]:
    """Extract TieBars arrow segments connecting multi-part parcel pieces.

    ArcMap renders each TieBar as a zigzag Z/S-like double-headed hook with two
    opposite tips. Return the two farthest vertices of each TieBar drawing path.
    """
    doc = pymupdf.open(pdf_path)
    coeff = tr["pt_to_utm"]
    out = []
    for d in doc[0].get_drawings():
        if d.get("layer") != "TieBars":
            continue
        pts = []
        for it in d["items"]:
            if it[0] == "l":
                pts.append((it[1].x, it[1].y))
                pts.append((it[2].x, it[2].y))
        if len(pts) < 2:
            continue
        arr = G.apply_affine(pts, coeff)
        # Farthest pair of vertices = the two ends pointing into the two parcel parts
        best_d = 0.0
        best_pair = None
        for i in range(len(arr)):
            for j in range(i + 1, len(arr)):
                dist = float(np.hypot(arr[i, 0] - arr[j, 0], arr[i, 1] - arr[j, 1]))
                if dist > best_d:
                    best_d = dist
                    best_pair = (Point(float(arr[i, 0]), float(arr[i, 1])), Point(float(arr[j, 0]), float(arr[j, 1])))
        if best_pair and 3.0 <= best_d <= 350.0:
            out.append(best_pair)
    doc.close()
    return out


def _extract_sheet_labels_utm(sheet: str, tr: dict) -> list[dict]:
    """Extract paired (lot, map_acres) labels from ArialMT vector spans on a detail sheet."""
    doc = pymupdf.open(C.SHEETS[sheet]["pdf"])
    p = doc[0]
    W, H = float(p.rect.width), float(p.rect.height)
    bb = tr["bbox_pdf"]
    fx0, fx1 = min(bb[0], bb[2]), max(bb[0], bb[2])
    fy0, fy1 = H - max(bb[1], bb[3]), H - min(bb[1], bb[3])
    coeff = tr["pt_to_utm"]
    m_per_pt = tr["m_per_pt"]

    # Check white-vs-gray active pixel mask (low DPI) so grayed-out neighboring-map labels are flagged!
    pix = p.get_pixmap(dpi=24)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
    sx, sy = pix.width / W, pix.height / H

    def _is_lbl_active(cx: float, cy: float) -> bool:
        ix, iy = int(cx * sx), int(cy * sy)
        win = arr[max(0, iy - 6):iy + 7, max(0, ix - 6):ix + 7].reshape(-1, 3)
        if win.size == 0:
            return True
        mc = win.mean(axis=1)
        sat = win.max(axis=1) - win.min(axis=1)
        n_gray = int(np.sum((mc >= 210) & (mc <= 236) & (sat <= 8)))
        n_act = int(np.sum((mc >= 242) | ((sat > 15) & (mc > 120))))
        # Only reject if clearly on the uniform (225,225,225) neighboring-map gray mask
        return not (n_gray >= max(10, n_act * 2))

    # Map-sheet neighbor annotations + block-grouped spans for accurate lot<->Ac pairing
    ac_spans = []
    lot_spans = []
    for bi, b in enumerate(p.get_text("dict")["blocks"]):
        if "lines" not in b:
            continue
        for ln in b["lines"]:
            for sp in ln["spans"]:
                t = sp["text"].replace("\u00a0", " ").strip()
                if not t:
                    continue
                x0, y0, x1, y1 = sp["bbox"]
                cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                if cy > fy1 - 2 or cy < fy0 - 15 or cx < fx0 - 10 or cx > fx1 + 10:
                    continue
                if sp["font"] != "ArialMT" or not (5.0 <= sp["size"] <= 12.0):
                    continue
                if t.upper() in ("UNKNOWN", "MAP", "FEET", "UPDATES", "CEMETERY", "UNK"):
                    continue
                ux, uy = G.apply_affine([[cx, cy]], coeff)[0]
                rec = {
                    "text": t,
                    "size": float(sp["size"]),
                    "px": cx, "py": cy,
                    "x": float(ux), "y": float(uy),
                    "block_idx": bi,
                    "is_active_lbl": _is_lbl_active(cx, cy),
                }
                m_ac = _RE_AC.match(t)
                if m_ac:
                    ac_spans.append({**rec, "acres": float(m_ac.group(1).replace(",", ""))})
                    continue
                m_combo = re.match(r"^(\S+)\s+([\d,]+(?:\.\d+)?)\s*Ac\.?$", t, re.I)
                if m_combo:
                    lot_spans.append({**rec, "lot_raw": m_combo.group(1), "raw_orig": t, "paired_ac": float(m_combo.group(2).replace(",", ""))})
                    continue
                if len(t) == 1 and not t.isdigit():
                    continue
                t_clean = re.sub(r"\s*-\s*MH\b", "", t, flags=re.I).strip()
                t_clean = re.sub(r"\s+MH\b", "", t_clean, flags=re.I).strip()
                t_clean = re.sub(r"\s*CEM\b", "", t_clean, flags=re.I).strip()
                t_clean = t_clean.rstrip("-")
                if _RE_LOT.match(t_clean):
                    lot_spans.append({**rec, "lot_raw": t_clean, "raw_orig": t, "paired_ac": None})
    doc.close()

    # Pair each lot span with its acreage span: SAME text block first, then nearest <= 25 pt!
    used_ac = set()
    max_pair_m = 25.0 * m_per_pt
    lot_ac = {}
    cands = []
    for li, lsp in enumerate(lot_spans):
        if lsp.get("paired_ac") is not None:
            continue
        for ai, asp in enumerate(ac_spans):
            same_blk = lsp["block_idx"] == asp["block_idx"]
            d = float(np.hypot(lsp["x"] - asp["x"], lsp["y"] - asp["y"]))
            if same_blk and d <= 45.0 * m_per_pt:
                cands.append((0, d, li, ai))
            elif d <= max_pair_m:
                cands.append((1, d, li, ai))
    cands.sort()
    for _, d, li, ai in cands:
        if li in lot_ac or ai in used_ac:
            continue
        lot_ac[li] = ac_spans[ai]["acres"]
        used_ac.add(ai)

    labels = []
    for li, lsp in enumerate(lot_spans):
        lot_norm = normalize_lot_label(lsp["lot_raw"])
        ck = canonical_map_lot(sheet, lot_norm)
        map_ac = lsp.get("paired_ac") if lsp.get("paired_ac") is not None else lot_ac.get(li)
        labels.append({
            "sheet": sheet,
            "lot_raw": lsp.get("raw_orig", lsp["lot_raw"]),
            "lot": lot_norm,
            "canonical_key": ck,
            "map_acres": map_ac,
            "x": lsp["x"],
            "y": lsp["y"],
            "size": round(lsp["size"], 2),
            "is_active_lbl": lsp["is_active_lbl"],
        })
    return labels


def _iou(a, b) -> float:
    inter = a.intersection(b).area
    if inter <= 0:
        return 0.0
    return inter / max(1e-6, a.area + b.area - inter)


def _dedup_and_merge_geometry_bank(georef: dict, outline_utm: Polygon) -> list[dict]:
    """Build town-wide direct TaxPar polygon bank from sheets 001..017 (highest-precision
    active polygons win), plus IndexMap fallback strictly for giant parcels clipped by
    every detail-sheet frame."""
    all_candidates = []
    for s in C.ALL_SHEETS:
        recs, n_open_int = _extract_closed_taxpar(C.SHEETS[s]["pdf"], georef[s], check_active=True)
        n_act = sum(1 for r in recs if r["is_active"])
        act_ac = sum(r["geom"].area for r in recs if r["is_active"]) * C.ACRES_PER_M2
        print(
            f"  sheet {s}: closed={len(recs):3d}  active={n_act:3d} ({act_ac:7.1f} ac)  "
            f"open_interior={n_open_int}",
            flush=True,
        )
        for r in recs:
            r["src_sheet"] = s
            all_candidates.append(r)

    # Sort: active FIRST, then finest scale (smallest m_per_pt — 016/017 win over 011!), then largest area
    all_candidates.sort(key=lambda r: (0 if r["is_active"] else 1, r["m_per_pt"], -r["geom"].area))

    bank = []
    bank_geoms = []
    bank_tree = None
    # Process active sheets first in batches so STRtree stays fast
    for is_active_pass in (True, False):
        pass_cands = [r for r in all_candidates if r["is_active"] == is_active_pass]
        for r in pass_cands:
            g = r["geom"]
            # Clip very slightly outside outline only when parcel protrudes > 2m? Keep original unless way outside.
            if not g.intersects(outline_utm.buffer(2.0)):
                continue
            dup = False
            if bank_geoms:
                if bank_tree is None or len(bank_geoms) % 50 == 0:
                    bank_tree = STRtree(bank_geoms)
                for j in bank_tree.query(g):
                    bg = bank_geoms[j]
                    if _iou(g, bg) >= 0.85:
                        dup = True
                        break
                    # Also skip gray candidate already >= 90% covered by active bank!
                    if not is_active_pass and g.intersection(bg).area / g.area >= 0.90:
                        dup = True
                        break
            if not dup:
                # Only keep gray neighbor polygons if they aren't already covered by active bank
                if not is_active_pass:
                    continue  # skip gray duplicates unless needed — IndexMap handles giant clipped lots cleanly!
                bank.append({
                    "geom": g,
                    "src_sheet": r["src_sheet"],
                    "source": f"sheet_{r['src_sheet']}",
                    "m_per_pt": r["m_per_pt"],
                    "is_active": True,
                })
                bank_geoms.append(g)
                bank_tree = STRtree(bank_geoms)

    print(f"Active closed detail-sheet bank: {len(bank)} polygons, {sum(b['geom'].area for b in bank)*C.ACRES_PER_M2:,.1f} ac", flush=True)

    # Now load IndexMap stitched closed TaxPar polygons solely for giant/frame-clipped parcels
    idx_recs, idx_open_int = _extract_closed_taxpar(C.INDEX_PDF, georef["index"], check_active=False)
    print(f"IndexMap stitched closed TaxPar: {len(idx_recs)} polygons, {sum(r['geom'].area for r in idx_recs)*C.ACRES_PER_M2:,.1f} ac (open_int={idx_open_int})", flush=True)

    bank_union = unary_union(bank_geoms).buffer(0)
    n_fb = 0
    fb_ac = 0.0
    for r in sorted(idx_recs, key=lambda x: -x["geom"].area):
        g = r["geom"]
        if not g.intersects(outline_utm.buffer(2.0)):
            continue
        diff = g.difference(bank_union)
        if diff.is_empty:
            continue
        # Check if this IndexMap polygon represents an uncaptured parcel (or giant frame-clipped piece)
        cov_frac = (g.area - diff.area) / g.area
        # If >= 85% covered by detail sheets, skip (avoid stale IndexMap sliver differences like 002-007-D / 005-006!)
        # Wait: what if a giant 5,395 ac parcel had 300 ac of small cut-outs captured by detail sheets?
        # Keep ONLY pieces >= 0.5 ac (2000 m2) OR uncaptured polygons where cov_frac < 0.25 and area >= 40 m2!
        mp = G.to_multipolygon(diff.buffer(0))
        if not mp:
            continue
        keep_parts = []
        for part in mp.geoms:
            if cov_frac < 0.25 and part.area >= 40.0:
                keep_parts.append(part)
            elif part.area >= 2000.0:  # >= 0.5 ac uncovered piece of a frame-clipped giant lot
                keep_parts.append(part)
        if keep_parts:
            fg = MultiPolygon(keep_parts)
            bank.append({
                "geom": fg,
                "src_sheet": None,
                "source": "indexmap_fallback",
                "m_per_pt": georef["index"]["m_per_pt"],
                "is_active": False,
                "orig_idx_area_ac": round(g.area * C.ACRES_PER_M2, 2),
                "cov_frac": round(cov_frac, 3),
            })
            n_fb += 1
            fb_ac += fg.area * C.ACRES_PER_M2
            bank_union = bank_union.union(fg).buffer(0)
            print(
                f"  IndexMap fallback #{n_fb}: orig={g.area*C.ACRES_PER_M2:7.1f} ac  "
                f"kept={fg.area*C.ACRES_PER_M2:7.1f} ac  cov_by_detail={cov_frac:.2f}  parts={len(keep_parts)}",
                flush=True,
            )

    print(f"Total bank after {n_fb} IndexMap fallbacks (+{fb_ac:,.1f} ac): {len(bank)} polygons, {sum(b['geom'].area for b in bank)*C.ACRES_PER_M2:,.1f} ac", flush=True)
    return bank


def main():
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    outline_path = os.path.join(C.WORK_DIR, "town_outline_utm.json")
    bank_path = os.path.join(C.WORK_DIR, "taxpar_bank.json")
    if os.path.exists(outline_path) and os.path.exists(bank_path) and "--rebuild-bank" not in os.sys.argv:
        outline_utm = shape(json.load(open(outline_path))).buffer(0)
        raw_bank = json.load(open(bank_path))
        bank = [{**b, "geom": G.to_multipolygon(shape(b["geometry_utm"]).buffer(0))} for b in raw_bank]
        print(f"Loaded cached bank ({len(bank)} polys, outline {outline_utm.area*C.ACRES_PER_M2:,.2f} ac)", flush=True)
    else:
        outline_utm = _extract_outline_utm(georef)
        print(f"Outline (IndexMap Outline_SP): {outline_utm.area * C.ACRES_PER_M2:,.2f} ac", flush=True)
        with open(outline_path, "w") as f:
            json.dump(mapping(outline_utm), f)
        bank = _dedup_and_merge_geometry_bank(georef, outline_utm)
        with open(bank_path, "w") as f:
            json.dump([{**{k: v for k, v in b.items() if k != "geom"}, "geometry_utm": mapping(b["geom"])} for b in bank], f)

    # Load tax roll keys (both exact and loose!) if available
    known_keys = set()
    known_loose = {}
    roll_ac_by_key = {}
    if os.path.exists(C.TAX_ROLL_JSON):
        tr_data = json.load(open(C.TAX_ROLL_JSON))
        for rec in tr_data["records"]:
            if not rec["is_utility"] and not rec["is_on_leased"]:
                ck = rec["canonical_key"]
                lk = rec["loose_key"]
                known_keys.add(ck)
                known_loose[lk] = ck
                if rec.get("taxacres") is not None:
                    roll_ac_by_key[ck] = rec["taxacres"]
        print(f"Loaded {len(known_keys)} known parcel keys from tax_roll_2026.json", flush=True)

    # Extract all labels & TieBars across 001..017
    all_labels = []
    all_tiebars = []
    for s in C.ALL_SHEETS:
        lbls = _extract_sheet_labels_utm(s, georef[s])
        tbs = _extract_tiebars_utm(C.SHEETS[s]["pdf"], georef[s])
        all_labels.extend(lbls)
        for p1, p2 in tbs:
            all_tiebars.append((s, p1, p2))
    print(f"Extracted {len(all_labels)} raw label candidates and {len(all_tiebars)} TieBars across 17 sheets", flush=True)

    # Keep only labels matching a known tax-roll key OR lying on their owning sheet's active polygon
    # Wait: deduplicate cross-sheet repeated labels (same canonical_key within 15m -> keep highest-scale sheet!)
    bank_geoms = [b["geom"] for b in bank]
    tree = STRtree(bank_geoms)

    # Filter labels: prioritize labels whose canonical_key exists in known_keys (if known_keys loaded)
    # and prefer labels from the sheet that matches the bank polygon's src_sheet!
    assigned = [[] for _ in bank]  # list of label dicts per bank polygon
    used_lbl_keys = set()

    # Pre-filter duplicate labels on neighboring sheets: if sheet s shows grayed-out label for map s' != s,
    # sheet s' will have the SAME (canonical_key) label in its active region!
    # We tag each label with `poly_idx` containing it.
    lbl_hits = []
    for li, lb in enumerate(all_labels):
        # Drop labels clearly sitting on the gray (225,225,225) neighboring-map mask!
        if not lb.get("is_active_lbl", True):
            continue
        pt = Point(lb["x"], lb["y"])
        # Smallest containing polygon wins (avoids nested lot inside giant parent lot)
        hits = [int(j) for j in tree.query(pt) if bank_geoms[j].contains(pt)]
        hits.sort(key=lambda j: bank_geoms[j].area)
        poly_idx = hits[0] if hits else None
        ck = lb["canonical_key"]
        lk = re.sub(r"[^A-Z0-9]", "", ck.upper())
        # Resolve exact or loose match into tax roll
        resolved_ck = ck if ck in known_keys else known_loose.get(lk)
        in_roll = (resolved_ck is not None) if known_keys else True
        if resolved_ck is not None:
            lb = {**lb, "canonical_key": resolved_ck}
        same_sheet = (poly_idx is not None and bank[poly_idx]["src_sheet"] == lb["sheet"])
        is_fb = (poly_idx is not None and bank[poly_idx]["source"] == "indexmap_fallback")
        area_ac = bank_geoms[poly_idx].area * C.ACRES_PER_M2 if poly_idx is not None else None
        # Prefer authoritative 2026 CAMA acreage over printed map acreage when disambiguating cross-sheet labels
        ref_ac = roll_ac_by_key.get(lb["canonical_key"])
        if ref_ac is None:
            ref_ac = lb["map_acres"]
        ac_err = abs(np.log(max(0.01, area_ac) / max(0.01, ref_ac))) if (area_ac and ref_ac) else 9.0
        # Active sheet + in_roll + reasonable area fit wins!
        if in_roll and (same_sheet or is_fb) and ac_err <= 0.8:
            prio = 0
        elif in_roll and (same_sheet or is_fb):
            prio = 1
        elif in_roll and poly_idx is not None and ac_err <= 0.8:
            prio = 2
        elif same_sheet:
            prio = 3
        elif in_roll and poly_idx is not None:
            prio = 4
        elif poly_idx is not None:
            prio = 5
        else:
            prio = 6
        lbl_hits.append({
            **lb,
            "poly_idx": poly_idx,
            "prio": prio,
            "in_roll": in_roll,
            "same_sheet": same_sheet,
            "ac_err": ac_err,
        })

    # Pass 1: assign best label per containing polygon (prefer same_sheet, in_roll, close area match)
    # Sort so priority 0 (active sheet + known roll key) goes first, then best area match
    lbl_hits.sort(key=lambda x: (x["prio"], x["ac_err"], 0 if x["map_acres"] is not None else 1))
    unassigned_lbls = []
    for lb in lbl_hits:
        pi = lb["poly_idx"]
        if pi is None:
            unassigned_lbls.append(lb)
            continue
        ck = lb["canonical_key"]
        # Skip gray neighbor-sheet label if this polygon already has a same_sheet/in_roll label
        if assigned[pi]:
            existing = assigned[pi][0]
            if existing["canonical_key"] == ck:
                continue  # duplicate cross-sheet label for same parcel
            if existing["prio"] <= 1 and lb["prio"] >= 2:
                continue  # don't pollute with unverified neighbor label
            if existing["same_sheet"] and not lb["same_sheet"] and existing["in_roll"]:
                continue
            if existing["in_roll"] and not lb["in_roll"]:
                continue
        assigned[pi].append(lb)
        used_lbl_keys.add(ck)

    # Pass 2: assign unassigned known-key labels (sitting just outside narrow lots or in roads!)
    # to nearest unlabeled polygon (prefer matching src_sheet & area ratio!)
    still_unassigned = []
    for lb in sorted(unassigned_lbls, key=lambda x: (0 if x["in_roll"] else 1, 0 if x["map_acres"] is not None else 1)):
        if lb["canonical_key"] in used_lbl_keys:
            continue
        if known_keys and not lb["in_roll"]:
            continue
        pt = Point(lb["x"], lb["y"])
        max_dist = 35.0 if lb["sheet"] in ("016", "017") else 120.0
        ref_ac = lb["map_acres"] if lb["map_acres"] is not None else roll_ac_by_key.get(lb["canonical_key"])
        best = None
        for j in tree.query(pt.buffer(max_dist)):
            j = int(j)
            if assigned[j]:
                continue
            d = bank_geoms[j].distance(pt)
            if d > max_dist:
                continue
            area_ac = bank_geoms[j].area * C.ACRES_PER_M2
            ac_err = abs(np.log(max(0.01, area_ac) / max(0.01, ref_ac))) if ref_ac else 1.0
            sheet_pen = 0.0 if (bank[j]["src_sheet"] == lb["sheet"] or bank[j]["source"] == "indexmap_fallback") else 40.0
            score = d + sheet_pen + 30.0 * min(ac_err, 2.0)
            if best is None or score < best[0]:
                best = (score, j, d)
        if best is not None:
            assigned[best[1]].append({**lb, "matched_via": f"nearest_{best[2]:.1f}m"})
            used_lbl_keys.add(lb["canonical_key"])
        else:
            still_unassigned.append(lb)

    # Pass 3: TieBar propagation — link unlabeled polygons connected by a TieBar to a labeled polygon!
    n_tb_linked = 0
    for _ in range(3):
        progressed = 0
        for s, p1, p2 in all_tiebars:
            def find_poly(pt: Point):
                # Prefer containing, else nearest within 12 m
                hits = [int(j) for j in tree.query(pt) if bank_geoms[j].contains(pt)]
                if hits:
                    hits.sort(key=lambda j: bank_geoms[j].area)
                    return hits[0]
                near = [(bank_geoms[int(j)].distance(pt), int(j)) for j in tree.query(pt.buffer(12.0))]
                near = [x for x in near if x[0] <= 12.0]
                if near:
                    near.sort()
                    return near[0][1]
                return None

            j1 = find_poly(p1)
            j2 = find_poly(p2)
            if j1 is None or j2 is None or j1 == j2:
                continue
            if assigned[j1] and not assigned[j2]:
                assigned[j2].append({**assigned[j1][0], "matched_via": f"tiebar_{s}"})
                progressed += 1
                n_tb_linked += 1
            elif assigned[j2] and not assigned[j1]:
                assigned[j1].append({**assigned[j2][0], "matched_via": f"tiebar_{s}"})
                progressed += 1
                n_tb_linked += 1
        if not progressed:
            break

    # Build extracted output records
    out_polys = []
    n_labeled = 0
    n_multi_lbl = 0
    for i, b in enumerate(bank):
        lbls = assigned[i]
        lead = lbls[0] if lbls else None
        if lead:
            n_labeled += 1
        if len(lbls) > 1:
            n_multi_lbl += 1
        out_polys.append({
            "idx": i,
            "src_sheet": b["src_sheet"],
            "source": b["source"],
            "area_utm_ac": round(b["geom"].area * C.ACRES_PER_M2, 4),
            "canonical_key": lead["canonical_key"] if lead else None,
            "map": lead["sheet"] if lead else (b["src_sheet"] or "000"),
            "lot": lead["lot"] if lead else None,
            "label_raw": lead["lot_raw"] if lead else None,
            "map_acres": lead["map_acres"] if lead else None,
            "matched_via": lead.get("matched_via", "pip") if lead else None,
            "all_labels": [
                {"ck": x["canonical_key"], "sheet": x["sheet"], "lot": x["lot"], "map_ac": x["map_acres"], "prio": x["prio"], "in_roll": x["in_roll"]}
                for x in lbls
            ],
            "geometry_utm": mapping(b["geom"]),
        })

    out_path = os.path.join(C.WORK_DIR, "extracted_polys.json")
    with open(out_path, "w") as f:
        json.dump(out_polys, f)

    missing_roll = sorted(known_keys - used_lbl_keys) if known_keys else []
    print(
        f"Extracted {len(out_polys)} polygons: labeled={n_labeled}, unlabeled={len(out_polys)-n_labeled}, "
        f"multi_label={n_multi_lbl}, tiebar_linked={n_tb_linked}, "
        f"unassigned_known_lbls={len([x for x in still_unassigned if x['in_roll']])}",
        flush=True,
    )
    if missing_roll:
        print(f"Missing tax-roll keys ({len(missing_roll)}): {missing_roll[:40]}", flush=True)
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
