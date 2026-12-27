"""Stage 4: Assign CAD vector text labels to polygonized faces and match to 2026 commitment book.

Key logic:
  1. Transform each face from CAD (x, y) -> UTM19N -> WGS84 via `georef_model.json` (smooth TPS).
  2. Filter out non-parcel regions:
     - road strips (`kind == 'road'`), water bodies (`kind == 'water'`), tiny slivers (`area < 0.25 pt^2` w/o label)
     - neighbor-town margin faces outside TIGER boundary (keep if majority inside OR matched to Sebec tax lot)
     - Sebec Lake cove/channel faces (`f_parcel == 0` & `f_water >= 0.45`, or dominated by Overture water)
     - blank CAD sheet-gap corridors (`f_parcel < 0.08` and no lot label inside)
  3. Parse every CAD text span into structured tokens:
     - explicit `P/O <map>-<lot>` (incl. typos like `P/05-20`, multi-lot `P/O 2-16 & 17`)
     - combined `LOT <lot> - <ac> ac` / `<lot> - <ac>ac` / `LOT <lot> <ac> ac`
     - explicit `LOT <lot>`
     - acreage `<x> ac` / leading-dot `.4`
     - bare lot token (`71.20`, `116`, `3.5A`, `84A`, `11A`, `45-2`, `6A`, etc.)
  4. Match tokens inside each face against `tax_roll_2026.json` using:
     - explicit `P/O` map+lot
     - sheet-local (and adjacent-sheet fallback) lot lookup
     - geodesic `calcacres` vs `taxacres` verification
     - second-pass nearby-label matching for tiny shoreline/village parcels whose text sits just outside
  5. Dissolve split `P/O` parts belonging to the same `(map, lot)` key into one MultiPolygon!

Outputs:
  * data/sebec/intermediate/labeled_parcels.geojsonl
"""
from __future__ import annotations
import json
import math
import os
import re
from collections import Counter, defaultdict
import numpy as np
from shapely import STRtree
from shapely.geometry import Polygon, Point, MultiPolygon, shape, mapping
from shapely.ops import unary_union
import config as C
import geo_utils as G
from georeference import GEOREF_JSON, make_transform_fn
from parse_tax_roll import TAX_ROLL_JSON, normalize_map_label, canonical_map_lot, loose_lot_key

LABELED_GEOJSONL = os.path.join(C.WORK_DIR, "labeled_parcels.geojsonl")

_SKIP_WORDS = re.compile(
    r"\b(?:ROAD|RD|STREET|ST|LANE|LN|DRIVE|DR|AVE|AVENUE|COVE|FLOW|RIVER|LAKE|POND|BROOK|"
    r"BOWERBANK|BARNARD|WILLIAMSBURG|MILO|ATKINSON|DOVER|FOXCROFT|SEBEC|RANGE|SECTION|"
    r"MATCH|LINE|TOWN|PLAN|CAB|SUB|DIV|COMMON|AREA|STRIP|NO\s+LOT|R/W|R-O-W|SURVEY|FILE|"
    r"MAG|PINE|ISLAND|COLONEL|BEAR|LYFORD|MOULTON|SANDS|CITRON|DOWNS|RICHARD|SUNSET|"
    r"CEM|CEMETERY|SEE|MAP[-:]?\s*\d+)\b",
    re.I,
)
_DIM_RE = re.compile(r"^\d+(?:\.\d+)?'?\s*[±'\" ]*$")
_PURE_DIM_RE = re.compile(r"\d+(?:\.\d+)?'")
_PO_RE = re.compile(r"\bP/[O0]\s*(\d{1,2})\s*-\s*([0-9]+(?:[.-][0-9A-Z]+)*[A-Z]?)(?:\s*&\s*([0-9]+(?:[.-][0-9A-Z]+)*[A-Z]?))?", re.I)
_LOT_AC_RE = re.compile(r"^LOT\s*-?\s*([0-9]+(?:[.-][0-9]+)*[A-Z]?)\s*(?:-\s*|\s+)(\d*\.?\d+)\s*ac\.?$", re.I)
_LOT_PAIR_AC_RE = re.compile(r"^([0-9]+(?:[.-][0-9]+)*[A-Z]?)\s*(?:-\s*|\s+)(\d*\.?\d+)\s*ac\.?$", re.I)
_LOT_ONLY_RE = re.compile(r"^LOT\s*-?\s*([0-9]+(?:[.-][0-9]+)*[A-Z]?)$", re.I)
_AC_ONLY_RE = re.compile(r"^(\d*\.?\d+)\s*ac\.?$", re.I)
_LEAD_DOT_AC_RE = re.compile(r"^\.\d+$")
_BARE_LOT_RE = re.compile(r"^(\d+(?:[.-]\d+)*[A-Z]?)$", re.I)
_TWO_NUM_RE = re.compile(r"^(\d{1,3})\s+(\d{1,3})$")


def parse_label_span(txt: str) -> list[dict]:
    """Return list of parsed token dicts: kind in ('po', 'lot_ac', 'lot', 'ac', 'bare')."""
    s = txt.strip()
    if not s:
        return []
    # Fix odd spacing like '35 -3' -> '35-3', 'P/05-20' -> 'P/O 5-20'
    s_norm = re.sub(r"\s*-\s*", "-", s)
    s_norm = re.sub(r"\bP/0\s*(\d)", r"P/O \1", s_norm, flags=re.I)

    out = []
    # Check P/O first (may appear with 'ac' on same span)
    mpo = _PO_RE.search(s_norm)
    if mpo:
        pmap = str(int(mpo.group(1)))
        plot1 = mpo.group(2)
        out.append({"kind": "po", "map": pmap, "lot_raw": plot1, "raw": s})
        if mpo.group(3):
            out.append({"kind": "po", "map": pmap, "lot_raw": mpo.group(3), "raw": s})
        return out

    # Skip pure dimensions ('200'', '100'100'100'')
    if _PURE_DIM_RE.search(s) or s.endswith("'") or s.endswith("±"):
        return []
    # Skip words / road / town / header notes
    if _SKIP_WORDS.search(s) and not re.match(r"^LOT\b", s, re.I):
        return []
    # Skip 'LOT - 9' headers? No, keep them and rely on containment inside actual Sebec parcel faces!
    m = _LOT_AC_RE.match(s_norm)
    if m:
        return [{"kind": "lot_ac", "lot_raw": m.group(1), "ac": float(m.group(2)), "raw": s}]
    m = _LOT_PAIR_AC_RE.match(s_norm)
    if m:
        # Exclude things like '25 2' only if 'ac' present — here 'ac' IS required by regex
        return [{"kind": "lot_ac", "lot_raw": m.group(1), "ac": float(m.group(2)), "raw": s}]
    m = _LOT_ONLY_RE.match(s_norm)
    if m:
        return [{"kind": "lot", "lot_raw": m.group(1), "raw": s}]
    m = _AC_ONLY_RE.match(s_norm)
    if m:
        return [{"kind": "ac", "ac": float(m.group(1)), "raw": s}]
    if _LEAD_DOT_AC_RE.match(s_norm):
        return [{"kind": "ac", "ac": float(s_norm), "raw": s}]
    m = _BARE_LOT_RE.match(s_norm)
    if m:
        val = m.group(1)
        # Skip single letter or huge 4-digit road/deed numbers like '1032'
        if re.fullmatch(r"\d+", val) and int(val) > 250:
            return []
        return [{"kind": "bare", "lot_raw": val, "raw": s}]
    m = _TWO_NUM_RE.match(s_norm)
    if m:
        return [
            {"kind": "bare", "lot_raw": m.group(1), "raw": s},
            {"kind": "bare", "lot_raw": m.group(2), "raw": s},
        ]
    return []


def transform_poly_cad_to_utm(ring, holes, fn):
    ext = fn(np.asarray(ring, dtype=float))
    int_rings = [fn(np.asarray(h, dtype=float)) for h in holes]
    poly = Polygon(ext, int_rings)
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly


def area_score(calc_ac: float, ref_ac: float | None) -> float:
    """Lower is better; 0 means exact match."""
    if ref_ac is None or ref_ac <= 0 or calc_ac <= 0:
        return 0.65
    ratio = max(calc_ac / ref_ac, ref_ac / calc_ac)
    return math.log(ratio)


def build_tax_lookup(tax_roll: dict):
    by_ck: dict[str, list[dict]] = defaultdict(list)
    by_lk: dict[str, list[dict]] = defaultdict(list)
    by_map_lot_base: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in tax_roll["records"]:
        if not r["canonical_key"]:
            continue
        by_ck[r["canonical_key"]].append(r)
        if r["loose_key"]:
            by_lk[r["loose_key"]].append(r)
        # Also index by leading base integer lot on sheet (for checking sublot variations)
        m_b = re.match(r"^(\d+)", r["lot"] or "")
        if m_b:
            by_map_lot_base[(r["map"], m_b.group(1))].append(r)
    return by_ck, by_lk, by_map_lot_base


def candidate_sheets(primary_sheet: str, rep_x: float, rep_y: float) -> list[str]:
    """Return sheet priority order: primary sheet first, then neighboring sheets."""
    adj = {
        "1": ["5", "2"],
        "2": ["1", "6", "3"],
        "3": ["2", "7", "4"],
        "4": ["3", "8"],
        "5": ["1", "6", "9"],
        "6": ["5", "2", "7", "9"],
        "7": ["6", "3", "8", "10"],
        "8": ["7", "4", "10"],
        "9": ["5", "6", "10"],
        "10": ["9", "7", "8"],
    }
    return [primary_sheet] + adj.get(primary_sheet, [])


def resolve_lot_key(map_s: str, lot_raw: str, by_ck, by_lk):
    """Return (canonical_key, match_type, primary_rec) or None."""
    # Direct normalized match (handles '71.20' -> '71-20', '71.01' -> '71-1', '84A' -> '84A')
    ck = canonical_map_lot(map_s, lot_raw)
    if ck and ck in by_ck:
        recs = by_ck[ck]
        pri = next((r for r in recs if not r["is_unit_only"]), recs[0])
        return ck, "exact", pri
    # Also try trailing-zero preservation (e.g. '71.2' might be '71-20' or '2.0' might be '2')
    if re.fullmatch(r"\d+\.0+", lot_raw):
        ck0 = canonical_map_lot(map_s, lot_raw.split(".")[0])
        if ck0 and ck0 in by_ck:
            recs = by_ck[ck0]
            pri = next((r for r in recs if not r["is_unit_only"]), recs[0])
            return ck0, "loose", pri
    # Try hyphen/dot stripped loose match
    lk = loose_lot_key(map_s, lot_raw)
    if lk and lk in by_lk:
        recs = by_lk[lk]
        pri = next((r for r in recs if not r["is_unit_only"]), recs[0])
        return pri["canonical_key"], "loose", pri
    # Try letter-dash variations like '2-1' vs '2A'
    return None


def main():
    cad_faces = json.load(open(os.path.join(C.WORK_DIR, "cad_faces.json")))["faces"]
    cad_labels = json.load(open(os.path.join(C.WORK_DIR, "cad_labels.json")))["labels"]
    georef = json.load(open(GEOREF_JSON))
    tax_roll = json.load(open(TAX_ROLL_JSON))
    fn = make_transform_fn(georef)
    cousub_utm = G.load_cousub_utm()

    # Load Overture water polygons to drop Sebec Lake / pond faces misclassified as 'parcel'
    ow_polys = []
    if os.path.exists(C.OVERTURE_WATER_GEO):
        fc_w = json.load(open(C.OVERTURE_WATER_GEO))
        for ft in fc_w["features"]:
            g = shape(ft["geometry"])
            if g.geom_type in ("Polygon", "MultiPolygon"):
                ow_polys.append(G.to_utm(g))
    ow_union = unary_union(ow_polys) if ow_polys else None

    by_ck, by_lk, _ = build_tax_lookup(tax_roll)

    # Filter faces and transform to UTM19N
    keep_faces = []
    cad_polys = []
    for f in cad_faces:
        if f["kind"] in ("road", "water"):
            continue
        if f["kind"] == "tiny" and f["area_cad"] < 0.25:
            continue
        poly_cad = Polygon(f["ring"], f["holes"])
        if poly_cad.is_empty or poly_cad.area < 0.25:
            continue
        poly_utm = transform_poly_cad_to_utm(f["ring"], f["holes"], fn)
        if poly_utm.is_empty or poly_utm.area < 10.0:
            continue
        inter_town = poly_utm.intersection(cousub_utm)
        inside_frac = inter_town.area / poly_utm.area if poly_utm.area > 0 else 0.0
        # Drop neighbor-town faces completely outside Sebec (>95% outside TIGER)
        if inside_frac < 0.05:
            continue
        water_frac = 0.0
        if ow_union is not None and poly_utm.area > 0:
            wf = poly_utm.intersection(ow_union)
            if not wf.is_empty:
                water_frac = wf.area / poly_utm.area
        calc_ac = poly_utm.area * G.ACRES_PER_M2
        rec = {
            **f,
            "poly_cad": poly_cad,
            "poly_utm": poly_utm,
            "inside_frac": inside_frac,
            "water_frac": water_frac,
            "calc_ac": calc_ac,
            "tokens": [],
            "raw_texts": [],
            "has_water_text": False,
            "has_neighbor_text": False,
        }
        keep_faces.append(rec)
        cad_polys.append(poly_cad)

    print(f"Candidate land faces inside/touching TIGER: {len(keep_faces)}")

    # Assign every label span to its smallest containing face
    tree = STRtree(cad_polys)
    unplaced_tokens = []
    for lb in cad_labels:
        if lb["size"] >= 8.0:
            continue
        txt = lb["text"].strip()
        pt = Point(lb["x"], lb["y"])
        hits = tree.query(pt)
        containers = [h for h in hits if cad_polys[h].contains(pt)]
        if containers:
            h_best = min(containers, key=lambda idx: cad_polys[idx].area)
            keep_faces[h_best]["raw_texts"].append(txt)
            if re.search(r"\b(?:SEBEC\s+LAKE|FLOW)\b", txt, re.I):
                keep_faces[h_best]["has_water_text"] = True
            if re.search(r"\b(?:BOWERBANK|BARNARD|WILLIAMSBURG|ATKINSON)\b", txt, re.I):
                keep_faces[h_best]["has_neighbor_text"] = True
            for tok in parse_label_span(txt):
                tok["x"], tok["y"] = lb["x"], lb["y"]
                keep_faces[h_best]["tokens"].append(tok)
        else:
            for tok in parse_label_span(txt):
                if tok["kind"] in ("po", "lot_ac", "lot", "bare"):
                    tok["x"], tok["y"] = lb["x"], lb["y"]
                    unplaced_tokens.append(tok)

    # Drop obvious lake/river/blank-sheet-gap/neighbor faces
    filtered_faces = []
    dropped_reasons = Counter()
    for f in keep_faces:
        if f["has_water_text"] and len(f["tokens"]) <= 2 and f["water_frac"] >= 0.30:
            dropped_reasons["water_text"] += 1
            continue
        if f["water_frac"] >= 0.78 and f["f_parcel"] < 0.20 and not any(t["kind"] in ("po", "lot_ac", "lot") for t in f["tokens"]):
            dropped_reasons["overture_water"] += 1
            continue
        if f["has_neighbor_text"] and f["inside_frac"] < 0.65 and not any(t["kind"] in ("po", "lot_ac", "lot") for t in f["tokens"]):
            dropped_reasons["neighbor_town"] += 1
            continue
        if f["f_parcel"] < 0.08 and (not f["tokens"] or f["area_cad"] > 10000.0) and f["f_section"] < 0.10:
            dropped_reasons["sheet_gap_or_void"] += 1
            continue
        if f["kind"] == "tiny" and not f["tokens"]:
            dropped_reasons["unlabeled_tiny"] += 1
            continue
        # Merge split "P/O" + "5-72" spans inside the same face into an explicit P/O token
        if any(rt.strip().upper() in ("P/O", "P/0") for rt in f["raw_texts"]):
            for t in f["tokens"]:
                if t["kind"] in ("bare", "lot") and re.fullmatch(r"\d{1,2}-\d+(?:[.-]\d+)*[A-Z]?", t["lot_raw"]):
                    pm, pl = t["lot_raw"].split("-", 1)
                    if 1 <= int(pm) <= 10:
                        t["kind"] = "po"
                        t["map"] = str(int(pm))
                        t["lot_raw"] = pl
                        t["raw"] = f"P/O {t['lot_raw']}"
        filtered_faces.append(f)
    print(f"After non-parcel filter: {len(filtered_faces)} faces (dropped={dict(dropped_reasons)})")

    # Pass 1: score candidate (face, key) matches from contained tokens!
    candidates = []  # (score, face_idx, ck, match_type, pri_rec, label_ac, raw_lbl, is_po)
    for fi, f in enumerate(filtered_faces):
        ac_vals = [t["ac"] for t in f["tokens"] if t["kind"] in ("ac", "lot_ac")]
        lot_ac = ac_vals[0] if len(ac_vals) == 1 else (
            min(ac_vals, key=lambda a: area_score(f["calc_ac"], a)) if ac_vals else None
        )
        # Check if this face has a dotted/higher tax-lot bare number (helps reject small subdivision
        # lot numbers like '4', '6', '13', '14' inside lakefront lots '84', '19', '25', '71.14'!)
        bare_vals = [t for t in f["tokens"] if t["kind"] == "bare"]
        has_dotted_bare = any("." in t["lot_raw"] or "-" in t["lot_raw"] for t in bare_vals)
        max_bare_int = max(
            (int(re.match(r"^\d+", t["lot_raw"]).group(0)) for t in bare_vals if re.match(r"^\d+", t["lot_raw"])),
            default=0,
        )
        # Check explicit P/O first
        for t in f["tokens"]:
            if t["kind"] == "ac":
                continue
            if t["kind"] == "po":
                res = resolve_lot_key(t["map"], t["lot_raw"], by_ck, by_lk)
                if res:
                    ck, mt, pri = res
                    ratio_pen = 0.0
                    if pri["taxacres"] and pri["taxacres"] > 0 and f["calc_ac"] > pri["taxacres"] * 1.6:
                        ratio_pen = math.log(f["calc_ac"] / pri["taxacres"])
                    candidates.append((-2.0 + ratio_pen, fi, ck, mt, pri, lot_ac, t["raw"], True, True))
                continue

            # Regular lot token: check primary sheet first, then neighboring sheets
            sheets_try = candidate_sheets(f["sheet"], f["rep"][0], f["rep"][1])
            # Penalize small bare subdivision lot numbers when a larger/dotted tax-map lot number shares the face!
            subdiv_pen = 0.0
            if t["kind"] == "bare" and re.fullmatch(r"\d+", t["lot_raw"]):
                iv = int(t["lot_raw"])
                if has_dotted_bare and iv <= 30:
                    subdiv_pen = 1.4
                elif max_bare_int >= 50 and iv <= 30 and len(bare_vals) >= 2:
                    subdiv_pen = 1.4
                elif max_bare_int >= 18 and iv <= 15 and len(bare_vals) >= 2:
                    subdiv_pen = 0.9

            for s_idx, ms in enumerate(sheets_try):
                res = resolve_lot_key(ms, t["lot_raw"], by_ck, by_lk)
                if not res:
                    continue
                ck, mt, pri = res
                pri_bonus = -0.9 if t["kind"] == "lot_ac" else (-0.55 if t["kind"] == "lot" else 0.0)
                if t["kind"] == "bare" and ("." in t["lot_raw"] or "-" in t["lot_raw"]):
                    pri_bonus -= 0.35
                # Stronger penalty against cross-sheet matches so primary-sheet lots aren't stolen!
                sheet_pen = 0.0 if s_idx == 0 else (1.35 if s_idx <= 2 else 1.75)
                mt_pen = 0.0 if mt == "exact" else 0.25
                a_pen = area_score(f["calc_ac"], pri["taxacres"])
                lbl_ac_pen = 0.0
                if t.get("ac") is not None and pri["taxacres"] and pri["taxacres"] > 0:
                    lbl_ac_pen = 0.5 * area_score(t["ac"], pri["taxacres"])
                elif lot_ac is not None and pri["taxacres"] and pri["taxacres"] > 0:
                    lbl_ac_pen = 0.35 * area_score(lot_ac, pri["taxacres"])
                if s_idx > 0 and a_pen > 0.70 and lbl_ac_pen > 0.25:
                    continue
                if t["kind"] == "bare" and "." in t["lot_raw"] and a_pen > 1.2:
                    continue
                score = pri_bonus + sheet_pen + mt_pen + subdiv_pen + 0.8 * a_pen + lbl_ac_pen
                candidates.append((score, fi, ck, mt, pri, lot_ac, t["raw"], False, s_idx == 0))
                if s_idx == 0 and a_pen < 0.45:
                    break

    # Greedy assignment: P/O matches first, then primary-sheet unique matches, then P/O parents,
    # then cross-sheet unique matches, then unclaimed exact primary-sheet fallback!
    candidates.sort(key=lambda c: c[0])
    assigned: dict[int, dict] = {}
    po_claimed_ck: set[str] = set()
    claimed_ck: set[str] = set()

    # Phase 1a: assign all P/O matches
    for score, fi, ck, mt, pri, lot_ac, raw_lbl, is_po, is_pri_sh in candidates:
        if not is_po or fi in assigned:
            continue
        assigned[fi] = {
            "ck": ck, "match_type": mt, "pri": pri, "label_ac": lot_ac,
            "raw": raw_lbl, "is_po": True, "score": round(score, 3),
        }
        po_claimed_ck.add(ck)
        claimed_ck.add(ck)

    # Phase 1b: primary-sheet matches (also allow parent lots to join their own P/O fragments!)
    for score, fi, ck, mt, pri, lot_ac, raw_lbl, is_po, is_pri_sh in candidates:
        if is_po or not is_pri_sh or fi in assigned:
            continue
        if ck in claimed_ck and ck not in po_claimed_ck:
            continue
        is_joining_po = ck in po_claimed_ck
        if not is_joining_po and score > 1.8:
            continue
        if is_joining_po and score > 2.4:
            continue
        assigned[fi] = {
            "ck": ck, "match_type": mt, "pri": pri, "label_ac": lot_ac,
            "raw": raw_lbl, "is_po": is_joining_po, "score": round(score, 3),
        }
        claimed_ck.add(ck)

    # Phase 1b2: cross-sheet unique matches (for faces spanning a match line where label landed on neighbor)
    for score, fi, ck, mt, pri, lot_ac, raw_lbl, is_po, is_pri_sh in candidates:
        if is_po or is_pri_sh or fi in assigned:
            continue
        if ck in claimed_ck and ck not in po_claimed_ck:
            continue
        is_joining_po = ck in po_claimed_ck
        if is_joining_po:
            if score > 2.4 or not (raw_lbl.upper().startswith("LOT") or (lot_ac is not None and pri["taxacres"] and area_score(lot_ac, pri["taxacres"]) < 0.5)):
                continue
        elif score > 2.2:
            continue
        assigned[fi] = {
            "ck": ck, "match_type": mt, "pri": pri, "label_ac": lot_ac,
            "raw": raw_lbl, "is_po": is_joining_po, "score": round(score, 3),
        }
        claimed_ck.add(ck)

    # Phase 1c: exact unclaimed primary-sheet fallback (handles deed-survey / split acreage updates
    # where the lot number on the exact sheet is unambiguous & unclaimed, e.g. 10-3, 7-45, 10-16-5, 1-84!)
    for score, fi, ck, mt, pri, lot_ac, raw_lbl, is_po, is_pri_sh in candidates:
        if is_po or not is_pri_sh or fi in assigned or ck in claimed_ck:
            continue
        if mt == "exact":
            assigned[fi] = {
                "ck": ck, "match_type": mt, "pri": pri, "label_ac": lot_ac,
                "raw": raw_lbl, "is_po": False, "score": round(score, 3),
            }
            claimed_ck.add(ck)

    # Phase 1d: allow multi-face same ck ONLY if the face has explicit matching label & good reason (road split)
    for score, fi, ck, mt, pri, lot_ac, raw_lbl, is_po, is_pri_sh in candidates:
        if is_po or fi in assigned:
            continue
        if score <= 0.45 and pri["taxacres"] and pri["taxacres"] > filtered_faces[fi]["calc_ac"] * 1.15:
            assigned[fi] = {
                "ck": ck, "match_type": mt, "pri": pri, "label_ac": lot_ac,
                "raw": raw_lbl, "is_po": True, "score": round(score, 3),
            }

    print(f"Pass 1 assigned: {len(assigned)}/{len(filtered_faces)} faces ({len(claimed_ck)} distinct tax keys)")

    # Pass 2: unassigned faces -> check nearby unplaced/contained tokens within 6 pt (village/lakefront labels!)
    f_polys = [f["poly_cad"] for f in filtered_faces]
    f_tree = STRtree(f_polys)
    near_cands = []
    for tok in unplaced_tokens:
        pt = Point(tok["x"], tok["y"])
        hits = f_tree.query(pt.buffer(6.0))
        for fi in hits:
            if fi in assigned:
                continue
            d = f_polys[fi].distance(pt)
            if d > 6.0:
                continue
            f = filtered_faces[fi]
            if tok["kind"] == "po":
                res = resolve_lot_key(tok["map"], tok["lot_raw"], by_ck, by_lk)
                if res:
                    ck, mt, pri = res
                    near_cands.append((d * 0.1 - 1.0, fi, ck, mt, pri, None, tok["raw"], True))
                continue
            for ms in candidate_sheets(f["sheet"], f["rep"][0], f["rep"][1])[:2]:
                res = resolve_lot_key(ms, tok["lot_raw"], by_ck, by_lk)
                if not res:
                    continue
                ck, mt, pri = res
                if ck in claimed_ck:
                    continue
                a_pen = area_score(f["calc_ac"], pri["taxacres"])
                if a_pen <= 0.75:
                    near_cands.append((d * 0.15 + a_pen, fi, ck, mt, pri, None, tok["raw"], False))
    near_cands.sort(key=lambda c: c[0])
    p2_n = 0
    for score, fi, ck, mt, pri, lot_ac, raw_lbl, is_po in near_cands:
        if fi in assigned or (not is_po and ck in claimed_ck):
            continue
        assigned[fi] = {
            "ck": ck, "match_type": mt, "pri": pri, "label_ac": lot_ac,
            "raw": raw_lbl, "is_po": is_po, "score": round(score, 3),
        }
        claimed_ck.add(ck)
        p2_n += 1
    print(f"Pass 2 (nearby labels) assigned: +{p2_n} faces -> total {len(assigned)}/{len(filtered_faces)} ({len(claimed_ck)} distinct keys)")

    # Group faces: dissolve faces that share the same matched canonical_key into one MultiPolygon!
    by_key_groups: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    unmatched_items = []
    for fi, f in enumerate(filtered_faces):
        if fi in assigned:
            info = assigned[fi]
            by_key_groups[info["ck"]].append((fi, info))
        else:
            # Keep raw label text if present (even if unmatched to commitment book)
            raw_lot = None
            raw_ac = None
            for t in f["tokens"]:
                if t["kind"] in ("lot_ac", "lot") and not raw_lot:
                    raw_lot = t["lot_raw"]
                elif t["kind"] == "bare" and not raw_lot:
                    raw_lot = t["lot_raw"]
                if t["kind"] in ("ac", "lot_ac") and raw_ac is None:
                    raw_ac = t["ac"]
            unmatched_items.append((fi, raw_lot, raw_ac))

    features = []
    # Matched dissolved parcels
    for ck, items in sorted(by_key_groups.items()):
        pri = items[0][1]["pri"]
        mt = items[0][1]["match_type"]
        geoms_utm = [filtered_faces[fi]["poly_utm"] for fi, _ in items]
        geom_utm = unary_union(geoms_utm)
        # Clip cleanly to TIGER town boundary
        geom_utm = geom_utm.intersection(cousub_utm)
        geom_mp_utm = G.to_multipolygon(geom_utm)
        if geom_mp_utm is None or geom_mp_utm.area < 5.0:
            continue
        geom_geo = G.clean_wgs84(G.to_geo(geom_mp_utm))
        geom_mp = G.to_multipolygon(geom_geo)
        if geom_mp is None:
            continue
        calc_ac = G.geodesic_area_acres(geom_mp)
        tax_ac = pri["taxacres"]
        if tax_ac is None:
            lbl_acs = [it[1]["label_ac"] for it in items if it[1]["label_ac"] is not None]
            tax_ac = lbl_acs[0] if lbl_acs else None
        area_ratio = round(calc_ac / tax_ac, 4) if (tax_ac and tax_ac > 0) else None
        sheets = sorted({filtered_faces[fi]["sheet"] for fi, _ in items}, key=lambda s: int(s))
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
        raw_lbls = sorted({it[1]["raw"] for it in items if it[1]["raw"]})
        features.append({
            "type": "Feature",
            "properties": {
                "parcelid": f"{pri['map']}-{pri['lot']}",
                "map": str(pri["map"]),
                "lot": pri["lot"],
                "taxacres": tax_ac,
                "calcacres": round(calc_ac, 3),
                "area_ratio": area_ratio,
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
                "label_verified": bool(area_ratio is not None and 0.65 <= area_ratio <= 1.50),
                "note": "dissolved_po" if len(items) > 1 else None,
                "source_page": 1,
                "source_url": C.FULL_MAP_PDF_URL,
                "tax_roll_url": C.COMMITMENT_URL,
            },
            "geometry": mapping(geom_mp),
        })

    # Unmatched faces (clipped to TIGER boundary, dropping tiny crumbs < 0.04 ac)
    for fi, raw_lot, raw_ac in unmatched_items:
        f = filtered_faces[fi]
        geom_utm = f["poly_utm"].intersection(cousub_utm)
        if geom_utm.is_empty or geom_utm.area * G.ACRES_PER_M2 < 0.04:
            continue
        geom_mp_utm = G.to_multipolygon(geom_utm)
        if geom_mp_utm is None:
            continue
        # Skip unmatched pure-water strips along town edge
        if ow_union is not None:
            wf = geom_mp_utm.intersection(ow_union)
            if not wf.is_empty and wf.area / geom_mp_utm.area >= 0.70:
                continue
        geom_geo = G.clean_wgs84(G.to_geo(geom_mp_utm))
        geom_mp = G.to_multipolygon(geom_geo)
        if geom_mp is None:
            continue
        calc_ac = G.geodesic_area_acres(geom_mp)
        pid = f"U-{f['sheet']}-{f['fid']}"
        features.append({
            "type": "Feature",
            "properties": {
                "parcelid": pid,
                "map": str(f["sheet"]),
                "lot": normalize_map_label(raw_lot) if raw_lot else None,
                "taxacres": raw_ac,
                "calcacres": round(calc_ac, 3),
                "area_ratio": round(calc_ac / raw_ac, 4) if (raw_ac and raw_ac > 0) else None,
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
                "source_sheets": [str(f["sheet"])],
                "label_raw": " | ".join(f["raw_texts"][:6]) if f["raw_texts"] else None,
                "label_verified": False,
                "note": None,
                "source_page": 1,
                "source_url": C.FULL_MAP_PDF_URL,
                "tax_roll_url": C.COMMITMENT_URL,
            },
            "geometry": mapping(geom_mp),
        })

    G.write_geojsonl(features, LABELED_GEOJSONL)
    n_linked = sum(1 for f in features if f["properties"]["tax_account"] is not None)
    tot_ac = sum(f["properties"]["calcacres"] for f in features)
    print(f"Wrote {len(features)} features ({n_linked} tax-linked, {tot_ac:,.1f} ac) to {LABELED_GEOJSONL}")


if __name__ == "__main__":
    main()
