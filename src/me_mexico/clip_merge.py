"""Merge all 27 vectorized & OCR'd Mexico, ME tax-map sheets into zero-overlap WGS84 parcels.

Steps:
1. Load raw UTM polygons + glm-ocr labels + verified rural/P-O overrides.
2. Clean OCR strings (`12 A` -> `12A`, `IOD` -> `10D`, `P/O 15-33` -> `5-33`, etc.) and
   match each sheet's faces against tax_roll_2023.json (exact + parent/sub + `&`-pair).
3. Filter non-parcel noise (unlabeled tiny slivers, road corridors, water channels).
4. Layer sheets by scale priority (100'/in > 200'/in > 500'/in), carving overlap away
   from lower-priority sheets, then dissolve same-parcelid parts & `P/O` continuations.
5. Clip softly to TIGER town boundary (+15 m buffer to retain border lots intact).
6. Enforce zero overlaps (> 0 m^2) and remove tiny spurious interior-hole slivers (< 15 m^2)
   in UTM and again after rounding to WGS84 7-dp precision.
7. Join primary + secondary 2023 commitment-book accounts and write output/mexico/parcels.geojsonl.
"""
from __future__ import annotations
import json
import math
import os
import re
from collections import defaultdict
import shapely
from shapely.geometry import shape, Polygon, MultiPolygon, mapping
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
import geo_utils as G

# Verified rural & P/O overrides keyed by (sheet, fid) -> (parcelid, note)
# Confirmed visually against qa/mexico/vec/sXX_vec.png and tax_roll_2023.json.
MANUAL_FID_OVERRIDES: dict[tuple[str, int], tuple[str, str]] = {
    # s01: unlabeled brook-split back halves of 1-10 (N.D. Paper) and 1-15
    ("1", 3):   ("1-10", "s01 brook/woodland main body of 1-10 (N.D. Paper)"),
    ("1", 56):  ("1-15", "s01 brook-split east half of 1-15"),
    # s03: P/O 1-10 (raw OCR '---')
    ("3", 27):  ("1-10", "s03 P/O 1-10 continuation"),
    # s04: updated fids after Mitchell Brook closure (`4-2` fid=101, `4-11` fid=83, `4-10` fid=23/40)
    ("4", 23):  ("4-10", "s04 main body of 4-10 east of brook"),
    ("4", 40):  ("4-10", "s04 east tip of 4-10"),
    ("4", 83):  ("4-11", "s04 4-11 (Mitchell Brook / Webb River)"),
    ("4", 101): ("4-2",  "s04 4-2 (Old Dixfield Rd / Mitchell Brook)"),
    # s05: brook-split / unlabeled sub-faces (`5-37A` fid=162)
    ("5", 162): ("5-37A", "s05 east body of 5-37A"),
    # s06: P/O 5-33 misread as '15-33', P/O 4-8 (raw OCR 'P/O')
    ("6", 1):   ("5-33", "s06 P/O 5-33 (OCR '15-33')"),
    ("6", 6):   ("4-8",  "s06 P/O 4-8 (1,077 ac Climate Forest LLC)"),
    # s07: transmission-line-split halves of 7-3 (258.6 ac vs 258.0 ac roll!) + P/O 5-33
    ("7", 0):   ("7-3",  "s07 east half of 7-3 (A & B Forestry)"),
    ("7", 2):   ("7-3",  "s07 west half of 7-3 (A & B Forestry)"),
    ("7", 118): ("5-33", "s07 SE P/O 5-33 continuation"),
    # s09: transmission-line corner of 9-17 and OCR 'IOD' -> 9-10D
    ("9", 0):   ("9-17", "s09 main body of 9-17"),
    ("9", 263): ("9-10D", "s09 OCR 'IOD'"),
}

# Outer-margin basins closed against the printed sheet border on rural sheets
SKIP_FIDS: set[tuple[str, int]] = {
    ("4", 2), ("4", 5), ("4", 66),
    ("5", 91),
}

# Verified rural/urban parcel aliases applied at dissolve time (map-lot -> canonical tax-roll lot)
MERGED_LOT_ALIASES: dict[str, str] = {
    "6-1":    "6-1-15",
    "6-15":   "6-1-15",
    "9-13E":  "9-13",
    "9-13F":  "9-13",
    "9-13G":  "9-13",
    "10-12":  "10-12-13",
    "10-23":  "10-23-0-1",
    "10-26":  "10-26-1",
    "16-42":  "16-42A",
    "16-44":  "16-44-0-1",
    "21-1B":  "21-1A-0-1B",
    "14-1":   "14-1A",
}
SHEET_PRIORITY = {
    s: (3 if C.SHEETS[s]["scale_ft_per_in"] == 100 else (2 if C.SHEETS[s]["scale_ft_per_in"] == 200 else 1))
    for s in C.ALL_SHEETS
}


def norm_lot(raw: str) -> str:
    s = raw.strip().upper().replace(" ", "").replace("/", "-")
    s = re.sub(r"^I(\d)", r"1\1", s)
    s = re.sub(r"(\d)O(?=[A-Z]|$)", r"\g<1>0", s)
    s = re.sub(r"^O(\d)", r"0\1", s)
    parts = []
    for p in s.split("-"):
        if not p:
            continue
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        parts.append(f"{m.group(1)}{m.group(2)}" if m else p)
    return "-".join(parts)


def clean_ocr_for_sheet(ocr_rec: dict, sheet: str, roll_lots_by_map: dict[str, set[str]], all_roll_pids: set[str]) -> tuple[str | None, str | None, str]:
    """Return (parcelid, label_raw, match_src)."""
    raw = (ocr_rec.get("raw_text") or "").strip()
    po_ref = ocr_rec.get("po_ref")
    if po_ref:
        pm, pl = po_ref.split("-", 1)
        pid = f"{int(pm)}-{norm_lot(pl)}"
        # Handle P/O OCR quirk like `15-33` -> `5-33`
        if pid not in all_roll_pids and len(pm) == 2 and f"{pm[1]}-{norm_lot(pl)}" in all_roll_pids:
            pid = f"{pm[1]}-{norm_lot(pl)}"
        return pid, raw or f"P/O {pid}", "po_ocr"

    raw_up = raw.replace("\n", " ").upper()
    # Special verified area/text overrides (survives re-vectorization fid shifts)
    if sheet == "16" and any(k in raw_up for k in ("KATIE", "DUGUAY", "ANGIE")):
        return "16-14A", raw, "mhp_text"
    if sheet == "12" and "17" in raw_up and "18" in raw_up and "252" in raw_up:
        return "12-18", raw, "mhp_text"

    # Re-join split digit+letter like `12 A` -> `12A`, `25 C` -> `25C`, `10 D` -> `10D`
    joined = re.sub(r"\b(\d{1,3})\s+([A-Z])\b", r"\1\2", raw_up)
    joined = re.sub(r"\bI([A-Z])\b", r"1\1", joined)  # `IA` -> `1A`, `IB` -> `1B`
    joined = joined.replace("IOD", "10D").replace("10 O", "10D")
    rlots = roll_lots_by_map.get(sheet, set())

    # If bold-only re-OCR ran (`orig_raw_text` present), recover any leading/trailing digit
    # dropped by the stroke-thickness filter (e.g. `'37'` inside `'137'`, `'3'` inside `'30'`, `'6'` inside `'60'`).
    lbl = ocr_rec.get("label")
    if ocr_rec.get("orig_raw_text") and lbl:
        orig_up = ocr_rec["orig_raw_text"].replace("\n", " ").upper()
        orig_toks = [norm_lot(t) for t in re.findall(r"\b(\d{1,3}[A-Z]?)\b", orig_up)]
        orig_roll = [t for t in orig_toks if t in rlots]
        nl = norm_lot(lbl)
        # Prefer the longest original roll token that contains `nl` as a substring!
        sup = sorted({t for t in orig_roll if nl in t}, key=lambda t: (0 if t == nl else 1, -len(t)))
        # If there is a strictly longer roll token containing `nl` (e.g. `137` vs `37`, `60` vs `6`),
        # and `nl` is short (< 3 chars) while `sup` has a single 2-3 digit superset NOT part of a 911 run:
        longer = [t for t in orig_roll if t != nl and nl in t]
        if longer and len(nl) <= 2:
            # Exact token hit `nl` only wins if `nl` itself appeared as a standalone token in `orig_toks`!
            if nl not in orig_toks:
                nl = max(longer, key=len)
                return f"{sheet}-{nl}", ocr_rec["orig_raw_text"], "ocr_bold_expand"
            # Even if standalone, if it's a single digit `2..9` dropped from `60/30/120`, expand!
            if len(nl) == 1 and max(longer, key=len) in orig_roll:
                return f"{sheet}-{max(longer, key=len)}", ocr_rec["orig_raw_text"], "ocr_bold_expand"
        if nl in rlots and nl in orig_toks:
            return f"{sheet}-{nl}", raw, "ocr_bold_verified"
        if orig_roll:
            orig_roll.sort(key=lambda t: (0 if re.search(r"[A-Z]", t) else 1, -len(t)))
            return f"{sheet}-{orig_roll[0]}", ocr_rec["orig_raw_text"], "ocr_bold_fallback"
    cands = [norm_lot(c) for c in re.findall(r"\b(\d{1,3}[A-Z]{0,2}(?:-\d{1,3}[A-Z]{0,2})?)\b", joined)]
    hits_roll = [c for c in cands if c in rlots]
    if hits_roll:
        hits_roll.sort(key=lambda t: (0 if re.search(r"[A-Z-]", t) else 1, -len(t)))
        return f"{sheet}-{hits_roll[0]}", raw, "ocr_rejoin"

    if lbl:
        if "-" in lbl and lbl.split("-")[0].isdigit() and f"{int(lbl.split('-')[0])}-{norm_lot(lbl.split('-',1)[1])}" in all_roll_pids and ocr_rec.get("in_roll"):
            return f"{int(lbl.split('-')[0])}-{norm_lot(lbl.split('-',1)[1])}", raw, "ocr_pid"
        nl = norm_lot(lbl)
        if nl in rlots:
            return f"{sheet}-{nl}", raw, "ocr_exact"

    # Check `MERGED_LOT_ALIASES` on candidates
    for c in cands:
        if f"{sheet}-{c}" in MERGED_LOT_ALIASES:
            return MERGED_LOT_ALIASES[f"{sheet}-{c}"], raw, "alias"

    # Check against `parent_lot` variants (e.g. map prints `23`, roll has `23-0-1`; map prints `26`, roll has `26-1`)
    for c in cands:
        for rl in rlots:
            if rl.split("-")[0] == c and (rl.endswith("-0-1") or rl.endswith("-1") or rl.endswith("-A")):
                return f"{sheet}-{c}", raw, "ocr_parent_hint"

    # Fallback to OCR's primary label if present
    if lbl and re.match(r"^\d{1,3}[A-Z]{0,2}(?:-\d{1,3}[A-Z]{0,2})?$", norm_lot(lbl)):
        return f"{sheet}-{norm_lot(lbl)}", raw, "ocr_unrolled"
    return None, raw, "unlabeled"


def remove_tiny_holes(geom, min_hole_m2: float = 15.0):
    """Strip spurious interior-hole slivers (< min_hole_m2) from Polygon/MultiPolygon."""
    if geom is None or geom.is_empty:
        return geom
    if isinstance(geom, Polygon):
        keep = [r for r in geom.interiors if Polygon(r).area >= min_hole_m2]
        if len(keep) == len(geom.interiors):
            return geom
        return Polygon(geom.exterior, keep)
    if isinstance(geom, MultiPolygon):
        return MultiPolygon([remove_tiny_holes(p, min_hole_m2) for p in geom.geoms])
    return geom


def remove_unoccupied_small_holes(geoms: list, max_hole_m2: float = 200.0):
    """Remove interior holes < max_hole_m2 that do NOT enclose any other parcel polygon."""
    tree = STRtree(geoms)
    out = []
    removed = 0
    for i, g in enumerate(geoms):
        if isinstance(g, Polygon):
            polys = [g]
        elif isinstance(g, MultiPolygon):
            polys = list(g.geoms)
        else:
            out.append(g)
            continue
        new_polys = []
        for p in polys:
            if not p.interiors:
                new_polys.append(p)
                continue
            keep = []
            for ring in p.interiors:
                hp = Polygon(ring)
                if hp.area >= max_hole_m2:
                    keep.append(ring)
                    continue
                # Check if any other parcel sits inside this hole
                occupied = False
                for j in tree.query(hp):
                    if j == i:
                        continue
                    if geoms[j].intersection(hp).area > 1.0:
                        occupied = True
                        break
                if occupied:
                    keep.append(ring)
                else:
                    removed += 1
            new_polys.append(Polygon(p.exterior, keep))
        out.append(new_polys[0] if len(new_polys) == 1 else MultiPolygon(new_polys))
    return out, removed


def zero_overlap_pass(items: list[dict], crs_mode: str = "utm"):
    """Greedy priority subtraction ensuring zero pairwise overlap (> 0 m^2).

    `items` must be pre-sorted from highest priority to lowest priority.
    In `utm` mode, also removes tiny 0.01 m^2 sliver fragments.
    In `geo` mode, snaps to 1e-7 deg grid cleanly.
    """
    out_geoms = [it["geom"] for it in items]
    n = len(items)
    for _pass in range(4):
        tree = STRtree(out_geoms)
        changed = 0
        for i in range(n):
            gi = out_geoms[i]
            if gi is None or gi.is_empty:
                continue
            hits = [j for j in tree.query(gi) if j < i and out_geoms[j] is not None and not out_geoms[j].is_empty]
            if not hits:
                continue
            ov_parts = [out_geoms[j] for j in hits if gi.intersects(out_geoms[j])]
            if not ov_parts:
                continue
            blocker = unary_union(ov_parts)
            inter_a = gi.intersection(blocker).area
            if inter_a <= (0.01 if crs_mode == "utm" else 1e-14):
                continue
            if crs_mode == "geo":
                diff = gi.difference(blocker.buffer(2e-8))
                diff = G.clean_wgs84(diff)
            else:
                diff = gi.difference(blocker)
            mp = G.to_multipolygon(diff)
            if mp is None:
                out_geoms[i] = None
            else:
                if crs_mode == "utm":
                    # Drop degenerate slivers < 2.0 m^2 caused by border shaving
                    parts = [p for p in mp.geoms if p.area >= 2.0]
                    out_geoms[i] = MultiPolygon(parts) if parts else None
                else:
                    out_geoms[i] = mp
            changed += 1
        if changed == 0:
            break
    for it, g in zip(items, out_geoms):
        it["geom"] = g
    return [it for it in items if it["geom"] is not None and not it["geom"].is_empty]


def main():
    C.ensure_dirs()
    roll = json.load(open(C.TAX_ROLL_JSON))
    bdy_utm = G.load_cousub_utm()
    bdy_clip = bdy_utm.buffer(20.0)
    water_polys = [g for _, g in G.load_geojson_geoms_utm(os.path.join(C.REF_DIR, "mexico_water.geojson"))]
    water_union = unary_union(water_polys) if water_polys else None

    # Index tax-roll accounts
    roll_lots_by_map: dict[str, set[str]] = defaultdict(set)
    accts_by_pid: dict[str, list[dict]] = defaultdict(list)
    accts_by_parent: dict[str, list[dict]] = defaultdict(list)
    all_roll_pids: set[str] = set()
    alt_to_primary: dict[str, str] = {}

    for a in roll["accounts"]:
        pid = a.get("parcelid")
        if not pid or a.get("map") == "100":
            continue
        roll_lots_by_map[str(a["map"])].add(a["lot"].upper())
        all_roll_pids.add(pid.upper())
        accts_by_pid[pid.upper()].append(a)
        ppid = (a.get("parent_parcelid") or pid).upper()
        accts_by_parent[ppid].append(a)
        for ap in a.get("alt_parcelids") or []:
            alt_to_primary[ap.upper()] = pid.upper()

    # Step 1: Collect raw polygons across all 27 sheets with labels & priority
    raw_items = []
    for s in C.ALL_SHEETS:
        feats = G.read_geojsonl(os.path.join(C.VECTORS_DIR, f"s{int(s):02d}_raw.geojsonl"))
        ocr_map = {r["fid"]: r for r in json.load(open(os.path.join(C.OCR_DIR, f"s{int(s):02d}_ocr.json")))}
        prio = SHEET_PRIORITY[s]

        for ft in feats:
            pr = ft["properties"]
            fid = pr["fid"]
            g = shape(ft["geometry"])
            if not g.is_valid:
                g = g.buffer(0)
            if g.is_empty:
                continue

            # Clip softly to town boundary (+20 m buffer)
            gc = g.intersection(bdy_clip)
            mp = G.to_multipolygon(gc)
            if mp is None or mp.area < 15.0:
                continue

            note = None
            if (s, fid) in SKIP_FIDS:
                continue
            raw_txt_chk = (ocr_map[fid].get("raw_text") or "").upper()
            if "PROPERTY MAP" in raw_txt_chk or "ASSESSMENT PURPOSES" in raw_txt_chk:
                continue
            if (s, fid) in MANUAL_FID_OVERRIDES:
                pid, note = MANUAL_FID_OVERRIDES[(s, fid)]
                raw_lbl = ocr_map[fid].get("raw_text", "")
                src = "manual_override"
            elif s == "21" and mp.area / 4046.8564224 > 10.0:
                pid, raw_lbl, src = "21-11A", ocr_map[fid].get("raw_text", ""), "manual_override"
                note = "Sun Valley Association (14.6 ac north of Harlow Hill Rd)"
            else:
                pid, raw_lbl, src = clean_ocr_for_sheet(ocr_map[fid], s, roll_lots_by_map, all_roll_pids)
            if pid and pid in MERGED_LOT_ALIASES:
                pid = MERGED_LOT_ALIASES[pid]

            # Drop unlabeled water/river islands (e.g., Androscoggin islands in TIGER water polygons)
            if pid is None and water_union is not None:
                in_wat = mp.intersection(water_union).area / max(mp.area, 1e-6)
                if in_wat > 0.65:
                    continue
            # Drop unlabeled road slivers / HoughLinesP artifacts / digit loops
            if pid is None:
                if pr.get("is_road_cand") or pr.get("is_water_cand"):
                    continue
                if mp.area < 100.0:  # < 0.025 ac unlabeled noise
                    continue
                if pr.get("compact", 1.0) < 0.08 and pr.get("road_len_m", 0) > 15.0:
                    continue
            # Map `&`-pair alternate lot IDs (`4-8` -> `4-4`?) ONLY for roll lookup, keep geometry labeled!
            raw_items.append({
                "sheet": s,
                "fid": fid,
                "prio": prio,
                "pid": pid,
                "raw_lbl": raw_lbl,
                "src": src,
                "note": note,
                "area_m2": mp.area,
                "is_in_roll": bool(pid and (pid in all_roll_pids or pid in alt_to_primary or pid in accts_by_parent)),
                "geom": mp,
                "source_page": C.SHEETS[s]["pdf_page"],
            })

    print(f"Collected {len(raw_items)} candidate faces across 27 sheets ({sum(1 for x in raw_items if x['pid'])} labeled)")

    # Step 2: Handle priority overlap between sheets (100' > 200' > 500'), AND internal overlaps.
    # Sort: highest scale priority, then verified/in-roll label, then labeled, then area desc!
    raw_items.sort(key=lambda x: (
        -x["prio"],
        -(1 if x["is_in_roll"] else 0),
        -(1 if x["pid"] else 0),
        -(1 if x["src"] == "manual_override" else 0),
        -x["area_m2"],
    ))
    raw_items = zero_overlap_pass(raw_items, crs_mode="utm")
    print(f"After priority zero-overlap pass: {len(raw_items)} non-overlapping faces")

    # Step 3: Remove remaining small unlabeled faces (< 0.05 ac) that sit inside/beside labeled lots
    # and clean tiny interior hole slivers.
    kept = []
    for x in raw_items:
        if x["pid"] is None and x["geom"].area < 200.0:
            continue
        x["geom"] = remove_tiny_holes(x["geom"], min_hole_m2=15.0)
        kept.append(x)

    # Step 4: Dissolve same-parcelid parts (cross-sheet P/O continuations, brook splits, etc.)
    grouped: dict[str, list[dict]] = defaultdict(list)
    unlabeled: list[dict] = []
    for x in kept:
        if x["pid"]:
            # If pid is an alt lot of an `&` pair (`4-8` -> `4-4`, `4-9` -> `4-6`, `5-7` -> `5-2`, etc.),
            # keep its OWN parcelid if we want distinct features, OR record pair_alias during roll join!
            # Keeping distinct `parcelid` avoids merging two non-adjacent lots arbitrarily.
            grouped[x["pid"]].append(x)
        else:
            unlabeled.append(x)

    merged = []
    for pid, grp in grouped.items():
        # Dissolve all parts into one MultiPolygon
        u = unary_union([x["geom"] for x in grp])
        u = remove_tiny_holes(u, min_hole_m2=15.0)
        mp = G.to_multipolygon(u)
        if mp is None or mp.area < 15.0:
            continue
        sheets = sorted({x["sheet"] for x in grp}, key=lambda s: int(s))
        best = max(grp, key=lambda x: (x["prio"], x["area_m2"]))
        m_part, l_part = pid.split("-", 1)
        notes = sorted({x["note"] for x in grp if x.get("note")})
        merged.append({
            "parcelid": pid,
            "map": m_part,
            "lot": l_part,
            "source_sheets": sheets,
            "source_page": C.SHEETS[best["sheet"]]["pdf_page"],
            "label_raw": best["raw_lbl"],
            "label_verified": best["src"] in ("manual_override", "ocr_exact", "po_ocr", "ocr_pid", "ocr_rejoin"),
            "note": "; ".join(notes) if notes else None,
            "geom": mp,
            "is_in_roll": best["is_in_roll"],
            "prio": best["prio"],
        })

    # Add unlabeled faces (> 0.05 ac) with synthetic IDs so coverage stays visible in QA
    for idx, x in enumerate(unlabeled, 1):
        s = x["sheet"]
        merged.append({
            "parcelid": f"{s}-UNL{idx:03d}",
            "map": s,
            "lot": None,
            "source_sheets": [s],
            "source_page": C.SHEETS[s]["pdf_page"],
            "label_raw": x["raw_lbl"] or None,
            "label_verified": False,
            "note": "unlabeled polygon",
            "geom": x["geom"],
            "is_in_roll": False,
            "prio": x["prio"],
        })

    # Step 5: Remove unoccupied interior holes < 200 m^2, re-run UTM zero-overlap just in case
    merged.sort(key=lambda x: (-(1 if x["is_in_roll"] else 0), -(1 if x["lot"] else 0), -x["prio"], -x["geom"].area))
    geoms_tmp, n_holes_rm = remove_unoccupied_small_holes([x["geom"] for x in merged], max_hole_m2=200.0)
    for x, g in zip(merged, geoms_tmp):
        x["geom"] = g
    merged = zero_overlap_pass(merged, crs_mode="utm")
    print(f"Dissolved to {len(merged)} features ({len(grouped)} labeled lots, {len(unlabeled)} unlabeled, {n_holes_rm} small holes filled)")

    # Step 6: Join 2023 tax commitment book accounts (1:1 primary, secondary_accounts JSONB for extras)
    used_accts: set[int] = set()
    # Pass A: Exact match on `parcelid`
    for x in merged:
        pid = x["parcelid"].upper()
        x["primary"] = None
        x["secondary"] = []
        x["tax_roll_match"] = "unmatched"
        cands = [a for a in accts_by_pid.get(pid, []) if a["account"] not in used_accts]
        if cands:
            cands.sort(key=lambda a: (a.get("is_sub_acct", False), -(a.get("total_value") or 0)))
            x["primary"] = cands[0]
            used_accts.add(cands[0]["account"])
            x["tax_roll_match"] = "exact"
            for sa in cands[1:]:
                x["secondary"].append({
                    "account": sa["account"], "parcelid": sa["parcelid"],
                    "owner": sa["owner"], "total_value": sa["total_value"],
                    "tax_amount": sa["tax_amount"], "acres": sa["acres"],
                    "relation": "same_parcelid_sub",
                })
                used_accts.add(sa["account"])

    # Pass B: Parent/sub-account (`23` -> `23-0-1`, `26` -> `26-1`, `42` -> `42A`, `12` -> `12-13`, etc.)
    for x in merged:
        if x["primary"] is not None or not x["lot"]:
            continue
        pid = x["parcelid"].upper()
        # First check exact parent_parcelid match
        cands = [a for a in accts_by_parent.get(pid, []) if a["account"] not in used_accts]
        if not cands:
            # Check prefix match on same map (`42` -> `42A`, `12` -> `12-13`, `23` -> `23-0-1`)
            m_s, l_s = x["map"], x["lot"].upper()
            cands = [
                a for a in roll["accounts"]
                if a.get("account") not in used_accts
                and str(a.get("map")) == m_s
                and (a.get("lot") or "").upper().startswith(l_s)
                and (
                    (a.get("lot") or "").upper() in (f"{l_s}A", f"{l_s}-0-1", f"{l_s}-1")
                    or (len(l_s) >= 2 and re.match(rf"^{re.escape(l_s)}[-/]\d+$", (a.get("lot") or "").upper()))
                )
            ]
        if cands:
            cands.sort(key=lambda a: (a.get("is_sub_acct", False), -(a.get("total_value") or 0)))
            x["primary"] = cands[0]
            used_accts.add(cands[0]["account"])
            x["tax_roll_match"] = "parent_sub"
            for sa in cands[1:]:
                x["secondary"].append({
                    "account": sa["account"], "parcelid": sa["parcelid"],
                    "owner": sa["owner"], "total_value": sa["total_value"],
                    "tax_amount": sa["tax_amount"], "acres": sa["acres"],
                    "relation": "parent_sub",
                })
                used_accts.add(sa["account"])

    # Pass C: Attach remaining `alt_parcelids` (`4-8` -> `4-4`, `4-9` -> `4-6`, `5-7` -> `5-2`, etc.)
    # Note: if `4-8` exists as its own polygon and `4-4` already claimed acct 348, tag `4-8` as `pair_part`!
    by_pid = {x["parcelid"].upper(): x for x in merged}
    for x in merged:
        pid = x["parcelid"].upper()
        if x["primary"] is None and pid in alt_to_primary:
            owner_pid = alt_to_primary[pid]
            if owner_pid in by_pid and by_pid[owner_pid]["primary"] is not None:
                pa = by_pid[owner_pid]["primary"]
                x["tax_roll_match"] = "pair_part"
                x["note"] = (x["note"] + "; " if x["note"] else "") + f"Combined tax acct {pa['account']} ({pa['map_lot_raw']}) linked on {owner_pid}"
                x["tax_account_ref"] = pa["account"]

        # Attach any remaining unused sub-accounts whose `parent_parcelid` matches an already-linked feature!
    for a in roll["accounts"]:
        if a["account"] in used_accts or not a.get("parcelid") or a.get("map") == "100":
            continue
        ppid = (a.get("parent_parcelid") or "").upper()
        # Handle `16-14A-1`..`16-14A-39`, `24-26-1`..`24-26-7`, `12-17-2`..`12-17-3`
        parts = a["parcelid"].upper().split("-")
        candidates_p = [ppid]
        if len(parts) >= 3:
            candidates_p.append(f"{parts[0]}-{parts[1]}")
        for cp in candidates_p:
            if cp in by_pid and by_pid[cp]["primary"] is not None:
                by_pid[cp]["secondary"].append({
                    "account": a["account"], "parcelid": a["parcelid"],
                    "owner": a["owner"], "total_value": a["total_value"],
                    "tax_amount": a["tax_amount"], "acres": a["acres"],
                    "relation": "sub_account_on_parent",
                })
                used_accts.add(a["account"])
                break

    # Step 7: Reproject to WGS84, precision-clean, and run final WGS84 7-dp zero-overlap guard!
    geo_items = []
    for x in merged:
        g_wgs = G.to_multipolygon(G.clean_wgs84(G.to_geo(x["geom"])))
        if g_wgs is None or g_wgs.is_empty:
            continue
        geo_items.append({**x, "geom": g_wgs})
    geo_items.sort(key=lambda x: (-(1 if x["primary"] else 0), -(1 if x["lot"] else 0), -x["geom"].area))
    geo_items = zero_overlap_pass(geo_items, crs_mode="geo")

    # Build output GeoJSONL features
    features = []
    for x in sorted(geo_items, key=lambda z: (int(z["map"]), z["parcelid"])):
        g_wgs = x["geom"]
        calc_ac = round(G.geodesic_area_acres(g_wgs), 4)
        p = x["primary"]
        tax_ac = p.get("acres") if p else None
        ratio = round(calc_ac / tax_ac, 3) if (tax_ac and tax_ac > 0) else None
        features.append({
            "type": "Feature",
            "properties": {
                "parcelid": x["parcelid"],
                "map": str(x["map"]),
                "lot": x["lot"],
                "taxacres": tax_ac,
                "calcacres": calc_ac,
                "area_ratio": ratio,
                "tax_roll_match": x["tax_roll_match"],
                "tax_account": p["account"] if p else None,
                "map_lot_raw": p.get("map_lot_raw") if p else None,
                "owner": p.get("owner") if p else None,
                "mailing_addr": p.get("mailing_addr") if p else None,
                "situs_addr": p.get("situs_addr") if p else None,
                "land_value": p.get("land_value") if p else None,
                "building_value": p.get("building_value") if p else None,
                "exempt_value": p.get("exempt_value") if p else None,
                "total_value": p.get("total_value") if p else None,
                "tax_amount": p.get("tax_amount") if p else None,
                "exemptions": p.get("exemptions") if p else None,
                "deed_ref": p.get("deed_ref") if p else None,
                "secondary_accounts": x["secondary"] if x["secondary"] else None,
                "source_sheets": x["source_sheets"],
                "label_raw": x["label_raw"],
                "label_verified": bool(x["label_verified"]),
                "note": x["note"],
                "source_page": x["source_page"],
                "source_url": C.SOURCE_URL,
                "tax_roll_url": C.COMMITMENT_URL,
            },
            "geometry": mapping(g_wgs),
        })

    G.write_geojsonl(features, C.PARCELS_GEOJSONL, ndigits=7)
    n_linked = sum(1 for ft in features if ft["properties"]["tax_account"] is not None)
    n_pair = sum(1 for ft in features if ft["properties"]["tax_roll_match"] == "pair_part")
    tot_ac = sum(ft["properties"]["calcacres"] for ft in features)
    print(f"Wrote {len(features)} features to {C.PARCELS_GEOJSONL} (linked={n_linked}, pair_part={n_pair}, used_accts={len(used_accts)}, total_ac={tot_ac:,.1f})")

    # Report unlinked accounts by sheet so we can immediately target improvements!
    unlinked = [a for a in roll["accounts"] if a.get("parcelid") and a.get("map") != "100" and a["account"] not in used_accts]
    by_m = defaultdict(list)
    for a in unlinked:
        by_m[str(a["map"])].append(a["lot"])
    print(f"Unlinked non-utility accounts: {len(unlinked)}")
    for m in sorted(by_m.keys(), key=int):
        print(f"  Map {int(m):2d} ({len(by_m[m]):2d}): {sorted(by_m[m])[:20]}")


if __name__ == "__main__":
    main()
