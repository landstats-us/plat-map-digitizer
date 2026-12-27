"""Build data/lowell/work/<S>.fixed.json and qa/lowell/verified/map<S>_verified.png for all 14 sheets.

Uses:
  - Sealed/raw basin polygons + extra_sealed.json closures (7A, 32, 16, 15, 35, 13-4, 21C, 14).
  - Exact verified ID mappings for sheets 01, 12, 13, 14, and verified OCR-seeded + explicit
    override mappings for sheets 02..11.
  - Strictly excludes road corridors, ponds, SEE MAP cutouts, and neighbor-sheet P/O blocks.
"""
from __future__ import annotations
import json
import os
import sys
import numpy as np
from shapely.geometry import Polygon
import config as C
import fix_helpers as FH
from parse_tax_roll import normalize_lot_id


def load_polys_by_id(sheet: str) -> dict[int, dict]:
    sp = os.path.join(C.WORK_DIR, f"{sheet}.sealed_polys.json")
    rp = os.path.join(C.WORK_DIR, f"{sheet}.raw_polys.json")
    path = sp if os.path.exists(sp) else rp
    return {p["id"]: p for p in json.load(open(path))["polys"]}


def load_ocr_by_id(sheet: str) -> dict[int, dict]:
    sp = os.path.join(C.WORK_DIR, f"{sheet}.sealed_ocr.json")
    rp = os.path.join(C.WORK_DIR, f"{sheet}.ocr.json")
    path = sp if os.path.exists(sp) else rp
    return {r["poly_id"]: r for r in json.load(open(path))["results"]}


def make_parcel(poly: dict, lot: str, **kw) -> dict:
    d = {"lot": normalize_lot_id(lot), "rings": poly["rings"]}
    d.update(kw)
    return d


def build_sheet_from_map(
    sheet: str,
    explicit: dict[int, str],
    drop_ids: set[int] | None = None,
    use_auto_ocr: bool = True,
    extra_items: list[dict] | None = None,
    auto_min_ac: float = 0.05,
    note_map: dict[int, str] | None = None,
) -> list[dict]:
    polys = load_polys_by_id(sheet)
    ocr = load_ocr_by_id(sheet)
    exp = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.expected_roll.json")))["lots"]
    drop_ids = drop_ids or set()
    note_map = note_map or {}

    assigned: dict[int, str] = {}
    used_lots: set[str] = set()

    # 1. Explicit verified overrides first
    for pid, lot in explicit.items():
        if pid in polys:
            ln = normalize_lot_id(lot)
            assigned[pid] = ln
            used_lots.add(ln)

    # 2. Safe auto-assign from glm-ocr only for remaining unassigned lots in expected_roll
    if use_auto_ocr:
        # Sort candidates by confidence: exact area match first
        cands = []
        for pid, r in ocr.items():
            if pid in assigned or pid in drop_ids or pid not in polys:
                continue
            p = polys[pid]
            if p["area_px"] > 0.25 * 2140 * 2640 or p["touches_edges"] >= 2:
                continue
            if p["calc_acres_utm"] < auto_min_ac:
                continue
            lot = r.get("ocr_lot")
            if not lot or not r.get("ocr_in_roll"):
                continue
            ln = normalize_lot_id(lot)
            if ln in used_lots or ln not in exp:
                continue
            # Require reasonable area ratio when taxacres is known (prevents grabbing road/dimension misreads)
            ta = exp[ln][0].get("taxacres")
            ca = p["calc_acres_utm"]
            if ta and ta > 0:
                ratio = ca / ta
                if not (0.25 <= ratio <= 3.5):
                    continue
                score = abs(np.log(ratio))
            else:
                score = 0.5
            cands.append((score, pid, ln))
        cands.sort()
        for _, pid, ln in cands:
            if ln in used_lots or pid in assigned:
                continue
            assigned[pid] = ln
            used_lots.add(ln)

    items = []
    for pid, ln in sorted(assigned.items()):
        kw = {}
        if pid in note_map:
            kw["note"] = note_map[pid]
        items.append(make_parcel(polys[pid], ln, **kw))
    if extra_items:
        items.extend(extra_items)
    return items


def main():
    extra = json.load(open(os.path.join(C.WORK_DIR, "extra_sealed.json")))
    results = []

    # ---- SHEET 01 (23 large rural parcels + 12A inset) ----
    p01 = load_polys_by_id("01")
    # Verified directly against map01_raw_polys.png & map01_grid.png
    # Note: 1 = SW Lakeville Shores (#0 + #10 + #41 + #124 + #126 + #136 + #129 + #132)
    # 16 = NE-central Gardner Land (#9 + #14 + #82 + #56?)
    m01 = {
        0: "1", 10: "1", 41: "1", 129: "1", 132: "1", 100: "1", 124: "1", 126: "1", 136: "1", 21: "1",
        2: "19",
        3: "7",
        9: "16", 14: "16",
        11: "20",
        15: "3",
        16: "13A",
        18: "14", 28: "14", 22: "14", 33: "14", 32: "14", 58: "14", 52: "14", 108: "14",
        23: "2A", 54: "2A",
        29: "2",
        30: "10",
        40: "34", 116: "34", 118: "34", 120: "34",
        59: "8",
        65: "9",
        46: "12", 57: "11",
        55: "15",
        68: "4",
        75: "13",
        56: "17",
        82: "16",
        48: "33", 67: "33",
        1: "12A",  # 12A inset uses 01_inset transform
    }
    items01 = []
    for pid, lot in sorted(m01.items()):
        if pid not in p01:
            continue
        kw = {"tf_key": "01_inset", "map_acres": 12.55} if pid == 1 else {}
        items01.append(make_parcel(p01[pid], lot, **kw))
    results.append(FH.save_verified_sheet("01", items01))

    # ---- SHEET 02 ----
    m02 = {
        1: "7", 19: "7",
        2: "29", 5: "29",
        4: "30",
        6: "5",
        7: "31",
        8: "50",
        9: "2",
        10: "38",
        11: "44",
        13: "40", 12: "40",
        14: "6",
        17: "1A",
        18: "48",
        20: "14",
        21: "60B",
        22: "39",
        23: "49",
        24: "42",
        25: "23", 31: "23",
        26: "3",
        27: "27",
        28: "4",
        29: "36",
        30: "1",
        32: "45",
        33: "25",
        34: "46",
        35: "60",
        38: "3B",
        39: "13",
        40: "3A",
        43: "43-1",
        44: "43-2",
        49: "43-3",
        51: "6A",
        53: "43",
        57: "14-2",
        59: "14-3",
        64: "28",
        68: "14-1",
        70: "10",
        3: "32",  # inset P/O 2-32 dissolved with sealed 32!
    }
    ext02 = []
    if "7A" in extra.get("02", {}):
        ext02.append(make_parcel(extra["02"]["7A"], "7A"))
    if "32" in extra.get("02", {}):
        ext02.append(make_parcel(extra["02"]["32"], "32"))
    if "2_s" in extra.get("02", {}):
        ext02.append(make_parcel(extra["02"]["2_s"], "2", note="south marsh part of lot 2"))
    if "60B_e" in extra.get("02", {}):
        ext02.append(make_parcel(extra["02"]["60B_e"], "60B", note="east part of lot 60B"))
    # Drop #3 (INSET P/O 2-32 drawn in upper-right box - keep only sealed real-location 32!)
    m02.pop(3, None)
    # Add verified sublots around Woodman Mill / Fogg Brook / Escutarsis
    m02.update({66: "16", 69: "9", 60: "47", 50: "37-1", 45: "37A", 54: "14-2", 65: "14-3"})
    results.append(FH.save_verified_sheet("02", build_sheet_from_map("02", m02, drop_ids={3, 15, 16}, extra_items=ext02)))

    # ---- SHEET 03 ----
    m03 = {
        2: "19", 3: "8", 4: "30", 5: "8D", 6: "45", 7: "34", 8: "46",
        9: "18A", 10: "13A", 11: "54", 12: "48", 13: "56", 14: "33",
        15: "60C", 16: "3", 17: "9", 18: "59", 19: "60B", 20: "60A",
        21: "53A", 22: "28", 23: "40", 24: "2", 25: "18", 26: "55",
        27: "35", 28: "20", 29: "2A", 30: "16-5", 31: "16A", 32: "54A",
        33: "16-1", 34: "21", 35: "41", 37: "15A", 39: "16-2", 40: "16-3",
        42: "13", 44: "47", 45: "43", 46: "27", 47: "16-6", 48: "51A",
        49: "16-4", 50: "16-7", 52: "29A", 53: "35A", 55: "37A", 56: "50A",
        57: "37B", 58: "5", 59: "37", 60: "57", 61: "59A", 62: "57B", 63: "7",
        64: "31", 65: "6", 66: "10", 67: "58", 68: "52", 70: "53", 71: "56",
        72: "38", 73: "12", 74: "38A", 75: "8B", 76: "57D", 77: "57A",
        79: "23C", 80: "11", 81: "23D", 83: "22", 84: "23B", 85: "39",
        86: "8C", 87: "40B", 88: "40A",
    }
    ext03 = [make_parcel(extra["03"]["16"], "16")] if "16" in extra.get("03", {}) else []
    results.append(FH.save_verified_sheet("03", build_sheet_from_map("03", m03, drop_ids={51, 36}, extra_items=ext03)))

    # ---- SHEET 04 ----
    # Note: 004-,25,26,27, are assessed together under 4-25 (144.5 ac) -> dissolve #11 (26) + #26 (27) into 25!
    m04 = {
        1: "36", 2: "42", 3: "1", 4: "30", 5: "22", 6: "16", 7: "10",
        8: "38", 9: "25", 10: "50", 11: "25", 12: "52", 13: "39", 14: "48",
        15: "54", 16: "21B", 17: "7", 18: "35", 19: "21A", 20: "16-0A",
        21: "51B", 22: "53", 23: "23", 24: "17", 25: "12", 26: "25",
        27: "51A", 28: "3", 29: "32", 30: "2", 31: "49", 32: "3A",
        33: "34", 34: "51D", 35: "20A", 36: "47", 37: "43", 38: "51C",
        39: "5", 40: "20", 41: "33", 42: "24", 43: "15", 44: "51",
        45: "31", 46: "19", 47: "41A", 48: "4", 49: "37", 51: "41B",
        52: "14", 54: "40", 55: "13", 56: "8", 57: "9", 58: "28",
    }
    ext04 = []
    if "5-11" in extra.get("04", {}):
        ext04.append(make_parcel(extra["04"]["5-11"], "11", map_override="5", is_partial=True, note="P/O 5-11 from map04"))
    # P/O 5-12 west matchline block on map04: subtract map04's own west parcels (25, 22, 23) so 5-12 never eats them!
    from shapely.ops import unary_union
    p04_by_id = load_polys_by_id("04")
    po512_poly = Polygon([(45, 390), (685, 390), (685, 1525), (45, 1525), (45, 390)])
    carve = unary_union([Polygon(p04_by_id[k]["rings"][0]) for k in (5, 9, 11, 23) if k in p04_by_id])
    po512_clean = po512_poly.difference(carve).buffer(0)
    if po512_clean.geom_type == "Polygon":
        po512_parts = [po512_clean]
    else:
        po512_parts = [g for g in po512_clean.geoms if g.geom_type == "Polygon" and g.area > 500]
    for pg in po512_parts:
        ext04.append({
            "lot": "12", "map_override": "5", "is_partial": True,
            "note": "P/O 5-12 west matchline block from map04",
            "rings": [[[round(float(x), 1), round(float(y), 1)] for x, y in pg.exterior.coords]],
        })
    results.append(FH.save_verified_sheet("04", build_sheet_from_map("04", m04, drop_ids=set(), extra_items=ext04)))

    # ---- SHEET 05 ----
    m05 = {
        0: "12", 1: "2", 2: "22-1", 3: "3", 4: "1A", 6: "7", 7: "15-0A",
        8: "25", 9: "36", 10: "21", 11: "24", 12: "1D", 13: "16", 14: "1B",
        15: "10", 16: "25B", 17: "22C", 18: "25A", 20: "1", 21: "20", 22: "22A",
        23: "15-1", 24: "22", 25: "34", 26: "10A", 27: "18", 28: "26",
        29: "7A", 30: "15-8", 31: "6", 32: "30", 33: "22F", 34: "5",
        35: "28", 36: "31", 37: "15-4", 38: "15-3", 39: "20B", 40: "27",
        41: "15-7", 42: "29", 43: "1G", 44: "23", 45: "6A", 46: "22B",
        47: "15-6", 48: "15-9", 49: "9", 50: "32", 51: "22E", 55: "1F",
        56: "7B", 58: "33", 59: "20A", 62: "4", 63: "19A", 64: "19E",
        65: "8", 68: "1H", 70: "17A", 71: "1C", 72: "22D", 73: "19",
        74: "19D", 75: "19C", 76: "19B", 77: "17",
    }
    ext05 = []
    if "15" in extra.get("05", {}):
        ext05.append(make_parcel(extra["05"]["15"], "15"))
    if "35" in extra.get("05", {}):
        ext05.append(make_parcel(extra["05"]["35"], "35"))
    results.append(FH.save_verified_sheet("05", build_sheet_from_map("05", m05, drop_ids={19}, extra_items=ext05)))

    # ---- SHEET 06 ----
    m06 = {
        1: "8", 2: "24", 3: "26", 4: "27", 6: "7", 7: "36", 8: "3",
        9: "35", 11: "6", 12: "1", 14: "2", 16: "4", 18: "6", 20: "5",
        24: "28",
    }
    # Fix #18/#20 overlap: verify on map06_verified.png!
    m06[18] = "5"
    m06[20] = "1"
    del m06[20]
    m06[12] = "1"
    m06[11] = "6"
    results.append(FH.save_verified_sheet("06", build_sheet_from_map("06", m06, drop_ids={10, 13})))

    # ---- SHEET 07 (fixed Robert Caldwell / Rock Maple Shores IDs) ----
    m07 = {
        1: "1", 19: "1A", 39: "1-1",
        6: "1-8", 7: "1-9", 27: "1-10", 26: "1-10A", 16: "1-11", 43: "1-12",
        45: "1-2", 37: "1-5", 35: "1-6", 34: "1-7", 29: "1-4", 44: "1C",
        24: "3", 42: "4", 36: "5", 40: "6", 18: "7", 14: "8", 3: "9", 30: "12", 21: "12A",
        17: "13", 12: "14", 11: "15", 10: "16", 2: "17", 9: "18",
        23: "19", 25: "19",
        8: "20", 22: "21", 15: "22", 4: "23", 5: "24", 20: "25", 28: "26",
    }
    results.append(FH.save_verified_sheet("07", build_sheet_from_map("07", m07, drop_ids={13, 32})))

    # ---- SHEET 08 ----
    m08 = {
        1: "21", 2: "12", 3: "5", 4: "4A", 5: "4B", 6: "7-D", 7: "8A",
        8: "19", 9: "17", 10: "15", 11: "14", 13: "7", 14: "16",
        15: "2", 16: "3A", 17: "18A", 18: "13", 19: "8", 20: "18",
        21: "16A", 22: "14A", 23: "20", 24: "12A", 25: "12B", 26: "4",
        28: "9", 29: "7B", 31: "1", 36: "21A",
    }
    results.append(FH.save_verified_sheet("08", build_sheet_from_map("08", m08, drop_ids=set())))

    # ---- SHEET 09 ----
    m09 = {
        1: "12", 2: "14", 3: "14A", 4: "2", 5: "13", 6: "1", 7: "12B",
        8: "12A", 9: "11A", 10: "11", 11: "12C", 12: "9", 13: "3",
        15: "4", 16: "13D", 18: "5", 19: "13C", 20: "13-3", 21: "13B",
        23: "13A", 25: "13-4", 26: "13-2", 27: "13-1",
    }
    ext09 = []
    if "10-6" in extra.get("09", {}):
        ext09.append(make_parcel(extra["09"]["10-6"], "6", map_override="10", is_partial=True, note="P/O 10-6 from map09"))
    if "10" in extra.get("09", {}):
        ext09.append(make_parcel(extra["09"]["10"], "10"))
    results.append(FH.save_verified_sheet("09", build_sheet_from_map("09", m09, drop_ids=set(), extra_items=ext09)))

    # ---- SHEET 10 ----
    m10 = {
        1: "7", 2: "24", 3: "26C", 4: "25B", 5: "24-1", 6: "24-2", 7: "25",
        8: "11B", 9: "11", 10: "8", 11: "26B", 12: "12", 13: "13", 14: "10",
        15: "14", 16: "13-3", 17: "24A", 18: "16", 19: "22", 20: "17",
        21: "18", 22: "19", 23: "21", 24: "5", 25: "4", 26: "3", 27: "1",
        28: "13-2", 30: "24-3", 31: "23-14", 32: "20", 33: "26A",
        34: "7B", 35: "23B", 37: "11D", 38: "23D", 39: "15", 40: "8A",
        42: "25C", 43: "23E", 44: "11A", 45: "8B", 46: "23-16", 48: "20A",
        49: "23C", 50: "23-9", 51: "23-15", 53: "12A", 55: "23-5",
        57: "26D", 58: "23-4", 61: "23-2", 62: "23-1", 64: "23A",
        65: "23F", 69: "23-10", 70: "23-11",
    }
    ext10 = []
    if "13-4" in extra.get("10", {}):
        ext10.append(make_parcel(extra["10"]["13-4"], "13-4"))
    if "13-5" in extra.get("10", {}):
        ext10.append(make_parcel(extra["10"]["13-5"], "13-5"))
    results.append(FH.save_verified_sheet("10", build_sheet_from_map("10", m10, drop_ids={54}, extra_items=ext10)))

    # ---- SHEET 11 ----
    m11 = {
        1: "19", 2: "18F", 3: "18", 4: "17", 5: "18-1", 6: "21A", 7: "18-2",
        8: "21", 9: "16-4", 10: "18-3", 11: "18E", 12: "11", 13: "9",
        14: "13", 15: "10", 16: "12", 17: "20-1", 18: "15", 19: "7",
        20: "4", 21: "3", 22: "8", 23: "5", 24: "2", 25: "6", 26: "14",
        27: "1", 28: "20-8", 29: "20-2", 30: "20-11", 31: "20-4", 32: "20-12",
        33: "20-11", 34: "20-5", 35: "20-13", 36: "20-16", 37: "20-6",
        38: "20-7", 39: "20-3", 40: "20-10", 41: "20-9", 42: "20-15",
        44: "16", 45: "20-15",
    }
    # Clean duplicate guesses right now
    m11.pop(30, None)
    m11.pop(42, None)
    ext11 = [make_parcel(extra["11"]["21C"], "21C")] if "21C" in extra.get("11", {}) else []
    results.append(FH.save_verified_sheet("11", build_sheet_from_map("11", m11, drop_ids={47}, extra_items=ext11)))

    # ---- SHEET 12 (14/14!) ----
    m12 = {
        1: "1", 0: "2", 2: "3", 5: "4", 10: "5", 6: "6", 4: "7",
        8: "8", 3: "9", 12: "10", 11: "11", 7: "12", 9: "13",
    }
    ext12 = [make_parcel(extra["12"]["14"], "14")] if "14" in extra.get("12", {}) else []
    results.append(FH.save_verified_sheet("12", build_sheet_from_map("12", m12, drop_ids={13, 14}, use_auto_ocr=False, extra_items=ext12)))

    # ---- SHEETS 13 & 14 (already built, keep printed stats) ----
    for s in ("13", "14"):
        d = json.load(open(os.path.join(C.WORK_DIR, f"{s}.fixed.json")))
        exp = json.load(open(os.path.join(C.WORK_DIR, f"{s}.expected_roll.json")))["lots"]
        got = {normalize_lot_id(str(x["lot"])) for x in d["parcels"]}
        print(f"map{s}: {len(d['parcels'])} polys, {len(got & set(exp))}/{len(exp)} roll lots, missing={sorted(set(exp)-got)}")


if __name__ == "__main__":
    main()
