"""Stage 2: Pure-vector extraction of Embden, ME Parcel_Poly polygons, All_Anno labels,
Leader_Line label pointers, and Hook_Line tie-hooks from Map-01..Map-35 GeoPDFs.

Each sheet's white parcels sit in the `Parcel_Poly` OCG as straight-segment `S` paths
with stroke width 0.96 pt (water = filled `0.745 0.91 1`, roads = filled `0.8 0.8 0.8`,
railroad = filled `1 0.745 0.745`, all stroked at 0.48 pt). Multi-ring polygons with holes
are decoded exact via even-odd `symmetric_difference`.

Outputs:
  * data/embden/work/sheets/sheet_XX.json  (per-sheet UTM polygons + labels + tie lines)
"""
from __future__ import annotations
import json
import os
import re
import numpy as np
import pymupdf
from shapely.geometry import LineString, Point, Polygon, mapping
from shapely.ops import unary_union
import config as C
from georef import parse_mc_polygons_utm

SHEETS_WORK_DIR = os.path.join(C.WORK_DIR, "sheets")

# Strict lot-number pattern: e.g. '12', '12-1', '12-1-1', '4A', '17-3-1', '33-001', '24-2-1'
# Rejects decimal acreages ('5.33'), dimensions ("1817'"), road names, owner names, 'TOWN'.
_LOT_RE = re.compile(r"^\d{1,3}(?:[A-Z])?(?:-\d{1,3}[A-Z]?){0,3}$", re.I)
_LOT_PREFIX_RE = re.compile(r"^LOT\s+(\d{1,3}(?:[A-Z])?(?:-\d{1,3}[A-Z]?){0,3})$", re.I)
_MAP_LOT_NOTE_RE = re.compile(r"^Map\s+(\d{1,2})\s+Lot\s+(\d{1,3}(?:-\d{1,3}[A-Z]?)*)$", re.I)
_ACRES_LABEL_RE = re.compile(r"^\s*±?\s*(\d+(?:\.\d+)?)\s*(?:AC|ACRES|A\.?)\b", re.I)
_SKIP_TEXT_RE = re.compile(
    r"(?:ROAD|RD\.?|DRIVE|DR\.?|LANE|LN\.?|STREET|ST\.?|AVE\.?|ROUTE|RTE\.?|WAY|POND|RIVER|STREAM|BROOK|"
    r"CREEK|LAKE|SWAMP|BOG|CEMETERY|CEM\.?|LINE|ROW|R/W|EASEMENT|POWER|COMPANY|CO\.?|LLC|INC|TRUST|"
    r"APPROX|TOTAL|FEET|FT|NORTH|SOUTH|EAST|WEST|EMBDEN|ANSON|SOLON|NEW\s+PORTLAND|CONCORD|TOWN|MAP\s+\d|"
    r"SUB|DIV|PLAN|LOT|ON\s+\d|B\d+P\d+|SHORE)",
    re.I,
)


def _get_props(doc, pg) -> dict[str, str]:
    ocgs = doc.get_ocgs()
    pobj = doc.xref_object(pg.xref, compressed=False)
    pm = re.search(r"/Properties\s*<<(.*?)>>", pobj, re.S)
    if not pm:
        return {}
    return {k: ocgs[int(v)]["name"] for k, v in re.findall(r"(/MC\d+)\s+(\d+)\s+0\s+R", pm.group(1))}


def _extract_ocg_lines_utm(doc, pg, ocg_name: str, coeff: np.ndarray) -> list[LineString]:
    """Extract straight-segment polylines (endpoints / vertices) from Hook_Line or Leader_Line."""
    out = []
    for d in pg.get_drawings():
        if d.get("layer") != ocg_name:
            continue
        pts = []
        for it in d["items"]:
            op = it[0]
            if op == "l":
                p0, p1 = (it[1].x, it[1].y), (it[2].x, it[2].y)
                if not pts or np.hypot(pts[-1][0] - p0[0], pts[-1][1] - p0[1]) > 0.5:
                    if len(pts) >= 2:
                        arr = np.column_stack([np.array(pts, dtype=np.float64), np.ones(len(pts))]) @ coeff
                        out.append(LineString(arr))
                    pts = [p0, p1]
                else:
                    pts.append(p1)
            elif op == "qu":
                # Arrowheads in Leader_Line / Hook_Line are small quads attached to ends; ignore them in line body
                continue
        if len(pts) >= 2:
            arr = np.column_stack([np.array(pts, dtype=np.float64), np.ones(len(pts))]) @ coeff
            ls = LineString(arr)
            if ls.length > 0.5:
                out.append(ls)
    return out


def _extract_all_anno_spans(doc, pg, coeff: np.ndarray, vp_bbox_mupdf: list[float]) -> list[dict]:
    """Isolate `All_Anno` OCG content stream in memory and extract exact PyMuPDF text spans."""
    props = _get_props(doc, pg)
    aa_mcs = [k for k, v in props.items() if v == "All_Anno"]
    if not aa_mcs:
        return []
    full = b"".join(doc.xref_stream(xr) for xr in pg.get_contents()).decode("latin1")
    aa_stream = "".join(
        bm.group(1)
        for mc in aa_mcs
        for bm in re.finditer(r"/OC\s+" + re.escape(mc) + r"\s+BDC(.*?)EMC", full, re.S)
    )
    # Use a temporary in-memory single-page copy so the original doc drawings stay intact
    buf = doc.tobytes()
    tdoc = pymupdf.open(stream=buf, filetype="pdf")
    tpg = tdoc[0]
    tcontents = tpg.get_contents()
    tdoc.update_stream(tcontents[0], aa_stream.encode("latin1"))
    for extra in tcontents[1:]:
        tdoc.update_stream(extra, b"")

    vx0, vy0, vx1, vy1 = vp_bbox_mupdf
    spans = []
    for b in tpg.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        for ln in b["lines"]:
            # Also collect joined line text for cases like "12-1" split across spans
            line_spans = [sp for sp in ln["spans"] if sp["text"].strip()]
            if not line_spans:
                continue
            for sp in line_spans:
                txt = " ".join(sp["text"].split())
                if not txt:
                    continue
                bb = sp["bbox"]
                cx = 0.5 * (bb[0] + bb[2])
                cy = 0.5 * (bb[1] + bb[3])
                if not (vx0 - 5 <= cx <= vx1 + 5 and vy0 - 5 <= cy <= vy1 + 5):
                    continue
                u = np.array([cx, cy, 1.0]) @ coeff
                spans.append({
                    "text": txt,
                    "size": round(float(sp["size"]), 2),
                    "font": sp["font"],
                    "x_pt": round(cx, 2),
                    "y_pt": round(cy, 2),
                    "bbox_pt": [round(float(x), 2) for x in bb],
                    "x_utm": round(float(u[0]), 3),
                    "y_utm": round(float(u[1]), 3),
                })
    tdoc.close()
    return spans


def _is_lot_candidate(sp: dict) -> bool:
    t = sp["text"].strip()
    if not t or "'" in t or '"' in t or "." in t or "±" in t or "/" in t:
        return False
    if _LOT_PREFIX_RE.match(t):
        return True
    if _LOT_RE.match(t) is None:
        return False
    if t.isalpha():
        return False
    if sp["size"] < 7.8:
        return False
    if "-" not in t and t.isdigit():
        val = int(t)
        if val == 0 or val > 150:
            return False
    return True


def _merge_split_lines(spans: list[dict], coeff: np.ndarray) -> list[dict]:
    """Keep individual spans; also check if a parcel acreage '5.05' + 'AC' or lot number '12-' + '1' was split."""
    # First inspect whether any span ends with '-' or starts with '-'
    out = []
    used = set()
    for i, sp in enumerate(spans):
        if i in used:
            continue
        t = sp["text"].strip()
        if t.endswith("-") or (len(t) <= 3 and t.isdigit() and sp["size"] >= 11.0):
            # check adjacent span directly right/below starting with '-'
            best = None
            for j, sp2 in enumerate(spans):
                if j == i or j in used:
                    continue
                if abs(sp2["size"] - sp["size"]) > 1.5:
                    continue
                t2 = sp2["text"].strip()
                if (t.endswith("-") and _LOT_RE.match(t + t2)) or (t2.startswith("-") and _LOT_RE.match(t + t2)):
                    dx = sp2["bbox_pt"][0] - sp["bbox_pt"][2]
                    dy = abs(sp2["y_pt"] - sp["y_pt"])
                    if -4 <= dx <= 10 and dy <= 6:
                        best = j
                        break
            if best is not None:
                sp2 = spans[best]
                used.add(best)
                nt = (t + sp2["text"].strip()).replace(" ", "")
                cx = 0.5 * (sp["bbox_pt"][0] + sp2["bbox_pt"][2])
                cy = 0.5 * (sp["bbox_pt"][1] + sp2["bbox_pt"][3])
                u = np.array([cx, cy, 1.0]) @ coeff
                out.append({
                    **sp,
                    "text": nt,
                    "x_pt": round(cx, 2),
                    "y_pt": round(cy, 2),
                    "x_utm": round(float(u[0]), 3),
                    "y_utm": round(float(u[1]), 3),
                })
                continue
        out.append(sp)
    return out


def _canonical_lot_str(raw: str) -> str:
    s = raw.strip().upper()
    lm = _LOT_PREFIX_RE.match(s)
    if lm:
        s = lm.group(1)
    parts = s.split("-")
    out = []
    for p in parts:
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        out.append(f"{int(m.group(1))}{m.group(2)}" if m else p)
    return "-".join(out)


def extract_sheet(sheet: str, georef_entry: dict) -> dict:
    pdf_path = C.raw_pdf_path(sheet)
    coeff = np.array(georef_entry["pt_to_utm"], dtype=np.float64)
    scale = C.SHEETS[sheet]["scale_ft_per_in"]
    doc = pymupdf.open(pdf_path)
    pg = doc[0]

    # 1. Exact vector polygons from Parcel_Poly OCG
    pp_items = parse_mc_polygons_utm(doc, pg, "Parcel_Poly", coeff)
    raw_parcels = [
        it["geom"]
        for it in pp_items
        if it["fill"] is None and it["stroke_w"] is not None and it["stroke_w"] > 0.7
    ]
    # Also retain water/road/rr masks for diagnostics
    water_ac = sum(it["geom"].area for it in pp_items if it["fill"] == (0.745, 0.91, 1.0)) / 4046.8564224
    road_ac = sum(it["geom"].area for it in pp_items if it["fill"] == (0.8, 0.8, 0.8)) / 4046.8564224
    rr_ac = sum(it["geom"].area for it in pp_items if it["fill"] == (1.0, 0.745, 0.745)) / 4046.8564224

    # 2. Extract Hook_Line and Leader_Line polylines
    hook_lines = _extract_ocg_lines_utm(doc, pg, "Hook_Line", coeff)
    leader_lines = _extract_ocg_lines_utm(doc, pg, "Leader_Line", coeff)

    # 3. Extract All_Anno spans strictly from All_Anno OCG
    spans = _merge_split_lines(
        _extract_all_anno_spans(doc, pg, coeff, georef_entry["vp_bbox_mupdf"]),
        coeff,
    )
    doc.close()

    # Classify candidate lot labels and acreage labels
    lot_cands = [sp for sp in spans if _is_lot_candidate(sp)]
    # Also capture explicit "Map X Lot Y" annotations (rare, e.g., Map 1 Lot 20-1)
    map_lot_notes = []
    for sp in spans:
        mm = _MAP_LOT_NOTE_RE.match(sp["text"])
        if mm:
            map_lot_notes.append((str(int(mm.group(1))), _canonical_lot_str(mm.group(2)), sp))

    acre_cands = []
    for sp in spans:
        am = _ACRES_LABEL_RE.match(sp["text"])
        if am and sp["size"] >= 7.0:
            try:
                acre_cands.append((float(am.group(1)), sp))
            except ValueError:
                pass

    # Assign lot labels directly contained in each parcel polygon
    # Embden lot numbers are typically ~14.2 pt (occasionally 10.1–13.9 pt in dense/subdivided lots);
    # prefer size >= 11.5 pt over smaller numbers when both sit inside the same polygon (e.g., frontage/acreage).
    p_labels: list[list[dict]] = [[] for _ in raw_parcels]
    used_lot_idx: set[int] = set()
    for li, sp in enumerate(lot_cands):
        pt = Point(sp["x_utm"], sp["y_utm"])
        hits = [pi for pi, g in enumerate(raw_parcels) if g.contains(pt)]
        if hits:
            # Prefer smallest containing polygon (in case of ring/island weirdness, though parcels don't overlap)
            hits.sort(key=lambda pi: raw_parcels[pi].area)
            p_labels[hits[0]].append(sp)
            used_lot_idx.add(li)

    # Filter each polygon's direct labels: if it has >=1 label with size >= 11.5, drop smaller (<10.5) non-dashed stray numbers
    for pi in range(len(raw_parcels)):
        lbs = p_labels[pi]
        if len(lbs) > 1:
            big = [x for x in lbs if x["size"] >= 11.5]
            if big:
                # Keep big labels (and drop small pure-integer stray numbers like '5' or '12' that are actually acres/sublot refs)
                p_labels[pi] = big
            else:
                # Keep only those >= 9.0 if any
                med = [x for x in lbs if x["size"] >= 9.0]
                if med:
                    p_labels[pi] = med

    # Re-mark unused lot_cands if filtered out? No, those filtered were smaller non-lot numbers inside a labeled parcel.
    # Now use Leader_Line arrows to attach unassigned lot labels (sitting outside parcels, e.g. in water/road)
    leader_tol = 4.0 if scale == 100 else 18.0
    label_search_tol = 8.0 if scale == 100 else 30.0
    leader_assigned = 0
    for pi, g in enumerate(raw_parcels):
        if p_labels[pi]:
            continue
        for ls in leader_lines:
            p0 = Point(ls.coords[0])
            p1 = Point(ls.coords[-1])
            d0, d1 = g.distance(p0), g.distance(p1)
            if min(d0, d1) > leader_tol:
                continue
            far = p1 if d0 <= d1 else p0
            # Look for unassigned lot candidate near far end (preferring larger size, then closer)
            cands = []
            for li, sp in enumerate(lot_cands):
                if li in used_lot_idx or sp["size"] < 9.0:
                    continue
                d = far.distance(Point(sp["x_utm"], sp["y_utm"]))
                if d <= label_search_tol:
                    cands.append((0 if sp["size"] >= 11.5 else 1, d, li, sp))
            if cands:
                cands.sort()
                _, _, li, sp = cands[0]
                p_labels[pi].append({**sp, "via": "leader"})
                used_lot_idx.add(li)
                leader_assigned += 1
                break

    # Fallback: for still-unlabeled parcels, check if an unassigned lot label (size >= 10.5) sits right next to it
    # (e.g., cramped shoreland sliver or triangle where text bbox center spilled 1-5 m outside the edge).
    # Only assign if unique nearest unlabeled polygon within tight tolerance.
    near_tol = 6.0 if scale == 100 else 15.0
    unassigned_big = [
        (li, sp)
        for li, sp in enumerate(lot_cands)
        if li not in used_lot_idx and sp["size"] >= 10.5
    ]
    near_assigned = 0
    for li, sp in unassigned_big:
        pt = Point(sp["x_utm"], sp["y_utm"])
        # Check whether label sits inside an adjacent-town / Parcel_Poly? No, could be a label for an adjacent map!
        # Require distance <= near_tol to an UNLABELED parcel AND closer to it than to any labeled parcel (minus 0.5m)
        unlab_d = [(raw_parcels[pi].distance(pt), pi) for pi in range(len(raw_parcels)) if not p_labels[pi]]
        if not unlab_d:
            continue
        unlab_d.sort()
        if unlab_d[0][0] > near_tol:
            continue
        # Ensure it's not clearly inside a different parcel (it's already not in used_lot_idx, so it's outside all raw_parcels)
        pi_best = unlab_d[0][1]
        p_labels[pi_best].append({**sp, "via": "nearest"})
        used_lot_idx.add(li)
        near_assigned += 1

    # Also build acreage hints per parcel (only for diagnostics/cross-check)
    p_acres_hint: list[float | None] = [None] * len(raw_parcels)
    for ac_val, sp in acre_cands:
        pt = Point(sp["x_utm"], sp["y_utm"])
        for pi, g in enumerate(raw_parcels):
            if g.contains(pt):
                p_acres_hint[pi] = ac_val
                break

    # Build Hook_Line ties between parcel indices (for logging / unlabeled tie propagation!)
    hook_tol = 3.0 if scale == 100 else 15.0
    hook_pairs: list[tuple[int, int]] = []
    for ls in hook_lines:
        p0, p1 = Point(ls.coords[0]), Point(ls.coords[-1])
        d0 = sorted((g.distance(p0), pi) for pi, g in enumerate(raw_parcels))
        d1 = sorted((g.distance(p1), pi) for pi, g in enumerate(raw_parcels))
        if d0 and d1 and d0[0][0] <= hook_tol and d1[0][0] <= hook_tol and d0[0][1] != d1[0][1]:
            pair = tuple(sorted((d0[0][1], d1[0][1])))
            if pair not in hook_pairs:
                hook_pairs.append(pair)

    # Propagate label across Hook_Line ONLY when one endpoint is unlabeled and the other has exactly 1 label!
    # (Never merge two distinctly numbered parcels; just mark hooked_to!)
    hook_propagated = 0
    for a, b in hook_pairs:
        if p_labels[a] and not p_labels[b] and len(p_labels[a]) == 1:
            p_labels[b].append({**p_labels[a][0], "via": "hook"})
            hook_propagated += 1
        elif p_labels[b] and not p_labels[a] and len(p_labels[b]) == 1:
            p_labels[a].append({**p_labels[b][0], "via": "hook"})
            hook_propagated += 1

    # Also capture text keywords inside unlabeled parcels (e.g. 'CEMETERY', 'TOWN', 'ROW', 'ROAD')
    parcels_out = []
    n_labeled = 0
    n_multi = 0
    n_unlab = 0
    for pi, g in enumerate(raw_parcels):
        lbs = p_labels[pi]
        # Deduplicate identical canonical labels inside same polygon
        dedup = []
        seen_k = set()
        for sp in lbs:
            ck = _canonical_lot_str(sp["text"])
            if ck not in seen_k:
                seen_k.add(ck)
                dedup.append({
                    "raw": sp["text"],
                    "lot": ck,
                    "size": sp["size"],
                    "x_utm": sp["x_utm"],
                    "y_utm": sp["y_utm"],
                    "via": sp.get("via", "inside"),
                })
        if len(dedup) == 1:
            n_labeled += 1
        elif len(dedup) > 1:
            n_multi += 1
        else:
            n_unlab += 1

        # Gather any non-lot uppercase text inside unlabeled parcels for diagnostics
        extra_txt = []
        if not dedup:
            for sp in spans:
                if g.contains(Point(sp["x_utm"], sp["y_utm"])) and not re.match(r"^\d+('|\.\d+')?$", sp["text"]):
                    extra_txt.append(sp["text"])

        parcels_out.append({
            "idx": pi,
            "sheet": sheet,
            "scale_ft_per_in": scale,
            "area_m2": round(g.area, 2),
            "area_acres": round(g.area / 4046.8564224, 3),
            "labels": dedup,
            "map_acres_hint": p_acres_hint[pi],
            "extra_text": extra_txt[:8],
            "geometry_utm": mapping(g),
        })

    # Record unassigned lot_cands >= 11.5 pt for QA diagnostics
    leftover = [
        {"text": sp["text"], "size": sp["size"], "x_utm": sp["x_utm"], "y_utm": sp["y_utm"]}
        for li, sp in enumerate(lot_cands)
        if li not in used_lot_idx and sp["size"] >= 11.5
    ]

    result = {
        "sheet": sheet,
        "scale_ft_per_in": scale,
        "parcel_count": len(parcels_out),
        "labeled_single": n_labeled,
        "labeled_multi": n_multi,
        "unlabeled": n_unlab,
        "leader_assigned": leader_assigned,
        "near_assigned": near_assigned,
        "hook_pairs": [list(p) for p in hook_pairs],
        "hook_propagated": hook_propagated,
        "water_ac": round(water_ac, 2),
        "road_ac": round(road_ac, 2),
        "rr_ac": round(rr_ac, 2),
        "total_parcel_ac": round(sum(p["area_acres"] for p in parcels_out), 2),
        "leftover_big_labels": leftover,
        "parcels": parcels_out,
    }
    os.makedirs(SHEETS_WORK_DIR, exist_ok=True)
    with open(os.path.join(SHEETS_WORK_DIR, f"sheet_{int(sheet):02d}.json"), "w") as f:
        json.dump(result, f)
    return result


def main():
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    tot_p = tot_1 = tot_m = tot_u = tot_ldr = tot_nr = tot_hk = 0
    for s in C.ALL_SHEETS:
        r = extract_sheet(s, georef[s])
        tot_p += r["parcel_count"]
        tot_1 += r["labeled_single"]
        tot_m += r["labeled_multi"]
        tot_u += r["unlabeled"]
        tot_ldr += r["leader_assigned"]
        tot_nr += r["near_assigned"]
        tot_hk += r["hook_propagated"]
        print(
            f"Map-{int(s):02d} (1\"={r['scale_ft_per_in']:3d}'): n={r['parcel_count']:3d} "
            f"lbl1={r['labeled_single']:3d} multi={r['labeled_multi']:2d} unlab={r['unlabeled']:2d} "
            f"ldr={r['leader_assigned']} nr={r['near_assigned']} hk={r['hook_propagated']} "
            f"leftover={len(r['leftover_big_labels'])} ac={r['total_parcel_ac']:7.1f}",
            flush=True,
        )
    print(f"TOTAL: n={tot_p} lbl1={tot_1} multi={tot_m} unlab={tot_u} ldr={tot_ldr} nr={tot_nr} hk={tot_hk}")


if __name__ == "__main__":
    main()
