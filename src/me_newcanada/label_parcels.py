"""Attach embedded GeoPDF lot numbers, owners, and deed refs to the 309 Tax Lot polygons."""

from __future__ import annotations

import json
import re
from collections import defaultdict

import pymupdf
from shapely.geometry import Point, mapping, shape

from .config import (
    HOOKS_GEOJSON,
    INTERMEDIATE_DIR,
    LABELED_PARCELS_GEOJSON,
    NMGIS_SAMPLE_26919_JSON,
    RAW_PARCELS_GEOJSON,
    SHEET_PAGES,
    SHEET_TABLES_JSON,
    SHEETS_GEOJSON,
    TAX_MAP_PDF,
    UTM_CRS,
)
from .geo_utils import get_page_geotransform, make_pt_transform, write_geojson

LOT_RE = re.compile(r"^(\d+[A-Z]?)$")
BOOK_PAGE_RE = re.compile(r"Book\s*(\d+|---)\s*Page\s*(\d+|---)", re.IGNORECASE)
BOOK_ONLY_RE = re.compile(r"^Book\s*(\d+|---)$", re.IGNORECASE)
PAGE_ONLY_RE = re.compile(r"^Page\s*(\d+|---)$", re.IGNORECASE)

# Visually verified overrides from zoomed PDF crops (rotated labels, leader/hook disambiguation,
# duplicate on-map labels, and cartographic notes). Keyed by raw_idx from Page 1 'Tax Lot' layer.
MANUAL_OVERRIDES: dict[int, dict] = {
    13: {
        "lot": "7C",
        "owner": "Roode, Glen L. & Theresa E.",
        "book": "1092",
        "page": "278",
        "deed_ref": "Book 1092 Page 278",
        "confidence": "verified",
        "note": "Hooked west-of-Fish-River part of Map 1 Lot 7C (auto hook propagated 7B before fix)",
    },
    15: {
        "lot": "7C",
        "owner": "Roode, Glen L. & Theresa E.",
        "book": "1092",
        "page": "278",
        "deed_ref": "Book 1092 Page 278",
        "confidence": "verified",
        "note": "Main part of Map 1 Lot 7C (7B label spilled across boundary)",
    },
    23: {
        "lot": "12",
        "owner": "Allagash Timberlands LP, ATTN: Jocelyn Kean",
        "book": "1150",
        "page": "158",
        "deed_ref": "Book 1150 Page 158",
        "confidence": "verified",
        "note": "Hooked 1.47 ac north-of-Sly-Brook part of Map 1 Lot 12 (labeled 1-12A in older NMGIS sample)",
    },
    24: {
        "lot": "7B",
        "owner": "Ditullio, Ricardo",
        "book": "1041",
        "page": "27",
        "deed_ref": "Book 1041 Page 27",
        "confidence": "verified",
        "note": "Leader-lined triangle east of Fish River (confirmed via zoomed PDF crop and NMGIS sample)",
    },
    69: {
        "lot": "78C",
        "owner": "G. B. & D Farms",
        "book": "1633",
        "page": "8",
        "deed_ref": "Book 1633 Page 8",
        "confidence": "verified",
        "note": "Rotated on-map label confirmed via zoomed PDF crop",
    },
    80: {
        "lot": "23E",
        "owner": "Beiler, John W. & Rosanna J.",
        "book": "2059",
        "page": "23",
        "deed_ref": "Book 2059 Page 23",
        "confidence": "verified",
        "note": "Rotated on-map label confirmed via zoomed PDF crop",
    },
    88: {
        "lot": "19E",
        "owner": "Shean, Michael R.",
        "book": "2162",
        "page": "144",
        "deed_ref": "Book 2162 Page 144",
        "confidence": "verified",
        "note": "Rotated on-map label confirmed via zoomed PDF crop",
    },
    107: {
        "lot": "84",
        "confidence": "verified",
        "note": "Duplicate identical 84 label inside large parcel",
    },
    177: {
        "lot": "100",
        "owner": "Pelletier, Rita G. & William L.",
        "book": None,
        "page": None,
        "deed_ref": None,
        "confidence": "verified",
        "note": "Contains cartographic note '??? 100A William Pelletier'; deed listed as 'Book --- Page ---'",
    },
    216: {
        "lot": "123",
        "owner": "Bowen, Haley Alexis",
        "book": "2334",
        "page": "3",
        "deed_ref": "Book 2334 Page 3",
        "confidence": "verified",
        "note": "Rotated on-map label confirmed via zoomed PDF crop",
    },
    242: {
        "lot": "114",
        "confidence": "verified",
        "note": "Duplicate identical 114 label inside large parcel",
    },
    248: {
        "lot": "126",
        "owner": "Raymond, Donald & Anna Mae Living Trust",
        "book": "1978",
        "page": "259",
        "deed_ref": "Book 1978 Page 259",
        "confidence": "verified",
        "note": "Rotated on-map label confirmed via zoomed PDF crop",
    },
    290: {
        "lot": None,
        "parcelid": "3-UNL-290",
        "owner": None,
        "book": None,
        "page": None,
        "deed_ref": None,
        "confidence": "unlabeled",
        "note": "Unlabeled 0.26 ac triangular parcel in Tax Lot layer at Emerson School Rd / Caribou Rd junction",
    },
}


def extract_sheet_text_lines(page: pymupdf.Page, gt: tuple[float, ...], map_name: str, sheet_geom):
    """Extract individual parcel label lines and civic annotations from a tax map page."""
    tx = make_pt_transform(gt)
    label_lines = []
    civic_notes = []

    for b in page.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        for ln in b.get("lines", []):
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if not spans:
                continue
            x0 = min(s["bbox"][0] for s in spans)
            y0 = min(s["bbox"][1] for s in spans)
            x1 = max(s["bbox"][2] for s in spans)
            y1 = max(s["bbox"][3] for s in spans)
            if x0 > 2585 or y0 < 25 or y1 > 1695:
                continue
            txt = re.sub(r"\s+", " ", " ".join(s["text"].strip() for s in spans)).strip()
            cx, cy = tx((x0 + x1) / 2.0, (y0 + y1) / 2.0)
            pt_utm = Point(cx, cy)
            # Only keep text inside sheet polygon (small 35m buffer handles edge lots cleanly)
            if not sheet_geom.buffer(35.0).contains(pt_utm):
                continue

            # Ignore off-map cross-references
            if txt.startswith("Map ") or txt.startswith("See Tax") or txt.startswith("Lot "):
                continue

            fonts = {s["font"] for s in spans}
            max_sz = max(s["size"] for s in spans)

            is_lot_font = any(
                ("Tahoma-Bold" in f and max_sz <= 12.0) or (f == "Tahoma" and max_sz <= 8.0)
                for f in fonts
            )
            if is_lot_font:
                label_lines.append(
                    {
                        "map": map_name,
                        "text": txt,
                        "x0": x0,
                        "y0": y0,
                        "x1": x1,
                        "y1": y1,
                        "px_cx": (x0 + x1) / 2.0,
                        "px_cy": (y0 + y1) / 2.0,
                        "ux": cx,
                        "uy": cy,
                        "font_size": round(max_sz, 2),
                    }
                )
            elif any("Technic" in f for f in fonts):
                low = txt.lower()
                if any(k in low for k in ("cemetery", "town", "office", "church", "m.d.o.t", "book ", "page ")):
                    civic_notes.append(
                        {"map": map_name, "text": txt, "ux": cx, "uy": cy}
                    )
    return label_lines, civic_notes


def group_label_lines(lines: list[dict]) -> tuple[list[dict], list[dict]]:
    """Group owner/book/page lines vertically underneath each Lot number token."""
    lots = []
    others = []
    for ln in lines:
        t = ln["text"].strip()
        if LOT_RE.match(t):
            # Ignore pure digits that are part of "Page 123" or "???"
            lots.append({**ln, "lot": t.upper(), "owner_lines": [], "book": None, "page": None, "raw_lines": [t]})
        elif t == "???":
            continue
        else:
            others.append(ln)

    # Sort non-lot lines top-to-bottom and attach each to the nearest lot anchor directly above
    # (or adjacent continuation line of an already-attached owner/book line).
    others.sort(key=lambda r: (r["y0"], r["x0"]))
    groups = [
        {
            "lot": l["lot"],
            "map": l["map"],
            "ux": l["ux"],
            "uy": l["uy"],
            "px_cx": l["px_cx"],
            "anchor_y1": l["y1"],
            "last_y1": l["y1"],
            "last_x_center": l["px_cx"],
            "lines": [],
            "book": None,
            "page": None,
        }
        for l in lots
    ]

    unassigned_others = []
    for ln in others:
        t = ln["text"].strip()
        cx = ln["px_cx"]
        y0 = ln["y0"]
        best_g = None
        best_score = 1e9
        for g in groups:
            dy = y0 - g["last_y1"]
            dx = abs(cx - g["last_x_center"])
            # Expect owner/book/page directly below within 22 pts vertically and 75 pts horizontally
            if -4.0 <= dy <= 22.0 and dx <= 75.0:
                score = abs(dy) * 2.0 + dx * 0.5
                # Slight preference for lines closer to original anchor column
                score += abs(cx - g["px_cx"]) * 0.25
                if score < best_score:
                    best_score = score
                    best_g = g
        if best_g is None:
            unassigned_others.append(ln)
            continue
        best_g["lines"].append(t)
        best_g["last_y1"] = max(best_g["last_y1"], ln["y1"])
        best_g["last_x_center"] = cx
        m = BOOK_PAGE_RE.search(t)
        if m:
            if m.group(1) != "---":
                best_g["book"] = m.group(1)
            if m.group(2) != "---":
                best_g["page"] = m.group(2)
        else:
            mb = BOOK_ONLY_RE.match(t)
            mp = PAGE_ONLY_RE.match(t)
            if mb and mb.group(1) != "---":
                best_g["book"] = mb.group(1)
            elif mp and mp.group(1) != "---":
                best_g["page"] = mp.group(1)

    for g in groups:
        owner_parts = []
        for t in g["lines"]:
            if BOOK_PAGE_RE.search(t) or BOOK_ONLY_RE.match(t) or PAGE_ONLY_RE.match(t):
                continue
            owner_parts.append(t)
        owner = re.sub(r"\s+", " ", " ".join(owner_parts)).strip()
        owner = re.sub(r"-\s+", "-", owner)
        g["owner"] = owner or None
        g["deed_ref"] = (
            f"Book {g['book']} Page {g['page']}"
            if (g["book"] and g["page"])
            else (f"Book {g['book']}" if g["book"] else None)
        )
        g["raw_label"] = " | ".join([g["lot"]] + g["lines"])

    return groups, unassigned_others


def main() -> None:
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(TAX_MAP_PDF)

    sheets = {
        f["properties"]["map"]: shape(f["geometry"])
        for f in json.loads(SHEETS_GEOJSON.read_text())["features"]
    }
    raw_fc = json.loads(RAW_PARCELS_GEOJSON.read_text())
    parcels = []
    for f in raw_fc["features"]:
        parcels.append({"props": dict(f["properties"]), "geom": shape(f["geometry"])})

    tables = json.loads(SHEET_TABLES_JSON.read_text())["by_key"]
    hooks = [shape(f["geometry"]) for f in json.loads(HOOKS_GEOJSON.read_text())["features"]]

    # Extract grouped labels from all 5 sheets
    all_groups = []
    all_civic = []
    all_unassigned = []
    for map_name, page_1idx in SHEET_PAGES.items():
        gt = get_page_geotransform(TAX_MAP_PDF, page_1idx)
        lines, civic = extract_sheet_text_lines(doc[page_1idx - 1], gt, map_name, sheets[map_name])
        groups, unass = group_label_lines(lines)
        all_groups.extend(groups)
        all_civic.extend(civic)
        all_unassigned.extend(unass)
        print(f"Map {map_name}: {len(groups)} lot labels, {len(unass)} orphan text lines, {len(civic)} civic notes")

    if all_unassigned:
        print("Orphan text lines (first 20):")
        for u in all_unassigned[:20]:
            print(f"  Map {u['map']} ({u['ux']:.0f},{u['uy']:.0f}): {u['text']!r}")

    # Step 1: assign each lot label to the parcel polygon strictly containing it
    # (prefer same-map parcel if overlap, otherwise any parcel containing point)
    parcel_hits: dict[int, list[dict]] = defaultdict(list)
    unplaced_labels = []
    for g in all_groups:
        pt = Point(g["ux"], g["uy"])
        containing = [
            p for p in parcels if p["geom"].contains(pt)
        ]
        if containing:
            # Prefer matching map sheet, then smallest parcel (avoids enclosing outer lot grabbing inset)
            containing.sort(key=lambda p: (0 if p["props"]["map"] == g["map"] else 1, p["geom"].area))
            parcel_hits[containing[0]["props"]["raw_idx"]].append(g)
        else:
            unplaced_labels.append(g)

    print(f"Directly placed labels: {len(all_groups) - len(unplaced_labels)}/{len(all_groups)}, unplaced: {len(unplaced_labels)}")

    # Step 2: attach unplaced labels to nearest UNLABELED parcel (within 80m) on same map first, then any map
    unplaced_still = []
    for g in unplaced_labels:
        pt = Point(g["ux"], g["uy"])
        cands = []
        for p in parcels:
            idx = p["props"]["raw_idx"]
            if parcel_hits[idx]:
                continue
            d = p["geom"].distance(pt)
            if d <= 80.0:
                cands.append((0 if p["props"]["map"] == g["map"] else 1, d, idx))
        if cands:
            cands.sort()
            parcel_hits[cands[0][2]].append({**g, "assigned_via": f"nearest_unlabeled_{cands[0][1]:.1f}m"})
        else:
            unplaced_still.append(g)

    # Step 3: propagate labels across Land/Parcel Hook lines to unlabeled partner polygons
    # (if one end of a hook is inside a labeled parcel and the other end is inside an unlabeled parcel)
    hook_propagated = 0
    for _ in range(3):
        changed = False
        for h in hooks:
            p0 = Point(h.coords[0])
            p1 = Point(h.coords[-1])
            hits0 = [p["props"]["raw_idx"] for p in parcels if p["geom"].buffer(1.0).contains(p0)]
            hits1 = [p["props"]["raw_idx"] for p in parcels if p["geom"].buffer(1.0).contains(p1)]
            if len(hits0) == 1 and len(hits1) == 1 and hits0[0] != hits1[0]:
                a, b = hits0[0], hits1[0]
                if parcel_hits[a] and not parcel_hits[b]:
                    lbl = dict(parcel_hits[a][0])
                    lbl["assigned_via"] = f"hook_from_{a}"
                    parcel_hits[b].append(lbl)
                    hook_propagated += 1
                    changed = True
                elif parcel_hits[b] and not parcel_hits[a]:
                    lbl = dict(parcel_hits[b][0])
                    lbl["assigned_via"] = f"hook_from_{b}"
                    parcel_hits[a].append(lbl)
                    hook_propagated += 1
                    changed = True
        if not changed:
            break
    print(f"Hook-propagated labels: {hook_propagated}")

    # Step 4: build enriched records and join with right-panel tables
    unlabeled = []
    multi_labeled = []
    by_parcelid: dict[str, list[int]] = defaultdict(list)
    out_features = []

    for p in parcels:
        idx = p["props"]["raw_idx"]
        m = p["props"]["map"]
        hits = parcel_hits[idx]
        lot = None
        owner = None
        book = None
        page_num = None
        deed_ref = None
        raw_label = None
        confidence = "unlabeled"
        notes = []

        if len(hits) == 1:
            h = hits[0]
            lot = h["lot"]
            owner = h["owner"]
            book = h["book"]
            page_num = h["page"]
            deed_ref = h["deed_ref"]
            raw_label = h["raw_label"]
            via = h.get("assigned_via", "inside")
            confidence = "high" if via == "inside" else f"medium:{via}"
        elif len(hits) > 1:
            multi_labeled.append((idx, m, [f"{h['map']}-{h['lot']}({h.get('assigned_via','in')})" for h in hits]))
            # Prefer inside label matching parcel's map
            hits_sorted = sorted(
                hits,
                key=lambda h: (
                    0 if h.get("assigned_via", "inside") == "inside" else 1,
                    0 if h["map"] == m else 1,
                    0 if h["owner"] else 1,
                ),
            )
            h = hits_sorted[0]
            lot = h["lot"]
            owner = h["owner"]
            book = h["book"]
            page_num = h["page"]
            deed_ref = h["deed_ref"]
            raw_label = " || ".join(x["raw_label"] for x in hits_sorted)
            confidence = "review:multi_label"
            notes.append(f"Multiple labels in polygon: {[x['lot'] for x in hits_sorted]}")
        else:
            unlabeled.append((idx, m, round(p["props"]["calcacres"], 2), round(p["geom"].centroid.x), round(p["geom"].centroid.y)))

        # Look up embedded sheet table row
        table_match = None
        if lot:
            trows = tables.get(f"{m}-{lot}")
            if not trows and hits and hits[0]["map"] != m:
                trows = tables.get(f"{hits[0]['map']}-{lot}")
            if trows:
                table_match = "table"
                t0 = trows[0]
                if not owner and t0["owner"]:
                    owner = t0["owner"]
                if not book and t0["book"]:
                    book = t0["book"]
                if not page_num and t0["page"]:
                    page_num = t0["page"]
                if not deed_ref and t0["deed_ref"]:
                    deed_ref = t0["deed_ref"]
                if len(trows) > 1:
                    extra_deeds = "; ".join(r["deed_ref"] for r in trows[1:] if r.get("deed_ref"))
                    if extra_deeds:
                        notes.append(f"Additional table deed(s): {extra_deeds}")

        # Check civic annotations inside polygon if no owner
        if not owner:
            c_in = [c["text"] for c in all_civic if p["geom"].contains(Point(c["ux"], c["uy"]))]
            if c_in:
                notes.append(f"Map note: {' '.join(c_in)}")

        # Apply visually verified overrides where needed
        if idx in MANUAL_OVERRIDES:
            ov = MANUAL_OVERRIDES[idx]
            for field in ("lot", "owner", "book", "page", "deed_ref", "confidence"):
                if field in ov:
                    if field == "lot":
                        lot = ov[field]
                    elif field == "owner":
                        owner = ov[field]
                    elif field == "book":
                        book = ov[field]
                    elif field == "page":
                        page_num = ov[field]
                    elif field == "deed_ref":
                        deed_ref = ov[field]
                    elif field == "confidence":
                        confidence = ov[field]
            if ov.get("note"):
                notes = [ov["note"]]
            parcelid = ov.get("parcelid", f"{m}-{lot}" if lot else None)
            if idx == 24:
                unlabeled = [u for u in unlabeled if u[0] != 24]
            if idx == 290:
                unlabeled = [u for u in unlabeled if u[0] != 290]
            multi_labeled = [ml for ml in multi_labeled if ml[0] != idx]
        else:
            parcelid = f"{m}-{lot}" if lot else None

        # Extra deed note on Map 2A Lot 15A (east strip has 'Book 603 Page 144')
        if m == "2A" and lot == "15A":
            notes.append("Map face also notes 'Book 603 Page 144' on east portion")

        if parcelid:
            by_parcelid[parcelid].append(idx)

        out_features.append(
            {
                "type": "Feature",
                "properties": {
                    **p["props"],
                    "parcelid": parcelid,
                    "lot": lot,
                    "map_lot_raw": f"Map {m} Lot {lot}" if lot else None,
                    "label_source": table_match or ("map_face" if hits else None),
                    "owner": owner,
                    "book": book,
                    "page": page_num,
                    "deed_ref": deed_ref,
                    "raw_label": raw_label,
                    "confidence": confidence,
                    "notes": "; ".join(notes) if notes else None,
                },
                "geometry": mapping(p["geom"]),
            }
        )

    dups = {k: v for k, v in by_parcelid.items() if len(v) > 1}
    print(f"Unlabeled parcels ({len(unlabeled)}): {unlabeled}")
    print(f"Multi-labeled parcels ({len(multi_labeled)}): {multi_labeled}")
    print(f"Unplaced labels remaining ({len(unplaced_still)}): {[(g['map'], g['lot'], g['owner'], round(g['ux']), round(g['uy'])) for g in unplaced_still]}")
    print(f"Duplicate parcelids ({len(dups)}): {dups}")
    with_owner = sum(1 for f in out_features if f["properties"]["owner"])
    with_deed = sum(1 for f in out_features if f["properties"]["deed_ref"])
    print(f"Owner populated: {with_owner}/{len(out_features)}, Deed populated: {with_deed}/{len(out_features)}")

    # Quick cross-check against NMGIS TM1 native sample
    if NMGIS_SAMPLE_26919_JSON.exists():
        from shapely.geometry import Polygon
        from shapely.validation import make_valid

        sample = json.loads(NMGIS_SAMPLE_26919_JSON.read_text())
        mismatches = []
        matched = 0
        for sf in sample["features"]:
            ml = sf["attributes"]["Map_Lot"]
            if not ml:
                continue
            rings = sf["geometry"]["rings"]
            sg = make_valid(Polygon(rings[0]))
            for r in rings[1:]:
                sg = sg.symmetric_difference(make_valid(Polygon(r)))
            best = max(out_features, key=lambda f: shape(f["geometry"]).intersection(sg).area)
            bg = shape(best["geometry"])
            iou = bg.intersection(sg).area / bg.union(sg).area
            exp = ml.replace(" ", "")
            got = best["properties"]["parcelid"]
            if got == exp:
                matched += 1
            else:
                mismatches.append((exp, got, round(iou, 4), best["properties"]["raw_idx"]))
        print(f"TM1 sample cross-check: {matched}/26 lot IDs exact match; mismatches={mismatches}")

    write_geojson(LABELED_PARCELS_GEOJSON, out_features, crs_name=UTM_CRS)
    print(f"Wrote {LABELED_PARCELS_GEOJSON}")


if __name__ == "__main__":
    main()
