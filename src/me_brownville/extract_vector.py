"""Stage 2: Extract pure vector parcel polygons + exact red Parcel_ID_Anno / Part_of_Lot_Anno
labels from Brownville's Esri ArcGIS Pro 3.6.1 GeoPDFs (map_01..map_22).

Uses the FULL Tax Map viewport (vp_poly) rather than just Mapindex[s], tagging each face
with `in_outside` (whether it falls inside Esri's cream 'Parcels (Outside)' mask) and
`in_tile` (whether it falls inside Mapindex[s]). This captures every parcel owned by map s
even when it extends beyond Mapindex[s] (e.g., 12-16-1..11, 19-48..50, 20-32..33, 21-7..8,
22-13, 1-54, 1-55, 1-86-2) while still preserving cross-sheet P/O continuations!

Outputs:
  * data/brownville/work/map_XX.polys.json   (UTM 19N polygon records per sheet)
"""
from __future__ import annotations
import json
import math
import os
import re
from collections import Counter, defaultdict
import numpy as np
import pymupdf
import shapely
from shapely import STRtree
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import polygonize, unary_union
import config as C
import geo_utils as G
from parse_tax_roll import TAX_ROLL_JSON, normalize_map_label

RED_PARCEL_COLOR = 15073280  # #E60000 (Parcel_ID_Anno & Part_of_Lot_Anno)
ACRES_PER_M2 = 1.0 / 4046.8564224


def _drawing_subpaths_utm(d: dict, coeff: np.ndarray, jump_pt: float = 0.5) -> list[list[tuple[float, float]]]:
    paths: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []

    def push():
        nonlocal cur
        if len(cur) >= 2:
            paths.append(cur)
        cur = []

    def add_pt(x: float, y: float):
        if not cur or math.hypot(x - cur[-1][0], y - cur[-1][1]) > 1e-4:
            cur.append((x, y))

    for it in d["items"]:
        op = it[0]
        if op == "l":
            p1, p2 = it[1], it[2]
            if cur and math.hypot(p1.x - cur[-1][0], p1.y - cur[-1][1]) > jump_pt:
                push()
            add_pt(p1.x, p1.y)
            add_pt(p2.x, p2.y)
        elif op == "c":
            p0, p1, p2, p3 = it[1], it[2], it[3], it[4]
            if cur and math.hypot(p0.x - cur[-1][0], p0.y - cur[-1][1]) > jump_pt:
                push()
            est = (
                math.hypot(p1.x - p0.x, p1.y - p0.y)
                + math.hypot(p2.x - p1.x, p2.y - p1.y)
                + math.hypot(p3.x - p2.x, p3.y - p2.y)
            )
            n = max(4, min(16, int(math.ceil(est / 8.0))))
            for k in range(n + 1):
                t = k / n
                mt = 1.0 - t
                x = mt**3 * p0.x + 3 * mt**2 * t * p1.x + 3 * mt * t**2 * p2.x + t**3 * p3.x
                y = mt**3 * p0.y + 3 * mt**2 * t * p1.y + 3 * mt * t**2 * p2.y + t**3 * p3.y
                add_pt(x, y)
        elif op == "re":
            push()
            r = it[1]
            paths.append([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1), (r.x0, r.y0)])
        elif op == "qu":
            push()
            q = it[1]
            paths.append([(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y), (q.ul.x, q.ul.y)])
    push()

    out = []
    for p in paths:
        arr = np.column_stack([np.asarray(p, dtype=np.float64), np.ones(len(p))]) @ coeff
        out.append([(float(x), float(y)) for x, y in arr])
    return out


def _filled_drawing_to_geom(d: dict, coeff: np.ndarray, clip_poly: Polygon):
    sps = _drawing_subpaths_utm(d, coeff)
    polys = []
    for sp in sps:
        if len(sp) < 3:
            continue
        if math.hypot(sp[0][0] - sp[-1][0], sp[0][1] - sp[-1][1]) > 0.25:
            sp = sp + [sp[0]]
        if len(sp) < 4:
            continue
        g = Polygon(sp).buffer(0)
        if g.is_empty or g.area < 1.0:
            continue
        g = g.intersection(clip_poly.buffer(5.0))
        if not g.is_empty and g.area >= 1.0:
            polys.append(g)
    if not polys:
        return None
    if len(polys) == 1:
        return polys[0]
    polys.sort(key=lambda g: -g.area)
    acc = polys[0]
    for p in polys[1:]:
        acc = acc.symmetric_difference(p)
    return acc.buffer(0) if not acc.is_empty else None


def _build_masks(drawings: list[dict], coeff: np.ndarray, vp_poly: Polygon) -> dict:
    buckets = {"water": [], "roads": [], "railroads": [], "adj_twp": [], "outside": []}
    layer_map = {
        "Water (Parcels)": "water",
        "Roads (Parcels)": "roads",
        "Railroads (Parcels)": "railroads",
        "Adjacent_Twps": "adj_twp",
        "Parcels (Outside)": "outside",
    }
    for d in drawings:
        key = layer_map.get(d.get("layer"))
        if not key or d.get("fill") is None:
            continue
        g = _filled_drawing_to_geom(d, coeff, vp_poly)
        if g is not None and not g.is_empty:
            buckets[key].append(g)
    return {k: unary_union(v).buffer(0) if v else None for k, v in buckets.items()}


def _extract_red_labels(pg, coeff: np.ndarray, vp_bbox: list[float]) -> list[dict]:
    vx0, vy0, vx1, vy1 = vp_bbox
    raw_items = []
    for b in pg.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        block_lines = []
        for l in b["lines"]:
            spans = [s for s in l["spans"] if s["color"] == RED_PARCEL_COLOR and s["text"].strip()]
            if not spans:
                continue
            txt = re.sub(r"\s+", " ", "".join(s["text"] for s in spans).strip())
            bb = (
                min(s["bbox"][0] for s in spans),
                min(s["bbox"][1] for s in spans),
                max(s["bbox"][2] for s in spans),
                max(s["bbox"][3] for s in spans),
            )
            cx = 0.5 * (bb[0] + bb[2])
            cy = 0.5 * (bb[1] + bb[3])
            if not (vx0 <= cx <= vx1 and vy0 <= cy <= vy1):
                continue
            u = np.array([cx, cy, 1.0]) @ coeff
            sz = max(float(s["size"]) for s in spans)
            block_lines.append({"text": txt, "cx": cx, "cy": cy, "x": float(u[0]), "y": float(u[1]), "size": round(sz, 1)})

        if len(block_lines) == 2 and block_lines[0]["text"].upper() == "P/O":
            nxt = block_lines[1]
            raw_items.append({
                "raw": f"P/O {nxt['text']}",
                "x": 0.5 * (block_lines[0]["x"] + nxt["x"]),
                "y": 0.5 * (block_lines[0]["y"] + nxt["y"]),
                "cx": 0.5 * (block_lines[0]["cx"] + nxt["cx"]),
                "cy": 0.5 * (block_lines[0]["cy"] + nxt["cy"]),
                "size": nxt["size"],
            })
        elif len(block_lines) == 2 and block_lines[1]["text"].upper() == "P/O":
            nxt = block_lines[0]
            raw_items.append({
                "raw": f"P/O {nxt['text']}",
                "x": 0.5 * (block_lines[1]["x"] + nxt["x"]),
                "y": 0.5 * (block_lines[1]["y"] + nxt["y"]),
                "cx": 0.5 * (block_lines[1]["cx"] + nxt["cx"]),
                "cy": 0.5 * (block_lines[1]["cy"] + nxt["cy"]),
                "size": nxt["size"],
            })
        else:
            raw_items.extend(
                {"raw": ln["text"], "x": ln["x"], "y": ln["y"], "cx": ln["cx"], "cy": ln["cy"], "size": ln["size"]}
                for ln in block_lines
            )

    lone_po = [it for it in raw_items if it["raw"].upper() == "P/O"]
    others = [it for it in raw_items if it["raw"].upper() != "P/O"]
    for po in lone_po:
        best_i, best_d = None, 1e9
        for idx, ot in enumerate(others):
            if ot["raw"].upper().startswith("P/O"):
                continue
            d = math.hypot(po["cx"] - ot["cx"], po["cy"] - ot["cy"])
            if d < best_d:
                best_d = d
                best_i = idx
        if best_i is not None and best_d <= 45.0:
            ot = others[best_i]
            ot["raw"] = f"P/O {ot['raw']}"
            ot["x"] = 0.5 * (ot["x"] + po["x"])
            ot["y"] = 0.5 * (ot["y"] + po["y"])
        else:
            others.append(po)
    return others


def _classify_label(raw: str, sheet: str, roll_keys: set[str], roll_loose: set[str]) -> dict:
    s = re.sub(r"\s+", " ", raw.strip().upper())
    is_po = s.startswith("P/O")
    body = re.sub(r"^P/?O\.?\s*", "", s).strip()
    if not body or body == "UNK":
        return {"canonical_key": None, "is_po": is_po, "kind": "unk", "body": body}

    combined_overrides = {
        "34 35": "1-34&35",
        "52&53": "1-52&53",
        "7-56-55-1&2": "7-56-55-1&2",
        "30 29": "4-29",
        "47-4 47-5": "7-47-4",
        "14-7 14-8": "6-14-7",
    }
    if body in combined_overrides:
        return {"canonical_key": combined_overrides[body], "is_po": is_po, "kind": "combined", "body": body}
    if " " in body:
        parts = [normalize_map_label(sheet, p) for p in body.split()]
        parts = [p for p in parts if p]
        if parts:
            p0 = parts[0]
            ck = p0 if (is_po and "-" in p0 and p0 in roll_keys) else f"{sheet}-{p0}"
            return {"canonical_key": ck, "is_po": is_po, "kind": "multi_label", "body": body, "parts": parts}

    norm = normalize_map_label(sheet, body)
    if not norm:
        return {"canonical_key": None, "is_po": is_po, "kind": "unk", "body": body}

    if is_po:
        sheet_ck = f"{sheet}-{norm}"
        sheet_lk = re.sub(r"[^A-Z0-9]", "", sheet_ck)
        norm_lk = re.sub(r"[^A-Z0-9]", "", norm)
        # Only treat as cross-sheet key when norm actually starts with a valid map prefix ('<1..22>-...')
        has_map_prefix = "-" in norm and norm.split("-", 1)[0].isdigit() and 1 <= int(norm.split("-", 1)[0]) <= 22
        if has_map_prefix and (norm in roll_keys or norm_lk in roll_loose):
            return {"canonical_key": norm, "is_po": True, "kind": "po_exact", "body": body}
        if has_map_prefix:
            if sheet_ck not in roll_keys and sheet_lk not in roll_loose:
                return {"canonical_key": norm, "is_po": True, "kind": "po_map_prefix", "body": body}
        return {"canonical_key": sheet_ck, "is_po": True, "kind": "po_same_sheet", "body": body}

    sheet_ck = f"{sheet}-{norm}"
    sheet_lk = re.sub(r"[^A-Z0-9]", "", sheet_ck)
    if sheet_ck in roll_keys or sheet_lk in roll_loose:
        return {"canonical_key": sheet_ck, "is_po": False, "kind": "own_exact", "body": body}
    return {"canonical_key": sheet_ck, "is_po": False, "kind": "own_unmatched", "body": body}


def _extract_hooks(drawings: list[dict], coeff: np.ndarray, vp_poly: Polygon) -> list[LineString]:
    vp_buf = vp_poly.buffer(10.0)
    hooks = []
    for d in drawings:
        if d.get("layer") != "Misc_Lines":
            continue
        c = d.get("color")
        w = round(d.get("width") or 0, 2)
        if c is None or max(c) > 0.15 or not (0.6 <= w <= 1.0):
            continue
        for sp in _drawing_subpaths_utm(d, coeff):
            if len(sp) >= 2:
                ls = LineString(sp)
                if ls.length >= 1.0 and ls.intersects(vp_buf):
                    hooks.append(ls)
    return hooks


def _build_sheet_faces(drawings: list[dict], coeff: np.ndarray, vp_poly: Polygon, tile: Polygon, grid_m: float) -> list[Polygon]:
    vp_buf = vp_poly.buffer(2.0)
    lines: list[LineString] = []
    for d in drawings:
        lyr = d.get("layer")
        if lyr not in ("Parcels", "Parcels (Outside)", "Roads (Parcels)", "Water (Parcels)", "Railroads (Parcels)", "Adjacent_Twps"):
            continue
        if d.get("color") is None:
            continue
        for sp in _drawing_subpaths_utm(d, coeff):
            if len(sp) < 2:
                continue
            ls = LineString(sp)
            if ls.length < 0.05 or not ls.intersects(vp_buf):
                continue
            c = ls.intersection(vp_buf)
            if c.is_empty:
                continue
            if c.geom_type == "LineString" and c.length >= 0.05:
                lines.append(c)
            elif hasattr(c, "geoms"):
                for g in c.geoms:
                    if g.geom_type == "LineString" and g.length >= 0.05:
                        lines.append(g)

    # Seal clipped parcels at viewport edge AND preserve exact Mapindex tile edge for clean P/O clipping
    lines.append(LineString(vp_poly.exterior.coords))
    lines.append(LineString(tile.exterior.coords))

    snapped = [shapely.set_precision(ls, grid_m) for ls in lines]
    noded = unary_union(snapped)
    faces = list(polygonize(noded))
    out = []
    for f in faces:
        if f.area < 2.0:
            continue
        fc = f.intersection(vp_poly)
        mp = G.to_multipolygon(fc.buffer(0) if not fc.is_valid else fc)
        if mp is None:
            continue
        for p in mp.geoms:
            if p.area >= 2.0:
                out.append(p)
    return out


def extract_sheet(sheet: str, georef: dict, tiles: dict, roll_keys: set[str], roll_loose: set[str]) -> dict:
    doc = pymupdf.open(C.raw_pdf_path(sheet))
    G.strip_shzoning_in_memory(doc)
    pg = doc[0]
    ds = pg.get_drawings()

    coeff = np.array(georef[sheet]["pt_to_utm"], dtype=np.float64)
    vp_bbox = georef[sheet]["vp_bbox_mupdf"]
    bx0, by0, bx1, by1 = vp_bbox
    vp_corners = np.array([[bx0, by0, 1], [bx1, by0, 1], [bx1, by1, 1], [bx0, by1, 1]]) @ coeff
    vp_poly = Polygon(vp_corners).buffer(0)
    tile = shape(tiles[sheet]["geometry_utm"]).buffer(0)

    scale = C.SHEETS[sheet]["scale_ft_per_in"]
    grid_m = 0.10 if scale >= 400 else 0.05

    masks = _build_masks(ds, coeff, vp_poly)
    hooks = _extract_hooks(ds, coeff, vp_poly)
    raw_labels = _extract_red_labels(pg, coeff, vp_bbox)
    labels = [{**rl, **_classify_label(rl["raw"], sheet, roll_keys, roll_loose)} for rl in raw_labels]

    faces = _build_sheet_faces(ds, coeff, vp_poly, tile, grid_m)

    parcel_faces = []
    face_meta = []
    excl_counts = Counter()
    outside_mg = masks["outside"]
    for f in faces:
        rp = f.representative_point()
        excl_type = None
        for et in ("adj_twp", "water", "roads", "railroads"):
            mg = masks[et]
            if mg is not None and not mg.is_empty and mg.contains(rp):
                if f.intersection(mg).area / f.area >= 0.50:
                    excl_type = et
                    break
        if excl_type:
            excl_counts[excl_type] += 1
            continue
        in_outside = False
        if outside_mg is not None and not outside_mg.is_empty and outside_mg.contains(rp):
            if f.intersection(outside_mg).area / f.area >= 0.50:
                in_outside = True
        in_tile = tile.contains(rp)
        parcel_faces.append(f)
        face_meta.append({"in_outside": in_outside, "in_tile": in_tile})

    tree = STRtree(parcel_faces) if parcel_faces else None
    face_labels: dict[int, list[dict]] = defaultdict(list)
    unplaced_labels = []
    for lbl in labels:
        pt = Point(lbl["x"], lbl["y"])
        placed = False
        if tree is not None:
            for idx in tree.query(pt):
                if parcel_faces[idx].contains(pt):
                    face_labels[idx].append(lbl)
                    placed = True
                    break
        if not placed:
            in_excl = any(masks[et] is not None and masks[et].contains(pt) for et in ("adj_twp", "water", "roads", "railroads"))
            unplaced_labels.append({**lbl, "in_excl": in_excl})

    # Nearest unlabeled face within 12m (e.g. tiny lot with offset label)
    for lbl in list(unplaced_labels):
        if lbl["in_excl"] or tree is None:
            continue
        pt = Point(lbl["x"], lbl["y"])
        best_i, best_d = None, 1e9
        for idx in tree.query(pt.buffer(15.0)):
            if idx in face_labels:
                continue
            d = parcel_faces[idx].distance(pt)
            if d < best_d:
                best_d = d
                best_i = idx
        if best_i is not None and best_d <= 12.0:
            lbl["_snapped_m"] = round(best_d, 2)
            face_labels[best_i].append(lbl)
            unplaced_labels.remove(lbl)

    # Propagate labels across Misc_Lines tie-hooks
    hook_propagated = 0
    if hooks and parcel_faces:
        for _ in range(2):
            added = 0
            for h in hooks:
                p0, p1 = Point(h.coords[0]), Point(h.coords[-1])
                hits0 = [i for i in tree.query(p0.buffer(2.0)) if parcel_faces[i].distance(p0) <= 2.0]
                hits1 = [i for i in tree.query(p1.buffer(2.0)) if parcel_faces[i].distance(p1) <= 2.0]
                if not hits0 or not hits1:
                    continue
                i0 = min(hits0, key=lambda i: parcel_faces[i].distance(p0))
                i1 = min(hits1, key=lambda i: parcel_faces[i].distance(p1))
                if i0 == i1:
                    continue
                l0, l1 = face_labels.get(i0), face_labels.get(i1)
                if l0 and not l1:
                    face_labels[i1].append({**l0[0], "via_hook": True})
                    added += 1
                elif l1 and not l0:
                    face_labels[i0].append({**l1[0], "via_hook": True})
                    added += 1
            hook_propagated += added
            if added == 0:
                break

    polys_out = []
    n_own = 0
    n_outside_lbl = 0
    n_multi = 0
    n_unlab_tile = 0
    multi_details = []
    for idx, f in enumerate(parcel_faces):
        fl = face_labels.get(idx, [])
        fm = face_meta[idx]
        # Skip unlabeled outside-tile faces (they belong to another sheet!)
        if not fl and (not fm["in_tile"] or fm["in_outside"]):
            continue
        if not fl and f.area < 25.0:
            continue

        uniq_ck = []
        seen_ck = set()
        for l in fl:
            ck = l.get("canonical_key")
            key = ck if ck else f"UNK:{l['raw']}"
            if key not in seen_ck:
                seen_ck.add(key)
                uniq_ck.append(l)

        if len(uniq_ck) == 0:
            n_unlab_tile += 1
            polys_out.append({
                "sheet": sheet,
                "canonical_key": None,
                "label_raw": None,
                "is_po": False,
                "in_outside": fm["in_outside"],
                "in_tile": fm["in_tile"],
                "kind": "unlabeled",
                "via_hook": False,
                "snapped_m": None,
                "area_ac": round(f.area * ACRES_PER_M2, 4),
                "geometry_utm": mapping(f),
            })
        elif len(uniq_ck) == 1:
            l = uniq_ck[0]
            if fm["in_outside"]:
                n_outside_lbl += 1
            else:
                n_own += 1
            polys_out.append({
                "sheet": sheet,
                "canonical_key": l.get("canonical_key"),
                "label_raw": l["raw"],
                "is_po": bool(l.get("is_po")),
                "in_outside": fm["in_outside"],
                "in_tile": fm["in_tile"],
                "kind": l.get("kind"),
                "via_hook": bool(l.get("via_hook", False)),
                "snapped_m": l.get("_snapped_m"),
                "multi_parts": l.get("parts"),
                "area_ac": round(f.area * ACRES_PER_M2, 4),
                "geometry_utm": mapping(f),
            })
        else:
            uniq_ck.sort(key=lambda l: (1 if l.get("canonical_key") is None else 0, 1 if l.get("is_po") else 0))
            l = uniq_ck[0]
            n_multi += 1
            multi_details.append(([x["raw"] for x in uniq_ck], round(f.area * ACRES_PER_M2, 3), fm["in_outside"]))
            polys_out.append({
                "sheet": sheet,
                "canonical_key": l.get("canonical_key"),
                "label_raw": " | ".join(x["raw"] for x in uniq_ck),
                "is_po": bool(l.get("is_po")),
                "in_outside": fm["in_outside"],
                "in_tile": fm["in_tile"],
                "kind": "multi_collision",
                "all_keys": [x.get("canonical_key") for x in uniq_ck],
                "via_hook": bool(l.get("via_hook", False)),
                "snapped_m": l.get("_snapped_m"),
                "area_ac": round(f.area * ACRES_PER_M2, 4),
                "geometry_utm": mapping(f),
            })

    out = {
        "sheet": sheet,
        "scale_ft_per_in": scale,
        "tile_area_ac": round(tile.area * ACRES_PER_M2, 2),
        "n_faces_total": len(faces),
        "excl_counts": dict(excl_counts),
        "n_hooks": len(hooks),
        "hook_propagated": hook_propagated,
        "n_labels_total": len(labels),
        "n_own": n_own,
        "n_outside_lbl": n_outside_lbl,
        "n_multi_collision": n_multi,
        "n_unlabeled": n_unlab_tile,
        "n_unplaced_labels": len([u for u in unplaced_labels if not u["in_excl"]]),
        "unplaced_labels": [{"raw": u["raw"], "ck": u.get("canonical_key"), "in_excl": u["in_excl"]} for u in unplaced_labels],
        "multi_details": multi_details,
        "polys": polys_out,
    }
    out_path = os.path.join(C.WORK_DIR, f"map_{int(sheet):02d}.polys.json")
    with open(out_path, "w") as f:
        json.dump(out, f)

    print(
        f"map_{int(sheet):02d}: own={n_own:3d} out_lbl={n_outside_lbl:2d} multi={n_multi:2d} "
        f"unlab_tile={n_unlab_tile:2d} hooks={hook_propagated:2d}/{len(hooks):2d} unpl={out['n_unplaced_labels']:2d}",
        flush=True,
    )
    if multi_details:
        print(f"   multi: {multi_details[:6]}", flush=True)
    return out


def main():
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    tiles = json.load(open(os.path.join(C.WORK_DIR, "map_index_tiles.json")))
    roll = json.load(open(TAX_ROLL_JSON))
    roll_keys = {r["canonical_key"] for r in roll["records"] if r.get("canonical_key")}
    roll_loose = {r["loose_key"] for r in roll["records"] if r.get("loose_key")}

    for s in C.ALL_SHEETS:
        extract_sheet(s, georef, tiles, roll_keys, roll_loose)


if __name__ == "__main__":
    main()
