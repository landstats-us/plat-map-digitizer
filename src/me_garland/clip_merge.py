"""Stage 4: Transform vectorized Garland pixel polygons into UTM 19N -> WGS84,
clip cleanly to official Index sheet boundaries, dissolve multi-part / cross-sheet
P/O parcels, enforce interior-hole sliver guard and zero-overlap WGS84 partition,
and link to the reconciled 2025 Real Estate Tax Commitment Book.

Outputs:
  * output/garland/parcels.geojsonl
  * output/garland/sheets/map_<sheet>.geojsonl
  * qa/garland/final_parcels_vs_tiger.png
"""
from __future__ import annotations
from collections import Counter
import json
import os
import re
import numpy as np
from shapely import STRtree
import shapely
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G
from parse_tax_roll import canonical_map_lot, loose_lot_key


def _clean_utm_poly(geom):
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    return G.to_multipolygon(geom)


def _sec_entry(rec: dict, relation: str) -> dict:
    return {
        "account": rec["account"],
        "map_lot_raw": rec["map_lot_raw"],
        "owner": rec["owner"],
        "taxacres": rec["taxacres"],
        "land_value": rec["land_value"],
        "building_value": rec["building_value"],
        "exempt_value": rec["exempt_value"],
        "total_value": rec["total_value"],
        "tax_amount": rec["tax_amount"],
        "relation": relation,
    }


def _build_tax_index(tax_roll: dict):
    exact_idx: dict[str, list[dict]] = {}
    loose_idx: dict[str, list[dict]] = {}
    for rec in tax_roll["records"]:
        for ml in (rec.get("map_lots") or []):
            ck = ml["canonical_key"]
            lk = ml["loose_key"]
            if ck:
                exact_idx.setdefault(ck, []).append(rec)
            if lk:
                loose_idx.setdefault(lk, []).append(rec)
    return exact_idx, loose_idx


def _lookup_tax_roll(ck: str | None, exact_idx: dict, loose_idx: dict):
    if not ck:
        return "unmatched", []
    if ck in exact_idx:
        return "exact", exact_idx[ck]
    parts = ck.split("-", 1)
    if len(parts) == 2:
        lk = loose_lot_key(parts[0], parts[1])
        if lk and lk in loose_idx:
            return "loose", loose_idx[lk]
    return "unmatched", []


def _load_optional_json(path: str, default):
    return json.load(open(path)) if os.path.exists(path) else default


def _save_final_qa_plot(features: list[dict], cousub_u: Polygon):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPoly
    from matplotlib.collections import PatchCollection

    fig, ax = plt.subplots(figsize=(11, 11), dpi=150)
    # TIGER boundary
    bx, by = cousub_u.exterior.xy
    ax.plot(bx, by, color="#111111", lw=2.0, label="TIGER 2024 Garland", zorder=6)

    # TIGER roads faint underneath
    roads_path = os.path.join(C.REF_DIR, "garland_roads.geojson")
    if os.path.exists(roads_path):
        roads_fc = json.load(open(roads_path))
        for ft in roads_fc["features"]:
            g = G.to_utm(shape(ft["geometry"]))
            lines = list(g.geoms) if hasattr(g, "geoms") else [g]
            for ln in lines:
                rx, ry = ln.xy
                ax.plot(rx, ry, color="#bbbbbb", lw=0.45, zorder=1)

    linked_patches, unlinked_patches, unlab_patches = [], [], []
    for ft in features:
        p = ft["properties"]
        gu = G.to_utm(shape(ft["geometry"]))
        parts = list(gu.geoms) if isinstance(gu, MultiPolygon) else [gu]
        target = linked_patches if p["tax_account"] is not None else (unlinked_patches if p["lot"] else unlab_patches)
        for poly in parts:
            target.append(MplPoly(np.array(poly.exterior.coords), closed=True))

    if linked_patches:
        ax.add_collection(PatchCollection(linked_patches, facecolor="#4c9f70", edgecolor="#1e4d33", lw=0.35, alpha=0.60, zorder=3))
    if unlinked_patches:
        ax.add_collection(PatchCollection(unlinked_patches, facecolor="#f0ad4e", edgecolor="#8a5a00", lw=0.45, alpha=0.72, zorder=4))
    if unlab_patches:
        ax.add_collection(PatchCollection(unlab_patches, facecolor="#d9534f", edgecolor="#701c19", lw=0.45, alpha=0.72, zorder=4))

    # Legend proxies
    from matplotlib.patches import Patch
    handles = [
        plt.Line2D([0], [0], color="#111111", lw=2.0, label="TIGER 2024 boundary"),
        Patch(facecolor="#4c9f70", alpha=0.60, edgecolor="#1e4d33", label=f"Tax-linked ({len(linked_patches)} parts)"),
        Patch(facecolor="#f0ad4e", alpha=0.72, edgecolor="#8a5a00", label=f"Labeled, unlinked ({len(unlinked_patches)} parts)"),
        Patch(facecolor="#d9534f", alpha=0.72, edgecolor="#701c19", label=f"Unlabeled ({len(unlab_patches)} parts)"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=9)
    ax.set_aspect("equal")
    minx, miny, maxx, maxy = cousub_u.bounds
    ax.set_xlim(minx - 300, maxx + 300)
    ax.set_ylim(miny - 300, maxy + 300)
    ax.set_title(f"Garland, ME — Final {len(features)} Digitized Parcels vs TIGER 2024")
    fig.tight_layout()
    out = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def main():
    C.ensure_dirs()
    georef = json.load(open(os.path.join(C.WORK_DIR, "georef.json")))
    sheet_polys = json.load(open(os.path.join(C.WORK_DIR, "sheet_polys.json")))
    tax_roll = json.load(open(C.TAX_ROLL_JSON))
    exact_idx, loose_idx = _build_tax_index(tax_roll)

    # Optional manual QA overrides across the town:
    #   data/garland/work/qa_overrides.json
    #     {
    #       "drop": ["<sheet>:<poly_id>", ...],
    #       "relabel": {"<sheet>:<poly_id>": {"map": "1", "lot": "35-13", "note": "..."}},
    #       "attach": {"<child_ck>": ["<parent_ck>", "<relation>"]},
    #       "alias": {"<from_ck>": "<to_ck>"}
    #     }
    qa_ov = _load_optional_json(os.path.join(C.WORK_DIR, "qa_overrides.json"), {})
    drop_ids = set(qa_ov.get("drop") or [])
    relabel = qa_ov.get("relabel") or {}
    attachments = qa_ov.get("attach") or {}
    aliases = qa_ov.get("alias") or {}

    raw_items = []
    for s in C.ALL_SHEETS:
        poly_path = os.path.join(C.WORK_DIR, f"map_{s}.polys.json")
        lab_path = os.path.join(C.WORK_DIR, f"map_{s}.labels.json")
        if not os.path.exists(poly_path):
            print(f"WARN missing {poly_path}", flush=True)
            continue
        pdata = json.load(open(poly_path))
        labels = _load_optional_json(lab_path, {})
        M = np.array(georef[s]["M_px_to_utm"], dtype=np.float64)
        s_poly_u = Polygon(sheet_polys[s]["exterior_utm"]).buffer(0)

        for p in pdata["parcels"]:
            key_id = f"{s}:{p['id']}"
            if key_id in drop_ids:
                continue

            # Map pixel rings -> UTM 19N
            def xform(ring):
                arr = np.asarray(ring, dtype=np.float64)
                u = arr @ M[:, :2].T + M[:, 2]
                return [tuple(pt) for pt in u]

            ext_u = xform(p["rings"][0])
            holes_u = [xform(hr) for hr in p["rings"][1:]]
            g_u = _clean_utm_poly(Polygon(ext_u, holes_u))
            if g_u is None or g_u.is_empty:
                continue

            # Clip to official Index sheet polygon (+0.5 m to avoid seam gaps before dissolve).
            # Exception: Map 13 includes lots 13-1, 13-2, 13-2-1, 13-2-2, 13-3 south of Garland Pond
            # outside legend_north's bold Sheet 13 polygon — do not clip Map 13's own parcels!
            if s == "13":
                g_clip = g_u
            else:
                g_clip = _clean_utm_poly(g_u.intersection(s_poly_u.buffer(0.5)))
            if g_clip is None or g_clip.area < 25.0:
                continue

            lab = labels.get(str(p["id"]), {})
            lot = lab.get("lot")
            raw_txt = lab.get("raw", "")
            is_po = bool(lab.get("is_po", False))
            po_target = lab.get("po_target")
            owner_sheet = s
            verified = False
            note = ""

            if key_id in relabel:
                ov = relabel[key_id]
                owner_sheet = str(ov.get("map", s))
                lot = ov.get("lot")
                note = ov.get("note", "qa_override")
                verified = True
                is_po = (owner_sheet != s)
            elif is_po and po_target and "-" in po_target:
                pm, pl = po_target.split("-", 1)
                if pm in C.ALL_SHEETS:
                    owner_sheet = pm
                    lot = pl
                    note = f"P/O continuation from map {s}"

            # On Map 13, skip neighbor P/O parcels (e.g. P/O 5-1, P/O 1-35-*, P/O 2-20)
            # since those are already captured at full extent on their owning sheets!
            if s == "13" and is_po and owner_sheet != "13":
                continue
            # Also skip unlabelled stray polygons south of Garland Pond on Map 13 outside sheet_poly
            if s == "13" and not lot and not g_clip.intersects(s_poly_u):
                continue

            ck = canonical_map_lot(owner_sheet, lot) if (owner_sheet and lot) else None
            if ck and ck in aliases:
                target_ck = aliases[ck]
                owner_sheet, lot = target_ck.split("-", 1)
                note = (note + "; " if note else "") + f"alias {ck}->{target_ck}"
                ck = target_ck

            raw_items.append({
                "src_sheet": s,
                "owner_sheet": owner_sheet,
                "lot": lot,
                "canonical_key": ck,
                "is_po": is_po,
                "geom_utm": g_clip,
                "orig_area": g_clip.area,
                "label_raw": raw_txt,
                "verified": verified,
                "note": note,
                "source_page": 1,
                "source_url": C.SOURCE_URL,
            })

    print(f"Loaded {len(raw_items)} clipped raw polygons across {len(C.ALL_SHEETS)} sheets", flush=True)

    # Group by canonical_key and dissolve multi-part / cross-sheet continuations
    by_ck: dict[str, list[dict]] = {}
    unlabeled = []
    for it in raw_items:
        if it["canonical_key"]:
            by_ck.setdefault(it["canonical_key"], []).append(it)
        else:
            unlabeled.append(it)

    merged = []
    n_dissolved = 0
    for ck, items in by_ck.items():
        # Prefer non-P/O owning sheet items when choosing metadata lead
        items_sorted = sorted(items, key=lambda x: (1 if x["is_po"] else 0, -x["orig_area"]))
        lead = items_sorted[0]
        if len(items) > 1:
            n_dissolved += 1
            geom = _clean_utm_poly(unary_union([x["geom_utm"] for x in items]))
        else:
            geom = lead["geom_utm"]
        if geom is None or geom.area < 25.0:
            continue
        src_sheets = sorted(dict.fromkeys(x["src_sheet"] for x in items), key=lambda z: int(z))
        merged.append({
            "canonical_key": ck,
            "map": lead["owner_sheet"],
            "lot": lead["lot"],
            "geom_utm": geom,
            "orig_area": geom.area,
            "label_raw": " | ".join(dict.fromkeys(x["label_raw"] for x in items_sorted if x["label_raw"]))[:240],
            "label_verified": any(x["verified"] for x in items),
            "source_sheets": src_sheets,
            "source_page": lead["source_page"],
            "source_url": lead["source_url"],
            "note": "; ".join(dict.fromkeys(x["note"] for x in items_sorted if x["note"])),
        })

    for it in unlabeled:
        merged.append({
            "canonical_key": None,
            "map": it["src_sheet"],
            "lot": None,
            "geom_utm": it["geom_utm"],
            "orig_area": it["orig_area"],
            "label_raw": (it["label_raw"] or "")[:240],
            "label_verified": it["verified"],
            "source_sheets": [it["src_sheet"]],
            "source_page": it["source_page"],
            "source_url": it["source_url"],
            "note": it["note"],
        })

    print(f"After dissolving {n_dissolved} multi-part / cross-sheet lots: {len(merged)} features", flush=True)

    # Interior-hole sliver guard: remove holes with area < 200 m2 OR compact < 0.25
    # unless the hole encloses another real parcel polygon.
    m_geoms = [it["geom_utm"] for it in merged]
    m_tree = STRtree(m_geoms)
    slivers_removed = 0
    for idx, it in enumerate(merged):
        g = it["geom_utm"]
        new_parts = []
        changed = False
        for p in g.geoms:
            if not p.interiors:
                new_parts.append(p)
                continue
            keep_h = []
            for h in p.interiors:
                hp = Polygon(h)
                has_parcel = any(
                    j != idx and hp.buffer(-0.2).intersects(m_geoms[j])
                    for j in m_tree.query(hp)
                )
                h_compact = (4.0 * np.pi * hp.area) / max(1e-6, hp.length ** 2)
                if has_parcel or (hp.area >= 200.0 and h_compact >= 0.25):
                    keep_h.append(h)
                else:
                    slivers_removed += 1
                    changed = True
            new_parts.append(Polygon(p.exterior, keep_h))
        if changed:
            it["geom_utm"] = _clean_utm_poly(MultiPolygon(new_parts)) or g
    if slivers_removed:
        print(f"Removed {slivers_removed} interior-hole slivers", flush=True)

    # Disjoint planar partition (labeled-first, smallest-first)
    merged.sort(key=lambda r: (0 if r["canonical_key"] else 1, r["orig_area"]))
    kept = []
    kept_geoms = []
    tree = None
    for item in merged:
        g = item["geom_utm"]
        if kept_geoms:
            if len(kept_geoms) % 100 == 0 or tree is None:
                tree = STRtree(kept_geoms)
            hits = [kept_geoms[i] for i in tree.query(g) if kept_geoms[i].intersects(g)]
            rebuilt_len = (len(kept_geoms) // 100) * 100
            for i in range(rebuilt_len, len(kept_geoms)):
                if kept_geoms[i].intersects(g):
                    hits.append(kept_geoms[i])
            if hits:
                u_hits = unary_union(hits)
                if g.intersection(u_hits).area > 0.01:
                    g = _clean_utm_poly(g.difference(u_hits))
                    if g is None or g.area < 15.0:
                        continue
        item["geom_utm"] = g
        kept.append(item)
        kept_geoms.append(g)

    print(f"Post-partition disjoint features: {len(kept)}", flush=True)

    present_cks = {x["canonical_key"] for x in kept if x["canonical_key"]}
    extra_sec_by_parent: dict[str, list[dict]] = {}
    for child_ck, pair in sorted(attachments.items()):
        parent_ck, rel = pair[0], pair[1]
        if child_ck in present_cks:
            continue
        if parent_ck not in present_cks:
            print(f"WARNING: attachment {child_ck} -> {parent_ck} ({rel}): parent missing!", flush=True)
            continue
        for rec in exact_idx.get(child_ck, []):
            extra_sec_by_parent.setdefault(parent_ck, []).append({**rec, "_relation": rel})

    # Final WGS84 7-dp precision zero-overlap guard
    kept_geo: list[tuple[dict, object]] = []
    geo_geoms: list[object] = []
    geo_tree = None
    for item in kept:
        g_geo = G.clean_wgs84(G.to_geo(item["geom_utm"]))
        if geo_geoms:
            if len(geo_geoms) % 100 == 0 or geo_tree is None:
                geo_tree = STRtree(geo_geoms)
            hits = [geo_geoms[i] for i in geo_tree.query(g_geo) if geo_geoms[i].intersects(g_geo)]
            rebuilt = (len(geo_geoms) // 100) * 100
            for i in range(rebuilt, len(geo_geoms)):
                if geo_geoms[i].intersects(g_geo):
                    hits.append(geo_geoms[i])
            if hits:
                g_geo = G.clean_wgs84(g_geo.difference(unary_union(hits)))
        mp = G.to_multipolygon(g_geo)
        if mp is None:
            continue
        kept_geo.append((item, mp))
        geo_geoms.append(mp)

    features = []
    unlabeled_seq: dict[str, int] = {}
    by_sheet: dict[str, list[dict]] = {s: [] for s in C.ALL_SHEETS}
    assigned_primary: dict[int, str] = {}
    kept_geo.sort(key=lambda pair: (int(pair[0]["map"]), pair[0]["canonical_key"] or "ZZZ"))

    for item, mp in kept_geo:
        s = item["map"]
        ck = item["canonical_key"]
        calc_ac = G.geodesic_area_acres(mp)
        if calc_ac < 0.002:
            continue
        match_kind, recs = _lookup_tax_roll(ck, exact_idx, loose_idx)
        primary = None
        secondary = []
        seen_accts = set()
        for r in recs:
            acct = r["account"]
            if acct in seen_accts:
                continue
            seen_accts.add(acct)
            if primary is None and acct not in assigned_primary:
                primary = r
                assigned_primary[acct] = ck or ""
            else:
                rel = "multi_lot_shared_account" if acct in assigned_primary else "same_lot_account"
                secondary.append(_sec_entry(r, rel))
        for r in extra_sec_by_parent.get(ck or "", []):
            if r["account"] not in seen_accts:
                seen_accts.add(r["account"])
                secondary.append(_sec_entry(r, r["_relation"]))

        tax_ac = primary["taxacres"] if primary else None
        ratio = round(calc_ac / tax_ac, 4) if (tax_ac is not None and tax_ac > 0) else None

        if ck:
            parcelid = ck
        else:
            unlabeled_seq[s] = unlabeled_seq.get(s, 0) + 1
            parcelid = f"{s}-U{unlabeled_seq[s]}"

        props = {
            "parcelid": parcelid,
            "map": s,
            "lot": item["lot"],
            "taxacres": tax_ac,
            "calcacres": round(calc_ac, 3),
            "area_ratio": ratio,
            "tax_roll_match": match_kind,
            "tax_account": primary["account"] if primary else None,
            "map_lot_raw": primary["map_lot_raw"] if primary else None,
            "owner": primary["owner"] if primary else None,
            "mailing_addr": primary["mailing_addr"] if primary else None,
            "situs_addr": primary["situs_addr"] if primary else None,
            "land_value": primary["land_value"] if primary else None,
            "building_value": primary["building_value"] if primary else None,
            "exempt_value": primary["exempt_value"] if primary else None,
            "total_value": primary["total_value"] if primary else None,
            "tax_amount": primary["tax_amount"] if primary else None,
            "exemptions": primary["exemptions"] if primary else None,
            "deed_ref": primary["deed_ref"] if primary else None,
            "secondary_accounts": secondary if secondary else None,
            "source_sheets": item["source_sheets"],
            "label_raw": item["label_raw"],
            "label_verified": item["label_verified"],
            "note": item["note"] or None,
            "source_page": item["source_page"],
            "source_url": item["source_url"],
            "tax_roll_url": C.COMMITMENT_URL,
        }
        ft = {"type": "Feature", "properties": props, "geometry": mapping(mp)}
        features.append(ft)
        by_sheet.setdefault(s, []).append(ft)

    G.write_geojsonl(features, C.PARCELS_GEOJSONL)
    for s in C.ALL_SHEETS:
        G.write_geojsonl(by_sheet.get(s, []), os.path.join(C.OUTPUT_SHEETS_DIR, f"map_{s}.geojsonl"))

    cousub_u = G.load_cousub_utm()
    _save_final_qa_plot(features, cousub_u)

    linked_n = sum(1 for f in features if f["properties"]["tax_account"] is not None)
    labeled_n = sum(1 for f in features if f["properties"]["lot"])
    print(f"Wrote {C.PARCELS_GEOJSONL}: {len(features)} features ({labeled_n} labeled, {linked_n} tax-linked)")


if __name__ == "__main__":
    main()
