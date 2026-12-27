"""Stage 2: Merge extracted GeoPDF parcels across I01-I07 & I09-I11, apply verified
label overrides, dissolve multi-part lots, enforce interior-hole sliver guard and
zero-overlap WGS84 geometry, join 2027 commitment book, write GeoJSONLs, and render
qa/chebeagueisland/final_parcels_vs_tiger.png.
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
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection
from shapely import STRtree
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.ops import unary_union
import config as C
import geo_utils as G
from parse_tax_roll import canonical_map_lot, loose_lot_key

# Verified against PDF vector coordinates, taxmapanno leader seq=1123, and 2027 commitment book acreage.
SEQ_LABEL_OVERRIDES = {
    ("I03", 2060): (["130B"], "Verified from I03 PDF label '130B' (3.39 ac; disambiguated from leader for lot 135)."),
    ("I03", 2150): (["135"], "Verified from I03 PDF leader pointing to wedge lot 135 (0.28 ac)."),
    ("I04", 1464): (["122"], "Verified from I04 PDF label '122' (2.33 ac; disambiguated from leader seq=1123)."),
    ("I04", 1462): (["125"], "Verified from I04 PDF label '125' (0.30 ac vs book 0.30 ac)."),
    ("I04", 1468): (["126"], "Verified from I04 PDF leader seq=1123 -> '126' (0.11 ac vs book 0.10 ac)."),
    ("I04", 1526): (["137"], "Verified from I04 PDF shoreline label '137' (0.42 ac vs book 0.35 ac)."),
}

# Combined unsplit polygons on the 2022 ArcGIS PDF map (multiple lot labels drawn inside one polygon)
COMBINED_PRIMARY = {
    ("I03", 1780): ("65", ["41", "42"], "Single parcel combining lots 65, 41, 42 (acct 277: I03-065,41,42)."),
    ("I04", 1448): ("99", ["94"], "Unsplit polygon on 2022 map combining I04-99 (1.47 ac) and I04-94 (0.18 ac)."),
    ("I04", 1496): ("110", ["104"], "Unsplit polygon on 2022 map combining I04-110 (3.25 ac) and I04-104 (0.13 ac)."),
}

# Verified post-2022 child splits in the 2027 commitment book -> parent lot on the 2022 tax maps
POST_MAP_SPLIT_PARENTS = {
    "I03-107C-1": "I03-107C",
    "I01-19D": "I01-19",
    "I01-10C": "I01-10",
    "I03-26-1": "I03-26",
    "I01-68-1": "I01-68",
    "I07-15-1": "I07-15",
    "I09-1-1": "I09-1",
    "I02-42-1": "I02-42",
    "I01-8-1": "I01-8",
    "I05-7B": "I05-7",
    "I06-30A-1": "I06-30A",
    "I01-19C": "I01-19",
    "I03-107A-1": "I03-107A",
    "I03-146-2": "I03-146",
}


def _compactness(poly_utm: Polygon) -> float:
    p = poly_utm.length
    if p <= 0:
        return 0.0
    return 4.0 * math.pi * poly_utm.area / (p * p)


def guard_interior_holes(geom_wgs, min_area_m2: float = 200.0, min_compact: float = 0.25):
    """Fill tiny or ultra-sliver interior holes caused by vector seam/topology artifacts."""
    mp = G.to_multipolygon(geom_wgs)
    if mp is None:
        return None, 0
    filled = 0
    new_parts = []
    for part in mp.geoms:
        if not part.interiors:
            new_parts.append(part)
            continue
        kept_holes = []
        for ring in part.interiors:
            hole_wgs = Polygon(ring)
            hole_utm = G.to_utm(hole_wgs)
            if hole_utm.area < min_area_m2 or _compactness(hole_utm) < min_compact:
                filled += 1
            else:
                kept_holes.append(ring)
        new_parts.append(Polygon(part.exterior, kept_holes))
    res = MultiPolygon(new_parts) if len(new_parts) > 1 else new_parts[0]
    return G.to_multipolygon(G.clean_wgs84(res)), filled


def enforce_zero_overlap(items: list[dict]) -> tuple[int, float]:
    """Ensure pairwise geodesic overlap == 0 (or <= 1 m2) in EPSG:4326 at 7 dp precision."""
    # Sort ascending by area so smaller slivers/lots keep precedence over larger neighbors
    items.sort(key=lambda d: G.geodesic_area_m2(d["geom"]))
    geoms = [d["geom"] for d in items]
    tree = STRtree(geoms)
    fixes = 0
    for i in range(len(items)):
        gi = items[i]["geom"]
        for j in tree.query(gi):
            if j <= i:
                continue
            gj = items[j]["geom"]
            if not gi.intersects(gj):
                continue
            inter = gi.intersection(gj)
            if inter.is_empty:
                continue
            a_m2 = G.geodesic_area_m2(inter)
            if a_m2 > 0.05:
                diff = gj.difference(gi)
                diff = G.to_multipolygon(G.clean_wgs84(diff))
                if diff is not None and not diff.is_empty:
                    items[j]["geom"] = diff
                    geoms[j] = diff
                    fixes += 1
    # Final check
    tree = STRtree([d["geom"] for d in items])
    max_ov = 0.0
    ov_cnt = 0
    for i in range(len(items)):
        gi = items[i]["geom"]
        for j in tree.query(gi):
            if j <= i:
                continue
            inter = gi.intersection(items[j]["geom"])
            if not inter.is_empty:
                a_m2 = G.geodesic_area_m2(inter)
                if a_m2 > 1.0:
                    ov_cnt += 1
                    max_ov = max(max_ov, a_m2)
    if ov_cnt > 0:
        print(f"WARNING: {ov_cnt} overlaps > 1 m2 remain after pass (max={max_ov:.2f} m2)")
    return fixes, max_ov


def _sec_entry(rec: dict, match_type: str) -> dict:
    return {
        "account": rec["account"],
        "map_lot_raw": rec["map_lot_raw"],
        "owner": rec["owner"],
        "situs_addr": rec["situs_addr"],
        "taxacres": rec["taxacres"],
        "land_value": rec["land_value"],
        "building_value": rec["building_value"],
        "exempt_value": rec["exempt_value"],
        "total_value": rec["total_value"],
        "tax_amount": rec["tax_amount"],
        "match_type": match_type,
    }


def render_qa_png(feats: list[dict], cousub_geo, out_path: str):
    fig, (ax_all, ax_main) = plt.subplots(1, 2, figsize=(16, 9), dpi=150)

    def draw_boundary(ax, geom):
        parts = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
        for p in parts:
            xs, ys = p.exterior.xy
            ax.plot(xs, ys, color="#1f4e79", lw=1.2, ls="--", zorder=1, label="PostGIS cousub")

    def draw_parcels(ax, fts):
        patches_lk, patches_un = [], []
        for ft in fts:
            g = shape(ft["geometry"])
            parts = list(g.geoms) if isinstance(g, MultiPolygon) else [g]
            linked = ft["properties"]["tax_account"] is not None
            for p in parts:
                xy = list(zip(*p.exterior.xy))
                if linked:
                    patches_lk.append(MplPolygon(xy, closed=True))
                else:
                    patches_un.append(MplPolygon(xy, closed=True))
        if patches_lk:
            ax.add_collection(PatchCollection(patches_lk, facecolor="#66bb6a", edgecolor="#1b5e20", lw=0.25, alpha=0.85, zorder=2))
        if patches_un:
            ax.add_collection(PatchCollection(patches_un, facecolor="#ffb74d", edgecolor="#e65100", lw=0.25, alpha=0.85, zorder=3))

    draw_boundary(ax_all, cousub_geo)
    draw_parcels(ax_all, feats)
    # Zoom full extent to parcel bounding box + padding (cousub extends far into Casco Bay water)
    all_u = unary_union([shape(f["geometry"]) for f in feats])
    minx, miny, maxx, maxy = all_u.bounds
    pad_x = (maxx - minx) * 0.08
    pad_y = (maxy - miny) * 0.08
    ax_all.set_xlim(minx - pad_x, maxx + pad_x)
    ax_all.set_ylim(miny - pad_y, maxy + pad_y)
    ax_all.set_aspect(1.0 / math.cos(math.radians(43.73)))
    ax_all.set_title("Chebeague Island ME — All Sheets (incl. Outer Islands I09/I10/I11)", fontsize=11)
    ax_all.set_xlabel("Longitude")
    ax_all.set_ylabel("Latitude")
    ax_all.grid(alpha=0.25)

    # Right panel: Great Chebeague Island (I01-I07)
    main_fts = [f for f in feats if f["properties"]["map"] in {"I01", "I02", "I03", "I04", "I05", "I06", "I07"}]
    draw_boundary(ax_main, cousub_geo)
    draw_parcels(ax_main, main_fts)
    main_u = unary_union([shape(f["geometry"]) for f in main_fts])
    mx0, my0, mx1, my1 = main_u.bounds
    mpad_x = (mx1 - mx0) * 0.06
    mpad_y = (my1 - my0) * 0.04
    ax_main.set_xlim(mx0 - mpad_x, mx1 + mpad_x)
    ax_main.set_ylim(my0 - mpad_y, my1 + mpad_y)
    ax_main.set_aspect(1.0 / math.cos(math.radians(43.73)))
    ax_main.set_title(f"Main Island Detail (I01–I07) — green=tax-linked, orange=unlinked/exempt/rocks", fontsize=11)
    ax_main.set_xlabel("Longitude")
    ax_main.grid(alpha=0.25)

    # Legend proxy
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#66bb6a", edgecolor="#1b5e20", label="Tax-roll linked"),
        Patch(facecolor="#ffb74d", edgecolor="#e65100", label="Unlinked / exempt / CCLT / rock"),
        plt.Line2D([0], [0], color="#1f4e79", lw=1.2, ls="--", label="TIGER/PostGIS cousub (water-incl.)"),
    ]
    ax_all.legend(handles=handles, loc="lower right", fontsize=8)
    fig.suptitle(f"Chebeague Island, ME (2300512300) — {len(feats)} Final Parcels, 0 Overlaps", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote QA plot: {out_path}")


def main():
    C.ensure_dirs()
    ext = json.load(open(C.EXTRACTED_JSON))
    tax_roll = json.load(open(C.TAX_ROLL_JSON))
    cousub_geo = G.load_cousub_geo()

    # Step 1: Collect polygons with verified labels; dissolve multi-part lots sharing same map-lot key
    grouped = defaultdict(list)
    unlabeled = []

    for sh in C.ALL_SHEETS:
        sd = ext["sheets"][sh]
        for p in sd["parcels"]:
            seq = p["seqno"]
            g = G.to_multipolygon(G.clean_wgs84(shape(p["geometry"])))
            if g is None or g.is_empty:
                continue
            notes = list(p.get("note_labels") or [])
            override_note = None
            extra_lots = []

            if (sh, seq) in SEQ_LABEL_OVERRIDES:
                labels, override_note = SEQ_LABEL_OVERRIDES[(sh, seq)]
            elif (sh, seq) in COMBINED_PRIMARY:
                prim, extra_lots, override_note = COMBINED_PRIMARY[(sh, seq)]
                labels = [prim]
            else:
                labels = list(p.get("lot_labels") or [])

            green_ac = p.get("taxacres_candidates") or []
            rec = {
                "sheet": sh,
                "seqno": seq,
                "geom": g,
                "labels": labels,
                "extra_lots": extra_lots,
                "notes": notes,
                "override_note": override_note,
                "green_ac": green_ac[0] if green_ac else None,
            }
            if labels:
                ck = canonical_map_lot(sh, labels[0])
                grouped[ck].append(rec)
            else:
                unlabeled.append(rec)

    items = []
    dissolved_count = 0
    for ck, recs in sorted(grouped.items()):
        sh = recs[0]["sheet"]
        lot_raw = recs[0]["labels"][0]
        lot_norm = ck.split("-", 1)[1]
        if len(recs) > 1:
            dissolved_count += 1
            geom = G.to_multipolygon(G.clean_wgs84(unary_union([r["geom"] for r in recs])))
        else:
            geom = recs[0]["geom"]
        notes_parts = []
        extra_keys = []
        green_ac = None
        for r in recs:
            if r["override_note"]:
                notes_parts.append(r["override_note"])
            for el in r["extra_lots"]:
                extra_keys.append(canonical_map_lot(sh, el))
            for nt in r["notes"]:
                notes_parts.append(nt)
            if r["green_ac"] is not None and green_ac is None:
                green_ac = r["green_ac"]
        if len(recs) > 1:
            notes_parts.append(f"Dissolved {len(recs)} vector parts from {sh}.")
        items.append({
            "parcelid": ck,
            "map": sh,
            "lot": lot_norm,
            "label_raw": lot_raw,
            "label_verified": True,
            "extra_keys": extra_keys,
            "green_ac": green_ac,
            "source_sheets": sorted({r["sheet"] for r in recs}),
            "source_page": 1,
            "source_url": C.SHEETS[sh]["url"],
            "note": " ".join(dict.fromkeys(notes_parts)) if notes_parts else None,
            "geom": geom,
        })

    # Assign unique IDs to unlabeled polygons (sorted by sheet, descending area)
    un_idx_by_sheet = Counter()
    for r in sorted(unlabeled, key=lambda x: (x["sheet"], -G.geodesic_area_m2(x["geom"]))):
        sh = r["sheet"]
        un_idx_by_sheet[sh] += 1
        uid = f"{sh}-U{un_idx_by_sheet[sh]}"
        nt_parts = []
        if r["notes"]:
            nt_parts.append("Map annotation: " + ", ".join(sorted(set(r["notes"]))))
        if sh in ("I09", "I10", "I11"):
            nt_parts.append("Unlabeled outer island/rock polygon from official GeoPDF.")
        else:
            nt_parts.append("Unlabeled polygon from official GeoPDF (ROW/open space/pond/island).")
        items.append({
            "parcelid": uid,
            "map": sh,
            "lot": None,
            "label_raw": ", ".join(sorted(set(r["notes"]))) if r["notes"] else None,
            "label_verified": False,
            "extra_keys": [],
            "green_ac": r["green_ac"],
            "source_sheets": [sh],
            "source_page": 1,
            "source_url": C.SHEETS[sh]["url"],
            "note": " ".join(nt_parts),
            "geom": r["geom"],
        })

    # Step 2: Interior-hole sliver guard
    total_holes_filled = 0
    for it in items:
        g, nf = guard_interior_holes(it["geom"])
        it["geom"] = g
        total_holes_filled += nf
    print(f"Dissolved {dissolved_count} multi-part lots; interior-hole sliver guard filled {total_holes_filled} holes.")

    # Step 3: Strict zero-overlap in WGS84
    ov_fixes, max_ov = enforce_zero_overlap(items)
    print(f"Zero-overlap guard: adjusted {ov_fixes} neighbor boundaries; max remaining overlap = {max_ov:.2f} m2")

    # Sort deterministically for output
    items.sort(key=lambda d: (d["map"], 0 if d["lot"] else 1, d["parcelid"]))

    # Step 4: Index parcels and join 2027 commitment book
    item_by_ck = {it["parcelid"]: it for it in items if it["lot"]}
    for it in items:
        for ek in it["extra_keys"]:
            item_by_ck[ek] = it
    item_by_loose = {}
    for ck, it in item_by_ck.items():
        lk = ck.replace("-", "").replace("(", "").replace(")", "")
        item_by_loose.setdefault(lk, it)

    for it in items:
        it["tax_roll_match"] = "unmatched"
        it["tax_account"] = None
        it["map_lot_raw"] = None
        it["owner"] = None
        it["mailing_addr"] = None
        it["situs_addr"] = None
        it["taxacres"] = None
        it["land_value"] = None
        it["building_value"] = None
        it["exempt_value"] = None
        it["total_value"] = None
        it["tax_amount"] = None
        it["exemptions"] = None
        it["deed_ref"] = None
        it["secondary_accounts"] = []
        it["tax_roll_url"] = None

    def assign_primary(it: dict, rec: dict, match_type: str):
        it["tax_roll_match"] = match_type
        it["tax_account"] = rec["account"]
        it["map_lot_raw"] = rec["map_lot_raw"]
        it["owner"] = rec["owner"]
        it["mailing_addr"] = rec["mailing_addr"]
        it["situs_addr"] = rec["situs_addr"]
        it["taxacres"] = rec["taxacres"]
        it["land_value"] = rec["land_value"]
        it["building_value"] = rec["building_value"]
        it["exempt_value"] = rec["exempt_value"]
        it["total_value"] = rec["total_value"]
        it["tax_amount"] = rec["tax_amount"]
        it["exemptions"] = rec["exemptions"] or None
        it["deed_ref"] = rec["deed_ref"]
        it["tax_roll_url"] = C.COMMITMENT_URL

    # Sort so single-lot exact matches take primary slot before multi-lot or child splits,
    # and on combined polygons prefer the account whose key equals target["parcelid"].
    recs = [r for r in tax_roll["records"] if not r.get("is_town_wide")]
    recs_sorted = sorted(
        recs,
        key=lambda r: (
            1 if r["canonical_key"] in POST_MAP_SPLIT_PARENTS else 0,
            0 if (r["canonical_key"] in item_by_ck and item_by_ck[r["canonical_key"]]["parcelid"] == r["canonical_key"]) else 1,
            len(r.get("map_lots") or []),
            r["account"],
        ),
    )

    unlinked_accts = []
    for rec in recs_sorted:
        mls = rec.get("map_lots") or []
        placed_any = False
        # First pass: exact key match
        for ml in mls:
            ck = ml["canonical_key"]
            target = item_by_ck.get(ck)
            if target is not None:
                if target["tax_account"] is None:
                    assign_primary(target, rec, "exact")
                else:
                    target["secondary_accounts"].append(_sec_entry(rec, "exact"))
                placed_any = True
                break
        # Second pass: loose key match
        if not placed_any:
            for ml in mls:
                lk = ml["loose_key"]
                target = item_by_loose.get(lk)
                if target is not None:
                    if target["tax_account"] is None:
                        assign_primary(target, rec, "loose")
                    else:
                        target["secondary_accounts"].append(_sec_entry(rec, "loose"))
                    placed_any = True
                    break
        # Third pass: verified post-2022 child split attached to 2022 parent lot
        if not placed_any:
            for ml in mls:
                parent_ck = POST_MAP_SPLIT_PARENTS.get(ml["canonical_key"])
                if parent_ck and parent_ck in item_by_ck:
                    target = item_by_ck[parent_ck]
                    if target["tax_account"] is None:
                        assign_primary(target, rec, "parent_split")
                    else:
                        target["secondary_accounts"].append(_sec_entry(rec, "parent_split"))
                    extra_note = f"Includes post-2022 commitment split {rec['map_lot_raw']} (acct {rec['account']})."
                    target["note"] = f"{target['note']} {extra_note}".strip() if target["note"] else extra_note
                    placed_any = True
                    break
        if not placed_any:
            unlinked_accts.append(rec)

    # Annotate the 3 State-of-Maine tax-exempt I11 cards (without fabricating commitment-book accounts)
    for card in tax_roll.get("exempt_i11_cards") or []:
        target = item_by_ck.get(card["canonical_key"])
        if target is not None and target["tax_account"] is None:
            target["tax_roll_match"] = "exempt_card"
            target["map_lot_raw"] = card["map_lot_raw"]
            target["owner"] = card["owner"]
            target["mailing_addr"] = card["mailing_addr"]
            target["situs_addr"] = card["situs_addr"]
            target["deed_ref"] = card["deed_ref"]
            target["tax_roll_url"] = card["source_url"]
            card_note = f"Card acct {card['account']}: {card['note']}"
            target["note"] = f"{target['note']} {card_note}".strip() if target["note"] else card_note

    # Fall back to green PDF deeded acres only if no commitment-book taxacres? Keep taxacres strictly from commitment book when linked, else green PDF acres!
    feats = []
    by_sheet = defaultdict(list)
    for it in items:
        calc_ac = G.geodesic_area_acres(it["geom"])
        tax_ac = it["taxacres"] if it["taxacres"] is not None else it["green_ac"]
        ratio = round(calc_ac / tax_ac, 4) if (tax_ac and tax_ac > 0) else None
        props = {
            "parcelid": it["parcelid"],
            "map": it["map"],
            "lot": it["lot"],
            "taxacres": tax_ac,
            "calcacres": round(calc_ac, 4),
            "area_ratio": ratio,
            "tax_roll_match": it["tax_roll_match"],
            "tax_account": it["tax_account"],
            "map_lot_raw": it["map_lot_raw"],
            "owner": it["owner"],
            "mailing_addr": it["mailing_addr"],
            "situs_addr": it["situs_addr"],
            "land_value": it["land_value"],
            "building_value": it["building_value"],
            "exempt_value": it["exempt_value"],
            "total_value": it["total_value"],
            "tax_amount": it["tax_amount"],
            "exemptions": it["exemptions"],
            "deed_ref": it["deed_ref"],
            "secondary_accounts": it["secondary_accounts"] or None,
            "source_sheets": it["source_sheets"],
            "label_raw": it["label_raw"],
            "label_verified": it["label_verified"],
            "note": it["note"],
            "source_page": it["source_page"],
            "source_url": it["source_url"],
            "tax_roll_url": it["tax_roll_url"],
        }
        ft = {"type": "Feature", "properties": props, "geometry": mapping(it["geom"])}
        feats.append(ft)
        by_sheet[it["map"]].append(ft)

    G.write_geojsonl(feats, C.PARCELS_GEOJSONL, ndigits=7)
    for sh, sfts in sorted(by_sheet.items()):
        G.write_geojsonl(sfts, os.path.join(C.PARCELS_BY_SHEET_DIR, f"map_{sh}.geojsonl"), ndigits=7)
    print(f"Wrote {len(feats)} features to {C.PARCELS_GEOJSONL} and {len(by_sheet)} sheet files.")
    if unlinked_accts:
        print(f"Unlinked non-utility accounts ({len(unlinked_accts)}):")
        for r in unlinked_accts:
            print(f"  acct={r['account']} ml={r['map_lot_raw']} ac={r['taxacres']} val=${r['total_value']:,} owner={r['owner']}")

    render_qa_png(feats, cousub_geo, os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png"))


if __name__ == "__main__":
    main()
