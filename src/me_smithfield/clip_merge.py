"""Clean KVCOG SmithfieldParcels polygons, enforce zero-overlap, and link FY 2026-27 commitment book.

Reads:
  * data/smithfield/raw/kvcog_smithfield_parcels.geojson  (KVCOG FeatureServer/1, 938 polygons)
  * data/smithfield/work/tax_roll_2026.json               (reconciled FY 2026-27 Commitment Book)
  * data/smithfield/reference/smithfield_boundary.geojson (TIGER 2302569155 boundary)

Writes:
  * output/smithfield/parcels.geojsonl
  * output/smithfield/sheets/<map>.geojsonl
  * qa/smithfield/final_parcels_vs_tiger.png
"""
from __future__ import annotations
import json
import os
from collections import Counter, defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path
import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import mapping, shape, Polygon, MultiPolygon
from shapely.ops import unary_union
import config as C
import geo_utils as G
from parse_tax_roll import norm_map, norm_lot, loose_key

# Degenerate sub-1 m2 GIS sliver fragments in KVCOG source (dropped cleanly):
#   OID 909: MAP_BK_LOT='022-'      (0.00 m2)
#   OID 910: MAP_BK_LOT='002-001-A' (0.29 m2 sliver duplicate of OID 101 = 43.82 ac)
DROP_OIDS = {909, 910}

# Documented KVCOG FeatureServer attribute typos verified via STATE_ID, PROPLOCNUM,
# acreage, and situs address against the FY 2026-27 Real Estate Tax Commitment Book.
KVCOG_TYPO_FIXES = {
    168: ("03", "028K", "KVCOG attr typo 003-08-K -> 03-028K (STATE_ID=-003-028-K, Cunliff Ln, 6.19 ac, acct 870)"),
    715: ("14", "038", "KVCOG attr typo 014-037 -> 14-038 (STATE_ID=-014-038, 205 Lake View Dr, 0.06 ac, acct 810)"),
    723: ("14", "045A", "KVCOG attr typo 014-045 -> 14-045A (0.03 ac Lake View Dr Peters lot, acct 630; OID 721 is 0.07 ac 014-045)"),
    849: ("19", "009", "KVCOG attr typo 019-008 -> 19-009 (STATE_ID=-019-009, 6 Fitzgerald Ln, 0.15 ac, acct 163)"),
}

# Blank-label non-parcel features (cemetery & unnumbered wetlands) retained with clean map assignment.
BLANK_OID_META = {
    91: ("02", "CEMETERY-1", "Unnumbered cemetery polygon (TYPE=CEMETERY, 0.53 ac)"),
    244: ("08", "WETLAND-1", "Unnumbered wetland polygon (TYPE=WETLAND, 254.62 ac)"),
    245: ("08", "WETLAND-2", "Unnumbered wetland polygon (TYPE=WETLAND, 146.68 ac)"),
}


def _parse_kv_acres(val) -> float | None:
    if val is None:
        return None
    try:
        v = float(val)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def _drop_tiny_holes(geom, min_hole_m2: float = 1.0):
    """Interior-hole sliver guard: remove accidental pinholes < min_hole_m2."""
    mp = G.to_multipolygon(geom)
    if mp is None:
        return None
    cleaned = []
    for p in mp.geoms:
        keep_rings = []
        for ring in p.interiors:
            if Polygon(ring).area >= min_hole_m2:
                keep_rings.append(ring.coords)
        cp = Polygon(p.exterior.coords, keep_rings)
        if not cp.is_valid:
            cp = shapely.make_valid(cp)
        sub = G.to_multipolygon(cp)
        if sub is not None:
            cleaned.extend(sub.geoms)
    return MultiPolygon(cleaned) if cleaned else None


def _build_tax_roll_indexes(tax_roll: dict):
    by_exact = defaultdict(list)
    by_loose = defaultdict(list)
    by_parent = defaultdict(list)
    direct_keys = set()
    direct_loose = set()
    for r in tax_roll["records"]:
        if r.get("is_utility"):
            continue
        for k in r.get("alias_keys", []):
            by_exact[k].append(r)
            direct_keys.add(k)
        for lk in r.get("alias_loose_keys", []):
            by_loose[lk].append(r)
            direct_loose.add(lk)
    # Index condo / leased-land sub-units under parent_key for polygons that represent the parent lot
    for r in tax_roll["records"]:
        if r.get("is_utility"):
            continue
        pk = r.get("parent_key")
        if pk and pk != r.get("canonical_key"):
            by_parent[pk].append(r)
    return by_exact, by_loose, by_parent


def _sec_payload(r: dict) -> dict:
    return {
        "account": r["account"],
        "map_lot_raw": r["map_lot_raw"],
        "owner": r["owner"],
        "total_value": r["total_value"],
        "tax_amount": r["tax_amount"],
        "unit": r["unit"],
    }


def _plot_qa(features, cousub_utm, out_png: str):
    fig, ax = plt.subplots(figsize=(11, 11), dpi=150)
    b_parts = cousub_utm.geoms if hasattr(cousub_utm, "geoms") else [cousub_utm]
    for i, bp in enumerate(b_parts):
        x, y = bp.exterior.xy
        ax.plot(x, y, color="#d62728", lw=1.6, zorder=5)

    for ft in features:
        p = ft["properties"]
        g = G.to_utm(shape(ft["geometry"]))
        linked = p["tax_account"] is not None
        if p.get("lot") and str(p["lot"]).startswith("WETLAND"):
            fc = "#a1d99b"
        elif linked:
            fc = "#6baed6"
        else:
            fc = "#fdae6b"
        for poly in (g.geoms if hasattr(g, "geoms") else [g]):
            verts, codes = [], []
            for ring in [poly.exterior] + list(poly.interiors):
                coords = np.asarray(ring.coords)
                verts.append(coords)
                c = np.full(len(coords), Path.LINETO, dtype=np.uint8)
                c[0] = Path.MOVETO
                c[-1] = Path.CLOSEPOLY
                codes.append(c)
            path = Path(np.vstack(verts), np.concatenate(codes))
            ax.add_patch(PathPatch(path, facecolor=fc, edgecolor="#222222", linewidth=0.22, alpha=0.82))

    handles = [
        Patch(facecolor="#6baed6", edgecolor="#222222", lw=0.4, label="Tax-roll linked parcel"),
        Patch(facecolor="#fdae6b", edgecolor="#222222", lw=0.4, label="Unlinked (exempt/cemetery/split/non-tax)"),
        Patch(facecolor="#a1d99b", edgecolor="#222222", lw=0.4, label="Unnumbered wetland polygon (KVCOG)"),
        plt.Line2D([0], [0], color="#d62728", lw=1.6, label="TIGER Smithfield boundary (2302569155)"),
    ]
    minx, miny, maxx, maxy = cousub_utm.bounds
    pad = 450
    ax.set_xlim(minx - pad, maxx + pad)
    ax.set_ylim(miny - pad, maxy + pad)
    ax.set_aspect("equal")
    ax.legend(handles=handles, loc="lower right", fontsize=9, framealpha=0.95)
    ax.set_title(f"Smithfield, ME — Final Cleaned Parcels ({len(features)}) vs TIGER Boundary", fontsize=12)
    ax.set_xlabel("EPSG:26919 Easting (m)")
    ax.set_ylabel("EPSG:26919 Northing (m)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    C.ensure_dirs()
    raw_fc = json.load(open(C.KVCOG_GEOJSON))
    tax_roll = json.load(open(C.TAX_ROLL_JSON))
    cousub_geo = G.load_cousub_geo()
    cousub_utm = G.to_utm(cousub_geo)

    by_exact, by_loose, by_parent = _build_tax_roll_indexes(tax_roll)

    # Step 1: Parse, drop degenerate slivers, repair validity, apply typo fixes
    items = []
    fixed_invalid = 0
    dropped_holes_m2 = 0.0
    for f in raw_fc["features"]:
        p = f["properties"]
        oid = int(p["OBJECTID_1"])
        if oid in DROP_OIDS:
            continue

        raw_ml = str(p.get("MAP_BK_LOT") or "").strip()
        kv_type = str(p.get("TYPE") or "").strip()
        kv_loc = str(p.get("PROP_LOC") or "").strip()
        kv_num = p.get("PROPLOCNUM")
        situs_hint = None
        if kv_loc:
            if kv_num and int(kv_num) > 0:
                situs_hint = f"{int(kv_num)} {kv_loc}"
            else:
                situs_hint = kv_loc

        notes = []
        is_blank_feature = False
        if oid in BLANK_OID_META:
            map_s, lot_s, bnote = BLANK_OID_META[oid]
            label_raw = kv_type or "BLANK"
            is_blank_feature = True
            notes.append(bnote)
        elif oid in KVCOG_TYPO_FIXES:
            map_s, lot_s, tnote = KVCOG_TYPO_FIXES[oid]
            label_raw = raw_ml
            notes.append(tnote)
        else:
            raw_m, raw_l = raw_ml.split("-", 1)
            map_s = norm_map(raw_m)
            lot_s = norm_lot(raw_l)
            label_raw = raw_ml

        if kv_type and not is_blank_feature:
            notes.append(f"KVCOG TYPE={kv_type}")

        g_utm = G.to_utm(shape(f["geometry"]))
        if not g_utm.is_valid:
            fixed_invalid += 1
            g_utm = shapely.make_valid(g_utm)
            notes.append("Fixed invalid source geometry with make_valid")
        g_mp = G.to_multipolygon(g_utm)
        if g_mp is None:
            continue
        before_area = g_mp.area
        g_mp = _drop_tiny_holes(g_mp, min_hole_m2=1.0)
        if g_mp is None:
            continue
        dropped_holes_m2 += max(0.0, g_mp.area - before_area)

        ck = f"{map_s}-{lot_s}"
        lk = loose_key(map_s, lot_s)
        items.append({
            "oid": oid,
            "map": map_s,
            "lot": lot_s,
            "ck": ck,
            "lk": lk,
            "label_raw": label_raw,
            "is_blank_feature": is_blank_feature,
            "kv_loc": situs_hint,
            "kv_type": kv_type or None,
            "kv_acres": _parse_kv_acres(p.get("Acreage")),
            "geom_utm": g_mp,
            "notes": notes,
        })

    print(
        f"Loaded {len(items)} source polygons (dropped {len(DROP_OIDS)} degenerate slivers, "
        f"fixed {fixed_invalid} invalid, tiny-hole area change={dropped_holes_m2:.2f} m2)"
    )

    # Step 2: Zero-overlap pass in UTM (smaller area keeps priority)
    items.sort(key=lambda x: (x["geom_utm"].area, x["oid"]))
    tree = STRtree([it["geom_utm"] for it in items])
    carved_pairs = 0
    carved_m2 = 0.0
    for i in range(len(items)):
        gi = items[i]["geom_utm"]
        hits = [int(j) for j in tree.query(gi) if j < i]
        if not hits:
            continue
        blockers = []
        for j in hits:
            inter = gi.intersection(items[j]["geom_utm"])
            if not inter.is_empty and inter.area > 0.01:
                blockers.append(items[j]["geom_utm"])
                carved_pairs += 1
                carved_m2 += inter.area
        if blockers:
            diff = gi.difference(unary_union(blockers))
            if not diff.is_valid:
                diff = shapely.make_valid(diff)
            mp = _drop_tiny_holes(diff, min_hole_m2=1.0)
            if mp is not None:
                items[i]["geom_utm"] = mp
                items[i]["notes"].append(f"Carved {len(blockers)} overlapping higher-priority polygon(s)")
            else:
                items[i]["geom_utm"] = None
    items = [it for it in items if it["geom_utm"] is not None]
    print(f"Zero-overlap pass (UTM): carved {carved_pairs} pairs ({carved_m2:.1f} m2)")

    # Step 2b: Convert to WGS84, snap to 1e-7 deg precision, drop tiny holes < 1 m2 geodesic,
    # and enforce zero-overlap post-quantization
    def _drop_tiny_holes_wgs84(geom, min_hole_m2: float = 1.0):
        mp = G.to_multipolygon(geom)
        if mp is None:
            return None
        cleaned = []
        for p in mp.geoms:
            keep = [r.coords for r in p.interiors if G.geodesic_area_m2(Polygon(r)) >= min_hole_m2]
            cp = Polygon(p.exterior.coords, keep)
            if not cp.is_valid:
                cp = shapely.make_valid(cp)
            sub = G.to_multipolygon(cp)
            if sub is not None:
                cleaned.extend(sub.geoms)
        return MultiPolygon(cleaned) if cleaned else None

    wgs_geoms = [_drop_tiny_holes_wgs84(G.clean_wgs84(G.to_geo(it["geom_utm"])), 1.0) for it in items]
    wtree = STRtree(wgs_geoms)
    w_carved = 0
    for i in range(len(items)):
        gi = wgs_geoms[i]
        if gi is None:
            continue
        hits = [int(j) for j in wtree.query(gi) if j < i and wgs_geoms[j] is not None]
        if not hits:
            continue
        blockers = []
        for j in hits:
            inter = gi.intersection(wgs_geoms[j])
            if not inter.is_empty and G.geodesic_area_m2(inter) > 0.05:
                blockers.append(wgs_geoms[j])
        if blockers:
            diff = gi.difference(unary_union(blockers))
            if not diff.is_valid:
                diff = shapely.make_valid(diff)
            mp = _drop_tiny_holes_wgs84(G.clean_wgs84(diff), 1.0)
            wgs_geoms[i] = mp
            w_carved += 1
    print(f"Post-WGS84 zero-overlap pass: adjusted {w_carved} polygon(s)")
    for it, gw in zip(items, wgs_geoms):
        it["geom_wgs"] = gw
    items = [it for it in items if it["geom_wgs"] is not None]

    # Step 3: Duplicate (map, lot) detection (keep distinct polygons with -P1/-P2 suffixes so
    # road-split or multi-part GIS lots remain zero-overlap individual records)
    ck_counts = Counter(it["ck"] for it in items)
    ck_seen = Counter()

    items.sort(key=lambda x: (x["map"], x["lot"], x["oid"]))

    # Track which parent_keys exist directly as polygons in items
    item_cks = {it["ck"] for it in items}
    item_lks = {it["lk"] for it in items}

    features = []
    by_sheet = defaultdict(list)
    linked_accounts_seen = set()

    for it in items:
        ck = it["ck"]
        lk = it["lk"]
        is_dup = ck_counts[ck] > 1
        ck_seen[ck] += 1
        parcelid = ck if ck_counts[ck] == 1 else f"{ck}-P{ck_seen[ck]}"
        if is_dup:
            it["notes"].append(f"Multi-part lot {ck} in KVCOG ({ck_counts[ck]} polygons; disambiguated as {parcelid})")

        # Match against FY 2026-27 commitment book
        match_type = "unmatched"
        primary = None
        secondary = []
        if not it["is_blank_feature"]:
            candidates = []
            if ck in by_exact:
                candidates = list(by_exact[ck])
                match_type = "exact"
            elif lk in by_loose:
                candidates = list(by_loose[lk])
                match_type = "loose"

            # Attach condo / leased-land sub-accounts whose parent parcel is this lot (e.g. 04-001, 16-025)
            child_accts = []
            for r in by_parent.get(ck, []):
                # Do not swallow a sub-unit that has its own polygon in KVCOG
                if r["canonical_key"] in item_cks or r["loose_key"] in item_lks:
                    continue
                child_accts.append(r)

            if candidates:
                uniq = {r["account"]: r for r in candidates}
                accts = list(uniq.values())
                accts.sort(key=lambda r: (0 if not r.get("is_unit_only") else 1, -r["total_value"], r["account"]))
                primary = accts[0]
                secondary = accts[1:]
                for ch in sorted(child_accts, key=lambda r: r["account"]):
                    if ch["account"] not in uniq:
                        secondary.append(ch)
                if child_accts:
                    it["notes"].append(f"Attached {len(child_accts)} condo/leased-land sub-account(s) on parent lot {ck}")
            elif child_accts:
                # Parent association lot with no separate land account (e.g. 16-025 subdivided for C1..C18)
                child_accts.sort(key=lambda r: r["account"])
                primary = child_accts[0]
                secondary = child_accts[1:]
                match_type = "loose"
                it["notes"].append(f"Subdivided parent lot {ck} linked to {len(child_accts)} condo/unit account(s)")

        geom_wgs = it["geom_wgs"]
        calcacres = round(G.geodesic_area_acres(geom_wgs), 4)

        tax_account = None
        map_lot_raw = None
        owner = it["kv_type"] if it["is_blank_feature"] else None
        mailing_addr = None
        situs_addr = it["kv_loc"]
        taxacres = it["kv_acres"]
        land_value = None
        building_value = None
        exempt_value = None
        total_value = None
        tax_amount = None
        exemptions = None
        deed_ref = None
        sec_list = None
        tax_roll_url = None

        if primary is not None:
            tax_account = primary["account"]
            map_lot_raw = primary["map_lot_raw"]
            owner = primary["owner"]
            mailing_addr = primary["mailing_addr"]
            situs_addr = primary["situs_addr"] or it["kv_loc"]
            if primary["taxacres"] is not None:
                taxacres = primary["taxacres"]
            land_value = primary["land_value"]
            building_value = primary["building_value"]
            exempt_value = primary["exempt_value"]
            total_value = primary["total_value"]
            tax_amount = primary["tax_amount"]
            exemptions = primary["exemptions"] or None
            deed_ref = primary["deed_ref"]
            sec_list = [_sec_payload(s) for s in secondary] if secondary else None
            tax_roll_url = C.COMMITMENT_URL
            linked_accounts_seen.add(tax_account)
            for s in secondary:
                linked_accounts_seen.add(s["account"])

        area_ratio = None
        if taxacres is not None and taxacres > 0:
            area_ratio = round(calcacres / taxacres, 4)

        props = {
            "parcelid": parcelid,
            "map": it["map"],
            "lot": it["lot"],
            "taxacres": taxacres,
            "calcacres": calcacres,
            "area_ratio": area_ratio,
            "tax_roll_match": match_type,
            "tax_account": tax_account,
            "map_lot_raw": map_lot_raw,
            "owner": owner,
            "mailing_addr": mailing_addr,
            "situs_addr": situs_addr,
            "land_value": land_value,
            "building_value": building_value,
            "exempt_value": exempt_value,
            "total_value": total_value,
            "tax_amount": tax_amount,
            "exemptions": exemptions,
            "deed_ref": deed_ref,
            "secondary_accounts": sec_list,
            "source_sheets": [it["map"]],
            "label_raw": it["label_raw"],
            "label_verified": bool(primary is not None and match_type == "exact"),
            "note": "; ".join(it["notes"]) if it["notes"] else None,
            "source_page": C.sheet_page(it["map"]),
            "source_url": C.FEATURESERVER_URL,
            "tax_roll_url": tax_roll_url,
        }
        ft = {"type": "Feature", "properties": props, "geometry": mapping(geom_wgs)}
        features.append(ft)
        by_sheet[it["map"]].append(ft)

    G.write_geojsonl(features, C.PARCELS_GEOJSONL)
    for sheet, sfeats in sorted(by_sheet.items()):
        G.write_geojsonl(sfeats, os.path.join(C.PARCELS_BY_SHEET_DIR, f"{sheet}.geojsonl"))

    qa_png = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    _plot_qa(features, cousub_utm, qa_png)

    linked_n = sum(1 for f in features if f["properties"]["tax_account"] is not None)
    print(f"Wrote {len(features)} parcels to {C.PARCELS_GEOJSONL} ({linked_n} linked, {len(linked_accounts_seen)} distinct accts)")
    print(f"Wrote {len(by_sheet)} per-sheet files to {C.PARCELS_BY_SHEET_DIR}")
    print(f"Wrote QA plot to {qa_png}")


if __name__ == "__main__":
    main()
