"""Clean KVCOG RomeTaxMapDigitization polygons, enforce zero-overlap, and link 2026 commitment book.

Reads:
  * data/rome/raw/kvcog_rome_parcels.geojson  (official KVCOG/Maine FeatureServer, EPSG:26919->4326)
  * data/rome/work/tax_roll_2026.json         (reconciled 2026 Real Estate Tax Commitment Book)
  * data/rome/reference/rome_boundary.geojson (TIGER 2301163835 boundary)

Writes:
  * output/rome/parcels.geojsonl
  * output/rome/sheets/<map>.geojsonl
  * qa/rome/final_parcels_vs_tiger.png
"""
from __future__ import annotations
import json
import os
import re
from collections import Counter, defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shapely
from shapely import STRtree
from shapely.geometry import mapping, shape, Polygon, MultiPolygon
from shapely.ops import unary_union
import config as C
import geo_utils as G
from parse_tax_roll import norm_map, norm_lot, canonical_key, loose_key

# Documented KVCOG FeatureServer attribute typos verified by owner, acreage, and situs address
# against the 2026 Rome Real Estate Tax Commitment Book.
KVCOG_TYPO_FIXES = {
    841: ("14A", "142", "KVCOG attr typo 14A-042 -> 14A-142 (Tobias Halperin, 0.66 ac, acct 151)"),
    1268: ("22", "110", "KVCOG attr typo 22-010 -> 22-110 (Jon A. & Teresa A. Wathen, 0.65 ac, acct 1584)"),
    1653: ("24", "003B", "KVCOG attr typo 23-003B -> 24-003B (Susan J. LaBelle, 1.25 ac, acct 789)"),
    1301: ("24", "003C", "KVCOG attr typo 23-003C -> 24-003C (Sara LaBelle, 1.24 ac, acct 1777)"),
    1300: ("24", "003D", "KVCOG attr typo 23-003D -> 24-003D (Sandra LaBelle, 1.61 ac, acct 788)"),
    1344: ("24", "027A", "KVCOG attr typo 24-027B -> 24-027A (Karen S. Norman, 0.38 ac, acct 734)"),
    1633: ("25", "019-13", "KVCOG attr typo 25-013-13 -> 25-019-13 (Deborah Dean & Francis Tracy, acct 310)"),
    1736: ("30", "P36", "KVCOG attr typo 30-P63 -> 30-P36 (John Gore, 0.57 ac, acct 1976)"),
}

# Multi-lot range parcels in KVCOG where the commitment book lists only the first lot
# (e.g., situs 'LOTS 71 TO 77' under '14-071').
KVCOG_MULTI_LOT_PREFIX_MAP = {
    "14-071-77": ("14-071", "Merged KVCOG polygon 14-071-77 -> acct 621 (14-071, LOTS 71 TO 77, 3.10 ac)"),
}

_STOP_TOKENS = {
    "THE", "AND", "OR", "OF", "JR", "SR", "II", "III", "TRUST", "REVOCABLE",
    "IRREVOCABLE", "FAMILY", "LLC", "INC", "LTD", "ESTATE", "HEIRS", "ET", "AL",
    "CO", "C", "O", "TRUSTEE", "TRUSTEES", "DATED", "INT", "MAINE", "ROME",
}


def _name_tokens(s: str | None) -> set[str]:
    if not s:
        return set()
    toks = re.findall(r"[A-Z]{2,}", s.upper())
    return {t for t in toks if t not in _STOP_TOKENS}


def _owner_score(kv_owner: str | None, tr_owner: str | None) -> float:
    a = _name_tokens(kv_owner)
    b = _name_tokens(tr_owner)
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, min(len(a), len(b)))


def _parse_kv_acres(val) -> float | None:
    if val is None:
        return None
    s = str(val).strip().replace(",", "")
    if not s:
        return None
    try:
        v = float(s)
        return v if v > 0 else None
    except ValueError:
        return None


def _drop_tiny_holes(geom, min_hole_m2: float = 1.0):
    """Interior-hole sliver guard: remove accidental pinholes < min_hole_m2 while keeping real cutouts."""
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


def _pair_key_from_alias_list(alias_keys: list[str]) -> str | None:
    """Build combined lot signature like '14-026-27' or '15-049-50' for matching KVCOG merged polygons."""
    if len(alias_keys) < 2:
        return None
    maps = {k.split("-", 1)[0] for k in alias_keys}
    if len(maps) != 1:
        return None
    map_s = next(iter(maps))
    parts = []
    for k in alias_keys:
        lt = k.split("-", 1)[1]
        m = re.fullmatch(r"0*(\d+[A-Z]*)", lt)
        parts.append(m.group(1) if m else lt)
    return f"{map_s}-{'-'.join(parts)}"


def _norm_combo_sig(map_s: str, lot_s: str) -> str | None:
    """Normalize a hyphenated merged-lot KVCOG string like '14-026-27', '15-102-106', '22-005-6'."""
    s = lot_s.strip().upper()
    if "-" not in s:
        return None
    toks = [t for t in s.split("-") if t]
    if len(toks) < 2:
        return None
    normed = []
    for t in toks:
        m = re.fullmatch(r"0*(\d+[A-Z]*)", t)
        if not m:
            return None
        normed.append(m.group(1))
    # Sort numerically for order-invariant match ('15-103-99-101' vs '15-99-101-103')
    def sort_key(x):
        m = re.match(r"(\d+)(.*)", x)
        return (int(m.group(1)), m.group(2)) if m else (999999, x)
    return f"{norm_map(map_s)}-{'-'.join(sorted(normed, key=sort_key))}"


def _build_tax_roll_indexes(tax_roll: dict):
    by_exact = defaultdict(list)
    by_loose = defaultdict(list)
    by_combo = defaultdict(list)
    for r in tax_roll["records"]:
        if r.get("is_utility"):
            continue
        for k in r.get("alias_keys", []):
            by_exact[k].append(r)
        for lk in r.get("alias_loose_keys", []):
            by_loose[lk].append(r)
        if len(r.get("alias_keys", [])) >= 2:
            maps = {k.split("-", 1)[0] for k in r["alias_keys"]}
            if len(maps) == 1:
                map_s = next(iter(maps))
                normed = []
                for k in r["alias_keys"]:
                    lt = k.split("-", 1)[1]
                    m = re.fullmatch(r"0*(\d+[A-Z]*)", lt)
                    normed.append(m.group(1) if m else lt)
                def sort_key(x):
                    m = re.match(r"(\d+)(.*)", x)
                    return (int(m.group(1)), m.group(2)) if m else (999999, x)
                sig = f"{map_s}-{'-'.join(sorted(normed, key=sort_key))}"
                by_combo[sig].append(r)
    return by_exact, by_loose, by_combo


def _choose_primary_and_secondary(candidates: list[dict], kv_owner: str | None, dup_group: bool):
    if not candidates:
        return None, []
    # Deduplicate by account number
    uniq = {}
    for r in candidates:
        uniq[r["account"]] = r
    accts = list(uniq.values())
    if dup_group and len(accts) > 1:
        # Duplicate (map, lot) polygons in different subdivision sections (e.g. Map 29 BHA):
        # pick strictly the best owner-name match so the two polygons do not steal each other's account.
        best = max(accts, key=lambda r: (_owner_score(kv_owner, r.get("owner")), not r.get("is_unit_only"), r["total_value"]))
        if _owner_score(kv_owner, best.get("owner")) > 0:
            return best, []
    # Sort: prefer non-unit-only, highest owner score, highest total_value, lowest account
    accts.sort(
        key=lambda r: (
            0 if not r.get("is_unit_only") else 1,
            -_owner_score(kv_owner, r.get("owner")),
            -r["total_value"],
            r["account"],
        )
    )
    return accts[0], accts[1:]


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
    fig, ax = plt.subplots(figsize=(11, 12), dpi=150)
    b_parts = cousub_utm.geoms if hasattr(cousub_utm, "geoms") else [cousub_utm]
    for i, bp in enumerate(b_parts):
        x, y = bp.exterior.xy
        ax.plot(x, y, color="#d62728", lw=1.6, zorder=5, label="TIGER 2301163835 boundary" if i == 0 else None)

    for ft in features:
        p = ft["properties"]
        g = G.to_utm(shape(ft["geometry"]))
        linked = p["tax_account"] is not None
        fc = "#6baed6" if linked else "#fdae6b"
        for poly in (g.geoms if hasattr(g, "geoms") else [g]):
            # Plot with holes properly via PathPatch
            from matplotlib.path import Path
            from matplotlib.patches import PathPatch
            import numpy as np
            verts = []
            codes = []
            for ring in [poly.exterior] + list(poly.interiors):
                coords = np.asarray(ring.coords)
                verts.append(coords)
                c = np.full(len(coords), Path.LINETO, dtype=np.uint8)
                c[0] = Path.MOVETO
                c[-1] = Path.CLOSEPOLY
                codes.append(c)
            path = Path(np.vstack(verts), np.concatenate(codes))
            ax.add_patch(PathPatch(path, facecolor=fc, edgecolor="#222222", linewidth=0.22, alpha=0.82))

    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#6baed6", edgecolor="#222222", lw=0.4, label="Tax-roll linked parcel"),
        Patch(facecolor="#fdae6b", edgecolor="#222222", lw=0.4, label="Unlinked (exempt/state/town/open space)"),
        plt.Line2D([0], [0], color="#d62728", lw=1.6, label="TIGER Rome boundary (2301163835)"),
    ]
    minx, miny, maxx, maxy = cousub_utm.bounds
    pad = 400
    ax.set_xlim(minx - pad, maxx + pad)
    ax.set_ylim(miny - pad, maxy + pad)
    ax.set_aspect("equal")
    ax.legend(handles=handles, loc="lower right", fontsize=9, framealpha=0.95)
    ax.set_title(f"Rome, ME — Final Cleaned Parcels ({len(features)}) vs TIGER Boundary", fontsize=12)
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

    by_exact, by_loose, by_combo = _build_tax_roll_indexes(tax_roll)

    # Step 1: Parse, fix validity, apply typo fixes, drop tiny pinhole slivers
    items = []
    fixed_invalid = 0
    dropped_holes_area = 0.0
    for f in raw_fc["features"]:
        p = f["properties"]
        fid = int(p["FID"])
        raw_block = str(p.get("Block_Numb") or "").strip()
        raw_lot = str(p.get("Lot_Number") or "").strip()
        label_raw = f"{raw_block}-{raw_lot}"
        notes = []

        if fid in KVCOG_TYPO_FIXES:
            map_s, lot_s, note = KVCOG_TYPO_FIXES[fid]
            notes.append(note)
        else:
            map_s = norm_map(raw_block)
            lot_s = norm_lot(raw_lot)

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
        dropped_holes_area += max(0.0, g_mp.area - before_area)

        ck = f"{map_s}-{lot_s}"
        lk = loose_key(map_s, lot_s)
        items.append({
            "fid": fid,
            "map": map_s,
            "lot": lot_s,
            "ck": ck,
            "lk": lk,
            "raw_block": raw_block,
            "raw_lot": raw_lot,
            "label_raw": label_raw,
            "kv_owner": (p.get("Owner_Name") or "").strip() or None,
            "kv_addr": (p.get("Address") or "").strip() or None,
            "kv_acres": _parse_kv_acres(p.get("Acres")),
            "geom_utm": g_mp,
            "notes": notes,
        })

    print(f"Loaded {len(items)} source polygons (fixed {fixed_invalid} invalid, tiny-hole area change={dropped_holes_area:.2f} m2)")

    # Step 2: Zero-overlap pass — subtract higher-priority polygons (individual lots before '000',
    # smaller area before larger area) so 0 overlaps > 1 m2 remain.
    items.sort(key=lambda x: (1 if x["lot"] == "000" else 0, x["geom_utm"].area, x["fid"]))
    geoms = [it["geom_utm"] for it in items]
    tree = STRtree(geoms)
    carved_pairs = 0
    carved_m2 = 0.0
    occupied_parts = []
    # Only run difference against earlier items that genuinely overlap > 0.01 m2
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
            u_blk = unary_union(blockers)
            diff = gi.difference(u_blk)
            if not diff.is_valid:
                diff = shapely.make_valid(diff)
            mp = _drop_tiny_holes(diff, min_hole_m2=1.0)
            if mp is not None:
                items[i]["geom_utm"] = mp
                items[i]["notes"].append(f"Carved {len(blockers)} overlapping higher-priority polygon(s)")
            else:
                items[i]["geom_utm"] = None
    items = [it for it in items if it["geom_utm"] is not None]
    print(f"Zero-overlap pass: carved {carved_pairs} pairs ({carved_m2:.1f} m2)")

    # Step 2b: Convert to WGS84, snap to 1e-7 deg precision, and do one final zero-overlap pass
    # in WGS84 so 1 cm quantization on long shared edges never creates an overlap > 1 m2.
    wgs_geoms = []
    for it in items:
        gw = G.to_multipolygon(G.clean_wgs84(G.to_geo(it["geom_utm"])))
        wgs_geoms.append(gw)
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
            mp = G.to_multipolygon(G.clean_wgs84(diff))
            # Drop accidental pinhole rings < 1 m2 (approx 1e-10 deg^2)
            if mp is not None:
                cleaned = []
                for p in mp.geoms:
                    keep = [r.coords for r in p.interiors if G.geodesic_area_m2(Polygon(r)) >= 1.0]
                    cp = Polygon(p.exterior.coords, keep)
                    if not cp.is_valid:
                        cp = shapely.make_valid(cp)
                    sub = G.to_multipolygon(cp)
                    if sub is not None:
                        cleaned.extend(sub.geoms)
                mp = MultiPolygon(cleaned) if cleaned else None
            wgs_geoms[i] = mp
            w_carved += 1
    print(f"Post-WGS84 zero-overlap pass: adjusted {w_carved} polygon(s)")
    for it, gw in zip(items, wgs_geoms):
        it["geom_wgs"] = gw
    items = [it for it in items if it["geom_wgs"] is not None]

    # Step 3: Duplicate (map, lot) detection for unique parcelid assignment & account disambiguation
    ck_counts = Counter(it["ck"] for it in items)
    ck_seen = Counter()

    # Sort cleanly by map, lot, fid
    items.sort(key=lambda x: (x["map"], x["lot"], x["fid"]))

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
            it["notes"].append(f"Duplicate map-lot {ck} in source ({ck_counts[ck]} polygons; disambiguated as {parcelid})")

        # Match against 2026 commitment book
        match_type = "unmatched"
        candidates = []
        if ck in by_exact:
            candidates = by_exact[ck]
            match_type = "exact"
        elif lk in by_loose:
            candidates = by_loose[lk]
            match_type = "loose"
        else:
            csig = _norm_combo_sig(it["raw_block"], it["raw_lot"])
            if csig and csig in by_combo:
                candidates = by_combo[csig]
                match_type = "loose"
                it["notes"].append(f"Matched combined multi-lot account via signature {csig}")
            elif ck in KVCOG_MULTI_LOT_PREFIX_MAP:
                target_ck, mnote = KVCOG_MULTI_LOT_PREFIX_MAP[ck]
                if target_ck in by_exact:
                    candidates = by_exact[target_ck]
                    match_type = "loose"
                    it["notes"].append(mnote)

        primary, secondary = _choose_primary_and_secondary(candidates, it["kv_owner"], is_dup)

        geom_wgs = it["geom_wgs"]
        if geom_wgs is None:
            continue
        calcacres = round(G.geodesic_area_acres(geom_wgs), 4)

        tax_account = None
        map_lot_raw = None
        owner = it["kv_owner"]
        mailing_addr = None
        situs_addr = it["kv_addr"]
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
            # If this is a multi-lot combined tax account, attach full record to every lot polygon
            # (validate.py counts distinct accounts & distinct values once!).
            tax_account = primary["account"]
            map_lot_raw = primary["map_lot_raw"]
            owner = primary["owner"]
            mailing_addr = primary["mailing_addr"]
            situs_addr = primary["situs_addr"] or it["kv_addr"]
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
        else:
            match_type = "unmatched"

        # Area ratio (skip multi-lot single-polygon ratio mismatch? Still compute if taxacres > 0)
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
