"""Stage 6: independently validate output/stetson/parcels.geojsonl and 2026/2027 tax-roll linkage."""
from __future__ import annotations
import json
import os
import numpy as np
from shapely import STRtree
from shapely.geometry import shape
import config as C
import geo_utils as G
from parse_tax_roll import TAX_ROLL_JSON

REPORT_JSON = os.path.join(C.QA_DIR, "validation_report.json")


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    cousub = G.load_cousub_geo()
    cousub_ac = G.geodesic_area_acres(cousub)
    water_utm = G.load_water_utm()
    tax_roll = json.load(open(TAX_ROLL_JSON))

    geoms = [shape(f["geometry"]) for f in feats]
    invalid = sum(1 for g in geoms if not g.is_valid or g.is_empty)
    areas = [G.geodesic_area_acres(g) for g in geoms]
    tot_ac = sum(areas)
    inside_area = sum(G.geodesic_area_acres(g.intersection(cousub)) for g in geoms)
    containment_pct = 100.0 * inside_area / max(1e-9, tot_ac)

    water_ov_ac = 0.0
    if water_utm is not None:
        for g in geoms:
            gu = G.to_utm(g)
            inter = gu.intersection(water_utm)
            if not inter.is_empty:
                water_ov_ac += inter.area * G.ACRES_PER_M2

    # Defect scorecard (vertex count, short segments <3m, sharp spikes >135 deg)
    tot_verts = 0
    short_segs = 0
    sharp_spikes = 0
    for g in geoms:
        gu = G.to_utm(g)
        parts = gu.geoms if hasattr(gu, "geoms") else [gu]
        for p in parts:
            for ring in [p.exterior] + list(p.interiors):
                pts = np.asarray(ring.coords, dtype=np.float64)[:-1]
                m = len(pts)
                if m < 3:
                    continue
                tot_verts += m
                for i in range(m):
                    a = pts[i - 1]
                    b = pts[i]
                    c = pts[(i + 1) % m]
                    v1 = a - b
                    v2 = c - b
                    l1 = float(np.hypot(v1[0], v1[1]))
                    l2 = float(np.hypot(v2[0], v2[1]))
                    if l2 < 3.0:
                        short_segs += 1
                    if l1 > 0.5 and l2 > 0.5:
                        cos_a = np.clip(float(np.dot(v1, v2) / (l1 * l2)), -1.0, 1.0)
                        ang_turn = 180.0 - float(np.degrees(np.arccos(cos_a)))
                        if ang_turn > 135.0:
                            sharp_spikes += 1

    # E911 address containment / proximity check
    addrs = G.load_addresses_utm()
    gu_list = [G.to_utm(g) for g in geoms]
    utree = STRtree(gu_list)
    addr_in = 0
    addr_near = 0
    for _, pt in addrs:
        dmin = 9999.0
        for idx in utree.query(pt.buffer(30.0)):
            d = gu_list[idx].distance(pt)
            if d < dmin:
                dmin = d
            if d == 0.0:
                break
        if dmin == 0.0:
            addr_in += 1
            addr_near += 1
        elif dmin <= 25.0:
            addr_near += 1

    tree = STRtree(geoms)
    overlaps = 0
    max_ov_m2 = 0.0
    for i, g in enumerate(geoms):
        for j in tree.query(g):
            if j <= i:
                continue
            inter = g.intersection(geoms[j])
            if not inter.is_empty:
                a_m2 = G.geodesic_area_m2(inter)
                if a_m2 > 1.0:
                    overlaps += 1
                    max_ov_m2 = max(max_ov_m2, a_m2)

    with_lot = sum(1 for f in feats if f["properties"]["lot"])
    with_ac = sum(1 for f in feats if f["properties"]["taxacres"] is not None)
    linked_feats = [f for f in feats if f["properties"]["tax_account"] is not None]
    exact_n = sum(1 for f in feats if f["properties"]["tax_roll_match"] == "exact")
    loose_n = sum(1 for f in feats if f["properties"]["tax_roll_match"] == "loose")

    linked_accts = set()
    for f in linked_feats:
        linked_accts.add(f["properties"]["tax_account"])
        for sec in (f["properties"].get("secondary_accounts") or []):
            linked_accts.add(sec["account"])

    rec_by_acct = {r["account"]: r for r in tax_roll["records"]}
    linked_val = sum(rec_by_acct[a]["total_value"] for a in linked_accts if a in rec_by_acct)
    total_book_val = tax_roll["expected_totals"]["assessment"]
    non_util_accts = [r for r in tax_roll["records"] if r["map_lots"]]
    unlinked_non_util = [r for r in non_util_accts if r["account"] not in linked_accts]

    all_ratios = [
        f["properties"]["area_ratio"]
        for f in feats
        if f["properties"]["area_ratio"] is not None and not f["properties"].get("is_multi_lot")
    ]

    aland_ac = 90680803.0 * G.ACRES_PER_M2
    print(f"Parcels:           {len(feats)}")
    print(f"Invalid/empty:     {invalid}")
    print(f"Overlaps (>1 m2):  {overlaps} (max={max_ov_m2:.2f} m2)")
    print(f"Total area:        {tot_ac:.2f} ac / {aland_ac:.2f} ac ALAND ({100*tot_ac/aland_ac:.2f}%) | {cousub_ac:.2f} ac total")
    print(f"Water overlap:     {water_ov_ac:.2f} ac (target ~0 except island 54-1)")
    print(f"Containment:       {containment_pct:.4f}%")
    print(f"Geometry quality:  verts={tot_verts:,}  short_segs(<3m)={short_segs:,}  sharp_spikes(>135°)={sharp_spikes:,}")
    print(f"E911 addresses:    inside={addr_in}/{len(addrs)} ({100*addr_in/max(1,len(addrs)):.1f}%) | <=25m={addr_near}/{len(addrs)}")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/max(1,len(feats)):.1f}%)")
    print(f"With taxacres:     {with_ac}/{len(feats)} ({100*with_ac/max(1,len(feats)):.1f}%)")
    print(f"Tax-roll linked:   {len(linked_feats)}/{len(feats)} parcels (exact={exact_n}, loose={loose_n})")
    print(
        f"Accounts linked:   {len(linked_accts)}/{len(non_util_accts)} parcel accounts "
        f"({100*len(linked_accts)/max(1, len(non_util_accts)):.1f}%) | "
        f"total w/ utility: {len(linked_accts)}/{tax_roll['n_accounts']}"
    )
    print(f"Assessment linked: ${linked_val:,.0f} / ${total_book_val:,.0f} ({100*linked_val/total_book_val:.2f}%)")
    if all_ratios:
        within_25 = sum(1 for r in all_ratios if 0.75 <= r <= 1.33)
        print(
            f"Area ratio (1-lot): n={len(all_ratios)} med={np.median(all_ratios):.3f} "
            f"p10={np.percentile(all_ratios, 10):.3f} p90={np.percentile(all_ratios, 90):.3f} "
            f"within ±25%: {within_25}/{len(all_ratios)} ({100*within_25/len(all_ratios):.1f}%)"
        )

    print("\nBy sheet:")
    for s in C.ALL_SHEETS:
        sub = [f for f in feats if f["properties"]["map"] == s]
        sac = sum(f["properties"]["calcacres"] for f in sub)
        slot = sum(1 for f in sub if f["properties"]["lot"])
        slk = sum(1 for f in sub if f["properties"]["tax_account"] is not None)
        print(f"  map_{s:2s}: {len(sub):3d} parcels  {sac:7.1f} ac  lot={slot:3d}  tax_linked={slk:3d}")

    if unlinked_non_util:
        print(f"\nUnlinked non-utility commitment-book accounts ({len(unlinked_non_util)}):")
        for r in unlinked_non_util[:30]:
            print(f"  acct={r['account']:4d} ml={r['map_lot_raw']} ac={r['taxacres']} owner={r['owner']}")

    unlinked_val = sum(r["total_value"] for r in unlinked_non_util)
    non_util_val = sum(r["total_value"] for r in non_util_accts)
    by_sheet = {}
    for s in C.ALL_SHEETS:
        sub = [f for f in feats if f["properties"]["map"] == s]
        by_sheet[s] = {
            "parcels": len(sub),
            "calc_acres": round(sum(f["properties"]["calcacres"] for f in sub), 2),
            "with_lot": sum(1 for f in sub if f["properties"]["lot"]),
            "tax_linked": sum(1 for f in sub if f["properties"]["tax_account"] is not None),
        }
    report = {
        "town": f"{C.TOWN_NAME}, {C.STATE_ABBR}",
        "geoid": C.COSUBFP,
        "maps_source": C.SOURCE_URL,
        "maps_vintage": "2014 (Last-Modified 2020-11-13 on stetsonmaine.net)",
        "tax_roll_source": tax_roll["source_url"],
        "tax_roll_vintage": "2026/2027 TAXES (as of 4/1/2026, PDF created 2026-10-16)",
        "tax_year": tax_roll["year"],
        "tax_roll_reconciled": tax_roll["reconciled"],
        "parcels": len(feats),
        "invalid_geoms": invalid,
        "overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov_m2, 4),
        "total_acres": round(tot_ac, 2),
        "aland_acres": round(aland_ac, 2),
        "acres_vs_aland_pct": round(100.0 * tot_ac / aland_ac, 2),
        "cousub_total_acres": round(cousub_ac, 2),
        "tiger_containment_pct": round(containment_pct, 4),
        "water_overlap_acres": round(water_ov_ac, 2),
        "vertices": tot_verts,
        "short_segs_lt_3m": short_segs,
        "sharp_spikes_gt_135deg": sharp_spikes,
        "e911_inside": addr_in,
        "e911_le_25m": addr_near,
        "e911_total": len(addrs),
        "e911_inside_pct": round(100.0 * addr_in / max(1, len(addrs)), 1),
        "with_lot_label": with_lot,
        "with_taxacres": with_ac,
        "linked_parcels": len(linked_feats),
        "linked_parcels_exact": exact_n,
        "linked_parcels_loose": loose_n,
        "linked_accounts": len(linked_accts),
        "total_parcel_accounts": len(non_util_accts),
        "total_roll_accounts": tax_roll["n_accounts"],
        "linked_accounts_pct_parcel": round(100.0 * len(linked_accts) / max(1, len(non_util_accts)), 2),
        "linked_value": linked_val,
        "non_util_value": non_util_val,
        "total_book_value": total_book_val,
        "linked_value_pct_total": round(100.0 * linked_val / total_book_val, 2),
        "linked_value_pct_non_util": round(100.0 * linked_val / max(1, non_util_val), 2),
        "unlinked_non_util_count": len(unlinked_non_util),
        "unlinked_non_util_value": unlinked_val,
        "area_ratio_1lot": (
            {
                "n": len(all_ratios),
                "median": round(float(np.median(all_ratios)), 3),
                "p10": round(float(np.percentile(all_ratios, 10)), 3),
                "p90": round(float(np.percentile(all_ratios, 90)), 3),
                "within_25pct": sum(1 for r in all_ratios if 0.75 <= r <= 1.33),
                "within_25pct_pct": round(100.0 * sum(1 for r in all_ratios if 0.75 <= r <= 1.33) / len(all_ratios), 1),
            }
            if all_ratios else None
        ),
        "by_sheet": by_sheet,
        "unlinked_non_util_accounts": [
            {"account": r["account"], "map_lot_raw": r["map_lot_raw"], "taxacres": r["taxacres"],
             "total_value": r["total_value"], "owner": r["owner"]}
            for r in unlinked_non_util
        ],
    }
    os.makedirs(C.QA_DIR, exist_ok=True)
    with open(REPORT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote {REPORT_JSON}")


if __name__ == "__main__":
    main()
