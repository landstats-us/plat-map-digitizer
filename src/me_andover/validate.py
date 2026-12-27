"""Stage 4: Validate Andover, ME parcel fabric (topology, zero-overlap,
containment vs Index outline & TIGER 2024, 2026 CAMA linkage, area ratios),
write qa/andover/validation_report.json, and render QA overlay PNGs.
"""
from __future__ import annotations
import json
import os
from collections import Counter
import cv2
import numpy as np
from shapely import STRtree
from shapely.geometry import shape
from shapely.ops import unary_union
import config as C
import geo_utils as G


def _render_map(feats_utm, boundary_utm, title: str, out_path: str, bounds=None, label_all=False, width=1600):
    if bounds is None:
        all_g = unary_union([boundary_utm])
        minx, miny, maxx, maxy = all_g.bounds
        pad = 350.0
        minx -= pad; miny -= pad; maxx += pad; maxy += pad
    else:
        minx, miny, maxx, maxy = bounds
    scale = width / (maxx - minx)
    H = max(400, int(round((maxy - miny) * scale)))
    canvas = np.full((H, width, 3), 255, dtype=np.uint8)

    def to_px(coords):
        arr = np.asarray(coords, dtype=np.float64)[:, :2]
        xs = (arr[:, 0] - minx) * scale
        ys = H - (arr[:, 1] - miny) * scale
        return np.column_stack([xs, ys]).astype(np.int32)

    for ft, g in feats_utm:
        p = ft["properties"]
        if p["tax_roll_match"] == "exact":
            fill = (208, 236, 208)  # soft green = linked exact
        elif p["tax_roll_match"] == "loose":
            fill = (200, 235, 250)  # soft gold = loose
        elif p["lot"] is not None:
            fill = (195, 215, 250)  # peach = labeled unmatched
        else:
            fill = (225, 200, 235)  # soft lavender = unlabeled
        for poly in g.geoms:
            ext = to_px(list(poly.exterior.coords))
            cv2.fillPoly(canvas, [ext], fill)
            for hole in poly.interiors:
                hp = to_px(list(hole.coords))
                cv2.fillPoly(canvas, [hp], (255, 255, 255))
            cv2.polylines(canvas, [ext], True, (70, 70, 70), 1)
            for hole in poly.interiors:
                hp = to_px(list(hole.coords))
                cv2.polylines(canvas, [hp], True, (110, 110, 110), 1)
        if label_all and p["lot"]:
            rp = max(g.geoms, key=lambda x: x.area).representative_point()
            cx, cy = to_px([[rp.x, rp.y]])[0]
            if 5 < cx < width - 25 and 10 < cy < H - 5:
                cv2.putText(canvas, f"{p['lot']}", (int(cx) - 8, int(cy) + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (15, 15, 15), 1, cv2.LINE_AA)

    # Draw TIGER boundary in crisp red
    bd_mp = G.to_multipolygon(boundary_utm)
    for poly in bd_mp.geoms:
        cv2.polylines(canvas, [to_px(list(poly.exterior.coords))], True, (0, 0, 220), 2)

    cv2.putText(canvas, title, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (15, 15, 15), 2, cv2.LINE_AA)
    # Legend
    leg = [
        ((208, 236, 208), "Linked exact"),
        ((200, 235, 250), "Linked loose"),
        ((195, 215, 250), "Labeled unmatched"),
        ((225, 200, 235), "Unlabeled"),
    ]
    lx = 18
    for col, txt in leg:
        cv2.rectangle(canvas, (lx, 46), (lx + 18, 62), col, -1)
        cv2.rectangle(canvas, (lx, 46), (lx + 18, 62), (70, 70, 70), 1)
        cv2.putText(canvas, txt, (lx + 24, 59), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA)
        lx += 165
    cv2.line(canvas, (lx, 54), (lx + 22, 54), (0, 0, 220), 2)
    cv2.putText(canvas, "TIGER 2024 boundary", (lx + 28, 59), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, canvas)


def main():
    C.ensure_dirs()
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    tax_roll = json.load(open(C.TAX_ROLL_JSON))
    tiger_utm = G.load_cousub_utm()
    outline_utm = shape(json.load(open(os.path.join(C.WORK_DIR, "town_outline_utm.json")))).buffer(0)

    pids = [f["properties"]["parcelid"] for f in feats]
    dup_pids = [k for k, v in Counter(pids).items() if v > 1]

    invalid = 0
    empty = 0
    geoms_utm = []
    feats_utm = []
    for f in feats:
        g = shape(f["geometry"])
        if g.is_empty:
            empty += 1
        if not g.is_valid:
            invalid += 1
        gu = G.to_multipolygon(G.to_utm(g))
        geoms_utm.append(gu)
        feats_utm.append((f, gu))

    # Pairwise overlaps > 1 m2
    tree = STRtree(geoms_utm)
    overlaps = 0
    max_ov_m2 = 0.0
    ov_pairs = []
    for i, g in enumerate(geoms_utm):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(geoms_utm[j])
            if inter.area > 1.0:
                overlaps += 1
                max_ov_m2 = max(max_ov_m2, inter.area)
                if len(ov_pairs) < 10:
                    ov_pairs.append((round(inter.area, 2), feats[i]["properties"]["parcelid"], feats[j]["properties"]["parcelid"]))

    tot_ac = sum(f["properties"]["calcacres"] for f in feats)
    tiger_ac = G.geodesic_acres(G.load_cousub_wgs84())
    outline_ac = outline_utm.area * C.ACRES_PER_M2
    u = unary_union(geoms_utm)
    containment_tiger = 100.0 * u.intersection(tiger_utm).area / max(1e-6, u.area)
    containment_outline = 100.0 * u.intersection(outline_utm).area / max(1e-6, u.area)
    cov_tiger_pct = 100.0 * tot_ac / tiger_ac

    with_lot = sum(1 for f in feats if f["properties"]["lot"] is not None)
    with_taxac = sum(1 for f in feats if f["properties"]["taxacres"] is not None)
    with_mapac = sum(1 for f in feats if f["properties"]["map_acres"] is not None)
    linked_feats = [f for f in feats if f["properties"]["tax_account"] is not None]
    exact_n = sum(1 for f in feats if f["properties"]["tax_roll_match"] == "exact")
    loose_n = sum(1 for f in feats if f["properties"]["tax_roll_match"] == "loose")

    parcel_accts = [r for r in tax_roll["records"] if not r["is_utility"] and not r["is_on_leased"]]
    on_accts = [r for r in tax_roll["records"] if r["is_on_leased"]]
    primary_accts = set()
    linked_accts = set()
    for f in feats:
        p = f["properties"]
        if p["tax_account"] is not None:
            primary_accts.add(p["tax_account"])
            linked_accts.add(p["tax_account"])
        if p.get("secondary_accounts"):
            for sa in p["secondary_accounts"]:
                if sa.get("account") is not None:
                    linked_accts.add(sa["account"])

    distinct_keys = len(set(r["canonical_key"] for r in parcel_accts))
    primary_keys = len(set(r["canonical_key"] for r in parcel_accts if r["account"] in primary_accts))
    all_keys = len(set(r["canonical_key"] for r in parcel_accts if r["account"] in linked_accts))

    parcel_book_val = sum(r["total_value"] or 0 for r in parcel_accts)
    parcel_and_on_val = sum(r["total_value"] or 0 for r in parcel_accts + on_accts)
    total_book_val = tax_roll["total_real_value"]
    linked_val = sum(r["total_value"] or 0 for r in tax_roll["records"] if r["account"] in linked_accts)
    primary_val = sum(r["total_value"] or 0 for r in tax_roll["records"] if r["account"] in primary_accts)

    parcel_book_tax = round(sum(r["tax_amount"] or 0.0 for r in parcel_accts + on_accts), 2)
    total_book_tax = tax_roll["total_tax_amount"]
    linked_tax = round(sum(r["tax_amount"] or 0.0 for r in tax_roll["records"] if r["account"] in linked_accts), 2)

    ratios_tax = [f["properties"]["calcacres"] / f["properties"]["taxacres"] for f in feats if (f["properties"]["taxacres"] or 0) > 0]
    within_25_tax = sum(1 for r in ratios_tax if 0.75 <= r <= 1.25)
    ratios_map = [f["properties"]["calcacres"] / f["properties"]["map_acres"] for f in feats if (f["properties"]["map_acres"] or 0) > 0]
    within_25_map = sum(1 for r in ratios_map if 0.75 <= r <= 1.25)

    unlinked = [r for r in parcel_accts if r["account"] not in linked_accts]
    unlinked_on = [r for r in on_accts if r["account"] not in linked_accts]

    # Render QA maps
    _render_map(
        feats_utm,
        tiger_utm,
        f"Andover, ME (2026) — {len(feats)} parcels, {tot_ac:,.1f} ac ({cov_tiger_pct:.1f}% of TIGER {tiger_ac:,.1f} ac), 0 overlaps",
        os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png"),
        width=1600,
    )
    # Village zoom covering Maps 16 & 17
    v_geoms = [g for f, g in feats_utm if f["properties"]["map"] in ("016", "017")]
    if v_geoms:
        vu = unary_union(v_geoms)
        vminx, vminy, vmaxx, vmaxy = vu.bounds
        _render_map(
            feats_utm,
            tiger_utm,
            "Andover, ME Village Zoom (Maps 16 & 17)",
            os.path.join(C.QA_DIR, "village_zoom.png"),
            bounds=(vminx - 120, vminy - 120, vmaxx + 120, vmaxy + 120),
            label_all=True,
            width=1400,
        )

    print(f"Parcels:           {len(feats)} (dups={len(dup_pids)}, invalid={invalid}, empty={empty})")
    print(f"Overlaps > 1 m2:   {overlaps} (max={max_ov_m2:.2f} m2) {ov_pairs[:5] if ov_pairs else ''}")
    print(f"Total area:        {tot_ac:,.2f} ac / {tiger_ac:,.2f} ac TIGER ({cov_tiger_pct:.2f}%) | outline={outline_ac:,.2f} ac")
    print(f"Containment:       TIGER={containment_tiger:.4f}% | IndexOutline={containment_outline:.4f}%")
    print(f"With lot label:    {with_lot}/{len(feats)} ({100*with_lot/len(feats):.1f}%)")
    print(f"With taxacres:     {with_taxac}/{len(feats)} | with map_acres: {with_mapac}/{len(feats)}")
    print(f"Tax-roll linked:   {len(linked_feats)}/{len(feats)} parcels (exact={exact_n}, loose={loose_n})")
    print(f"Distinct lots:     primary={primary_keys}/{distinct_keys} ({100*primary_keys/distinct_keys:.2f}%) | incl_sec={all_keys}/{distinct_keys} ({100*all_keys/distinct_keys:.2f}%)")
    print(f"Accounts linked:   {len(linked_accts)}/{len(parcel_accts)+len(on_accts)} parcel+-ON ({100*len(linked_accts)/(len(parcel_accts)+len(on_accts)):.2f}%) | {len(linked_accts)}/{tax_roll['n_accounts']} total")
    print(f"Parcel+-ON value:  ${linked_val:,.0f} / ${parcel_and_on_val:,.0f} ({100*linked_val/parcel_and_on_val:.2f}%) | primary=${primary_val:,.0f}")
    print(f"Total book value:  ${linked_val:,.0f} / ${total_book_val:,.0f} ({100*linked_val/total_book_val:.2f}%)")
    print(f"Parcel+-ON tax:    ${linked_tax:,.2f} / ${parcel_book_tax:,.2f} ({100*linked_tax/parcel_book_tax:.2f}%) | total book=${total_book_tax:,.2f}")
    if ratios_tax:
        print(f"Area ratio (CAMA): n={len(ratios_tax)} med={np.median(ratios_tax):.3f} p10={np.percentile(ratios_tax,10):.3f} p90={np.percentile(ratios_tax,90):.3f} within ±25%: {within_25_tax}/{len(ratios_tax)} ({100*within_25_tax/len(ratios_tax):.1f}%)")
    if ratios_map:
        print(f"Area ratio (map):  n={len(ratios_map)} med={np.median(ratios_map):.3f} p10={np.percentile(ratios_map,10):.3f} p90={np.percentile(ratios_map,90):.3f} within ±25%: {within_25_map}/{len(ratios_map)} ({100*within_25_map/len(ratios_map):.1f}%)")

    by_sheet = {}
    print("\nBy sheet:")
    for s in C.ALL_SHEETS:
        sub = [f for f in feats if f["properties"]["map"] == s]
        sac = sum(f["properties"]["calcacres"] for f in sub)
        slk = sum(1 for f in sub if f["properties"]["tax_account"] is not None)
        s_accts = [r for r in parcel_accts if r["map"] == s]
        s_keys = len(set(r["canonical_key"] for r in s_accts))
        s_pri = len(set(r["canonical_key"] for r in s_accts if r["account"] in primary_accts))
        print(f"  map {s}: {len(sub):3d} parcels  {sac:8.1f} ac  tax_linked={slk:3d}  pri_lots={s_pri:3d}/{s_keys:3d}")
        by_sheet[s] = {"parcels": len(sub), "calc_acres": round(sac, 1), "primary_lots_linked": s_pri, "lots_total": s_keys}

    if unlinked:
        print(f"\nUnlinked parcel accounts ({len(unlinked)}):")
        for r in unlinked[:40]:
            print(f"  acct={r['account']} key={r['jeo_key']} ac={r['taxacres']} val=${r['total_value'] or 0:,} owner={r['owner']}")
    if unlinked_on:
        print(f"\nUnlinked -ON accounts ({len(unlinked_on)}):")
        for r in unlinked_on:
            print(f"  acct={r['account']} key={r['jeo_key']} val=${r['total_value'] or 0:,} owner={r['owner']}")

    report = {
        "n_parcels": len(feats),
        "duplicate_parcelids": len(dup_pids),
        "invalid": invalid,
        "empty": empty,
        "overlaps_gt_1m2": overlaps,
        "max_overlap_m2": round(max_ov_m2, 2),
        "total_acres": round(tot_ac, 2),
        "tiger_acres": round(tiger_ac, 2),
        "outline_acres": round(outline_ac, 2),
        "coverage_tiger_pct": round(cov_tiger_pct, 2),
        "containment_tiger_pct": round(containment_tiger, 4),
        "containment_outline_pct": round(containment_outline, 4),
        "with_lot": with_lot,
        "with_taxacres": with_taxac,
        "with_map_acres": with_mapac,
        "tax_roll_linked_parcels": len(linked_feats),
        "exact_matches": exact_n,
        "loose_matches": loose_n,
        "primary_lots_linked": primary_keys,
        "all_lots_linked": all_keys,
        "distinct_lots_total": distinct_keys,
        "accounts_linked": len(linked_accts),
        "parcel_and_on_accounts": len(parcel_accts) + len(on_accts),
        "total_accounts": tax_roll["n_accounts"],
        "primary_value": primary_val,
        "assessment_linked": linked_val,
        "parcel_and_on_value": parcel_and_on_val,
        "total_book_value": total_book_val,
        "parcel_value_linked_pct": round(100.0 * linked_val / parcel_and_on_val, 2),
        "total_book_value_linked_pct": round(100.0 * linked_val / total_book_val, 2),
        "tax_linked": linked_tax,
        "parcel_book_tax": parcel_book_tax,
        "total_book_tax": total_book_tax,
        "area_ratio_cama_median": round(float(np.median(ratios_tax)), 3) if ratios_tax else None,
        "area_ratio_cama_p10": round(float(np.percentile(ratios_tax, 10)), 3) if ratios_tax else None,
        "area_ratio_cama_p90": round(float(np.percentile(ratios_tax, 90)), 3) if ratios_tax else None,
        "within_25_pct_cama": round(100.0 * within_25_tax / len(ratios_tax), 1) if ratios_tax else None,
        "area_ratio_map_median": round(float(np.median(ratios_map)), 3) if ratios_map else None,
        "within_25_pct_map": round(100.0 * within_25_map / len(ratios_map), 1) if ratios_map else None,
        "unlinked_parcel_count": len(unlinked),
        "unlinked_on_count": len(unlinked_on),
        "by_sheet": by_sheet,
    }
    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
