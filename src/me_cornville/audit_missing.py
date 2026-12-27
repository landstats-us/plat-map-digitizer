"""Audit output/cornville/parcels.geojsonl against 2026 Valuation Book & geometry checks."""
from __future__ import annotations
import json
import os
import config as C
import geo_utils as G


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    roll = json.load(open(C.TAX_ROLL_JSON))
    real = [
        a for a in roll["accounts"]
        if a.get("map") and int(a["map"]) <= 12 and not a.get("is_utility") and not a.get("is_sub_on")
    ]
    linked = set()
    for f in feats:
        p = f["properties"]
        if p.get("tax_account") is not None:
            linked.add(p["tax_account"])
        for sa in p.get("secondary_accounts") or []:
            linked.add(sa["account"])

    missing = [a for a in real if a["account"] not in linked]
    missing.sort(key=lambda a: -(a["acres"] or 0))
    print(f"Total real (non-sub, non-utility) accounts: {len(real)}, linked: {len(linked)}, missing: {len(missing)}")
    print(f"Missing acres sum: {sum(a['acres'] or 0 for a in missing):.1f} ac, missing value sum: ${sum(a['total_value'] for a in missing):,}")
    print("\nTop 40 missing accounts by acreage:")
    for a in missing[:40]:
        print(f"  {a['canonical_key']:10s} ac={str(a['acres']):>7s} val=${a['total_value']:>9,} owner={str(a['owner'])[:36]}")

    print("\nUnlinked/unlabeled polygons >= 2 ac:")
    unlk = [f["properties"] for f in feats if f["properties"].get("tax_account") is None and f["properties"]["calcacres"] >= 2.0]
    unlk.sort(key=lambda p: -p["calcacres"])
    for p in unlk[:40]:
        print(f"  {p['parcelid']:18s} map={p['map']:>2s} calc={p['calcacres']:6.1f} ac  raw={repr(str(p.get('label_raw'))[:45])}")

    print("\nExtreme area_ratio (<0.55 or >1.65) for taxacres >= 10 ac:")
    ext = [
        f["properties"] for f in feats
        if f["properties"].get("taxacres") and f["properties"]["taxacres"] >= 10.0
        and f["properties"].get("area_ratio") is not None
        and (f["properties"]["area_ratio"] < 0.55 or f["properties"]["area_ratio"] > 1.65)
    ]
    ext.sort(key=lambda p: -abs((p["calcacres"] or 0) - (p["taxacres"] or 0)))
    for p in ext[:30]:
        print(f"  {p['parcelid']:10s} calc={p['calcacres']:6.1f} tax={p['taxacres']:6.1f} ratio={p['area_ratio']:.2f} raw={repr(str(p.get('label_raw'))[:35])}")


if __name__ == "__main__":
    main()
