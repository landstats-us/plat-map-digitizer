"""Join Livermore 2026 CAMA tax roll accounts to output/livermore/parcels.geojsonl.

Multi-pass per-sheet matching with acreage disambiguation:
  1. exact_lot:   lot_id matches account lot_norm or lot_aliases on the same sheet.
                  When multiple polygons claim the same account, pick the one whose
                  map_acres / taxacres ratio is closest to 1.0.
  2. candidate:   check secondary lot_candidates (vector/glm-ocr tokens) against
                  still-unmatched accounts on the same sheet.
  3. fuzzy_glm:   apply conservative OCR-confusion fixes (O->0, I/l->1, S->5, B->8,
                  missing hyphen like '1510'->'15-10' or '611'->'6-11') on glm_text
                  tokens against still-unmatched accounts on the same sheet.
  4. secondary:   attach '-ON' building-only accounts to their parent lot's
                  secondary_accounts JSONB.
  5. Also reports duplicate parcelids and ensures every feature carries a unique
     parcelid (canonical 'R01-016-2' / 'U18-001' for primary matches; unique
     '<sheet>_UNLABELED_<id>' for unmatched parcels).

Writes enriched output/livermore/parcels.geojsonl and qa/livermore/tax_roll_join.json.
"""
from __future__ import annotations
import json
import math
import os
import re
import config as C
import geo_utils as G


def _strip_zeros(seg: str) -> str:
    m = re.match(r"^0*(\d+)([A-Z]*)$", seg)
    return f"{int(m.group(1))}{m.group(2)}" if m else seg


def norm_lot(raw: str | None) -> str | None:
    if not raw:
        return None
    s = str(raw).strip().upper().replace(" ", "")
    s = re.sub(r"[^A-Z0-9\-]", "", s)
    s = re.sub(r"AC$", "", s)
    if not s or re.match(r"^[RU]-\d", s):
        return None
    if not re.match(r"^\d{1,3}[A-Z]{0,2}(?:-\d{1,3}[A-Z]{0,2})?$", s):
        return None
    return "-".join(_strip_zeros(p) for p in s.split("-"))


def _area_score(feat: dict, acct: dict) -> float:
    """Lower is better (log ratio distance from 1.0 between map_acres and taxacres)."""
    ma = float(feat["properties"].get("area_acres_scale") or feat["properties"].get("area_acres_geom") or 0.0)
    ga = float(feat["properties"].get("area_acres_geom") or ma)
    ta = float(acct.get("taxacres") or 0.0)
    if ta <= 0 or ma <= 0:
        return 2.0
    r1 = abs(math.log(max(ma, 0.01) / max(ta, 0.01)))
    r2 = abs(math.log(max(ga, 0.01) / max(ta, 0.01)))
    return min(r1, r2)


def _fuzzy_variants(tok: str) -> list[str]:
    t = tok.upper().strip()
    out = set()
    # Missing hyphen in 2-4 digit tokens like 1510 -> 15-10, 611 -> 6-11, 121 -> 12-1
    if re.match(r"^\d{3,4}[A-Z]?$", t):
        for k in (1, 2):
            if k < len(t):
                nl = norm_lot(f"{t[:k]}-{t[k:]}")
                if nl:
                    out.add(nl)
    # Hyphenated digits + letter: 12-A <-> 12A
    m = re.match(r"^(\d+)-([A-Z]+)$", t)
    if m:
        out.add(f"{m.group(1)}{m.group(2)}")
    m2 = re.match(r"^(\d+)([A-Z]+)$", t)
    if m2:
        out.add(f"{m2.group(1)}-{m2.group(2)}")
    # Single char OCR confusion fix
    rep = str.maketrans({"O": "0", "Q": "0", "I": "1", "L": "1", "S": "5", "B": "8", "Z": "2"})
    fixed = t.translate(rep)
    if fixed != t:
        nl = norm_lot(fixed)
        if nl:
            out.add(nl)
    return list(out)


def _attach_account(p: dict, acct: dict, match_type: str):
    p["parcelid"] = acct["key"]
    p["map"] = acct["sheet"]
    p["lot"] = acct["lot_norm"]
    p["lot_raw"] = p.get("lot_id")
    p["tax_roll_match"] = match_type
    p["tax_account"] = acct["tax_account"]
    p["map_lot_raw"] = acct["key"]
    p["taxyear"] = acct["tax_year"]
    p["owner"] = acct["owner"]
    p["mailing_addr"] = acct["mailing_addr"]
    p["situs_addr"] = acct["situs_addr"]
    p["land_value"] = acct["land_value"]
    p["building_value"] = acct["building_value"]
    p["exempt_value"] = acct["exempt_value"]
    p["total_value"] = acct["total_value"]
    p["net_taxable_value"] = acct["net_taxable_value"]
    p["tax_amount"] = acct["tax_amount"]
    p["exemptions"] = acct["exemptions"] or None
    p["deed_ref"] = acct["deed_ref"]
    p["book"] = acct["book"]
    p["page"] = acct["page"]
    p["owner_since"] = acct["owner_since"]
    p["purchase_price"] = acct["purchase_price"]
    p["tree_growth"] = bool(acct["tree_growth"])
    p["taxacres"] = acct["taxacres"]
    p["calcacres"] = p.get("area_acres_geom")
    p["map_acres"] = p.get("area_acres_scale")
    ta = acct.get("taxacres")
    ma = p.get("area_acres_scale") or p.get("area_acres_geom")
    p["area_ratio"] = round(float(ma) / float(ta), 3) if (ta and ta > 0 and ma) else None
    p["label_raw"] = p.get("glm_text") or p.get("lot_id")
    p["label_verified"] = match_type == "exact_lot" and (p["area_ratio"] is not None and 0.4 <= p["area_ratio"] <= 2.5)
    p["source_url"] = C.SOURCE_URL
    p["tax_roll_url"] = acct.get("card_url") or C.SOURCE_URL


def main():
    feats = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels_raw.geojsonl"))
    tr = json.load(open(C.TAX_ROLL_JSON))
    accounts = tr["accounts"]

    # Partition accounts: regular parcels vs -ON buildings vs 999-* utility
    by_sheet_primary = {}
    on_accounts = []
    util_accounts = []
    for a in accounts:
        if a["is_utility_999"]:
            util_accounts.append(a)
        elif a["is_on_building"]:
            on_accounts.append(a)
        else:
            by_sheet_primary.setdefault(a["sheet"], []).append(a)

    # Alias map per sheet
    alias_map = {}
    for sh, alist in by_sheet_primary.items():
        am = {}
        for a in alist:
            keys = set(a["lot_aliases"]) | {a["lot_norm"]}
            for k in keys:
                nl = norm_lot(k)
                if nl:
                    am.setdefault(nl, []).append(a)
        alias_map[sh] = am

    # Reset match fields on features
    for f in feats:
        p = f["properties"]
        p["tax_roll_match"] = "unmatched"
        p["tax_account"] = None
        p["taxyear"] = C.TAX_YEAR
        p["secondary_accounts"] = []

    matched_keys = set()
    matched_fids = set()

    # Group feature indices by sheet
    f_by_sheet = {}
    for fi, f in enumerate(feats):
        f_by_sheet.setdefault(f["properties"]["sheet"], []).append(fi)

    # Pass 1: exact_lot (resolve collisions by best area_score)
    for sh, fis in f_by_sheet.items():
        am = alias_map.get(sh, {})
        claims = {}  # acct_key -> list[(score, fi, acct)]
        for fi in fis:
            p = feats[fi]["properties"]
            lid = norm_lot(p.get("lot_id"))
            if not lid or lid not in am:
                continue
            for a in am[lid]:
                claims.setdefault(a["key"], []).append((_area_score(feats[fi], a), fi, a))
        # Assign greedily best-scoring (fi, acct) pairs
        all_pairs = []
        for k, lst in claims.items():
            for sc, fi, a in lst:
                all_pairs.append((sc, fi, a))
        all_pairs.sort(key=lambda z: z[0])
        for sc, fi, a in all_pairs:
            if fi in matched_fids or a["key"] in matched_keys:
                continue
            _attach_account(feats[fi]["properties"], a, "exact_lot")
            matched_fids.add(fi)
            matched_keys.add(a["key"])

    # Pass 2: lot_candidates (vector / tesseract / glm secondary tokens)
    for sh, fis in f_by_sheet.items():
        am = alias_map.get(sh, {})
        all_pairs = []
        for fi in fis:
            if fi in matched_fids:
                continue
            p = feats[fi]["properties"]
            cands = list(p.get("lot_candidates") or [])
            for c in cands:
                nl = norm_lot(c)
                if not nl or nl not in am:
                    continue
                for a in am[nl]:
                    if a["key"] in matched_keys:
                        continue
                    sc = _area_score(feats[fi], a)
                    if sc <= 1.8:  # within ~6x area sanity
                        all_pairs.append((sc, fi, a))
        all_pairs.sort(key=lambda z: z[0])
        for sc, fi, a in all_pairs:
            if fi in matched_fids or a["key"] in matched_keys:
                continue
            _attach_account(feats[fi]["properties"], a, "candidate_lot")
            matched_fids.add(fi)
            matched_keys.add(a["key"])

    # Pass 3: fuzzy_glm (OCR confusions + missing hyphen)
    for sh, fis in f_by_sheet.items():
        am = alias_map.get(sh, {})
        all_pairs = []
        for fi in fis:
            if fi in matched_fids:
                continue
            p = feats[fi]["properties"]
            toks = re.findall(r"[A-Za-z0-9\-]+", (p.get("glm_text") or "") + " " + (p.get("lot_id") or ""))
            seen_a = set()
            for t in toks:
                if re.match(r"^[RU]-\d", t.upper()):
                    continue
                for v in _fuzzy_variants(t):
                    for a in am.get(v, []):
                        if a["key"] in matched_keys or a["key"] in seen_a:
                            continue
                        sc = _area_score(feats[fi], a)
                        if sc <= 1.1:  # stricter ~3x area sanity for fuzzy fixes
                            seen_a.add(a["key"])
                            all_pairs.append((sc, fi, a))
        all_pairs.sort(key=lambda z: z[0])
        for sc, fi, a in all_pairs:
            if fi in matched_fids or a["key"] in matched_keys:
                continue
            _attach_account(feats[fi]["properties"], a, "fuzzy_lot")
            matched_fids.add(fi)
            matched_keys.add(a["key"])

    # Pass 4: attach -ON building-only accounts to matching parent lot
    key_to_fi = {feats[fi]["properties"].get("parcelid"): fi for fi in matched_fids}
    on_linked = 0
    on_val_linked = 0
    for a in on_accounts:
        # e.g. R06-056-A-ON -> R06-056-A
        parent = re.sub(r"-ON(-\d+)?$", "", a["key"].upper())
        # Also handle R10-026-ON-2 -> R10-026
        fi = key_to_fi.get(parent)
        if fi is not None:
            feats[fi]["properties"]["secondary_accounts"].append({
                "key": a["key"], "tax_account": a["tax_account"],
                "owner": a["owner"], "total_value": a["total_value"],
                "building_value": a["building_value"], "tax_amount": a["tax_amount"],
            })
            on_linked += 1
            on_val_linked += a["total_value"] or 0

    # Fill unmatched parcel fields and guarantee unique parcelid
    seen_pid = set()
    for fi, f in enumerate(feats):
        p = f["properties"]
        if not p.get("parcelid"):
            p["parcelid"] = f"{p['sheet']}_UNLABELED_{p['id']}"
            p["map"] = p["sheet"]
            p["lot"] = p.get("lot_id")
            p["calcacres"] = p.get("area_acres_geom")
            p["map_acres"] = p.get("area_acres_scale")
            p["taxyear"] = C.TAX_YEAR
            p["source_url"] = C.SOURCE_URL
            p["tax_roll_url"] = C.SOURCE_URL
            p["label_raw"] = p.get("glm_text") or p.get("lot_id")
            p["label_verified"] = False
        base_pid = p["parcelid"]
        if base_pid in seen_pid:
            k = 2
            while f"{base_pid}_P{k}" in seen_pid:
                k += 1
            p["parcelid"] = f"{base_pid}_P{k}"
        seen_pid.add(p["parcelid"])

    # Drop verbose internal scratch fields if desired (keep label_raw)
    for f in feats:
        f["properties"].pop("lot_candidates", None)
        f["properties"].pop("glm_text", None)

    G.write_geojsonl(feats, C.PARCELS_GEOJSONL)

    # Stats
    acct_map = {a["key"]: a for a in accounts}
    primary_val = sum(acct_map[k]["total_value"] or 0 for k in matched_keys)
    tot_val = sum(a["total_value"] or 0 for a in accounts)
    tot_non999 = sum(1 for a in accounts if not a["is_utility_999"])
    tot_linked = len(matched_keys) + on_linked
    linked_val = primary_val + on_val_linked
    by_match = {}
    for fi in matched_fids:
        mt = feats[fi]["properties"]["tax_roll_match"]
        by_match[mt] = by_match.get(mt, 0) + 1
    per_sheet = {}
    for sh in sorted(set(by_sheet_primary) | set(f_by_sheet)):
        ca = len(by_sheet_primary.get(sh, []))
        la = sum(1 for fi in f_by_sheet.get(sh, []) if fi in matched_fids)
        nf = len(f_by_sheet.get(sh, []))
        per_sheet[sh] = {"cama": ca, "polys": nf, "linked": la, "pct": round(100 * la / ca, 1) if ca else 0.0}

    ratios = [
        feats[fi]["properties"]["area_ratio"]
        for fi in matched_fids
        if feats[fi]["properties"].get("area_ratio") is not None and feats[fi]["properties"]["area_ratio"] > 0
    ]
    ratios.sort()
    med_ratio = ratios[len(ratios) // 2] if ratios else None

    report = {
        "total_parcels": len(feats),
        "unique_parcelids": len(seen_pid),
        "tax_roll_accounts_total": len(accounts),
        "tax_roll_accounts_non_utility": tot_non999,
        "linked_primary_accounts": len(matched_keys),
        "linked_secondary_on_accounts": on_linked,
        "linked_total_accounts": tot_linked,
        "linked_accounts_pct_of_total": round(100 * tot_linked / len(accounts), 2),
        "linked_primary_pct_of_non_utility": round(100 * len(matched_keys) / tot_non999, 2),
        "linked_value_dollars": linked_val,
        "total_roll_value_dollars": tot_val,
        "linked_value_pct": round(100 * linked_val / tot_val, 2),
        "utility_999_unmapped_value": sum(a["total_value"] or 0 for a in util_accounts),
        "by_match_type": by_match,
        "median_area_ratio_linked": med_ratio,
        "per_sheet": per_sheet,
    }
    json.dump(report, open(os.path.join(C.QA_DIR, "tax_roll_join.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "per_sheet"}, indent=2))
    print("\nPer-sheet summary:")
    for sh, d in per_sheet.items():
        print(f"  {sh:4}: cama={d['cama']:3d}  polys={d['polys']:3d}  linked={d['linked']:3d} ({d['pct']:5.1f}%)")


if __name__ == "__main__":
    main()
