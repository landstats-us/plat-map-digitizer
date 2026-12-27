"""Normalize fetched 2026 Andover JEO CAMA property cards into tax_roll_2026.json."""
from __future__ import annotations
import json
import re
import config as C


def normalize_map_label(m: str) -> str:
    m = str(m).strip().upper()
    if m.isdigit():
        return f"{int(m):03d}"
    return m


def normalize_lot_label(lot: str) -> str:
    """Normalize both JEO keys ('005-B-001', '006-B1', '037') and map labels ('5-B-1', '6-B1', '37')."""
    s = str(lot).strip().upper()
    s = re.sub(r"\s+", "", s)
    parts = s.split("-")
    norm_parts = []
    for p in parts:
        if p.isdigit():
            norm_parts.append(str(int(p)))
        else:
            # Strip leading zeros inside mixed alphanumeric tokens like 'B01' -> 'B1', '005A' -> '5A'
            p2 = re.sub(r"^0+(\d)", r"\1", p)
            norm_parts.append(p2)
    return "-".join(norm_parts)


def canonical_map_lot(map_str: str, lot_str: str) -> str:
    m = normalize_map_label(map_str)
    l = normalize_lot_label(lot_str)
    return f"{int(m)}-{l}" if m.isdigit() else f"{m}-{l}"


def loose_lot_key(ck: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", ck.upper())


def parse_jeo_key(key: str) -> tuple[str, str, str]:
    """Return (map_3digit, lot_norm, canonical_key) from JEO Key like '011-037' or '005-056-006-001'."""
    parts = key.strip().upper().split("-", 1)
    m = normalize_map_label(parts[0])
    lot_raw = parts[1] if len(parts) > 1 else ""
    lot_norm = normalize_lot_label(lot_raw)
    ck = f"{int(m)}-{lot_norm}" if m.isdigit() else f"{m}-{lot_norm}"
    return m, lot_norm, ck


def build_tax_roll():
    raw_by_key = {}
    errors = []
    with open(C.JEO_CARDS_JSONL) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("error"):
                errors.append(r["key"])
            else:
                raw_by_key[r["key"]] = r

    if errors:
        print(f"WARNING: {len(errors)} cards had fetch errors: {errors[:10]}", flush=True)

    records = []
    for key in sorted(raw_by_key):
        r = raw_by_key[key]
        m3, lot_norm, ck = parse_jeo_key(key)
        is_utility = m3 == "000"
        is_on_leased = bool(re.search(r"-ON\d*$", key.upper()))
        parent_key = None
        if is_on_leased:
            p_raw = re.sub(r"-ON\d*$", "", key.upper())
            _, _, parent_key = parse_jeo_key(p_raw)

        # Fallback to summary row if any value was missing
        sr = r.get("summary_row") or {}
        def money_sr(field):
            s = sr.get(field) or ""
            dig = re.sub(r"[^0-9-]", "", s)
            return int(dig) if dig else None

        lv = r.get("land_value") if r.get("land_value") is not None else money_sr("LandValue")
        bv = r.get("building_value") if r.get("building_value") is not None else money_sr("BuildingValue")
        tv = r.get("total_real_value")
        if tv is None and (lv is not None or bv is not None):
            tv = (lv or 0) + (bv or 0)
        exv = r.get("exempt_value") or 0
        ntv = r.get("net_taxable_value")
        if ntv is None and tv is not None:
            ntv = tv - exv

        records.append({
            "jeo_key": key,
            "map": m3,
            "lot": lot_norm,
            "canonical_key": ck,
            "loose_key": loose_lot_key(ck),
            "is_utility": is_utility,
            "is_on_leased": is_on_leased,
            "parent_key": parent_key,
            "account": r.get("tax_account"),
            "owner": r.get("owner") or sr.get("OwnerName1"),
            "mailing_addr": r.get("mailing_addr"),
            "situs_addr": r.get("situs_addr") or (
                f"{sr.get('StreetNumber','')} {sr.get('StreetName','')}".strip() or None
            ),
            "land_value": lv,
            "building_value": bv,
            "exempt_value": exv,
            "total_value": tv,
            "net_taxable_value": ntv,
            "tax_amount": r.get("tax_amount"),
            "exemptions": r.get("exemptions") or [],
            "deed_ref": r.get("deed_ref"),
            "owner_since": r.get("owner_since") or sr.get("OwnerSince") or None,
            "purchase_price": r.get("purchase_price"),
            "taxacres": r.get("taxacres"),
            "tree_growth": bool(r.get("tree_growth", False)),
            "url": r.get("url"),
        })

    parcel_recs = [x for x in records if not x["is_utility"] and not x["is_on_leased"]]
    out = {
        "source": C.SOURCE_URL,
        "tax_year": 2026,
        "n_accounts": len(records),
        "n_utility": sum(1 for x in records if x["is_utility"]),
        "n_on_leased": sum(1 for x in records if x["is_on_leased"]),
        "n_parcel_accounts": len(parcel_recs),
        "total_land_value": sum(x["land_value"] or 0 for x in records),
        "total_building_value": sum(x["building_value"] or 0 for x in records),
        "total_exempt_value": sum(x["exempt_value"] or 0 for x in records),
        "total_real_value": sum(x["total_value"] or 0 for x in records),
        "total_net_taxable_value": sum(x["net_taxable_value"] or 0 for x in records),
        "total_tax_amount": round(sum(x["tax_amount"] or 0.0 for x in records), 2),
        "total_taxacres": round(sum(x["taxacres"] or 0.0 for x in parcel_recs), 2),
        "records": records,
    }
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(
        f"Wrote {C.TAX_ROLL_JSON}: {out['n_accounts']} accounts "
        f"({out['n_parcel_accounts']} parcel, {out['n_on_leased']} -ON building-only, {out['n_utility']} utility), "
        f"total_real=${out['total_real_value']:,}, exempt=${out['total_exempt_value']:,}, "
        f"net_taxable=${out['total_net_taxable_value']:,}, tax=${out['total_tax_amount']:,.2f}, "
        f"parcel_taxacres={out['total_taxacres']:,.2f} ac"
    )


if __name__ == "__main__":
    build_tax_roll()
