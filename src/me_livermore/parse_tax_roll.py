"""Parse and reconcile the 2026 Livermore, ME tax roll from JEO CAMA cards."""
from __future__ import annotations
import json
import os
import re
import config as C

TAX_RATE = 0.020950
COMMITMENT_DATE = "2026-09-22"
CERTIFIED_RATIO = 0.59
DUE_DATES = ["2026-11-17", "2027-04-15"]


def _money_int(s: str | None) -> int | None:
    if not s:
        return None
    m = re.search(r"-?\$?([\d,]+)", s)
    if not m:
        return None
    v = int(m.group(1).replace(",", ""))
    return -v if "-" in s else v


def normalize_sheet_lot(key: str) -> tuple[str, str, list[str]]:
    """Split a JEO key like 'R01-016-2' or 'U18-001' into (sheet, lot_norm, aliases).

    Produces map-local lot aliases so OCR'd labels like '16-2', '016-2', '1', '001',
    '20A', '20-A' all map cleanly back to the canonical account key.
    """
    parts = key.strip().upper().split("-", 1)
    if len(parts) != 2:
        return key.strip().upper(), "", []
    sheet, rest = parts[0], parts[1]
    # Normalize sheet prefix (R01, U08, 999)
    m_sh = re.match(r"^([RU])(\d+)$", sheet)
    if m_sh:
        sheet = f"{m_sh.group(1)}{int(m_sh.group(2)):02d}"

    def strip_zeros(seg: str) -> str:
        m = re.match(r"^0*(\d+)([A-Z]*)$", seg)
        if m:
            return f"{int(m.group(1))}{m.group(2)}"
        return seg

    segs = rest.split("-")
    norm_segs = [strip_zeros(s) for s in segs]
    lot_norm = "-".join(norm_segs)
    aliases = {rest, lot_norm, lot_norm.replace("-", "")}
    # Handle R02-020-A <-> 20A, R09-010-5A <-> 10-5A
    if len(norm_segs) == 2 and re.match(r"^\d+$", norm_segs[0]) and re.match(r"^[A-Z]+$", norm_segs[1]):
        aliases.add(f"{norm_segs[0]}{norm_segs[1]}")
    # Handle 001 -> 1
    if len(norm_segs) == 1:
        aliases.add(norm_segs[0])
    # Strip trailing -ON marker only as secondary info (not an alias colliding with parent lot)
    return sheet, lot_norm, sorted(a for a in aliases if a)


def main():
    summary_raw = json.load(open(C.JEO_SUMMARY_JSON))
    summary_rows = summary_raw["dataSet"]
    cards = {}
    with open(C.JEO_CARDS_JSONL) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if not r.get("error"):
                cards[r["key"]] = r

    # Reconcile card count and totals against summary table
    sum_land_s = sum(_money_int(r.get("LandValue")) or 0 for r in summary_rows)
    sum_bldg_s = sum(_money_int(r.get("BuildingValue")) or 0 for r in summary_rows)
    sum_tot_s = sum_land_s + sum_bldg_s

    records = []
    sum_land_c = sum_bldg_c = sum_real_c = sum_exempt_c = sum_net_c = 0
    sum_tax_c = 0.0
    sum_tax_calc = 0.0
    mismatches = []

    for row in summary_rows:
        key = row["Key"]
        card = cards.get(key)
        sheet, lot_norm, aliases = normalize_sheet_lot(key)
        s_land = _money_int(row.get("LandValue")) or 0
        s_bldg = _money_int(row.get("BuildingValue")) or 0

        if card:
            land_v = card["land_value"] if card["land_value"] is not None else s_land
            bldg_v = card["building_value"] if card["building_value"] is not None else s_bldg
            real_v = card["total_real_value"] if card["total_real_value"] is not None else (land_v + bldg_v)
            ex_v = card["exempt_value"] or 0
            net_v = card["net_taxable_value"] if card["net_taxable_value"] is not None else max(0, real_v - ex_v)
            tax_amt = card["tax_amount"]
            if tax_amt is None:
                tax_amt = round(net_v * TAX_RATE, 2)
            expected_tax = round(net_v * TAX_RATE, 2)
            if abs((tax_amt or 0.0) - expected_tax) > 0.05 and net_v > 0:
                mismatches.append({"key": key, "net": net_v, "tax": tax_amt, "exp": expected_tax})
            owner = card.get("owner") or row.get("OwnerName1")
            situs = card.get("situs_addr") or " ".join(
                p for p in [str(row.get("StreetNumber") or "").strip(), str(row.get("StreetName") or "").strip()] if p
            ) or None
            rec = {
                "key": key,
                "sheet": sheet,
                "lot_norm": lot_norm,
                "lot_aliases": aliases,
                "tax_account": card.get("tax_account"),
                "tax_year": card.get("tax_year") or C.TAX_YEAR,
                "owner": owner,
                "owner1": card.get("owner1") or row.get("OwnerName1"),
                "owner2": card.get("owner2"),
                "mailing_addr": card.get("mailing_addr"),
                "situs_addr": situs,
                "land_value": land_v,
                "building_value": bldg_v,
                "total_value": real_v,
                "exempt_value": ex_v,
                "net_taxable_value": net_v,
                "tax_amount": round(tax_amt, 2) if tax_amt is not None else None,
                "exemptions": card.get("exemptions") or [],
                "taxacres": card.get("taxacres"),
                "tree_growth": bool(card.get("tree_growth", False)),
                "book": card.get("book"),
                "page": card.get("page"),
                "deed_ref": card.get("deed_ref"),
                "owner_since": card.get("owner_since") or row.get("OwnerSince") or None,
                "purchase_price": card.get("purchase_price"),
                "site_raw": card.get("site_raw"),
                "card_url": card.get("url"),
                "is_on_building": "-ON" in key.upper(),
                "is_utility_999": sheet == "999",
            }
        else:
            real_v = s_land + s_bldg
            ex_v = 0
            net_v = real_v
            tax_amt = round(net_v * TAX_RATE, 2)
            situs = " ".join(
                p for p in [str(row.get("StreetNumber") or "").strip(), str(row.get("StreetName") or "").strip()] if p
            ) or None
            rec = {
                "key": key,
                "sheet": sheet,
                "lot_norm": lot_norm,
                "lot_aliases": aliases,
                "tax_account": None,
                "tax_year": C.TAX_YEAR,
                "owner": row.get("OwnerName1"),
                "owner1": row.get("OwnerName1"),
                "owner2": None,
                "mailing_addr": None,
                "situs_addr": situs,
                "land_value": s_land,
                "building_value": s_bldg,
                "total_value": real_v,
                "exempt_value": ex_v,
                "net_taxable_value": net_v,
                "tax_amount": tax_amt,
                "exemptions": [],
                "taxacres": None,
                "tree_growth": False,
                "book": None,
                "page": None,
                "deed_ref": None,
                "owner_since": row.get("OwnerSince") or None,
                "purchase_price": _money_int(row.get("BoughtFor")),
                "site_raw": None,
                "card_url": f"{C.SOURCE_URL}{key}/",
                "is_on_building": "-ON" in key.upper(),
                "is_utility_999": sheet == "999",
            }
        sum_land_c += rec["land_value"] or 0
        sum_bldg_c += rec["building_value"] or 0
        sum_real_c += rec["total_value"] or 0
        sum_exempt_c += rec["exempt_value"] or 0
        sum_net_c += rec["net_taxable_value"] or 0
        sum_tax_c += rec["tax_amount"] or 0.0
        sum_tax_calc += (rec["net_taxable_value"] or 0) * TAX_RATE
        records.append(rec)

    accts = [r["tax_account"] for r in records if r["tax_account"] is not None]
    out = {
        "source_url": C.SOURCE_URL,
        "tax_year": C.TAX_YEAR,
        "commitment_date": COMMITMENT_DATE,
        "tax_rate": TAX_RATE,
        "certified_ratio": CERTIFIED_RATIO,
        "due_dates": DUE_DATES,
        "reconciliation": {
            "summary_count": len(summary_rows),
            "cards_fetched": len(cards),
            "cards_missing": len(summary_rows) - len(cards),
            "unique_keys": len({r["key"] for r in records}),
            "unique_trio_accounts": len(set(accts)),
            "summary_land_value": sum_land_s,
            "summary_building_value": sum_bldg_s,
            "summary_total_value": sum_tot_s,
            "cards_land_value": sum_land_c,
            "cards_building_value": sum_bldg_c,
            "cards_total_value": sum_real_c,
            "cards_exempt_value": sum_exempt_c,
            "cards_net_taxable_value": sum_net_c,
            "cards_committed_tax": round(sum_tax_c, 2),
            "expected_tax_at_mill_rate": round(sum_tax_calc, 2),
            "diff_vs_summary_total": sum_real_c - sum_tot_s,
            "diff_tax_vs_rate": round(sum_tax_c - sum_tax_calc, 2),
            "tax_rate_mismatches_gt_5c": len(mismatches),
            "sample_mismatches": mismatches[:10],
            "on_building_accounts": sum(1 for r in records if r["is_on_building"]),
            "utility_999_accounts": sum(1 for r in records if r["is_utility_999"]),
            "tree_growth_accounts": sum(1 for r in records if r["tree_growth"]),
            "with_taxacres": sum(1 for r in records if r["taxacres"] is not None),
        },
        "accounts": records,
    }
    os.makedirs(C.TAX_ROLL_DIR, exist_ok=True)
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=1)
    rec_d = out["reconciliation"]
    print(json.dumps(rec_d, indent=2))


if __name__ == "__main__":
    main()
