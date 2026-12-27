"""Parse Harmony, ME 2026 Valuation Book PDF (Microsoft Access 'Maine Tax Book',
150 pages, dated 10-08-2026) and reconcile penny-for-penny against Page 149 Grand Totals.

Outputs:
  * data/harmony/tax_roll_2026.json
"""
from __future__ import annotations
import json
import os
import re
from collections import Counter
import pymupdf
import config as C


def normalize_map_lot(raw: str) -> tuple[str, str, str]:
    """'04-138-00-00' -> ('4', '138', '4-138'), '12-25-01-00' -> ('12', '25-1', '12-25-1')."""
    raw = raw.strip().upper()
    parts = raw.split("-")
    if len(parts) != 4:
        return "", "", raw

    def strip_z(s: str) -> str:
        m = re.match(r"^0*(\d+)([A-Z]*)$", s)
        if m:
            return f"{int(m.group(1))}{m.group(2)}"
        return s

    mp = strip_z(parts[0])
    l1 = strip_z(parts[1])
    l2 = strip_z(parts[2])
    l3 = strip_z(parts[3])
    lot_parts = [l1]
    if l2 and l2 != "0":
        lot_parts.append(l2)
    if l3 and l3 != "0":
        lot_parts.append(l3)
    lot = "-".join(lot_parts)
    key = f"{mp}-{lot}"
    return mp, lot, key


def _money_int(s: str) -> int:
    s = s.replace("$", "").replace(",", "").strip()
    if not s:
        return 0
    neg = s.startswith("(") and s.endswith(")")
    if neg:
        s = s[1:-1].strip()
    val = int(round(float(s)))
    return -val if neg else val


def _money_flt(s: str) -> float:
    s = s.replace("$", "").replace(",", "").strip()
    if not s:
        return 0.0
    neg = s.startswith("(") and s.endswith(")")
    if neg:
        s = s[1:-1].strip()
    val = round(float(s), 2)
    return -val if neg else val


def building_val_zero(v: int) -> bool:
    return v == 0


def parse_valuation_book(pdf_path: str = C.VALUATION_PDF) -> dict:
    doc = pymupdf.open(pdf_path)
    full_pages = [doc[i].get_text("text") for i in range(len(doc))]

    records = []
    # Find summary page dynamically ("Grand Totals")
    summary_idx = next(i for i, t in enumerate(full_pages) if "Grand Totals" in t and "Total Land Value" in t)
    key_re = re.compile(r"^\d{2}-\d{2,3}[A-Z]?-\d{2}[A-Z]?-\d{2}[A-Z]?$")

    for pno in range(summary_idx):
        text = full_pages[pno]
        if "Valuation Summary" in text:
            continue
        lines = [l.rstrip() for l in text.splitlines()]
        clean = []
        for l in lines:
            ls = l.strip()
            if not ls:
                continue
            if (
                ls.startswith("Valuation Book")
                or ls.startswith("For the Town of HARMONY")
                or ls.startswith("Page ")
                or ls == "Maine Tax Book"
            ):
                continue
            clean.append(ls)

        idxs = [i for i, l in enumerate(clean) if key_re.match(l)]
        # Sanity: warn on lines containing "Value of Real Estate" without matching key
        n_vre = sum(1 for l in clean if l == "Value of Real Estate")
        if n_vre != len(idxs):
            print(f"WARNING p.{pno+1}: {n_vre} 'Value of Real Estate' vs {len(idxs)} keys")
        for k, start in enumerate(idxs):
            end = idxs[k + 1] if k + 1 < len(idxs) else len(clean)
            blk = clean[start:end]
            rec = _parse_record(blk, pno + 1, len(records) + 1)
            records.append(rec)

    psum = full_pages[summary_idx]

    def grab(pattern, cast=float):
        m = re.search(pattern, psum)
        if not m:
            raise RuntimeError(f"Could not find summary pattern: {pattern}")
        return cast(m.group(1).replace(",", ""))

    expected = {
        "land_value": grab(r"Total Land Value\s+\$([\d,]+\.\d{2})", lambda s: int(round(float(s)))),
        "building_value": grab(r"Total Building Value\s+\$([\d,]+\.\d{2})", lambda s: int(round(float(s)))),
        "total_value": grab(r"Total Value\s+\$([\d,]+\.\d{2})", lambda s: int(round(float(s)))),
        "exempt_value": grab(r"Total Exempt Amount\s+\$([\d,]+\.\d{2})", lambda s: int(round(float(s)))),
        "net_value": grab(r"Total Net Value\s+\$([\d,]+\.\d{2})", lambda s: int(round(float(s)))),
        "total_tax": grab(r"Total Tax\s+\$([\d,]+\.\d{2})", float),
        "pers_value": grab(r"Total Personal Property Value\s+\$([\d,]+\.\d{2})", lambda s: int(round(float(s)))),
        "pers_tax": grab(r"Total Personal Property Tax\s+\$([\d,]+\.\d{2})", float),
        "grand_total_tax": grab(r"Grand Total All Taxes\s+\$([\d,]+\.\d{2})", float),
    }

    got = {
        "land_value": sum(r["land_value"] for r in records),
        "building_value": sum(r["building_value"] for r in records),
        "total_value": sum(r["total_value"] for r in records),
        "exempt_value": sum(r["exempt_value"] for r in records),
        "net_value": sum(r["net_value"] for r in records),
        "real_tax": round(sum(r["real_tax"] for r in records), 2),
        "pers_value": sum(r["pers_value"] for r in records),
        "pers_tax": round(sum(r["pers_tax"] for r in records), 2),
        "grand_total_tax": round(sum(r["tax_amount"] for r in records), 2),
    }

    by_map = Counter(r["map"] for r in records)
    distinct_keys = set(r["canonical_key"] for r in records)
    dups = {k: v for k, v in Counter(r["canonical_key"] for r in records).items() if v > 1}
    re_ac = sum(r["taxacres"] or 0.0 for r in records if not r["is_personal_only"])
    n_re = sum(1 for r in records if not r["is_personal_only"])
    n_pp = sum(1 for r in records if r["is_personal_only"])

    print(f"Parsed {len(records)} accounts ({n_re} RE, {n_pp} personal-only, {len(distinct_keys)} distinct map-lots, {len(dups)} duplicated)")
    print(f"Sum RE taxacres = {re_ac:,.2f} ac")
    print(f"Reconciliation vs Page {summary_idx+1} Grand Totals:")
    for fld in ["land_value", "building_value", "total_value", "exempt_value", "net_value", "pers_value"]:
        diff = got[fld] - expected[fld]
        print(f"  {fld:16s}: parsed={got[fld]:>14,}  expected={expected[fld]:>14,}  diff={diff:+d}")
    for fld in ["pers_tax", "grand_total_tax"]:
        diff = round(got[fld] - expected[fld], 2)
        print(f"  {fld:16s}: parsed={got[fld]:>14,.2f}  expected={expected[fld]:>14,.2f}  diff={diff:+.2f}")
    print("  By map:", dict(sorted(by_map.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 999)))
    if dups:
        print(f"  Duplicated keys ({len(dups)}): {list(sorted(dups.items()))[:25]}")
    # Flag utility / special accounts
    utils = [r for r in records if r["is_utility"]]
    print(f"  Utility accounts ({len(utils)}): {[(r['canonical_key'], r['owner'], r['total_value']) for r in utils]}")

    out = {
        "source_pdf": os.path.basename(pdf_path),
        "source_url": C.COMMITMENT_URL,
        "tax_year": 2026,
        "valuation_date": "2026-10-08",
        "n_accounts": len(records),
        "n_real_estate": n_re,
        "n_personal_only": n_pp,
        "n_distinct_keys": len(distinct_keys),
        "sum_re_taxacres": round(re_ac, 2),
        "expected_totals": expected,
        "parsed_totals": got,
        "records": records,
    }
    C.ensure_dirs()
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)
    return out


def _parse_record(blk: list[str], page: int, account: int) -> dict:
    ml_raw = blk[0]
    mp, lot, canon = normalize_map_lot(ml_raw)

    def idx_of(label):
        try:
            return blk.index(label)
        except ValueError:
            return -1

    i_vre = idx_of("Value of Real Estate")
    i_vpp = idx_of("Value of Pers. Prop.")
    i_nt = idx_of("Net Taxable")
    i_pl = idx_of("(PHYSICAL LOCATION)")
    i_tx = idx_of("Taxes")
    i_bt = idx_of("Bete")

    book = page_ref = ""
    if i_vre > 1:
        for dl in blk[1:i_vre]:
            mb = re.match(r"^B\s*(.*)$", dl)
            if mb:
                book = mb.group(1).strip()
            mp2 = re.match(r"^P\s*(.*)$", dl)
            if mp2:
                page_ref = mp2.group(1).strip()
    deed_ref = f"B{book} P{page_ref}" if (book or page_ref) else None

    re_sec = blk[i_vre + 1:i_vpp] if (i_vre >= 0 and i_vpp > i_vre) else []
    i_bldg = re_sec.index("Buildings") if "Buildings" in re_sec else len(re_sec)
    addr_lines = re_sec[:i_bldg]
    val_lines = re_sec[i_bldg:]

    owner_lines, mail_lines = [], []
    if len(addr_lines) >= 2:
        state_zip_re = re.compile(r"^[A-Z]{2}\s+\d{5}(-\d{4})?$")
        # Also handle split state / zip lines like ['RI', '02895']
        joined_tail = False
        if len(addr_lines) >= 3 and re.match(r"^[A-Z]{2}$", addr_lines[-2]) and re.match(r"^\d{5}(-\d{4})?$", addr_lines[-1]):
            addr_lines = addr_lines[:-2] + [f"{addr_lines[-2]} {addr_lines[-1]}"]
            joined_tail = True
        if state_zip_re.match(addr_lines[-1]):
            if len(addr_lines) >= 4:
                street_idx = len(addr_lines) - 3
                if street_idx >= 2 and re.match(r"^(ATTN|C/O|%|PO\s+BOX|P\.O\.|\d+)", addr_lines[street_idx - 1], re.I):
                    street_idx -= 1
                owner_lines = addr_lines[:street_idx]
                mail_lines = addr_lines[street_idx:]
            else:
                owner_lines = addr_lines[:1]
                mail_lines = addr_lines[1:]
        else:
            owner_lines = addr_lines
    else:
        owner_lines = addr_lines

    owner = " / ".join(owner_lines) if owner_lines else None
    mailing_addr = ", ".join(mail_lines) if mail_lines else None

    def parse_kv(lines: list[str], labels: set[str]) -> dict[str, str]:
        out = {}
        i = 0
        while i < len(lines):
            if lines[i] in labels:
                k = lines[i]
                if i + 1 < len(lines) and lines[i + 1] not in labels:
                    out[k] = lines[i + 1]
                    i += 2
                else:
                    out[k] = ""
                    i += 1
            else:
                i += 1
        return out

    re_kv = parse_kv(val_lines, {"Buildings", "Land", "Exempt", "Total", "Net"})
    bldg_val = _money_int(re_kv.get("Buildings", ""))
    land_val = _money_int(re_kv.get("Land", ""))
    exempt_val = _money_int(re_kv.get("Exempt", ""))
    total_val = _money_int(re_kv.get("Total", ""))
    net_val = _money_int(re_kv.get("Net", ""))

    # Extract special notes like "(Tree Growth)", "(Open Space)", "(Farmland)" (exclude accounting negatives like "($12,460)")
    notes = [l for l in val_lines if l.startswith("(") and l.endswith(")") and not re.match(r"^\(\$?[\d,\.]+\)$", l)]

    pp_sec = blk[i_vpp + 1:i_nt] if (i_vpp >= 0 and i_nt > i_vpp) else []
    pp_kv = parse_kv(pp_sec, {"M&E", "Other", "F&F", "Total"})
    pers_val = _money_int(pp_kv.get("Total", ""))

    situs_addr = None
    if i_nt >= 0 and i_pl > i_nt:
        nt_sec = blk[i_nt + 1:i_pl]
        rem = []
        i = 0
        skip_labels = {"Personal", "Real", "Total"}
        while i < len(nt_sec):
            if nt_sec[i] in skip_labels:
                i += 2
            else:
                rem.append(nt_sec[i])
                i += 1
        if rem:
            situs_addr = " ".join(rem).strip() or None

    real_tax = pers_tax = total_tax = 0.0
    taxacres = None
    if i_tx >= 0:
        end_tx = i_bt if i_bt > i_tx else len(blk)
        tx_sec = blk[i_tx + 1:end_tx]
        tx_kv = parse_kv(tx_sec, {"Personal", "Real", "Total"})
        pers_tax = _money_flt(tx_kv.get("Personal", ""))
        real_tax = _money_flt(tx_kv.get("Real", ""))
        total_tax = _money_flt(tx_kv.get("Total", ""))
        for l in reversed(tx_sec):
            if re.match(r"^\d+(\.\d+)?$", l):
                taxacres = float(l)
                break

    bete_val = 0
    solar_val = 0.0
    if i_bt >= 0:
        bt_kv = parse_kv(blk[i_bt:], {"Bete", "Solor", "Solar"})
        bete_val = _money_int(bt_kv.get("Bete", ""))
        solar_val = _money_flt(bt_kv.get("Solor", bt_kv.get("Solar", "")))

    is_pp = (mp == "20") or (land_val == 0 and bldg_val == 0 and pers_val > 0)
    is_util = (
        owner is not None
        and "CENTRAL MAINE POWER" in owner.upper()
        and (taxacres is None or taxacres == 0.0)
        and building_val_zero(bldg_val)
    )

    return {
        "account": account,
        "page": page,
        "map_lot_raw": ml_raw,
        "map": mp,
        "lot": lot,
        "canonical_key": canon,
        "is_personal_only": is_pp,
        "is_utility": is_util,
        "owner": owner,
        "mailing_addr": mailing_addr,
        "situs_addr": situs_addr,
        "deed_ref": deed_ref,
        "land_value": land_val,
        "building_value": bldg_val,
        "exempt_value": exempt_val,
        "total_value": total_val,
        "net_value": net_val,
        "pers_value": pers_val,
        "real_tax": real_tax,
        "pers_tax": pers_tax,
        "tax_amount": total_tax,
        "taxacres": taxacres,
        "bete_value": bete_val,
        "solar_exempt": solar_val,
        "exemptions": notes if notes else None,
    }


if __name__ == "__main__":
    parse_valuation_book()
