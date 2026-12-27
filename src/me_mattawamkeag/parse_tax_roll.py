"""Parse Mattawamkeag, ME 2026 Valuation Book PDF (Hamlin Associates 'Maine Tax Book',
79 pages, dated 08-04-2026) and reconcile penny-for-penny against Page 79 Grand Totals.

Outputs:
  * data/mattawamkeag/work/tax_roll_2026.json
"""
from __future__ import annotations
import json
import os
import re
from collections import Counter
import pymupdf
import config as C


def normalize_map_lot(raw: str) -> tuple[str, str, str]:
    """'04-16-00-00' -> ('4', '16', '4-16'), '19-03-21-22' -> ('19', '3-21-22', '19-3-21-22')."""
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
    v = int(round(float(s))) if s else 0
    return -v if neg else v


def _money_flt(s: str) -> float:
    s = s.replace("$", "").replace(",", "").strip()
    if not s:
        return 0.0
    neg = s.startswith("(") and s.endswith(")")
    if neg:
        s = s[1:-1].strip()
    v = round(float(s), 2) if s else 0.0
    return -v if neg else v


def parse_valuation_book(pdf_path: str = C.COMMITMENT_PDF) -> dict:
    doc = pymupdf.open(pdf_path)
    full_pages = [doc[i].get_text("text") for i in range(len(doc))]

    records = []
    # Find last account page (before Valuation Summary)
    summary_start = len(doc)
    for pno, txt in enumerate(full_pages):
        if "Valuation Summary for the Town" in txt or "Grand Totals" in txt:
            summary_start = pno
            break

    key_re = re.compile(r"^\d{2}-[0-9A-Z]+-[0-9A-Z]+-[0-9A-Z]+$")
    for pno in range(summary_start):
        lines = [l.rstrip() for l in full_pages[pno].splitlines()]
        clean = []
        for l in lines:
            ls = l.strip()
            if not ls:
                continue
            if (
                ls.startswith("Valuation Book")
                or ls.startswith("For the Town of Mattawamkeag")
                or ls.startswith("Page ")
                or ls == "Maine Tax Book"
            ):
                continue
            clean.append(ls)

        idxs = [i for i, l in enumerate(clean) if key_re.match(l)]
        for k, start in enumerate(idxs):
            end = idxs[k + 1] if k + 1 < len(idxs) else len(clean)
            blk = clean[start:end]
            records.append(_parse_record(blk, pno + 1, len(records) + 1))

    # Parse Grand Totals page (last page)
    p_tot = full_pages[-1]

    def grab(pattern, cast=float):
        m = re.search(pattern, p_tot)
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

    print(f"Parsed {len(records)} accounts from pp 1..{summary_start} ({len(distinct_keys)} distinct map-lots, {len(dups)} duplicated map-lots)")
    print("Reconciliation vs Grand Totals:")
    for fld in ["land_value", "building_value", "total_value", "exempt_value", "net_value", "pers_value"]:
        diff = got[fld] - expected[fld]
        print(f"  {fld:16s}: parsed={got[fld]:>14,}  expected={expected[fld]:>14,}  diff={diff:+d}")
    for fld in ["pers_tax", "grand_total_tax"]:
        diff = round(got[fld] - expected[fld], 2)
        print(f"  {fld:16s}: parsed={got[fld]:>14,.2f}  expected={expected[fld]:>14,.2f}  diff={diff:+.2f}")
    print("  By map:", dict(sorted(by_map.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 999)))
    if dups:
        print(f"  Duplicated keys ({len(dups)}): {list(sorted(dups.items()))[:25]}")

    out = {
        "source_pdf": os.path.basename(pdf_path),
        "source_url": C.COMMITMENT_URL,
        "tax_year": C.TAX_YEAR,
        "n_accounts": len(records),
        "n_distinct_keys": len(distinct_keys),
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
        for i, v in enumerate(blk):
            if v.lower() == label.lower():
                return i
        return -1

    i_vre = idx_of("Value of Real Estate")
    i_vpp = idx_of("Value of Pers. Prop.")
    i_nt = idx_of("Net Taxable")
    i_pl = idx_of("(PHYSICAL LOCATION)")
    i_tx = idx_of("Taxes")
    i_bt = idx_of("BETE")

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

    owner_lines = []
    mail_lines = []
    if len(addr_lines) >= 2:
        # Handle either "ME 04459" on one line OR split "RI" / "02816" on two lines
        st_zip_re = re.compile(r"^[A-Z]{2}\s+\d{5}(-\d{4})?$")
        zip_re = re.compile(r"^\d{5}(-\d{4})?$")
        st_re = re.compile(r"^[A-Z]{2}$")
        end_idx = None
        if st_zip_re.match(addr_lines[-1]):
            end_idx = len(addr_lines) - 1
        elif len(addr_lines) >= 3 and zip_re.match(addr_lines[-1]) and st_re.match(addr_lines[-2]):
            end_idx = len(addr_lines) - 2
        if end_idx is not None:
            if end_idx >= 3:
                street_idx = end_idx - 2
                if street_idx >= 2 and re.match(r"^(ATTN|C/O|%|PO\s+BOX|P\.O\.|\d+)", addr_lines[street_idx - 1], re.I):
                    street_idx -= 1
                owner_lines = addr_lines[:street_idx]
                mail_lines = addr_lines[street_idx:]
            elif end_idx >= 2:
                owner_lines = addr_lines[:1]
                mail_lines = addr_lines[1:]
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

    # Note Tree Growth / Open Space / etc. tags
    exemptions = []
    for l in val_lines:
        if l.startswith("(") and l.endswith(")"):
            exemptions.append(l.strip("()"))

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
    if i_bt >= 0:
        bt_kv = parse_kv(blk[i_bt:], {"BETE", "Bete", "Solar", "Solor"})
        bete_val = _money_int(bt_kv.get("BETE", bt_kv.get("Bete", "")))

    is_pers_only = (land_val == 0 and bldg_val == 0 and pers_val > 0)
    is_util_or_exempt_blank = (mp in ("0", "99", ""))

    return {
        "account": account,
        "page": page,
        "map_lot_raw": ml_raw,
        "map": mp,
        "lot": lot,
        "canonical_key": canon,
        "is_personal_only": is_pers_only,
        "is_blank_map": is_util_or_exempt_blank,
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
        "exemptions": exemptions if exemptions else None,
        "bete_value": bete_val,
    }


if __name__ == "__main__":
    parse_valuation_book()
