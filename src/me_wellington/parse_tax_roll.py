"""Parse Wellington, ME 2026 Valuation Book PDF (Hamlin Associates 'Maine Tax Book',
59 pages, dated 07-27-2026) and 2026 Tree Growth Analysis PDF (5 pages), reconciling
against Page 58 Grand Totals.

Outputs:
  * data/wellington/work/tax_roll_2026.json
  * data/wellington/work/tree_growth_2026.json
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter

import pymupdf

import config as C


def normalize_map_lot(raw: str) -> tuple[str, str, str]:
    """'01-01-02-00' -> ('1', '1-2', '1-1-2'), '01-01-01-99' -> ('1', '1-1-99', '1-1-1-99')."""
    raw = raw.strip().upper()
    parts = [p for p in raw.split("-") if p != ""]
    if len(parts) < 2:
        return "", "", raw
    while len(parts) < 4:
        parts.append("0")
    parts = parts[:4]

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
    return int(round(_money_flt(s)))


def _money_flt(s: str) -> float:
    s = s.replace("$", "").replace(",", "").strip()
    if not s:
        return 0.0
    neg = s.startswith("(") and s.endswith(")")
    if neg:
        s = s[1:-1].strip()
    v = round(float(s), 2) if s else 0.0
    return -v if neg else v


def _parse_kv(lines: list[str], labels: set[str]) -> dict[str, str]:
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


def parse_record(blk: list[str], page: int, account: int) -> dict:
    ml_raw = blk[0]
    mp, lot, canon = normalize_map_lot(ml_raw)

    def idx_of(label: str) -> int:
        ll = label.lower()
        for i, v in enumerate(blk):
            if v.lower() == ll:
                return i
        return -1

    i_vre = idx_of("Value of Real Estate")
    i_vo = idx_of("Value of")
    i_vpp = idx_of("Personal Property")
    if i_vo >= 0 and i_vpp == i_vo + 1:
        pp_start = i_vo
        pp_body = i_vpp + 1
    else:
        pp_start = idx_of("Value of Pers. Prop.")
        pp_body = pp_start + 1
    i_nt = idx_of("Net Taxable")
    i_pl = idx_of("(PHYSICAL LOCATION)")
    i_tx = idx_of("Taxes")

    book = page_ref = ""
    if i_vre > 1:
        for dl in blk[1:i_vre]:
            mb = re.match(r"^B\s*(.*)$", dl)
            if mb:
                book = mb.group(1).strip()
            mp2 = re.match(r"^P\.?\s*(.*)$", dl)
            if mp2:
                page_ref = mp2.group(1).strip()
    deed_ref = f"B{book} P{page_ref}" if (book or page_ref) else None

    re_sec = blk[i_vre + 1 : pp_start] if (i_vre >= 0 and pp_start > i_vre) else []
    i_bldg = re_sec.index("Buildings") if "Buildings" in re_sec else len(re_sec)
    addr_lines = re_sec[:i_bldg]
    val_lines = re_sec[i_bldg:]

    owner_lines: list[str] = []
    mail_lines: list[str] = []
    if len(addr_lines) >= 2:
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
                if street_idx >= 2 and re.match(
                    r"^(ATTN|C/O|%|PO\s+BOX|P\.O\.|HCR|\d+)", addr_lines[street_idx - 1], re.I
                ):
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

    re_kv = _parse_kv(val_lines, {"Buildings", "Land", "Exempt", "Total", "Net"})
    bldg_val = _money_flt(re_kv.get("Buildings", ""))
    land_val = _money_flt(re_kv.get("Land", ""))
    exempt_val = _money_flt(re_kv.get("Exempt", ""))
    total_val = _money_flt(re_kv.get("Total", ""))
    net_val = _money_flt(re_kv.get("Net", ""))

    exemptions = [l.strip("()") for l in val_lines if l.startswith("(") and l.endswith(")")]

    pp_sec = blk[pp_body:i_nt] if (pp_start >= 0 and i_nt > pp_body) else []
    pp_kv = _parse_kv(pp_sec, {"M&E", "Other", "F&F", "Total"})
    pers_val = _money_flt(pp_kv.get("Total", ""))

    situs_addr = None
    if i_nt >= 0 and i_pl > i_nt:
        nt_sec = blk[i_nt + 1 : i_pl]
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
    if i_tx >= 0:
        tx_sec = blk[i_tx + 1 :]
        tx_kv = _parse_kv(tx_sec, {"Personal", "Real", "Total"})
        pers_tax = _money_flt(tx_kv.get("Personal", ""))
        real_tax = _money_flt(tx_kv.get("Real", ""))
        total_tax = _money_flt(tx_kv.get("Total", ""))

    is_pers_only = land_val == 0 and bldg_val == 0 and pers_val > 0
    # Check 99 sub-lot (leased building / mobile home on another parcel)
    raw_parts = ml_raw.split("-")
    is_leased_sub = len(raw_parts) == 4 and raw_parts[3] in ("99", "98", "97", "96")
    # Utility / blank map
    is_utility = mp in ("0", "99", "") or (
        owner is not None and re.search(r"CENTRAL MAINE POWER|VERSANT|SPECTRUM|CONSOLIDATED COMM|TDS|T-MOBILE|VERIZON|AT&T|DISH|DIRECTV", owner, re.I) is not None and raw_parts[1] == "00"
    )
    parent_key = None
    if is_leased_sub:
        _, _, parent_key = normalize_map_lot(f"{raw_parts[0]}-{raw_parts[1]}-{raw_parts[2]}-00")

    return {
        "account": account,
        "page": page,
        "map_lot_raw": ml_raw,
        "map": mp,
        "lot": lot,
        "canonical_key": canon,
        "parent_key": parent_key,
        "is_leased_sub": is_leased_sub,
        "is_personal_only": is_pers_only,
        "is_utility_or_blank": is_utility,
        "owner": owner,
        "mailing_addr": mailing_addr,
        "situs_addr": situs_addr,
        "deed_ref": deed_ref,
        "book": book or None,
        "page_ref": page_ref or None,
        "land_value": round(land_val, 2),
        "building_value": round(bldg_val, 2),
        "exempt_value": round(exempt_val, 2),
        "total_value": round(total_val, 2),
        "net_value": round(net_val, 2),
        "pers_value": round(pers_val, 2),
        "real_tax": real_tax,
        "pers_tax": pers_tax,
        "tax_amount": total_tax,
        "exemptions": exemptions if exemptions else None,
    }


def parse_tree_growth(pdf_path: str = C.TREE_GROWTH_PDF) -> dict:
    doc = pymupdf.open(pdf_path)
    key_re = re.compile(r"^\d{1,2}-[0-9A-Z]+-[0-9A-Z]+-[0-9A-Z]*$")
    entries = []
    for pno in range(len(doc)):
        pg = doc[pno]
        words = pg.get_text("words")
        rows: dict[int, list] = {}
        for w in words:
            yk = int(round(w[1] / 3.0))
            rows.setdefault(yk, []).append(w)
        sorted_ys = sorted(rows.keys())
        cur = None
        for yk in sorted_ys:
            rw = sorted(rows[yk], key=lambda w: w[0])
            line_txt = " ".join(w[4] for w in rw).strip()
            if (
                line_txt.startswith("Tree Growth Analysis")
                or line_txt.startswith("For the Town")
                or line_txt.startswith("Page ")
                or line_txt.startswith("Name ")
                or "Maine Tax Book" in line_txt
            ):
                continue
            key_tok = next((w[4].strip() for w in rw if 170 <= w[0] <= 240 and key_re.match(w[4].strip())), None)
            if key_tok is not None:
                if cur is not None:
                    entries.append(cur)
                mp, lot, canon = normalize_map_lot(key_tok)
                sw = hw = mx = 0.0
                for w in rw:
                    txt = w[4].replace(",", "")
                    if w[0] >= 265 and re.match(r"^\d+\.\d{2}$", txt):
                        x = w[0]
                        if x < 335:
                            sw = float(txt)
                        elif x < 390:
                            mx = float(txt)
                        else:
                            hw = float(txt)
                cur = {
                    "map_lot_raw": key_tok,
                    "map": mp,
                    "lot": lot,
                    "canonical_key": canon,
                    "softwood_acres": sw,
                    "hardwood_acres": hw,
                    "mixedwood_acres": mx,
                    "tg_total_acres": round(sw + hw + mx, 2),
                }
            elif cur is not None:
                for w in rw:
                    txt = w[4].replace(",", "")
                    if w[0] >= 265 and re.match(r"^\d+\.\d{2}$", txt):
                        x = w[0]
                        if x < 335 and cur["softwood_acres"] == 0.0:
                            cur["softwood_acres"] = float(txt)
                        elif 335 <= x < 390 and cur["mixedwood_acres"] == 0.0:
                            cur["mixedwood_acres"] = float(txt)
                        elif x >= 390 and cur["hardwood_acres"] == 0.0:
                            cur["hardwood_acres"] = float(txt)
                        cur["tg_total_acres"] = round(
                            cur["softwood_acres"] + cur["hardwood_acres"] + cur["mixedwood_acres"], 2
                        )
        if cur is not None:
            entries.append(cur)
            cur = None

    # Note: verify column x positions by printing totals
    sw_tot = round(sum(e["softwood_acres"] for e in entries), 2)
    hw_tot = round(sum(e["hardwood_acres"] for e in entries), 2)
    mx_tot = round(sum(e["mixedwood_acres"] for e in entries), 2)
    print(f"Tree Growth: {len(entries)} entries | SW={sw_tot:,.2f}  HW={hw_tot:,.2f}  MX={mx_tot:,.2f}  TOT={sw_tot+hw_tot+mx_tot:,.2f}")
    out = {
        "source_pdf": os.path.basename(pdf_path),
        "source_url": C.TREE_GROWTH_URL,
        "n_entries": len(entries),
        "totals": {"softwood": sw_tot, "hardwood": hw_tot, "mixedwood": mx_tot, "total": round(sw_tot + hw_tot + mx_tot, 2)},
        "entries": entries,
    }
    with open(C.TREE_GROWTH_JSON, "w") as f:
        json.dump(out, f, indent=2)
    return out


def parse_valuation_book(pdf_path: str = C.COMMITMENT_PDF) -> dict:
    doc = pymupdf.open(pdf_path)
    full_pages = [doc[i].get_text("text") for i in range(len(doc))]

    summary_start = len(doc)
    for pno, txt in enumerate(full_pages):
        if "Valuation Summary for the Town" in txt or "Grand Totals" in txt:
            summary_start = pno
            break

    key_re = re.compile(r"^\d{1,2}-[0-9A-Z]+-[0-9A-Z]+-[0-9A-Z]*$")
    records = []
    for pno in range(summary_start):
        clean = []
        for l in full_pages[pno].splitlines():
            ls = l.strip()
            if not ls:
                continue
            if (
                ls.startswith("Valuation Book")
                or ls.startswith("For the Town of")
                or ls.startswith("Page ")
                or "Maine Tax Book" in ls
            ):
                continue
            clean.append(ls)
        idxs = [i for i, l in enumerate(clean) if key_re.match(l)]
        for k, start in enumerate(idxs):
            end = idxs[k + 1] if k + 1 < len(idxs) else len(clean)
            records.append(parse_record(clean[start:end], pno + 1, len(records) + 1))

    # Parse Grand Totals page (first page containing 'Grand Totals')
    p_tot = next(t for t in full_pages if "Grand Totals" in t)

    def grab(pattern: str) -> float:
        m = re.search(pattern, p_tot)
        if not m:
            raise RuntimeError(f"Missing summary pattern: {pattern}")
        return round(float(m.group(1).replace(",", "")), 2)

    expected = {
        "land_value": grab(r"Total Land Value\s+\$([\d,]+\.\d{2})"),
        "building_value": grab(r"Total Building Value\s+\$([\d,]+\.\d{2})"),
        "total_value": grab(r"Total Value\s+\$([\d,]+\.\d{2})"),
        "exempt_value": grab(r"Total Exempt Amount\s+\$([\d,]+\.\d{2})"),
        "net_value": grab(r"Total Net Value\s+\$([\d,]+\.\d{2})"),
        "total_tax": grab(r"Total Tax\s+\$([\d,]+\.\d{2})"),
        "pers_value": grab(r"Total Personal Property Value\s+\$([\d,]+\.\d{2})"),
        "pers_tax": grab(r"Total Personal Property Tax\s+\$([\d,]+\.\d{2})"),
        "grand_total_tax": grab(r"Grand Total All Taxes\s+\$([\d,]+\.\d{2})"),
    }

    got = {
        "land_value": round(sum(r["land_value"] for r in records), 2),
        "building_value": round(sum(r["building_value"] for r in records), 2),
        "total_value": round(sum(r["total_value"] for r in records), 2),
        "exempt_value": round(sum(r["exempt_value"] for r in records), 2),
        "net_value": round(sum(r["net_value"] for r in records), 2),
        "real_tax": round(sum(r["real_tax"] for r in records), 2),
        "pers_value": round(sum(r["pers_value"] for r in records), 2),
        "pers_tax": round(sum(r["pers_tax"] for r in records), 2),
        "grand_total_tax": round(sum(r["tax_amount"] for r in records), 2),
    }

    # Merge Tree Growth data by canonical_key
    tg = parse_tree_growth()
    tg_by_key = {e["canonical_key"]: e for e in tg["entries"]}
    tg_matched = 0
    for r in records:
        te = tg_by_key.get(r["canonical_key"])
        if te:
            r["softwood_acres"] = te["softwood_acres"]
            r["hardwood_acres"] = te["hardwood_acres"]
            r["mixedwood_acres"] = te["mixedwood_acres"]
            r["tg_total_acres"] = te["tg_total_acres"]
            tg_matched += 1
        else:
            r["softwood_acres"] = None
            r["hardwood_acres"] = None
            r["mixedwood_acres"] = None
            r["tg_total_acres"] = None

    by_map = Counter(r["map"] for r in records)
    dups = {k: v for k, v in Counter(r["canonical_key"] for r in records).items() if v > 1}
    print(f"Parsed {len(records)} accounts from pp 1..{summary_start} ({len(set(r['canonical_key'] for r in records))} distinct keys, {len(dups)} dup keys, {tg_matched}/{len(tg['entries'])} TG matched)")
    print("Reconciliation vs Grand Totals:")
    for fld in ["land_value", "building_value", "total_value", "exempt_value", "net_value", "pers_value", "pers_tax", "grand_total_tax"]:
        diff = round(got[fld] - expected[fld], 2)
        print(f"  {fld:16s}: parsed={got[fld]:>14,.2f}  expected={expected[fld]:>14,.2f}  diff={diff:+.2f}")
    print("  By map:", dict(sorted(by_map.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 999)))
    if dups:
        print("  Dup keys:", dups)
    print("  Utility/blank:", [(r["map_lot_raw"], r["owner"], r["total_value"], r["pers_value"]) for r in records if r["is_utility_or_blank"] or r["is_personal_only"]])
    print("  Leased subs (-99/-98):", len([r for r in records if r["is_leased_sub"]]))
    unmatched_tg = set(tg_by_key) - {r["canonical_key"] for r in records}
    if unmatched_tg:
        print("  Unmatched TG keys:", sorted(unmatched_tg))

    out = {
        "source_pdf": os.path.basename(pdf_path),
        "source_url": C.COMMITMENT_URL,
        "tax_year": C.TAX_YEAR,
        "n_accounts": len(records),
        "n_distinct_keys": len(set(r["canonical_key"] for r in records)),
        "expected_totals": expected,
        "parsed_totals": got,
        "records": records,
    }
    C.ensure_dirs()
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    C.ensure_dirs()
    parse_valuation_book()
