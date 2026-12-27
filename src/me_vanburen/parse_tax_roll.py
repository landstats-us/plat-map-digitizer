"""Parse Van Buren 2023-24 TRIO Real Estate Tax Commitment Book PDF into tax_roll.json."""
from __future__ import annotations
import json
import os
import re
import pymupdf
import config as C

MAP_LOT_RE = re.compile(r"^(\d{1,2}[A-Z]?)-([0-9A-Z]+(?:[\-\./][0-9A-Z]+)*)$")
DEED_RE = re.compile(r"^B\d+P\d+", re.I)
DATE_RE = re.compile(r"\b(\d{2}/\d{2}/\d{4})\b")
CITY_ST_ZIP_RE = re.compile(r"^(.+?)\s+([A-Z]{2})\s+(\d{5}(?:-\d{4})?|[A-Z]\d[A-Z]\s*\d[A-Z]\d)$")
EXEMPT_RE = re.compile(r"^(\d{2})\s+(.+)$")
MONEY_RE = re.compile(r"^-?[\d,]+\.\d{2}$")
INT_RE = re.compile(r"^-?[\d,]+$")


def _to_int(s: str) -> int | None:
    s = s.strip().replace(",", "")
    if re.match(r"^-?\d+$", s):
        return int(s)
    return None


def _to_float(s: str) -> float | None:
    s = s.strip().replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def _group_rows(words: list, tol: float = 3.0) -> list[list]:
    """Group PyMuPDF words into horizontal rows sorted top-to-bottom, left-to-right."""
    words = sorted(words, key=lambda w: (w[1], w[0]))
    rows: list[list] = []
    for w in words:
        if rows and abs(w[1] - rows[-1][0][1]) <= tol:
            rows[-1].append(w)
        else:
            rows.append([w])
    for r in rows:
        r.sort(key=lambda w: w[0])
    return rows


def _row_text(row: list) -> str:
    return " ".join(w[4] for w in row).strip()


def _parse_block(block_rows: list[list]) -> dict | None:
    if not block_rows:
        return None
    r0 = block_rows[0]
    # Header row: account (x < 78), owner1 (78 <= x < 215), land (215..285), building (285..360),
    # exempt (360..435), total (435..510), tax (x >= 510)
    acct_ws = [w[4] for w in r0 if w[0] < 78]
    owner1_ws = [w[4] for w in r0 if 78 <= w[0] < 220]
    land_ws = [w[4] for w in r0 if 220 <= w[0] < 290]
    bldg_ws = [w[4] for w in r0 if 290 <= w[0] < 365]
    ex_ws = [w[4] for w in r0 if 365 <= w[0] < 440]
    tot_ws = [w[4] for w in r0 if 440 <= w[0] < 512]
    tax_ws = [w[4] for w in r0 if w[0] >= 512]

    tax_account = _to_int("".join(acct_ws))
    if tax_account is None:
        return None
    owner1 = " ".join(owner1_ws).strip()
    land_val = _to_int("".join(land_ws))
    bldg_val = _to_int("".join(bldg_ws))
    exempt_val = _to_int("".join(ex_ws))
    total_val = _to_int("".join(tot_ws))
    tax_amt = _to_float("".join(tax_ws))

    taxacres = None
    exemptions = []
    left_lines = []  # col x < 200 (after owner1)

    for r in block_rows[1:]:
        left = " ".join(w[4] for w in r if w[0] < 204).strip()
        mid = " ".join(w[4] for w in r if 204 <= w[0] < 345).strip()
        ex_col = " ".join(w[4] for w in r if 345 <= w[0] < 495).strip()
        if left:
            left_lines.append(left)
        if mid:
            mo = re.search(r"Acres\s+([\d,]+\.\d+)", mid)
            if mo:
                taxacres = _to_float(mo.group(1))
        if ex_col:
            # Avoid installment tags like "(1)"
            if not re.match(r"^\(\d\)$", ex_col):
                exemptions.append(ex_col)

    # Identify map_lot_raw, deed_ref, sale_date, situs_addr, owner_list, mailing_addr
    map_lot_idx = None
    for i in range(len(left_lines) - 1, -1, -1):
        first_tok = left_lines[i].split()[0]
        if MAP_LOT_RE.match(first_tok):
            map_lot_idx = i
            break

    map_lot_raw = None
    deed_ref = None
    book = page = sale_date = situs_addr = None
    addr_lines: list[str] = []

    if map_lot_idx is not None:
        map_lot_raw = left_lines[map_lot_idx].strip()
        deed_lines = left_lines[map_lot_idx + 1:]
        if deed_lines:
            deed_ref = " ".join(deed_lines).strip()
            bm = re.search(r"B(\d+)P(\d+)", deed_ref, re.I)
            if bm:
                book, page = bm.group(1), bm.group(2)
            dm = DATE_RE.search(deed_ref)
            if dm:
                sale_date = dm.group(1)
        pre = left_lines[:map_lot_idx]
        if pre:
            situs_addr = pre[-1].strip()
            addr_lines = pre[:-1]
    else:
        addr_lines = left_lines

    # Split addr_lines into owner continuation lines + mailing street + city/state/zip
    owner_parts = [owner1] if owner1 else []
    owner_street = owner_city = owner_state = owner_zip = None
    mailing_lines: list[str] = []
    # Find city/state/zip line (typically last line in addr_lines, or second-to-last if country)
    csz_idx = None
    for i in range(len(addr_lines) - 1, -1, -1):
        m = CITY_ST_ZIP_RE.match(addr_lines[i].strip())
        if m:
            csz_idx = i
            owner_city, owner_state, owner_zip = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
            break
    if csz_idx is not None:
        before_csz = addr_lines[:csz_idx]
        # Mailing street line starts with a digit or PO BOX / HC / RR / c/o / ATTN / BOX
        street_start = len(before_csz)
        for i in range(len(before_csz)):
            ln = before_csz[i].strip()
            if re.match(r"^(\d+\s|P\.?\s*O\.?\s*BOX|BOX\s|HC\s|RR\s|RT\s|ROUTE\s|C/O\s|ATTN\b|%)", ln, re.I):
                street_start = i
                break
        if street_start == len(before_csz) and before_csz:
            # Handle wrapped street line or company name ending in street
            street_start = len(before_csz) - 1 if len(before_csz) > 1 else 0
        owner_parts.extend(before_csz[:street_start])
        mailing_lines = before_csz[street_start:] + addr_lines[csz_idx:]
        if before_csz[street_start:]:
            owner_street = ", ".join(before_csz[street_start:])
    else:
        mailing_lines = addr_lines

    owner_list = "; ".join(p.strip() for p in owner_parts if p.strip())
    mailing_addr = ", ".join(p.strip() for p in mailing_lines if p.strip()) or None

    map_norm = lot_norm = parcelid = None
    if map_lot_raw:
        tok = map_lot_raw.split()[0]
        mm = MAP_LOT_RE.match(tok)
        if mm:
            map_norm = C.norm_map(mm.group(1))
            lot_norm = C.norm_lot(mm.group(2))
            parcelid = f"{map_norm}-{lot_norm}"

    return {
        "tax_account": tax_account,
        "owner": owner1 or None,
        "owner_list": owner_list or None,
        "owner_street": owner_street,
        "owner_city": owner_city,
        "owner_state": owner_state,
        "owner_zip": owner_zip,
        "mailing_addr": mailing_addr,
        "situs_addr": situs_addr,
        "map_lot_raw": map_lot_raw,
        "map": map_norm,
        "lot": lot_norm,
        "parcelid": parcelid,
        "taxacres": taxacres,
        "land_value": land_val,
        "building_value": bldg_val,
        "exempt_value": exempt_val,
        "total_value": total_val,
        "tax_amount": tax_amt,
        "exemptions": exemptions,
        "deed_ref": deed_ref,
        "book": book,
        "page": page,
        "sale_date": sale_date,
    }


def parse_commitment_pdf(pdf_path: str = C.COMMITMENT_PDF) -> tuple[list[dict], dict]:
    doc = pymupdf.open(pdf_path)
    records: list[dict] = []
    final_totals: dict = {}

    for pno in range(len(doc)):
        words = doc[pno].get_text("words")
        rows = _group_rows(words, tol=3.0)
        blocks: list[list[list]] = []
        cur: list[list] = []
        in_body = False
        for r in rows:
            txt = _row_text(r)
            if not in_body:
                if "Account" in txt and "Assessment" in txt and "Building" in txt:
                    in_body = True
                continue
            if txt.startswith("Page Totals:") or txt.startswith("Subtotals:") or txt.startswith("Final Totals:"):
                if txt.startswith("Final Totals:"):
                    nums = [w[4] for w in r[2:]]
                    if len(nums) >= 5:
                        final_totals = {
                            "land_value": _to_int(nums[0]),
                            "building_value": _to_int(nums[1]),
                            "exempt_value": _to_int(nums[2]),
                            "total_value": _to_int(nums[3]),
                            "tax_amount": _to_float(nums[4]),
                        }
                if cur:
                    blocks.append(cur)
                    cur = []
                break
            if re.match(r"^Land\s+Building\s+Exempt", txt):
                if cur:
                    blocks.append(cur)
                    cur = []
                break
            # New account row has integer account at x < 78 AND money/int tax at x >= 512
            acct_tok = [w[4] for w in r if w[0] < 78]
            tax_tok = [w[4] for w in r if w[0] >= 512]
            is_new = (
                len(acct_tok) == 1
                and acct_tok[0].isdigit()
                and len(tax_tok) == 1
                and bool(MONEY_RE.match(tax_tok[0]))
            )
            if is_new:
                if cur:
                    blocks.append(cur)
                cur = [r]
            elif cur:
                cur.append(r)
        if cur:
            blocks.append(cur)
        for b in blocks:
            rec = _parse_block(b)
            if rec:
                rec["pdf_page"] = pno + 1
                records.append(rec)

    return records, final_totals


def main():
    C.ensure_dirs()
    records, final_totals = parse_commitment_pdf()
    sums = {
        "count": len(records),
        "land_value": sum(r["land_value"] or 0 for r in records),
        "building_value": sum(r["building_value"] or 0 for r in records),
        "exempt_value": sum(r["exempt_value"] or 0 for r in records),
        "total_value": sum(r["total_value"] or 0 for r in records),
        "tax_amount": round(sum(r["tax_amount"] or 0.0 for r in records), 2),
        "with_map_lot": sum(1 for r in records if r["parcelid"]),
        "with_acres": sum(1 for r in records if r["taxacres"] is not None),
        "total_acres": round(sum(r["taxacres"] or 0.0 for r in records), 2),
    }
    print("Parsed sums: ", sums)
    print("Final totals:", final_totals)
    for k in ("land_value", "building_value", "exempt_value", "total_value", "tax_amount"):
        if final_totals.get(k) is not None:
            diff = round((sums[k] - final_totals[k]), 2)
            print(f"  diff {k}: {diff}")

    by_map: dict[str, int] = {}
    for r in records:
        m = r["map"] or "NONE"
        by_map[m] = by_map.get(m, 0) + 1
    print("Records by map:", {k: by_map[k] for k in sorted(by_map)})

    unparsed = [r for r in records if not r["parcelid"]]
    if unparsed:
        print(f"Records missing map-lot ({len(unparsed)}):")
        for r in unparsed[:15]:
            print(" ", r["tax_account"], r["owner"], r["map_lot_raw"], r["situs_addr"], r["taxacres"])

    out = {
        "source_url": C.COMMITMENT_URL,
        "tax_year": C.TAX_YEAR,
        "mill_rate": 20.5,
        "sums": sums,
        "final_totals": final_totals,
        "records": records,
    }
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {C.TAX_ROLL_JSON}")


if __name__ == "__main__":
    main()
