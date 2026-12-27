"""Parse Cornish, ME 2026 Real Estate Tax Commitment Book PDF into structured JSON.

Source: https://www.cornishme.com/wp-content/uploads/2026/07/2026-Real-Estate-Commitment-Book.pdf
Note: ActiveReports header erroneously prints "2026 PERSONAL PROPERTY" on every page,
but the document title is "Real Estate Tax Commitment Book - 10.250" (rate $10.25/$1,000,
committed 08/01/2026, generated 07/16/2026) and contains Land, Building, Acres, and
Map-Lot real estate accounts reconciling exactly to:
  Land:       $85,454,700
  Building:   $209,528,300
  Exemptions: $21,915,000
  Assessment: $273,068,000
  Tax:        $2,798,949.50
"""
from __future__ import annotations
import json, os, re, subprocess
from collections import Counter
import config as C

PDF_PATH = os.path.join(C.PDF_DIR, "2026-Real-Estate-Commitment-Book.pdf")
OUT_JSON = os.path.join(C.DATA_DIR, "tax_roll_2026.json")
TAX_YEAR = 2026
TAX_ROLL_URL = "https://www.cornishme.com/wp-content/uploads/2026/07/2026-Real-Estate-Commitment-Book.pdf"

ACCT_RE = re.compile(
    r"^\s+(\d{1,5})\s+(.+?)\s{2,}([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})\s*$"
)
MAP_LOT_RE = re.compile(r"^([RU]\d{2})-([A-Z0-9-]+)$")
ACRES_RE = re.compile(r"\bAcres\s+([\d,.]+)")
EXEMPT_RE = re.compile(r"\b(\d{2})\s+([A-Za-z][A-Za-z0-9 /&.'-]+?)\s*$")
DEED_RE = re.compile(r"\b(B\d+\s*P\d+(?:\s+\d{2}/\d{2}/\d{4})?)\b")
BK_PG_RE = re.compile(r"\bBK\s*\d*\s*PG\s*\d*\b", re.I)
SALE_DATE_RE = re.compile(r"(\d{2}/\d{2}/\d{4})")
CSZ_RE = re.compile(r"^([A-Za-z][A-Za-z .'-]+?)\s+([A-Za-z]{2})\s+(\d{5}(?:-\d{4})?)$")
TOTAL_RE = re.compile(
    r"^\s*(Page Totals|Subtotals|Final Totals):\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})\s*$"
)


def _int(s: str) -> int:
    return int(s.replace(",", ""))


def _norm_lot(lot: str) -> str:
    """Normalize commitment-book lot suffix to match tax-map labels.
    E.g. '001' -> '1', '012A' -> '12A', '060B-1' -> '60B-1', '029D-001' -> '29D-001'.
    Note: keep '-001' style sub-lots distinct only if present on map; we also match
    against stripped sub-lot keys when joining.
    """
    s = lot.strip().upper()
    s = re.sub(r"^0+(\d)", r"\1", s)
    return s


def _norm_parcelid(map_code: str, lot: str) -> str:
    return f"{map_code}-{_norm_lot(lot)}"


def parse_block(header_match, body_lines):
    acct = int(header_match.group(1))
    owner_parts = [header_match.group(2).strip()]
    land = _int(header_match.group(3))
    bldg = _int(header_match.group(4))
    exempt = _int(header_match.group(5))
    total = _int(header_match.group(6))
    tax = round(float(header_match.group(7).replace(",", "")), 2)

    acres = None
    exemptions = []
    left_lines = []
    map_lot_raw = None
    deed_refs = []
    bk_pg_note = None
    for raw in body_lines:
        # Check acres & exemptions ONLY in the right column (past col 48)
        right = raw[48:] if len(raw) > 48 else ""
        ma = ACRES_RE.search(raw[20:] if len(raw) > 20 else "")
        if ma:
            acres = float(ma.group(1).replace(",", ""))
        me = EXEMPT_RE.search(right)
        if me and not re.match(r"^(Acres|BK|PG)\b", me.group(2), re.I):
            exemptions.append({"code": me.group(1), "label": me.group(2).strip()})
        # Left column contains address / co-owner / situs / map-lot / deed refs
        left = raw[:48]
        if ma:
            left = re.sub(r"\s*Acres\b.*$", "", left, flags=re.I)
        if me:
            left = re.sub(r"\s+\d{2}\s+" + re.escape(me.group(2).strip()) + r".*$", "", left)
        left = left.strip()
        full_s = raw.strip()
        if not full_s:
            continue
        if full_s.startswith("Acres "):
            continue
        if me and full_s == me.group(0).strip():
            continue
        # Detect BK/PG or consideration lines (typically indented past col 20)
        if BK_PG_RE.search(full_s) and len(raw) - len(raw.lstrip()) >= 20:
            if re.search(r"\d", full_s):
                bk_pg_note = full_s
            continue
        if re.fullmatch(r"(?:B\d+\s*P\d+(?:\s+\d{2}/\d{2}/\d{4})?\s*)+", full_s):
            deed_refs.append(full_s)
            continue
        if re.match(r"^\d{4}\s*-", full_s) and len(raw) - len(raw.lstrip()) >= 20:
            bk_pg_note = full_s
            continue
        if left:
            if MAP_LOT_RE.match(left):
                map_lot_raw = left
            elif re.match(r"^(?:B\d+\s*P\d+(?:\s+\d{2}/\d{2}/\d{4})?\s*)+$", left):
                deed_refs.append(left)
            elif BK_PG_RE.fullmatch(left) or re.fullmatch(r"B\d+\s+P\d+", left, re.I):
                if re.search(r"\d", left):
                    bk_pg_note = left
            else:
                left_lines.append(left)

    # Split left_lines around city/state/zip line into mailing vs situs
    csz_idx = None
    owner_city = owner_state = owner_zip = None
    for i, ln in enumerate(left_lines):
        mcsz = CSZ_RE.match(ln)
        if mcsz:
            csz_idx = i
            owner_city, owner_state, owner_zip = mcsz.group(1).strip().upper(), mcsz.group(2).upper(), mcsz.group(3)
            break

    if csz_idx is not None:
        pre = left_lines[:csz_idx]
        post = left_lines[csz_idx + 1:]
        # Sometimes a co-owner line precedes the mailing street address
        mail_lines = []
        for ln in pre:
            if (
                not mail_lines
                and not re.match(r"^(\d+|PO\s*BOX|P\.?O\.?\s*BOX|RR\s*\d|HC\s*\d|RT\s*\d|C/O\b)", ln, re.I)
                and not re.search(r"\b(ST|STREET|RD|ROAD|AVE|DR|DRIVE|LN|LANE|WAY|CT|PL|BLVD|TRAIL|HWY|PKWY|SQ|CIR)\b", ln, re.I)
                and ("," in ln or re.search(r"\b(ESTATE|TRUST|TRUSTEE|TR|LLC|INC|JR|SR|II|III|IV|ET\s+AL|HEIRS|REV|FAM)\b", ln, re.I))
            ):
                owner_parts.append(ln)
            else:
                mail_lines.append(ln)
        mailing_addr = ", ".join(mail_lines + [f"{owner_city}, {owner_state} {owner_zip}"]) if mail_lines else f"{owner_city}, {owner_state} {owner_zip}"
        situs_lines = [
            ln for ln in post
            if not re.search(r"\b(BK\s*\d+|B\d+/?\d*P\d+|B\d+\s*/\s*P\d+|PG\s*\d+)\b", ln, re.I)
            and not re.match(r"^\d{4}\s*-", ln)
            and not re.match(r"^DEED\b", ln, re.I)
            and not re.match(r"^SEE\s+", ln, re.I)
        ]
        situs_addr = ", ".join(situs_lines) if situs_lines else None
    else:
        mailing_addr = ", ".join(left_lines) if left_lines else None
        situs_addr = None

    owner = " / ".join(p for p in owner_parts if p)

    # Parse deed book/page/sale_date from most recent deed_ref (first token)
    book = page = sale_date = deed_ref = None
    if deed_refs:
        deed_ref = "; ".join(deed_refs)
        m1 = re.search(r"B(\d+)P(\d+)(?:\s+(\d{2}/\d{2}/\d{4}))?", deed_refs[0])
        if m1:
            book, page, sale_date = m1.group(1), m1.group(2), m1.group(3)
    elif bk_pg_note:
        m2 = re.search(r"BK\s*(\d+)\s*PG\s*(\d+)", bk_pg_note, re.I)
        if m2:
            book, page = m2.group(1), m2.group(2)
            deed_ref = bk_pg_note

    map_code = lot_raw = lot_norm = parcelid = None
    if map_lot_raw:
        mm = MAP_LOT_RE.match(map_lot_raw)
        if mm:
            map_code, lot_raw = mm.group(1), mm.group(2)
            lot_norm = _norm_lot(lot_raw)
            parcelid = f"{map_code}-{lot_norm}"

    return {
        "tax_account": acct,
        "map_lot_raw": map_lot_raw,
        "map": map_code,
        "lot_raw": lot_raw,
        "lot": lot_norm,
        "parcelid": parcelid,
        "owner": owner,
        "mailing_addr": mailing_addr,
        "owner_city": owner_city,
        "owner_state": owner_state,
        "owner_zip": owner_zip,
        "situs_addr": situs_addr,
        "acres": acres,
        "land_value": land,
        "building_value": bldg,
        "exempt_value": exempt,
        "total_value": total,
        "tax_amount": tax,
        "exemptions": exemptions,
        "deed_ref": deed_ref,
        "book": book,
        "page": page,
        "sale_date": sale_date,
        "taxyear": TAX_YEAR,
    }


def main():
    txt = subprocess.check_output(["pdftotext", "-layout", PDF_PATH, "-"], text=True)
    pages = [p for p in txt.split("\x0c") if p.strip()]
    records = []
    final_totals = None
    page_mismatches = 0

    for pno, page in enumerate(pages, 1):
        lines = page.splitlines()
        page_recs = []
        page_tot = None
        cur_hdr = None
        cur_body = []
        for ln in lines:
            if "Real Estate Tax Commitment Book" in ln or "PERSONAL PROPERTY" in ln or "Account Name & Address" in ln:
                continue
            if re.match(r"^\s+Land\s+Building\s+Exempt\s+Total\s+Tax\s*$", ln):
                continue
            mt = TOTAL_RE.match(ln)
            if mt:
                if cur_hdr is not None:
                    page_recs.append(parse_block(cur_hdr, cur_body))
                    cur_hdr = None
                    cur_body = []
                vals = (_int(mt.group(2)), _int(mt.group(3)), _int(mt.group(4)), _int(mt.group(5)), round(float(mt.group(6).replace(",", "")), 2))
                if mt.group(1) == "Page Totals":
                    page_tot = vals
                elif mt.group(1) == "Final Totals":
                    final_totals = vals
                continue
            ma = ACCT_RE.match(ln)
            if ma:
                if cur_hdr is not None:
                    page_recs.append(parse_block(cur_hdr, cur_body))
                cur_hdr = ma
                cur_body = []
            elif cur_hdr is not None:
                cur_body.append(ln)
        if cur_hdr is not None:
            page_recs.append(parse_block(cur_hdr, cur_body))

        if page_tot is not None:
            got = (
                sum(r["land_value"] for r in page_recs),
                sum(r["building_value"] for r in page_recs),
                sum(r["exempt_value"] for r in page_recs),
                sum(r["total_value"] for r in page_recs),
                round(sum(r["tax_amount"] for r in page_recs), 2),
            )
            if got != page_tot:
                page_mismatches += 1
                print(f"PAGE {pno} MISMATCH: got={got} expected={page_tot}")
        records.extend(page_recs)

    got_all = (
        sum(r["land_value"] for r in records),
        sum(r["building_value"] for r in records),
        sum(r["exempt_value"] for r in records),
        sum(r["total_value"] for r in records),
        round(sum(r["tax_amount"] for r in records), 2),
    )
    assert final_totals is not None, "Final Totals line not found"
    assert got_all == final_totals, f"GRAND TOTAL MISMATCH: got={got_all} expected={final_totals}"
    assert page_mismatches == 0, f"{page_mismatches} page mismatches"

    missing_ml = [r for r in records if not r["map_lot_raw"]]
    dup_ml = [k for k, v in Counter(r["map_lot_raw"] for r in records if r["map_lot_raw"]).items() if v > 1]
    dup_acct = [k for k, v in Counter(r["tax_account"] for r in records).items() if v > 1]
    assert not missing_ml, f"Missing map_lot_raw: {len(missing_ml)}"
    assert not dup_ml, f"Duplicate map_lot_raw: {dup_ml}"
    assert not dup_acct, f"Duplicate tax_account: {dup_acct}"

    # Check arithmetic: land + building - exempt == total
    arith_bad = [r["tax_account"] for r in records if r["land_value"] + r["building_value"] - r["exempt_value"] != r["total_value"]]
    print(f"Pages parsed: {len(pages)}, page mismatches: {page_mismatches}")
    print(f"Accounts: {len(records)}, missing map_lot: {len(missing_ml)}, dup map_lot: {len(dup_ml)}, arith_bad: {len(arith_bad)}")
    print(f"Grand totals reconciled EXACTLY:")
    print(f"  Land:       ${got_all[0]:,}")
    print(f"  Building:   ${got_all[1]:,}")
    print(f"  Exempt:     ${got_all[2]:,}")
    print(f"  Assessment: ${got_all[3]:,}")
    print(f"  Tax:        ${got_all[4]:,.2f}")
    print(f"  Deed acres: {sum(r['acres'] or 0 for r in records):,.2f}")
    print(f"By map: {sorted(Counter(r['map'] for r in records).items())}")

    out = {
        "source_url": TAX_ROLL_URL,
        "tax_year": TAX_YEAR,
        "mill_rate": 10.25,
        "committed_date": "2026-08-01",
        "generated_date": "2026-07-16",
        "pages": len(pages),
        "totals": {
            "accounts": len(records),
            "land_value": got_all[0],
            "building_value": got_all[1],
            "exempt_value": got_all[2],
            "total_value": got_all[3],
            "tax_amount": got_all[4],
            "deed_acres": round(sum(r["acres"] or 0 for r in records), 2),
        },
        "reconciled": True,
        "records": records,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=1)
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
