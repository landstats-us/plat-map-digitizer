"""Parse Milo, ME 2025 Real Estate Commitment Book (M&L, ActiveReports 11 PDF)
into structured JSON keyed by account and normalized map-lot.
"""
from __future__ import annotations

import json
import re
import subprocess

import config as C

# Example first line of a record:
#       1 FOSS, SAMANTHA J                   45,800                   0               0          45,800          1,282.40
_REC_HEAD_RE = re.compile(
    r"^\s{0,8}(\d{1,5})\s+"
    r"(.+?)\s{2,}"
    r"([\d,]+)\s+"
    r"([\d,]+)\s+"
    r"([\d,]+)\s+"
    r"([\d,]+)\s+"
    r"([\d,]+\.\d{2})\s*$"
)
_ACRES_RE = re.compile(r"Acres\s+([\d,]+\.\d+)")
_EXEMPT_RE = re.compile(r"Acres\s+[\d,]+\.\d+\s+(\d{2}\s+[A-Z0-9 /'\-]+?)(?:\s{2,}|$)")
_MBL_RE = re.compile(r"^\s*(\d{3}-\d{3}(?:-[0-9A-Za-z]+)*)\s*$")
_CSZ_RE = re.compile(r"^\s{4,}(.+?)\s+([A-Z]{2})\s+(\d{5}(?:[- ]\d{4})?)\s*$")
_BP_LINE_RE = re.compile(r"^\s*(B\d+\s*P[0-9A-Za-z\-]+.*|DEED|PROB|FORECL|TAX|WILL)\b", re.I)
_BP_TOKEN_RE = re.compile(r"B(\d+)\s*P([0-9A-Za-z\-]+)", re.I)
_DATE_RE = re.compile(r"\b(\d{2})/(\d{2})/(\d{2,4})\b")
_INST_RE = re.compile(r"\s+[\d,]+\.\d{2}\s*\([12]\)\s*$")
_FINAL_RE = re.compile(
    r"Final Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})"
)


def _to_int(s: str) -> int:
    return int(s.replace(",", ""))


def _to_float(s: str) -> float:
    return float(s.replace(",", ""))


def _parse_block(lines: list[str]) -> dict | None:
    if not lines:
        return None
    m = _REC_HEAD_RE.match(lines[0])
    if not m:
        return None
    acct = int(m.group(1))
    owner = m.group(2).strip()
    land_val = _to_int(m.group(3))
    bldg_val = _to_int(m.group(4))
    exempt_val = _to_int(m.group(5))
    net_assess = _to_int(m.group(6))
    tax_amt = _to_float(m.group(7))

    acres = None
    exempt_code = None
    deed_ref = None
    book = page = sale_date = None
    mbl = None
    left_lines: list[str] = []

    for ln in lines[1:]:
        # Strip trailing installment amounts like "641.20 (1)"
        ln_clean = _INST_RE.sub("", ln).rstrip()
        if not ln_clean.strip():
            continue
        if "Page Totals:" in ln_clean or "Subtotals:" in ln_clean or "Final Totals:" in ln_clean:
            break
        if ln_clean.strip().startswith("Land ") and "Building" in ln_clean:
            break
        am = _ACRES_RE.search(ln_clean)
        if am:
            acres = _to_float(am.group(1))
            em = _EXEMPT_RE.search(ln_clean)
            if em:
                exempt_code = em.group(1).strip()
            # Keep left side before "Acres"
            left_part = ln_clean[: am.start()].strip()
            if left_part:
                left_lines.append(left_part)
            continue
        left_lines.append(ln_clean)

    # Identify map-lot line (usually near end of left_lines)
    mbl_idx = None
    for i in range(len(left_lines) - 1, -1, -1):
        mm = _MBL_RE.match(left_lines[i])
        if mm:
            mbl = mm.group(1).strip()
            mbl_idx = i
            break

    situs = None
    addr_lines: list[str] = []
    after_mbl: list[str] = []
    if mbl_idx is not None:
        before_mbl = [x for x in left_lines[:mbl_idx] if x.strip()]
        after_mbl = [x.strip() for x in left_lines[mbl_idx + 1 :] if x.strip()]
        # Situs is typically the line immediately preceding map-lot (not a CSZ line)
        if before_mbl and not _CSZ_RE.match(before_mbl[-1]):
            # Check if before_mbl[-1] is actually mailing city/state/zip; otherwise it's situs
            situs = before_mbl[-1].strip()
            addr_lines = [x.strip() for x in before_mbl[:-1]]
        else:
            addr_lines = [x.strip() for x in before_mbl]
    else:
        addr_lines = [x.strip() for x in left_lines]

    if after_mbl:
        deed_ref = " ".join(after_mbl).strip()
        mb = _BP_TOKEN_RE.search(deed_ref)
        if mb:
            book, page = mb.group(1), mb.group(2)
        md = _DATE_RE.search(deed_ref)
        if md:
            mm_, dd_, yy_ = md.group(1), md.group(2), md.group(3)
            if len(yy_) == 2:
                yy_ = ("20" if int(yy_) <= 30 else "19") + yy_
            sale_date = f"{mm_}/{dd_}/{yy_}"

    # Split addr_lines into optional co-owner + street + city/state/zip
    co_owner = None
    mailing_street = None
    mailing_city = mailing_state = mailing_zip = None
    csz_idx = None
    for i in range(len(addr_lines) - 1, -1, -1):
        # Match on stripped text with synthetic indent
        cm = _CSZ_RE.match("    " + addr_lines[i])
        if cm:
            mailing_city = cm.group(1).strip()
            mailing_state = cm.group(2).strip()
            mailing_zip = cm.group(3).strip().replace(" ", "-")
            csz_idx = i
            break
    head_addr = addr_lines[:csz_idx] if csz_idx is not None else addr_lines
    if head_addr:
        # If first line has no digit and looks like a person/entity name (and there are >=2 lines)
        if len(head_addr) >= 2 and not re.search(r"\d", head_addr[0]) and "PO BOX" not in head_addr[0].upper():
            co_owner = head_addr[0]
            mailing_street = ", ".join(head_addr[1:])
        else:
            mailing_street = ", ".join(head_addr)

    mailing_full = None
    if mailing_street and mailing_city:
        mailing_full = f"{mailing_street}, {mailing_city}, {mailing_state} {mailing_zip}"
    elif mailing_city:
        mailing_full = f"{mailing_city}, {mailing_state} {mailing_zip}"
    elif mailing_street:
        mailing_full = mailing_street

    return {
        "account": acct,
        "owner": owner,
        "co_owner": co_owner,
        "mailing_addr": mailing_full,
        "mailing_city": mailing_city,
        "mailing_state": mailing_state,
        "mailing_zip": mailing_zip,
        "situs_addr": situs,
        "map_lot": mbl,
        "acres": acres,
        "land_value": land_val,
        "building_value": bldg_val,
        "exempt_value": exempt_val,
        "exempt_code": exempt_code,
        "net_assess": net_assess,
        "total_value": land_val + bldg_val,
        "tax_2025": tax_amt,
        "deed_ref": deed_ref,
        "book": book,
        "page": page,
        "sale_date": sale_date,
    }


def run() -> dict:
    C.ensure_dirs()
    txt = subprocess.check_output(
        ["pdftotext", "-layout", C.COMMITMENT_ML_PDF, "-"],
        text=True,
        errors="replace",
    )
    pages = txt.split("\f")
    records: list[dict] = []
    final_totals = None

    for page in pages:
        if not page.strip():
            continue
        fm = _FINAL_RE.search(page)
        if fm:
            final_totals = {
                "land": _to_int(fm.group(1)),
                "building": _to_int(fm.group(2)),
                "exempt": _to_int(fm.group(3)),
                "net_assess": _to_int(fm.group(4)),
                "tax": _to_float(fm.group(5)),
            }
        raw_lines = page.splitlines()
        # Drop page header lines up to and including "Account Name & Address"
        start = 0
        for idx, ln in enumerate(raw_lines):
            if "Account Name & Address" in ln:
                start = idx + 1
                break
        block: list[str] = []
        for ln in raw_lines[start:]:
            if "Page Totals:" in ln or "Subtotals:" in ln or "Final Totals:" in ln:
                if block:
                    rec = _parse_block(block)
                    if rec:
                        records.append(rec)
                    block = []
                break
            if _REC_HEAD_RE.match(ln):
                if block:
                    rec = _parse_block(block)
                    if rec:
                        records.append(rec)
                block = [ln]
            elif block:
                block.append(ln)
        if block:
            rec = _parse_block(block)
            if rec:
                records.append(rec)

    sums = {
        "count": len(records),
        "land": sum(r["land_value"] for r in records),
        "building": sum(r["building_value"] for r in records),
        "exempt": sum(r["exempt_value"] for r in records),
        "net_assess": sum(r["net_assess"] for r in records),
        "tax": round(sum(r["tax_2025"] for r in records), 2),
        "with_mbl": sum(1 for r in records if r["map_lot"]),
        "with_acres": sum(1 for r in records if r["acres"] is not None),
        "with_mailing": sum(1 for r in records if r["mailing_addr"]),
        "with_deed": sum(1 for r in records if r["deed_ref"]),
    }

    by_account = {str(r["account"]): r for r in records}
    by_mbl: dict[str, list[dict]] = {}
    for r in records:
        if r["map_lot"]:
            by_mbl.setdefault(r["map_lot"], []).append(r)

    out = {
        "tax_year": C.TAX_YEAR,
        "source_pdf": C.COMMITMENT_ML_PDF,
        "source_url": C.COMMITMENT_ML_URL,
        "final_totals_pdf": final_totals,
        "parsed_totals": sums,
        "totals_match": (
            final_totals is not None
            and sums["land"] == final_totals["land"]
            and sums["building"] == final_totals["building"]
            and sums["exempt"] == final_totals["exempt"]
            and sums["net_assess"] == final_totals["net_assess"]
            and abs(sums["tax"] - final_totals["tax"]) < 0.01
        ),
        "by_account": by_account,
        "records": records,
    }
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)

    print("PDF Final Totals:", final_totals)
    print("Parsed Totals:   ", sums)
    print("Exact match?     ", out["totals_match"])
    print("Duplicate accounts:", len(records) - len(by_account))
    print("Unique MBLs:       ", len(by_mbl))
    return out


if __name__ == "__main__":
    run()
