"""Parse Hartland 2027 Real Estate Tax Commitment Book (ActiveReports 11 PDF)
into structured JSON and verify exact cent-for-cent totals against page 286."""
from __future__ import annotations

import json
import os
import re
from decimal import Decimal

import pymupdf

import config as C

EXPECTED_LAND = 126_030_200
EXPECTED_BLDG = 182_429_700
EXPECTED_EXEMPT = 11_094_020
EXPECTED_TOTAL = 297_365_880
EXPECTED_TAX = Decimal("3122341.74")

_ML_RE = re.compile(r"^(\d{3})-(\d{3})(?:[-/&,]([A-Za-z0-9/&,-]+))?$")
_MONEY_INT_RE = re.compile(r"^-?[\d,]+$")
_MONEY_DEC_RE = re.compile(r"^-?[\d,]+\.\d{2}$")
_DEED_RE = re.compile(r"\bB\d+P\d+\b")
_DATE_RE = re.compile(r"^\d{2}/\d{2}/\d{4}$")
_CSZ_RE = re.compile(r"\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b")


def canonical_map_lot(raw: str) -> str:
    """Normalize '001-003-001' -> '1-3-1', '003-035-ON' -> '3-35-ON',
    '025-043/044/045' -> '25-43' (expand_combined_lots returns all lots)."""
    head = re.split(r"[/,&]", str(raw).strip())[0]
    parts = [p.strip().upper() for p in head.split("-") if p.strip()]
    out = []
    for p in parts:
        out.append(str(int(p)) if p.isdigit() else p)
    return "-".join(out)


def expand_combined_lots(raw: str) -> list[str]:
    """Expand '025-043/044/045' -> ['25-43', '25-44', '25-45']."""
    s = str(raw).strip()
    if not re.search(r"[/,&]", s):
        return [canonical_map_lot(s)]
    chunks = [c.strip() for c in re.split(r"[/,&]", s) if c.strip()]
    first = canonical_map_lot(chunks[0])
    m_num = first.split("-", 1)[0]
    out = [first]
    for c in chunks[1:]:
        if re.match(r"^\d{3}-", c):
            out.append(canonical_map_lot(c))
        elif c.isdigit():
            out.append(f"{m_num}-{int(c)}")
        else:
            out.append(f"{m_num}-{c.upper()}")
    return list(dict.fromkeys(out))


def _to_int(s: str) -> int:
    return int(s.replace(",", "").strip())


def _to_dec(s: str) -> Decimal:
    return Decimal(s.replace(",", "").strip())


def _group_rows(words: list[tuple], y_tol: float = 3.0) -> list[list[tuple]]:
    words_sorted = sorted(words, key=lambda w: (round(w[1], 1), w[0]))
    rows: list[list[tuple]] = []
    for w in words_sorted:
        if not rows or abs(w[1] - rows[-1][0][1]) > y_tol:
            rows.append([w])
        else:
            rows[-1].append(w)
    for r in rows:
        r.sort(key=lambda w: w[0])
    return rows


def _is_account_header_row(row: list[tuple]) -> bool:
    """True for row 1 of an account block: integer acct at x0<78 + Tax dec at x1>530."""
    has_acct = any(w[0] < 78 and w[4].isdigit() for w in row)
    has_tax = any(w[2] >= 530 and _MONEY_DEC_RE.match(w[4]) for w in row)
    has_land = any(215 <= w[2] <= 290 and _MONEY_INT_RE.match(w[4]) for w in row)
    return has_acct and has_tax and has_land


def parse_commitment_book(pdf_path: str = C.COMMITMENT_PDF) -> list[dict]:
    doc = pymupdf.open(pdf_path)
    out: list[dict] = []
    for pno in range(len(doc)):
        words = doc[pno].get_text("words")
        footer_y = 718.0
        for w in words:
            if w[4] in ("Totals:", "Subtotals:") and w[1] > 600:
                footer_y = min(footer_y, w[1] - 14.0)
        body = [w for w in words if 70.0 <= w[1] < footer_y]
        rows = _group_rows(body, y_tol=3.0)
        starts = [i for i, r in enumerate(rows) if _is_account_header_row(r)]
        if not starts:
            continue

        for si, r0 in enumerate(starts):
            r1 = starts[si + 1] if si + 1 < len(starts) else len(rows)
            block_rows = rows[r0:r1]
            hdr = block_rows[0]

            acct = int(next(w[4] for w in hdr if w[0] < 78 and w[4].isdigit()))
            land_val = bldg_val = exempt_val = total_val = 0
            tax_amt = Decimal("0.00")
            owner_toks = []
            for w in hdr:
                x0, x1, txt = w[0], w[2], w[4].strip()
                if x0 < 78:
                    continue
                if 215 <= x1 <= 290 and _MONEY_INT_RE.match(txt):
                    land_val = _to_int(txt)
                elif 300 <= x1 <= 368 and _MONEY_INT_RE.match(txt):
                    bldg_val = _to_int(txt)
                elif 380 <= x1 <= 442 and _MONEY_INT_RE.match(txt):
                    exempt_val = _to_int(txt)
                elif 450 <= x1 <= 522 and _MONEY_INT_RE.match(txt):
                    total_val = _to_int(txt)
                elif x1 >= 530 and _MONEY_DEC_RE.match(txt):
                    tax_amt = _to_dec(txt)
                elif 80 <= x0 < 230:
                    owner_toks.append(txt)

            acres = None
            exemptions: list[str] = []
            ml_raw = None
            deed_parts: list[str] = []
            left_lines: list[str] = []
            if owner_toks:
                left_lines.append(" ".join(owner_toks))

            for r in block_rows[1:]:
                # Right side: Acres, exemption labels, skip installment "(1)"/"(2)" lines
                mid_right = [w for w in r if w[0] >= 200]
                mr_txt = " ".join(w[4] for w in mid_right).strip()
                if "Acres" in mr_txt:
                    m_ac = re.search(r"([\d,]+\.\d+)", mr_txt)
                    if m_ac:
                        acres = float(m_ac.group(1).replace(",", ""))
                ex_toks = [w[4] for w in r if 260 <= w[0] < 500]
                if ex_toks:
                    ex_line = " ".join(ex_toks).strip()
                    if re.match(r"^\d{2}\s+[A-Z]", ex_line):
                        exemptions.append(ex_line)
                    elif re.search(r"[A-Za-z]{3,}", ex_line) and not re.search(r"Acres|Soft:|Hard:|Mixed:", ex_line):
                        exemptions.append(ex_line)

                # Left column (x0 < 205)
                ltoks = [w[4].strip() for w in r if 78 <= w[0] < 205]
                if not ltoks:
                    continue
                line = " ".join(ltoks)
                if len(ltoks) == 1 and _ML_RE.match(ltoks[0]):
                    ml_raw = ltoks[0]
                    continue
                if _DEED_RE.search(line) or _DATE_RE.match(ltoks[0]):
                    deed_parts.append(line)
                    continue
                if line in ("Acres", "Soft:", "Hard:", "Mixed:"):
                    continue
                left_lines.append(line)

            if not ml_raw:
                raise RuntimeError(f"Page {pno+1} acct {acct}: missing map-lot token (lines={left_lines})")

            pid = canonical_map_lot(ml_raw)
            map_num, lot_str = pid.split("-", 1)

            owner = left_lines[0] if left_lines else None
            csz_idx = next((i for i, ln in enumerate(left_lines[1:], 1) if _CSZ_RE.search(ln)), None)
            if csz_idx is not None:
                mail_lines = left_lines[1:csz_idx + 1]
                co_owners = []
                addr_start = 0
                for j, ml in enumerate(mail_lines[:-1]):
                    if re.search(r"^\d|^P\.?\s*O\.?\s*BOX|^HC\s*\d|^RR\s*\d|^BOX\s*\d|^C/O\b|^ATTN", ml, re.I):
                        addr_start = j
                        break
                    if "," in ml and not re.search(r"\b(RD|ROAD|ST|STREET|AVE|LN|LANE|DR|DRIVE|BOX|STE|APT|UNIT|BLVD|CT)\b", ml, re.I):
                        co_owners.append(ml)
                        addr_start = j + 1
                if co_owners:
                    owner = f"{owner}; {'; '.join(co_owners)}"
                mailing_addr = ", ".join(mail_lines[addr_start:])
                situs_addr = ", ".join(left_lines[csz_idx + 1:]) or None
            else:
                mailing_addr = None
                situs_addr = ", ".join(left_lines[1:]) or None

            out.append({
                "parcelid": pid,
                "map_lot_raw": ml_raw,
                "combined_lots": expand_combined_lots(ml_raw),
                "map": map_num,
                "lot": lot_str,
                "tax_account": acct,
                "owner": owner,
                "mailing_addr": mailing_addr,
                "situs_addr": situs_addr,
                "land_value": land_val,
                "building_value": bldg_val,
                "exempt_value": exempt_val,
                "total_value": total_val,
                "tax_amount": str(tax_amt),
                "taxacres": acres,
                "exemptions": exemptions,
                "deed_ref": " ".join(deed_parts) or None,
                "page": pno + 1,
            })

    doc.close()
    return out


def main():
    recs = parse_commitment_book()
    sum_land = sum(r["land_value"] for r in recs)
    sum_bldg = sum(r["building_value"] for r in recs)
    sum_ex = sum(r["exempt_value"] for r in recs)
    sum_tot = sum(r["total_value"] for r in recs)
    sum_tax = sum(Decimal(r["tax_amount"]) for r in recs)

    print(f"Parsed {len(recs)} accounts ({len({r['parcelid'] for r in recs})} unique parcelids)")
    print(f"  Land:   {sum_land:>14,} (expected {EXPECTED_LAND:>14,}, diff={sum_land-EXPECTED_LAND:,})")
    print(f"  Bldg:   {sum_bldg:>14,} (expected {EXPECTED_BLDG:>14,}, diff={sum_bldg-EXPECTED_BLDG:,})")
    print(f"  Exempt: {sum_ex:>14,} (expected {EXPECTED_EXEMPT:>14,}, diff={sum_ex-EXPECTED_EXEMPT:,})")
    print(f"  Total:  {sum_tot:>14,} (expected {EXPECTED_TOTAL:>14,}, diff={sum_tot-EXPECTED_TOTAL:,})")
    print(f"  Tax:    {sum_tax:>14,.2f} (expected {EXPECTED_TAX:>14,.2f}, diff={sum_tax-EXPECTED_TAX:,.2f})")
    print(f"  With acres: {sum(1 for r in recs if r['taxacres'] is not None)}/{len(recs)}")
    print(f"  Sum acres:  {sum(r['taxacres'] or 0.0 for r in recs):,.2f}")

    os.makedirs(C.WORK_DIR, exist_ok=True)
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(recs, f, indent=2)
    print(f"Wrote {C.TAX_ROLL_JSON}")

    if (sum_land, sum_bldg, sum_ex, sum_tot, sum_tax) != (
        EXPECTED_LAND, EXPECTED_BLDG, EXPECTED_EXEMPT, EXPECTED_TOTAL, EXPECTED_TAX
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
