"""Stage 0: Parse the 2026 Haynesville, ME Real Estate Tax Commitment Book (By Map and Lot).

Uses TRIO PDF word x-coordinates to cleanly separate the account/address/map-lot column
from tree-growth acres, land/building/exempt/assessment values, and tax amount, then
reconciles every column sum against the printed Final Totals on page 38.
"""
from __future__ import annotations
import json
import re
from datetime import datetime
import pymupdf
import config as C
from geo_utils import normalize_lot, normalize_map_lot

_DEED_RE = re.compile(r"\bB(\d+)P(\d+)\b(?:\s+(\d{2}/\d{2}/\d{4}))?")
_CSZ_RE = re.compile(r"^(.+?)\s+([A-Z]{2})\s+(\d{5}(?:-\d{4})?)$")
_EXEMPT_RE = re.compile(r"^\d{2}\s+([A-Z][A-Z /]+)$")
_MAP_LOT_EXACT_RE = re.compile(r"^(?:00[1-5]|99)-\d")


def _parse_int(s: str) -> int | None:
    s = s.replace(",", "").strip()
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    return None


def _parse_float(s: str) -> float | None:
    s = s.replace(",", "").strip()
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return float(s)
    return None


def _group_rows(words: list[tuple], y_tol: float = 2.8) -> list[list[tuple]]:
    """Group PyMuPDF word tuples by visual line y0."""
    words_sorted = sorted(words, key=lambda w: (w[1], w[0]))
    rows: list[list[tuple]] = []
    for w in words_sorted:
        if not rows or abs(w[1] - rows[-1][0][1]) > y_tol:
            rows.append([w])
        else:
            rows[-1].append(w)
    for r in rows:
        r.sort(key=lambda w: w[0])
    return rows


def _expand_combined_map_lots(raw_ml: str) -> list[str]:
    """Expand combined map-lot strings like '002-002&004', '004-001 & 003-016', '004-010-1 & 2'."""
    s = raw_ml.strip().upper()
    if "&" not in s:
        _, _, pid = normalize_map_lot(s)
        return [pid]
    if re.fullmatch(r"002-002&004", s):
        return ["2-2", "2-4"]
    if re.fullmatch(r"002-012&014", s):
        return ["2-12", "2-14"]
    if re.fullmatch(r"004-001\s*&\s*003-016", s):
        return ["4-1", "3-16"]
    if re.fullmatch(r"004-010-1\s*&\s*2", s):
        return ["4-10-1", "4-10-2"]
    if re.fullmatch(r"004-028-004&5", s):
        return ["4-28-4", "4-28-5"]
    # Generic fallback
    parts = [p.strip() for p in s.split("&")]
    out = []
    prefix = ""
    for p in parts:
        if re.match(r"^\d{3}-\d", p):
            _, _, pid = normalize_map_lot(p)
            segs = pid.split("-")
            prefix = "-".join(segs[:-1])
            out.append(pid)
        elif prefix:
            out.append(f"{prefix}-{normalize_lot(p)}")
    return out


def parse_commitment_book(pdf_path: str = C.COMMITMENT_PDF) -> dict:
    doc = pymupdf.open(pdf_path)
    records = []
    printed_totals = None

    for pno in range(len(doc)):
        words = doc[pno].get_text("words")
        rows = _group_rows(words)

        # Find header bottom and footer top
        acct_starts = []
        footer_y = 9999.0
        for i, r in enumerate(rows):
            txt = " ".join(w[4] for w in r)
            if "Page Totals:" in txt or "Final Totals:" in txt:
                if "Page Totals:" in txt:
                    footer_y = min(footer_y, r[0][1] - 12.0)
                if "Final Totals:" in txt:
                    nums = [w[4] for w in r if re.fullmatch(r"[\d,]+(?:\.\d{2})?", w[4])]
                    if len(nums) >= 5:
                        printed_totals = {
                            "land": int(nums[0].replace(",", "")),
                            "building": int(nums[1].replace(",", "")),
                            "exempt": int(nums[2].replace(",", "")),
                            "total": int(nums[3].replace(",", "")),
                            "tax": float(nums[4].replace(",", "")),
                        }
                continue
            if r[0][1] < 70.0:
                continue
            # Account start row has integer account # at x0 in [50, 79]
            if any(50.0 <= w[0] <= 79.0 and w[4].isdigit() for w in r):
                acct_starts.append(i)

        # Collect row slices for each account on this page
        for k, start_idx in enumerate(acct_starts):
            end_idx = acct_starts[k + 1] if k + 1 < len(acct_starts) else len(rows)
            rec_rows = [r for r in rows[start_idx:end_idx] if r[0][1] < footer_y]
            if not rec_rows:
                continue
            rec = _parse_account_rows(rec_rows, pno + 1)
            if rec is not None:
                records.append(rec)

    doc.close()

    # Check totals
    sum_land = sum(r["land_value"] for r in records)
    sum_bldg = sum(r["building_value"] for r in records)
    sum_ex = sum(r["exempt_value"] for r in records)
    sum_tot = sum(r["total_value"] for r in records)
    sum_tax = round(sum(r["tax_amount"] for r in records), 2)

    checks = {
        "n_accounts": len(records),
        "n_map_lots": sum(1 for r in records if r["map_lot_raw"]),
        "n_with_acres": sum(1 for r in records if r["taxacres"] is not None),
        "sum_acres": round(sum(r["taxacres"] or 0.0 for r in records), 2),
        "sum_land": sum_land,
        "sum_building": sum_bldg,
        "sum_exempt": sum_ex,
        "sum_total": sum_tot,
        "sum_tax": sum_tax,
        "printed_totals": printed_totals,
    }
    if printed_totals:
        checks["reconciled"] = (
            sum_land == printed_totals["land"]
            and sum_bldg == printed_totals["building"]
            and sum_ex == printed_totals["exempt"]
            and sum_tot == printed_totals["total"]
            and abs(sum_tax - printed_totals["tax"]) < 0.02
        )
    else:
        checks["reconciled"] = False

    return {"taxyear": C.TAX_YEAR, "source_url": C.COMMITMENT_URL, "checks": checks, "records": records}


def _parse_account_rows(rec_rows: list[list[tuple]], page_num: int) -> dict | None:
    first = rec_rows[0]
    acct_toks = [w[4] for w in first if 50.0 <= w[0] <= 79.0 and w[4].isdigit()]
    if not acct_toks:
        return None
    tax_account = int(acct_toks[0])

    # Numeric columns on the first row (right-aligned):
    # Land: ~210..278, Building: ~285..355, Exemption: ~360..432, Assessment: ~435..512, Tax: >=515
    land = bldg = ex = total = 0
    tax = 0.0
    for w in first:
        xc = (w[0] + w[2]) / 2.0
        txt = w[4]
        if 210.0 <= xc <= 278.0:
            v = _parse_int(txt)
            if v is not None:
                land = v
        elif 285.0 <= xc <= 355.0:
            v = _parse_int(txt)
            if v is not None:
                bldg = v
        elif 360.0 <= xc <= 432.0:
            v = _parse_int(txt)
            if v is not None:
                ex = v
        elif 435.0 <= xc <= 512.0:
            v = _parse_int(txt)
            if v is not None:
                total = v
        elif xc > 515.0:
            v = _parse_float(txt)
            if v is not None:
                tax = v

    # Extract text lines in left column (x0 in [80, 205]) and acres/exemption info in middle column (x0 in [205, 305])
    left_lines = []
    exemptions = []
    taxacres = None
    for ri, r in enumerate(rec_rows):
        lt = " ".join(w[4] for w in r if 80.0 <= w[0] < 204.0).strip()
        if lt:
            left_lines.append((ri, lt))
        mid = " ".join(w[4] for w in r if 204.0 <= w[0] < 304.0).strip()
        if mid:
            if "Acres" in mid:
                m_ac = re.search(r"([\d,]+\.\d+)", mid)
                if m_ac:
                    taxacres = float(m_ac.group(1).replace(",", ""))
            m_ex = _EXEMPT_RE.match(mid)
            if m_ex:
                exemptions.append(m_ex.group(1).strip())
            # Also check if a deed line spilled past x=204 on a line starting with B\d+P\d+
            if lt and re.match(r"^B\d+P\d+", lt):
                left_lines[-1] = (ri, (lt + " " + mid).strip())

    # Identify map_lot_raw, deed line, situs, owner, mailing address
    map_lot_raw = None
    map_lot_idx = None
    deed_str = None
    for idx, (_ri, line) in enumerate(left_lines):
        if _MAP_LOT_EXACT_RE.match(line):
            map_lot_raw = line
            map_lot_idx = idx
            break

    deed_lines = []
    if map_lot_idx is not None:
        # Lines after map_lot are deed refs
        for _ri, line in left_lines[map_lot_idx + 1:]:
            if re.search(r"B\d+P\d+", line):
                deed_lines.append(line)
        before = [l for _ri, l in left_lines[:map_lot_idx]]
    else:
        before = [l for _ri, l in left_lines]

    if deed_lines:
        deed_str = " ".join(deed_lines)
    m_deed = _DEED_RE.search(deed_str) if deed_str else None
    book = m_deed.group(1) if m_deed else None
    page = m_deed.group(2) if m_deed else None
    sale_date = None
    if m_deed and m_deed.group(3):
        try:
            sale_date = datetime.strptime(m_deed.group(3), "%m/%d/%Y").strftime("%Y-%m-%d")
        except ValueError:
            sale_date = None

    # Find city/state/zip line inside `before` to separate owner/mailing from situs
    csz_idx = None
    owner_city = owner_state = owner_zip = None
    for i, line in enumerate(before):
        # Handle wrapped ZIP like "HAYNESVILLE ME 04457- 3007"
        line_clean = re.sub(r"-\s+(\d{4})$", r"-\1", line)
        m = _CSZ_RE.match(line_clean)
        if m:
            csz_idx = i
            owner_city, owner_state, owner_zip = m.group(1).strip(), m.group(2), m.group(3)
            break
    # Also handle ZIP wrapped onto next line
    if csz_idx is None:
        for i in range(len(before) - 1):
            joined = f"{before[i]}{before[i+1]}" if before[i].endswith("-") else f"{before[i]} {before[i+1]}"
            m = _CSZ_RE.match(joined)
            if m:
                csz_idx = i + 1
                owner_city, owner_state, owner_zip = m.group(1).strip(), m.group(2), m.group(3)
                break

    situs_addr = None
    owner = None
    mailing_addr = None
    if csz_idx is not None:
        head = before[:csz_idx + 1]
        tail = before[csz_idx + 1:]
        if tail:
            situs_addr = " ".join(tail).strip()
        # Separate owner vs mailing_addr: mailing line typically starts with digit, P.O., PO, Box, c/o, Attn, or 1st line is owner
        owner_lines = [head[0]] if head else []
        addr_lines = []
        in_addr = False
        for line in head[1:-1]:
            if not in_addr and (
                re.match(r"^(?:\d|P\.?\s*O\.?\s*BOX|BOX\b|HC\b|RR\b|ROUTE\b|RTE\b|LOT\b)", line, re.I)
            ):
                in_addr = True
            if in_addr:
                addr_lines.append(line)
            else:
                # Could be co-owner or c/o / Attn / wrapped owner name
                if re.match(r"^(?:c/o|attn)", line, re.I):
                    addr_lines.append(line)
                    in_addr = True
                else:
                    owner_lines.append(line)
        owner = " ".join(owner_lines).strip() or None
        mailing_addr = ", ".join(addr_lines + [head[-1]]).strip() if head else None
    elif before:
        owner = before[0]
        if len(before) > 1:
            situs_addr = " ".join(before[1:])

    parcelids = _expand_combined_map_lots(map_lot_raw) if map_lot_raw else []
    map_num = parcelids[0].split("-")[0] if parcelids else None

    return {
        "tax_account": tax_account,
        "page": page_num,
        "map_lot_raw": map_lot_raw,
        "map": map_num,
        "parcelids": parcelids,
        "owner": owner,
        "mailing_addr": mailing_addr,
        "owner_city": owner_city,
        "owner_state": owner_state,
        "owner_zip": owner_zip,
        "situs_addr": situs_addr,
        "taxacres": taxacres,
        "land_value": land,
        "building_value": bldg,
        "exempt_value": ex,
        "total_value": total,
        "tax_amount": round(tax, 2),
        "exemptions": exemptions,
        "deed_ref": deed_str,
        "book": book,
        "page_ref": page,
        "sale_date": sale_date,
    }


def main() -> None:
    C.ensure_dirs()
    data = parse_commitment_book()
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(data, f, indent=2)
    ch = data["checks"]
    print(
        f"Parsed {ch['n_accounts']} accounts ({ch['n_map_lots']} with map-lot, "
        f"{ch['n_with_acres']} with acres, sum_acres={ch['sum_acres']})"
    )
    print(
        f"Sums: land={ch['sum_land']:,} bldg={ch['sum_building']:,} "
        f"exempt={ch['sum_exempt']:,} total={ch['sum_total']:,} tax={ch['sum_tax']:,.2f}"
    )
    print(f"Printed totals: {ch['printed_totals']}")
    print(f"RECONCILED: {ch['reconciled']}")
    # Show any missing map_lot_raw or weird records
    missing_ml = [r for r in data["records"] if not r["map_lot_raw"]]
    if missing_ml:
        print(f"WARNING: {len(missing_ml)} records missing map_lot_raw:")
        for r in missing_ml[:10]:
            print(" ", r["tax_account"], r["owner"], r["total_value"])
    combined = [r for r in data["records"] if len(r["parcelids"]) > 1]
    if combined:
        print(f"Combined map-lot accounts ({len(combined)}):")
        for r in combined:
            print(" ", r["tax_account"], r["map_lot_raw"], "->", r["parcelids"], f"{r['taxacres']} ac")


if __name__ == "__main__":
    main()
