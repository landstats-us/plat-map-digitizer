"""Parse Millinocket, ME FY27 (4-1-26) Real Estate Tax Commitment Book PDF into structured JSON.

Verifies exact dollar-for-dollar reconciliation against the PDF's printed Final Totals:
  Land:       $87,478,700
  Building:   $343,406,100
  Exempt:     $93,990,200
  Assessment: $336,894,600
  Tax:        $7,041,097.14

Also extracts map-lot keys including composite keys like 'U03-039&7AA',
'R07-003-001&002', 'R02-081-084-002-Z', and 'KTP-104'.
"""
from __future__ import annotations
import json
import os
import re
import subprocess
from collections import Counter
import config as C

_HEADER_RE = re.compile(
    r"^\s*(\d+)\s+(.+?)\s{2,}([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.(?:\d{0,2}))\s*$"
)
_ACRES_RE = re.compile(r"Acres\s+([\d,]+\.\d+|[\d,]+)")
_STATE_ZIP_RE = re.compile(r"\b[A-Z]{2}\s+\d{5}(?:[-\s]\d{4})?\b", re.I)
_TOTALS_RE = re.compile(
    r"^\s*Final Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})"
)
_PAGE_TOTALS_RE = re.compile(
    r"^\s*Page Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})"
)
_EXEMPT_CODE_RE = re.compile(r"^\d{2}\s+[A-Za-z]")
_INSTALLMENT_RE = re.compile(r"^\s*[\d,]+\.\d{2}(?:\s*\(\d+\))?\s*$")
_DEED_RE = re.compile(r"\bB(\d+)P(\d+)\b", re.I)
_DATE_RE = re.compile(r"\b(\d{2})/(\d{2})/(\d{4})\b")
_MAPLOT_RE = re.compile(r"^((?:[RU]\d{2}|KTP|PP)-[0-9A-Za-z&\+\-,.\s/]+)$", re.I)


def _int(s: str) -> int:
    return int(s.replace(",", "").strip())


def _float(s: str) -> float:
    return float(s.replace(",", "").strip())


def _strip_lz(tok: str) -> str:
    s = tok.strip().upper()
    m = re.fullmatch(r"0*(\d+)([A-Z]*)", s)
    return f"{int(m.group(1))}{m.group(2)}" if m else s


def norm_lot(raw_lot: str) -> str:
    s = re.sub(r"\s+", "", raw_lot.strip().upper()).replace(".", "-")
    parts = [p for p in s.split("-") if p]
    out = []
    for p in parts:
        out.append(_strip_lz(p))
    return "-".join(out)


def expand_map_lots(raw: str) -> list[dict]:
    """Expand Millinocket map-lot strings into canonical keys like 'U03-39', 'R07-3-1'."""
    s = re.sub(r"\s+", " ", raw.strip().upper())
    # Remove trailing flags like ' TG', ' (1)'
    s = re.sub(r"\s+(TG|FM|OS|WL|MHP|LEASE)$", "", s)
    m0 = re.match(r"^([RU]\d{2}|KTP|PP)-(.+)$", s)
    if not m0:
        return []
    mp = m0.group(1)
    rest = m0.group(2).strip()
    # Handle 'R07-003-001&002' -> base prefix 'R07-3' + sublots '1','2'
    tokens = [t.strip() for t in re.split(r"[&,+]", rest) if t.strip()]
    out = []
    prefix_parts = None
    for idx, tok in enumerate(tokens):
        tok = re.sub(r"[^0-9A-Z\-]", "", tok)
        if not tok:
            continue
        if idx == 0:
            parts = [p for p in tok.split("-") if p]
            if not parts:
                continue
            if len(parts) >= 2 and len(tokens) > 1:
                prefix_parts = [_strip_lz(p) for p in parts[:-1]]
            lot = "-".join(_strip_lz(p) for p in parts)
        else:
            parts = [p for p in tok.split("-") if p]
            if prefix_parts and len(parts) == 1:
                lot = "-".join(prefix_parts + [_strip_lz(parts[0])])
            else:
                lot = "-".join(_strip_lz(p) for p in parts)
        ck = f"{mp}-{lot}"
        out.append({"map": mp, "lot": lot, "canonical_key": ck, "loose_key": ck.replace("-", "")})
    return out


def _split_right_cols(line: str) -> tuple[str, float | None]:
    """Split off Acres value or installment amounts from right side of a layout line."""
    acres = None
    m_ac = _ACRES_RE.search(line)
    if m_ac:
        acres = _float(m_ac.group(1))
        line = line[:m_ac.start()]
    # Strip trailing installment numbers (e.g., '3,207.11 (1)' or '16,698.06')
    line = re.sub(r"\s{3,}[\d,]+\.\d{2}(?:\s*\(\d+\))?\s*$", "", line)
    return line.rstrip(), acres


def _parse_block(acct: int, owner: str, land: int, bldg: int, exempt: int, total: int, tax: float, tax_truncated: bool, body: list[str]) -> dict:
    # Recover truncated tax column (e.g., '1,017,428.' when ActiveReports clips decimals)
    if tax_truncated:
        inst_vals = []
        for raw_ln in body:
            mi = re.search(r"([\d,]+\.\d{2})(?:\s*\(\d+\))?\s*$", raw_ln)
            if mi and "Acres" not in raw_ln:
                inst_vals.append(_float(mi.group(1)))
        if len(inst_vals) >= 2 and abs(sum(inst_vals[:2]) - tax) < 1.0:
            tax = round(sum(inst_vals[:2]), 2)
    acres = None
    exemptions = []
    left_lines = []
    for raw_ln in body:
        ln, ac = _split_right_cols(raw_ln)
        if ac is not None:
            acres = ac
        s = ln.strip()
        if not s:
            left_lines.append("")
            continue
        if _INSTALLMENT_RE.match(s):
            continue
        if _EXEMPT_CODE_RE.match(s):
            # Might also have left column text before exemption code? Check raw position
            m_ex = re.search(r"(\d{2}\s+[A-Za-z][A-Za-z0-9 &/\-]*)$", ln)
            if m_ex:
                exemptions.append(m_ex.group(1).strip())
                rem = ln[:m_ex.start()].strip()
                if rem:
                    left_lines.append(rem)
                continue
        # Handle inline exemption code on right side (col > 40)
        if len(raw_ln) > 35:
            m_ex2 = re.search(r"\s{3,}(\d{2}\s+[A-Za-z][A-Za-z0-9 &/\-]*?)(?:\s{3,}[\d,]+\.\d{2}.*)?$", raw_ln)
            if m_ex2:
                exemptions.append(m_ex2.group(1).strip())
                ln = raw_ln[:m_ex2.start()].rstrip()
                s = ln.strip()
                if not s:
                    continue
        left_lines.append(s)

    # Collapse blank lines to separate mailing block from situs/maplot/deed block
    # Find map_lot_raw line (scanning from bottom)
    nonempty = [x for x in left_lines if x]
    map_lot_raw = None
    map_lot_idx = None
    for i in range(len(nonempty) - 1, -1, -1):
        cand = nonempty[i].strip()
        if _MAPLOT_RE.match(cand) and not _STATE_ZIP_RE.search(cand):
            map_lot_raw = cand.upper()
            map_lot_idx = i
            break

    deed_ref = None
    book = None
    page = None
    sale_date = None
    situs_addr = None
    mailing_lines = []

    if map_lot_idx is not None:
        after = nonempty[map_lot_idx + 1:]
        if after:
            deed_ref = " ".join(after).strip()
            md = _DEED_RE.search(deed_ref)
            if md:
                book, page = md.group(1), md.group(2)
            mdt = _DATE_RE.search(deed_ref)
            if mdt:
                sale_date = f"{mdt.group(3)}-{mdt.group(1)}-{mdt.group(2)}"
        before = nonempty[:map_lot_idx]
        if before:
            # Situs address is line immediately before map_lot_raw (after city/state/zip or blank)
            situs_addr = before[-1]
            mailing_lines = before[:-1]
    else:
        # Rare record without map-lot
        for i in range(len(nonempty) - 1, -1, -1):
            if _DEED_RE.search(nonempty[i]):
                deed_ref = nonempty[i]
                md = _DEED_RE.search(deed_ref)
                book, page = md.group(1), md.group(2)
                mdt = _DATE_RE.search(deed_ref)
                if mdt:
                    sale_date = f"{mdt.group(3)}-{mdt.group(1)}-{mdt.group(2)}"
                nonempty = nonempty[:i]
                break
        if nonempty:
            mailing_lines = nonempty

    # Parse owner_city / state / zip from mailing_lines
    owner_city = owner_state = owner_zip = None
    mailing_addr = " / ".join(mailing_lines) if mailing_lines else None
    for ml in reversed(mailing_lines):
        mz = re.search(r"^(.*?)\s+([A-Z]{2})\s+(\d{5}(?:-\d{4})?)$", ml.strip())
        if mz:
            owner_city, owner_state, owner_zip = mz.group(1).strip(), mz.group(2), mz.group(3)
            break
    if not owner_zip and len(mailing_lines) >= 2:
        # Wrapped zip line like "BLOOMFIELD TOWNSHIP MI" / "48302"
        mz2 = re.fullmatch(r"(\d{5}(?:-\d{4})?)", mailing_lines[-1].strip())
        ms2 = re.match(r"^(.*?)\s+([A-Z]{2})$", mailing_lines[-2].strip())
        if mz2 and ms2:
            owner_city, owner_state, owner_zip = ms2.group(1).strip(), ms2.group(2), mz2.group(1)

    expanded = expand_map_lots(map_lot_raw) if map_lot_raw else []
    return {
        "account": acct,
        "owner": owner.strip(),
        "mailing_addr": mailing_addr,
        "owner_city": owner_city,
        "owner_state": owner_state,
        "owner_zip": owner_zip,
        "situs_addr": situs_addr,
        "map_lot_raw": map_lot_raw,
        "map": expanded[0]["map"] if expanded else None,
        "lot": expanded[0]["lot"] if expanded else None,
        "keys": expanded,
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
        "taxyear": 2026,
    }


def parse_commitment_pdf(pdf_path: str = C.COMMITMENT_PDF) -> dict:
    txt = subprocess.check_output(["pdftotext", "-layout", pdf_path, "-"], text=True)
    pages = txt.split("\f")
    records = []
    printed_totals = None
    page_mismatches = 0

    for pno, pg in enumerate(pages, 1):
        lines = pg.splitlines()
        cur = None
        page_recs = []
        pg_tot = None
        for ln in lines:
            if not ln.strip():
                if cur is not None:
                    cur["body"].append(ln)
                continue
            if (
                "Real Estate Tax Commitment Book" in ln
                or "FY 27 ANNUAL COMMITMENT" in ln
                or ln.strip().startswith("Account Name & Address")
                or ln.strip().startswith("Land") and "Building" in ln and "Exempt" in ln
            ):
                continue
            mt = _TOTALS_RE.match(ln)
            if mt:
                printed_totals = {
                    "land": _int(mt.group(1)),
                    "building": _int(mt.group(2)),
                    "exempt": _int(mt.group(3)),
                    "total": _int(mt.group(4)),
                    "tax": _float(mt.group(5)),
                }
                continue
            mpt = _PAGE_TOTALS_RE.match(ln)
            if mpt:
                pg_tot = {
                    "land": _int(mpt.group(1)),
                    "building": _int(mpt.group(2)),
                    "exempt": _int(mpt.group(3)),
                    "total": _int(mpt.group(4)),
                    "tax": _float(mpt.group(5)),
                }
                continue
            if ln.lstrip().startswith("Subtotals:"):
                continue
            mh = _HEADER_RE.match(ln)
            if mh:
                if cur is not None:
                    page_recs.append(_parse_block(**cur))
                cur = {
                    "acct": int(mh.group(1)),
                    "owner": mh.group(2),
                    "land": _int(mh.group(3)),
                    "bldg": _int(mh.group(4)),
                    "exempt": _int(mh.group(5)),
                    "total": _int(mh.group(6)),
                    "tax": _float(mh.group(7)),
                    "tax_truncated": mh.group(7).endswith(".") or len(mh.group(7).split(".")[-1]) < 2,
                    "body": [],
                }
            elif cur is not None:
                cur["body"].append(ln)
        if cur is not None:
            page_recs.append(_parse_block(**cur))
        if pg_tot is not None:
            s_land = sum(r["land_value"] for r in page_recs)
            s_bldg = sum(r["building_value"] for r in page_recs)
            s_ex = sum(r["exempt_value"] for r in page_recs)
            s_tot = sum(r["total_value"] for r in page_recs)
            s_tax = round(sum(r["tax_amount"] for r in page_recs), 2)
            if (s_land, s_bldg, s_ex, s_tot, s_tax) != (
                pg_tot["land"], pg_tot["building"], pg_tot["exempt"], pg_tot["total"], pg_tot["tax"]
            ):
                page_mismatches += 1
                print(f"WARN page {pno}: parsed {(s_land,s_bldg,s_ex,s_tot,s_tax)} != printed {pg_tot}")
        records.extend(page_recs)

    calc_totals = {
        "land": sum(r["land_value"] for r in records),
        "building": sum(r["building_value"] for r in records),
        "exempt": sum(r["exempt_value"] for r in records),
        "total": sum(r["total_value"] for r in records),
        "tax": round(sum(r["tax_amount"] for r in records), 2),
    }
    reconciled = (calc_totals == printed_totals) if printed_totals else False
    by_map = Counter(r["map"] or "NONE" for r in records)
    no_map = [r for r in records if not r["map"]]

    out = {
        "source_pdf": os.path.basename(pdf_path),
        "taxyear": 2026,
        "mil_rate": 20.90,
        "account_count": len(records),
        "unique_accounts": len({r["account"] for r in records}),
        "with_map_lot": sum(1 for r in records if r["map"]),
        "with_acres": sum(1 for r in records if r["acres"] is not None),
        "printed_totals": printed_totals,
        "parsed_totals": calc_totals,
        "reconciled": reconciled,
        "page_mismatches": page_mismatches,
        "by_map": dict(sorted(by_map.items())),
        "no_map_samples": [{"account": r["account"], "owner": r["owner"], "map_lot_raw": r["map_lot_raw"]} for r in no_map[:15]],
        "records": records,
    }
    return out


def main():
    C.ensure_dirs()
    data = parse_commitment_pdf()
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(data, f, indent=1)
    print(f"Accounts: {data['account_count']} (unique={data['unique_accounts']}, with_map_lot={data['with_map_lot']}, with_acres={data['with_acres']})")
    print(f"Printed totals: {data['printed_totals']}")
    print(f"Parsed totals:  {data['parsed_totals']}")
    print(f"Reconciled: {data['reconciled']} (page_mismatches={data['page_mismatches']})")
    print(f"By map: {data['by_map']}")
    if data["no_map_samples"]:
        print("No-map samples:", data["no_map_samples"])


if __name__ == "__main__":
    main()
