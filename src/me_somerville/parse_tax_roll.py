"""Parse the Somerville, ME 2026-2027 Real Estate Tax Commitment Book PDF
(dated 09/30/2026, mil rate 14.450, 103 pages, 556 accounts).

Reconciles EVERY page's Page Totals and the Final Totals grand total to the penny:
  Land       = $51,182,100
  Building   = $57,326,800
  Exemption  = $11,336,000
  Assessment = $97,172,900
  Tax        = $1,404,149.03

Outputs: data/somerville/work/tax_roll_2026.json
"""
from __future__ import annotations
import json, re, subprocess
import config as C

HEADER_RE = re.compile(
    r"^\s*(\d{1,5})\s+(.*?)\s{2,}([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,.]+)\s*$"
)
PAGE_TOTAL_RE = re.compile(
    r"Page Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,.]+)"
)
FINAL_TOTAL_RE = re.compile(
    r"Final Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,.]+)"
)
EXEMP_RE = re.compile(r"\b(\d{2}\s+(?:Homestead|Veteran|Blind|Municipal|Tree Growth|Open Space|Church|Cemetery|Solar|BETE|Parsonage|Non-?Profit|Literary|Benevolent|Charitable|Public|State|Federal|Widow|Paraplegic)[^0-9\n]*)", re.I)
ACRES_RE = re.compile(r"\bAcres\s+([\d,]+(?:\.\d+)?)")
INSTALLMENT_RE = re.compile(r"\s+[\d,]+\.\d{2}(?:\s*\([12]\))?\s*$")
MAP_LOT_RE = re.compile(r"^(\d{3})-(\d{1,3}[A-Z]?)(?:-([A-Z0-9]+))?$")
DEED_START_RE = re.compile(r"^B\d+P\d+")
CITY_ST_ZIP_RE = re.compile(r"^(.+?)\s+([A-Z]{2})\s+(\d{5}(?:-\d{3,4})?)$", re.I)
STATE_CODE_SKIP = re.compile(r"^\s*,\s*$")


def _money_int(s: str) -> int:
    return int(s.replace(",", ""))


def _money_flt(s: str) -> float:
    return round(float(s.replace(",", "")), 2)


def normalize_lot_str(lot: str) -> str:
    """Normalize '004-003' -> '4-3', '030-1' -> '30-1', '012' -> '12', '052-MEP' -> '52-MEP', '004A' -> '4A'."""
    parts = lot.strip().upper().split("-")
    out = []
    for p in parts:
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        if m:
            out.append(f"{int(m.group(1))}{m.group(2)}")
        else:
            out.append(p)
    return "-".join(out)


def normalize_map_lot(raw: str | None) -> tuple[str | None, str | None, str | None]:
    """Return (parcelid, map_str, lot_str) normalized, e.g. ('001-4-3', '001', '4-3')."""
    if not raw:
        return None, None, None
    m = MAP_LOT_RE.match(raw.strip().upper())
    if not m:
        return None, None, None
    mp = f"{int(m.group(1)):03d}"
    lot = normalize_lot_str(m.group(2) + (f"-{m.group(3)}" if m.group(3) else ""))
    return f"{mp}-{lot}", mp, lot


def parse_account_block(header_m, body_lines: list[str], page_no: int) -> dict:
    acct_id = int(header_m.group(1))
    name_first = header_m.group(2).strip()
    land = _money_int(header_m.group(3))
    bldg = _money_int(header_m.group(4))
    exempt = _money_int(header_m.group(5))
    total = _money_int(header_m.group(6))
    tax = _money_flt(header_m.group(7))

    acres = None
    exemptions: list[str] = []
    left_lines: list[str] = []

    for ln in body_lines:
        # Stop at page footer
        if "Page Totals:" in ln or "Subtotals:" in ln or "Final Totals:" in ln:
            break
        # Check Acres in middle column
        am = ACRES_RE.search(ln)
        if am:
            acres = float(am.group(1).replace(",", ""))
        # Remove right-side installment amounts
        ln_clean = INSTALLMENT_RE.sub("", ln)
        # Check for exemption codes (appear in middle/right columns around col 50+)
        ex_hits = []
        for em in re.finditer(r"(\d{2}\s+[A-Za-z][A-Za-z &/.-]+)", ln_clean[42:] if len(ln_clean) > 42 else ""):
            ex_txt = re.sub(r"\s{2,}.*$", "", em.group(1)).strip()
            ex_hits.append(ex_txt)
        for eh in ex_hits:
            if eh not in exemptions:
                exemptions.append(eh)

        # Left column holds name continuation, mailing address, city/st/zip, situs, map-lot, deed
        # TRIO layout puts Acres starting around col 30-38; left col is strictly before Acres / exemption
        cut = len(ln_clean)
        if am:
            cut = min(cut, am.start())
        for ex_pos in [m.start() + 42 for m in re.finditer(r"\d{2}\s+[A-Za-z]", ln_clean[42:])] if len(ln_clean) > 42 else []:
            cut = min(cut, ex_pos)
        left = ln_clean[:cut].rstrip()
        # Filter out pure whitespace or bare "," line from empty placeholder accounts
        if left.strip() and not STATE_CODE_SKIP.match(left):
            left_lines.append(left)

    # Split left_lines at the blank line separating mailing block from situs/map-lot/deed block!
    # We preserved non-empty lines; let's re-walk with blank lines to split cleanly!
    blocks: list[list[str]] = []
    cur: list[str] = []
    for ln in body_lines:
        if "Page Totals:" in ln or "Subtotals:" in ln or "Final Totals:" in ln:
            break
        am = ACRES_RE.search(ln)
        ln_clean = INSTALLMENT_RE.sub("", ln)
        cut = len(ln_clean)
        if am:
            cut = min(cut, am.start())
        if len(ln_clean) > 42:
            for em in re.finditer(r"\d{2}\s+[A-Za-z]", ln_clean[42:]):
                cut = min(cut, em.start() + 42)
        left = ln_clean[:cut].strip()
        if not left or left == ",":
            if cur:
                blocks.append(cur)
                cur = []
        else:
            cur.append(left)
    if cur:
        blocks.append(cur)

    # Typically blocks[0] = extra owner lines + mailing address + CITY ST ZIP
    #           blocks[-1] = situs, map-lot, deed line(s)
    # Wait: sometimes CITY ST ZIP is separated or there's no blank line. Safer: locate map_lot line directly!
    all_left = [l for blk in blocks for l in blk]
    ml_idx = None
    map_lot_raw = None
    for i, l in enumerate(all_left):
        if MAP_LOT_RE.match(l.strip().upper()):
            ml_idx = i
            map_lot_raw = l.strip().upper()
            break

    situs = None
    deed_lines: list[str] = []
    head_lines: list[str] = []
    if ml_idx is not None:
        deed_lines = [l for l in all_left[ml_idx + 1:] if l]
        # Line immediately before map_lot is situs (if preceded by blank block or looks like location)
        # Check if there is a mailing CITY ST ZIP before situs
        csz_idx = None
        for i in range(ml_idx - 1, -1, -1):
            if CITY_ST_ZIP_RE.match(all_left[i]) or re.match(r"^[A-Z .'-]+,\s*[A-Z]{2}\s+\d", all_left[i]):
                csz_idx = i
                break
        if csz_idx is not None and csz_idx + 1 < ml_idx:
            situs = " ".join(all_left[csz_idx + 1:ml_idx]).strip()
            situs = re.sub(r"\bOther\s+Account:\s*\d+\s*", "", situs, flags=re.I).strip() or None
            head_lines = all_left[:csz_idx + 1]
        elif len(blocks) >= 2 and map_lot_raw in blocks[-1]:
            b_idx = blocks[-1].index(map_lot_raw)
            if b_idx > 0:
                situs = " ".join(blocks[-1][:b_idx]).strip()
                situs = re.sub(r"\bOther\s+Account:\s*\d+\s*", "", situs, flags=re.I).strip() or None
            head_lines = [l for blk in blocks[:-1] for l in blk]
        else:
            head_lines = all_left[:ml_idx]
    else:
        head_lines = all_left

    # Separate co-owner lines from mailing address inside head_lines
    owner_parts = [name_first] if name_first else []
    addr_lines: list[str] = []
    owner_city = owner_state = owner_zip = None

    # Find city/st/zip at end of head_lines
    if head_lines:
        last = head_lines[-1]
        cm = CITY_ST_ZIP_RE.match(last)
        if cm:
            owner_city, owner_state, owner_zip = cm.group(1).strip(), cm.group(2), cm.group(3)
            pre = head_lines[:-1]
        else:
            pre = head_lines
    else:
        pre = []

    # Heuristic: co-owner lines come first (no leading digit, not PO BOX, not c/o, not ATTN, not %, not RR/HC)
    # Wait: preserve multi-line hyphenated owner names like "PRESERVATI-ALEXANDER,\nOLIVIA L."
    addr_started = False
    for pl in pre:
        pu = pl.upper()
        is_care_of = bool(re.match(r"^(?:C/O|ATTN)\b", pu))
        is_addr_cue = is_care_of or bool(
            re.match(r"^\d+\s", pu)
            or re.match(r"^(?:P\.?\s*O\.?\s*B(?:OX)?\b|PO\s+BOX|%|RR\s*\d|HC\s*\d|ONE\s+|TWO\s+|SUITE\s|UNIT\s|APT\s|BOX\s)", pu)
            or any(k in pu for k in [" STREET", " ROAD", " LANE", " AVE", " DRIVE", " BLVD", " PKWY", " HWY", " WAY", " COURT", " CIRCLE", " FLOOR", " TERRACE", " PLACE", " HILL", " RIDGE", " TRAIL"])
        )
        # Note: company/trust names like "CHURCH ROAD LLC" could match, only trigger if addr not started and clear street/PO/number
        if not addr_started and (is_care_of or (is_addr_cue and not (pu.endswith(("LLC", "INC.", "INC", "TRUST", "CO.")) and not re.match(r"^\d", pu)))):
            addr_started = True
        if addr_started:
            addr_lines.append(pl)
        else:
            owner_parts.append(pl)

    # Edge case: "LOCAL TAX" or "5TH FLOOR" or "STE 2" after addr started already go to addr_lines.
    # Edge case: "C/O ..." already goes to addr_lines.
    owner = "; ".join(p for p in owner_parts if p).strip() or None
    if owner:
        # Clean hyphenated wrap if like "PRESERVATI-ALEXANDER,; OLIVIA L."
        owner = re.sub(r",;\s*", ", ", owner)
        owner = re.sub(r"\s+", " ", owner).strip()

    if owner_city:
        owner_city = owner_city.upper()
        owner_state = owner_state.upper()
    mailing_parts = addr_lines + ([head_lines[-1]] if (head_lines and owner_city) else [])
    mailing_addr = ", ".join(p for p in mailing_parts if p).strip() or None

    deed_ref = re.sub(r"\s+", " ", " ".join(deed_lines)).strip() or None
    book = page_num = sale_date = None
    if deed_ref:
        dm = re.search(r"B(\d+)P(\d+)(?:\s+(\d{2}/\d{2}/\d{4}))?", deed_ref)
        if dm:
            book, page_num, sale_date = dm.group(1), dm.group(2), dm.group(3)

    parcelid, map_str, lot_str = normalize_map_lot(map_lot_raw)

    return {
        "tax_account": acct_id,
        "owner": owner,
        "mailing_addr": mailing_addr,
        "owner_city": owner_city,
        "owner_state": owner_state,
        "owner_zip": owner_zip,
        "situs_addr": situs,
        "map_lot_raw": map_lot_raw,
        "parcelid": parcelid,
        "map": map_str,
        "lot": lot_str,
        "taxacres": acres,
        "land_value": land,
        "building_value": bldg,
        "exempt_value": exempt,
        "total_value": total,
        "tax_amount": tax,
        "exemptions": exemptions or None,
        "deed_ref": deed_ref,
        "book": book,
        "page": page_num,
        "sale_date": sale_date,
        "taxyear": C.TAX_YEAR,
        "pdf_page": page_no,
    }


def main():
    txt = subprocess.check_output(["pdftotext", "-layout", C.TAX_ROLL_PDF, "-"], text=True)
    pages = [p for p in txt.split("\x0c") if p.strip()]
    accounts: list[dict] = []
    page_checks_bad = []
    expected_final = None

    for pi, pg in enumerate(pages, 1):
        lines = pg.splitlines()
        hdrs = [(i, HEADER_RE.match(l)) for i, l in enumerate(lines)]
        hdrs = [(i, m) for i, m in hdrs if m]
        pg_accts = []
        for idx, (li, m) in enumerate(hdrs):
            end = hdrs[idx + 1][0] if idx + 1 < len(hdrs) else len(lines)
            acct = parse_account_block(m, lines[li + 1:end], pi)
            pg_accts.append(acct)
            accounts.append(acct)

        pt = PAGE_TOTAL_RE.search(pg)
        if pt:
            exp = tuple(_money_int(pt.group(k)) for k in (1, 2, 3, 4)) + (_money_flt(pt.group(5)),)
            got = (
                sum(a["land_value"] for a in pg_accts),
                sum(a["building_value"] for a in pg_accts),
                sum(a["exempt_value"] for a in pg_accts),
                sum(a["total_value"] for a in pg_accts),
                round(sum(a["tax_amount"] for a in pg_accts), 2),
            )
            if got != exp:
                page_checks_bad.append({"page": pi, "got": got, "exp": exp})
        ft = FINAL_TOTAL_RE.search(pg)
        if ft:
            expected_final = {
                "land_value": _money_int(ft.group(1)),
                "building_value": _money_int(ft.group(2)),
                "exempt_value": _money_int(ft.group(3)),
                "total_value": _money_int(ft.group(4)),
                "tax_amount": _money_flt(ft.group(5)),
            }

    got_final = {
        "land_value": sum(a["land_value"] for a in accounts),
        "building_value": sum(a["building_value"] for a in accounts),
        "exempt_value": sum(a["exempt_value"] for a in accounts),
        "total_value": sum(a["total_value"] for a in accounts),
        "tax_amount": round(sum(a["tax_amount"] for a in accounts), 2),
    }

    assert expected_final is not None, "Missing Final Totals line!"
    assert not page_checks_bad, f"Page total mismatches: {page_checks_bad}"
    assert got_final == expected_final, f"Grand total mismatch: {got_final} != {expected_final}"

    with_ml = [a for a in accounts if a["parcelid"]]
    nonzero = [a for a in accounts if a["total_value"] > 0 or a["land_value"] > 0 or a["building_value"] > 0]
    pids = [a["parcelid"] for a in with_ml]
    dups = {p: pids.count(p) for p in set(pids) if pids.count(p) > 1}

    summary = {
        "source_pdf": C.TAX_ROLL_PDF,
        "source_url": C.TAX_ROLL_URL,
        "vintage": C.TAX_ROLL_VINTAGE,
        "tax_year": C.TAX_YEAR,
        "mil_rate": C.MIL_RATE,
        "pages": len(pages),
        "total_accounts": len(accounts),
        "nonzero_accounts": len(nonzero),
        "accounts_with_map_lot": len(with_ml),
        "unique_map_lots": len(set(pids)),
        "duplicate_map_lots": dups,
        "accounts_with_acres": sum(1 for a in accounts if a["taxacres"] is not None),
        "sum_taxacres": round(sum(a["taxacres"] or 0.0 for a in accounts), 2),
        "bad_page_totals": len(page_checks_bad),
        "final_totals_pdf": expected_final,
        "final_totals_parsed": got_final,
        "reconciled_exact": got_final == expected_final,
    }
    out = {"summary": summary, "accounts": accounts}
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(summary, indent=2))
    # Print a few spot-check rows including unusual ones
    print("\n--- SPOT CHECKS ---")
    for a in accounts:
        if a["tax_account"] in (626, 604, 613, 89, 268, 441, 250):
            print(f"  acct={a['tax_account']} pid={a['parcelid']} owner={a['owner']!r} mail={a['mailing_addr']!r} situs={a['situs_addr']!r} ac={a['taxacres']} val={a['total_value']} ex={a['exemptions']} deed={a['book']}/{a['page']}")


if __name__ == "__main__":
    main()
