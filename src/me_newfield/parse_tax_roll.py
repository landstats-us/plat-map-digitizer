"""Parse Newfield, ME 2026 Real Estate Tax Commitment Book (Map/Lot order PDF).

Source PDF: data/newfield/tax_roll/2026_re_commitment_maplot.pdf
  (316 pages, ActiveReports 11, created 2026-08-12, tax rate $7.630/$1,000)
URL: https://newfieldme.org/Document%20Center/Department/Tax%20Collector/2026/Real%20Estate%20Commitment%20Book%202026%20MapLot.pdf?t=202608201150460

Validates every single page's Page Totals and the document Final Totals:
  Land:     $294,245,700
  Building: $310,830,200
  Exempt:   $10,496,000
  Total:    $594,579,900
  Tax:      $4,536,645.25

Outputs:
  data/newfield/tax_roll/tax_roll_2026.json
"""
from __future__ import annotations
import json
import os
import re
import subprocess
import config as C

TAX_YEAR = 2026
MILL_RATE = 7.630
ROLL_PDF = os.path.join(C.DATA_DIR, "tax_roll", "2026_re_commitment_maplot.pdf")
ROLL_URL = (
    "https://newfieldme.org/Document%20Center/Department/Tax%20Collector/2026/"
    "Real%20Estate%20Commitment%20Book%202026%20MapLot.pdf?t=202608201150460"
)
OUT_JSON = os.path.join(C.DATA_DIR, "tax_roll", "tax_roll_2026.json")

HDR_ACCT_RE = re.compile(
    r"^\s{0,8}(\d{1,5})\s+(.+?)\s{2,}(-?[\d,]+)\s+(-?[\d,]+)\s+(-?[\d,]+)\s+(-?[\d,]+)\s+(-?[\d,]+\.\d{2})\s*$"
)
TOTALS_RE = re.compile(
    r"^\s*(Page Totals:|Subtotals:|Final Totals:)\s+(-?[\d,]+)\s+(-?[\d,]+)\s+(-?[\d,]+)\s+(-?[\d,]+)\s+(-?[\d,]+\.\d{2})\s*$"
)
ACRES_RE = re.compile(r"\bAcres\s+([\d,]+\.\d+)")
MAPLOT_RE = re.compile(r"^(\d{1,2})-([0-9A-Za-z.\-]+)(?:\s*&\s*([0-9A-Za-z.\-]+))?$")
DEED_RE = re.compile(r"\bB(\d+)P(\d+)\s*(\d{2}/\d{2}/\d{4})?")
CSZ_RE = re.compile(r"^([A-Za-z .'\-]+?)\s+([A-Z]{2})\s+(\d{5}(?:-\d{4})?)$")
ZIP_START_RE = re.compile(r"^\d{5}(?:-\d{4})?\b")
EXEMPT_RE = re.compile(r"\b(\d{2})\s+(Homestead Exempt|Veteran|Widow|Blind|Parsonage|Solar|Renewable|Benevolent|Charitable|Literary|Municipal|Town|State|Federal|Cemetery|Church|Fraternal|Exempt[A-Za-z ]*)", re.I)


def to_int(s: str) -> int:
    return int(s.replace(",", ""))


def to_float(s: str) -> float:
    return float(s.replace(",", ""))


def normalize_map_lot(raw: str | None):
    """Return (map_str_2d, lot_norm, parcelid_norm, alias_parcelids) from e.g.
    '01-008-001-003' -> ('01', '8-1-3', '1-8-1-3', ['1-8-1-3'])
    '02-004 & 005'   -> ('02', '4',     '2-4',     ['2-4', '2-5'])
    """
    if not raw:
        return None, None, None, []
    s = raw.strip().upper().replace("_", "-")
    m = MAPLOT_RE.match(s)
    if not m:
        return None, None, s, [s]
    mp_raw, lot_raw, lot2_raw = m.group(1), m.group(2), m.group(3)
    mp_num = str(int(mp_raw))
    mp_2d = mp_num.zfill(2)

    def _norm_lot(lr: str) -> str:
        parts = re.split(r"([.\-])", lr)
        norm_parts = []
        for p in parts:
            if p in (".", "-"):
                norm_parts.append("-")
            elif p.isdigit():
                norm_parts.append(str(int(p)))
            else:
                m2 = re.match(r"^0*(\d+)([A-Z]+)$", p)
                norm_parts.append(f"{m2.group(1)}{m2.group(2)}" if m2 else p)
        return "".join(norm_parts)

    lot_norm = _norm_lot(lot_raw)
    pid = f"{mp_num}-{lot_norm}"
    aliases = [pid]
    if lot2_raw:
        aliases.append(f"{mp_num}-{_norm_lot(lot2_raw)}")
    return mp_2d, lot_norm, pid, aliases


def extract_text_layout(pdf_path: str) -> str:
    res = subprocess.run(
        ["pdftotext", "-layout", pdf_path, "-"],
        check=True, capture_output=True, text=True,
    )
    return res.stdout


def parse_account_block(lines: list[str], page_num: int) -> dict:
    # Split fixed columns loosely using the header layout:
    # Left col (account/name/addr) ends before Acres/Soft:/Mixed:/Hard: around col ~35-40
    m = HDR_ACCT_RE.match(lines[0])
    acct = int(m.group(1))
    owner_parts = [m.group(2).strip()]
    land_val = to_int(m.group(3))
    bldg_val = to_int(m.group(4))
    exempt_val = to_int(m.group(5))
    total_val = to_int(m.group(6))
    tax_amt = to_float(m.group(7))

    # Detect start of right-side metadata column ("Acres", "Soft:", "Mixed:", "Hard:")
    split_col = None
    for ln in lines[1:]:
        idx = ln.find("Acres ")
        if idx >= 20:
            split_col = idx
            break
    if split_col is None:
        split_col = 38

    left_lines = []
    right_lines = []
    tail_lines = []
    seen_hard_or_acres = False
    deed_seen = False

    # First pass: collect Acres & Soft/Mixed/Hard / Exemption / installment lines from right side
    for ln in lines[1:]:
        s = ln.strip()
        if not s:
            continue
        # Lines after the address block start with map-lot / situs / deed (indented, no right-col tags)
        has_right_tag = any(tag in ln for tag in ("Acres ", "Soft:", "Mixed:", "Hard:", "(1)", "(2)", "Exempt", "Veteran", "TREE GROWTH", "OPEN SPACE", "FARMLAND"))
        has_far_right_num = bool(re.search(r"\s{10,}[\d,]+\.\d{2}(?:\s*\([12]\))?\s*$", ln))
        # Also detect wide gap between left addr and right comment (e.g. "BURLINGTON MA 01803   SHARED SEPTIC")
        has_wide_comment = bool(seen_hard_or_acres and re.search(r"\s{5,}", ln[:len(ln)].strip()))
        if not has_right_tag and not has_far_right_num and (seen_hard_or_acres or MAPLOT_RE.match(s) or DEED_RE.search(s)):
            if has_wide_comment and CSZ_RE.match(re.split(r"\s{5,}", s, 1)[0]):
                left_lines.append(re.split(r"\s{5,}", s, 1)[0].strip())
                continue
            if seen_hard_or_acres and re.match(r"^(valued with|COMBINED WITH|SHARED SEPTIC|SEE |LOT\s)", s, re.I):
                right_lines.append(s)
                continue
            tail_lines.append(s)
            continue
        if "Hard:" in ln or "Acres " in ln or "TREE GROWTH" in ln or "OPEN SPACE" in ln or "FARMLAND" in ln:
            if "Hard:" in ln:
                seen_hard_or_acres = True
        if has_right_tag or has_far_right_num:
            # Find where right side starts
            rpos = len(ln)
            for pat in (r"Acres\s", r"Soft:", r"Mixed:", r"Hard:", r"TREE GROWTH", r"OPEN SPACE", r"FARMLAND", r"\b\d{2}\s+(?:Homestead|Veteran|Widow|Blind|Parsonage|Solar|Renewable)"):
                mm = re.search(pat, ln)
                if mm:
                    rpos = min(rpos, mm.start())
            if rpos == len(ln) and has_far_right_num:
                mm = re.search(r"\s{10,}[\d,]+\.\d{2}(?:\s*\([12]\))?\s*$", ln)
                rpos = mm.start()
            lpart = ln[:min(rpos, split_col + 2)].strip() if rpos >= 15 else ""
            rpart = ln[rpos:].strip()
            if lpart:
                left_lines.append(lpart)
            if rpart:
                right_lines.append(rpart)
        else:
            left_lines.append(s)

    # Check if tail_lines is empty and map/lot fell inside left_lines (e.g., 5999- underground / 0-000 with no Acres)
    map_lot_raw = None
    map_lot_idx = None
    for i in range(len(tail_lines) - 1, -1, -1):
        if MAPLOT_RE.match(tail_lines[i]):
            map_lot_raw = tail_lines[i]
            map_lot_idx = i
            break
    if map_lot_raw is None:
        for i in range(len(left_lines) - 1, -1, -1):
            if MAPLOT_RE.match(left_lines[i]):
                map_lot_raw = left_lines[i]
                # move map_lot and following lines to tail_lines
                tail_lines = left_lines[i:] + tail_lines
                left_lines = left_lines[:i]
                map_lot_idx = 0
                break

    # Separate owner co-owner/trustee lines from mailing address lines in left_lines
    # Heuristic: locate CSZ line (CITY ST ZIP) -> mailing addr ends at CSZ; previous line is street/PO box.
    # Anything before street/PO box is owner continuation (unless 2+ lines start with digits/PO BOX/c/o).
    csz_idx = None
    for i, ln in enumerate(left_lines):
        if CSZ_RE.match(ln):
            csz_idx = i
            break

    owner_city = owner_state = owner_zip = None
    mailing_lines = []
    if csz_idx is not None:
        mc = CSZ_RE.match(left_lines[csz_idx])
        owner_city, owner_state, owner_zip = mc.group(1).strip(), mc.group(2), mc.group(3)
        # Find where mailing address starts (walk back 1-2 lines from CSZ)
        addr_start = csz_idx
        for j in range(csz_idx - 1, -1, -1):
            up = left_lines[j].upper()
            if (re.match(r"^(\d|P\.?\s*O\.?\s*BOX|PO\s+BOX|C/O|BOX\s+\d|RR\s+\d|HC\s+\d|HCR\s+\d|GENERAL DELIVERY|ONE\s+CITY|APT|UNIT|SUITE|STE|FLOOR|FL\b)", up)
                    or re.search(r"\b(ST|AVE|RD|LN|DR|CT|WAY|BLVD|PKWY|CIR|TER|PL|HWY|RT|ROUTE|BOX|STREET|ROAD|LANE|DRIVE|AVENUE|FLOOR|SUITE)\b\.?$", up)):
                addr_start = j
            else:
                break
        owner_parts.extend(left_lines[:addr_start])
        mailing_lines = left_lines[addr_start:csz_idx + 1]
    else:
        # Foreign / unusual address
        if left_lines:
            mailing_lines = left_lines

    owner = " ; ".join(p for p in owner_parts if p)
    mailing_addr = ", ".join(mailing_lines) if mailing_lines else None

    # Situs and deed from tail_lines around map_lot_idx
    situs_addr = None
    deed_lines = []
    if map_lot_idx is not None:
        before_ml = []
        for x in tail_lines[:map_lot_idx]:
            if re.match(r"^(TREE GROWTH|OPEN SPACE|FARMLAND|5999-|valued with|COMBINED WITH|SHARED )", x, re.I):
                continue
            # If a wrapped ZIP code leaked here, attach it to mailing_addr instead of situs
            if ZIP_START_RE.match(x) and mailing_lines:
                zm = re.match(r"^(\d{5}(?:-\d{4})?)\s*(.*)$", x)
                if owner_zip is None and zm:
                    owner_zip = zm.group(1)
                if zm and zm.group(2):
                    before_ml.append(zm.group(2).strip())
                continue
            if re.search(r"\s{4,}", x):
                x = re.split(r"\s{4,}", x)[-1].strip()
            before_ml.append(x)
        if before_ml:
            situs_addr = " ".join(before_ml).strip()
        deed_lines = tail_lines[map_lot_idx + 1:]
    else:
        deed_lines = tail_lines

    # Also catch situs_addr if left_lines had a wrapped trailing city/street? Wait: if situs_addr is None, leave None.
    deed_ref = " ".join(deed_lines).strip() or None
    dm = DEED_RE.search(deed_ref or "")
    book = dm.group(1) if dm else None
    page = dm.group(2) if dm else None
    sale_date = dm.group(3) if dm and dm.group(3) else None

    # Parse right_lines for acres, exemptions, tree growth
    right_blob = "\n".join(right_lines)
    am = ACRES_RE.search(right_blob)
    taxacres = float(am.group(1).replace(",", "")) if am else None

    exemptions = []
    for em in EXEMPT_RE.finditer(right_blob):
        code, desc = em.group(1), re.sub(r"\s+", " ", em.group(2)).strip()
        # stop desc if it swallowed installment or trailing number
        desc = re.sub(r"\s+[\d,]+\.\d{2}.*$", "", desc).strip()
        entry = f"{code} {desc}"
        if entry not in exemptions:
            exemptions.append(entry)
    for kw in ("TREE GROWTH", "OPEN SPACE", "FARMLAND"):
        if kw in right_blob.upper():
            exemptions.append(kw)

    mp_2d, lot_norm, parcelid, alias_pids = normalize_map_lot(map_lot_raw)

    return {
        "tax_account": acct,
        "map_lot_raw": map_lot_raw,
        "map": mp_2d,
        "lot": lot_norm,
        "parcelid": parcelid,
        "alias_parcelids": alias_pids,
        "owner": owner,
        "mailing_addr": mailing_addr,
        "owner_city": owner_city,
        "owner_state": owner_state,
        "owner_zip": owner_zip,
        "situs_addr": situs_addr,
        "taxacres": taxacres,
        "land_value": land_val,
        "building_value": bldg_val,
        "exempt_value": exempt_val,
        "total_value": total_val,
        "tax_amount": tax_amt,
        "exemptions": exemptions or None,
        "deed_ref": deed_ref,
        "book": book,
        "page": page,
        "sale_date": sale_date,
        "taxyear": TAX_YEAR,
        "roll_page": page_num,
    }


def main():
    txt = extract_text_layout(ROLL_PDF)
    pages = [p for p in txt.split("\f") if p.strip()]
    print(f"Parsing {len(pages)} pages from {os.path.basename(ROLL_PDF)}...")

    accounts = []
    page_mismatches = []
    final_totals = None

    for pi, pg in enumerate(pages, 1):
        lines = pg.splitlines()
        page_accts = []
        page_totals = None
        cur_block = None

        def flush():
            nonlocal cur_block
            if cur_block:
                rec = parse_account_block(cur_block, pi)
                page_accts.append(rec)
                cur_block = None

        for ln in lines:
            if ("Real Estate Tax Commitment Book" in ln
                    or "Real Estate & Personal Property Tax" in ln
                    or ln.strip().startswith("Account Name & Address")
                    or re.match(r"^\s*Land\s+Building\s+Exempt\s+Total\s+Tax\s*$", ln)):
                continue
            mt = TOTALS_RE.match(ln)
            if mt:
                flush()
                kind = mt.group(1)
                vals = (to_int(mt.group(2)), to_int(mt.group(3)), to_int(mt.group(4)),
                        to_int(mt.group(5)), round(to_float(mt.group(6)), 2))
                if kind == "Page Totals:":
                    page_totals = vals
                elif kind == "Final Totals:":
                    final_totals = vals
                continue
            if HDR_ACCT_RE.match(ln):
                flush()
                cur_block = [ln]
            elif cur_block is not None:
                cur_block.append(ln)
        flush()

        if page_totals is not None:
            got = (
                sum(r["land_value"] for r in page_accts),
                sum(r["building_value"] for r in page_accts),
                sum(r["exempt_value"] for r in page_accts),
                sum(r["total_value"] for r in page_accts),
                round(sum(r["tax_amount"] for r in page_accts), 2),
            )
            if got != page_totals:
                page_mismatches.append({"page": pi, "expected": page_totals, "got": got, "n_accts": len(page_accts)})
        else:
            page_mismatches.append({"page": pi, "expected": None, "got": "missing Page Totals", "n_accts": len(page_accts)})

        accounts.extend(page_accts)

    got_final = (
        sum(r["land_value"] for r in accounts),
        sum(r["building_value"] for r in accounts),
        sum(r["exempt_value"] for r in accounts),
        sum(r["total_value"] for r in accounts),
        round(sum(r["tax_amount"] for r in accounts), 2),
    )

    n_maplot = sum(1 for r in accounts if r["map_lot_raw"])
    n_distinct_ml = len(set(r["map_lot_raw"] for r in accounts if r["map_lot_raw"]))
    n_distinct_pid = len(set(r["parcelid"] for r in accounts if r["parcelid"]))
    n_dup_acct = len(accounts) - len(set(r["tax_account"] for r in accounts))

    # Spot check missing map/lot
    missing_ml = [r["tax_account"] for r in accounts if not r["map_lot_raw"]]

    # Check situs missed / suspicious
    reconciled = (final_totals == got_final) and not page_mismatches and n_dup_acct == 0
    summary = {
        "source_pdf": os.path.basename(ROLL_PDF),
        "source_url": ROLL_URL,
        "tax_year": TAX_YEAR,
        "mill_rate": MILL_RATE,
        "pages": len(pages),
        "n_accounts": len(accounts),
        "n_with_map_lot": n_maplot,
        "n_distinct_map_lot_raw": n_distinct_ml,
        "n_distinct_parcelid": n_distinct_pid,
        "n_duplicate_tax_account": n_dup_acct,
        "missing_map_lot_accounts": missing_ml,
        "expected_final_totals": {
            "land": final_totals[0], "building": final_totals[1],
            "exempt": final_totals[2], "total": final_totals[3], "tax": final_totals[4],
        } if final_totals else None,
        "parsed_final_totals": {
            "land": got_final[0], "building": got_final[1],
            "exempt": got_final[2], "total": got_final[3], "tax": got_final[4],
        },
        "page_mismatches": page_mismatches,
        "reconciled": reconciled,
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump({"summary": summary, "accounts": accounts}, f, indent=1)

    print(json.dumps(summary, indent=2))
    if not reconciled:
        print(f"WARNING: reconciliation mismatch! {len(page_mismatches)} page mismatches")


if __name__ == "__main__":
    main()
