"""Parse and penny-reconcile Shirley, ME 2025 Real Estate Tax Commitment Book (TRIO / ActiveReports 11).

Outputs:
  * data/shirley/work/tax_roll_2025.json
"""
from __future__ import annotations
import json
import re
from collections import Counter
import pymupdf
import config as C

NUM_RE = re.compile(r"^-?[\d,]+(?:\.\d+)?$")
MAP_LOT_RE = re.compile(r"^(\d{2})-(.+)$")
STATE_ZIP_RE = re.compile(r"\b([A-Z]{2})\s+(\d{5}(?:-\d{4})?)\b")
DEED_RE = re.compile(r"\bB\d+P\d+\b")
EXEMPT_RE = re.compile(r"^(\d{2})\s+(.+Exempt.*)$", re.I)


def _to_int(s: str) -> int:
    return int(s.replace(",", ""))


def _to_float(s: str) -> float:
    return float(s.replace(",", ""))


def _group_rows(words, y_tol: float = 2.8):
    """Group PyMuPDF word tuples (x0, y0, x1, y1, text, ...) into horizontal rows."""
    ws = sorted(words, key=lambda w: (w[1], w[0]))
    rows = []
    for w in ws:
        if not rows or abs(w[1] - rows[-1][0][1]) > y_tol:
            rows.append([w])
        else:
            rows[-1].append(w)
    for r in rows:
        r.sort(key=lambda w: w[0])
    return rows


def _norm_lot(raw_lot: str) -> str:
    s = raw_lot.strip().upper().replace(" ", "")
    segs = []
    for seg in s.split("-"):
        m = re.fullmatch(r"0*(\d+)([A-Z]*)", seg)
        segs.append(f"{int(m.group(1))}{m.group(2)}" if m else seg)
    return "-".join(segs)


def _parse_money_row(row):
    """Detect a TRIO account header row containing acct, name, land, bldg, exempt, total, tax."""
    acct_tok = [w for w in row if w[0] < 81.5 and re.fullmatch(r"\d+", w[4])]
    land_tok = [w for w in row if 210 <= w[0] < 295 and NUM_RE.match(w[4])]
    bldg_tok = [w for w in row if 300 <= w[0] < 380 and NUM_RE.match(w[4])]
    ex_tok = [w for w in row if 390 <= w[0] < 455 and NUM_RE.match(w[4])]
    tot_tok = [w for w in row if 455 <= w[0] < 525 and NUM_RE.match(w[4])]
    tax_tok = [w for w in row if w[0] >= 525 and NUM_RE.match(w[4])]
    if acct_tok and land_tok and bldg_tok and ex_tok and tot_tok and tax_tok:
        name_tok = [w[4] for w in row if 81.5 <= w[0] < 210]
        return {
            "account": int(acct_tok[0][4]),
            "name_parts": [" ".join(name_tok)] if name_tok else [],
            "land_value": _to_int(land_tok[0][4]),
            "building_value": _to_int(bldg_tok[0][4]),
            "exempt_value": _to_int(ex_tok[0][4]),
            "total_value": _to_int(tot_tok[0][4]),
            "tax_amount": round(_to_float(tax_tok[0][4]), 2),
        }
    return None


def parse_commitment_book(pdf_path: str = C.COMMITMENT_PDF) -> dict:
    doc = pymupdf.open(pdf_path)
    accounts = []
    page_checks = []
    final_totals_pdf = None

    for pno, page in enumerate(doc, 1):
        rows = _group_rows(page.get_text("words"))
        # Find footer boundary ("Page Totals:" or "Page")
        footer_y = 9999.0
        pt_row = None
        ft_row = None
        for r in rows:
            txt = " ".join(w[4] for w in r)
            if "Page Totals:" in txt:
                footer_y = min(footer_y, r[0][1] - 1.0)
                pt_row = r
            if "Final Totals:" in txt:
                ft_row = r
            if r[0][1] > 650 and txt.strip() == "Land Building Exempt Total Tax":
                footer_y = min(footer_y, r[0][1] - 1.0)

        # Skip page header rows (everything at y < 65)
        body_rows = [r for r in rows if 65.0 <= r[0][1] < footer_y]

        # Split into account blocks using header row detection
        blocks = []
        for r in body_rows:
            hdr = _parse_money_row(r)
            if hdr:
                blocks.append((hdr, []))
            elif blocks:
                blocks[-1][1].append(r)

        page_accounts = []
        for hdr, subrows in blocks:
            left_lines = []
            right_lines = []
            acres = None
            exemptions = []
            deed_parts = []
            map_lot_raw = None

            for r in subrows:
                # Split columns: left (x < 205), right (x >= 205)
                lw = [w for w in r if w[0] < 205]
                rw = [w for w in r if w[0] >= 205]
                ltxt = " ".join(w[4] for w in lw).strip()
                rtxt = " ".join(w[4] for w in rw).strip()

                if ltxt:
                    # Check if line is the map-lot line at bottom-left (e.g. "06-028", "007-031C", "MAP 6 LOT 45A", "05-001 & 2")
                    if re.fullmatch(r"\d{2,3}-[A-Z0-9\-\.]+(?:\s*(?:&|AND)\s*[A-Z0-9\-]+)?", ltxt, re.I) and lw[0][0] < 100:
                        map_lot_raw = ltxt.strip()
                    elif re.fullmatch(r"MAP\s+\d+\s+LOT\s+[A-Z0-9\-]+", ltxt, re.I) and lw[0][0] < 100:
                        map_lot_raw = ltxt.strip()
                    else:
                        left_lines.append(ltxt)

                if rtxt:
                    # Acres row: "Acres 4.00" or "Acres 4.00 01 Homestead Exempt"
                    if "Acres" in rtxt:
                        m = re.search(r"Acres\s+([\d,]+\.\d+)", rtxt)
                        if not m:
                            # sometimes numeric token precedes "Acres" in x-order? check r
                            nums = [w[4] for w in rw if re.fullmatch(r"[\d,]+\.\d+", w[4])]
                            if nums:
                                acres = _to_float(nums[0])
                        else:
                            acres = _to_float(m.group(1))
                        em = re.search(r"(\d{2}\s+[^0-9]+Exempt.*)", rtxt, re.I)
                        if em:
                            exemptions.append(em.group(1).strip())
                        continue
                    if any(k in rtxt for k in ("Soft:", "Mixed:", "Hard:")):
                        continue
                    if re.fullmatch(r"(?:[\d,]+\.\d+\s*)+", rtxt) or re.fullmatch(r"(?:0\s*)+", rtxt):
                        continue
                    if EXEMPT_RE.match(rtxt):
                        exemptions.append(rtxt)
                        continue
                    right_lines.append(rtxt)

            # Parse left_lines: owner continuation, mailing address, situs address, deed ref
            owner_lines = list(hdr["name_parts"])
            mail_lines = []
            situs_lines = []
            deed_lines = []

            state = "owner_or_mail"
            zip_idx = None
            for i, ln in enumerate(left_lines):
                if DEED_RE.search(ln):
                    state = "deed"
                    deed_lines.append(ln)
                    continue
                if state == "deed":
                    # Wrapped date like "09/18/1989 B329P33"
                    if re.search(r"\d{2}/\d{2}/\d{4}", ln) or DEED_RE.search(ln):
                        deed_lines.append(ln)
                    else:
                        situs_lines.append(ln)
                    continue
                if zip_idx is None and STATE_ZIP_RE.search(ln):
                    zip_idx = i
                    mail_lines.append(ln)
                    state = "situs"
                    continue
                if state == "situs":
                    situs_lines.append(ln)
                else:
                    # Lines with street numbers / PO BOX / C/O / RFD belong to mailing
                    if mail_lines or re.match(r"^(\d+|P\.?\s*O\.?\s*BOX|BOX\b|C/O\b|TAX\s+DEPT|TRUSTEES\b|ONE\s+CITY)", ln, re.I):
                        mail_lines.append(ln)
                    else:
                        owner_lines.append(ln)

            owner = " / ".join(x for x in owner_lines if x).strip()
            mailing_addr = ", ".join(x for x in mail_lines if x).strip() or None
            situs_addr = ", ".join(x for x in situs_lines if x).strip() or None
            deed_ref = " ".join(deed_lines).strip() or None

            map_num = None
            lot_norm = None
            lot_base = None
            extra_lots = []
            if map_lot_raw:
                mm = re.match(r"^0*(\d{1,3})-([A-Z0-9\-\.]+)(?:\s*(?:&|AND)\s*([A-Z0-9\-]+))?$", map_lot_raw.strip(), re.I)
                mm2 = re.match(r"^MAP\s+0*(\d+)\s+LOT\s+([A-Z0-9\-]+)$", map_lot_raw.strip(), re.I)
                if mm:
                    map_num = str(int(mm.group(1)))
                    lot_norm = _norm_lot(mm.group(2))
                    lot_base = lot_norm.split("-")[0]
                    if mm.group(3):
                        sub2 = mm.group(3).strip().upper()
                        # e.g. "09-017-01 & 02" -> "17-2", "05-001 & 2" -> "2"
                        if "-" in lot_norm and "-" not in sub2:
                            prefix = lot_norm.rsplit("-", 1)[0]
                            extra_lots.append(f"{prefix}-{_norm_lot(sub2)}")
                        else:
                            extra_lots.append(_norm_lot(sub2))
                elif mm2:
                    map_num = str(int(mm2.group(1)))
                    lot_norm = _norm_lot(mm2.group(2))
                    lot_base = lot_norm.split("-")[0]

            acct = {
                "page": pno,
                "account": hdr["account"],
                "map_lot_raw": map_lot_raw,
                "map": map_num,
                "lot": lot_norm,
                "lot_base": lot_base,
                "extra_lots": extra_lots,
                "owner": owner,
                "mailing_addr": mailing_addr,
                "situs_addr": situs_addr,
                "acres": acres,
                "land_value": hdr["land_value"],
                "building_value": hdr["building_value"],
                "exempt_value": hdr["exempt_value"],
                "total_value": hdr["total_value"],
                "tax_amount": hdr["tax_amount"],
                "exemptions": exemptions,
                "deed_ref": deed_ref,
                "notes": right_lines,
            }
            page_accounts.append(acct)
            accounts.append(acct)

        # Verify page totals
        def _extract_totals(row):
            if not row:
                return None
            nums = [w[4] for w in row if NUM_RE.match(w[4])]
            if len(nums) >= 5:
                return {
                    "land": _to_int(nums[-5]),
                    "building": _to_int(nums[-4]),
                    "exempt": _to_int(nums[-3]),
                    "total": _to_int(nums[-2]),
                    "tax": round(_to_float(nums[-1]), 2),
                }
            return None

        pt = _extract_totals(pt_row)
        calc = {
            "land": sum(a["land_value"] for a in page_accounts),
            "building": sum(a["building_value"] for a in page_accounts),
            "exempt": sum(a["exempt_value"] for a in page_accounts),
            "total": sum(a["total_value"] for a in page_accounts),
            "tax": round(sum(a["tax_amount"] for a in page_accounts), 2),
        }
        ok = (pt == calc) if pt else False
        page_checks.append({"page": pno, "count": len(page_accounts), "ok": ok, "pdf": pt, "calc": calc})
        if ft_row:
            final_totals_pdf = _extract_totals(ft_row)

    grand = {
        "land": sum(a["land_value"] for a in accounts),
        "building": sum(a["building_value"] for a in accounts),
        "exempt": sum(a["exempt_value"] for a in accounts),
        "total": sum(a["total_value"] for a in accounts),
        "tax": round(sum(a["tax_amount"] for a in accounts), 2),
    }
    mismatches = [c for c in page_checks if not c["ok"]]
    out = {
        "town": C.TOWN_NAME,
        "tax_year": C.TAX_YEAR,
        "source_url": C.COMMITMENT_URL,
        "mil_rate": 12.800,
        "pages": len(doc),
        "account_count": len(accounts),
        "unique_accounts": len({a["account"] for a in accounts}),
        "missing_map_lot": [a["account"] for a in accounts if not a["map_lot_raw"]],
        "missing_acres": [a["account"] for a in accounts if a["acres"] is None],
        "grand_totals_calc": grand,
        "grand_totals_pdf": final_totals_pdf,
        "grand_match": grand == final_totals_pdf,
        "page_mismatches": mismatches,
        "counts_by_map": dict(sorted(Counter(a["map"] or "NONE" for a in accounts).items(), key=lambda kv: (kv[0] == "NONE", int(kv[0]) if kv[0].isdigit() else 999))),
        "accounts": accounts,
    }
    return out


def main():
    C.ensure_dirs()
    roll = parse_commitment_book()
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(roll, f, indent=2)
    print(
        f"Parsed {roll['account_count']} accounts ({roll['unique_accounts']} unique) across {roll['pages']} pages; "
        f"page_mismatches={len(roll['page_mismatches'])}, grand_match={roll['grand_match']}"
    )
    print(f"Grand calc: {roll['grand_totals_calc']}")
    print(f"Grand pdf : {roll['grand_totals_pdf']}")
    print(f"Counts by map: {roll['counts_by_map']}")
    print(f"Missing map-lot: {roll['missing_map_lot']}")
    print(f"Missing acres count: {len(roll['missing_acres'])}")
    if roll["page_mismatches"]:
        print("FIRST MISMATCHES:", roll["page_mismatches"][:5])


if __name__ == "__main__":
    main()
