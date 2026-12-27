"""Parse Otisfield, ME FY2027 (2026 assessment year, committed 08/05/2026) TRIO
Real Estate Tax Commitment Book PDF (2027_RE_Commitment.pdf, 344 pages, rate 9.600)
into structured JSON with exact page-by-page and final-total reconciliation.

Source: https://otisfieldparcelreview.org/docs/2027_RE_Commitment.pdf
Verified against signed 2026 Municipal Tax Rate Calculation Standard Form
(Otisfield_2027_SIGNED_Commitment_papers.pdf, Line 1 = $696,016,355, rate = 0.009600)
and JEO CAMA header (https://jeodonnell.com/cama/otisfield/, Commitment Date 08/05/2026).

Output:
  data/otisfield/work/tax_roll_2027.json
  data/otisfield/work/tax_roll_summary.json
"""
from __future__ import annotations
import json
import os
import re
import sys
from collections import Counter, defaultdict
import pymupdf
import config as C

ROLL_PDF = os.path.join(C.REF_DIR, "2027_RE_Commitment.pdf")
ROLL_URL = "https://otisfieldparcelreview.org/docs/2027_RE_Commitment.pdf"
OUT_JSON = os.path.join(C.WORK_DIR, "tax_roll_2027.json")
OUT_SUMMARY = os.path.join(C.WORK_DIR, "tax_roll_summary.json")
TAX_YEAR = 2026       # April 1, 2026 assessment year (FY2027 billing, committed 08/05/2026)
FISCAL_YEAR = 2027
MILL_RATE = 9.600

# Column x-boundaries (verified across pages 1, 2, 6, 101, 201, 343, 344):
#   Account:    x1 <= 78 (integer at top line of record)
#   Name/Addr:  80 <= x0 < 205
#   Land:       200 <= x0, x1 <= 275 (top line)
#   Building:   275 <= x0, x1 <= 355 (top line)
#   Exemption:  355 <= x0, x1 <= 435 (top line; "01 HOMESTEAD" etc. below)
#   Assessment: 435 <= x0, x1 <= 515 (top line)
#   Tax:        515 <= x0 (top line; "(1)"/"(2)" installments below)
MONEY_RE = re.compile(r"^-?[\d,]+(?:\.\d+)?$")
MAPL_RE = re.compile(r"^([RU]\d{2}A?)-(\d{1,4}[A-Z0-9-]*)$", re.I)
CSZ_RE = re.compile(r"^(.+?)\s+([A-Z]{2})\s+(\d{5}(?:[-\s]*\d{1,4})?)$")
CSZ_CA_RE = re.compile(r"^(.+?)\s+([A-Z]{2})\s+([A-Z]\d[A-Z]\s?\d[A-Z]\d)$")
DEED_RE = re.compile(r"\bB(\d+)P(\d+)\b(?:\s+(\d{2}/\d{2}/\d{4}))?")
EXEMPT_RE = re.compile(r"^\d{2}\s+[A-Z]")
INSTALL_RE = re.compile(r"\([12]\)$")


def _num_int(s: str) -> int:
    return int(s.replace(",", "").strip())


def _num_float(s: str) -> float:
    return float(s.replace(",", "").strip())


def _group_rows(words, y_tol=2.5):
    """Group PyMuPDF word tuples (x0,y0,x1,y1,text,...) into horizontal lines."""
    ws = sorted(words, key=lambda w: (w[1], w[0]))
    rows = []
    for w in ws:
        ym = 0.5 * (w[1] + w[3])
        if not rows or abs(ym - rows[-1]["ym"]) > y_tol:
            rows.append({"ym": ym, "words": [w]})
        else:
            rows[-1]["words"].append(w)
            rows[-1]["ym"] = sum(0.5 * (x[1] + x[3]) for x in rows[-1]["words"]) / len(rows[-1]["words"])
    for r in rows:
        r["words"].sort(key=lambda w: w[0])
    return rows


def _join(ws):
    return " ".join(w[4] for w in ws).strip()


def _normalize_map_lot(raw: str):
    """Split TRIO map/lot string (e.g., 'R01-014-L', 'U09A-035', 'R03-074-TG')
    into (map, lot_norm, parcelid, flags)."""
    if not raw:
        return None, None, None, []
    s = raw.strip().upper()
    flags = []
    m = MAPL_RE.match(s)
    if not m:
        return None, None, s, ["nonstandard_map_lot"]
    mp, rest = m.group(1), m.group(2)
    # Strip trailing -TG (Tree Growth), -OS (Open Space), -FL (Farm Land), etc. ONLY
    # for matching, while preserving raw! Check if suffix is tax-program marker.
    parts = rest.split("-")
    # Leading integer part may be zero-padded like "014" -> "14"
    base = re.sub(r"^0+(?=\d)", "", parts[0])
    tail = []
    for pt in parts[1:]:
        if pt in ("TG", "OS", "FL", "FM"):
            flags.append(pt)
            continue
        if pt.isdigit():
            tail.append(re.sub(r"^0+(?=\d)", "", pt))
        else:
            tail.append(pt)
    # Check trailing letter with leading zero e.g. "006A" -> "6A"
    m_base = re.match(r"^(\d+)([A-Z]+)$", base)
    if m_base:
        base = str(int(m_base.group(1))) + m_base.group(2)
    lot_norm = "-".join([base] + tail)
    parcelid = f"{mp}-{lot_norm}"
    return mp, lot_norm, parcelid, flags


def _parse_record(rec_rows):
    """Parse one account record (list of grouped rows)."""
    top = rec_rows[0]["words"]
    acct_ws = [w for w in top if w[2] <= 78 and w[4].isdigit()]
    if not acct_ws:
        return None
    tax_account = int(acct_ws[0][4])

    land_ws = [w for w in top if 200 <= w[0] and w[2] <= 278 and MONEY_RE.match(w[4])]
    bldg_ws = [w for w in top if 278 <= w[0] and w[2] <= 360 and MONEY_RE.match(w[4])]
    exmp_ws = [w for w in top if 360 <= w[0] and w[2] <= 435 and MONEY_RE.match(w[4])]
    asmt_ws = [w for w in top if 435 <= w[0] and w[2] <= 515 and MONEY_RE.match(w[4])]
    tax_ws = [w for w in top if w[0] >= 515 and MONEY_RE.match(w[4])]

    land_val = _num_int(land_ws[0][4]) if land_ws else 0
    bldg_val = _num_int(bldg_ws[0][4]) if bldg_ws else 0
    exmp_val = _num_int(exmp_ws[0][4]) if exmp_ws else 0
    total_val = _num_int(asmt_ws[0][4]) if asmt_ws else 0
    tax_amt = _num_float(tax_ws[0][4]) if tax_ws else 0.0

    # First owner line (x0 in 80..205 on top row; note wide names can run to ~220 so bound by land_ws x0)
    land_x0 = land_ws[0][0] if land_ws else 220
    owner_lines = [_join([w for w in top if 78 <= w[0] < land_x0])]

    taxacres = None
    exemptions = []
    # Collect left-column continuation lines (x0 >= 78, stop before right-side Acres/exemption/tax columns)
    left_lines = []  # (y, text)
    for r in rec_rows[1:]:
        ws = r["words"]
        # Acres line: "Acres" at x~208..234, value at x~260..300
        if any(w[4] == "Acres" and 195 <= w[0] <= 245 for w in ws):
            nums = [w[4] for w in ws if 245 <= w[0] <= 310 and MONEY_RE.match(w[4])]
            if nums:
                taxacres = _num_float(nums[0])
        # Exemptions column: e.g. "01 HOMESTEAD" starting at x~350..420
        ex_ws = [w for w in ws if 350 <= w[0] <= 490 and not INSTALL_RE.match(w[4])]
        ex_txt = _join(ex_ws)
        if ex_txt and EXEMPT_RE.match(ex_txt):
            exemptions.append(ex_txt)
        # Left column text (x0 between 78 and 205; on deed/situs/map-lot rows there is no Acres/exemption column so allow wide!)
        has_mid_col = any(
            (w[4] == "Acres" and 195 <= w[0] <= 245)
            or (350 <= w[0] <= 490 and (EXEMPT_RE.match(w[4]) or w[4] in ("HOMESTEAD", "VETERAN", "BLIND", "BETE", "EXEMPTION")))
            or (w[0] >= 505 and (MONEY_RE.match(w[4]) or INSTALL_RE.match(w[4])))
            for w in ws
        )
        # Wait: map/lot/situs/deed rows sit below mailing address and can extend past x=205
        # Only stop before x=205 if there's mid-col content on the same row
        left_ws = [w for w in ws if w[0] >= 78 and (w[0] < 203 if has_mid_col else w[0] < 505)]
        # Also drop stray "Acres" or exemption tokens just in case
        if not has_mid_col:
            # Make sure we don't grab an installment amount at right
            left_ws = [w for w in left_ws if not INSTALL_RE.match(w[4])]
        lt = _join(left_ws)
        if lt:
            left_lines.append((r["ym"], lt))

    # Merge tight-wrapped continuation lines (dy <= 10.5 pt) inside the name/address block
    # (e.g. "COLD SPRING HARBOR NY" + "11724" wrapped by TRIO's narrow column).
    merged_left = []
    for y, lt in left_lines:
        if merged_left and (y - merged_left[-1][0]) <= 10.5 and not MAPL_RE.match(lt.strip()):
            # Don't merge a deed line into map_lot line, nor a zip-only line into situs
            prev_t = merged_left[-1][1]
            if not MAPL_RE.match(prev_t.strip()):
                merged_left[-1] = (y, prev_t + " " + lt)
                continue
        merged_left.append((y, lt))
    left_lines = merged_left

    # Segment left_lines into:
    #   (1) owner continuation + mailing address up to City ST ZIP
    #   (2) situs address
    #   (3) map_lot_raw
    #   (4) deed line(s)
    # Note: TRIO places a larger vertical gap (~22-24 pt) between City/ST/ZIP and situs_addr,
    # whereas wrapped lines are ~9.6-12 pt apart!
    owner_and_mail = owner_lines[:]
    situs_parts = []
    map_lot_raw = None
    deed_parts = []

    # Find City ST ZIP line index (first match, or Canada)
    csz_idx = None
    for i, (_, txt) in enumerate(left_lines):
        if CSZ_RE.match(txt) or CSZ_CA_RE.match(txt):
            csz_idx = i
            break
    # Also find map/lot line index (searching after csz_idx if present)
    ml_idx = None
    start_ml = (csz_idx + 1) if csz_idx is not None else 0
    for i in range(start_ml, len(left_lines)):
        _, txt = left_lines[i]
        # map-lot line looks like R06-014, U09A-035, R03-074-TG, etc.
        if re.match(r"^[RU]\d{2}A?-[A-Z0-9-]+$", txt.replace(" ", ""), re.I) and " " not in txt:
            ml_idx = i
            break
    # Fallback: look anywhere in left_lines for exact map-lot token
    if ml_idx is None:
        for i in range(len(left_lines) - 1, -1, -1):
            _, txt = left_lines[i]
            if MAPL_RE.match(txt.strip()):
                ml_idx = i
                break

    if csz_idx is not None:
        pre = [t for _, t in left_lines[: csz_idx + 1]]
        post_end = ml_idx if (ml_idx is not None and ml_idx > csz_idx) else len(left_lines)
        # In case a foreign/2nd line appears between csz and situs? usually not
        situs_parts = [t for _, t in left_lines[csz_idx + 1 : post_end]]
        if ml_idx is not None:
            map_lot_raw = left_lines[ml_idx][1].strip()
            deed_parts = [t for _, t in left_lines[ml_idx + 1 :]]
    else:
        pre_end = ml_idx if ml_idx is not None else len(left_lines)
        # Split on blank/large vertical gap if present
        gap_idx = None
        for i in range(1, pre_end):
            if left_lines[i][0] - left_lines[i - 1][0] > 18:
                gap_idx = i
                break
        if gap_idx is not None:
            pre = [t for _, t in left_lines[:gap_idx]]
            situs_parts = [t for _, t in left_lines[gap_idx:pre_end]]
        else:
            pre = [t for _, t in left_lines[:pre_end]]
        if ml_idx is not None:
            map_lot_raw = left_lines[ml_idx][1].strip()
            deed_parts = [t for _, t in left_lines[ml_idx + 1 :]]

    # Parse owner vs mailing_addr from owner_lines + pre
    all_pre = owner_and_mail + pre
    owner_city = owner_state = owner_zip = None
    mail_lines = []
    if csz_idx is not None and len(all_pre) >= 2:
        csz_line = all_pre[-1]
        mc = CSZ_RE.match(csz_line) or CSZ_CA_RE.match(csz_line)
        if mc:
            owner_city, owner_state, owner_zip = mc.group(1).strip(), mc.group(2).strip(), mc.group(3).strip()
        body = all_pre[:-1]
    else:
        body = all_pre

    # Separate co-owners/trustees from street mailing line(s):
    # First mailing line typically starts with digit, "PO BOX", "P.O.", "P. O.", "C/O", "RR ", "HCR ", "BOX ", or "GENERAL DELIVERY"
    mail_start = None
    MAIL_START_RE = re.compile(
        r"^(\d+\s|P\.?\s*O\.?\s+BOX\b|BOX\s+\d|C/O\b|ATTN\b|RR\s*\d|HCR\s*\d|UNIT\s|APT\s|LOT\s+\d|RTE\s|ROUTE\s|GENERAL\s+DELIVERY)",
        re.I,
    )
    # Wait: owner line 0 can start with a digit like "16 OAKWOOD LLC" — so start checking at index 1!
    # Also check wrapped owner continuation lines (small gap ~9.7pt) like "88 BETHEL ROAD HOLDINGS" / "LLC"
    for i in range(1, len(body)):
        if MAIL_START_RE.match(body[i].strip()):
            # Make sure it's not part of a co-owner name like "123..." — mailing lines almost never contain "LLC" or "TRUST" alone, etc.
            mail_start = i
            break
    if mail_start is not None:
        owner_parts = body[:mail_start]
        mail_lines = body[mail_start:]
    elif len(body) >= 2:
        owner_parts = body[:-1]
        mail_lines = body[-1:]
    else:
        owner_parts = body
        mail_lines = []

    owner = " / ".join(p.strip() for p in owner_parts if p.strip())
    # Clean double spaces
    owner = re.sub(r"\s+", " ", owner).strip()
    mailing_addr = ", ".join(p.strip() for p in mail_lines if p.strip())
    if owner_city and owner_state and owner_zip:
        csz_str = f"{owner_city}, {owner_state} {owner_zip}"
        mailing_addr = f"{mailing_addr}, {csz_str}" if mailing_addr else csz_str

    situs_addr = re.sub(r"\s+", " ", " ".join(situs_parts)).strip() or None
    deed_ref = re.sub(r"\s+", " ", " ".join(deed_parts)).strip() or None
    book = page_num = sale_date = None
    if deed_ref:
        dm = DEED_RE.search(deed_ref)
        if dm:
            book, page_num, sale_date = dm.group(1), dm.group(2), dm.group(3)

    mp, lot_norm, parcelid, flags = _normalize_map_lot(map_lot_raw)

    return {
        "tax_account": tax_account,
        "map_lot_raw": map_lot_raw,
        "map": mp,
        "lot": lot_norm,
        "parcelid": parcelid,
        "map_lot_flags": flags,
        "owner": owner,
        "mailing_addr": mailing_addr or None,
        "owner_city": owner_city,
        "owner_state": owner_state,
        "owner_zip": owner_zip,
        "situs_addr": situs_addr,
        "taxacres": taxacres,
        "land_value": land_val,
        "building_value": bldg_val,
        "exempt_value": exmp_val,
        "total_value": total_val,
        "tax_amount": tax_amt,
        "exemptions": exemptions or None,
        "deed_ref": deed_ref,
        "book": book,
        "page": page_num,
        "sale_date": sale_date,
        "taxyear": TAX_YEAR,
    }


def _parse_totals_row(words):
    """Extract (land, building, exempt, total, tax) from a Page Totals / Final Totals row.
    Columns are right-aligned at x1 ~ 210.5, 300.5, 390.5, 480.5, 575.0."""
    nums = [(w[2], w[4]) for w in words if MONEY_RE.match(w[4]) and w[0] >= 110]
    def pick(target_x1, as_float=False):
        cands = [t for x1, t in nums if abs(x1 - target_x1) <= 12]
        if not cands:
            return 0.0 if as_float else 0
        return _num_float(cands[0]) if as_float else _num_int(cands[0])
    return (
        pick(210.5),
        pick(300.5),
        pick(390.5),
        pick(480.5),
        pick(575.0, as_float=True),
    )


def parse_roll(pdf_path: str = ROLL_PDF):
    doc = pymupdf.open(pdf_path)
    records = []
    page_mismatches = []
    printed_final = None

    for pno in range(len(doc)):
        words = doc[pno].get_text("words")
        rows = _group_rows(words)
        # Body rows lie strictly between column header ("Account Name & Address" y~59.5)
        # and totals footer ("Land Building Exempt Total Tax" y~722.5)
        hdr_y = None
        tot_y = None
        for r in rows:
            txt = _join(r["words"])
            if txt.startswith("Account Name"):
                hdr_y = r["ym"]
            elif "Page Totals:" in txt:
                tot_y = r["ym"]
                page_totals = _parse_totals_row(r["words"])
            elif "Final Totals:" in txt:
                printed_final = _parse_totals_row(r["words"])
        # Filter body rows (exclude "Land Building Exempt Total Tax" line right above Page Totals)
        body = []
        for r in rows:
            if hdr_y is not None and r["ym"] <= hdr_y + 4:
                continue
            if tot_y is not None and r["ym"] >= tot_y - 16:
                continue
            if _join(r["words"]).startswith("Land Building Exempt"):
                continue
            body.append(r)

        # Split body into records by integer account number at x1 <= 78
        rec_groups = []
        for r in body:
            acct_ws = [w for w in r["words"] if w[2] <= 78 and w[4].isdigit()]
            # Verify it also has at least Assessment/Land numeric column to avoid stray numbers
            has_money = any(w[0] >= 200 and MONEY_RE.match(w[4]) for w in r["words"])
            if acct_ws and has_money:
                rec_groups.append([r])
            elif rec_groups:
                rec_groups[-1].append(r)

        pg_recs = []
        for grp in rec_groups:
            rec = _parse_record(grp)
            if rec:
                rec["roll_page"] = pno + 1
                pg_recs.append(rec)
                records.append(rec)

        # Reconcile page totals
        s_land = sum(r["land_value"] for r in pg_recs)
        s_bldg = sum(r["building_value"] for r in pg_recs)
        s_exmp = sum(r["exempt_value"] for r in pg_recs)
        s_asmt = sum(r["total_value"] for r in pg_recs)
        s_tax = round(sum(r["tax_amount"] for r in pg_recs), 2)
        if (s_land, s_bldg, s_exmp, s_asmt) != page_totals[:4] or abs(s_tax - page_totals[4]) > 0.011:
            page_mismatches.append({
                "page": pno + 1,
                "n_recs": len(pg_recs),
                "computed": [s_land, s_bldg, s_exmp, s_asmt, s_tax],
                "printed": list(page_totals),
            })

    doc.close()

    # Check grand totals
    tot_land = sum(r["land_value"] for r in records)
    tot_bldg = sum(r["building_value"] for r in records)
    tot_exmp = sum(r["exempt_value"] for r in records)
    tot_asmt = sum(r["total_value"] for r in records)
    tot_tax = round(sum(r["tax_amount"] for r in records), 2)
    tot_acres = round(sum(r["taxacres"] or 0.0 for r in records), 2)

    by_map = Counter(r["map"] or "NONE" for r in records)
    acres_by_map = defaultdict(float)
    val_by_map = defaultdict(int)
    for r in records:
        k = r["map"] or "NONE"
        acres_by_map[k] += r["taxacres"] or 0.0
        val_by_map[k] += r["total_value"]

    dup_accts = [a for a, c in Counter(r["tax_account"] for r in records).items() if c > 1]
    dup_pids = {p: c for p, c in Counter(r["parcelid"] for r in records if r["parcelid"]).items() if c > 1}
    nonstd = [r for r in records if "nonstandard_map_lot" in (r["map_lot_flags"] or [])]

    exact_match = (
        printed_final is not None
        and (tot_land, tot_bldg, tot_exmp, tot_asmt) == printed_final[:4]
        and abs(tot_tax - printed_final[4]) <= 0.011
    )
    summary = {
        "source_pdf": os.path.basename(pdf_path),
        "source_url": ROLL_URL,
        "tax_year": TAX_YEAR,
        "fiscal_year": FISCAL_YEAR,
        "mill_rate": MILL_RATE,
        "commitment_date": "2026-08-05",
        "print_date": "2026-09-23",
        "n_pages": 344,
        "n_accounts": len(records),
        "unique_accounts": len(set(r["tax_account"] for r in records)),
        "duplicate_accounts": dup_accts,
        "with_map_lot": sum(1 for r in records if r["map"]),
        "with_taxacres": sum(1 for r in records if r["taxacres"] is not None),
        "nonstandard_map_lot_count": len(nonstd),
        "nonstandard_examples": [(r["tax_account"], r["map_lot_raw"], r["total_value"]) for r in nonstd[:20]],
        "duplicate_parcelids_count": len(dup_pids),
        "duplicate_parcelids_top": sorted(dup_pids.items(), key=lambda x: -x[1])[:20],
        "computed_totals": {
            "land": tot_land,
            "building": tot_bldg,
            "exempt": tot_exmp,
            "assessment": tot_asmt,
            "tax": tot_tax,
            "taxacres": tot_acres,
        },
        "printed_final_totals": {
            "land": printed_final[0],
            "building": printed_final[1],
            "exempt": printed_final[2],
            "assessment": printed_final[3],
            "tax": printed_final[4],
        } if printed_final else None,
        "exact_grand_total_match": exact_match,
        "page_mismatch_count": len(page_mismatches),
        "page_mismatches": page_mismatches[:20],
        "accounts_by_map": dict(sorted(by_map.items())),
        "acres_by_map": {k: round(v, 2) for k, v in sorted(acres_by_map.items())},
        "value_by_map": dict(sorted(val_by_map.items())),
    }

    with open(OUT_JSON, "w") as f:
        json.dump(records, f, indent=1)
    with open(OUT_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Parsed {len(records)} accounts ({summary['unique_accounts']} unique) from 344 pages")
    print(f"Computed: Land=${tot_land:,}  Bldg=${tot_bldg:,}  Exmp=${tot_exmp:,}  Total=${tot_asmt:,}  Tax=${tot_tax:,.2f}")
    print(f"Printed : Land=${printed_final[0]:,}  Bldg=${printed_final[1]:,}  Exmp=${printed_final[2]:,}  Total=${printed_final[3]:,}  Tax=${printed_final[4]:,.2f}")
    print(f"EXACT GRAND TOTAL MATCH: {exact_match}  |  page mismatches: {len(page_mismatches)}")
    print(f"Total deeded taxacres: {tot_acres:,.1f} ac  |  with_map_lot={summary['with_map_lot']}  |  nonstd={len(nonstd)}  |  dup_pids={len(dup_pids)}")
    print(f"Maps ({len(by_map)}):")
    for k in sorted(by_map):
        print(f"  {k:5s}: {by_map[k]:4d} accts  {acres_by_map[k]:8.1f} ac  ${val_by_map[k]:>12,}")
    if page_mismatches:
        print("FIRST MISMATCHES:", page_mismatches[:5])
    if nonstd:
        print("NONSTD:", summary["nonstandard_examples"][:10])
    return records, summary


if __name__ == "__main__":
    parse_roll()
