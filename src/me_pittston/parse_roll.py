"""Parse Pittston's FY2027 Real Estate Tax Commitment Book (Map & Lot) PDF.

Source: Town of Pittston Taxes & Assessing -> Google Drive Tax Commitment Books
  FY2027 RE Tax Commitment Book (Map & Lot).pdf
  (Tax Date: April 1, 2026; Commitment Date: August 5, 2026; Mill Rate: 11.700; 302 pages)

Uses exact PyMuPDF word bounding boxes so column alignment never shifts.
Reconciles BOTH every single page total AND the final grand totals to $0.00.

Output: data/pittston/tax_roll/fy2027_re_accounts.json
"""
from __future__ import annotations
import json
import os
import re
import pymupdf
import config as C

PDF_PATH = os.path.join(C.DATA_DIR, "tax_roll", "FY2027_RE_Commitment_MapLot.pdf")
OUT_PATH = os.path.join(C.DATA_DIR, "tax_roll", "fy2027_re_accounts.json")

TAX_ROLL_URL = "https://drive.google.com/file/d/1q_qf9VfUbuujD9fLNIwgMYBvZwtoQIg2/view?usp=drive_web"
TAX_YEAR = 2027  # FY2027 (tax date April 1, 2026; commitment August 5, 2026)

MAPLOT_RE = re.compile(
    r"^(?:R\d{2}|U\d{2}|001)-\d{3}[A-Z0-9-]*$"
)
DEED_RE = re.compile(r"^B\d+P\d+", re.I)
MONEY_INT_RE = re.compile(r"^-?[\d,]+$")
MONEY_DEC_RE = re.compile(r"^-?[\d,]+\.\d{2}$")
ACRES_RE = re.compile(r"^\d+(?:\.\d+)?$")
EXEMPT_RE = re.compile(r"^\d{2}\s+\S")
CITY_ST_ZIP_RE = re.compile(r",\s*[A-Z]{2}\s+\d{5}|\b(?:ME|MAINE|NH|VT|MA|CT|RI|NY|NJ|PA|FL|TX|CA|WA|OR|CO|AZ|GA|NC|SC|VA|MD|OH|MI|IL|WI|MN|TN|KY|IN|MO|LA|OK|KS|NE|IA|SD|ND|MT|WY|ID|NV|UT|NM|AK|AL|AR|DE|HI|MS|WV|DC|ON|QC|NB|NS|PE|BC|AB|MB|SK|NL)\s+\d{5}(?:-\d{4})?\b", re.I)


def parse_int(s: str) -> int:
    return int(s.replace(",", ""))


def parse_float(s: str) -> float:
    return float(s.replace(",", ""))


def group_rows(words, y_tol: float = 4.0):
    """Group PyMuPDF words into horizontal rows sorted top-to-bottom, left-to-right."""
    items = sorted(words, key=lambda w: (w[1], w[0]))
    rows = []
    for w in items:
        y = (w[1] + w[3]) / 2.0
        if rows and abs(y - rows[-1]["y"]) <= y_tol:
            rows[-1]["words"].append(w)
            rows[-1]["y"] = (rows[-1]["y"] * rows[-1]["n"] + y) / (rows[-1]["n"] + 1)
            rows[-1]["n"] += 1
        else:
            rows.append({"y": y, "n": 1, "words": [w]})
    for r in rows:
        r["words"].sort(key=lambda w: w[0])
    return rows


def normalize_maplot(raw: str | None) -> str | None:
    """Normalize TRIO Map-Lot codes like 'R01-001A' or 'U26-010' -> 'R-1/1A', 'U-26/10'."""
    if not raw:
        return None
    s = raw.strip().upper()
    m = re.match(r"^([RU])0*(\d+)-0*(\d+[A-Z0-9-]*)$", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}/{m.group(3)}"
    # Preserve edge cases like '001-001' (utilities) or 'R07-000'
    m = re.match(r"^([RU])0*(\d+)-(.+)$", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}/{m.group(3)}"
    return s


def parse_block(acc_num: int, header_row: dict, body_rows: list[dict], page_no: int) -> dict:
    # Extract monetary columns from header_row
    land = building = exempt = total = 0
    tax = 0.0
    name_parts = []
    for x0, y0, x1, y1, txt, *_ in header_row["words"]:
        if x0 < 78:
            continue
        elif 78 <= x0 < 210 and not (x0 >= 195 and MONEY_INT_RE.match(txt)):
            name_parts.append(txt)
        elif 195 <= x0 < 285 and MONEY_INT_RE.match(txt):
            land = parse_int(txt)
        elif 285 <= x0 < 355 and MONEY_INT_RE.match(txt):
            building = parse_int(txt)
        elif 355 <= x0 < 435 and MONEY_INT_RE.match(txt):
            exempt = parse_int(txt)
        elif 435 <= x0 < 515 and MONEY_INT_RE.match(txt):
            total = parse_int(txt)
        elif x0 >= 515 and MONEY_DEC_RE.match(txt):
            tax = parse_float(txt)

    left_lines = []  # (y, text)
    acres = None
    exemptions = []
    prev_y = header_row["y"]

    for r in body_rows:
        left_ws = []
        mid_ws = []
        ex_ws = []
        for x0, y0, x1, y1, txt, *_ in r["words"]:
            if x0 < 205:
                left_ws.append(txt)
            elif 205 <= x0 < 345:
                mid_ws.append(txt)
            elif 345 <= x0 < 508:
                ex_ws.append(txt)
        if mid_ws:
            joined = " ".join(mid_ws)
            nums = [t for t in mid_ws if ACRES_RE.match(t.replace(",", ""))]
            if "Acres" in joined and nums:
                acres = parse_float(nums[-1])
            elif len(mid_ws) == 1 and ACRES_RE.match(mid_ws[0].replace(",", "")) and acres is None:
                acres = parse_float(mid_ws[0])
        if ex_ws:
            ex_txt = " ".join(ex_ws).strip()
            if ex_txt:
                exemptions.append(ex_txt)
        if left_ws:
            # Handle rare deed-ref wrapping across x0=205 if a deed line starts <205
            left_lines.append((r["y"], " ".join(left_ws).strip()))
        prev_y = r["y"]

    # Extract full deed ref tokens even if they extend into x0 >= 205
    deed_lines = []
    # Re-scan body rows after finding map_lot_raw y position for deed refs
    all_left = [(header_row["y"], " ".join(name_parts).strip())] + left_lines

    # Find map_lot_raw from bottom upward (it's near the bottom, above any deed lines)
    map_lot_idx = None
    map_lot_raw = None
    for i in range(len(all_left) - 1, 0, -1):
        txt = all_left[i][1].strip()
        tok = txt.split()[0] if txt else ""
        if MAPLOT_RE.match(tok) and not DEED_RE.match(tok):
            map_lot_idx = i
            map_lot_raw = txt
            break
    if map_lot_idx is None:
        # fallback: any line matching map-lot-like pattern in bottom half
        for i in range(len(all_left) - 1, 0, -1):
            txt = all_left[i][1].strip()
            if re.match(r"^(?:[RU]\d+|\d{3})-[\dA-Z]", txt) and not DEED_RE.match(txt) and not re.search(r"\b(?:RD|ROAD|ST|STREET|AVE|LN|LANE|DR|DRIVE|CT|WAY|ME|MAINE)\b", txt, re.I):
                map_lot_idx = i
                map_lot_raw = txt
                break

    owner_mail_lines = []
    situs_addr = None
    deed_ref = None

    if map_lot_idx is not None:
        ml_y = all_left[map_lot_idx][0]
        # Deed lines come from full row text below map_lot_raw y
        for r in body_rows:
            if r["y"] > ml_y + 2:
                ws = [w[4] for w in r["words"] if w[0] < 350]
                if ws:
                    deed_lines.append(" ".join(ws).strip())
        deed_ref = " ".join(deed_lines).strip() or None

        before = all_left[:map_lot_idx]
        # Situs address is the line immediately before map_lot_raw if separated from mailing address
        # by a vertical gap (>= 15 pt) or after a city/state/zip line
        if len(before) >= 2:
            gap = ml_y - before[-1][0]
            # Look for last gap >= 16 pt inside before
            split_idx = None
            for i in range(len(before) - 1, 0, -1):
                if before[i][0] - before[i - 1][0] >= 16.0:
                    split_idx = i
                    break
            if split_idx is not None:
                owner_mail_lines = [t for _, t in before[:split_idx] if t]
                situs_cand = " ".join(t for _, t in before[split_idx:] if t).strip()
                if situs_cand and situs_cand != "0":
                    situs_addr = situs_cand
            else:
                # check if before[-1] is not a city/st/zip and before[-2] is
                if len(before) >= 3 and CITY_ST_ZIP_RE.search(before[-2][1]) and not CITY_ST_ZIP_RE.search(before[-1][1]):
                    owner_mail_lines = [t for _, t in before[:-1] if t]
                    if before[-1][1] != "0":
                        situs_addr = before[-1][1]
                else:
                    owner_mail_lines = [t for _, t in before if t]
        else:
            owner_mail_lines = [t for _, t in before if t]
    else:
        owner_mail_lines = [t for _, t in all_left if t]

    # Split owner vs mailing address
    owner_lines = []
    mail_lines = []
    in_mail = False
    ADDR_START_RE = re.compile(
        r"^(?:\d+\s+[A-Z]|PO\s+BOX|P\.?\s*O\.?\s*BOX|BOX\s+\d|RR\s+\d|HC\s+\d|HCR\s+\d|C/O\b|ATTN:|ONE\s+|TWO\s+|%|\d+[A-Z]?\s+)",
        re.I,
    )
    for i, ln in enumerate(owner_mail_lines):
        if i == 0:
            owner_lines.append(ln)
            continue
        if not in_mail:
            # Lines like "(TRUSTEE)", "ESTATE", "HEIRS", co-owners stay in owner
            if ADDR_START_RE.match(ln) or CITY_ST_ZIP_RE.search(ln) or re.match(r"^(?:LOCAL TAXES|UNIT\s+\d|SUITE\s+\d|APT\s+\d|FLOOR\b)", ln, re.I):
                in_mail = True
                if not re.match(r"^LOCAL TAXES$", ln, re.I):
                    mail_lines.append(ln)
            else:
                # Check if previous line was a C/O or trust continuation vs co-owner
                owner_lines.append(ln)
        else:
            if not re.match(r"^LOCAL TAXES$", ln, re.I):
                mail_lines.append(ln)

    owner = " ".join(owner_lines).strip() or None
    mailing_addr = ", ".join(mail_lines).strip() or None

    # Rare TRIO case where street+city+state+zip ended up appended on owner line 1
    if owner and not mailing_addr and CITY_ST_ZIP_RE.search(owner):
        m_addr = re.search(r"\s+(\d+(?:-\d+)?\s+.+)$", owner)
        if m_addr and CITY_ST_ZIP_RE.search(m_addr.group(1)):
            owner = owner[: m_addr.start()].strip()
            mailing_addr = m_addr.group(1).strip()

    # Clean weird suffix flags like '-ON' -> record raw & normalized
    map_lot_norm = normalize_maplot(map_lot_raw)

    return {
        "tax_account": acc_num,
        "owner": owner,
        "mailing_addr": mailing_addr,
        "situs_addr": situs_addr,
        "map_lot_raw": map_lot_raw,
        "map_lot_norm": map_lot_norm,
        "acres": acres,
        "land_value": land,
        "building_value": building,
        "exempt_value": exempt,
        "total_value": total,
        "tax_amount": round(tax, 2),
        "exemptions": exemptions or None,
        "deed_ref": deed_ref,
        "taxyear": TAX_YEAR,
        "source_page": page_no,
    }


def main():
    doc = pymupdf.open(PDF_PATH)
    accounts = []
    page_mismatches = []
    final_totals = None
    running = [0, 0, 0, 0, 0.0]

    for pno in range(len(doc)):
        page = doc[pno]
        words = page.get_text("words")
        rows = group_rows(words, y_tol=4.0)

        # Separate header, body, footer
        body_rows = []
        page_tot = None
        sub_tot = None
        for r in rows:
            txt = " ".join(w[4] for w in r["words"]).strip()
            if r["y"] < 66:
                continue
            if txt.startswith("Page Totals:"):
                vals = [w[4] for w in r["words"] if re.match(r"^-?[\d,]+(?:\.\d{2})?$", w[4])]
                if len(vals) == 5:
                    page_tot = [parse_int(vals[0]), parse_int(vals[1]), parse_int(vals[2]), parse_int(vals[3]), round(parse_float(vals[4]), 2)]
                continue
            if txt.startswith("Subtotals:") or txt.startswith("Final Totals:"):
                vals = [w[4] for w in r["words"] if re.match(r"^-?[\d,]+(?:\.\d{2})?$", w[4])]
                if len(vals) == 5:
                    sub_tot = [parse_int(vals[0]), parse_int(vals[1]), parse_int(vals[2]), parse_int(vals[3]), round(parse_float(vals[4]), 2)]
                    if txt.startswith("Final Totals:"):
                        final_totals = sub_tot
                continue
            if txt.startswith("Land Building Exempt Total Tax"):
                continue
            body_rows.append(r)

        # Split body_rows into account blocks (account number in x0 < 78, integer, AND monetary cols present)
        blocks = []
        cur = None
        for r in body_rows:
            first = r["words"][0]
            is_acc_start = (
                first[0] < 78
                and re.match(r"^\d{1,5}$", first[4])
                and any(w[0] >= 195 and MONEY_INT_RE.match(w[4]) for w in r["words"])
                and any(w[0] >= 515 and MONEY_DEC_RE.match(w[4]) for w in r["words"])
            )
            if is_acc_start:
                if cur is not None:
                    blocks.append(cur)
                cur = (int(first[4]), r, [])
            elif cur is not None:
                cur[2].append(r)
        if cur is not None:
            blocks.append(cur)

        p_sum = [0, 0, 0, 0, 0.0]
        for acc_num, hrow, brows in blocks:
            rec = parse_block(acc_num, hrow, brows, pno + 1)
            accounts.append(rec)
            p_sum[0] += rec["land_value"]
            p_sum[1] += rec["building_value"]
            p_sum[2] += rec["exempt_value"]
            p_sum[3] += rec["total_value"]
            p_sum[4] = round(p_sum[4] + rec["tax_amount"], 2)

        for k in range(4):
            running[k] += p_sum[k]
        running[4] = round(running[4] + p_sum[4], 2)

        if page_tot is None or p_sum != page_tot:
            page_mismatches.append({"page": pno + 1, "parsed": p_sum, "printed": page_tot, "n_blocks": len(blocks)})
        if sub_tot is not None and running != sub_tot:
            page_mismatches.append({"page": pno + 1, "type": "subtotal", "parsed": list(running), "printed": sub_tot})

    doc.close()

    # Check unique tax_accounts
    acc_ids = [a["tax_account"] for a in accounts]
    n_unique_acc = len(set(acc_ids))
    n_with_ml = sum(1 for a in accounts if a["map_lot_raw"])
    n_missing_ml = sum(1 for a in accounts if not a["map_lot_raw"])
    n_on_accounts = sum(1 for a in accounts if a["map_lot_raw"] and a["map_lot_raw"].upper().endswith("-ON"))

    summary = {
        "source_pdf": os.path.basename(PDF_PATH),
        "tax_roll_url": TAX_ROLL_URL,
        "tax_year": TAX_YEAR,
        "tax_date": "2026-04-01",
        "commitment_date": "2026-08-05",
        "mill_rate": 11.7,
        "pages": pno + 1,
        "account_count": len(accounts),
        "unique_tax_accounts": n_unique_acc,
        "accounts_with_maplot": n_with_ml,
        "accounts_missing_maplot": n_missing_ml,
        "on_accounts": n_on_accounts,
        "parsed_totals": {
            "land": running[0],
            "building": running[1],
            "exempt": running[2],
            "total": running[3],
            "tax": running[4],
        },
        "printed_final_totals": {
            "land": final_totals[0],
            "building": final_totals[1],
            "exempt": final_totals[2],
            "total": final_totals[3],
            "tax": final_totals[4],
        } if final_totals else None,
        "page_mismatches": page_mismatches,
        "reconciled": (len(page_mismatches) == 0 and final_totals == running),
    }

    with open(OUT_PATH, "w") as f:
        json.dump({"summary": summary, "accounts": accounts}, f, indent=2)

    print(json.dumps(summary, indent=2))
    if n_missing_ml:
        print("\nAccounts missing map_lot_raw:")
        for a in accounts:
            if not a["map_lot_raw"]:
                print(" ", a["source_page"], a["tax_account"], a["owner"], a["total_value"])
    # Check any weird map_lot_raw values
    weird = [a for a in accounts if a["map_lot_raw"] and not re.match(r"^(?:R|U)\d{2}-\d{3}[A-Z0-9-]*$", a["map_lot_raw"])]
    print(f"\nNon-R/U map_lot_raw count: {len(weird)}")
    for a in weird[:25]:
        print(" ", a["source_page"], a["tax_account"], repr(a["map_lot_raw"]), a["owner"], a["total_value"])


if __name__ == "__main__":
    main()
