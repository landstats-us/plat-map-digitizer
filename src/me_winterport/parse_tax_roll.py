"""Parse and reconcile Winterport, ME TRIO Real Estate Tax Commitment Books.

Supports 2023-2024 (the 08/09/2023 book matching the April 1, 2023 tax maps),
2025-2026 (09/09/2025), and 2027 (07/16/2026).

Verifies parsed sums against printed Page Totals and Final Totals down to the cent.
"""
from __future__ import annotations
import json
import os
import re
import sys
from collections import Counter
import pymupdf
import config as C

# Map/Lot formats in Winterport TRIO books:
#   R01-001, R03-038-003, R11-047, R12-001-ON, U06-087A, U03-273, R06-156-1, R01-069-002
MAP_LOT_RE = re.compile(
    r"^([RU])\s*0?(\d{1,2})\s*-\s*([A-Z0-9]+(?:[.-][A-Z0-9]+)*)$",
    re.I,
)
# Also catch slightly noisy map-lot strings without dash padding or with trailing letters
MAP_LOT_INLINE_RE = re.compile(
    r"\b([RU]0?\d{1,2}-\d{1,4}[A-Z]?(?:[.-][A-Z0-9]+)*)(?:\s*,\s*(?:[RU]0?\d{1,2}-)?\d{1,4}[A-Z]?(?:[.-][A-Z0-9]+)*)*\b",
    re.I,
)
DEED_RE = re.compile(r"\b(B\d+P\d+(?:\s+\d{2}/\d{2}/\d{4})?)\b", re.I)
SALE_DATE_RE = re.compile(r"\b(\d{2}/\d{2}/\d{4})\b")
CITY_ST_ZIP_RE = re.compile(r"^(.+?)\s+([A-Za-z]{2})\s+(\d{5}(?:-\d{4})?)$")
MONEY_INT_RE = re.compile(r"^-?[\d,]+$")
MONEY_DEC_RE = re.compile(r"^-?[\d,]+\.\d{2}$")
EXEMPTION_LINE_RE = re.compile(r"^(\d{1,2})\s+([A-Z][A-Z0-9 &/.-]+)$")


def normalize_lot_id(lot_raw: str) -> str:
    """Normalize lot portion: strip leading zeros from numeric parts, keep suffix letters."""
    parts = []
    for p in lot_raw.upper().strip().split("-"):
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        if m:
            num, suf = m.group(1), m.group(2)
            parts.append(f"{num}{suf}")
        else:
            parts.append(p)
    return "-".join(parts)


def parse_map_lot(raw: str) -> dict | None:
    if not raw:
        return None
    s = raw.strip().upper().replace(" ", "")
    m = MAP_LOT_RE.match(s)
    if not m:
        return None
    prefix, mnum_s, rest = m.group(1), m.group(2), m.group(3)
    mnum = int(mnum_s)
    map_code = f"{prefix}{mnum:02d}"
    map_label = f"{prefix}-{mnum}"
    # Normalize dot sublot to dash in parcelid while keeping dot_lot for map matching
    rest_norm = rest.replace(".", "-")
    segs = rest_norm.split("-")
    lot_norm = normalize_lot_id(rest_norm)
    base_lot = normalize_lot_id(segs[0])
    # Decimal-style sublots on map: R01-171-001 or R01-171-1 often printed as "171.1"
    dot_lot = None
    if len(segs) == 2 and re.match(r"^0*[1-9]\d*$", segs[1]) and re.match(r"^0*\d+$", segs[0]):
        dot_lot = f"{int(segs[0])}.{int(segs[1])}"
    elif len(segs) == 2 and re.match(r"^0*(\d+)([A-Z]+)$", segs[0]) is None and segs[1] == "A":
        dot_lot = f"{int(segs[0])}A"
    return {
        "map_code": map_code,
        "map_label": map_label,
        "lot_raw": rest,
        "lot": lot_norm,
        "base_lot": base_lot,
        "dot_lot": dot_lot,
        "parcelid": f"{map_code}-{lot_norm}",
        "raw": raw.strip(),
    }


def _to_int(s: str) -> int:
    return int(s.replace(",", "").strip())


def _to_float(s: str) -> float:
    return float(s.replace(",", "").strip())


def _extract_page_rows(page: pymupdf.Page):
    words = page.get_text("words")
    # Group into visual lines by rounding y0 to nearest 2 pt
    # Separate header (< 55 pt) and footer (>= footer_y)
    footer_y = 705.0
    for w in words:
        if w[4] in ("Page", "Subtotals:", "Final") and w[1] > 650:
            footer_y = min(footer_y, w[1] - 12.0)

    body = []
    footer = []
    header = []
    for w in words:
        x0, y0, x1, y1, txt = w[0], w[1], w[2], w[3], w[4]
        if y0 < 56.0 and ("Real" in txt or "Winterport" in txt or "Account" in txt or "COMMITMENT" in txt or "Tax" in txt or "Page" in txt or "AM" in txt or "PM" in txt or "/" in txt or "Book" in txt or "Name" in txt or "Land" in txt or "Building" in txt or "Exemption" in txt or "Assessment" in txt or re.match(r"^\d+\.\d+$", txt) or re.match(r"^\d+$", txt) or txt in ("-", "&", "Address", "2023-2024", "2025-2026", "2027", "Bills", "Estate")):
            header.append(w)
        elif y0 >= footer_y:
            footer.append(w)
        else:
            body.append(w)

    return header, body, footer


def _cluster_lines(words: list, y_tol: float = 4.0):
    if not words:
        return []
    ws = sorted(words, key=lambda w: (w[1], w[0]))
    lines = []
    cur = [ws[0]]
    cur_y = ws[0][1]
    for w in ws[1:]:
        if abs(w[1] - cur_y) <= y_tol:
            cur.append(w)
        else:
            lines.append((cur_y, sorted(cur, key=lambda z: z[0])))
            cur = [w]
            cur_y = w[1]
    lines.append((cur_y, sorted(cur, key=lambda z: z[0])))
    return lines


def _parse_footer_totals(footer_words: list) -> dict:
    lines = _cluster_lines(footer_words, y_tol=4.0)
    out = {}
    for _, ws in lines:
        txt = " ".join(w[4] for w in ws)
        if txt.startswith("Page Totals:"):
            nums = [w[4] for w in ws if re.match(r"^-?[\d,]+(?:\.\d{2})?$", w[4])]
            if len(nums) == 5:
                out["page_totals"] = {
                    "land": _to_int(nums[0]),
                    "building": _to_int(nums[1]),
                    "exempt": _to_int(nums[2]),
                    "total": _to_int(nums[3]),
                    "tax": round(_to_float(nums[4]), 2),
                }
        elif txt.startswith("Final Totals:"):
            nums = [w[4] for w in ws if re.match(r"^-?[\d,]+(?:\.\d{2})?$", w[4])]
            if len(nums) == 5:
                out["final_totals"] = {
                    "land": _to_int(nums[0]),
                    "building": _to_int(nums[1]),
                    "exempt": _to_int(nums[2]),
                    "total": _to_int(nums[3]),
                    "tax": round(_to_float(nums[4]), 2),
                }
    return out


def _detect_account_starts(body_words: list) -> list[tuple[float, int]]:
    """Every account begins with a right-aligned integer account number with x1 <= 80."""
    starts = []
    for w in body_words:
        x0, y0, x1, y1, txt = w[0], w[1], w[2], w[3], w[4]
        if x1 <= 80.5 and x0 >= 30.0 and re.match(r"^\d{1,5}$", txt):
            starts.append((y0, int(txt)))
    starts.sort()
    return starts


def parse_commitment_book(pdf_path: str, source_url: str, tax_year: int) -> dict:
    doc = pymupdf.open(pdf_path)
    records = []
    page_total_mismatches = []
    final_totals = None
    mil_rate = None
    header_y_cutoff = 56.0

    # Detect actual header cutoff from first page ("Account" label y0 + 8pt)
    for w in doc[0].get_text("words"):
        if w[4] == "Account" and w[1] < 80:
            header_y_cutoff = w[1] + 8.0
        if re.match(r"^\d{2}\.\d{3}$", w[4]) and w[1] < 60:
            mil_rate = float(w[4])

    for pno in range(len(doc)):
        pg = doc[pno]
        words = pg.get_text("words")
        # Determine footer_y carefully
        footer_y = pg.rect.height - 20.0
        for w in words:
            if w[4] in ("Page", "Subtotals:", "Final") and w[1] > 650:
                footer_y = min(footer_y, w[1] - 12.0)
            if w[4] == "Land" and w[1] > 650:
                footer_y = min(footer_y, w[1] - 4.0)
            if w[4] == "Totals:" and w[1] > 650:
                footer_y = min(footer_y, w[1] - 12.0)

        body = [w for w in words if header_y_cutoff <= w[1] < footer_y]
        footer = [w for w in words if w[1] >= footer_y]
        ft = _parse_footer_totals(footer)
        if "final_totals" in ft:
            final_totals = ft["final_totals"]

        starts = _detect_account_starts(body)
        page_recs = []
        for idx, (sy, acct) in enumerate(starts):
            ey = starts[idx + 1][0] - 2.0 if idx + 1 < len(starts) else footer_y
            block = [w for w in body if sy - 3.0 <= w[1] < ey]
            rec = _parse_account_block(block, acct, pno + 1, sy)
            page_recs.append(rec)
            records.append(rec)

        if "page_totals" in ft:
            pt = ft["page_totals"]
            s_land = sum(r["land_value"] for r in page_recs)
            s_bldg = sum(r["building_value"] for r in page_recs)
            s_ex = sum(r["exempt_value"] for r in page_recs)
            s_tot = sum(r["total_value"] for r in page_recs)
            s_tax = round(sum(r["tax_amount"] for r in page_recs), 2)
            if (s_land, s_bldg, s_ex, s_tot) != (pt["land"], pt["building"], pt["exempt"], pt["total"]) or abs(s_tax - pt["tax"]) > 0.02:
                page_total_mismatches.append({
                    "page": pno + 1,
                    "expected": pt,
                    "got": {"land": s_land, "building": s_bldg, "exempt": s_ex, "total": s_tot, "tax": s_tax},
                    "n_accts": len(page_recs),
                })

    sum_land = sum(r["land_value"] for r in records)
    sum_bldg = sum(r["building_value"] for r in records)
    sum_ex = sum(r["exempt_value"] for r in records)
    sum_tot = sum(r["total_value"] for r in records)
    sum_tax = round(sum(r["tax_amount"] for r in records), 2)

    with_ml = sum(1 for r in records if r["map_lot"])
    unique_accts = len({r["account"] for r in records})

    return {
        "pdf": os.path.basename(pdf_path),
        "source_url": source_url,
        "tax_year": tax_year,
        "mil_rate": mil_rate,
        "pages": len(doc),
        "record_count": len(records),
        "unique_accounts": unique_accts,
        "with_map_lot": with_ml,
        "without_map_lot": len(records) - with_ml,
        "final_totals": final_totals,
        "computed_totals": {
            "land": sum_land,
            "building": sum_bldg,
            "exempt": sum_ex,
            "total": sum_tot,
            "tax": sum_tax,
        },
        "reconciled": (
            final_totals is not None
            and (sum_land, sum_bldg, sum_ex, sum_tot) == (
                final_totals["land"], final_totals["building"], final_totals["exempt"], final_totals["total"]
            )
            and abs(sum_tax - final_totals["tax"]) <= 0.05
        ),
        "page_total_mismatches": page_total_mismatches,
        "records": records,
    }


def _parse_account_block(block: list, acct: int, page: int, start_y: float) -> dict:
    # Top line (within 4 pt of start_y): account, owner1, land, building, exemption, assessment, tax
    top = [w for w in block if abs(w[1] - start_y) <= 4.0]
    rest = [w for w in block if w[1] > start_y + 4.0]

    # Columns by x center:
    #   Account: x1 <= 80
    #   Name/Addr: 80 <= x0 < 205 (or up to 220 for top line owner1)
    #   Land: 215 <= x1 <= 282
    #   Building: 295 <= x1 <= 362
    #   Exemption: 368 <= x1 <= 440
    #   Assessment: 445 <= x1 <= 518
    #   Tax: 520 <= x1
    def _col_val(ws, lo, hi, as_float=False):
        cands = [w[4] for w in ws if lo <= w[2] <= hi and re.match(r"^-?[\d,]+(?:\.\d{2})?$", w[4])]
        if not cands:
            return 0.0 if as_float else 0
        return _to_float(cands[-1]) if as_float else _to_int(cands[-1])

    land_val = _col_val(top, 210, 286)
    bldg_val = _col_val(top, 290, 366)
    ex_val = _col_val(top, 368, 443)
    tot_val = _col_val(top, 444, 520)
    tax_amt = _col_val(top, 520, 610, as_float=True)

    # Owner line 1: words on top line with 80 <= x0 < 220
    owner1 = " ".join(w[4] for w in sorted(top, key=lambda z: z[0]) if 80 <= w[0] < 220).strip()

    # In rest, separate left column (name/mailing/situs/maplot/deed: x0 < 206),
    # middle column (Acres: 205 <= x0 < 330), right column (exemptions/installments: x0 >= 330)
    left_words = [w for w in rest if w[0] < 206]
    mid_words = [w for w in rest if 206 <= w[0] < 330]
    right_words = [w for w in rest if w[0] >= 330]

    # Acres
    acres = None
    mid_lines = _cluster_lines(mid_words, y_tol=4.0)
    for _, ws in mid_lines:
        txt = " ".join(w[4] for w in ws)
        if "Acres" in txt:
            m = re.search(r"([\d,]+\.\d+)", txt)
            if m:
                acres = float(m.group(1).replace(",", ""))
                break

    # Exemptions & notes from right column
    exemptions = []
    stabilized = False
    for _, ws in _cluster_lines(right_words, y_tol=4.0):
        txt = " ".join(w[4] for w in ws).strip()
        if "Stabilized Tax Account" in txt:
            stabilized = True
        elif EXEMPTION_LINE_RE.match(txt):
            exemptions.append(txt)

    # Left column lines (skip empty/comma-only)
    left_lines = []
    for ly, ws in _cluster_lines(left_words, y_tol=4.0):
        txt = " ".join(w[4] for w in ws).strip()
        if txt and txt != ",":
            left_lines.append((ly, txt))

    # Extract map/lot, deed ref, sale date, city/st/zip, mailing, situs, co-owner
    map_lot_raw = None
    map_lot = None
    deed_refs = []
    sale_dates = []
    remaining = []
    for ly, txt in left_lines:
        # Check standalone map-lot line (maybe glued to tax amount like "2564.52R11-047")
        m_glued = re.search(r"([RU]0?\d{1,2}-[A-Z0-9]+(?:[.-][A-Z0-9]+)*)$", txt.replace(" ", ""), re.I)
        if m_glued and (parse_map_lot(m_glued.group(1)) is not None):
            cand = m_glued.group(1)
            if re.match(r"^[RU]0?\d{1,2}-\d", cand, re.I) and (
                len(txt) <= len(cand) + 12 and not re.search(r"\b(RD|ST|AVE|LN|DR|WAY|BLVD|CT|PL)\b", txt, re.I)
            ):
                if map_lot is None:
                    map_lot_raw = cand
                    map_lot = parse_map_lot(cand)
                continue
        # Also catch inline map-lot at end of street line (common in 2023 book: "583 STREAM RD R01-197.1")
        m_inline = re.search(r"\s+([RU]0?\d{1,2}-\d{1,4}[A-Z]?(?:[.-][A-Z0-9]+)*(?:\s*,\s*(?:[RU]0?\d{1,2}-)?\d{1,4}[A-Z]?(?:[.-][A-Z0-9]+)*)*)$", txt, re.I)
        if m_inline and map_lot is None:
            cand_full = m_inline.group(1).strip()
            first_cand = re.split(r"\s*,\s*", cand_full)[0].strip()
            ml_parsed = parse_map_lot(first_cand)
            if ml_parsed is not None:
                map_lot_raw = cand_full
                map_lot = ml_parsed
                stripped = txt[: m_inline.start()].strip()
                if stripped:
                    remaining.append((ly, stripped))
                continue
        # Deed / sale line
        if DEED_RE.search(txt):
            deed_refs.append(txt)
            for dm in SALE_DATE_RE.finditer(txt):
                sale_dates.append(dm.group(1))
            continue
        remaining.append((ly, txt))

    # Find city/state/zip line (separates mailing address from situs address)
    csz_idx = None
    owner_city = owner_state = owner_zip = None
    for i, (_, txt) in enumerate(remaining):
        m = CITY_ST_ZIP_RE.match(txt)
        if m and m.group(2).upper() in {
            "AL","AK","AZ","AR","CA","CO","CT","DE","FL","GA","HI","ID","IL","IN","IA","KS","KY","LA","ME","MD",
            "MA","MI","MN","MS","MO","MT","NE","NV","NH","NJ","NM","NY","NC","ND","OH","OK","OR","PA","RI","SC",
            "SD","TN","TX","UT","VT","VA","WA","WV","WI","WY","DC","PR",
        }:
            csz_idx = i
            owner_city, owner_state, owner_zip = m.group(1).strip(), m.group(2).upper(), m.group(3)
            break

    owner_lines = [owner1] if owner1 and owner1 != "," else []
    mailing_addr = None
    situs_addr = None
    if csz_idx is not None:
        pre = [t for _, t in remaining[:csz_idx]]
        post = [t for _, t in remaining[csz_idx + 1:]]
        # Last line before city/st/zip (or last 2 if street + unit/apt) is mailing street
        if pre:
            addr_start = max(0, len(pre) - 1)
            for k in range(len(pre)):
                t = pre[k]
                if re.match(r"^(?:\d+|P\.?O\.?\s*BOX|PO\s*BOX|RR\s+\d|HC\s+\d|RFD|BOX\s+\d)", t, re.I):
                    addr_start = k
                    break
            # Co-owner lines come before addr_start
            for t in pre[:addr_start]:
                owner_lines.append(t)
            mailing_addr = ", ".join(pre[addr_start:])
        if post:
            situs_addr = " ".join(post).strip()
    else:
        if remaining:
            # No US city/state/zip (could be foreign or blank)
            for _, t in remaining:
                if re.search(r"\b(RD|ROAD|ST|STREET|AVE|AVENUE|LN|LANE|DR|DRIVE|WAY|ROUTE|RT|HWY|MAIN)\b", t, re.I) and situs_addr is None:
                    situs_addr = t
                else:
                    owner_lines.append(t)

    # Convert earliest/most recent sale date (first date in deed string is usually most recent)
    sale_date_iso = None
    if sale_dates:
        mm, dd, yyyy = sale_dates[0].split("/")
        sale_date_iso = f"{yyyy}-{mm}-{dd}"

    return {
        "account": acct,
        "page": page,
        "map_lot_raw": map_lot_raw,
        "map_lot": map_lot,
        "parcelid": map_lot["parcelid"] if map_lot else None,
        "owner": " & ".join(owner_lines) if owner_lines else None,
        "mailing_addr": mailing_addr,
        "owner_city": owner_city,
        "owner_state": owner_state,
        "owner_zip": owner_zip,
        "situs_addr": situs_addr,
        "land_value": land_val,
        "building_value": bldg_val,
        "exempt_value": ex_val,
        "total_value": tot_val,
        "tax_amount": round(tax_amt, 2),
        "taxacres": acres,
        "exemptions": exemptions,
        "deed_ref": "; ".join(deed_refs) if deed_refs else None,
        "sale_date": sale_date_iso,
        "stabilized": stabilized,
    }


def main():
    C.ensure_dirs()
    jobs = [
        (C.COMMITMENT_2023_PDF, C.COMMITMENT_2023_URL, 2023, C.TAX_ROLL_2023_JSON),
        (C.COMMITMENT_2025_PDF, C.COMMITMENT_2025_URL, 2025, C.TAX_ROLL_2025_JSON),
        (C.COMMITMENT_2027_PDF, C.COMMITMENT_2027_URL, 2026, C.TAX_ROLL_2027_JSON),
    ]
    for pdf, url, yr, out_json in jobs:
        if not os.path.exists(pdf):
            print(f"SKIP missing {pdf}")
            continue
        res = parse_commitment_book(pdf, url, yr)
        with open(out_json, "w") as f:
            json.dump(res, f, indent=2)
        ft = res["final_totals"]
        ct = res["computed_totals"]
        print(
            f"{os.path.basename(pdf)}: recs={res['record_count']} (uniq={res['unique_accounts']}) "
            f"with_ml={res['with_map_lot']} no_ml={res['without_map_lot']} "
            f"reconciled={res['reconciled']} page_mismatches={len(res['page_total_mismatches'])}"
        )
        print(f"  computed={ct}")
        print(f"  final   ={ft}")
        if res["page_total_mismatches"]:
            for mm in res["page_total_mismatches"][:5]:
                print("  MISMATCH:", mm)
        by_map = Counter(r["map_lot"]["map_code"] for r in res["records"] if r["map_lot"])
        print("  by map:", dict(sorted(by_map.items())))


if __name__ == "__main__":
    main()
