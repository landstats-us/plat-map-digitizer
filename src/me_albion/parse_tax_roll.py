"""Parse and reconcile the 2026 Albion, ME TRIO Real Estate Tax Commitment Book.

Source: https://townofalbionmaine.com/images/2026/2026_Commitment_Book.pdf
Created 07/21/2026 (ActiveReports 11), 239 pages, mil rate 14.700.
Verifies parsed sums against printed Page Totals and Final Totals down to the cent.
"""
from __future__ import annotations
import json
import os
import re
from collections import Counter
import pymupdf
import config as C

# Map/Lot formats in Albion TRIO books:
#   004-005-2, 017-089, 006-029, 001-021-001, 001-029A, 006-059-1A, 016-001-1
MAP_LOT_RE = re.compile(
    r"^(\d{1,3})\s*-\s*([A-Z0-9]+(?:[.-][A-Z0-9]+)*)$",
    re.I,
)
DEED_RE = re.compile(r"\b(B\d+P\d+(?:\s+\d{2}/\d{2}/\d{4})?)\b", re.I)
SALE_DATE_RE = re.compile(r"\b(\d{2}/\d{2}/\d{4})\b")
CITY_ST_ZIP_RE = re.compile(r"^(.+?)\s+([A-Za-z]{2})\s+(\d{5}(?:-\d{4})?)$")
MONEY_RE = re.compile(r"^-?[\d,]+(?:\.\d{2})?$")
EXEMPTION_LINE_RE = re.compile(r"^(\d{1,2})\s+([A-Z][A-Z0-9 &/.,-]+)$")
US_STATES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL", "IN",
    "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV",
    "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN",
    "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "DC", "PR",
}


def normalize_lot_id(lot_raw: str) -> str:
    """Strip leading zeros from numeric segments while preserving letter suffixes."""
    parts = []
    for p in lot_raw.upper().strip().split("-"):
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        if m:
            parts.append(f"{m.group(1)}{m.group(2)}")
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
    mnum = int(m.group(1))
    if not (1 <= mnum <= 17):
        return None
    rest = m.group(2).replace(".", "-")
    # Guard against street numbers/zip codes like "4910-..." or weird strings
    if not re.match(r"^\d{1,3}[A-Z]?(?:-[A-Z0-9]+)*$", rest):
        return None
    map_code = f"{mnum:02d}"
    lot_norm = normalize_lot_id(rest)
    segs = lot_norm.split("-")
    base_lot = segs[0]
    canonical_key = f"{map_code}-{lot_norm}"
    return {
        "map_code": map_code,
        "map_int": mnum,
        "lot_raw": m.group(2),
        "lot": lot_norm,
        "base_lot": base_lot,
        "canonical_key": canonical_key,
        "parcelid": f"M{map_code}-{lot_norm}",
        "raw": raw.strip(),
    }


def _to_int(s: str) -> int:
    return int(s.replace(",", "").strip())


def _to_float(s: str) -> float:
    return float(s.replace(",", "").strip())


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
    out = {}
    for _, ws in _cluster_lines(footer_words, y_tol=4.0):
        txt = " ".join(w[4] for w in ws)
        if txt.startswith("Page Totals:"):
            nums = [w[4] for w in ws if MONEY_RE.match(w[4])]
            if len(nums) == 5:
                out["page_totals"] = {
                    "land": _to_int(nums[0]),
                    "building": _to_int(nums[1]),
                    "exempt": _to_int(nums[2]),
                    "total": _to_int(nums[3]),
                    "tax": round(_to_float(nums[4]), 2),
                }
        elif txt.startswith("Final Totals:"):
            nums = [w[4] for w in ws if MONEY_RE.match(w[4])]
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
    starts = []
    for w in body_words:
        x0, y0, x1, y1, txt = w[0], w[1], w[2], w[3], w[4]
        if x1 <= 80.5 and x0 >= 30.0 and re.match(r"^\d{1,5}$", txt):
            starts.append((y0, int(txt)))
    starts.sort()
    return starts


def _parse_account_block(block: list, acct: int, page: int, start_y: float) -> dict:
    top = [w for w in block if abs(w[1] - start_y) <= 4.0]
    rest = [w for w in block if w[1] > start_y + 4.0]

    def _col_val(ws, lo, hi, as_float=False):
        cands = [w[4] for w in ws if lo <= w[2] <= hi and MONEY_RE.match(w[4])]
        if not cands:
            return 0.0 if as_float else 0
        return _to_float(cands[-1]) if as_float else _to_int(cands[-1])

    land_val = _col_val(top, 210, 286)
    bldg_val = _col_val(top, 290, 366)
    ex_val = _col_val(top, 368, 443)
    tot_val = _col_val(top, 444, 520)
    tax_amt = _col_val(top, 520, 610, as_float=True)

    owner1 = " ".join(w[4] for w in sorted(top, key=lambda z: z[0]) if 80 <= w[0] < 220).strip()

    left_words = [w for w in rest if w[0] < 206]
    mid_words = [w for w in rest if 206 <= w[0] < 330]
    right_words = [w for w in rest if w[0] >= 330]

    # Deed refs may extend into mid column (x=82..300)
    full_lines = _cluster_lines(rest, y_tol=4.0)

    acres = None
    for _, ws in _cluster_lines(mid_words, y_tol=4.0):
        txt = " ".join(w[4] for w in ws)
        if "Acres" in txt:
            m = re.search(r"([\d,]+\.\d+)", txt)
            if m:
                acres = float(m.group(1).replace(",", ""))
                break

    exemptions = []
    for _, ws in _cluster_lines(right_words, y_tol=4.0):
        txt = " ".join(w[4] for w in ws).strip()
        if EXEMPTION_LINE_RE.match(txt):
            exemptions.append(txt)

    deed_refs = []
    sale_dates = []
    for _, ws in full_lines:
        txt = " ".join(w[4] for w in ws if w[0] < 320).strip()
        if DEED_RE.search(txt):
            deed_refs.append(txt)
            for dm in SALE_DATE_RE.finditer(txt):
                sale_dates.append(dm.group(1))

    left_lines = []
    for ly, ws in _cluster_lines(left_words, y_tol=4.0):
        txt = " ".join(w[4] for w in ws).strip()
        if txt and txt != ",":
            left_lines.append((ly, txt))

    map_lot_raw = None
    map_lot = None
    all_map_lots = []
    is_on_leased = False
    remaining = []
    for ly, txt in left_lines:
        if DEED_RE.search(txt):
            continue
        # Multi-lot / inline / "ON" map-lot strings (e.g. "004-005-2", "017-094,095,096",
        # "18 MAIN STREET 017-094,095,096", "924 CHINA ROAD 003-120-\"ON\"")
        if map_lot is None:
            m_ml = re.search(
                r"(?:^|\s)(\d{3}-\d{1,3}[A-Z]?(?:[.-][A-Z0-9]+)*(?:\s*-\s*\"?ON\"?)?(?:\s*[,&]\s*(?:\d{3}-)?\d{1,3}[A-Z]?(?:[.-][A-Z0-9]+)*)*)(?:\s+\"?ON\"?)?$",
                txt,
                re.I,
            )
            if m_ml:
                ml_str = m_ml.group(0).strip()
                if re.search(r'"?ON"?$', ml_str, re.I):
                    is_on_leased = True
                core = re.sub(r'[-\s]*"?ON"?$', "", ml_str, flags=re.I).strip()
                parts = [p.strip() for p in re.split(r"[,&]", core) if p.strip()]
                parsed_list = []
                cur_map = None
                for p in parts:
                    if re.match(r"^\d{3}-", p):
                        mp = parse_map_lot(p)
                        if mp:
                            cur_map = mp["map_code"]
                            parsed_list.append(mp)
                    elif cur_map and re.match(r"^\d{1,3}[A-Z]?(?:[.-][A-Z0-9]+)*$", p, re.I):
                        mp = parse_map_lot(f"{cur_map}-{p}")
                        if mp:
                            parsed_list.append(mp)
                if parsed_list:
                    map_lot_raw = ml_str
                    map_lot = parsed_list[0]
                    all_map_lots = parsed_list
                    prefix = txt[: m_ml.start()].strip()
                    if prefix:
                        remaining.append((ly, prefix))
                    continue
        remaining.append((ly, txt))

    csz_idx = None
    owner_city = owner_state = owner_zip = None
    for i, (_, txt) in enumerate(remaining):
        m = CITY_ST_ZIP_RE.match(txt)
        if m and m.group(2).upper() in US_STATES:
            csz_idx = i
            owner_city, owner_state, owner_zip = m.group(1).strip(), m.group(2).upper(), m.group(3)
            break

    owner_lines = [owner1] if owner1 and owner1 != "," else []
    mailing_addr = None
    situs_addr = None
    if csz_idx is not None:
        pre = [t for _, t in remaining[:csz_idx]]
        post = [t for _, t in remaining[csz_idx + 1:]]
        if pre:
            addr_start = max(0, len(pre) - 1)
            for k, t in enumerate(pre):
                if re.match(r"^(?:\d+|P\.?O\.?\s*BOX|PO\s*BOX|RR\s+\d|HC\s+\d|RFD|BOX\s+\d|C/O\b)", t, re.I):
                    # Don't confuse leading digits in company name like "227 BESSEY RIDGE ROAD, LLC" if another street follows
                    if k < len(pre) - 1 and re.match(r"^(?:\d+|P\.?O\.?\s*BOX|PO\s*BOX|RR\s+\d)", pre[k + 1], re.I):
                        continue
                    addr_start = k
                    break
            for t in pre[:addr_start]:
                owner_lines.append(t)
            mailing_addr = ", ".join(pre[addr_start:])
        if post:
            situs_addr = " ".join(post).strip()
    else:
        for _, t in remaining:
            if re.search(r"\b(RD|ROAD|ST|STREET|AVE|AVENUE|LN|LANE|DR|DRIVE|WAY|ROUTE|RT|HWY|MAIN|ED)\b", t, re.I) and situs_addr is None:
                situs_addr = t
            else:
                owner_lines.append(t)

    # Clean owner name joining wrapped line like "227 BESSEY RIDGE ROAD," + "LLC"
    owner = " ".join(owner_lines) if owner_lines else None
    if owner:
        owner = re.sub(r"\s+", " ", owner).strip()

    sale_date_iso = None
    if sale_dates:
        mm, dd, yyyy = sale_dates[0].split("/")
        sale_date_iso = f"{yyyy}-{mm}-{dd}"

    return {
        "account": acct,
        "page": page,
        "map_lot_raw": map_lot_raw,
        "map_lot": map_lot,
        "all_canonical_keys": [mp["canonical_key"] for mp in all_map_lots],
        "is_on_leased": is_on_leased,
        "map": map_lot["map_code"] if map_lot else None,
        "lot": map_lot["lot"] if map_lot else None,
        "canonical_key": map_lot["canonical_key"] if map_lot else None,
        "parcelid": map_lot["parcelid"] if map_lot else None,
        "owner": owner,
        "mailing_addr": ", ".join(x for x in [mailing_addr, f"{owner_city} {owner_state} {owner_zip}" if owner_city else None] if x) or None,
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
    }


def parse_commitment_book(pdf_path: str, source_url: str, tax_year: int = 2026) -> dict:
    doc = pymupdf.open(pdf_path)
    records = []
    page_total_mismatches = []
    final_totals = None
    mil_rate = None
    header_y_cutoff = 71.0

    for w in doc[0].get_text("words"):
        if w[4] == "Account" and w[1] < 80:
            header_y_cutoff = w[3] + 1.0
        if re.match(r"^\d{2}\.\d{3}$", w[4]) and w[1] < 60:
            mil_rate = float(w[4])

    for pno in range(len(doc)):
        pg = doc[pno]
        words = pg.get_text("words")
        footer_y = pg.rect.height - 20.0
        for w in words:
            if w[4] in ("Page", "Subtotals:", "Final", "Totals:") and w[1] > 650:
                footer_y = min(footer_y, w[1] - 12.0)
            if w[4] == "Land" and w[1] > 650:
                footer_y = min(footer_y, w[1] - 4.0)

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
    with_ml = sum(1 for r in records if r["canonical_key"])

    reconciled = (
        final_totals is not None
        and (sum_land, sum_bldg, sum_ex, sum_tot) == (
            final_totals["land"], final_totals["building"], final_totals["exempt"], final_totals["total"]
        )
        and abs(sum_tax - final_totals["tax"]) <= 0.05
    )

    return {
        "pdf": os.path.basename(pdf_path),
        "source_url": source_url,
        "tax_year": tax_year,
        "mil_rate": mil_rate,
        "pages": len(doc),
        "n_accounts": len(records),
        "unique_accounts": len({r["account"] for r in records}),
        "with_map_lot": with_ml,
        "without_map_lot": len(records) - with_ml,
        "expected_totals": {
            "land": final_totals["land"],
            "building": final_totals["building"],
            "exempt": final_totals["exempt"],
            "assessment": final_totals["total"],
            "tax": final_totals["tax"],
        } if final_totals else None,
        "computed_totals": {
            "land": sum_land,
            "building": sum_bldg,
            "exempt": sum_ex,
            "assessment": sum_tot,
            "tax": sum_tax,
        },
        "reconciled": reconciled,
        "page_total_mismatches": page_total_mismatches,
        "records": records,
    }


def main():
    C.ensure_dirs()
    res = parse_commitment_book(C.COMMITMENT_PDF, C.COMMITMENT_URL, 2026)
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(res, f, indent=2)
    print(
        f"2026_Commitment_Book.pdf: n={res['n_accounts']} uniq={res['unique_accounts']} "
        f"with_ml={res['with_map_lot']} no_ml={res['without_map_lot']} "
        f"reconciled={res['reconciled']} page_mismatches={len(res['page_total_mismatches'])}"
    )
    print("  computed:", res["computed_totals"])
    print("  expected:", res["expected_totals"])
    by_map = Counter(r["map"] for r in res["records"] if r["map"])
    print("  by map:", dict(sorted(by_map.items())))
    if res["page_total_mismatches"]:
        for mm in res["page_total_mismatches"][:5]:
            print("  MISMATCH:", mm)
    no_ml = [r for r in res["records"] if not r["canonical_key"]]
    print(f"  no map/lot accounts ({len(no_ml)}):")
    for r in no_ml[:20]:
        print(f"    acct={r['account']} val=${r['total_value']:,} owner={r['owner']} situs={r['situs_addr']}")


if __name__ == "__main__":
    main()
