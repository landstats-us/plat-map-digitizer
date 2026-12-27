"""Parse Parsonsfield, ME 2026 Real Estate Tax Commitment Book PDF (TRIO format).

Source: https://www.parsonsfield.org/DocumentCenter/View/1736/Real-Estate-Commitment-Book-2026
Cached: data/parsonsfield/reference/re_commitment_2026.pdf (339 pages, 09/29/2026, mil rate 17.600)

Uses horizontal divider lines (x0=36, x1=571.5) to split each page into exact
account blocks, reconciles every page's Land/Building/Exempt/Total/Tax against
Page Totals and the document's Final Totals, and writes:
  data/parsonsfield/reference/tax_roll_2026.json
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict

import pymupdf

import config as C

TAX_YEAR = 2026
MIL_RATE = 17.600
TAX_ROLL_URL = "https://www.parsonsfield.org/DocumentCenter/View/1736/Real-Estate-Commitment-Book-2026"
PDF_PATH = os.path.join(C.REF_DIR, "re_commitment_2026.pdf")
OUT_JSON = os.path.join(C.REF_DIR, "tax_roll_2026.json")

MAP_LOT_RE = re.compile(r"^([RU]\d{2})-(\d{3}[A-Z0-9.\-]*)$")
DEED_RE = re.compile(r"\b(B\d+P\d+)\b")
DATE_RE = re.compile(r"\b(\d{2}/\d{2}/\d{4})\b")
CITY_ST_RE = re.compile(r"^(.+?)\s+([A-Z]{2})(?:\s+(\d{5}(?:-\d{4})?))?$")
ZIP_RE = re.compile(r"^\d{5}(?:-\d{4})?$")
NUM_RE = re.compile(r"^[\d,]+(?:\.\d{2})?$")
INT_RE = re.compile(r"^[\d,]+$")


def _pnum(s: str) -> float:
    return float(s.replace(",", ""))


def _pint(s: str) -> int:
    return int(s.replace(",", ""))


def normalize_map_lot(raw: str) -> tuple[str, str, str]:
    """Return (map_code, lot_norm, parcelid), e.g. ('R01', '001-001', 'R01-001-001')
    and also keep sheet alias ('R1'). Wait: Parsonsfield uses R01-001-001 natively."""
    s = raw.strip().upper()
    m = MAP_LOT_RE.match(s)
    if not m:
        return "", s, s
    mp, lot = m.group(1), m.group(2)
    return mp, lot, f"{mp}-{lot}"


def _group_lines(words, y_tol=2.5):
    rows = []
    for w in sorted(words, key=lambda x: (x[1], x[0])):
        if rows and abs(w[1] - rows[-1][0]) <= y_tol:
            rows[-1][1].append(w)
        else:
            rows.append([w[1], [w]])
    for r in rows:
        r[1].sort(key=lambda x: x[0])
    return rows


def parse_block(page_no: int, words):
    """Parse one account block (words between two horizontal rule lines)."""
    # Split columns by x0
    left_words = [w for w in words if w[0] < 205]
    mid_words = [w for w in words if 205 <= w[0] < 580]

    # Top row (smallest y in block) holds account, land, building, exempt, total, tax
    top_y = min(w[1] for w in words)
    top_words = sorted([w for w in words if abs(w[1] - top_y) <= 3.0], key=lambda x: x[0])

    def pick_num(lo, hi, is_float=False):
        hits = [w[4] for w in top_words if lo <= w[0] <= hi and NUM_RE.match(w[4])]
        if not hits:
            return 0.0 if is_float else 0
        return _pnum(hits[-1]) if is_float else _pint(hits[-1])

    acct_hits = [w[4] for w in top_words if 40 <= w[0] < 80 and re.fullmatch(r"\d+", w[4])]
    if not acct_hits:
        return None
    tax_account = int(acct_hits[0])
    land_value = pick_num(205, 275)
    building_value = pick_num(290, 355)
    exempt_value = pick_num(370, 435)
    total_value = pick_num(445, 515)
    tax_amount = pick_num(520, 585, is_float=True)

    # Acres and tree growth in x in [205, 360], y > top_y + 3
    acres = None
    tree_growth = {}
    for y, ws in _group_lines([w for w in mid_words if w[1] > top_y + 3 and w[0] < 355]):
        line = " ".join(w[4] for w in ws)
        if line.startswith("Acres"):
            nums = [w[4] for w in ws if re.fullmatch(r"\d+(?:\.\d+)?", w[4])]
            if nums:
                acres = float(nums[0])
        elif line.startswith(("Soft:", "Mixed:", "Hard:")):
            k = line.split(":")[0].lower()
            nums = [w[4] for w in ws if re.fullmatch(r"[\d,]+(?:\.\d+)?", w[4])]
            if nums:
                tree_growth[k] = {
                    "acres": float(nums[0]),
                    "value": _pint(nums[1]) if len(nums) > 1 else 0,
                }

    # Exemptions in x in [355, 450], y > top_y + 3
    exemptions = []
    for y, ws in _group_lines([w for w in mid_words if w[1] > top_y + 3 and 353 <= w[0] <= 460]):
        txt = " ".join(w[4] for w in ws).strip()
        if txt:
            exemptions.append(txt)

    # Left column: x >= 78 (name, mailing, situs, map/lot, deed)
    # Note: deed can extend up to x~260 on the bottom line of the block!
    # So find map/lot first, and grab all deed tokens at or below map/lot y.
    name_lines_all = _group_lines([w for w in left_words if w[0] >= 78])
    map_lot_raw = None
    ml_idx = None
    for i, (y, ws) in enumerate(name_lines_all):
        line = " ".join(w[4] for w in ws).strip()
        if MAP_LOT_RE.match(line):
            map_lot_raw = line
            ml_idx = i
            break
    if map_lot_raw is None:
        # fallback: search tokens
        for i, (y, ws) in enumerate(name_lines_all):
            for w in ws:
                if MAP_LOT_RE.match(w[4]):
                    map_lot_raw = w[4]
                    ml_idx = i
                    break
            if map_lot_raw:
                break

    ml_y = name_lines_all[ml_idx][0] if ml_idx is not None else 9999.0
    # Deed lines are below map/lot (can extend right across x up to 500)
    deed_words = [w for w in words if w[1] > ml_y + 3 and w[0] >= 78]
    deed_text = " ".join(w[4] for w in sorted(deed_words, key=lambda x: (x[1], x[0]))).strip()
    deeds = DEED_RE.findall(deed_text)
    dates = DATE_RE.findall(deed_text)
    deed_ref = deeds[0] if deeds else None
    book = page = None
    if deed_ref:
        dm = re.match(r"B(\d+)P(\d+)", deed_ref)
        if dm:
            book, page = dm.group(1), dm.group(2)
    sale_date = dates[0] if dates else None

    # Pre-map/lot lines: owner lines, mailing address, situs address
    pre_lines = []
    for y, ws in (name_lines_all[:ml_idx] if ml_idx is not None else name_lines_all):
        pre_lines.append((y, " ".join(w[4] for w in ws).strip()))

    # In TRIO, situs is the line right above map/lot (after the mailing city/state/zip!).
    # Only peel off a mailing line if it is city/state/zip, PO box, etc.; never put
    # city/state/zip inside situs_addr.
    US_STATES = {
        "ME", "NH", "VT", "MA", "RI", "CT", "NY", "NJ", "PA", "DE", "MD", "DC", "VA",
        "WV", "NC", "SC", "GA", "FL", "OH", "MI", "IN", "IL", "WI", "MN", "IA", "MO",
        "ND", "SD", "NE", "KS", "KY", "TN", "AL", "MS", "AR", "LA", "OK", "TX", "MT",
        "WY", "CO", "NM", "AZ", "UT", "NV", "ID", "WA", "OR", "CA", "AK", "HI", "PR",
        "AE", "AP", "AA",
        "AB", "BC", "MB", "NB", "NL", "NS", "NT", "NU", "ON", "PE", "QC", "SK", "YT",
    }
    # Merge wrapped ZIP+4 lines like "PARSONSFIELD ME 04047-" + "6413"
    merged_pre = []
    for y, t in pre_lines:
        if not t:
            continue
        if merged_pre and re.search(r"\b\d{5}-$", merged_pre[-1][1]) and re.fullmatch(r"\d{4}", t):
            merged_pre[-1] = (merged_pre[-1][0], merged_pre[-1][1] + t)
        else:
            merged_pre.append((y, t))
    pre_lines = merged_pre
    texts_all = [t for _, t in pre_lines]
    owner_city = owner_state = owner_zip = None
    city_idx = None
    for i, t in enumerate(texts_all):
        m = CITY_ST_RE.match(t)
        if m and i >= 1 and m.group(2) in US_STATES:
            owner_city = m.group(1).strip()
            owner_state = m.group(2)
            owner_zip = m.group(3)
            city_idx = i
            break
    # Also handle city/state/zip line where state is preceded by comma or multiple spaces
    if city_idx is None:
        for i, t in enumerate(texts_all):
            m = re.match(r"^(.+?)[,\s]+([A-Z]{2})\s+(\d{5}(?:-\d{4})?)$", t)
            if m and i >= 1 and m.group(2) in US_STATES:
                owner_city = m.group(1).strip()
                owner_state = m.group(2)
                owner_zip = m.group(3)
                city_idx = i
                break

    situs_addr = None
    addr_owner_texts = texts_all
    if ml_idx is not None and len(pre_lines) >= 2:
        last_y, last_t = pre_lines[-1]
        prev_y = pre_lines[-2][0]
        is_zip = bool(ZIP_RE.match(last_t))
        is_city = (city_idx == len(pre_lines) - 1) or (city_idx == len(pre_lines) - 2 and is_zip)
        is_po = bool(re.match(r"^(?:PO\s*BOX|P\.?\s*O\.?\s*BOX)\b", last_t, re.I))
        after_city = (city_idx is not None and len(pre_lines) - 1 > city_idx + (1 if (city_idx + 1 < len(pre_lines) and ZIP_RE.match(pre_lines[city_idx + 1][1])) else 0))
        if not is_zip and not is_city and not is_po and (after_city or (last_y - prev_y >= 18.0 and (ml_y - last_y) <= 14.0)):
            situs_addr = last_t
            addr_owner_texts = texts_all[:-1]

    texts = addr_owner_texts
    city_idx = None
    for i, t in enumerate(texts):
        m = CITY_ST_RE.match(t)
        if m and i >= 1 and m.group(2) in US_STATES:
            owner_city = m.group(1).strip()
            owner_state = m.group(2)
            owner_zip = m.group(3)
            city_idx = i
            break

    mailing_parts = []
    owner_parts = []
    if city_idx is not None:
        used = {city_idx}
        if not owner_zip and city_idx + 1 < len(texts) and ZIP_RE.match(texts[city_idx + 1]):
            owner_zip = texts[city_idx + 1]
            used.add(city_idx + 1)
        after = [texts[j] for j in range(city_idx + 1, len(texts)) if j not in used]
        before = texts[:city_idx]
        addr_start = None
        for j, t in enumerate(before):
            if j == 0:
                continue
            if re.match(r"^(?:C/?O\b|\d+\s|PO\s*BOX|P\.?\s*O\.?\s*BOX|RR\s*\d|HC\s*\d|CMR\s+\d|BOX\s+\d|APT\b|UNIT\b)", t, re.I):
                addr_start = j
                break
        if addr_start is not None:
            owner_parts = before[:addr_start]
            mailing_parts = before[addr_start:] + after
        else:
            owner_parts = before
            mailing_parts = after
    else:
        owner_parts = texts[:1]
        mailing_parts = texts[1:]

    clean_owner = []
    co_lines = []
    in_co = False
    for t in owner_parts:
        if re.match(r"^C/?O\b", t, re.I) or ("TRUSTEE" in t.upper() and clean_owner and "TRUST" in " ".join(clean_owner).upper()):
            in_co = True
        if in_co:
            co_lines.append(t)
        else:
            clean_owner.append(t)
    if not clean_owner:
        clean_owner = owner_parts
        co_lines = []
    # Join wrapped owner lines with space unless it looks like a separate co-owner line
    owner = clean_owner[0].strip() if clean_owner else ""
    for part in clean_owner[1:]:
        p = part.strip()
        if not p:
            continue
        if ("," in owner and "," in p) or re.match(r"^[A-Z]+,\s*[A-Z]", p):
            owner = f"{owner}; {p}"
        elif owner.endswith("-"):
            owner = f"{owner}{p}"
        else:
            owner = f"{owner} {p}"
    mailing_addr = ", ".join(co_lines + mailing_parts).strip() or None

    mp, lot, parcelid = normalize_map_lot(map_lot_raw or "")
    return {
        "tax_account": tax_account,
        "map_lot_raw": map_lot_raw,
        "map": mp,
        "lot": lot,
        "parcelid": parcelid,
        "sheet": mp.replace("R0", "R").replace("U0", "U") if mp else None,
        "owner": owner,
        "mailing_addr": mailing_addr,
        "owner_city": owner_city,
        "owner_state": owner_state,
        "owner_zip": owner_zip,
        "situs_addr": situs_addr,
        "taxacres": acres,
        "land_value": land_value,
        "building_value": building_value,
        "exempt_value": exempt_value,
        "total_value": total_value,
        "tax_amount": tax_amount,
        "exemptions": exemptions,
        "tree_growth": tree_growth or None,
        "deed_ref": deed_ref,
        "book": book,
        "page": page,
        "sale_date": sale_date,
        "deed_text_raw": deed_text or None,
        "pdf_page": page_no,
    }


def parse_all():
    doc = pymupdf.open(PDF_PATH)
    records = []
    page_mismatches = []
    final_totals = None

    for pno, page in enumerate(doc):
        words = page.get_text("words")
        # Horizontal rules spanning the table width
        hlines = sorted({
            round(d["rect"].y0, 2)
            for d in page.get_drawings()
            if abs(d["rect"].y1 - d["rect"].y0) < 1.0 and (d["rect"].x1 - d["rect"].x0) > 400
        })
        # Extract Page Totals & Final Totals from below last hline
        footer_y = hlines[-1] if hlines else 720.0
        pt_nums = None
        for y, ws in _group_lines([w for w in words if w[1] >= footer_y - 1]):
            line = " ".join(w[4] for w in ws)
            nums = [w[4] for w in ws if NUM_RE.match(w[4])]
            if "Page Totals:" in line and len(nums) == 5:
                pt_nums = [_pnum(n) for n in nums]
            if "Final Totals:" in line and len(nums) == 5:
                final_totals = [_pnum(n) for n in nums]

        page_recs = []
        for i in range(len(hlines) - 1):
            y0, y1 = hlines[i], hlines[i + 1]
            if y1 - y0 < 30:
                continue
            bw = [w for w in words if y0 - 0.5 <= w[1] < y1 - 0.5]
            if not bw:
                continue
            rec = parse_block(pno + 1, bw)
            if rec:
                page_recs.append(rec)

        if pt_nums is not None:
            got = [
                sum(r["land_value"] for r in page_recs),
                sum(r["building_value"] for r in page_recs),
                sum(r["exempt_value"] for r in page_recs),
                sum(r["total_value"] for r in page_recs),
                round(sum(r["tax_amount"] for r in page_recs), 2),
            ]
            if got != [int(pt_nums[0]), int(pt_nums[1]), int(pt_nums[2]), int(pt_nums[3]), round(pt_nums[4], 2)]:
                page_mismatches.append((pno + 1, pt_nums, got, len(page_recs)))
        records.extend(page_recs)

    doc.close()

    # Check grand total reconciliation
    sums = {
        "land_value": sum(r["land_value"] for r in records),
        "building_value": sum(r["building_value"] for r in records),
        "exempt_value": sum(r["exempt_value"] for r in records),
        "total_value": sum(r["total_value"] for r in records),
        "tax_amount": round(sum(r["tax_amount"] for r in records), 2),
        "taxacres": round(sum(r["taxacres"] or 0.0 for r in records), 2),
    }
    expected = {
        "land_value": int(final_totals[0]),
        "building_value": int(final_totals[1]),
        "exempt_value": int(final_totals[2]),
        "total_value": int(final_totals[3]),
        "tax_amount": round(final_totals[4], 2),
    }
    ok = all(sums[k] == expected[k] for k in expected)
    missing_ml = sum(1 for r in records if not r["map_lot_raw"])
    dup_ml = {k: v for k, v in Counter(r["parcelid"] for r in records).items() if v > 1}
    dup_acct = {k: v for k, v in Counter(r["tax_account"] for r in records).items() if v > 1}
    bad_arith = [
        r["tax_account"] for r in records
        if r["land_value"] + r["building_value"] - r["exempt_value"] != r["total_value"]
    ]
    bad_tax = [
        r["tax_account"] for r in records
        if abs(r["total_value"] * MIL_RATE / 1000.0 - r["tax_amount"]) > 0.02
    ]

    summary = {
        "tax_year": TAX_YEAR,
        "mil_rate": MIL_RATE,
        "source_url": TAX_ROLL_URL,
        "pdf_pages": 339,
        "n_accounts": len(records),
        "n_unique_accounts": len(set(r["tax_account"] for r in records)),
        "n_unique_parcelids": len(set(r["parcelid"] for r in records)),
        "missing_map_lot": missing_ml,
        "duplicate_parcelids": dup_ml,
        "duplicate_accounts": dup_acct,
        "page_mismatches": len(page_mismatches),
        "bad_value_arithmetic": len(bad_arith),
        "bad_tax_arithmetic": len(bad_tax),
        "computed_totals": sums,
        "final_totals_pdf": expected,
        "reconciled": ok and len(page_mismatches) == 0 and len(bad_arith) == 0,
        "by_sheet": dict(sorted(Counter(r["sheet"] or "UNKNOWN" for r in records).items())),
    }
    out = {"summary": summary, "records": records}
    json.dump(out, open(OUT_JSON, "w"), indent=2)
    print(json.dumps(summary, indent=2))
    if page_mismatches:
        print("First 5 page mismatches:", page_mismatches[:5])
    if bad_tax:
        print("Bad tax accts:", bad_tax[:10])
    # Sanity print a few parsed records
    for r in records[:3] + [r for r in records if r["tax_account"] in (950, 765, 1303)]:
        print("  SAMPLE:", {k: r[k] for k in ("tax_account", "parcelid", "owner", "mailing_addr", "owner_city", "owner_state", "owner_zip", "situs_addr", "taxacres", "total_value", "exemptions", "deed_ref", "sale_date")})
    assert summary["reconciled"], "RECONCILIATION FAILED!"


if __name__ == "__main__":
    parse_all()
