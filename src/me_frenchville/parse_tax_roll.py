"""Parse Frenchville 2026 Real Estate Tax Commitment Book (TRIO PDF) using word coordinates."""
from __future__ import annotations
import json
import os
import re
import pymupdf
import config as C

# TRIO Real Estate Tax Commitment Book column layout (letter 612x792):
#   x ~ 35..80   : Account number (integer)
#   x ~ 80..225  : Owner / Mailing / Situs / Deed / Map-Lot
#   x ~ 225..285 : Land value (right-aligned)
#   x ~ 285..345 : Building value
#   x ~ 345..410 : Exemption value (+ code/label lines below)
#   x ~ 410..475 : Total assessment
#   x ~ 475..530 : Tax amount
#   x ~ 530..585 : Acres + 'Acres'

MAP_LOT_RE = re.compile(r"^(\d{2}A?)-(\d{3})(?:\s*([A-Z](?:-?\d+)?))?$")
MONEY_RE = re.compile(r"^[\d,]+(?:\.\d{2})?$")
INT_RE = re.compile(r"^\d[\d,]*$")
DEED_RE = re.compile(r"\bB\d+P\d+\b")
EXEMPT_LINE_RE = re.compile(r"^\d{2}\s+.+")


def _parse_int(s: str | None) -> int | None:
    if not s:
        return None
    s = s.replace(",", "").strip()
    if re.match(r"^-?\d+$", s):
        return int(s)
    return None


def _parse_float(s: str | None) -> float | None:
    if not s:
        return None
    s = s.replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def _group_rows(words: list[tuple], y_tol: float = 4.0) -> list[list[tuple]]:
    """Group PyMuPDF words into horizontal rows by y0 proximity."""
    ws = sorted(words, key=lambda w: (w[1], w[0]))
    rows: list[list[tuple]] = []
    for w in ws:
        if rows and abs(w[1] - rows[-1][0][1]) <= y_tol:
            rows[-1].append(w)
        else:
            rows.append([w])
    for r in rows:
        r.sort(key=lambda w: w[0])
    return rows


def parse_pdf(pdf_path: str = C.TAX_ROLL_PDF) -> dict:
    doc = pymupdf.open(pdf_path)
    records: list[dict] = []
    final_totals: dict | None = None

    for pno in range(len(doc)):
        pg = doc[pno]
        words = pg.get_text("words")
        rows = _group_rows(words, y_tol=3.5)

        # Capture Final Totals line on last page if present
        for i, r in enumerate(rows):
            txt = " ".join(w[4] for w in r)
            if "Final Totals:" in txt:
                nums = [w[4] for w in r if re.match(r"^\d[\d,]*(?:\.\d{2})?$", w[4])]
                if len(nums) >= 5:
                    final_totals = {
                        "land": _parse_int(nums[0]),
                        "building": _parse_int(nums[1]),
                        "exempt": _parse_int(nums[2]),
                        "total": _parse_int(nums[3]),
                        "tax": _parse_float(nums[4]),
                    }

        # Filter body rows (exclude header above y=65 and footer below y=710)
        # First detect column x boundaries dynamically from header row on page 1 if needed,
        # else use TRIO standard coordinates verified from page 1.
        body_words = [w for w in words if 63.0 <= w[1] <= 712.0]
        # Account start lines have an integer in x < 78 AND right-aligned Land/Building/Exemption/Assessment/Tax!
        # Find exact x of each anchor row by locating rows that contain a right-side money/tax token.
        b_rows = _group_rows(body_words, y_tol=3.5)
        anchors: list[tuple[float, list[tuple]]] = []
        for r in b_rows:
            has_acct = any(w[0] < 78 and re.match(r"^\d+$", w[4]) for w in r)
            # Check Land value column (x1 roughly 270..315) or Tax column (x1 roughly 505..540)
            has_vals = sum(1 for w in r if w[2] > 230 and MONEY_RE.match(w[4])) >= 3
            if has_acct and has_vals:
                anchors.append((r[0][1], r))

        # Partition all body words into account blocks by y0 relative to anchors
        for ai, (ay, arow) in enumerate(anchors):
            y_start = ay - 3.0
            y_end = (anchors[ai + 1][0] - 3.0) if ai + 1 < len(anchors) else 712.0
            blk_words = [w for w in body_words if y_start <= w[1] < y_end]
            blk_rows = _group_rows(blk_words, y_tol=3.5)

            # Parse anchor row columns using x-midpoints (TRIO layout)
            acct = None
            name_parts = []
            land = bldg = exempt = total = None
            tax = None
            acres = None
            for w in arow:
                xc = 0.5 * (w[0] + w[2])
                tok = w[4]
                if w[0] < 78 and re.match(r"^\d+$", tok) and acct is None:
                    acct = int(tok)
                elif 78 <= w[0] < 215:
                    name_parts.append(tok)
                elif 215 <= xc < 278 and INT_RE.match(tok):
                    land = _parse_int(tok)
                elif 278 <= xc < 358 and INT_RE.match(tok):
                    bldg = _parse_int(tok)
                elif 358 <= xc < 432 and INT_RE.match(tok):
                    exempt = _parse_int(tok)
                elif 432 <= xc < 514 and INT_RE.match(tok):
                    total = _parse_int(tok)
                elif xc >= 514 and MONEY_RE.match(tok):
                    tax = _parse_float(tok)

            if acct is None:
                continue

            # Parse remaining lines inside the block (left column x < 205, acres col 205..310, exemption col 310..480)
            left_lines: list[str] = []
            exemptions: list[str] = []
            for br in blk_rows:
                if abs(br[0][1] - ay) <= 3.5:
                    continue
                ltoks = [w[4] for w in br if w[0] < 205]
                atoks = [w[4] for w in br if 205 <= w[0] < 310]
                etoks = [w[4] for w in br if 310 <= w[0] < 480]
                if ltoks:
                    left_lines.append(" ".join(ltoks).strip())
                if atoks:
                    for t in atoks:
                        if re.match(r"^\d[\d,]*\.\d+$", t) and acres is None:
                            acres = _parse_float(t)
                if etoks:
                    et = " ".join(etoks).strip()
                    if et and et != "Acres":
                        exemptions.append(et)

            # Extract Map-Lot from last line matching MAP_LOT_RE
            map_lot_raw = None
            ml_idx = None
            for li in range(len(left_lines) - 1, -1, -1):
                if MAP_LOT_RE.match(left_lines[li]):
                    map_lot_raw = left_lines[li]
                    ml_idx = li
                    break
            pre_ml = left_lines[:ml_idx] if ml_idx is not None else list(left_lines)

            # Extract deed reference line if present
            deed_ref = None
            deed_idx = None
            for li in range(len(pre_ml) - 1, -1, -1):
                if DEED_RE.search(pre_ml[li]):
                    deed_ref = pre_ml[li]
                    deed_idx = li
                    break
            if deed_idx is not None:
                info_lines = pre_ml[:deed_idx]
            else:
                info_lines = pre_ml

            # First owner line is on anchor row; additional co-owner/trustee/street lines in info_lines.
            # Mailing city/state/zip usually matches 'ST 12345' or 'CANADA' or 'QC'/'NB' postal.
            owner_lines = [" ".join(name_parts).strip()]
            mailing_lines = []
            situs_addr = None
            city_st_idx = None
            for li, ln in enumerate(info_lines):
                if re.search(r"\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b|\b(?:NB|QC|ON)\s+[A-Z]\d[A-Z]\s*\d[A-Z]\d\b", ln):
                    city_st_idx = li
                    break
            if city_st_idx is not None:
                # Street line is right before city/state line (and sometimes PO Box / c/o line before it)
                addr_start = max(0, city_st_idx - 1)
                if addr_start > 0 and re.match(r"^(?:C/O|ATTN|PO BOX|P\.O\. BOX|\d+\s)", info_lines[addr_start - 1], re.I):
                    # Check if previous line looks like a street/PO line rather than co-owner name
                    if re.match(r"^(?:C/O|ATTN|PO BOX|P\.O\. BOX)", info_lines[addr_start - 1], re.I):
                        addr_start -= 1
                owner_lines.extend(info_lines[:addr_start])
                mailing_lines = info_lines[addr_start:city_st_idx + 1]
                rem = info_lines[city_st_idx + 1:]
                if rem:
                    situs_addr = " ".join(rem).strip()
            else:
                if info_lines:
                    owner_lines.extend(info_lines[:-1])
                    situs_addr = info_lines[-1]

            # Normalize map/lot/parcelid
            norm_map = norm_lot = parcelid = None
            if map_lot_raw:
                m = MAP_LOT_RE.match(map_lot_raw)
                if m:
                    mc, num_s, suff = m.group(1), m.group(2), (m.group(3) or "").strip()
                    norm_map = mc.lstrip("0") if mc != "08A" else "8A"
                    num = int(num_s)
                    if suff:
                        suff_clean = re.sub(r"\s+", "", suff)
                        norm_lot = f"{num} {suff_clean}"
                        parcelid = f"{mc}-{num:03d} {suff_clean}"
                    else:
                        norm_lot = str(num)
                        parcelid = f"{mc}-{num:03d}"

            records.append({
                "tax_account": acct,
                "owner": " ; ".join(x for x in owner_lines if x),
                "mailing_addr": ", ".join(x for x in mailing_lines if x) or None,
                "situs_addr": situs_addr,
                "land_value": land,
                "building_value": bldg,
                "exempt_value": exempt,
                "total_value": total,
                "tax_amount": tax,
                "taxacres": acres,
                "exemptions": exemptions or None,
                "deed_ref": deed_ref,
                "map_lot_raw": map_lot_raw,
                "map": norm_map,
                "lot": norm_lot,
                "parcelid": parcelid,
                "page": pno + 1,
            })

    doc.close()

    # Check sums against Final Totals!
    sums = {
        "land": sum(r["land_value"] or 0 for r in records),
        "building": sum(r["building_value"] or 0 for r in records),
        "exempt": sum(r["exempt_value"] or 0 for r in records),
        "total": sum(r["total_value"] or 0 for r in records),
        "tax": round(sum(r["tax_amount"] or 0.0 for r in records), 2),
        "acres": round(sum(r["taxacres"] or 0.0 for r in records), 2),
    }
    print(f"Parsed {len(records)} accounts from {pdf_path}")
    print("  Parsed sums :", sums)
    print("  Final totals:", final_totals)
    if final_totals:
        diffs = {k: round(sums[k] - final_totals[k], 2) for k in final_totals}
        print("  Diffs       :", diffs)

    with_ml = sum(1 for r in records if r["parcelid"])
    uniq_pid = len(set(r["parcelid"] for r in records if r["parcelid"]))
    print(f"  With Map-Lot: {with_ml}/{len(records)}, unique parcelids: {uniq_pid}")

    out = {
        "source_pdf": os.path.basename(pdf_path),
        "source_url": C.TAX_ROLL_URL,
        "account_count": len(records),
        "final_totals": final_totals,
        "parsed_sums": sums,
        "records": records,
    }
    os.makedirs(os.path.dirname(C.TAX_ROLL_JSON), exist_ok=True)
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    parse_pdf()
