"""Parse the 2026 Orient, ME Real Estate Tax Commitment Book (Trio PDF format)."""
from __future__ import annotations
import json
import os
import re
from collections import defaultdict
from typing import Dict, List, Tuple
import pymupdf
import config as C
from geo_utils import normalize_map_lot


MONEY_RE = re.compile(r"^-?[\d,]+\.\d{2}$")
INT_RE = re.compile(r"^-?[\d,]+$")
MAP_LOT_LINE_RE = re.compile(r"^(\d{3})-(.+)$")
EXEMPTION_RE = re.compile(r"^\d{2}\s+[A-Za-z]")
DEED_RE = re.compile(r"^B\d+P\d+")
ZIP_LINE_RE = re.compile(r"\b[A-Z]{2}\s+\d{5}(?:-\d{4})?$")


def expand_map_lots(raw: str) -> List[Tuple[str, str, str]]:
    """Expand Trio Map/Lot strings like '006-013,016 & 022' or '005-014-A'."""
    s = raw.strip().upper()
    s = s.replace("&", ",")
    parts = [p.strip() for p in s.split(",") if p.strip()]
    out = []
    cur_map = None
    for p in parts:
        m = re.match(r"^(\d{1,3})-([0-9]+[A-Z0-9\-]*)$", p)
        if m:
            cur_map = m.group(1)
            out.append(normalize_map_lot(cur_map, m.group(2)))
        elif cur_map and re.match(r"^[0-9]+[A-Z0-9\-]*$", p):
            out.append(normalize_map_lot(cur_map, p))
        else:
            # Handle trailing junk safely
            m2 = re.match(r"^(\d{1,3})-([0-9A-Z\-]+)", p)
            if m2:
                cur_map = m2.group(1)
                out.append(normalize_map_lot(cur_map, m2.group(2)))
    return out


def _group_rows(words, y_tol=3.0):
    """Group PDF words into visual rows sorted top-to-bottom, left-to-right."""
    words_sorted = sorted(words, key=lambda w: (w[1], w[0]))
    rows = []
    for w in words_sorted:
        yc = 0.5 * (w[1] + w[3])
        if rows and abs(yc - rows[-1][0]) <= y_tol:
            rows[-1][1].append(w)
        else:
            rows.append([yc, [w]])
    for r in rows:
        r[1].sort(key=lambda w: w[0])
    return rows


def _parse_int(s: str) -> int:
    return int(s.replace(",", ""))


def _parse_float(s: str) -> float:
    return float(s.replace(",", ""))


def parse_pdf(pdf_path: str = C.COMMITMENT_PDF) -> dict:
    doc = pymupdf.open(pdf_path)
    accounts = []
    final_totals = {}

    for pno, page in enumerate(doc, 1):
        rows = _group_rows(page.get_text("words"))
        # Detect start of footer ("Page Totals:" or line with page number header)
        # First filter out header/footer rows
        body_rows = []
        for yc, ws in rows:
            txt = " ".join(w[4] for w in ws)
            if yc < 65:
                continue
            if txt.startswith("Page Totals:") or "Final Totals:" in txt:
                if "Final Totals:" in txt:
                    vals = [w[4] for w in ws if INT_RE.match(w[4]) or MONEY_RE.match(w[4])]
                    if len(vals) >= 5:
                        final_totals = {
                            "land": _parse_int(vals[0]),
                            "building": _parse_int(vals[1]),
                            "exempt": _parse_int(vals[2]),
                            "total": _parse_int(vals[3]),
                            "tax": _parse_float(vals[4]),
                        }
                continue
            if txt.startswith("Subtotals:") or yc > 720:
                continue
            body_rows.append((yc, ws))

        # Split body_rows into account blocks: every account starts with a row having an int account id at x0 < 80
        # AND numeric land value around x0 ~ 220..275 AND tax amount at x0 > 500
        blocks = []
        cur = []
        for yc, ws in body_rows:
            has_acct = any(w[0] < 80 and INT_RE.match(w[4]) for w in ws)
            has_tax = any(w[0] > 500 and MONEY_RE.match(w[4]) for w in ws)
            if has_acct and has_tax:
                if cur:
                    blocks.append(cur)
                cur = [(yc, ws)]
            elif cur:
                cur.append((yc, ws))
        if cur:
            blocks.append(cur)

        for blk in blocks:
            # First row: acct, owner line 1, land, building, exemption, assessment, tax
            _, ws0 = blk[0]
            acct = None
            name_parts = []
            land = building = exempt = total = 0
            tax = 0.0
            for w in ws0:
                x0, txt = w[0], w[4]
                if x0 < 80 and INT_RE.match(txt) and acct is None:
                    acct = _parse_int(txt)
                elif 80 <= x0 < 210:
                    name_parts.append(txt)
                elif 210 <= x0 < 285 and INT_RE.match(txt):
                    land = _parse_int(txt)
                elif 285 <= x0 < 370 and INT_RE.match(txt):
                    building = _parse_int(txt)
                elif 370 <= x0 < 445 and INT_RE.match(txt):
                    exempt = _parse_int(txt)
                elif 445 <= x0 < 515 and INT_RE.match(txt):
                    total = _parse_int(txt)
                elif x0 >= 515 and MONEY_RE.match(txt):
                    tax = _parse_float(txt)

            acres_val = None
            exemptions = []
            left_lines = []
            tree_growth_acres = 0.0
            for yc, ws in blk[1:]:
                left_ws = [w[4] for w in ws if w[0] < 205]
                mid_ws = [w[4] for w in ws if 205 <= w[0] < 360]
                right_ws = [w[4] for w in ws if w[0] >= 360]

                if left_ws:
                    left_lines.append(" ".join(left_ws))
                if mid_ws:
                    mtxt = " ".join(mid_ws)
                    if mtxt.startswith("Acres "):
                        try:
                            acres_val = float(mid_ws[1].replace(",", ""))
                        except Exception:
                            pass
                    elif mtxt.startswith(("Soft:", "Mixed:", "Hard:")) and len(mid_ws) >= 2:
                        try:
                            tree_growth_acres += float(mid_ws[1].replace(",", ""))
                        except Exception:
                            pass
                if right_ws:
                    rtxt = " ".join(right_ws)
                    if EXEMPTION_RE.match(rtxt):
                        exemptions.append(rtxt)

            # Parse left_lines: map_lot_raw, deed_ref, situs_addr, owner extra, mailing_addr
            map_lot_raw = None
            deed_parts = []
            deed_idx = len(left_lines)
            ml_idx = None
            for i in range(len(left_lines) - 1, -1, -1):
                ln = left_lines[i]
                if MAP_LOT_LINE_RE.match(ln) and ml_idx is None:
                    map_lot_raw = ln
                    ml_idx = i
                    break
            if ml_idx is not None:
                deed_lines = left_lines[ml_idx + 1:]
                deed_ref = " ".join(deed_lines).strip() or None
                before_ml = left_lines[:ml_idx]
            else:
                deed_ref = None
                before_ml = left_lines

            # In Trio layout, last line before map_lot_raw is situs address (sometimes absent if vacant/blank).
            # Mailing address ends at a line containing STATE ZIP (or 4-digit code like '0001').
            situs_addr = None
            zip_idx = None
            for i, ln in enumerate(before_ml):
                if ZIP_LINE_RE.search(ln) or re.match(r"^[A-Z]{2}\s+\d{5}", ln) or "CANADA" in ln.upper() or re.search(r"\b[A-Z]\d[A-Z]\s*\d[A-Z]\d\b", ln):
                    zip_idx = i
            if zip_idx is not None and zip_idx + 1 < len(before_ml):
                situs_addr = " ".join(before_ml[zip_idx + 1:]).strip()
                mail_lines = before_ml[:zip_idx + 1]
                # Skip a trailing '0001' zip+4 orphan? Keep it in mailing
                if situs_addr.startswith("0001 "):
                    mail_lines.append("0001")
                    situs_addr = situs_addr[5:].strip()
            else:
                mail_lines = before_ml

            # Owner name stays on first line; additional lines before street number are often co-owners/trusts
            owner_full = " ".join(name_parts).strip()
            mailing_addr = ", ".join(mail_lines).strip() or None
            expanded = expand_map_lots(map_lot_raw) if map_lot_raw else []
            accounts.append({
                "tax_account": acct,
                "owner": owner_full,
                "mailing_addr": mailing_addr,
                "situs_addr": situs_addr,
                "land_value": land,
                "building_value": building,
                "exempt_value": exempt,
                "total_value": total,
                "tax_amount": tax,
                "acres": acres_val,
                "tree_growth_acres": round(tree_growth_acres, 2),
                "exemptions": exemptions,
                "map_lot_raw": map_lot_raw,
                "map_lots": [x[2] for x in expanded],
                "deed_ref": deed_ref,
                "pdf_page": pno,
            })

    doc.close()

    # Check sums against final_totals
    sums = {
        "land": sum(a["land_value"] for a in accounts),
        "building": sum(a["building_value"] for a in accounts),
        "exempt": sum(a["exempt_value"] for a in accounts),
        "total": sum(a["total_value"] for a in accounts),
        "tax": round(sum(a["tax_amount"] for a in accounts), 2),
        "acres": round(sum(a["acres"] or 0.0 for a in accounts), 2),
    }

    by_parcel = defaultdict(list)
    for a in accounts:
        for pid in a["map_lots"]:
            by_parcel[pid].append(a)

    return {
        "source_url": C.COMMITMENT_URL,
        "account_count": len(accounts),
        "unique_map_lots": len(by_parcel),
        "final_totals_pdf": final_totals,
        "computed_sums": sums,
        "totals_match": (
            sums["land"] == final_totals.get("land")
            and sums["building"] == final_totals.get("building")
            and sums["exempt"] == final_totals.get("exempt")
            and sums["total"] == final_totals.get("total")
            and abs(sums["tax"] - final_totals.get("tax", 0)) < 0.05
        ),
        "accounts": accounts,
        "by_parcel": {k: v for k, v in sorted(by_parcel.items())},
    }


def main():
    os.makedirs(C.INTER_DIR, exist_ok=True)
    data = parse_pdf()
    with open(C.TAX_ROLL_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(
        f"Parsed {data['account_count']} accounts, {data['unique_map_lots']} unique map-lots, "
        f"sum_acres={data['computed_sums']['acres']}, totals_match={data['totals_match']}"
    )
    print("  PDF final totals:", data["final_totals_pdf"])
    print("  Computed sums:   ", data["computed_sums"])
    by_map = defaultdict(int)
    for pid in data["by_parcel"]:
        by_map[pid.split("-")[0]] += 1
    print("  Map-lots by map: ", dict(sorted(by_map.items())))
    missing_ml = [a for a in data["accounts"] if not a["map_lots"]]
    if missing_ml:
        print(f"  WARNING {len(missing_ml)} accounts without map_lot:", [(a["tax_account"], a["owner"], a["map_lot_raw"]) for a in missing_ml[:10]])


if __name__ == "__main__":
    main()
