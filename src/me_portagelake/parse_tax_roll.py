"""Parse the 2026 Portage Lake, ME Real Estate Tax Commitment Book PDF into JSON."""
from __future__ import annotations
import json
import os
import re
from collections import Counter
import pymupdf
import config as C

MONEY_INT_RE = re.compile(r"^-?[\d,]+$")
MONEY_DEC_RE = re.compile(r"^-?[\d,]+\.\d{2}$")
MAP_LOT_RE = re.compile(r"^(\d{2})-([A-Za-z0-9,\-\.\s/]+)$")
DEED_RE = re.compile(r"^B\d+P\d+")
EXEMP_RE = re.compile(r"^\d{2}\s+[A-Z]")
ACRES_RE = re.compile(r"(\d+(?:\.\d+)?)\s*$", re.I)


def parse_money_int(s: str) -> int:
    return int(s.replace(",", ""))


def parse_money_dec(s: str) -> float:
    return float(s.replace(",", ""))


def normalize_map_num(m: str) -> str:
    """Normalize '02' -> '2', '01A' -> '1A'."""
    m = m.strip().upper()
    mm = re.match(r"^0*(\d+)([A-Z]*)$", m)
    if mm:
        return mm.group(1) + mm.group(2)
    return m


def normalize_lot_token(tok: str) -> str:
    tok = tok.strip().upper()
    tok = re.sub(r"\s+", "", tok)
    # Strip leading zeros on numeric prefix e.g. '012-A' -> '12-A', '001' -> '1', '019' -> '19'
    mm = re.match(r"^0*(\d+)(.*)$", tok)
    if mm:
        num, rest = mm.group(1), mm.group(2)
        rest = rest.replace("-", "") if re.match(r"^-[A-Z]+$", rest) else rest
        return num + rest
    # 'on17-2' -> 'ON17-2'
    return tok


def parse_map_lot_keys(map_lot_raw: str | None) -> tuple[str | None, list[str]]:
    """Return (primary_map, list of normalized canonical keys like '11-11', '11-12A')."""
    if not map_lot_raw:
        return None, []
    s = map_lot_raw.strip().upper()
    m = re.match(r"^(\d+[A-Z]?)[-/](.+)$", s)
    if not m:
        return None, []
    map_num = normalize_map_num(m.group(1))
    rest = m.group(2).strip()
    # Handle comma-separated multiple lots e.g. '011,012-A', '047,048', '001, 002'
    # Also handle special sub-formats like '01A', '4A-012'
    if rest.startswith("A-"):
        map_num = map_num + "A"
        rest = rest[2:]
    parts = [p.strip() for p in re.split(r"[,&]", rest) if p.strip()]
    keys = []
    for p in parts:
        # e.g., 'on17-2' or 'ON 20-1'
        p_norm = normalize_lot_token(p)
        if p_norm:
            keys.append(f"{map_num}-{p_norm}")
    return map_num, keys


def parse_pdf(pdf_path: str = C.COMMITMENT_PDF) -> dict:
    doc = pymupdf.open(pdf_path)
    records = []
    expected_totals = {}

    for pno in range(len(doc)):
        page = doc[pno]
        words = page.get_text("words")  # (x0, y0, x1, y1, text, block, line, word)
        # Filter out footer/header (y > 680 or y < 60)
        # First check Final Totals on last page
        if pno == len(doc) - 1:
            txt = page.get_text("text")
            if "Final Totals:" in txt:
                # Extract numbers at y row of Final Totals
                ft_y = None
                for w in words:
                    if w[4] == "Final":
                        ft_y = w[1]
                        break
                if ft_y is not None:
                    row_vals = sorted(
                        [(w[0], w[4]) for w in words if abs(w[1] - ft_y) < 5 and w[0] > 110],
                        key=lambda t: t[0],
                    )
                    nums = [v for _, v in row_vals if re.match(r"^[\d,]+(?:\.\d{2})?$", v)]
                    if len(nums) == 5:
                        expected_totals = {
                            "land": parse_money_int(nums[0]),
                            "building": parse_money_int(nums[1]),
                            "exempt": parse_money_int(nums[2]),
                            "assessment": parse_money_int(nums[3]),
                            "tax": parse_money_dec(nums[4]),
                        }

        # Identify Page Totals y coordinate as bottom cutoff
        body_bottom = 720.0
        for w in words:
            if w[4] == "Page" and w[0] > 150 and w[0] < 250 and w[1] > 100:
                body_bottom = min(body_bottom, w[1] - 3.0)
            if w[4] == "Final" and w[0] > 150 and w[0] < 250 and w[1] > 100:
                body_bottom = min(body_bottom, w[1] - 3.0)

        body_words = [w for w in words if 65.0 <= w[1] < body_bottom]

        # Account starts are marked by integer account number in column x < 80
        # Also verify there is a money/number at land col (x in [210, 290]) on same y
        acct_starts = []
        for w in body_words:
            if w[0] < 78.0 and w[4].isdigit():
                y = w[1]
                has_land = any(abs(o[1] - y) < 3.0 and 205 < o[0] < 295 and MONEY_INT_RE.match(o[4]) for o in body_words)
                if has_land:
                    acct_starts.append((y, int(w[4])))
        acct_starts.sort()

        for i, (y0, acct) in enumerate(acct_starts):
            y1 = acct_starts[i + 1][0] - 2.0 if i + 1 < len(acct_starts) else body_bottom
            aw = [w for w in body_words if y0 - 2.0 <= w[1] < y1]

            # Extract top-row numeric columns
            def col_val(xmin, xmax, pat):
                cand = [w for w in aw if abs(w[1] - y0) < 3.5 and xmin <= w[0] < xmax and pat.match(w[4])]
                return cand[0][4] if cand else None

            land_s = col_val(205, 295, MONEY_INT_RE)
            bldg_s = col_val(295, 375, MONEY_INT_RE)
            exem_s = col_val(375, 450, MONEY_INT_RE)
            tot_s = col_val(450, 520, MONEY_INT_RE)
            tax_s = col_val(520, 600, MONEY_DEC_RE)

            # Group remaining text words (x in [78, 206]) into lines
            text_words = [
                w for w in aw
                if 78.0 <= w[0] < 206.0
            ]
            # Cluster by y within 3.5 pt
            text_words.sort(key=lambda w: (w[1], w[0]))
            lines = []
            for w in text_words:
                if lines and abs(w[1] - lines[-1][0]) < 3.5:
                    lines[-1][1].append(w)
                else:
                    lines.append((w[1], [w]))
            col_lines = []
            for ly, lw in lines:
                lw.sort(key=lambda w: w[0])
                col_lines.append((ly, " ".join(w[4] for w in lw)))

            # Check for exemptions at x in [340, 520], y > y0 + 5
            exemptions = []
            ex_words = sorted([w for w in aw if 340 <= w[0] < 520 and w[1] > y0 + 5], key=lambda w: (w[1], w[0]))
            ex_lines = []
            for w in ex_words:
                if ex_lines and abs(w[1] - ex_lines[-1][0]) < 3.5:
                    ex_lines[-1][1].append(w)
                else:
                    ex_lines.append((w[1], [w]))
            for _, lw in ex_lines:
                s = " ".join(w[4] for w in sorted(lw, key=lambda w: w[0]))
                if EXEMP_RE.match(s):
                    exemptions.append(s)

            # Check for Tree Growth acres ('Acres' at x~208, float at x~250-300 on same y)
            tg_acres = None
            for w in aw:
                if w[1] > y0 + 10.0 and 245 < w[0] < 310 and re.match(r"^\d+\.\d{2}$", w[4]):
                    if any(abs(o[1] - w[1]) < 3.5 and o[4] == "Acres" for o in aw):
                        tg_acres = float(w[4])
                        break

            # Identify map_lot_raw, deed_ref, owner, mailing, situs
            # Order in PDF column x~82 is: owner (1-2 lines), mailing, situs, map_lot_raw, deed_ref
            map_lot_raw = None
            deed_ref = None
            clean_lines = [s.strip() for _, s in col_lines]
            idx_end = len(clean_lines)
            # Deed ref may wrap onto a trailing date-only line (e.g. "09/10/2019")
            map_lot_raw = None
            deed_ref = None
            clean_lines = [s.strip() for _, s in col_lines]
            idx_end = len(clean_lines)
            while idx_end > 0 and re.match(r"^\d{2}/\d{2}/\d{4}$", clean_lines[idx_end - 1]):
                idx_end -= 1
            for j in range(idx_end - 1, -1, -1):
                if DEED_RE.match(clean_lines[j]):
                    deed_ref = clean_lines[j]
                    if j == idx_end - 1:
                        idx_end = j
                    break
            if idx_end > 0:
                cand = clean_lines[idx_end - 1].strip()
                if re.match(r"^\d{2}[A-Za-z]?[-/][A-Za-z0-9]", cand) or re.match(r"^\d+[-/][A-Za-z0-9,\-\.\s/]+$", cand) or cand.upper().startswith("MAP "):
                    map_lot_raw = cand
                    idx_end -= 1

            owner = clean_lines[0] if clean_lines else ""
            # Check if owner wraps onto second line (e.g. "INC.", "LLC", "ABBY L.", "MI'KMAQ")
            # Usually line spacing within wrapped name is < 10.5 pt
            if len(col_lines) > 1 and (col_lines[1][0] - col_lines[0][0]) < 10.6:
                owner = (owner + " " + col_lines[1][1]).strip()
                name_end = 2
            else:
                name_end = 1

            deed_idx = None
            for j in range(name_end, idx_end):
                if DEED_RE.match(clean_lines[j]):
                    deed_idx = j
                    break
            mid = clean_lines[name_end:deed_idx] if deed_idx is not None else clean_lines[name_end:idx_end]
            # Situs is typically the last line before deed_ref (or before map_lot if no deed)
            situs = None
            mailing = None
            if len(mid) >= 2:
                # Last line that doesn't end with zip code
                if not re.search(r"\b\d{5}(?:-\d{4})?$", mid[-1]) and not re.search(r"[A-Z]\d[A-Z]\s*\d[A-Z]\d$", mid[-1]):
                    situs = mid[-1]
                    mailing = ", ".join(mid[:-1])
                else:
                    mailing = ", ".join(mid)
            elif len(mid) == 1:
                mailing = mid[0]

            map_num, keys = parse_map_lot_keys(map_lot_raw)
            records.append({
                "account": acct,
                "owner": owner,
                "mailing_addr": mailing,
                "situs_addr": situs,
                "deed_ref": deed_ref,
                "exemptions": exemptions,
                "map_lot_raw": map_lot_raw,
                "map": map_num,
                "canonical_keys": keys,
                "canonical_key": keys[0] if keys else None,
                "taxacres": tg_acres,
                "land_value": parse_money_int(land_s) if land_s else 0,
                "building_value": parse_money_int(bldg_s) if bldg_s else 0,
                "exempt_value": parse_money_int(exem_s) if exem_s else 0,
                "total_value": parse_money_int(tot_s) if tot_s else 0,
                "tax_amount": parse_money_dec(tax_s) if tax_s else 0.0,
                "page": pno + 1,
            })

    sums = {
        "land": sum(r["land_value"] for r in records),
        "building": sum(r["building_value"] for r in records),
        "exempt": sum(r["exempt_value"] for r in records),
        "assessment": sum(r["total_value"] for r in records),
        "tax": round(sum(r["tax_amount"] for r in records), 2),
    }

    out = {
        "source_pdf": os.path.basename(pdf_path),
        "source_url": C.COMMITMENT_URL,
        "year": 2026,
        "n_accounts": len(records),
        "expected_totals": expected_totals,
        "parsed_totals": sums,
        "totals_match": (
            sums["land"] == expected_totals.get("land")
            and sums["building"] == expected_totals.get("building")
            and sums["exempt"] == expected_totals.get("exempt")
            and sums["assessment"] == expected_totals.get("assessment")
            and abs(sums["tax"] - expected_totals.get("tax", -1)) < 0.05
        ),
        "records": records,
    }
    return out


def main():
    C.ensure_dirs()
    data = parse_pdf()
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Parsed {data['n_accounts']} accounts from {data['source_pdf']}")
    print("Expected totals:", data["expected_totals"])
    print("Parsed totals:  ", data["parsed_totals"])
    print("Totals match:   ", data["totals_match"])
    by_map = Counter(r["map"] or "NONE" for r in data["records"])
    print("\nAccounts by map:")
    for k in sorted(by_map.keys(), key=lambda x: (int(re.match(r"\d+", x).group()) if re.match(r"\d+", x) else 999, x)):
        keys_n = sum(len(r["canonical_keys"]) for r in data["records"] if (r["map"] or "NONE") == k)
        tg_n = sum(1 for r in data["records"] if (r["map"] or "NONE") == k and r["taxacres"] is not None)
        print(f"  map {k:>4}: {by_map[k]:3d} accts  {keys_n:3d} lot-refs  (tg_acres={tg_n})")
    no_map = [r for r in data["records"] if not r["map"]]
    if no_map:
        print(f"\nAccounts without map ({len(no_map)}):")
        for r in no_map[:20]:
            print(f"  acct={r['account']} ml={r['map_lot_raw']!r} val={r['total_value']} owner={r['owner']}")


if __name__ == "__main__":
    main()
