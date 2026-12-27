"""Parse Otis, ME 2027 Real Estate Tax Commitment Book PDF into structured JSON.

Verifies exact dollar-for-dollar reconciliation against the PDF's final printed
Final Totals line (page 195):
  Land:       $149,868,900
  Building:    $75,112,400
  Exempt:       $4,050,960
  Assessment: $220,930,340
  Tax:          $2,341,861.54

Otis map-lot formats:
  PDF `Map_Lot`:      'R02-001', 'R05-002.01', 'R05-002.15', 'U01-030A', 'R10-034.2A'
  GIS `MAP_BK_LOT`:   '0R2-001-000', '0R5-002-001', '0R5-002-015', '0U1-030-A', 'R10-034-02A'

Canonical key normalization collapses both representations identically:
  'R02-001'     <-> '0R2-001-000'  -> 'R02-001'
  'R05-002.01'  <-> '0R5-002-001'  -> 'R05-002.1'
  'R05-002.15'  <-> '0R5-002-015'  -> 'R05-002.15'
  'R10-034.2A'  <-> 'R10-034-02A'  -> 'R10-034.2A' (unit='A', base_key='R10-034.2')
  'U01-030A'    <-> '0U1-030-A'    -> 'U01-030A'   (unit='A', base_key='U01-030')
  'R11-001A'    <-> 'R11-001-00A'  -> 'R11-001A'   (unit='A', base_key='R11-001')

Outputs:
  * data/otis/work/tax_roll_2027.json
"""
from __future__ import annotations
import json
import re
import subprocess
import sys
from collections import Counter
import config as C

TAX_ROLL_JSON = C.TAX_ROLL_JSON

_HEADER_RE = re.compile(
    r"^\s*(\d+)\s+(.+?)\s{2,}([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})\s*$"
)
_ACRES_RE = re.compile(r"Acres\s+([\d,]+\.\d+|[\d,]+)")
_STATE_ZIP_RE = re.compile(r",?\s*[A-Z]{2}\s+\d{5}(?:[-\s]\d{4})?\b", re.I)
_TOTALS_RE = re.compile(
    r"^Final Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})"
)
_EXEMPT_CODE_RE = re.compile(r"^\d{2}\s+\S")
_FORESTRY_LINE_RE = re.compile(r"^(?:Soft|Mixed|Hard):\s+")
_TREE_GROWTH_RE = re.compile(r"\b(?:Soft|Mixed|Hard):\s+[\d,.]+\s+[\d,]+")

_VALID_MAPS = set(C.ALL_SHEETS)


def parse_otis_map_lot(raw: str | None) -> dict | None:
    """Parse either PDF Map_Lot ('R05-002.01', 'U01-030A') or GIS MAP_BK_LOT ('0R5-002-001')."""
    if not raw:
        return None
    s = re.sub(r"\s+", "", str(raw).strip().upper())
    if not s or s in {"COMMON"}:
        return None
    # Reject street addresses or deed refs
    if re.match(r"^B\d+P\d+", s) or re.match(r"^\d{2}/\d{2}/\d{4}", s):
        return None

    # Format A: GIS MAP_BK_LOT = 0?([RU]\d{1,2})-(\d{1,3})-(\d{0,3}[A-Z]?)
    m_gis = re.fullmatch(r"0?([RU]\d{1,2})-(\d{1,3})-(\d{0,3})([A-Z]?)", s)
    if m_gis:
        pref = m_gis.group(1)[0]
        mnum = int(m_gis.group(1)[1:])
        map_s = f"{pref}{mnum:02d}"
        if map_s not in _VALID_MAPS:
            return None
        lot_num = int(m_gis.group(2))
        sub_digits = m_gis.group(3)
        sub_num = int(sub_digits) if sub_digits else 0
        alpha = m_gis.group(4) or ""
    else:
        # Format B: PDF/GIS Map_Lot = ([RU]\d{1,2})-(\d{1,3})(?:\.(\d+))?([A-Z]?)
        m_pdf = re.fullmatch(r"0?([RU]\d{1,2})-(\d{1,3})(?:\.(\d+))?([A-Z]?)", s)
        if not m_pdf:
            return None
        pref = m_pdf.group(1)[0]
        mnum = int(m_pdf.group(1)[1:])
        map_s = f"{pref}{mnum:02d}"
        if map_s not in _VALID_MAPS:
            return None
        lot_num = int(m_pdf.group(2))
        sub_num = int(m_pdf.group(3)) if m_pdf.group(3) else 0
        alpha = m_pdf.group(4) or ""

    if sub_num > 0:
        base_lot = f"{lot_num:03d}.{sub_num}"
    else:
        base_lot = f"{lot_num:03d}"

    lot = f"{base_lot}{alpha}"
    base_key = f"{map_s}-{base_lot}"
    ckey = f"{map_s}-{lot}"
    return {
        "map": map_s,
        "lot": lot,
        "base_key": base_key,
        "canonical_key": ckey,
        "unit": alpha or None,
        "is_alpha_unit": bool(alpha),
    }


def _is_map_lot_line(s: str) -> bool:
    if re.search(r"\b(RD|ROAD|ST|STREET|AVE|LN|LANE|DR|DRIVE|WAY|CT|CIRCLE|PO BOX)\b", s, re.I):
        return False
    return parse_otis_map_lot(s) is not None


def parse_pdf(pdf_path: str = C.COMMITMENT_PDF) -> dict:
    txt = subprocess.check_output(["pdftotext", "-layout", pdf_path, "-"], text=True)
    lines = txt.splitlines()

    records = []
    cur = None
    expected_totals = None
    in_footer = False

    def flush():
        nonlocal cur
        if cur is None:
            return
        raw_left = [l.strip() for l in cur["left_lines"] if l.strip()]
        # Strip trailing installment lines like "23.32 (1)" if any leaked left
        raw_left = [l for l in raw_left if not re.fullmatch(r"[\d,]+\.\d{2}\s*\([12]\)", l)]

        owner_parts, mail_parts, deed_parts = [], [], []
        map_lot_raw = None
        parsed_ml = None
        situs = None

        ml_idx = None
        for idx, rl in enumerate(raw_left):
            if _is_map_lot_line(rl):
                ml_idx = idx
                map_lot_raw = rl
                parsed_ml = parse_otis_map_lot(rl)
                break

        if ml_idx is not None:
            before_ml = raw_left[:ml_idx]
            deed_parts = [x for x in raw_left[ml_idx + 1:] if x]
        else:
            before_ml = raw_left

        if before_ml:
            sz_idx = None
            for idx, rl in enumerate(before_ml):
                if _STATE_ZIP_RE.search(rl):
                    sz_idx = idx
            if sz_idx is not None and sz_idx + 1 < len(before_ml):
                situs = before_ml[sz_idx + 1]
                pre_situs = before_ml[:sz_idx + 1]
            else:
                pre_situs = before_ml

            if pre_situs:
                owner_parts.append(pre_situs[0])
                addr_start = len(pre_situs)
                for idx in range(1, len(pre_situs)):
                    rl = pre_situs[idx]
                    if (
                        re.match(
                            r"^(?:\d+|P\.?\s*O\.?\s*BOX|PO\s+BOX|C/O|ATTN|RR\s+\d|HC\s+\d|PMB\s)",
                            rl,
                            re.I,
                        )
                        or _STATE_ZIP_RE.search(rl)
                        or re.search(
                            r"\b(RD|ROAD|ST|STREET|AVE|AVENUE|LN|LANE|DR|DRIVE|WAY|TRL|TRAIL|HWY|BOX|ROUTE|RT)\b",
                            rl,
                            re.I,
                        )
                    ):
                        addr_start = idx
                        break
                    owner_parts.append(rl)
                mail_parts = pre_situs[addr_start:]

        records.append({
            "account": int(cur["account"]),
            "owner": "; ".join(owner_parts) if owner_parts else None,
            "mailing_addr": ", ".join(mail_parts) if mail_parts else None,
            "situs_addr": situs,
            "map_lot_raw": map_lot_raw,
            "map": parsed_ml["map"] if parsed_ml else None,
            "lot": parsed_ml["lot"] if parsed_ml else None,
            "base_key": parsed_ml["base_key"] if parsed_ml else None,
            "canonical_key": parsed_ml["canonical_key"] if parsed_ml else None,
            "unit": parsed_ml["unit"] if parsed_ml else None,
            "is_alpha_unit": bool(parsed_ml["is_alpha_unit"]) if parsed_ml else False,
            "taxacres": cur["acres"],
            "land_value": cur["land"],
            "building_value": cur["building"],
            "exempt_value": cur["exempt"],
            "total_value": cur["assessment"],
            "tax_amount": cur["tax"],
            "exemptions": cur["exemptions"],
            "deed_ref": " ".join(deed_parts) if deed_parts else None,
        })
        cur = None

    for line in lines:
        line_clean = line.replace("\f", "")
        s = line_clean.strip()
        if not s:
            continue
        if s.startswith("Page Totals:") or s.startswith("Subtotals:"):
            in_footer = True
            flush()
            continue
        mt = _TOTALS_RE.match(s)
        if mt:
            in_footer = True
            flush()
            # Keep the last Final Totals line (ActiveReports prints a running final on page 194 and true final on page 195).
            expected_totals = {
                "land": int(mt.group(1).replace(",", "")),
                "building": int(mt.group(2).replace(",", "")),
                "exempt": int(mt.group(3).replace(",", "")),
                "assessment": int(mt.group(4).replace(",", "")),
                "tax": round(float(mt.group(5).replace(",", "")), 2),
            }
            continue
        if (
            ("Real Estate Tax Commitment Book" in s and s.startswith("Otis"))
            or ("2027 REAL ESTATE TAXES" in s)
            or (s.startswith("Account") and "Name & Address" in s)
            or (s.startswith("Land") and "Building" in s and "Exempt" in s)
        ):
            in_footer = False
            continue
        if in_footer:
            continue

        mh = _HEADER_RE.match(line_clean)
        if mh:
            flush()
            cur = {
                "account": mh.group(1),
                "left_lines": [mh.group(2).strip()],
                "land": int(mh.group(3).replace(",", "")),
                "building": int(mh.group(4).replace(",", "")),
                "exempt": int(mh.group(5).replace(",", "")),
                "assessment": int(mh.group(6).replace(",", "")),
                "tax": round(float(mh.group(7).replace(",", "")), 2),
                "acres": None,
                "exemptions": [],
            }
            continue

        if cur is None:
            continue

        # Acres line
        ma = _ACRES_RE.search(line_clean[26:])
        if ma:
            cur["acres"] = float(ma.group(1).replace(",", ""))
            acres_pos = 26 + ma.start()
            lp = line_clean[:acres_pos].strip()
            if lp:
                cur["left_lines"].append(lp)
            after_ac = line_clean[26 + ma.end():].strip()
            if after_ac and _EXEMPT_CODE_RE.match(after_ac):
                cur["exemptions"].append(after_ac)
            continue

        # Tree-growth line (Soft:/Mixed:/Hard:), possibly with left-column address & right-column exemption/installment
        mtree = _TREE_GROWTH_RE.search(line_clean)
        if mtree:
            lp = line_clean[:mtree.start()].strip()
            if lp:
                cur["left_lines"].append(lp)
            after_tg = line_clean[mtree.end():].strip()
            # Strip trailing installment payment token like "23.32 (1)"
            after_tg = re.sub(r"\s*[\d,]+\.\d{2}\s*\([12]\)\s*$", "", after_tg).strip()
            if after_tg and _EXEMPT_CODE_RE.match(after_tg):
                cur["exemptions"].append(after_tg)
            continue

        # Strip right-column exemption/installment if present
        if len(line_clean) > 55 and _EXEMPT_CODE_RE.match(line_clean[55:].strip()):
            ex = re.sub(r"\s*[\d,]+\.\d{2}\s*\([12]\)\s*$", "", line_clean[55:].strip()).strip()
            if ex:
                cur["exemptions"].append(ex)
            lp = line_clean[:55].strip()
            if lp:
                cur["left_lines"].append(lp)
            continue

        if _FORESTRY_LINE_RE.match(s):
            continue

        cur["left_lines"].append(s)

    flush()

    sums = {
        "land": sum(r["land_value"] for r in records),
        "building": sum(r["building_value"] for r in records),
        "exempt": sum(r["exempt_value"] for r in records),
        "assessment": sum(r["total_value"] for r in records),
        "tax": round(sum(r["tax_amount"] for r in records), 2),
    }
    reconciled = (expected_totals == sums) if expected_totals else None
    with_ml = sum(1 for r in records if r["map_lot_raw"])
    with_ac = sum(1 for r in records if r["taxacres"] is not None)
    by_map = Counter(r["map"] or "NONE" for r in records)
    ck_counts = Counter(r["canonical_key"] for r in records if r["canonical_key"])

    print(f"Parsed {len(records)} accounts ({with_ml} with map-lot, {with_ac} with acres)")
    print(f"Distinct canonical keys: {len(ck_counts)} (dups: {sum(1 for v in ck_counts.values() if v > 1)})")
    print(f"By map: {dict(sorted(by_map.items()))}")
    print(f"Expected totals: {expected_totals}")
    print(f"Parsed sums:     {sums}")
    print(f"Reconciled:      {reconciled}")
    if expected_totals and not reconciled:
        print(f"DIFFS:           { {k: round(sums[k] - expected_totals[k], 2) for k in sums} }")

    missing_ml = [r for r in records if not r["map_lot_raw"]]
    if missing_ml:
        print(f"Accounts missing map-lot ({len(missing_ml)}):")
        for r in missing_ml[:20]:
            print(f"  acct={r['account']} owner={r['owner']} val={r['total_value']} situs={r['situs_addr']}")

    return {
        "source_url": C.COMMITMENT_URL,
        "year": 2027,
        "n_accounts": len(records),
        "n_distinct_canonical_keys": len(ck_counts),
        "reconciled": reconciled,
        "expected_totals": expected_totals,
        "parsed_sums": sums,
        "by_map": dict(sorted(by_map.items())),
        "records": records,
    }


def main():
    C.ensure_dirs()
    out = parse_pdf()
    with open(TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {TAX_ROLL_JSON}")
    if out["reconciled"] is False:
        sys.exit(1)


if __name__ == "__main__":
    main()
