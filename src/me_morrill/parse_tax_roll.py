"""Parse Morrill, ME 2026 Real Estate Tax Commitment Book PDF into structured JSON.

Verifies exact dollar-for-dollar reconciliation against the PDF's printed Final Totals:
  Land:       $39,910,400
  Building:   $69,511,500
  Exempt:     $11,038,080
  Assessment: $98,383,820
  Tax:         $1,308,504.86

Morrill map-lot format:
  '007-039'          -> map '7', lot '39'
  '007-062-00B'      -> map '7', lot '62B'
  '011-054-0AB'      -> map '11', lot '54AB'
  '001-027-001'      -> map '1', lot '27-1'
  '007-030-00A-0MH'  -> map '7', lot '30A', unit '0MH' (secondary mobile home account)

Outputs:
  * data/morrill/work/tax_roll_2026.json
"""
from __future__ import annotations
import json
import os
import re
import subprocess
import sys
from collections import Counter
import config as C

TAX_ROLL_JSON = os.path.join(C.WORK_DIR, "tax_roll_2026.json")

_HEADER_RE = re.compile(
    r"^\s*(\d+)\s+(.+?)\s{2,}([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})\s*$"
)
_MAPLOT_RE = re.compile(
    r"^(0(?:0[1-9]|1[0-1]))-(\d+[A-Z]?)(?:-([0-9A-Z]+))?(?:-([0-9A-Z]+|\([A-Z0-9]+\)))?$",
    re.I,
)
_ACRES_RE = re.compile(r"Acres\s+([\d,]+\.\d+|[\d,]+)")
_STATE_ZIP_RE = re.compile(r",\s*[A-Z]{2}\s+\d{5}|\b[A-Z]{2}\s+\d{5}(?:[-\s]\d{4})?\b", re.I)
_TOTALS_RE = re.compile(
    r"^Final Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})"
)
_EXEMPT_CODE_RE = re.compile(r"^\d{2}\s+\S")


def _strip_lz(tok: str) -> str:
    s = tok.strip().upper()
    m = re.fullmatch(r"0*(\d+)([A-Z]*)", s)
    if m:
        return f"{int(m.group(1))}{m.group(2)}"
    return s


def normalize_morrill_map_lot(raw: str) -> dict | None:
    s = raw.strip().upper()
    # Skip phone numbers or non-map strings
    m = _MAPLOT_RE.fullmatch(s)
    if not m:
        return None
    map_s = str(int(m.group(1)))
    lot_num = _strip_lz(m.group(2))
    sub = (m.group(3) or "").upper()
    unit = (m.group(4) or "").upper() or None

    if not sub:
        lot_label = lot_num
    elif re.fullmatch(r"0*([A-Z]+)", sub):
        # '00B' -> 'B', '0AB' -> 'AB' -> '62B', '54AB'
        letters = re.fullmatch(r"0*([A-Z]+)", sub).group(1)
        lot_label = f"{lot_num}{letters}"
    elif re.fullmatch(r"0+", sub):
        lot_label = lot_num
    elif re.fullmatch(r"0*(\d+)", sub):
        # '001' -> '-1' -> '27-1'
        lot_label = f"{lot_num}-{int(sub)}"
    elif re.fullmatch(r"0*(\d+[A-Z]+)", sub):
        # e.g. '01A' -> '-1A'
        lot_label = f"{lot_num}-{_strip_lz(sub)}"
    else:
        lot_label = f"{lot_num}-{sub}"

    is_secondary = bool(unit)
    # Also treat trailing 'MH'/'NL' token inside sub if present
    canonical_key = f"{map_s}-{lot_label}"
    loose_key = canonical_key.replace("-", "").replace("(", "").replace(")", "")
    return {
        "map": map_s,
        "lot": lot_label,
        "unit": unit,
        "canonical_key": canonical_key,
        "loose_key": loose_key,
        "is_unit_only": is_secondary,
    }


def normalize_map_label(lot_str: str | None) -> str | None:
    """Normalize a vector PDF lot label like '38-C(P)', '27-1', '11B', '054AB'."""
    if not lot_str:
        return None
    s = re.sub(r"\s+", "", str(lot_str).strip().upper())
    # Drop trailing parenthetical flags like (P), (L), (E)
    s = re.sub(r"\([A-Z0-9]+\)$", "", s)
    # Collapse '38-C' -> '38C' while preserving '27-1', '1-1', '42-1', '56-1', '18-1'
    m_let = re.fullmatch(r"0*(\d+)-([A-Z]+)", s)
    if m_let:
        return f"{int(m_let.group(1))}{m_let.group(2)}"
    m_num = re.fullmatch(r"0*(\d+)-0*(\d+[A-Z]*)", s)
    if m_num:
        return f"{int(m_num.group(1))}-{_strip_lz(m_num.group(2))}"
    m_plain = re.fullmatch(r"0*(\d+[A-Z]*)", s)
    if m_plain:
        return _strip_lz(m_plain.group(1))
    return s


def canonical_map_lot(map_num: str, lot_str: str | None) -> str | None:
    nl = normalize_map_label(lot_str)
    if not nl or not map_num:
        return None
    m_s = str(int(map_num)) if str(map_num).strip().isdigit() else str(map_num).strip()
    return f"{m_s}-{nl}"


def loose_lot_key(map_num: str, lot_str: str | None) -> str | None:
    ck = canonical_map_lot(map_num, lot_str)
    return ck.replace("-", "").replace("(", "").replace(")", "") if ck else None


def parse_pdf(pdf_path: str = C.COMMITMENT_PDF) -> dict:
    txt = subprocess.check_output(["pdftotext", "-layout", pdf_path, "-"], text=True)
    lines = txt.splitlines()

    records = []
    cur = None
    expected_totals = None

    def flush():
        nonlocal cur
        if cur is None:
            return
        raw_left = [l.strip() for l in cur["left_lines"] if l.strip()]
        owner_parts, mail_parts, deed_parts = [], [], []
        map_lot_raw = None
        parsed_ml = None
        situs = None

        ml_idx = None
        for idx, rl in enumerate(raw_left):
            ml = normalize_morrill_map_lot(rl)
            if ml is not None:
                ml_idx = idx
                map_lot_raw = rl
                parsed_ml = ml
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
                        re.match(r"^(?:\d+|P\.?\s*O\.?\s*BOX|PO\s+BOX|C/O|ATTN|RR\s+\d|HC\s+\d)", rl, re.I)
                        or _STATE_ZIP_RE.search(rl)
                        or re.search(r"\b(RD|ROAD|ST|STREET|AVE|AVENUE|LN|LANE|DR|DRIVE|WAY|TRL|TRAIL|HWY|BOX|ROUTE|RT)\b", rl, re.I)
                    ):
                        addr_start = idx
                        break
                    owner_parts.append(rl)
                mail_parts = pre_situs[addr_start:]

        rec = {
            "account": int(cur["account"]),
            "owner": "; ".join(owner_parts) if owner_parts else None,
            "mailing_addr": ", ".join(mail_parts) if mail_parts else None,
            "situs_addr": situs,
            "map_lot_raw": map_lot_raw,
            "map": parsed_ml["map"] if parsed_ml else None,
            "lot": parsed_ml["lot"] if parsed_ml else None,
            "unit": parsed_ml["unit"] if parsed_ml else None,
            "is_unit_only": bool(parsed_ml["is_unit_only"]) if parsed_ml else False,
            "canonical_key": parsed_ml["canonical_key"] if parsed_ml else None,
            "loose_key": parsed_ml["loose_key"] if parsed_ml else None,
            "taxacres": cur["acres"],
            "land_value": cur["land"],
            "building_value": cur["building"],
            "exempt_value": cur["exempt"],
            "total_value": cur["assessment"],
            "tax_amount": cur["tax"],
            "exemptions": cur["exemptions"],
            "deed_ref": " ".join(deed_parts) if deed_parts else None,
        }
        records.append(rec)
        cur = None

    in_footer = False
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
            expected_totals = {
                "land": int(mt.group(1).replace(",", "")),
                "building": int(mt.group(2).replace(",", "")),
                "exempt": int(mt.group(3).replace(",", "")),
                "assessment": int(mt.group(4).replace(",", "")),
                "tax": round(float(mt.group(5).replace(",", "")), 2),
            }
            continue
        if (
            ("Real Estate Tax Commitment Book" in s and s.startswith("Morrill"))
            or ("tax commitment" in s.lower() and "Page" in s)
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

        if len(line_clean) > 55 and _EXEMPT_CODE_RE.match(line_clean[55:].strip()):
            cur["exemptions"].append(line_clean[55:].strip())
            lp = line_clean[:55].strip()
            if lp:
                cur["left_lines"].append(lp)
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
    print(f"Distinct map-lot keys: {len(ck_counts)} (multi-account keys: {sum(1 for v in ck_counts.values() if v > 1)})")
    print(f"By map: {dict(sorted(by_map.items(), key=lambda x: (999 if x[0]=='NONE' else int(x[0]))))}")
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
        "year": 2026,
        "n_accounts": len(records),
        "n_distinct_map_lots": len(ck_counts),
        "reconciled": reconciled,
        "expected_totals": expected_totals,
        "parsed_sums": sums,
        "by_map": dict(sorted(by_map.items(), key=lambda x: (999 if x[0] == "NONE" else int(x[0])))),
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
