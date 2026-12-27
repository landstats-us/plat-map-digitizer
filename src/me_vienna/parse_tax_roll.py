"""Parse Vienna, ME 2018 Real Estate Tax Commitment Book PDF into structured JSON.

This is the latest downloadable commitment book on viennamaine.org (published 04/10/2019).
Verifies exact dollar-for-dollar reconciliation against the PDF's printed Final Totals:
  Land:       $32,108,750
  Building:   $33,258,728
  Exempt:      $4,455,400
  Assessment: $60,912,078
  Tax:         $1,166,465.43

Vienna map-lot format: '0MM-LLL[-SUB]' (e.g., '011-042' -> map '11', lot '42';
'005-008-2' -> map '5', lot '8-2'; '010-007-W' -> map '10', lot '7-W';
'002-016A' -> map '2', lot '16A').

Outputs:
  * data/vienna/work/tax_roll_2018.json
"""
from __future__ import annotations
import json
import os
import re
import subprocess
import sys
from collections import Counter
import config as C

TAX_ROLL_JSON = os.path.join(C.WORK_DIR, "tax_roll_2018.json")

_HEADER_RE = re.compile(
    r"^\s*(\d+)\s+(.+?)\s{2,}([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})\s*$"
)
_MAPLOT_RE = re.compile(
    r"^(0?(?:0[1-9]|1[01]|[2-9]))-([0-9A-Za-z]+(?:-[0-9A-Za-z]+)*)$"
)
_ACRES_RE = re.compile(r"Acres\s+([\d,]+\.\d+|[\d,]+)")
_STATE_ZIP_RE = re.compile(r"\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b|\bO4360\b")
_TOTALS_RE = re.compile(
    r"^Final Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})"
)
_INSTALLMENT_RE = re.compile(r"^[\d,]+\.\d{2}\s*\([12]\)\s*$")
_EXEMPT_CODE_RE = re.compile(r"^\d{2}\s+\S")
_DEED_RE = re.compile(r"^(?:B\d+P\d+|BOOK\b|\d{2}/\d{2}/\d{4}|PB\d)", re.I)


def _strip_leading_zeros(tok: str) -> str:
    s = tok.strip().upper()
    m = re.fullmatch(r"0*(\d+)([A-Z]*)", s)
    if m:
        return f"{int(m.group(1))}{m.group(2)}"
    return s


def normalize_vienna_map_lot(raw: str) -> dict | None:
    """Parse '011-042', '005-008-2', '010-007-W', '002-016A', '011-055-BFV',
    '010/31-A', '011-000-V25+26', 'Map 8 Lot 51'."""
    s = raw.strip()
    m_ml = re.fullmatch(r"Map\s+(1[01]|[1-9])\s+Lot\s+([0-9A-Za-z-]+)", s, re.I)
    if m_ml:
        s = f"{int(m_ml.group(1)):03d}-{m_ml.group(2)}"
    s = s.upper().replace("/", "-")
    if s.startswith("B") or " " in s:
        return None
    m = re.fullmatch(r"0*(1[01]|[1-9])-(\d+[A-Z]?)(?:-([0-9A-Z+]+))?(?:-([0-9A-Z+]+))?", s)
    if not m:
        return None
    # Guard against phone numbers / dates / zip-plus-4 (e.g. 04360-0092)
    if len(m.group(1)) > 2 or (m.group(3) and len(m.group(3)) >= 4 and m.group(3).isdigit()):
        return None
    map_s = str(int(m.group(1)))
    if map_s not in C.ALL_MAPS and map_s != "1":
        return None
    parts = [_strip_leading_zeros(m.group(2))]
    for g in (m.group(3), m.group(4)):
        if g:
            parts.append(_strip_leading_zeros(g))
    lot_label = "-".join(parts)
    canonical_key = f"{map_s}-{lot_label}"
    base_lot = parts[0]
    if len(parts) >= 2 and parts[1].isdigit():
        loose_lot = f"{base_lot}-{parts[1]}"
    elif len(parts) >= 2 and len(parts[1]) == 1 and parts[1].isalpha():
        loose_lot = f"{base_lot}-{parts[1]}"
    else:
        loose_lot = base_lot
    loose_key = f"{map_s}-{loose_lot}"
    return {
        "map": map_s,
        "lot": lot_label,
        "canonical_key": canonical_key,
        "loose_key": loose_key,
        "raw": raw.strip().upper(),
    }


def normalize_ocr_lot(lot_str: str | None) -> str | None:
    if not lot_str:
        return None
    s = re.sub(r"\s+", "", str(lot_str).strip().upper())
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace(".", "-")
    s = re.sub(r"-+", "-", s).strip("-")
    if not s:
        return None
    parts = s.split("-")
    norm_parts = [_strip_leading_zeros(p) for p in parts if p]
    if not norm_parts:
        return None
    # Reject trailing '-0'
    if len(norm_parts) >= 2 and norm_parts[-1] == "0":
        norm_parts = norm_parts[:-1]
    return "-".join(norm_parts)


def canonical_map_lot(map_num: str, lot_str: str | None) -> str | None:
    nl = normalize_ocr_lot(lot_str)
    if not nl or not map_num:
        return None
    m_s = str(int(map_num)) if str(map_num).strip().isdigit() else str(map_num).strip()
    return f"{m_s}-{nl}"


def loose_lot_key(map_num: str, lot_str: str | None) -> str | None:
    ck = canonical_map_lot(map_num, lot_str)
    if not ck:
        return None
    m_s, rest = ck.split("-", 1)
    # Collapse '16-A' and '16A' or drop '0'
    return f"{m_s}-{rest.replace('-', '')}"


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
            ml = normalize_vienna_map_lot(rl)
            if ml is not None:
                # Prefer the first valid map-lot occurring after owner line
                if idx >= 1:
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
                if _STATE_ZIP_RE.search(rl) or re.fullmatch(r"\d{5}(?:-\d{4})?", rl) or rl == "ME":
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
            "canonical_key": parsed_ml["canonical_key"] if parsed_ml else None,
            "loose_key": parsed_ml["loose_key"] if parsed_ml else None,
            "is_unit_only": False,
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
            ("Real Estate Tax Commitment Book" in s and s.startswith("VIENNA"))
            or ("2018 TAXES" in s and "Page" in s)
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

        # Strip right-side installment '(1)' / '(2)' if on its own or trailing
        line_no_inst = re.sub(r"\s{2,}[\d,]+\.\d{2}\s*\([12]\)\s*$", "", line_clean)
        if _INSTALLMENT_RE.match(line_no_inst.strip()):
            continue

        # Check Acres column
        ma = _ACRES_RE.search(line_no_inst[26:])
        if ma:
            cur["acres"] = float(ma.group(1).replace(",", ""))
            acres_pos = 26 + ma.start()
            lp = line_no_inst[:acres_pos].strip()
            if lp:
                cur["left_lines"].append(lp)
            after_ac = line_no_inst[26 + ma.end():].strip()
            if after_ac and _EXEMPT_CODE_RE.match(after_ac):
                cur["exemptions"].append(after_ac)
            continue

        # Check exemption column (around col 60+)
        if len(line_no_inst) > 58 and _EXEMPT_CODE_RE.match(line_no_inst[58:].strip()):
            cur["exemptions"].append(line_no_inst[58:].strip())
            lp = line_no_inst[:58].strip()
            if lp:
                cur["left_lines"].append(lp)
            continue

        lp = line_no_inst.strip()
        if lp:
            cur["left_lines"].append(lp)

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
    print(f"By map: {dict(sorted(by_map.items(), key=lambda kv: (kv[0]=='NONE', int(kv[0]) if kv[0].isdigit() else 99)))}")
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
        "year": 2018,
        "n_accounts": len(records),
        "n_distinct_map_lots": len(ck_counts),
        "reconciled": reconciled,
        "expected_totals": expected_totals,
        "parsed_sums": sums,
        "by_map": dict(sorted(by_map.items(), key=lambda kv: (kv[0]=="NONE", int(kv[0]) if kv[0].isdigit() else 99))),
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
