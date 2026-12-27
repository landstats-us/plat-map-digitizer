"""Parse Bradford, ME 2026 Real Estate Tax Commitment Book PDF into structured JSON.

Verifies exact dollar-for-dollar reconciliation against the PDF's printed Final Totals.
Outputs:
  * data/bradford/work/tax_roll_2026.json
"""
from __future__ import annotations
import json
import os
import re
import subprocess
import sys
from collections import Counter
import config as C

TAX_ROLL_JSON = C.TAX_ROLL_JSON

_HEADER_RE = re.compile(
    r"^\s*(\d+)\s+(.+?)\s{2,}([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})\s*$"
)
# Matches Bradford map-lot prefixes: 001..015
_MAPLOT_LINE_RE = re.compile(
    r"^(0(?:0[1-9]|1[0-5]))[-/\s]+(\d+[A-Z]?)(.*)$",
    re.I,
)
_ACRES_RE = re.compile(r"Acres\s+([\d,]+\.\d+|[\d,]+)")
_STATE_ZIP_RE = re.compile(r",\s*[A-Z]{2}\s+\d{5}|\b[A-Z]{2}\s+\d{5}(?:[-\s]\d{4})?\b", re.I)
_TOTALS_RE = re.compile(
    r"^Final Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})"
)
_EXEMPT_CODE_RE = re.compile(r"^(?:\d{2}\s+\S|19000\s+Invalid)")


def _strip_lz(tok: str) -> str:
    s = tok.strip().upper()
    m = re.fullmatch(r"0*(\d+)([A-Z]*)", s)
    if m:
        return f"{int(m.group(1))}{m.group(2)}"
    return s


def normalize_map_label(lot_str: str | None) -> str | None:
    """Normalize a vector PDF lot label like '17A', '10-1', '5-3A', '001-002', '25-A', '12-4A'."""
    if not lot_str:
        return None
    s = re.sub(r"\s+", "", str(lot_str).strip().upper())
    s = re.sub(r"\([A-Z0-9]+\)$", "", s)
    # Collapse '25-A' -> '25A' (single trailing letter suffix), preserve '10-1', '5-3A', '12-4A'
    m_let = re.fullmatch(r"0*(\d+)-([A-Z]+)", s)
    if m_let:
        return f"{int(m_let.group(1))}{m_let.group(2)}"
    m_num_let = re.fullmatch(r"0*(\d+)-0*(\d+)-([A-Z]+)", s)
    if m_num_let:
        return f"{int(m_num_let.group(1))}-{int(m_num_let.group(2))}{m_num_let.group(3)}"
    m_num = re.fullmatch(r"0*(\d+)-0*(\d+[A-Z]*)", s)
    if m_num:
        return f"{int(m_num.group(1))}-{_strip_lz(m_num.group(2))}"
    m_num2 = re.fullmatch(r"0*(\d+)-0*(\d+)-0*(\d+[A-Z]*)", s)
    if m_num2:
        return f"{int(m_num2.group(1))}-{int(m_num2.group(2))}-{_strip_lz(m_num2.group(3))}"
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


def _parse_single_suffix(map_s: str, base_lot: str, rest: str) -> tuple[str, str | None, bool]:
    """Return (lot_label, unit, is_unit_only)."""
    r = rest.strip().upper().lstrip("-")
    if not r:
        return base_lot, None, False
    # Filter out secondary unit/building markers
    unit_markers = {"MH", "BLDG", "BLD", "GAR", "SHED", "CAMP", "CELL", "TWR", "TOWER", "PP", "NL", "ON", "TRAILER", "TRL", "UT", "UTIL"}
    toks = [t for t in re.split(r"[-\s]+", r) if t]
    kept = []
    unit_toks = []
    for t in toks:
        if t in unit_markers or re.fullmatch(r"\d*MH\d*|MH\d+|M/H|LEASE.*", t):
            unit_toks.append(t)
        elif re.fullmatch(r"\([A-Z0-9]+\)", t):
            unit_toks.append(t)
        elif re.fullmatch(r"0*([A-Z]+)", t) and len(t) <= 3 and t not in ("ON",):
            kept.append(re.fullmatch(r"0*([A-Z]+)", t).group(1))
        elif re.fullmatch(r"0*(\d+[A-Z]*)", t):
            kept.append(_strip_lz(t))
        else:
            unit_toks.append(t)
    # Assemble lot label
    lot_label = base_lot
    for k in kept:
        if re.fullmatch(r"[A-Z]+", k):
            lot_label = f"{lot_label}{k}"
        else:
            lot_label = f"{lot_label}-{k}"
    unit = "-".join(unit_toks) if unit_toks else None
    is_unit = bool(unit_toks) and any(
        u in unit_markers or "MH" in u or "LEASE" in u or "TWR" in u or "CELL" in u
        for u in unit_toks
    )
    return lot_label, unit, is_unit


def parse_bradford_map_lot(raw: str) -> dict | None:
    """Parse Bradford map-lot strings including combined lots like '006-001-012 & 013'."""
    s = raw.strip().upper()
    # Skip deeds / dates / phone numbers
    if re.search(r"B\d+P\d+|\d{2}/\d{2}/\d{4}", s):
        return None
    m = _MAPLOT_LINE_RE.match(s)
    if not m:
        return None
    map_s = str(int(m.group(1)))
    lot_num = _strip_lz(m.group(2))
    rest = m.group(3).strip()
    # Allow rest to be empty or start with '-', '/', '&', ' ', ','
    if rest and rest[0] not in "-/& ,(":
        return None

    # Handle multi-lot combined strings like '006-001-012 & 013' or '002-001 & 002'
    if "&" in rest or re.search(r"\bAND\b", rest):
        parts = re.split(r"\s*(?:&|\bAND\b)\s*", rest)
        first_rest = parts[0].strip()
        lot_label, unit, is_unit = _parse_single_suffix(map_s, lot_num, first_rest)
        extra_keys = []
        # Detect prefix before final token on first_rest
        first_clean = first_rest.lstrip("-").strip()
        first_toks = first_clean.split("-") if first_clean else []
        parent_prefix = first_toks[:-1] if len(first_toks) > 1 else []
        for p2 in parts[1:]:
            p2c = p2.strip().upper().lstrip("-")
            mm2 = _MAPLOT_LINE_RE.match(p2c)
            if mm2:
                m2 = str(int(mm2.group(1)))
                l2, _, _ = _parse_single_suffix(m2, _strip_lz(mm2.group(2)), mm2.group(3))
                extra_keys.append(f"{m2}-{l2}")
            elif parent_prefix and re.fullmatch(r"0*\d+[A-Z]*", p2c):
                # e.g. '006-001-012 & 013' -> parent ['001'] -> '6-1-13'
                pref_s = "-".join(_strip_lz(x) for x in parent_prefix)
                extra_keys.append(f"{map_s}-{lot_num}-{pref_s}-{_strip_lz(p2c)}")
            elif first_clean and re.fullmatch(r"0*\d+[A-Z]*", p2c):
                # e.g. '006-001-012 & 013' has first_clean='012' -> parent is lot_num ('1') -> '6-1-13'
                extra_keys.append(f"{map_s}-{lot_num}-{_strip_lz(p2c)}")
            elif re.fullmatch(r"0*\d+[A-Z]*", p2c):
                # e.g. '015-006 & 007' has first_clean='' -> replaces lot_num -> '15-7'
                extra_keys.append(f"{map_s}-{_strip_lz(p2c)}")
            elif re.fullmatch(r"0*([A-Z]+)", p2c) and len(p2c) <= 3:
                extra_keys.append(f"{map_s}-{lot_num}{re.fullmatch(r'0*([A-Z]+)', p2c).group(1)}")
        ck = f"{map_s}-{lot_label}"
        return {
            "map": map_s,
            "lot": lot_label,
            "unit": unit,
            "canonical_key": ck,
            "loose_key": ck.replace("-", ""),
            "is_unit_only": is_unit,
            "extra_keys": extra_keys,
        }

    # Ensure it really looks like a map-lot (not e.g. '007-1234' phone number or '005 MAIN ST')
    if rest and not re.match(r"^(?:-[0-9A-Z]+)+(?:\s+(?:MH|M/H|ON|BLDG|GAR|CAMP|CELL|TWR|LEASE|UT|LOT).*)?$|^-[0-9A-Z]+(?:\([A-Z0-9]+\))?$|^-\d+[A-Z]*\s*-\s*[A-Z0-9]+$|^-\d+[A-Z]*$", rest):
        # Relax slightly for notes like '015-019-001-MH' or '005-009-001-A' or '001-002 (P)'
        if not re.match(r"^[-/0-9A-Z()\s]+$", rest) or len(rest) > 25:
            return None

    lot_label, unit, is_unit = _parse_single_suffix(map_s, lot_num, rest)
    ck = f"{map_s}-{lot_label}"
    return {
        "map": map_s,
        "lot": lot_label,
        "unit": unit,
        "canonical_key": ck,
        "loose_key": ck.replace("-", ""),
        "is_unit_only": is_unit,
        "extra_keys": [],
    }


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
            ml = parse_bradford_map_lot(rl)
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
            "extra_keys": parsed_ml["extra_keys"] if parsed_ml else [],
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
            ("Real Estate Tax Commitment Book" in s and s.startswith("Bradford"))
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
            ex_s = line_clean[55:].strip()
            if "Invalid Code" not in ex_s:
                cur["exemptions"].append(ex_s)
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
        for r in missing_ml[:30]:
            print(f"  acct={r['account']} owner={r['owner']} val={r['total_value']} situs={r['situs_addr']}")

    multi_lots = [r for r in records if r["extra_keys"]]
    if multi_lots:
        print(f"Combined multi-lot accounts ({len(multi_lots)}):")
        for r in multi_lots[:20]:
            print(f"  acct={r['account']} raw={r['map_lot_raw']!r} -> {r['canonical_key']} + {r['extra_keys']}")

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
