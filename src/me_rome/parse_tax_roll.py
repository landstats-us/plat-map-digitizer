"""Parse Rome, ME 2026 Real Estate Tax Commitment Book PDF into structured JSON.

Verifies exact dollar-for-dollar reconciliation against the PDF's printed Final Totals:
  Land:       $409,512,600
  Building:   $250,012,800
  Exempt:       $8,306,700
  Assessment: $651,218,700
  Tax:          $4,317,580.53

Rome map-lot format:
  '01-001'              -> map '01', lot '001'
  '01-001-A'            -> map '01', lot '001A'
  '14A-135'             -> map '14A', lot '135'
  '15II-010 & 21'       -> primary '15II-010', alias_keys ['15II-010', '15II-021']
  '05-011-A-ON'         -> primary '05-011A', unit 'ON' (secondary leased-land bldg)
  '06-024-B-"ON"'       -> primary '06-024B', unit 'ON' (secondary leased-land bldg)
  '19-085 (1/3 rd)'     -> primary '19-085', unit '1/3' (fractional interest)
  '99-099'              -> utility account (CMP)

Outputs:
  * data/rome/work/tax_roll_2026.json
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
_MAPLOT_LINE_RE = re.compile(
    r"^(\d{2}[A-Z]{0,2})-(.+)$",
    re.I,
)
_ACRES_RE = re.compile(r"Acres\s+([\d,]+\.\d+|[\d,]+)")
_STATE_ZIP_RE = re.compile(r",?\s*[A-Z]{2}\s+\d{5}(?:[-\s]\d{4})?\b", re.I)
_TOTALS_RE = re.compile(
    r"^Final Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})"
)
_EXEMPT_CODE_RE = re.compile(r"^\d{2}\s+\S")


def norm_map(raw_map: str) -> str:
    s = str(raw_map).strip().upper()
    m = re.fullmatch(r"(\d+)([A-Z]*)", s)
    if m:
        num = int(m.group(1))
        suf = m.group(2)
        return f"{num:02d}{suf}"
    return s


def norm_lot(raw_lot: str) -> str:
    """Normalize a Rome lot string like '001-A', '001A', '16', '016A', '001-01', '003B-1', 'P36'."""
    s = str(raw_lot).strip().upper()
    s = re.sub(r"\s+", "", s)
    s = s.replace('"', "").replace("'", "")
    # P-prefix lots like 'P36'
    mp = re.fullmatch(r"P0*(\d+)([A-Z]*)", s)
    if mp:
        return f"P{int(mp.group(1)):02d}{mp.group(2)}"
    # Leading number + optional hyphen + alpha suffix + optional sublot
    m = re.fullmatch(r"(\d+)-([A-Z]+)(.*)", s)
    if m:
        num = int(m.group(1))
        rest = m.group(3)
        if rest:
            rest = re.sub(r"-0*(\d+)", r"-\1", rest)
        return f"{num:03d}{m.group(2)}{rest}"
    # Leading number + optional hyphen + numeric sublot ('001-01' -> '001-1', '026-001' -> '026-1')
    mn = re.fullmatch(r"(\d+)-0*(\d+)([A-Z]*)(.*)", s)
    if mn:
        return f"{int(mn.group(1)):03d}-{int(mn.group(2))}{mn.group(3)}{mn.group(4)}"
    m2 = re.fullmatch(r"(\d+)([A-Z]*)(.*)", s)
    if m2:
        num = int(m2.group(1))
        rest = m2.group(3)
        if rest:
            rest = re.sub(r"-0*(\d+)", r"-\1", rest)
        return f"{num:03d}{m2.group(2)}{rest}"
    return s


def canonical_key(map_s: str, lot_s: str) -> str:
    return f"{norm_map(map_s)}-{norm_lot(lot_s)}"


def loose_key(map_s: str, lot_s: str) -> str:
    """Alphanumeric key collapsing hyphens and leading zeros on sublots ('05-003B-1' == '05-003B1')."""
    return canonical_key(map_s, lot_s).replace("-", "").replace("(", "").replace(")", "")


def _is_map_lot_line(s: str) -> bool:
    if not s:
        return False
    # Exclude deed refs, dates, street addresses, page headers
    if re.match(r"^B\d+P\d+", s, re.I):
        return False
    if re.match(r"^\d{2}/\d{2}/\d{4}", s):
        return False
    # Strip trailing parenthetical fraction like '(1/3 rd)' before street-suffix check
    s_check = re.sub(r"\(\d+/\d+\s*[A-Z]*\)", "", s, flags=re.I).strip()
    if re.search(r"\b(RD|ROAD|ST|STREET|AVE|LN|LANE|DR|DRIVE|WAY|EST|ESTATES|TER|COURT|CT|CIRCLE|PO BOX|ROME|MAINE)\b", s_check, re.I):
        return False
    m = _MAPLOT_LINE_RE.match(s)
    if not m:
        return False
    prefix = m.group(1).upper()
    if prefix not in {
        "01", "02", "03", "04", "05", "06", "07", "08", "09", "10",
        "11", "12", "13", "14", "14A", "15", "15II", "16", "17", "18",
        "19", "20", "21", "22", "23", "24", "25", "26", "27", "28",
        "29", "30", "31", "99",
    }:
        return False
    rest = m.group(2).strip()
    # Must start with digit (or 'P' + digit like '30-P36') and contain only lot tokens
    return bool(re.fullmatch(r'(?:\d|P\d)[0-9A-Z\-&,\s"()/]*', rest, re.I))


def parse_rome_map_lot(raw: str) -> dict | None:
    s = raw.strip()
    if not _is_map_lot_line(s):
        return None
    m = _MAPLOT_LINE_RE.match(s)
    assert m
    map_s = norm_map(m.group(1))
    rest = m.group(2).strip().upper()
    if map_s == "99":
        return {
            "map": "99",
            "lot": norm_lot(rest),
            "unit": None,
            "is_unit_only": False,
            "is_utility": True,
            "canonical_key": None,
            "loose_key": None,
            "alias_keys": [],
            "alias_loose_keys": [],
        }

    unit = None
    is_unit_only = False

    # Fractional interest: e.g. '085 (1/3 RD)'
    mf = re.search(r"\((\d+/\d+\s*[A-Z]*)\)", rest)
    if mf:
        unit = re.sub(r"\s+", "", mf.group(1))
        rest = (rest[:mf.start()] + rest[mf.end():]).strip()

    # Buildings on leased land: '-ON', '-ON-2', '-"ON"', ' -"ON"'
    mon = re.search(r'\s*-\s*"?ON"?(?:-(\d+))?\s*$', rest)
    if mon:
        unit = f"ON-{mon.group(1)}" if mon.group(1) else "ON"
        is_unit_only = True
        rest = rest[:mon.start()].strip()

    # Multi-lot split on '&' or ','
    tokens = [t.strip() for t in re.split(r"[&,]+", rest) if t.strip()]
    lots = [norm_lot(t) for t in tokens]
    primary_lot = lots[0]
    alias_keys = [f"{map_s}-{lt}" for lt in lots]
    alias_loose = [k.replace("-", "").replace("(", "").replace(")", "") for k in alias_keys]

    return {
        "map": map_s,
        "lot": primary_lot,
        "unit": unit,
        "is_unit_only": is_unit_only,
        "is_utility": False,
        "canonical_key": alias_keys[0],
        "loose_key": alias_loose[0],
        "alias_keys": alias_keys,
        "alias_loose_keys": alias_loose,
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
            ml = parse_rome_map_lot(rl)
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
            "is_utility": bool(parsed_ml["is_utility"]) if parsed_ml else False,
            "canonical_key": parsed_ml["canonical_key"] if parsed_ml else None,
            "loose_key": parsed_ml["loose_key"] if parsed_ml else None,
            "alias_keys": parsed_ml["alias_keys"] if parsed_ml else [],
            "alias_loose_keys": parsed_ml["alias_loose_keys"] if parsed_ml else [],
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
            ("Real Estate Tax Commitment Book" in s and s.startswith("Rome"))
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
    all_alias_keys = set()
    for r in records:
        all_alias_keys.update(r["alias_keys"])
    ck_counts = Counter(r["canonical_key"] for r in records if r["canonical_key"])

    print(f"Parsed {len(records)} accounts ({with_ml} with map-lot, {with_ac} with acres)")
    print(
        f"Distinct primary keys: {len(ck_counts)} | incl. multi-lot aliases: {len(all_alias_keys)} "
        f"(multi-account primary keys: {sum(1 for v in ck_counts.values() if v > 1)})"
    )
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
        "year": 2026,
        "n_accounts": len(records),
        "n_distinct_primary_keys": len(ck_counts),
        "n_distinct_alias_keys": len(all_alias_keys),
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
