"""Parse Smithfield, ME FY 2026-27 Real Estate Tax Commitment Book PDF into JSON.

Verifies exact dollar-for-dollar reconciliation against the PDF's printed Final Totals:
  Land:       $76,705,400
  Building:   $103,806,500
  Exempt:     $7,802,250
  Assessment: $172,709,650
  Tax:        $2,720,178.34

Smithfield map-lot format:
  '001-001'          -> map '01', lot '001'
  '001-002-A'        -> map '01', lot '002A'
  '001-002A'         -> map '01', lot '002A'
  '009-015-01'       -> map '09', lot '015-1'
  '001-CMP'          -> utility account (Central Maine Power, town-wide)
  '003-ON13'         -> parent '03-013', unit 'ON' (leased-land building)
  '008-ON 20'        -> parent '08-020', unit 'ON' (leased-land building)
  '005-005-ON'       -> parent '05-005', unit 'ON' (building on leased land)
  '004-001-C1..C15'  -> parent '04-001', sub-unit 'C1..C15' (condo unit)
  '016-025-C1..C18'  -> parent '16-025', sub-unit 'C1..C18' (condo/camp unit)
  '008-039-L1', '010-002-L2' -> parent lot, leased-land unit 'L1', 'L2'

Outputs:
  * data/smithfield/work/tax_roll_2026.json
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
_MAPLOT_LINE_RE = re.compile(
    r"^(\d{2,3}[A-Z]{0,2})-(.+)$",
    re.I,
)
_ACRES_RE = re.compile(r"Acres\s+([\d,]+\.\d+|[\d,]+)")
_TREE_GROWTH_RE = re.compile(r"^(?:Soft|Mixed|Hard):\s+[\d.,]+\s+[\d.,]+", re.I)
_STATE_ZIP_RE = re.compile(r",?\s*[A-Z]{2}\s+\d{5}(?:[-\s]\d{4})?\b", re.I)
_TOTALS_RE = re.compile(
    r"^Final Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})"
)
_EXEMPT_CODE_RE = re.compile(r"^\d{2}\s+\S")
_DEED_ONLY_RE = re.compile(r"^B\d+[- ]?P\d+", re.I)

VALID_MAPS = {f"{i:02d}" for i in range(1, 23)} | {"99"}


def norm_map(raw_map: str) -> str:
    s = str(raw_map).strip().upper()
    m = re.fullmatch(r"(\d+)([A-Z]*)", s)
    if m:
        num = int(m.group(1))
        suf = m.group(2)
        return f"{num:02d}{suf}"
    return s


def norm_lot(raw_lot: str) -> str:
    """Normalize a Smithfield lot string like '001', '002-A', '002A', '015-01', '025-C1'."""
    s = str(raw_lot).strip().upper()
    s = re.sub(r"\s+", "", s)
    s = s.replace('"', "").replace("'", "")
    # Leading number + optional hyphen + alpha suffix + optional sublot (e.g. '002-A', '025-C1')
    m = re.fullmatch(r"(\d+)-([A-Z]+)(.*)", s)
    if m:
        num = int(m.group(1))
        alpha = m.group(2)
        rest = m.group(3)
        if rest:
            rest = re.sub(r"-0*(\d+)", r"-\1", rest)
            if re.fullmatch(r"\d+", rest):
                rest = str(int(rest))
        return f"{num:03d}{alpha}{rest}"
    # Leading number + hyphen + numeric sublot ('015-01' -> '015-1')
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
    return canonical_key(map_s, lot_s).replace("-", "").replace("(", "").replace(")", "")


def _is_map_lot_line(s: str) -> bool:
    if not s:
        return False
    if re.match(r"^B\d+[- ]?P\d+", s, re.I):
        return False
    if re.match(r"^\d{2}/\d{2}/\d{4}", s):
        return False
    s_check = re.sub(r"\(\d+/\d+\s*[A-Z]*\)", "", s, flags=re.I).strip()
    if re.search(
        r"\b(RD|ROAD|ST|STREET|AVE|LN|LANE|DR|DRIVE|WAY|EST|ESTATES|TER|COURT|CT|CIRCLE|PO BOX|SMITHFIELD|MAINE)\b",
        s_check,
        re.I,
    ):
        return False
    m = _MAPLOT_LINE_RE.match(s)
    if not m:
        return False
    prefix = norm_map(m.group(1))
    if prefix not in VALID_MAPS:
        return False
    rest = m.group(2).strip().upper()
    if rest == "CMP":
        return True
    if re.fullmatch(r"ON\s*\d+", rest):
        return True
    return bool(re.fullmatch(r'(?:\d|P\d)[0-9A-Z\-&,\s"()/]*', rest, re.I))


def parse_smithfield_map_lot(raw: str) -> dict | None:
    s = raw.strip()
    if not _is_map_lot_line(s):
        return None
    m = _MAPLOT_LINE_RE.match(s)
    assert m
    map_s = norm_map(m.group(1))
    rest = m.group(2).strip().upper()

    # Utility account: '001-CMP' or '99-...'
    if map_s == "99" or rest == "CMP":
        return {
            "map": map_s,
            "lot": rest,
            "unit": None,
            "parent_key": None,
            "is_unit_only": False,
            "is_utility": True,
            "canonical_key": None,
            "loose_key": None,
            "alias_keys": [],
            "alias_loose_keys": [],
        }

    unit = None
    parent_key = None
    is_unit_only = False

    # Reversed leased-land notation: '003-ON13' -> parent '03-013', '008-ON 20' -> parent '08-020'
    m_on_pre = re.fullmatch(r"ON\s*0*(\d+)([A-Z]*)", rest)
    if m_on_pre:
        lot_norm = f"{int(m_on_pre.group(1)):03d}{m_on_pre.group(2)}"
        ck = f"{map_s}-{lot_norm}"
        return {
            "map": map_s,
            "lot": lot_norm,
            "unit": "ON",
            "parent_key": ck,
            "is_unit_only": True,
            "is_utility": False,
            "canonical_key": ck,
            "loose_key": ck.replace("-", ""),
            "alias_keys": [ck],
            "alias_loose_keys": [ck.replace("-", "")],
        }

    # Fractional interest: e.g. '085 (1/3 RD)'
    mf = re.search(r"\((\d+/\d+\s*[A-Z]*)\)", rest)
    if mf:
        unit = re.sub(r"\s+", "", mf.group(1))
        rest = (rest[:mf.start()] + rest[mf.end():]).strip()

    # Trailing leased-land building suffix: '-ON', ' ON', 'L ON'
    mon = re.search(r'(?:\s*-\s*|\s+)"?ON"?(?:-?(\d+))?\s*$', rest)
    if mon:
        unit = f"ON-{mon.group(1)}" if mon.group(1) else "ON"
        is_unit_only = True
        rest = rest[:mon.start()].strip()
        if rest.endswith("L") and re.fullmatch(r"\d+[A-Z]*L", rest):
            unit = f"L-{unit}"
            rest = rest[:-1].strip()

    # Multi-lot split on '&' or ','
    tokens = [t.strip() for t in re.split(r"[&,]+", rest) if t.strip()]
    lots = [norm_lot(t) for t in tokens]
    primary_lot = lots[0]
    alias_keys = [f"{map_s}-{lt}" for lt in lots]
    alias_loose = [k.replace("-", "").replace("(", "").replace(")", "") for k in alias_keys]

    # Detect condo / leased-land sub-units whose parent parcel holds the polygon in GIS:
    #   '004-001-C1'..'C15', '016-025-C1'..'C18' / 'C9-1', '001-031-L3', '006-019L1',
    #   '007-012-2L', '008-011 L1', '008-016C-L', '008-039-L1', '008-039-LL',
    #   '009-030-L1', '010-002-L2..L4', '016-010-L'
    mc = re.fullmatch(r"(\d{3}[A-Z]?)(C\d+(?:-\d+)?)", primary_lot)
    if mc:
        parent_key = f"{map_s}-{mc.group(1)}"
        unit = mc.group(2)
        is_unit_only = True
    else:
        ml_unit = re.fullmatch(r"(\d{3}(?:-\d+)?[A-Z]*?)-?(L[L\d]*)", primary_lot)
        if ml_unit and not primary_lot.endswith("L0"):
            parent_key = f"{map_s}-{ml_unit.group(1)}"
            if unit is None:
                unit = ml_unit.group(2)
            # Only flag unit-only later if no polygon matches canonical_key directly!

    return {
        "map": map_s,
        "lot": primary_lot,
        "unit": unit,
        "parent_key": parent_key,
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
        # Strip leaked tree-growth rows like 'Hard: 0.00 0'
        raw_left = [l for l in raw_left if not _TREE_GROWTH_RE.match(l)]
        owner_parts, mail_parts, deed_parts = [], [], []
        map_lot_raw = None
        parsed_ml = None
        situs = None

        ml_idx = None
        for idx, rl in enumerate(raw_left):
            ml = parse_smithfield_map_lot(rl)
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
                cand_situs = before_ml[sz_idx + 1]
                # Skip deed references or phone-only lines that landed in situs slot
                if _DEED_ONLY_RE.match(cand_situs):
                    deed_parts.insert(0, cand_situs)
                elif not re.fullmatch(r"[\d\-\s()]+", cand_situs):
                    situs = cand_situs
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

        rec = {
            "account": int(cur["account"]),
            "owner": "; ".join(owner_parts) if owner_parts else None,
            "mailing_addr": ", ".join(mail_parts) if mail_parts else None,
            "situs_addr": situs,
            "map_lot_raw": map_lot_raw,
            "map": parsed_ml["map"] if parsed_ml else None,
            "lot": parsed_ml["lot"] if parsed_ml else None,
            "unit": parsed_ml["unit"] if parsed_ml else None,
            "parent_key": parsed_ml["parent_key"] if parsed_ml else None,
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
            ("Real Estate Tax Commitment Book" in s and s.startswith("Smithfield"))
            or ("FY 2026-27 Tax Bills" in s and "Page" in s)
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

        # Handle Soft:/Mixed:/Hard: lines regardless of right-hand column alignment
        mtree = re.search(r"(?:Soft|Mixed|Hard):\s+[\d.,]+\s+[\d.,]+", line_clean[20:], re.I)
        if mtree:
            lp = line_clean[:20 + mtree.start()].strip()
            if lp:
                cur["left_lines"].append(lp)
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
    print(
        f"Distinct primary keys: {len(ck_counts)} "
        f"(multi-account primary keys: {sum(1 for v in ck_counts.values() if v > 1)})"
    )
    print(f"Utility accounts: {[r['account'] for r in records if r['is_utility']]}")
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
        "fiscal_year": "FY 2026-27",
        "mill_rate": 15.75,
        "n_accounts": len(records),
        "n_distinct_primary_keys": len(ck_counts),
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
