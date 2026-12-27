"""Parse Waldo, ME 2026 Real Estate Tax Commitment Book PDF into structured JSON.

Verifies exact reconciliation against the PDF's printed Final Totals on the last page:
  Land:       $55,769,500
  Building:   $51,180,900
  Exempt:      $6,218,560
  Assessment: $100,731,840
  Tax:        $1,400,172.52

Outputs:
  * data/waldo/work/tax_roll_2026.json
"""
from __future__ import annotations
import json
import os
import re
import subprocess
import sys
import config as C

COMMITMENT_URL = "https://townofwaldomaine.com/wp-content/uploads/2026/11/2026-re-commitment-book.pdf"
COMMITMENT_PDF = os.path.join(C.DATA_DIR, "raw_2026", "2026-re-commitment-book.pdf")
TAX_ROLL_JSON = os.path.join(C.WORK_DIR, "tax_roll_2026.json")

_HEADER_RE = re.compile(
    r"^\s*(\d+)\s{2,}(.+?)\s{2,}([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})\s*$"
)
_MAPLOT_RE = re.compile(r"^(0[1-6])-([0-9A-Za-z.\-]+)(?:\s*([,&]\s*[0-9A-Za-z.\-]+))*$")
_MAPLOT_MH_RE = re.compile(r"^(0[1-6])-([0-9A-Za-z.\-]+)\s+(MH\d+|NL\d+)$", re.I)


def expand_map_lots(raw: str) -> tuple[list[dict], bool]:
    """Expand single or multi-lot expressions like '05-014, 015, 016',
    '02-019.2 & 017.1', '03-028 &029', or '01-094.2 MH1' into normalized lot keys."""
    s = raw.strip()
    m_mh = _MAPLOT_MH_RE.fullmatch(s)
    if m_mh:
        mn = str(int(m_mh.group(1)))
        ln = normalize_lot(m_mh.group(2))
        return [{"map": mn, "lot": ln, "canonical_key": canonical_map_lot(mn, ln),
                 "loose_key": loose_lot_key(mn, ln), "unit": m_mh.group(3).upper()}], True
    m_ml = re.match(r"^(0[1-6])-(.+)$", s)
    if not m_ml:
        return [], False
    mn = str(int(m_ml.group(1)))
    rest = m_ml.group(2).strip()
    # Split on ',' or '&' and ensure every piece looks like a lot token
    tokens = [t.strip() for t in re.split(r"[,&]", rest) if t.strip()]
    if not tokens or not all(re.fullmatch(r"[0-9A-Za-z.\-]+", t) for t in tokens):
        return [], False
    # Reject plain words (no digits)
    if not all(any(ch.isdigit() for ch in t) for t in tokens):
        return [], False
    out = []
    for t in tokens:
        ln = normalize_lot(t)
        out.append({"map": mn, "lot": ln, "canonical_key": canonical_map_lot(mn, ln),
                    "loose_key": loose_lot_key(mn, ln), "unit": None})
    return out, len(out) > 0
_ACRES_RE = re.compile(r"Acres\s+([\d,]+\.\d+|[\d,]+)")
_DEED_RE = re.compile(r"^B\d+P\d+")
_STATE_ZIP_RE = re.compile(r",\s*[A-Z]{2}\s+\d{5}|\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b")
_TOTALS_RE = re.compile(
    r"^Final Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})"
)
_EXEMPT_CODE_RE = re.compile(r"^\d{2}\s+\S")


def normalize_lot(raw_lot: str) -> str:
    """Normalize commitment-book lot suffix (e.g. '049.2' -> '49.2', '007.42' -> '7.42',
    '005-1' -> '5-1', '049-NL1' -> '49-NL1', '003.1' -> '3.1')."""
    s = raw_lot.strip().upper()
    # Strip leading zeros on numeric components separated by '.' or '-'
    parts = re.split(r"([.\-])", s)
    out = []
    for p in parts:
        if p in (".", "-"):
            out.append(p)
        elif p.isdigit():
            out.append(str(int(p)))
        else:
            m = re.match(r"^0*(\d+)([A-Z]+)$", p)
            if m:
                out.append(f"{int(m.group(1))}{m.group(2)}")
            else:
                out.append(p)
    return "".join(out)


def canonical_map_lot(map_num: str, lot_str: str) -> str | None:
    """Canonical join key '<map>-<lot>' with leading zeros stripped and '-' normalized to '.'
    when comparing numeric sublots (e.g. '02-022-11' and '2-22.11' -> '2-22.11')."""
    if not map_num or not lot_str:
        return None
    m_s = str(int(map_num)) if str(map_num).strip().isdigit() else str(map_num).strip()
    l = str(lot_str).strip().upper()
    # Ignore -NL1 / -E / etc. suffixes only in a separate fallback helper, keep exact here
    l = re.sub(r"\s+", "", l)
    l = normalize_lot(l)
    return f"{m_s}-{l}"


def loose_lot_key(map_num: str, lot_str: str) -> str | None:
    """Loose join key treating '-' and '.' identically for sublot numbers (e.g. '22-11' == '22.11')."""
    ck = canonical_map_lot(map_num, lot_str)
    if not ck:
        return None
    m_s, l = ck.split("-", 1)
    # Collapse e.g. 67-2-1 or 22-11 -> 67.2.1 or 22.11
    l_norm = re.sub(r"(?<=\d)-(?=\d)", ".", l)
    # Strip trailing non-digit tag like .0 -> '' (keep .10 as .10! Wait: 22.1 vs 22.10 distinct)
    return f"{m_s}-{l_norm}"


def parse_pdf(pdf_path: str = COMMITMENT_PDF) -> dict:
    txt = subprocess.check_output(["pdftotext", "-layout", pdf_path, "-"], text=True)
    lines = txt.splitlines()

    records = []
    cur = None
    expected_totals = None

    def flush():
        nonlocal cur
        if cur is None:
            return
        # Finalize left-column fields from cur["left_lines"]
        raw_left = [l.strip() for l in cur["left_lines"] if l.strip()]
        # Split into owner, mailing address, situs, map_lot, deed
        owner_parts = []
        mail_parts = []
        map_lot_raw = None
        map_num = None
        lot_norm = None
        deed_parts = []
        situs = None

        # Find map_lot line index (supports multi-lot lines like "05-014, 015, 016" and "01-094.2 MH1")
        ml_idx = None
        map_lots = []
        for idx, rl in enumerate(raw_left):
            expanded, ok = expand_map_lots(rl)
            if ok:
                ml_idx = idx
                map_lot_raw = rl
                map_lots = expanded
                map_num = expanded[0]["map"]
                lot_norm = expanded[0]["lot"]
                break

        if ml_idx is not None:
            before_ml = raw_left[:ml_idx]
            deed_parts = [x for x in raw_left[ml_idx + 1:] if x]
        else:
            before_ml = raw_left

        # Last line before map_lot (when not a city/state/zip and len >= 2) is typically situs address/road
        if before_ml:
            # Find state/zip line index (end of mailing address)
            sz_idx = None
            for idx, rl in enumerate(before_ml):
                if _STATE_ZIP_RE.search(rl):
                    sz_idx = idx
            if sz_idx is not None and sz_idx + 1 < len(before_ml):
                situs = before_ml[sz_idx + 1]
                pre_situs = before_ml[:sz_idx + 1]
            else:
                pre_situs = before_ml

            # Owner is first line (+ any continuation lines before street/PO Box/care-of/city-state)
            if pre_situs:
                owner_parts.append(pre_situs[0])
                addr_start = len(pre_situs)
                for idx in range(1, len(pre_situs)):
                    rl = pre_situs[idx]
                    if (
                        re.match(r"^(?:\d+|P\.?\s*O\.?\s*BOX|PO\s+BOX|C/O|ATTN|RR\s+\d|HC\s+\d)", rl, re.I)
                        or _STATE_ZIP_RE.search(rl)
                    ):
                        addr_start = idx
                        break
                    # Second owner line vs address line: owner lines rarely contain Rd/St/Ave/Ln/Dr/Way
                    if re.search(r"\b(RD|ROAD|ST|STREET|AVE|AVENUE|LN|LANE|DR|DRIVE|WAY|TRL|TRAIL|HWY|BOX|ROUTE|RT)\b", rl, re.I):
                        addr_start = idx
                        break
                    owner_parts.append(rl)
                mail_parts = pre_situs[addr_start:]

        # Remove trailing commas cleanly when joining owner
        owner = "; ".join(owner_parts) if owner_parts else None
        mailing_addr = ", ".join(mail_parts) if mail_parts else None
        deed_ref = " ".join(deed_parts) if deed_parts else None

        rec = {
            "account": int(cur["account"]),
            "owner": owner,
            "mailing_addr": mailing_addr,
            "situs_addr": situs,
            "map_lot_raw": map_lot_raw,
            "map": map_num,
            "lot": lot_norm,
            "canonical_key": canonical_map_lot(map_num, lot_norm) if map_num and lot_norm else None,
            "loose_key": loose_lot_key(map_num, lot_norm) if map_num and lot_norm else None,
            "map_lots": map_lots,
            "is_multi_lot": len(map_lots) > 1,
            "is_unit_only": any(x.get("unit") for x in map_lots),
            "taxacres": cur["acres"],
            "land_value": cur["land"],
            "building_value": cur["building"],
            "exempt_value": cur["exempt"],
            "total_value": cur["assessment"],
            "tax_amount": cur["tax"],
            "exemptions": cur["exemptions"],
            "deed_ref": deed_ref,
        }
        records.append(rec)
        cur = None

    in_footer = False
    for line in lines:
        s = line.strip()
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
            s.startswith("Waldo")
            and "Real Estate Tax Commitment Book" in s
        ) or ("2026 Tax Commitment" in s and "Page" in s) or (
            s.startswith("Account") and "Name & Address" in s
        ) or (s.startswith("Land") and "Building" in s and "Exempt" in s):
            in_footer = False
            continue
        if in_footer:
            continue

        mh = _HEADER_RE.match(line)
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

        # Parse columns on continuation lines:
        # Left column roughly cols 0..33, middle Acres cols ~32..56, right Exemptions cols ~56+
        left_part = line[:34].strip()
        mid_part = line[30:].strip()
        # Check for "Acres <num>" anywhere past col 28
        ma = _ACRES_RE.search(line[26:])
        if ma:
            cur["acres"] = float(ma.group(1).replace(",", ""))
            # Also capture left column BEFORE "Acres"
            acres_pos = 26 + ma.start()
            lp = line[:acres_pos].strip()
            if lp:
                cur["left_lines"].append(lp)
            after_ac = line[26 + ma.end():].strip()
            if after_ac and _EXEMPT_CODE_RE.match(after_ac):
                cur["exemptions"].append(after_ac)
            continue

        # Check for exemption line on the far right (starts after col 55)
        if len(line) > 55 and _EXEMPT_CODE_RE.match(line[55:].strip()):
            cur["exemptions"].append(line[55:].strip())
            lp = line[:55].strip()
            if lp:
                cur["left_lines"].append(lp)
            continue

        # Plain continuation line (mailing address, situs, map-lot, or multi-line deed ref)
        if s:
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
    by_map = {}
    for r in records:
        k = r["map"] or "NONE"
        by_map[k] = by_map.get(k, 0) + 1

    print(f"Parsed {len(records)} accounts ({with_ml} with map-lot, {with_ac} with acres)")
    print(f"By map: {dict(sorted(by_map.items()))}")
    print(f"Expected totals: {expected_totals}")
    print(f"Parsed sums:     {sums}")
    print(f"Reconciled:      {reconciled}")
    if expected_totals and not reconciled:
        diffs = {k: round(sums[k] - expected_totals[k], 2) for k in sums}
        print(f"DIFFS:           {diffs}")

    # Check duplicate map_lot keys
    from collections import Counter
    ck_counts = Counter(r["canonical_key"] for r in records if r["canonical_key"])
    dups = {k: v for k, v in ck_counts.items() if v > 1}
    print(f"Distinct map-lot keys: {len(ck_counts)}, duplicate keys: {len(dups)}")
    if dups:
        print("Sample duplicate keys:", list(dups.items())[:10])

    # Missing map-lot accounts
    missing_ml = [r for r in records if not r["map_lot_raw"]]
    if missing_ml:
        print(f"Accounts missing map-lot ({len(missing_ml)}):")
        for r in missing_ml[:10]:
            print(f"  acct={r['account']} owner={r['owner']} situs={r['situs_addr']}")

    return {
        "source_url": COMMITMENT_URL,
        "year": 2026,
        "n_accounts": len(records),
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
