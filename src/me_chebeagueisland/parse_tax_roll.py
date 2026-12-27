"""Parse Chebeague Island, ME 2027 Real Estate Tax Commitment Book (TRIO 12.010).

Verifies exact dollar-for-dollar, penny-for-penny reconciliation against the PDF's
printed Final Totals:
  Land:       $212,894,600
  Building:   $122,080,000
  Exempt:       $2,505,560
  Assessment: $332,469,040
  Tax:          $3,992,953.50

Also extracts reference info for the 3 State-of-Maine tax-exempt I11 outer islands
(I11-001 Stockman, I11-002 Bangs, I11-003 Crow) from I09-001_to_I11-003_cards.pdf.

Chebeague Island map-lot format:
  'I01-058'          -> map 'I01', lot '58'
  'I01-020A'         -> map 'I01', lot '20A'
  'I03-146-001'      -> map 'I03', lot '146-1'
  'I10-005  (A)'     -> map 'I10', lot '5', unit 'A'
  'I10-005-001 (B)'  -> map 'I10', lot '5-1', unit 'B'
  'I00-001'          -> town-wide Central Maine Power Co. utility account

Outputs:
  * data/chebeagueisland/work/tax_roll_2027.json
"""
from __future__ import annotations
import json
import os
import re
import subprocess
import sys
from collections import Counter
import pymupdf
import config as C

TAX_ROLL_JSON = C.TAX_ROLL_JSON

_HEADER_RE = re.compile(
    r"^\s*(\d+)\s+(.+?)\s{2,}([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})\s*$"
)
_MAPLOT_RE = re.compile(
    r"^(I\d{2})-(\d+[A-Z]?)(?:-([0-9A-Z]+))?(?:\s*\(([A-Z0-9]+)\))?$",
    re.I,
)
_MAPLOT_MULTI_RE = re.compile(
    r"^(I\d{2})-([0-9A-Z-]+(?:\s*,\s*[0-9A-Z-]+)+)(?:\s+ON)?$",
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


def normalize_chebeague_map_lot(raw: str) -> dict | None:
    s = raw.strip().upper()
    m = _MAPLOT_RE.fullmatch(s)
    if not m:
        return None
    map_s = m.group(1).upper()  # e.g. 'I01'
    lot_num = _strip_lz(m.group(2))
    sub = (m.group(3) or "").upper()
    unit = (m.group(4) or "").upper() or None

    if not sub:
        lot_label = lot_num
    elif re.fullmatch(r"0*([A-Z]+)", sub):
        letters = re.fullmatch(r"0*([A-Z]+)", sub).group(1)
        lot_label = f"{lot_num}{letters}"
    elif re.fullmatch(r"0+", sub):
        lot_label = lot_num
    elif re.fullmatch(r"0*(\d+)", sub):
        lot_label = f"{lot_num}-{int(sub)}"
    elif re.fullmatch(r"0*(\d+[A-Z]+)", sub):
        lot_label = f"{lot_num}-{_strip_lz(sub)}"
    else:
        lot_label = f"{lot_num}-{sub}"

    canonical_key = f"{map_s}-{lot_label}"
    loose_key = canonical_key.replace("-", "").replace("(", "").replace(")", "")
    return {
        "map": map_s,
        "lot": lot_label,
        "unit": unit,
        "canonical_key": canonical_key,
        "loose_key": loose_key,
        "is_town_wide": map_s == "I00",
    }


def normalize_chebeague_map_lots(raw: str) -> list[dict]:
    """Parse single or comma-separated multi-lot strings like 'I03-065,41,42' or 'I04-008,2-1 ON'."""
    s = raw.strip().upper()
    single = normalize_chebeague_map_lot(s)
    if single is not None:
        return [single]
    m = _MAPLOT_MULTI_RE.fullmatch(s)
    if not m:
        return []
    map_s = m.group(1).upper()
    toks = [t.strip() for t in m.group(2).split(",") if t.strip()]
    out = []
    for tok in toks:
        parsed = normalize_chebeague_map_lot(f"{map_s}-{tok}")
        if parsed is not None:
            out.append(parsed)
    return out


def normalize_map_label(lot_str: str | None) -> str | None:
    if not lot_str:
        return None
    s = re.sub(r"\s+", "", str(lot_str).strip().upper())
    s = re.sub(r"\([A-Z0-9]+\)$", "", s)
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
    ms = str(map_num).strip().upper()
    m = re.fullmatch(r"I0*(\d+)", ms)
    if m:
        ms = f"I{int(m.group(1)):02d}"
    return f"{ms}-{nl}"


def loose_lot_key(map_num: str, lot_str: str | None) -> str | None:
    ck = canonical_map_lot(map_num, lot_str)
    return ck.replace("-", "").replace("(", "").replace(")", "") if ck else None


def parse_exempt_i11_cards(pdf_path: str = C.CARDS_I09_I11_PDF) -> list[dict]:
    """Extract reference records for I11-001..003 from town tax cards PDF."""
    if not os.path.exists(pdf_path):
        return []
    doc = pymupdf.open(pdf_path)
    out = []
    seen = set()
    for page in doc:
        lines = [l.strip() for l in page.get_text("text").splitlines() if l.strip()]
        if "Map Lot" not in lines:
            continue
        ml = None
        acct = None
        for i, l in enumerate(lines):
            if l == "Map Lot" and i + 1 < len(lines):
                ml = lines[i + 1]
            elif l == "Account" and i + 1 < len(lines) and lines[i + 1].isdigit():
                acct = int(lines[i + 1])
        if not ml or not ml.startswith("I11-") or ml in seen:
            continue
        seen.add(ml)
        # Extract owner, mailing, deed, situs
        owner_lines = []
        situs = None
        deed = None
        for i, l in enumerate(lines):
            if l == "Notes:" and i + 1 < len(lines):
                situs = lines[i + 1]
            if re.match(r"^B\d+P\d+", l):
                deed = l
        # Owner sits after date line like '10/27/2016' and before deed
        start = None
        for i, l in enumerate(lines):
            if re.match(r"^\d{2}/\d{2}/\d{4}$", l):
                start = i + 1
                break
        if start is not None:
            for l in lines[start:]:
                if re.match(r"^B\d+P\d+", l) or l.startswith("Inspection"):
                    break
                owner_lines.append(l)
        parsed = normalize_chebeague_map_lot(ml)
        if not parsed:
            continue
        # Separate owner vs mailing address
        owner = owner_lines[0] if owner_lines else None
        mail = ", ".join(owner_lines[1:]) if len(owner_lines) > 1 else None
        out.append({
            "account": acct,
            "map_lot_raw": ml,
            "map": parsed["map"],
            "lot": parsed["lot"],
            "canonical_key": parsed["canonical_key"],
            "owner": owner,
            "mailing_addr": mail,
            "situs_addr": situs,
            "deed_ref": deed,
            "source_url": C.CARDS_I09_I11_URL,
            "note": "Tax-exempt State of Maine parcel (from official town tax card PDF; absent from taxable commitment book).",
        })
    return sorted(out, key=lambda r: r["canonical_key"])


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
        parsed_mls = []
        situs = None

        ml_idx = None
        for idx, rl in enumerate(raw_left):
            mls = normalize_chebeague_map_lots(rl)
            if mls:
                ml_idx = idx
                map_lot_raw = re.sub(r"\s+", " ", rl.strip())
                parsed_mls = mls
                break
        parsed_ml = parsed_mls[0] if parsed_mls else None

        if ml_idx is not None:
            before_ml = raw_left[:ml_idx]
            deed_parts = [x for x in raw_left[ml_idx + 1:] if x]
        else:
            before_ml = raw_left

        if before_ml:
            sz_idx = None
            for idx, rl in enumerate(before_ml):
                # Town commitment PDF sometimes wraps zip onto its own line!
                if _STATE_ZIP_RE.search(rl) or re.fullmatch(r"\d{5}(?:-\d{4})?", rl):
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
                        or re.fullmatch(r"\d{5}(?:-\d{4})?", rl)
                        or re.search(
                            r"\b(RD|ROAD|ST|STREET|AVE|AVENUE|LN|LANE|DR|DRIVE|WAY|TRL|TRAIL|HWY|BOX|ROUTE|RT|PKWY|COURT|CT|CIR|CIRCLE|PL|PLACE|SQ|SQUARE|APT|SUITE)\b",
                            rl, re.I,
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
            "is_town_wide": bool(parsed_ml["is_town_wide"]) if parsed_ml else False,
            "canonical_key": parsed_ml["canonical_key"] if parsed_ml else None,
            "loose_key": parsed_ml["loose_key"] if parsed_ml else None,
            "map_lots": parsed_mls,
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
            ("Real Estate Tax Commitment Book" in s and s.startswith("Chebeague"))
            or ("TAX COMMITMENT" in s and "Page" in s)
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

        # Strip right-hand installment tax lines like "1,994.86 (1)" / "10,636.66"
        # Do NOT strip acreage values on lines containing "Acres"!
        if "Acres" not in line_clean:
            line_no_inst = re.sub(r"\s{5,}[\d,]+\.\d{2}(?:\s*\([12]\))?\s*$", "", line_clean)
        else:
            line_no_inst = re.sub(r"\s{5,}[\d,]+\.\d{2}\s*\([12]\)\s*$", "", line_clean)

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

        if len(line_no_inst) > 55 and _EXEMPT_CODE_RE.match(line_no_inst[55:].strip()):
            cur["exemptions"].append(line_no_inst[55:].strip())
            lp = line_no_inst[:55].strip()
            if lp:
                cur["left_lines"].append(lp)
            continue

        ls = line_no_inst.strip()
        if ls:
            cur["left_lines"].append(ls)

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

    exempt_cards = parse_exempt_i11_cards()
    print(f"Parsed {len(exempt_cards)} exempt I11 reference cards: {[c['canonical_key'] for c in exempt_cards]}")

    return {
        "source_url": C.COMMITMENT_URL,
        "year": 2027,
        "commitment_date": "2026-08-10",
        "n_accounts": len(records),
        "n_distinct_map_lots": len(ck_counts),
        "reconciled": reconciled,
        "expected_totals": expected_totals,
        "parsed_sums": sums,
        "by_map": dict(sorted(by_map.items())),
        "exempt_i11_cards": exempt_cards,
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
