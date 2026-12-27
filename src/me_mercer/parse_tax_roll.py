"""Parse Mercer, ME 2026 Real Estate Tax Commitment Book PDF into structured JSON.

Verifies exact dollar-for-dollar reconciliation against the PDF's printed Final Totals
(printed 07/16/2026; mil rate 10.100):
  Land:       $62,474,900
  Building:   $69,418,400
  Exempt:      $6,480,000
  Assessment: $125,413,300
  Tax:         $1,266,674.33

Mercer map-lot examples:
  '01-01-0'         -> map '1',  lot '1'
  '01-05-01'        -> map '1',  lot '5-1'
  '04-01-B-01'      -> map '4',  lot '1B-1'
  '04-04-B'         -> map '4',  lot '4B'
  '07-42-01-A'      -> map '7',  lot '42-1A'
  '08-03-01-01-02'  -> map '8',  lot '3-1-1-2'
  '06-25-ON'        -> map '6',  lot '25'  (unit='ON', secondary account)
  '02-08-07+08-08'  -> map '2',  lot '8-7' (multi_lot_raw kept for secondary linkage)
  '01-999-0'        -> Central Maine Power utility account (non-parcel)

Outputs:
  * data/mercer/intermediate/tax_roll_2026.json
"""
from __future__ import annotations
import json
import re
import subprocess
import config as C

_HEADER_RE = re.compile(
    r"^\s*(\d+)\s+(.+?)\s{2,}([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})\s*$"
)
_MAPLOT_RE = re.compile(
    r"^(\d{1,2})-([0-9A-Z]+(?:-[0-9A-Z]+)*)(?:\+([0-9A-Z]+(?:-[0-9A-Z]+)*))?$",
    re.I,
)
_ACRES_RE = re.compile(r"Acres\s+([\d,]+\.\d+|[\d,]+)")
_TOTALS_RE = re.compile(
    r"^Final Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})"
)
_EXEMPT_CODE_RE = re.compile(r"^\d{2}\s+[A-Za-z]")


def _strip_lz_part(tok: str) -> str:
    s = tok.strip().upper()
    m = re.fullmatch(r"0*(\d+)([A-Z]*)", s)
    if m:
        return f"{int(m.group(1))}{m.group(2)}"
    return s


def _normalize_lot_tokens(tokens: list[str]) -> tuple[str, str | None, bool]:
    """Combine TRIO sub-tokens into canonical lot label + optional unit flag."""
    unit = None
    is_unit_only = False
    parts = [t.strip().upper() for t in tokens if t.strip()]
    # Detect ON/0N/MH/NL unit suffix
    if parts and parts[-1] in ("ON", "0N", "MH", "NL"):
        unit = "ON" if parts[-1] == "0N" else parts[-1]
        is_unit_only = True
        parts.pop()
    # Drop trailing all-zero sub-segments (e.g. ['01', '0'] -> ['01'])
    while len(parts) > 1 and re.fullmatch(r"0+", parts[-1]):
        parts.pop()
    # Strip leading zeros from numeric tokens; attach standalone single letter ('A', 'B', 'C')
    # to the preceding numeric token so '04-04-B' -> '4B', '04-01-B-01' -> '1B-1', '07-42-01-A' -> '42-1A'.
    cleaned: list[str] = []
    for p in parts:
        if re.fullmatch(r"[A-Z]", p) and cleaned:
            cleaned[-1] = cleaned[-1] + p
        else:
            cleaned.append(_strip_lz_part(p))
    return "-".join(cleaned), unit, is_unit_only


def normalize_mercer_map_lot(raw: str | None) -> dict | None:
    if not raw:
        return None
    s = re.sub(r"\s+", " ", str(raw).strip().upper())
    s = re.sub(r"\s*-\s*", "-", s)
    # Exclude deed refs (e.g., B3033P336) or phone numbers or ZIP codes
    if re.search(r"\bB\d+P\d+\b", s):
        return None
    m = _MAPLOT_RE.fullmatch(s)
    if not m:
        return None
    map_num = int(m.group(1))
    if not (1 <= map_num <= 15):
        return None
    map_s = str(map_num)
    # Ensure at least one numeric token follows map
    lot_tokens = m.group(2).split("-")
    if not lot_tokens or not re.match(r"^\d+", lot_tokens[0]):
        return None
    # Guard against street numbers/dates like '07-16-2026'
    if any(re.fullmatch(r"\d{4}", t) for t in lot_tokens):
        return None
    lot_label, unit, is_unit_only = _normalize_lot_tokens(lot_tokens)
    extra_keys = []
    if m.group(3):
        ex_toks = m.group(3).split("-")
        ex_label, _, _ = _normalize_lot_tokens(ex_toks)
        extra_keys.append(f"{map_s}-{ex_label}")
    canonical_key = f"{map_s}-{lot_label}"
    return {
        "map": map_s,
        "lot": lot_label,
        "unit": unit,
        "is_unit_only": is_unit_only,
        "canonical_key": canonical_key,
        "loose_key": canonical_key.replace("-", ""),
        "extra_keys": extra_keys,
    }


def _clean_int(s: str) -> int:
    return int(s.replace(",", ""))


def parse_pdf(pdf_path: str = C.COMMITMENT_PDF) -> dict:
    txt = subprocess.check_output(["pdftotext", "-layout", pdf_path, "-"], text=True)
    lines = txt.splitlines()

    records = []
    cur = None
    expected_totals = None
    mil_rate = None
    printed_date = None

    def flush():
        nonlocal cur
        if cur is None:
            return
        raw_left = [l.strip() for l in cur["left_lines"] if l.strip()]
        # Drop pure tree-growth summary lines if they leaked into left_lines
        filtered_left = []
        for rl in raw_left:
            if re.match(r"^(?:Soft|Mixed|Hard):\s", rl):
                continue
            if re.fullmatch(r"\d+/\d+(?:-\d+)?", rl):  # e.g. '1/4', '1/7-1' map cross-refs
                continue
            filtered_left.append(rl)

        map_lot_raw = None
        parsed_ml = None
        ml_idx = None
        for idx, rl in enumerate(filtered_left):
            # Look from bottom up (map-lot sits right above deed ref)
            ml = normalize_mercer_map_lot(rl)
            if ml is not None:
                ml_idx = idx
                map_lot_raw = rl
                parsed_ml = ml
        if ml_idx is not None:
            before_ml = filtered_left[:ml_idx]
            deed_parts = [x for x in filtered_left[ml_idx + 1:] if x]
        else:
            before_ml = filtered_left
            deed_parts = []

        owner_parts, mail_parts = [], []
        situs = None
        if before_ml:
            sz_idx = None
            for idx, rl in enumerate(before_ml):
                if (
                    re.search(r"\b(?:[A-Z]{2}|MAINE)\s+\d{5}(?:[-\s]\d{4})?\b", rl, re.I)
                    or re.fullmatch(r"\d{5}(?:-\d{4})?", rl)
                    or re.search(r"\b[A-Z]\d[A-Z]\s*\d[A-Z]\d\b", rl)
                ):
                    sz_idx = idx
            if sz_idx is not None and sz_idx + 1 < len(before_ml):
                situs = " ".join(before_ml[sz_idx + 1:])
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
                            r"^(?:\d+|P\.?\s*O\.?\s*BOX|PO\s+BOX|C/O|ATTN|RR\s+\d|HC\s+\d|LOT\s+\d|SUITE\s+|UNIT\s+|APT\s+)",
                            rl,
                            re.I,
                        )
                        or re.search(r"\b(?:[A-Z]{2}|MAINE)\s+\d{5}", rl, re.I)
                        or re.fullmatch(r"\d{5}(?:-\d{4})?", rl)
                        or re.search(
                            r"\b(RD|ROAD|ST|STREET|AVE|AVENUE|LN|LANE|DR|DRIVE|WAY|TRL|TRAIL|HWY|ROUTE|RT|PKWY|BLVD|PL|CT|CIR|TER|LOOP|BOX)\b",
                            rl,
                            re.I,
                        )
                    ):
                        addr_start = idx
                        break
                    owner_parts.append(rl)
                mail_parts = pre_situs[addr_start:]

        is_utility = map_lot_raw == "01-999-0"
        records.append({
            "account": int(cur["account"]),
            "owner": "; ".join(owner_parts) if owner_parts else None,
            "mailing_addr": ", ".join(mail_parts) if mail_parts else None,
            "situs_addr": situs,
            "map_lot_raw": map_lot_raw,
            "map": parsed_ml["map"] if parsed_ml else None,
            "lot": parsed_ml["lot"] if parsed_ml else None,
            "unit": parsed_ml["unit"] if parsed_ml else None,
            "is_unit_only": bool(parsed_ml["is_unit_only"]) if parsed_ml else False,
            "is_utility": is_utility,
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
            "raw_left": raw_left,
        })
        cur = None

    for raw_line in lines:
        line = raw_line.replace("\x0c", "")
        st = line.strip()
        if not st:
            continue
        if "Real Estate Tax Commitment Book" in line:
            flush()
            if mil_rate is None:
                mm = re.search(r"-\s*(\d+\.\d+)", line)
                if mm:
                    mil_rate = float(mm.group(1))
            if printed_date is None:
                dm = re.search(r"(\d{2}/\d{2}/\d{4})", line)
                if dm:
                    printed_date = dm.group(1)
            continue
        if "2026 Real Estate Taxes" in st or st.startswith("Account Name & Address"):
            continue
        if re.match(r"^\d{1,2}:\d{2}\s+[AP]M\b", st):
            continue
        tm = _TOTALS_RE.match(st)
        if tm:
            flush()
            expected_totals = {
                "land": _clean_int(tm.group(1)),
                "building": _clean_int(tm.group(2)),
                "exempt": _clean_int(tm.group(3)),
                "assessment": _clean_int(tm.group(4)),
                "tax": float(tm.group(5).replace(",", "")),
            }
            continue
        if st.startswith("Page Totals:") or st.startswith("Subtotals:") or re.match(r"^Land\s+Building\s+Exempt", st):
            flush()
            continue

        hm = _HEADER_RE.match(line)
        if hm:
            flush()
            cur = {
                "account": hm.group(1),
                "left_lines": [hm.group(2).strip()],
                "land": _clean_int(hm.group(3)),
                "building": _clean_int(hm.group(4)),
                "exempt": _clean_int(hm.group(5)),
                "assessment": _clean_int(hm.group(6)),
                "tax": float(hm.group(7).replace(",", "")),
                "acres": None,
                "exemptions": [],
            }
            continue

        if cur is None:
            continue

        # Handle 'Acres <num>' lines (may have left-side address & right-side exemption code)
        am = _ACRES_RE.search(line)
        if am:
            cur["acres"] = float(am.group(1).replace(",", ""))
            left = line[:am.start()].strip()
            if left:
                cur["left_lines"].append(left)
            right = line[am.end():].strip()
            if _EXEMPT_CODE_RE.match(right):
                cur["exemptions"].append(right)
            continue

        # Handle Tree Growth lines: 'Soft:  0.00  0' etc. (keep any left-side address text!)
        tgm = re.search(r"\b(?:Soft|Mixed|Hard):\s+[\d,.]+", line)
        if tgm:
            left = line[:tgm.start()].strip()
            if left:
                cur["left_lines"].append(left)
            continue

        # Handle right-side exemption code lines
        em = re.search(r"^(.*?)\s{3,}(\d{2}\s+[A-Za-z].*)$", line)
        if em:
            left = em.group(1).strip()
            if left:
                cur["left_lines"].append(left)
            cur["exemptions"].append(em.group(2).strip())
            continue

        if re.match(r"^\s{35,}\d{2}\s+[A-Za-z]", line):
            cur["exemptions"].append(st)
            continue

        cur["left_lines"].append(st)

    flush()

    sums = {
        "land": sum(r["land_value"] for r in records),
        "building": sum(r["building_value"] for r in records),
        "exempt": sum(r["exempt_value"] for r in records),
        "assessment": sum(r["total_value"] for r in records),
        "tax": round(sum(r["tax_amount"] for r in records), 2),
    }
    reconciled = (expected_totals is not None) and (sums == expected_totals)

    no_ml = [r for r in records if not r["canonical_key"]]
    dups: dict[str, list[int]] = {}
    for r in records:
        if r["canonical_key"]:
            dups.setdefault(r["canonical_key"], []).append(r["account"])
    dup_keys = {k: v for k, v in dups.items() if len(v) > 1}

    out = {
        "town": "Mercer, ME",
        "year": 2026,
        "printed_date": printed_date,
        "mil_rate": mil_rate,
        "source_url": C.COMMITMENT_URL,
        "n_accounts": len(records),
        "expected_totals": expected_totals,
        "parsed_totals": sums,
        "reconciled": reconciled,
        "no_map_lot_count": len(no_ml),
        "duplicate_canonical_keys": dup_keys,
        "records": records,
    }
    C.ensure_dirs()
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Parsed {len(records)} accounts -> {C.TAX_ROLL_JSON}")
    print(f"  printed_date={printed_date}, mil_rate={mil_rate}, reconciled={reconciled}")
    print(f"  expected={expected_totals}")
    print(f"  parsed  ={sums}")
    print(f"  no_map_lot={len(no_ml)}, dup_keys={dup_keys}")
    for r in no_ml:
        print(f"    NO_ML acct={r['account']} val=${r['total_value']:,} owner={r['owner']} raw={r['raw_left']}")
    if not reconciled:
        raise SystemExit("ERROR: Commitment book totals did NOT reconcile!")


if __name__ == "__main__":
    parse_pdf()
