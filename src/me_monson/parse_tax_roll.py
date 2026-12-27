"""Parse Monson, ME 2025 Real Estate Tax Commitment Book PDF into structured JSON.

Verifies exact dollar-for-dollar reconciliation against the PDF's printed Final Totals
(committed/printed 08/15/2025; mil rate 25.120):
  Land:       $43,482,720
  Building:   $40,751,723
  Exempt:      $3,927,680
  Assessment: $80,306,763
  Tax:         $2,017,305.94

Monson map-lot examples:
  '020-034'         -> map '20', lot '34'
  '008-047-010'     -> map '8',  lot '47-10'
  '011-026-002-001' -> map '11', lot '26-2-1'
  '001-002-000-000' -> map '1',  lot '2'      (trailing zero sub-segments dropped)
  '008-050-01'      -> map '8',  lot '50-1'

Outputs:
  * data/monson/work/tax_roll_2025.json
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
    r"^(0(?:0[1-9]|1[0-9]|2[0-9]))-(\d+[A-Z]?)(?:-([0-9A-Z]+))?(?:-([0-9A-Z]+))?(?:[-\s]+(0N|ON|MH|NL))?$",
    re.I,
)
_ACRES_RE = re.compile(r"Acres\s+([\d,]+\.\d+|[\d,]+)")
_STATE_ZIP_RE = re.compile(r"\b[A-Z]{2}\s+\d{5}(?:[-\s]\d{4})?\b|\bMAINE\s+\d{5}\b|\b\d{5}\b", re.I)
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


def normalize_monson_map_lot(raw: str | None) -> dict | None:
    if not raw:
        return None
    s = re.sub(r"\s+", " ", str(raw).strip().upper())
    s = re.sub(r"\s*-\s*", "-", s)
    # Catch 4-segment or 3-segment strings ending in unit tag
    s = re.sub(r"\s+(0N|ON|MH|NL)$", r"-\1", s)
    m = _MAPLOT_RE.fullmatch(s)
    if not m:
        return None
    map_s = str(int(m.group(1)))
    parts = [_strip_lz(m.group(2))]
    for grp in (m.group(3), m.group(4)):
        if grp:
            parts.append(_strip_lz(grp))
    unit = (m.group(5) or "").upper() or None
    if unit == "0N":
        unit = "ON"
    # If sub-segment is ON/0N/MH/NL, move it to unit
    if len(parts) > 1 and parts[-1] in ("ON", "0N", "MH", "NL"):
        unit = "ON" if parts[-1] == "0N" else parts[-1]
        parts.pop()
    # If 3+ segments end in -099/-098/-097 (or -99/-98/-97), TRIO uses that for
    # secondary building-on-leased-land / improvement-only accounts on the parent lot.
    is_secondary = unit in ("ON", "MH", "NL")
    if len(parts) >= 3 and parts[-1] in ("97", "98", "99"):
        unit = f"SUB{parts[-1]}"
        is_secondary = True
        parts.pop()
    # Drop trailing all-zero sub-segments (e.g. 001-002-000-000 -> 1-2, 011-002-002-000 -> 11-2-2)
    while len(parts) > 1 and parts[-1] == "0":
        parts.pop()
    lot_label = "-".join(parts)
    canonical_key = f"{map_s}-{lot_label}"
    return {
        "map": map_s,
        "lot": lot_label,
        "unit": unit,
        "canonical_key": canonical_key,
        "loose_key": canonical_key.replace("-", ""),
        "is_unit_only": is_secondary,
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

    def flush():
        nonlocal cur
        if cur is None:
            return
        raw_left = [l.strip() for l in cur["left_lines"] if l.strip()]
        map_lot_raw = None
        parsed_ml = None
        ml_idx = None
        for idx, rl in enumerate(raw_left):
            ml = normalize_monson_map_lot(rl)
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
            deed_parts = []

        owner_parts, mail_parts = [], []
        situs = None
        if before_ml:
            # Find last line before map-lot that looks like a ZIP/state line or postal code line
            # Note: sometimes DOUGLAS/DOVER-FOXCROFT wraps '04426' onto its own line!
            sz_idx = None
            for idx, rl in enumerate(before_ml):
                if re.search(r"\b(?:[A-Z]{2}|MAINE)\s+\d{5}(?:[-\s]\d{4})?\b", rl, re.I) or re.fullmatch(r"\d{5}(?:-\d{4})?", rl) or re.search(r"\b[A-Z]\d[A-Z]\s*\d[A-Z]\d\b", rl):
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
                        re.match(r"^(?:\d+|P\.?\s*O\.?\s*BOX|PO\s+BOX|C/O|ATTN|RR\s+\d|HC\s+\d|LOT\s+\d|SUITE\s+|UNIT\s+|APT\s+)", rl, re.I)
                        or re.search(r"\b(?:[A-Z]{2}|MAINE)\s+\d{5}", rl, re.I)
                        or re.fullmatch(r"\d{5}(?:-\d{4})?", rl)
                        or re.search(r"\b(RD|ROAD|ST|STREET|AVE|AVENUE|LN|LANE|DR|DRIVE|WAY|TRL|TRAIL|HWY|ROUTE|RT|PKWY|BLVD|PL|CT|CIR|TER|LOOP|BOX)\b", rl, re.I)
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
            "raw_left": raw_left,
        })
        cur = None

    skip_headers = (
        "11:08 AM",
        "Account Name & Address",
        "Page Totals:",
        "Subtotals:",
        "Final Totals:",
    )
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
        if any(st.startswith(h) for h in skip_headers) or st.startswith("Land      ") or re.match(r"^Land\s+Building\s+Exempt", st):
            if st.startswith("Page Totals:") or st.startswith("Subtotals:") or st.startswith("Monson "):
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

        # Split line around 'Acres' or right-hand exemption description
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

        # Check right-side exemption code (usually indented >= 45 chars or preceded by 3+ spaces)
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
    dups = {}
    for r in records:
        if r["canonical_key"]:
            dups.setdefault(r["canonical_key"], []).append(r["account"])
    dup_keys = {k: v for k, v in dups.items() if len(v) > 1}

    out = {
        "town": "Monson, ME",
        "year": 2025,
        "commitment_date": "2025-08-15",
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
    print(f"  mil_rate={mil_rate}, reconciled={reconciled}")
    print(f"  expected={expected_totals}")
    print(f"  parsed  ={sums}")
    print(f"  no_map_lot={len(no_ml)}, dup_keys={dup_keys}")
    for r in no_ml:
        print(f"    NO_ML acct={r['account']} val=${r['total_value']:,} owner={r['owner']} raw={r['raw_left']}")
    if not reconciled:
        raise SystemExit("ERROR: Commitment book totals did NOT reconcile!")


if __name__ == "__main__":
    parse_pdf()
