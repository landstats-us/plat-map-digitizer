"""Parse Brownville, ME 2026 Real Estate Tax Commitment Book PDF into structured JSON.

Verifies exact dollar-for-dollar reconciliation against the PDF's printed Final Totals:
  Land:       $33,803,000
  Building:   $98,475,700
  Exempt:     $16,564,600
  Assessment: $115,714,100
  Tax:         $1,793,568.55

Brownville map-lot examples (commitment book vs map vector labels):
  '009-001'          -> map '9', lot '1'        (canonical '9-1')
  '006-002-A'        -> map '6', lot '2-A'      (canonical '6-2-A')
  '001-019-3C'       -> map '1', lot '19-3C'    (canonical '1-19-3C')
  '001-003-004-A'    -> map '1', lot '3-4-A'    (canonical '1-3-4-A')
  '004-048-003-008'  -> map '4', lot '48-3-8'   (canonical '4-48-3-8')

Also cross-checks the newer Dec 16, 2026 Owners by Map/Lot report for any accounts
not in the April 1, 2026 commitment book.

Outputs:
  * data/brownville/work/tax_roll_2026.json
"""
from __future__ import annotations
import json
import os
import re
import subprocess
from collections import Counter
import config as C

TAX_ROLL_JSON = os.path.join(C.WORK_DIR, "tax_roll_2026.json")

_HEADER_RE = re.compile(
    r"^\s*(\d+)\s+(.+?)\s{2,}([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})\s*$"
)
_MAPLOT_RE = re.compile(
    r"^(0(?:0[1-9]|1[0-9]|2[0-2]))-(\d+[A-Z]?)(?:-([0-9A-Z]+))?(?:-([0-9A-Z]+))?(?:-([0-9A-Z]+))?$",
    re.I,
)
_MAPLOT_AMP_RE = re.compile(
    r"^(0(?:0[1-9]|1[0-9]|2[0-2]))-([0-9A-Z&\-]+)$",
    re.I,
)
_ACRES_RE = re.compile(r"Acres\s+([\d,]+\.\d+|[\d,]+)")
_STATE_ZIP_RE = re.compile(r",\s*[A-Z]{2}\s+\d{5}|\b[A-Z]{2}\s+\d{5}(?:[-\s]\d{4})?\b", re.I)
_TOTALS_RE = re.compile(
    r"^Final Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})"
)
_EXEMPT_CODE_RE = re.compile(r"^\d{2}\s+\S")
_DEED_RE = re.compile(r"^B\d+P\d+\b", re.I)


def _strip_lz(tok: str) -> str:
    s = tok.strip().upper()
    m = re.fullmatch(r"0*(\d+)([A-Z]*)", s)
    if m:
        return f"{int(m.group(1))}{m.group(2)}"
    return s


def normalize_brownville_map_lot(raw: str) -> dict | None:
    s = raw.strip().upper()
    # Ignore phone numbers or deeds
    if re.fullmatch(r"\d{3}-\d{4}", s):
        return None
    m = _MAPLOT_RE.fullmatch(s)
    if m:
        map_s = str(int(m.group(1)))
        parts = [_strip_lz(g) for g in m.groups()[1:] if g]
        parts = [p for p in parts if p != "0"]
        if not parts:
            return None
        is_secondary = False
        unit = None
        if len(parts) >= 2 and (
            re.fullmatch(r"(?:MH|MHP|ON|ON\d+|BLDG|BLD|GAR|CAMP|CELL|TOW|TOWER|UNIT\d*)", parts[-1])
            or (parts[-1].startswith("ON") and parts[-1][2:].isdigit())
        ):
            is_secondary = True
            unit = parts[-1]
        lot_label = "-".join(parts)
    else:
        ma = _MAPLOT_AMP_RE.fullmatch(s)
        if not ma or "&" not in ma.group(2):
            return None
        map_s = str(int(ma.group(1)))
        # Normalize each '&'-separated chunk (and '-' sub-tokens inside each chunk)
        amp_parts = []
        for chunk in ma.group(2).split("&"):
            sub_toks = [_strip_lz(t) for t in chunk.split("-") if t]
            if not sub_toks:
                return None
            amp_parts.append("-".join(sub_toks))
        lot_label = "&".join(amp_parts)
        is_secondary = False
        unit = None
    canonical_key = f"{map_s}-{lot_label}"
    loose_key = re.sub(r"[^A-Z0-9]", "", canonical_key)
    return {
        "map": map_s,
        "lot": lot_label,
        "unit": unit,
        "canonical_key": canonical_key,
        "loose_key": loose_key,
        "is_unit_only": is_secondary,
    }


def normalize_map_label(sheet: str, lot_str: str | None) -> str | None:
    """Normalize a vector PDF lot label (with or without explicit map prefix) to canonical_key."""
    if not lot_str:
        return None
    s = re.sub(r"\s+", "", str(lot_str).strip().upper())
    s = re.sub(r"^P/?O\.?", "", s)
    if not s or s == "UNK":
        return None
    # Strip leading zeros on each hyphen-separated token
    toks = [_strip_lz(t) for t in s.split("-") if t]
    if not toks:
        return None
    return "-".join(toks)


def _split_columns(line: str) -> tuple[str, str]:
    """Split a TRIO body line into (left_col, right_col) around the Acres/Soft/Mixed/Hard column."""
    for marker in ("Acres", "Soft:", "Mixed:", "Hard:"):
        pos = line.find(marker)
        if pos >= 20:
            return line[:pos].strip(), line[pos:].strip()
    # Two-space split if right column starts around col 25..45
    parts = re.split(r"\s{3,}", line.strip(), maxsplit=1)
    if len(parts) == 2:
        # Handle leading indent: check raw position
        stripped = line.lstrip()
        lead = len(line) - len(stripped)
        if lead >= 24:
            return "", stripped.strip()
        return parts[0].strip(), parts[1].strip()
    stripped = line.lstrip()
    lead = len(line) - len(stripped)
    if lead >= 24:
        return "", stripped.strip()
    return stripped.strip(), ""


def parse_commitment_book(pdf_path: str = C.COMMITMENT_PDF) -> dict:
    txt = subprocess.check_output(["pdftotext", "-layout", pdf_path, "-"], text=True)
    lines = txt.splitlines()

    records: list[dict] = []
    cur: dict | None = None
    expected_totals: dict | None = None

    def flush():
        nonlocal cur
        if cur is None:
            return
        # Finalize left lines
        left = [ln for ln in cur["_left"] if ln]
        right = [ln for ln in cur["_right"] if ln]
        # Extract map-lot raw (usually second-to-last or third-to-last left line)
        ml_raw = None
        ml_info = None
        deed_parts = []
        addr_lines = []
        exemptions = []
        # Find Acres in right lines
        acres = None
        for rln in right:
            ma = _ACRES_RE.search(rln)
            if ma:
                acres = float(ma.group(1).replace(",", ""))
            if _EXEMPT_CODE_RE.match(rln):
                exemptions.append(rln)
            # Check if a deed/note leaked in
            if not ma and _EXEMPT_CODE_RE.match(rln) is None:
                pass
        # Split left lines into mailing address, situs, map_lot_raw, deed_ref
        # First detect explicit map-lot line from bottom up
        ml_idx = None
        for idx in range(len(left) - 1, -1, -1):
            tok = left[idx].strip()
            info = normalize_brownville_map_lot(tok)
            if info is not None:
                ml_raw = tok
                ml_info = info
                ml_idx = idx
                break
        if ml_idx is not None:
            after = left[ml_idx + 1 :]
            before = left[:ml_idx]
            deed_parts = [x for x in after if x]
        else:
            before = left
        # In `before`, lines up to and including state/zip are owner co-name / mailing address;
        # last line before map-lot (after state/zip) is situs_addr
        sz_idx = None
        for idx, ln in enumerate(before):
            if _STATE_ZIP_RE.search(ln):
                sz_idx = idx
        if sz_idx is not None:
            mail_lines = before[: sz_idx + 1]
            situs_lines = before[sz_idx + 1 :]
        else:
            mail_lines = before[:-1] if len(before) > 1 else before
            situs_lines = before[-1:] if len(before) > 1 else []
        # Separate co-owner lines from street mailing address
        owner_parts = [cur["owner"]]
        street_mail = []
        for idx, ln in enumerate(mail_lines):
            if idx == 0 and (
                ln.endswith("(JT)")
                or ln.endswith("(TC)")
                or ln.endswith("&")
                or (
                    re.search(r"^[A-Z]+,", ln)
                    and not re.search(r"\b(PO BOX|P O BOX|BOX|RD|ST|AVE|LN|DR|WAY|ROUTE|HWY|UNIT)\b", ln, re.I)
                    and not re.match(r"^\d", ln)
                )
            ):
                owner_parts.append(ln)
            elif not street_mail and not re.match(r"^(?:\d|PO |P\.?\s*O\.?|BOX|C/O|RFD|RR|HC )", ln, re.I) and idx == 0 and not _STATE_ZIP_RE.search(ln):
                owner_parts.append(ln)
            else:
                street_mail.append(ln)
        # Also pull acreage hint from right column if Acres was missing
        if acres is None:
            for rln in right:
                ma = re.search(r"([\d,]+\.\d+|\d+)\s*AC\b", rln, re.I)
                if ma:
                    acres = float(ma.group(1).replace(",", ""))
                    break

        rec = {
            "account": cur["account"],
            "owner": " ".join(owner_parts),
            "mailing_addr": ", ".join(street_mail) if street_mail else None,
            "situs_addr": ", ".join(situs_lines) if situs_lines else None,
            "land_value": cur["land_value"],
            "building_value": cur["building_value"],
            "exempt_value": cur["exempt_value"],
            "total_value": cur["total_value"],
            "tax_amount": cur["tax_amount"],
            "taxacres": acres,
            "exemptions": exemptions,
            "deed_ref": "; ".join(deed_parts) if deed_parts else None,
            "map_lot_raw": ml_raw,
            "map": ml_info["map"] if ml_info else None,
            "lot": ml_info["lot"] if ml_info else None,
            "unit": ml_info["unit"] if ml_info else None,
            "canonical_key": ml_info["canonical_key"] if ml_info else None,
            "loose_key": ml_info["loose_key"] if ml_info else None,
            "is_unit_only": ml_info["is_unit_only"] if ml_info else False,
        }
        records.append(rec)
        cur = None

    for raw_ln in lines:
        ln = raw_ln.replace("\f", "")
        s = ln.strip()
        if not s:
            continue
        mt = _TOTALS_RE.match(s)
        if mt:
            flush()
            expected_totals = {
                "land_value": int(mt.group(1).replace(",", "")),
                "building_value": int(mt.group(2).replace(",", "")),
                "exempt_value": int(mt.group(3).replace(",", "")),
                "total_value": int(mt.group(4).replace(",", "")),
                "tax_amount": round(float(mt.group(5).replace(",", "")), 2),
            }
            continue
        if (
            s.startswith("Brownville ")
            or s.startswith("Page Totals:")
            or s.startswith("Subtotals:")
            or s.startswith("Account Name & Address")
            or s.startswith("Land  ")
            or "ANNUAL TAX COMMITMENT" in s
        ):
            if s.startswith("Page Totals:") or s.startswith("Subtotals:"):
                flush()
            continue
        mh = _HEADER_RE.match(ln)
        if mh:
            # Verify it isn't a footer/header line with numbers
            acct = int(mh.group(1))
            owner = mh.group(2).strip()
            flush()
            cur = {
                "account": acct,
                "owner": owner,
                "land_value": int(mh.group(3).replace(",", "")),
                "building_value": int(mh.group(4).replace(",", "")),
                "exempt_value": int(mh.group(5).replace(",", "")),
                "total_value": int(mh.group(6).replace(",", "")),
                "tax_amount": round(float(mh.group(7).replace(",", "")), 2),
                "_left": [],
                "_right": [],
            }
            continue
        if cur is not None:
            left_s, right_s = _split_columns(ln)
            # In TRIO layout, Exemption text lines (e.g. '01 Homestead Exempt') sometimes sit right after col ~40
            if left_s and _EXEMPT_CODE_RE.match(left_s) and ("Exempt" in left_s or "Vet" in left_s or "Blind" in left_s):
                cur["_right"].append(left_s)
            elif left_s:
                cur["_left"].append(left_s)
            if right_s:
                cur["_right"].append(right_s)
    flush()

    computed = {
        "land_value": sum(r["land_value"] for r in records),
        "building_value": sum(r["building_value"] for r in records),
        "exempt_value": sum(r["exempt_value"] for r in records),
        "total_value": sum(r["total_value"] for r in records),
        "tax_amount": round(sum(r["tax_amount"] for r in records), 2),
    }

    reconciled = (computed == expected_totals) if expected_totals else False
    with_ml = sum(1 for r in records if r["canonical_key"])
    no_ml = [r for r in records if not r["canonical_key"]]

    # Cross-check Dec 16, 2026 Owners by Map/Lot report for new/missing map-lot keys
    owners_extra = []
    if os.path.exists(C.OWNERS_REPORT_PDF):
        otxt = subprocess.check_output(["pdftotext", "-layout", C.OWNERS_REPORT_PDF, "-"], text=True)
        seen_accts = {r["account"] for r in records}
        for oln in otxt.splitlines():
            m = re.match(r"^\s*(\d+)\s+(\S+)\s+(.+?)\s{2,}(.+?)\s{2,}([\d,.]+)?\s*([\d,]+)\s*$", oln)
            if m:
                acct = int(m.group(1))
                ml = m.group(2)
                if acct not in seen_accts and normalize_brownville_map_lot(ml):
                    owners_extra.append({"account": acct, "map_lot_raw": ml, "line": oln.strip()})

    by_map = Counter(r["map"] for r in records if r["map"])
    data = {
        "source_pdf": C.COMMITMENT_PDF_NAME,
        "source_url": C.COMMITMENT_URL,
        "commitment_date": "2026-04-01",
        "mil_rate": 15.5,
        "record_count": len(records),
        "with_map_lot": with_ml,
        "without_map_lot": len(no_ml),
        "unique_canonical_keys": len({r["canonical_key"] for r in records if r["canonical_key"]}),
        "total_taxacres": round(sum(r["taxacres"] or 0.0 for r in records), 2),
        "expected_totals": expected_totals,
        "computed_totals": computed,
        "reconciled": reconciled,
        "by_map": dict(sorted(by_map.items(), key=lambda kv: int(kv[0]))),
        "owners_report_extra_accounts": owners_extra,
        "records": records,
    }
    C.ensure_dirs()
    with open(TAX_ROLL_JSON, "w") as f:
        json.dump(data, f, indent=2)

    print(
        f"Parsed {len(records)} accounts ({with_ml} with map-lot, {len(no_ml)} without, "
        f"{data['unique_canonical_keys']} unique keys, {data['total_taxacres']} ac)"
    )
    print(f"Expected: {expected_totals}")
    print(f"Computed: {computed}")
    print(f"Reconciled exact dollar-for-dollar: {reconciled}")
    if no_ml:
        print(f"Accounts without map-lot ({len(no_ml)}):", [(r["account"], r["owner"], r["map_lot_raw"]) for r in no_ml[:10]])
    if owners_extra:
        print(f"Extra in Dec 2026 Owners Report ({len(owners_extra)}):", owners_extra[:10])
    if not reconciled:
        raise RuntimeError(f"Tax commitment totals did NOT reconcile! diff={ {k: round(computed[k]-expected_totals[k], 2) for k in expected_totals} }")
    return data


if __name__ == "__main__":
    parse_commitment_book()
