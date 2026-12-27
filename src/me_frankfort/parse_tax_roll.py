"""Parse Frankfort, ME 2026 Real Estate Tax Commitment Book PDF into structured JSON.

Reconciles exactly against the printed Final Totals on page 165:
  Land:       $33,286,109
  Building:   $72,761,297
  Exempt:      $7,691,783
  Assessment: $98,355,623
  Tax:        $1,583,525.66

Outputs:
  * data/frankfort/work/tax_roll_2026.json
"""
from __future__ import annotations
import json
import os
import re
import subprocess
import sys
import config as C

EXPECTED_TOTALS = {
    "land_value": 33286109,
    "building_value": 72761297,
    "exempt_value": 7691783,
    "total_value": 98355623,
    "tax_amount": 1583525.66,
}

_HEADER_RE = re.compile(
    r"^\s*(\d+)\s{2,}(.+?)\s{2,}([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})\s*$"
)
_ACRES_RE = re.compile(r"\bAcres\s+([\d,]+\.\d+|[\d,]+)", re.I)
_EXEMPT_RE = re.compile(r"(\d{2}\s+[A-Z][A-Z0-9 ./&-]{1,35}?)(?:\s{2,}|$)")
_DEED_RE = re.compile(r"^(B\d+P[0-9A-Za-z]+)(?:\s+(\d{2}/\d{2}/\d{4}))?")
_DEED_ALT_RE = re.compile(r"^(?:BK|BOOK)?\s*(\d+)[/\s-]*P[G.]*\s*([0-9A-Za-z]+)(?:\s+(\d{2}/\d{2}/\d{4}))?", re.I)
_STATE_ZIP_RE = re.compile(r"\b([A-Z]{2})\s+(\d{5}(?:-\d{4})?)\s*$")
_TOTALS_RE = re.compile(
    r"^\s*Final Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})"
)
_PAGE_TOTAL_RE = re.compile(r"^\s*(?:Page Totals|Subtotals):")
_PAGE_HDR_RE = re.compile(
    r"^\s*(?:Frankfort\s+Real Estate Tax Commitment Book|\d+:\d+\s+[AP]M\s+2026 Property Tax|Account\s+Name\s*&|Land\s+Building\s+Exempt)"
)
_MAP_LOT_LINE_RE = re.compile(
    r"^(0\d{2}|500\d{2}|\d{1,2})-([0-9A-Za-z.\-]+(?:\s*[-,&/]\s*[0-9A-Za-z.\-]+)*)(?:\s+(.*))?$"
)


def _money_int(s: str) -> int:
    return int(s.replace(",", ""))


def _money_float(s: str) -> float:
    return float(s.replace(",", ""))


def normalize_lot(raw_lot: str) -> str:
    """Normalize lot suffix: '002-1' -> '2-1', '002-A' -> '2-A', '036-1B' -> '36-1B'."""
    s = raw_lot.strip().upper()
    s = re.sub(r"\s+", "", s)
    parts = re.split(r"([.\-/])", s)
    out = []
    for p in parts:
        if p in (".", "-", "/"):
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
    if not map_num or not lot_str:
        return None
    ms = str(int(map_num)) if str(map_num).strip().isdigit() else str(map_num).strip()
    return f"{ms}-{normalize_lot(lot_str)}"


def loose_lot_key(map_num: str, lot_str: str) -> str | None:
    ck = canonical_map_lot(map_num, lot_str)
    if not ck:
        return None
    ms, lt = ck.split("-", 1)
    # Remove punctuation differences between sublots: '2-1' == '2.1', '1A' vs '1-A'
    lt = re.sub(r"[.\-/]", "-", lt)
    lt = re.sub(r"(\d)-([A-Z])\b", r"\1\2", lt)
    return f"{ms}-{lt}"


def parse_map_lot_token(s: str) -> tuple[list[dict], bool]:
    """Parse TRIO map-lot lines like '001-002-1', '001-002-A', '013-025', '005-014, 015',
    '002-001 & 002', '001-002-1 MH1', '50003-036-1B'."""
    line = s.strip()
    if not line or re.search(r"\b(?:RD|ROAD|ST|STREET|LN|LANE|AVE|DR|DRIVE|WAY|HILL|LAKE|POND|RT|ROUTE|PO BOX)\b", line, re.I):
        return [], False
    # Handle unit suffixes like 'MH', 'ON', 'BLDG', 'LOT'
    unit = None
    m_unit = re.match(r"^((?:0\d{2}|500\d{2})-[0-9A-Za-z.\-]+)\s*(?:\(([^)]+)\)|\s+(MH\d*|NL\d*|ON(?:-\d+)?|BLDG\d*|CAMP\d*|LOT\d*|CABIN\d*|SLIP\d*|[A-Z]{1,3}\d+))$", line, re.I)
    if m_unit:
        line = m_unit.group(1)
        unit = (m_unit.group(2) or m_unit.group(3)).upper()
    m = re.match(r"^(0\d{2}|500\d{2})-([0-9A-Za-z.\-]+(?:\s*[,&]\s*[0-9A-Za-z.\-]+)*)$", line)
    if not m:
        return [], False
    raw_map = m.group(1)
    # Normalize known commitment-book typo 50003-036-1B -> map 3
    map_num = "3" if raw_map == "50003" else (raw_map if raw_map.startswith("5") else str(int(raw_map)))
    rest = m.group(2).strip()
    # Split on ',' or '&' for multi-lot records (e.g. '005-014, 015')
    tokens = [t.strip() for t in re.split(r"[,&]", rest) if t.strip()]
    if not tokens or not all(re.fullmatch(r"[0-9A-Za-z.\-]+", t) and any(c.isdigit() for c in t) for t in tokens):
        return [], False
    out = []
    for t in tokens:
        ln = normalize_lot(t)
        out.append({
            "map_raw": raw_map,
            "map": map_num,
            "lot": ln,
            "canonical_key": canonical_map_lot(map_num, ln),
            "loose_key": loose_lot_key(map_num, ln),
            "unit": unit,
        })
    return out, True


def _finalize_record(rec: dict) -> dict:
    body = rec.pop("_body")
    owners = []
    mailing_parts = []
    situs_parts = []
    exemptions = []
    deed_ref = None
    sale_date = None
    map_lot_raw = None
    map_lots = []
    acres = None

    # First pass: extract right-hand Acres and Exemption snippets, clean left column
    left_lines = []
    saw_blank_after_mail = False
    for raw in body:
        ln = raw.rstrip()
        # Strip leading account-column indent (~10 spaces)
        s = ln.strip()
        if not s:
            left_lines.append("")
            continue
        # Check for Acres anywhere on line
        ma = _ACRES_RE.search(ln)
        if ma:
            acres = float(ma.group(1).replace(",", ""))
        # Remove right-hand columns (Acres / Exemption start around col >= 32)
        if len(ln) > 36:
            right = ln[36:]
            left = ln[:36].strip()
            # Also catch exemption code in right column (e.g. '21 HOMESTEAD EX')
            exm = re.search(r"\b(\d{2}\s+[A-Z][A-Z0-9 ./&-]+)\s*$", right.strip())
            if exm and "ACRES" not in exm.group(1).upper():
                exemptions.append(exm.group(1).strip())
            elif re.search(r"\b(HOMESTEAD|VETERAN|TREE GROWTH|FARMLAND|OPEN SPACE|BLIND|PARSONAGE|MUNICIPAL|BENEVOLENT|CHURCH|EXEMPT)\b", right, re.I):
                rt = re.sub(r"Acres\s+[\d,.]+", "", right, flags=re.I).strip()
                if rt:
                    exemptions.append(rt)
            # If Acres starts inside col < 36, split before Acres
            if "Acres" in left:
                left = left[:left.index("Acres")].strip()
            left_lines.append(left)
        else:
            if "Acres" in s:
                s = s[:s.index("Acres")].strip()
            left_lines.append(s)

    # Walk cleaned left_lines to assign map/lot, deed, owner, mailing, situs
    non_empty = [(i, x) for i, x in enumerate(left_lines) if x]
    # Scan from bottom for deed_ref and map_lot_raw
    used_idx = set()
    for i, x in reversed(non_empty):
        if deed_ref is None:
            md = _DEED_RE.match(x)
            if md:
                deed_ref = md.group(1)
                if md.group(2):
                    sale_date = md.group(2)
                used_idx.add(i)
                continue
        if map_lot_raw is None:
            mls, ok = parse_map_lot_token(x)
            if ok:
                map_lot_raw = x
                map_lots = mls
                used_idx.add(i)
                continue
        # Stop scanning once we hit zip code or address well above
        if _STATE_ZIP_RE.search(x):
            break

    # Remaining lines: owner(s) + mailing address (up to and including CITY ST ZIP) + situs (after CITY ST ZIP)
    rem = [(i, x) for i, x in non_empty if i not in used_idx]
    zip_pos = None
    for k, (i, x) in enumerate(rem):
        if _STATE_ZIP_RE.search(x):
            zip_pos = k
            break

    if zip_pos is not None:
        head = [x for _, x in rem[:zip_pos + 1]]
        tail = [x for _, x in rem[zip_pos + 1:]]
        # Find where mailing street starts inside head (typically line with leading street num or PO BOX or C/O)
        mail_start = None
        for k, x in enumerate(head):
            if k == zip_pos:
                mail_start = k if mail_start is None else mail_start
                break
            if re.match(r"^(?:\d+[A-Za-z]?\s+\S|P\.?\s*O\.?\s*BOX|PO\s+BOX|R\.?R\.?\s*\d|HC\s*\d|BOX\s+\d|LOT\s+\d|UNIT\s+\d|\d{1,5}-)", x, re.I):
                mail_start = k
                break
        if mail_start is None:
            mail_start = zip_pos
        owners = [rec["owner_first"]] + head[:mail_start]
        mailing_parts = head[mail_start:]
        situs_parts = tail
    else:
        owners = [rec["owner_first"]] + [x for _, x in rem]

    # Separate co-owner vs C/O line that landed in owners
    owner_clean = []
    co_care = []
    for o in owners:
        if re.match(r"^(?:C/O|ATTN|%|TRUSTEE\s+OF\b.*PO BOX)", o, re.I):
            co_care.append(o)
        else:
            owner_clean.append(o)
    mailing_parts = co_care + mailing_parts

    # Parse owner city/state/zip from last mailing line
    owner_city = owner_state = owner_zip = None
    owner_street = None
    if mailing_parts:
        last_m = mailing_parts[-1]
        mz = _STATE_ZIP_RE.search(last_m)
        if mz:
            owner_state = mz.group(1)
            owner_zip = mz.group(2)
            owner_city = last_m[:mz.start()].rstrip(" ,").strip() or None
            owner_street = ", ".join(mailing_parts[:-1]) or None
        else:
            owner_street = ", ".join(mailing_parts) or None

    # Deduplicate exemptions preserving order
    seen = set()
    ex_clean = []
    for e in exemptions:
        if e not in seen:
            seen.add(e)
            ex_clean.append(e)

    # Parse book/page from deed_ref
    book = page = None
    if deed_ref:
        mbp = re.match(r"^B(\d+)P([0-9A-Za-z]+)$", deed_ref)
        if mbp:
            book, page = mbp.group(1), mbp.group(2)

    # Filter any trailing Subtotals junk from situs_parts
    situs_parts = [p for p in situs_parts if not re.match(r"^Subtotals:", p, re.I)]
    # Fallback: if no map_lot_raw was found, check situs_parts for trailing '001-039-1 ON' / '(on)'
    if map_lot_raw is None and situs_parts:
        for idx in range(len(situs_parts) - 1, -1, -1):
            mls, ok = parse_map_lot_token(situs_parts[idx])
            if ok:
                map_lot_raw = situs_parts.pop(idx)
                map_lots = mls
                break
    return {
        "account": rec["account"],
        "owner": rec["owner_first"],
        "owner_lines": owner_clean,
        "owner_list": "; ".join(owner_clean),
        "owner_street": owner_street,
        "owner_city": owner_city,
        "owner_state": owner_state,
        "owner_zip": owner_zip,
        "mailing_addr": ", ".join(mailing_parts) if mailing_parts else None,
        "situs_addr": ", ".join(situs_parts) if situs_parts else None,
        "map_lot_raw": map_lot_raw,
        "map_lots": map_lots,
        "taxacres": acres,
        "land_value": rec["land_value"],
        "building_value": rec["building_value"],
        "exempt_value": rec["exempt_value"],
        "total_value": rec["total_value"],
        "tax_amount": rec["tax_amount"],
        "exemptions": ex_clean,
        "deed_ref": deed_ref,
        "book": book,
        "page": page,
        "sale_date": sale_date,
    }


def parse_pdf(pdf_path: str = C.COMMITMENT_PDF) -> dict:
    txt = subprocess.check_output(["pdftotext", "-layout", pdf_path, "-"], text=True)
    lines = txt.splitlines()

    records = []
    cur = None
    printed_totals = None

    for raw in lines:
        line = raw.replace("\f", "")
        if not line.strip():
            if cur is not None:
                cur["_body"].append("")
            continue
        mt = _TOTALS_RE.match(line)
        if mt:
            printed_totals = {
                "land_value": _money_int(mt.group(1)),
                "building_value": _money_int(mt.group(2)),
                "exempt_value": _money_int(mt.group(3)),
                "total_value": _money_int(mt.group(4)),
                "tax_amount": _money_float(mt.group(5)),
            }
            continue
        if _PAGE_TOTAL_RE.match(line) or _PAGE_HDR_RE.match(line):
            continue
        # Header line starts a new account (ensure not a continuation line)
        mh = _HEADER_RE.match(line)
        if mh and int(mh.group(1)) > 0:
            if cur is not None:
                records.append(_finalize_record(cur))
            cur = {
                "account": int(mh.group(1)),
                "owner_first": mh.group(2).strip(),
                "land_value": _money_int(mh.group(3)),
                "building_value": _money_int(mh.group(4)),
                "exempt_value": _money_int(mh.group(5)),
                "total_value": _money_int(mh.group(6)),
                "tax_amount": _money_float(mh.group(7)),
                "_body": [],
            }
            continue
        if cur is not None:
            cur["_body"].append(line)

    if cur is not None:
        records.append(_finalize_record(cur))

    sums = {
        "land_value": sum(r["land_value"] for r in records),
        "building_value": sum(r["building_value"] for r in records),
        "exempt_value": sum(r["exempt_value"] for r in records),
        "total_value": sum(r["total_value"] for r in records),
        "tax_amount": round(sum(r["tax_amount"] for r in records), 2),
    }

    target = printed_totals or EXPECTED_TOTALS
    mismatches = {k: (sums[k], target[k]) for k in target if abs(sums[k] - target[k]) > 0.01}

    by_map = {}
    no_ml = []
    for r in records:
        if not r["map_lots"]:
            no_ml.append((r["account"], r["owner"], r["situs_addr"], r["total_value"]))
        for ml in r["map_lots"]:
            by_map.setdefault(ml["map"], set()).add(ml["canonical_key"])

    out = {
        "source_url": C.COMMITMENT_URL,
        "town": "Frankfort",
        "tax_year": 2026,
        "record_count": len(records),
        "sums": sums,
        "printed_totals": printed_totals,
        "reconciled": not mismatches,
        "mismatches": mismatches,
        "map_key_counts": {k: len(v) for k, v in sorted(by_map.items())},
        "no_map_lot_count": len(no_ml),
        "records": records,
    }
    return out


def main():
    C.ensure_dirs()
    out = parse_pdf()
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Parsed {out['record_count']} records -> {C.TAX_ROLL_JSON}")
    print(f"Sums:    {out['sums']}")
    print(f"Printed: {out['printed_totals']}")
    print(f"Reconciled: {out['reconciled']} (mismatches={out['mismatches']})")
    print(f"No map-lot: {out['no_map_lot_count']}")
    print("Unique map-lot keys per map:")
    for k, v in sorted(out["map_key_counts"].items(), key=lambda kv: (len(kv[0]), kv[0])):
        print(f"  map {k}: {v}")
    if not out["reconciled"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
