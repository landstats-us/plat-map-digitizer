"""Parse Knox, ME 2026 Real Estate Tax Commitment Book PDF into structured JSON.

Reconciles exactly against the printed Final Totals on page 107:
  Land:       $24,874,300
  Building:   $44,131,200
  Exempt:      $5,288,600
  Assessment: $63,716,900
  Tax:        $1,152,638.62
"""
from __future__ import annotations
import json
import os
import re
import subprocess
import sys
import config as C

EXPECTED_TOTALS = {
    "land_value": 24874300,
    "building_value": 44131200,
    "exempt_value": 5288600,
    "total_value": 63716900,
    "tax_amount": 1152638.62,
}

_HEADER_RE = re.compile(
    r"^\s*(\d+)\s+(.+?)\s{2,}([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})\s*$"
)
_ACRES_RE = re.compile(r"\bAcres\s+([\d,]+\.\d+|[\d,]+)", re.I)
_DEED_RE = re.compile(r"^(B\d+P[0-9A-Za-z\-]+)(?:\s+(\d{2}/\d{2}/\d{4}))?")
_DEED_HIST_RE = re.compile(
    r"^(?:B\d+P[0-9A-Za-z\-]*|\d{2}/\d{2}/\d{4}|\d{2}/\d{1,2}\s*$)"
)
_STATE_ZIP_RE = re.compile(r"\b([A-Z]{2})\s+(\d{5}(?:-\d{4})?)\s*$")
_TOTALS_RE = re.compile(
    r"^\s*Final Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})"
)
_SKIP_LINE_RE = re.compile(
    r"^\s*(?:Page Totals:|Subtotals:|Knox\s+Real Estate Tax Commitment Book|\d+:\d+\s+[AP]M\s+2026 TAX COMMITMENT|Account\s+Name\s*&|Land\s+Building\s+Exempt)"
)


def _money_int(s: str) -> int:
    return int(s.replace(",", ""))


def _money_float(s: str) -> float:
    return float(s.replace(",", ""))


def normalize_lot(raw_lot: str) -> str:
    s = re.sub(r"\s+", "", raw_lot.strip().upper())
    parts = re.split(r"([.\-/])", s)
    out = []
    for p in parts:
        if p in (".", "-", "/"):
            out.append(p)
        elif p.isdigit():
            out.append(str(int(p)))
        else:
            m = re.match(r"^0*(\d+)([A-Z]+)$", p)
            out.append(f"{int(m.group(1))}{m.group(2)}" if m else p)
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
    lt = re.sub(r"[.\-/]", "-", lt)
    lt = re.sub(r"(\d)-([A-Z])\b", r"\1\2", lt)
    return f"{ms}-{lt}"


def parse_map_lot_token(s: str) -> tuple[list[dict], bool]:
    """Parse Knox TRIO map-lot lines like '12-27-11 & 27-12', '10-42', '11-02-ON',
    '10-06-01', '01-002-1', '05-014, 015', '09-36, 12-09', '02-03 & 04-27',
    '11-12,13,14, &16', '09-16-02 & 03', '12-27-13 &13A', '03-30-&29'."""
    line = s.strip()
    if not line:
        return [], False
    if re.search(r"\b(?:RD|ROAD|ST|STREET|LN|LANE|AVE|DR|DRIVE|WAY|HILL|LAKE|POND|RT|ROUTE|PO BOX)\b", line, re.I):
        return [], False
    # Strip trailing parenthetical note like (ON) or (MH)
    unit = None
    m_unit = re.match(
        r"^((?:0?\d|1[0-2])-[0-9A-Za-z.\-/]+)\s*(?:\(([^)]+)\)|\s+(MH\d*|NL\d*|ON(?:-\d+)?|BLDG\d*|CAMP\d*|LOT\d*|CABIN\d*|SLIP\d*))$",
        line,
        re.I,
    )
    if m_unit:
        line = m_unit.group(1)
        unit = (m_unit.group(2) or m_unit.group(3)).upper()
    m = re.match(r"^(0?[1-9]|1[0-2])-([0-9A-Za-z.\-]+(?:\s*(?:,\s*&|[,&\-]+)\s*[0-9A-Za-z.\-]+)*)$", line)
    if not m:
        return [], False
    cur_map = str(int(m.group(1)))
    rest = m.group(2).strip()
    # Normalize '-&' and ', &' -> '&' and split on ',' or '&'
    rest = re.sub(r"[,\-]\s*&", "&", rest)
    tokens = [t.strip().rstrip("-") for t in re.split(r"[,&]", rest) if t.strip().rstrip("-")]
    if not tokens or not all(re.fullmatch(r"[0-9A-Za-z.\-]+", t) and any(c.isdigit() for c in t) for t in tokens):
        return [], False
    out = []
    prev_raw_lot = None
    for idx, t in enumerate(tokens):
        tok_map = cur_map
        tok_lot = t
        if idx > 0:
            # Explicit new map prefix like '02-03-1', '04-27', '12-09', '12-17', '07-25-1', '06-14'
            # Guard: in '09-12 & 12-1', '12' matches prev_raw_lot ('12'), so it is a sublot of 9-12, NOT Map 12 lot 1!
            mm = re.match(r"^(0[1-9]|1[0-2])-(.+)$", t)
            is_prev_sublot = bool(
                mm and prev_raw_lot and int(mm.group(1)) != int(cur_map)
                and not mm.group(1).startswith("0")
                and prev_raw_lot.lstrip("0") == mm.group(1).lstrip("0")
            )
            if mm and not is_prev_sublot and (mm.group(1).startswith("0") or int(mm.group(1)) != int(cur_map)):
                tok_map = str(int(mm.group(1)))
                tok_lot = mm.group(2)
                cur_map = tok_map
            elif prev_raw_lot and "-" in prev_raw_lot and "-" not in t:
                # Sublot shorthand: '16-02 & 03' -> '16-03'; '27-13 & 13A' -> '27-13A'
                parent, sub = prev_raw_lot.rsplit("-", 1)
                if (t.startswith("0") and len(t) == len(sub)) or re.fullmatch(re.escape(sub) + r"[A-Z]+", t, re.I):
                    tok_lot = f"{parent}-{t}"
        prev_raw_lot = tok_lot
        ln = normalize_lot(tok_lot)
        out.append({
            "map_raw": tok_map.zfill(2),
            "map": tok_map,
            "lot": ln,
            "canonical_key": canonical_map_lot(tok_map, ln),
            "loose_key": loose_lot_key(tok_map, ln),
            "unit": unit,
        })
    return out, True


def _finalize_record(rec: dict) -> dict:
    body = rec.pop("_body")
    exemptions = []
    deed_ref = None
    sale_date = None
    map_lot_raw = None
    map_lots = []
    acres = None

    left_lines = []
    for raw in body:
        ln = raw.rstrip()
        s = ln.strip()
        if not s:
            left_lines.append("")
            continue
        ma = _ACRES_RE.search(ln)
        if ma:
            acres = float(ma.group(1).replace(",", ""))
        if len(ln) > 33:
            right = ln[33:]
            left = ln[:33].strip()
            exm = re.search(r"\b(\d{2}\s+[A-Z][A-Z0-9 ./&-]+)\s*$", right.strip())
            if exm and "ACRES" not in exm.group(1).upper():
                exemptions.append(exm.group(1).strip())
            elif re.search(r"\b(HOMESTEAD|VETERAN|VET|TREE GROWTH|FARMLAND|OPEN SPACE|BLIND|WIDOW|PARSONAGE|MUNICIPAL|BENEVOLENT|CHURCH|EXEMPT|LITERARY)\b", right, re.I):
                rt = re.sub(r"Acres\s+[\d,.]+", "", right, flags=re.I).strip()
                if rt:
                    exemptions.append(rt)
            if "Acres" in left:
                left = left[:left.index("Acres")].strip()
            left_lines.append(left)
        else:
            if "Acres" in s:
                s = s[:s.index("Acres")].strip()
            left_lines.append(s)

    non_empty = [(i, x) for i, x in enumerate(left_lines) if x]
    used_idx = set()
    # Scan backwards from end: consume ALL deed-history lines (newest is topmost!)
    # and the map-lot line right above them. Stop once past CITY ST ZIP.
    for i, x in reversed(non_empty):
        if _STATE_ZIP_RE.search(x):
            break
        md = _DEED_RE.match(x)
        if md and map_lot_raw is None:
            # Overwrite so the topmost (newest) deed reference wins
            deed_ref = md.group(1)
            sale_date = md.group(2) if md.group(2) else sale_date
            used_idx.add(i)
            continue
        if map_lot_raw is None and _DEED_HIST_RE.match(x):
            used_idx.add(i)
            continue
        if map_lot_raw is None:
            mls, ok = parse_map_lot_token(x)
            if ok:
                map_lot_raw = x
                map_lots = mls
                used_idx.add(i)
                continue

    rem = [(i, x) for i, x in non_empty if i not in used_idx]
    zip_pos = next((k for k, (_, x) in enumerate(rem) if _STATE_ZIP_RE.search(x)), None)

    if zip_pos is not None:
        head = [x for _, x in rem[:zip_pos + 1]]
        tail = [x for _, x in rem[zip_pos + 1:]]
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
        mailing_parts = []
        situs_parts = []

    # Knox PDFs often put "CITY ST ZIP" BEFORE street address! Detect and swap cleanly!
    # Look at sample: "KNOX ME 04986" then "270 SHIBLES ROAD" then "BROOKS ROAD" then "12-27-11 & 27-12"!
    # If situs_parts[0] looks like a street address matching owner's mailing address (wait — in TRIO Knox prints
    # mailing street AFTER city/st/zip? Check!)
    owner_clean, co_care = [], []
    for o in owners:
        if re.match(r"^(?:C/O|ATTN|%)", o, re.I):
            co_care.append(o)
        else:
            owner_clean.append(o)
    mailing_parts = co_care + mailing_parts

    # Fix inverted TRIO mailing layout (e.g. ['KNOX ME 04986'] + situs=['270 SHIBLES ROAD', 'BROOKS ROAD'])
    owner_city = owner_state = owner_zip = owner_street = None
    if mailing_parts:
        last_m = mailing_parts[-1]
        mz = _STATE_ZIP_RE.search(last_m)
        if mz:
            owner_state = mz.group(1)
            owner_zip = mz.group(2)
            owner_city = last_m[:mz.start()].rstrip(" ,").strip() or None
            owner_street = ", ".join(mailing_parts[:-1]) or None
            if owner_street is None and len(situs_parts) >= 2:
                # Knox prints mailing street right after CITY ST ZIP, and situs right before map-lot!
                owner_street = situs_parts.pop(0)
                mailing_parts = [owner_street, last_m]
        else:
            owner_street = ", ".join(mailing_parts) or None

    # Fallback: check situs_parts for map-lot
    if map_lot_raw is None and situs_parts:
        for idx in range(len(situs_parts) - 1, -1, -1):
            mls, ok = parse_map_lot_token(situs_parts[idx])
            if ok:
                map_lot_raw = situs_parts.pop(idx)
                map_lots = mls
                break

    seen = set()
    ex_clean = [e for e in exemptions if not (e in seen or seen.add(e))]
    book = page = None
    if deed_ref:
        mbp = re.match(r"^B(\d+)P([0-9A-Za-z]+)$", deed_ref)
        if mbp:
            book, page = mbp.group(1), mbp.group(2)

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


def parse_pdf(pdf_path: str | None = None) -> dict:
    txt = subprocess.check_output(["pdftotext", "-layout", pdf_path or C.COMMITMENT_PDF, "-"], text=True)
    records = []
    cur = None
    printed_totals = None
    for raw in txt.splitlines():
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
        if _SKIP_LINE_RE.match(line):
            continue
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

    return {
        "source_url": C.COMMITMENT_URL,
        "town": "Knox",
        "tax_year": 2026,
        "record_count": len(records),
        "sums": sums,
        "printed_totals": printed_totals,
        "reconciled": not mismatches,
        "mismatches": mismatches,
        "map_key_counts": {k: len(v) for k, v in sorted(by_map.items(), key=lambda kv: int(kv[0]))},
        "no_map_lot_count": len(no_ml),
        "no_map_lot_samples": no_ml[:20],
        "records": records,
    }


def main():
    C.ensure_dirs()
    out = parse_pdf(C.COMMITMENT_PDF)
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Parsed {out['record_count']} records -> {C.TAX_ROLL_JSON}")
    print(f"Sums:    {out['sums']}")
    print(f"Printed: {out['printed_totals']}")
    print(f"Reconciled: {out['reconciled']} (mismatches={out['mismatches']})")
    print(f"No map-lot: {out['no_map_lot_count']}")
    for s in out["no_map_lot_samples"][:10]:
        print("  no_ml:", s)
    print("Unique map-lot keys per map:")
    for k, v in out["map_key_counts"].items():
        print(f"  map {k}: {v}")
    print("Sample records:")
    for r in out["records"][:4]:
        print(f"  acct={r['account']} ml={r['map_lot_raw']} owner={r['owner']} oaddr={r['owner_street']}, {r['owner_city']} {r['owner_state']} {r['owner_zip']} situs={r['situs_addr']} ac={r['taxacres']} val={r['total_value']} ex={r['exemptions']}")
    if not out["reconciled"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
