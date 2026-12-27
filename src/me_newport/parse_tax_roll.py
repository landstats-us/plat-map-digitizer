"""Parse Newport, ME 2026-2027 Real Estate Tax Commitment Book PDF into structured JSON.

Verifies exact dollar-for-dollar reconciliation against the PDF's printed Final Totals:
  Land:       $148,754,300
  Building:   $340,039,600
  Exempt:      $40,761,920
  Assessment: $448,031,980
  Tax:          $7,661,350.60

Outputs:
  * data/newport/work/tax_roll_2627.json
"""
from __future__ import annotations
import json
import os
import re
import subprocess
import sys
from collections import Counter
import config as C

TAX_ROLL_JSON = os.path.join(C.WORK_DIR, "tax_roll_2627.json")

_HEADER_RE = re.compile(
    r"^\s*(\d+)\s+(.+?)\s{2,}([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})\s*$"
)
_ACRES_RE = re.compile(r"Acres\s+([\d,]+\.\d+|[\d,]+)")
_STATE_ZIP_RE = re.compile(r",\s*[A-Z]{2}\s+\d{5}|\b[A-Z]{2}\s+\d{5}(?:[-\s]\d{4})?\b", re.I)
_TOTALS_RE = re.compile(
    r"^Final Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})"
)
_EXEMPT_CODE_RE = re.compile(r"^\d{2}\s+\S")
_INSTALLMENT_RE = re.compile(r"^\s*[\d,]+\.\d{2}\s*\(\d+\)\s*$")
_MAP_HEAD_RE = re.compile(r"^(0(?:0[1-9]|[12][0-9]|3[0-2]))-(\d+[A-Z]?)(.*)$", re.I)


def _strip_lz(tok: str) -> str:
    s = tok.strip().upper()
    m = re.fullmatch(r"0*(\d+)([A-Z]*)", s)
    return f"{int(m.group(1))}{m.group(2)}" if m else s


def normalize_lot_label(raw_lot: str | None) -> str | None:
    if not raw_lot:
        return None
    s = re.sub(r"\s+", "", str(raw_lot).strip().upper())
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace(".", "-")
    parts = [p for p in s.split("-") if p]
    if not parts:
        return None
    # Drop trailing ON/TG/FM/T flags if accidentally passed
    out = []
    for p in parts:
        if p in ("ON", "TG", "FM", "T"):
            continue
        out.append(_strip_lz(p))
    return "-".join(out) if out else None


def expand_map_lots(raw: str) -> tuple[list[dict], bool]:
    """Parse Newport map-lot strings including:
      '027-010'          -> 27-10
      '007-007-017'      -> 7-7-17
      '002-006-A'        -> 2-6-A
      '012-007A'         -> 12-7A
      '018-087-ON'       -> 18-87 (unit='ON')
      '006-046 TG'       -> 6-46  (tag='TG' = tree growth)
      '012-014,13 TG'    -> [12-14, 12-13] (tag='TG')
      '009-003,9-004-001'-> [9-3, 9-4-1]
      '002-042-002-T'    -> 2-42-2 (unit='T')
    """
    s = raw.strip().upper()
    # Strip trailing TG / FM / ON tags
    tag = None
    m_tag = re.search(r"\s+(TG|FM|OS|WL|FARM|TREE|OPEN)$", s)
    if m_tag:
        tag = m_tag.group(1)
        s = s[:m_tag.start()].strip()
    m0 = re.match(r"^(0(?:0[1-9]|[12][0-9]|3[0-2]))-(.+)$", s)
    if not m0:
        return [], False
    map_s = str(int(m0.group(1)))
    rest = m0.group(2).strip()
    # Split multi-lot expressions on ',' or '&'
    tokens = [t.strip() for t in re.split(r"[,&]", rest) if t.strip()]
    if not tokens:
        return [], False
    out = []
    for t in tokens:
        # Handle '9-004-001' inside second token when first token is a valid map number
        # (vs '013-02' which is a sublot on map_s!)
        mt = re.fullmatch(r"(0(?:0[1-9]|[12][0-9]|3[0-2])|[1-9]|[12][0-9]|3[0-2])-([0-9A-Z\-]+)", t)
        if mt and len(tokens) > 1 and int(mt.group(1)) == int(map_s) and len(mt.group(2)) >= 3 and mt.group(2).count("-") >= 1:
            t_map = str(int(mt.group(1)))
            t_rest = mt.group(2)
        else:
            t_map = map_s
            t_rest = t
        if not re.fullmatch(r"[0-9A-Z][0-9A-Z\-]*", t_rest):
            return [], False
        if not any(ch.isdigit() for ch in t_rest):
            return [], False
        parts = t_rest.split("-")
        unit = None
        if parts[-1] in ("ON", "T", "MH") or re.fullmatch(r"ON\d+|MH\d+|NL\d+", parts[-1]):
            unit = parts[-1]
            parts = parts[:-1]
        if not parts:
            return [], False
        lot_norm = "-".join(_strip_lz(p) for p in parts if p)
        ck = f"{t_map}-{lot_norm}"
        lk = ck.replace("-", "")
        out.append({
            "map": t_map,
            "lot": lot_norm,
            "canonical_key": ck,
            "loose_key": lk,
            "unit": unit,
            "tag": tag,
        })
    return out, len(out) > 0


def canonical_map_lot(map_num: str, lot_str: str | None) -> str | None:
    nl = normalize_lot_label(lot_str)
    if not nl or not map_num:
        return None
    m_s = str(int(map_num)) if str(map_num).strip().isdigit() else str(map_num).strip()
    return f"{m_s}-{nl}"


def loose_lot_key(map_num: str, lot_str: str | None) -> str | None:
    ck = canonical_map_lot(map_num, lot_str)
    return ck.replace("-", "") if ck else None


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
        map_lots = []
        situs = None

        ml_idx = None
        for idx, rl in enumerate(raw_left):
            if _INSTALLMENT_RE.match(rl):
                continue
            mls, ok = expand_map_lots(rl)
            if ok:
                ml_idx = idx
                map_lot_raw = rl
                map_lots = mls
                break

        if ml_idx is not None:
            before_ml = raw_left[:ml_idx]
            deed_parts = [x for x in raw_left[ml_idx + 1:] if x and not _INSTALLMENT_RE.match(x)]
        else:
            before_ml = [x for x in raw_left if not _INSTALLMENT_RE.match(x)]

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

        first_ml = map_lots[0] if map_lots else None
        rec = {
            "account": int(cur["account"]),
            "owner": "; ".join(owner_parts) if owner_parts else None,
            "mailing_addr": ", ".join(mail_parts) if mail_parts else None,
            "situs_addr": situs,
            "map_lot_raw": map_lot_raw,
            "map": first_ml["map"] if first_ml else None,
            "lot": first_ml["lot"] if first_ml else None,
            "canonical_key": first_ml["canonical_key"] if first_ml else None,
            "loose_key": first_ml["loose_key"] if first_ml else None,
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
            ("Real Estate Tax Commitment Book" in s and s.startswith("NEWPORT"))
            or ("26-27 COMMITMENT" in s and "Page" in s)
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

        # Ignore installment payment lines on far right like "1,344.92 (1)"
        if _INSTALLMENT_RE.match(s):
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

        if len(line_clean) > 55:
            rp = line_clean[55:].strip()
            if _EXEMPT_CODE_RE.match(rp):
                cur["exemptions"].append(rp)
                lp = line_clean[:55].strip()
                if lp:
                    cur["left_lines"].append(lp)
                continue
            if _INSTALLMENT_RE.match(rp):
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
    all_keys = Counter(ml["canonical_key"] for r in records for ml in r["map_lots"])

    print(f"Parsed {len(records)} accounts ({with_ml} with map-lot, {with_ac} with acres)")
    print(f"Distinct map-lot keys: {len(all_keys)} (multi-account keys: {sum(1 for v in all_keys.values() if v > 1)})")
    print(f"By map: {dict(sorted(by_map.items(), key=lambda x: (999 if x[0]=='NONE' else int(x[0]))))}")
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
        "tax_year_label": "2026-2027",
        "n_accounts": len(records),
        "n_distinct_map_lots": len(all_keys),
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
