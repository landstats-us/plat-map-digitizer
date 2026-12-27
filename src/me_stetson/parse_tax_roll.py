"""Parse Stetson, ME 2026/2027 Real Estate Tax Commitment Book PDF into structured JSON.

Verifies exact penny-for-penny reconciliation against the PDF's printed Final Totals
on page 189:
  Land:       $39,685,600
  Building:   $74,654,900
  Exempt:      $6,621,250
  Assessment: $107,719,250
  Tax:        $1,863,544.11

Outputs:
  * data/stetson/work/tax_roll_2026.json
"""
from __future__ import annotations
from collections import Counter
import json
import os
import re
import subprocess
import sys
import config as C

COMMITMENT_URL = "https://www.maineassessment.com/_files/ugd/85f57f_e5683559dcc84783b258e2ddfdb042da.pdf"
COMMITMENT_PDF = os.path.join(C.REF_DIR, "stetson_commitment_maplot.pdf")
TAX_ROLL_JSON = os.path.join(C.WORK_DIR, "tax_roll_2026.json")

_HEADER_RE = re.compile(
    r"^\s*(\d+)\s+(.+?)\s{2,}([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})\s*$"
)
# Installment tax lines on the far right: "604.64 (1)", "1,220.08 (2)", or bare "21,169.15"
_INSTALLMENT_RE = re.compile(r"^\s*[\d,]+\.\d{2}(?:\s*\([12]\))?\s*$")
_RIGHT_INSTALLMENT_RE = re.compile(r"\s{3,}([\d,]+\.\d{2}\s*\([12]\))\s*$")
_MAPLOT_UNIT_RE = re.compile(r"^(0*\d{1,2})-([0-9A-Za-z.\-]+)\s+(MH\d*|NL\d*|Z\d*|[A-F])$", re.I)
# Undivided 1/4-interest share accounts for Map 53 Lot 25 (053-025-10/20/30/40)
_SHARE_53_25_RE = re.compile(r"^0*53-0*25-(10|20|30|40)$")
# Leased-land / mobile-home / building-on-land-of unit suffixes attached to a host parcel
_UNIT_HOST_OVERRIDES = {
    "001-001-1Z2": ("1", "1", "1Z2"),
    "002-033-A2Z": ("2", "33-A", "2Z"),
    "002-033-AZ": ("2", "33-A", "Z"),
    "002-033-AZ3": ("2", "33-A", "Z3"),
    "004-003-Z": ("4", "3", "Z"),
    "004-005-01Z": ("4", "5-1", "Z"),
    "004-007-01-ON": ("4", "7-1", "ON"),
    "006-010-02Z": ("6", "10-2", "Z"),
    "007-020-05Z": ("7", "20-5", "Z"),
    "007-042-15Z": ("7", "42-15", "Z"),
    "008-006-D1Z": ("8", "6-D1", "Z"),
    "008-021-Z": ("8", "21", "Z"),
    "008-021-Z1": ("8", "21", "Z1"),
    "010-013-AZ": ("10", "13-A", "Z"),
    "010-019-Z": ("10", "19", "Z"),
    "010-043-Z4": ("10", "43", "Z4"),
    "011-003-AZ": ("11", "3-A", "Z"),
    "011-014-Z": ("11", "14", "Z"),
    "012-003-10Z": ("12", "3-10", "Z"),
    "052-008-Z": ("52", "8", "Z"),
}
_ACRES_RE = re.compile(r"Acres\s+([\d,]+\.\d+|[\d,]+)")
_STATE_ZIP_RE = re.compile(r",\s*[A-Z]{2}\s+\d{5}|\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b")
_TOTALS_RE = re.compile(
    r"^Final Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})"
)
_EXEMPT_CODE_RE = re.compile(r"^\d{2}\s+\S")

VALID_MAPS = set(C.ALL_SHEETS)


def normalize_lot(raw_lot: str) -> str:
    """Normalize commitment-book lot suffix (e.g. '001-01' -> '1-1', '026-05' -> '26-5',
    '007-A' -> '7-A', '032-A' -> '32-A', '008-Z' -> '8-Z')."""
    s = raw_lot.strip().upper()
    parts = re.split(r"([.\-])", s)
    out = []
    for p in parts:
        if p in (".", "-"):
            out.append(p)
        elif p.isdigit():
            out.append(str(int(p)))
        else:
            m = re.match(r"^0*(\d+)([A-Z]+\d*)$", p)
            if m:
                out.append(f"{int(m.group(1))}{m.group(2)}")
            else:
                out.append(p)
    return "".join(out)


def canonical_map_lot(map_num: str, lot_str: str) -> str | None:
    if not map_num or not lot_str:
        return None
    m_s = str(int(map_num)) if str(map_num).strip().isdigit() else str(map_num).strip()
    l = normalize_lot(re.sub(r"\s+", "", str(lot_str)))
    return f"{m_s}-{l}"


def loose_lot_key(map_num: str, lot_str: str) -> str | None:
    """Loose join key treating '-' and '.' identically for numeric sublots and
    stripping zero-padded numeric sublot formatting."""
    ck = canonical_map_lot(map_num, lot_str)
    if not ck:
        return None
    m_s, l = ck.split("-", 1)
    l_norm = re.sub(r"(?<=\d)-(?=\d)", ".", l)
    l_norm = re.sub(r"(?<=\d)-(?=[A-Z]\b)", "", l_norm)
    return f"{m_s}-{l_norm}"


def expand_map_lots(raw: str) -> tuple[list[dict], bool]:
    """Expand single or multi-lot expressions like '001-001', '002-026-05',
    '055-032-A', '07-24-C', '001-001-1Z2', '052-008-Z', '011-003-2&3',
    '004-028-6& A3', '053-025-10' (1/4 interest share), etc."""
    s = raw.strip()
    # Skip utility / personal property placeholder
    if s in ("000-000", "00-00", "0-0"):
        return [], False
    # Exact verified host-parcel bindings for leased-land / mobile-home / building-only accounts
    if s in _UNIT_HOST_OVERRIDES:
        mn, ln, unit = _UNIT_HOST_OVERRIDES[s]
        return [{"map": mn, "lot": ln, "canonical_key": canonical_map_lot(mn, ln),
                 "loose_key": loose_lot_key(mn, ln), "unit": unit}], True
    # Undivided 1/4-interest share accounts for Lot 53-25 (152 Everetts Ln)
    m_sh = _SHARE_53_25_RE.fullmatch(s)
    if m_sh:
        return [{"map": "53", "lot": "25", "canonical_key": canonical_map_lot("53", "25"),
                 "loose_key": loose_lot_key("53", "25"), "unit": f"1/4-{m_sh.group(1)}"}], True
    m_u = _MAPLOT_UNIT_RE.fullmatch(s)
    if m_u:
        mn = str(int(m_u.group(1)))
        if mn in VALID_MAPS:
            # Preserve spaced sublot letter suffixes (e.g. '001-018-07 B' -> '1-18-7B')
            if m_u.group(3).upper() in ("A", "B", "C", "D", "E", "F"):
                ln = normalize_lot(f"{m_u.group(2)}{m_u.group(3)}")
                return [{"map": mn, "lot": ln, "canonical_key": canonical_map_lot(mn, ln),
                         "loose_key": loose_lot_key(mn, ln), "unit": None}], True
            ln = normalize_lot(m_u.group(2))
            return [{"map": mn, "lot": ln, "canonical_key": canonical_map_lot(mn, ln),
                     "loose_key": loose_lot_key(mn, ln), "unit": m_u.group(3).upper()}], True
    m_ml = re.match(r"^(0*\d{1,2})-(.+)$", s)
    if not m_ml:
        return [], False
    mn_int = int(m_ml.group(1))
    mn = str(mn_int)
    if mn not in VALID_MAPS:
        return [], False
    rest = m_ml.group(2).strip()
    tokens = [t.strip() for t in re.split(r"[,&+]", rest) if t.strip()]
    if not tokens or not all(re.fullmatch(r"[0-9A-Za-z.\-]+", t) for t in tokens):
        return [], False
    if not all(any(ch.isdigit() for ch in t) for t in tokens):
        return [], False
    # Reject bare dates like 11-29-2018 or deed refs or phone numbers
    if re.match(r"^\d{2}-\d{4}$", rest) and len(rest) == 7:
        return [], False
    # Inherit hyphenated sublot prefix across '&' (e.g. '011-003-2&3' -> '003-2','003-3';
    # '004-028-6& A3' -> '028-6','028-A3') without altering '005-012& 12-02' or '006-006 & 007'.
    if "&" in rest and len(tokens) >= 2 and "-" in tokens[0]:
        pfx, _ = tokens[0].rsplit("-", 1)
        expanded_toks = [tokens[0]]
        for t in tokens[1:]:
            if "-" not in t and re.fullmatch(r"(?:\d|[A-Z]\d+)", t, re.I):
                expanded_toks.append(f"{pfx}-{t}")
            else:
                expanded_toks.append(t)
        tokens = expanded_toks
    out = []
    for t in tokens:
        ln = normalize_lot(t)
        # Detect leased-land/mobile-home building-only suffixes like -Z, -1Z2, -Z1
        unit = None
        if re.search(r"(?:-Z\d*|-?\d*Z\d*|-MH\d*|-NL\d*)$", ln, re.I) and not ln.isdigit():
            m_suf = re.search(r"([A-Z]*Z\d*|MH\d*|NL\d*)$", ln, re.I)
            if m_suf and m_suf.group(1):
                unit = m_suf.group(1).upper()
        out.append({"map": mn, "lot": ln, "canonical_key": canonical_map_lot(mn, ln),
                    "loose_key": loose_lot_key(mn, ln), "unit": unit})
    return out, len(out) > 0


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
        raw_left = [l.strip() for l in cur["left_lines"] if l.strip()]
        raw_left = [l for l in raw_left if not _INSTALLMENT_RE.fullmatch(l)]

        owner_parts = []
        mail_parts = []
        map_lot_raw = None
        map_num = None
        lot_norm = None
        deed_parts = []
        situs = None

        ml_idx = None
        map_lots = []
        for idx, rl in enumerate(raw_left):
            # Ignore lines that look like a deed reference or date
            if re.match(r"^B\d+P\d+", rl, re.I):
                continue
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
            # Keep utility placeholder if present
            for idx, rl in enumerate(raw_left):
                if rl in ("000-000", "00-00"):
                    map_lot_raw = rl
                    before_ml = raw_left[:idx]
                    deed_parts = raw_left[idx + 1:]
                    break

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
                        re.match(r"^(?:\d+|P\.?\s*O\.?\s*BOX|PO\s*B(?:OX)?\b|C/O|ATTN|RR\s+\d|HC\s+\d)", rl, re.I)
                        or _STATE_ZIP_RE.search(rl)
                    ):
                        addr_start = idx
                        break
                    if re.search(r"\b(RD|ROAD|ST|STREET|AVE|AVENUE|LN|LANE|DR|DRIVE|WAY|TRL|TRAIL|HWY|BOX|ROUTE|RT|COVE|LOOP|PATH|CIR|CIRCLE|PL|PLACE)\b", rl, re.I):
                        addr_start = idx
                        break
                    owner_parts.append(rl)
                mail_parts = pre_situs[addr_start:]

        owner = "; ".join(owner_parts) if owner_parts else None
        mailing_addr = ", ".join(mail_parts) if mail_parts else None
        deed_ref = " ".join(deed_parts) if deed_parts else None

        is_unit_only = bool(map_lots) and all(
            x.get("unit") and not str(x.get("unit")).startswith("1/4-") for x in map_lots
        )
        # Also mark pure building-only leased-land accounts (land_value==0 and -Z/-ON suffix)
        if cur["land"] == 0 and map_lot_raw and re.search(r"(?:Z\d*|-ON)$", map_lot_raw, re.I):
            is_unit_only = True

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
            "is_unit_only": is_unit_only,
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
            (s.startswith("Stetson") and "Real Estate Tax Commitment Book" in s)
            or ("2026/2027 TAXES" in s and "Page" in s)
            or (s.startswith("Account") and "Name & Address" in s)
            or (s.startswith("Land") and "Building" in s and "Exempt" in s)
        ):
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

        # Check for "Acres <num>" anywhere past col 24 FIRST (never strip acres!)
        ma = _ACRES_RE.search(line[24:])
        if ma:
            cur["acres"] = float(ma.group(1).replace(",", ""))
            acres_pos = 24 + ma.start()
            lp = line[:acres_pos].strip()
            if lp:
                cur["left_lines"].append(lp)
            after_ac = _RIGHT_INSTALLMENT_RE.sub("", line[24 + ma.end():]).strip()
            if after_ac and _EXEMPT_CODE_RE.match(after_ac):
                cur["exemptions"].append(after_ac)
            continue

        # Strip far-right installment payment amounts like "604.64 (1)" or CMP cols > 85
        work_line = _RIGHT_INSTALLMENT_RE.sub("", line)
        if len(work_line) > 85 and _INSTALLMENT_RE.fullmatch(work_line[85:].strip()):
            work_line = work_line[:85]
        if not work_line.strip():
            continue

        # Check for exemption line on the far right (starts after col 52)
        if len(work_line) > 52 and _EXEMPT_CODE_RE.match(work_line[52:].strip()):
            cur["exemptions"].append(work_line[52:].strip())
            lp = work_line[:52].strip()
            if lp:
                cur["left_lines"].append(lp)
            continue

        ws = work_line.strip()
        if ws and not _INSTALLMENT_RE.fullmatch(ws):
            cur["left_lines"].append(ws)

    flush()

    sums = {
        "land": sum(r["land_value"] for r in records),
        "building": sum(r["building_value"] for r in records),
        "exempt": sum(r["exempt_value"] for r in records),
        "assessment": sum(r["total_value"] for r in records),
        "tax": round(sum(r["tax_amount"] for r in records), 2),
    }

    reconciled = (expected_totals == sums) if expected_totals else None
    with_ml = sum(1 for r in records if r["map_lots"])
    with_ac = sum(1 for r in records if r["taxacres"] is not None)
    by_map = {}
    for r in records:
        k = r["map"] or "NONE"
        by_map[k] = by_map.get(k, 0) + 1

    print(f"Parsed {len(records)} accounts ({with_ml} with parcel map-lot, {with_ac} with acres)")
    print(f"By map: {dict(sorted(by_map.items(), key=lambda kv: (999 if kv[0]=='NONE' else int(kv[0]))))}")
    print(f"Expected totals: {expected_totals}")
    print(f"Parsed sums:     {sums}")
    print(f"Reconciled:      {reconciled}")
    if expected_totals and not reconciled:
        diffs = {k: round(sums[k] - expected_totals[k], 2) for k in sums}
        print(f"DIFFS:           {diffs}")

    ck_counts = Counter(r["canonical_key"] for r in records if r["canonical_key"])
    dups = {k: v for k, v in ck_counts.items() if v > 1}
    print(f"Distinct map-lot keys: {len(ck_counts)}, duplicate keys: {len(dups)}")
    if dups:
        print("Sample duplicate keys:", list(dups.items())[:10])

    missing_ml = [r for r in records if not r["map_lots"]]
    if missing_ml:
        print(f"Accounts without parcel map-lot ({len(missing_ml)}):")
        for r in missing_ml[:20]:
            print(f"  acct={r['account']} raw={r['map_lot_raw']} owner={r['owner']} situs={r['situs_addr']}")

    return {
        "source_url": COMMITMENT_URL,
        "year": 2026,
        "n_accounts": len(records),
        "reconciled": reconciled,
        "expected_totals": expected_totals,
        "parsed_sums": sums,
        "by_map": dict(sorted(by_map.items(), key=lambda kv: (999 if kv[0] == "NONE" else int(kv[0])))),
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
