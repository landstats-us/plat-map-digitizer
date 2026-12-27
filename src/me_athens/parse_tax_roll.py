"""Parse Athens, ME 2026 Real Estate Tax Commitment Book (by Map & Lot) PDF into structured JSON.

Verifies computed column sums against printed Final Totals:
  Land:     53,171,030
  Building: 41,448,206
  Exempt:    6,019,770
  Total:    88,599,466
  Tax:       1,683,390.18

Outputs:
  * data/athens/work/tax_roll_2026.json
  * data/athens/work/map_XX.expected_roll.json (for Maps 1..17)
"""
from __future__ import annotations
import json
import os
import re
import subprocess
from collections import defaultdict
import config as C

# Match account header line: "   31   Gagnon, Joel   32,315   12,960   0   45,275   860.23"
ACCT_RE = re.compile(
    r"^\s*(\d+)\s+(.+?)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})\s*$"
)
FINAL_RE = re.compile(
    r"Final Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})"
)
ACRES_RE = re.compile(r"Acres\s+([\d,]+\.\d+|\d+)")
EXEMPT_RE = re.compile(r"(\d{2}\s+(?:Homestead|Veteran|Blind|Parsonage|Municipal|Tree Growth|Farmland|Open Space|Solar|Renewable|Charitable|Benevolent|Literary|Fraternal|Cemetery|Church|School|Non[- ]?Profit).*)$", re.I)
DEED_RE = re.compile(r"\bB\d+P\d+\b")
# Primary map-lot line (e.g. 001-001, 001-001-01, 002-015,15-2,16-2, 017-005;12 7-15, 002-016-005 & 006, 999-999)
ML_LINE_RE = re.compile(r"^\s*(\d{1,3})\s*-\s*([0-9A-Za-z].*)$")


def _to_int(s: str) -> int:
    return int(s.replace(",", ""))


def _to_float(s: str) -> float:
    return float(s.replace(",", ""))


def _norm_segs(lot_raw: str) -> str:
    parts = []
    for p in re.split(r"[-.]", lot_raw.upper().strip()):
        if not p:
            continue
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        parts.append(f"{m.group(1)}{m.group(2)}" if m else p)
    return "-".join(parts)


# Explicit fixes for genuinely ambiguous multi-lot shorthand in the 2026 commitment book
MULTI_LOT_OVERRIDES = {
    "002-015,15-2,16-2":   [("2", "15"), ("2", "15-2"), ("2", "16-2")],
    "002-016-005 & 006":   [("2", "16-5"), ("2", "16-6")],
    "004-022 & 024":       [("4", "22"), ("4", "24")],
    "004-026, 25, 27-1":   [("4", "26"), ("4", "25"), ("4", "27-1")],
    "005-003, 005-004":    [("5", "3"), ("5", "4")],
    "006-007-6, 005":      [("6", "7-6"), ("6", "7-5")],
    "006-027-3, 29-1":     [("6", "27-3"), ("6", "29-1")],
    "008-008-1 & 007-2":   [("8", "8-1"), ("8", "7-2")],
    "008-017, 17-3, 18":   [("8", "17"), ("8", "17-3"), ("8", "18")],
    "009-019, 019-001":    [("9", "19"), ("9", "19-1")],
    "010-014, 15, 9-24":   [("10", "14"), ("10", "15"), ("9", "24")],
    "011-015-1 (A)":       [("11", "15-1A")],
    "013-013-2 & 13-1":    [("13", "13-2"), ("13", "13-1")],
    "014-008-1, 008":      [("14", "8-1"), ("14", "8")],
    "015-040, 015-020":    [("15", "40"), ("15", "20")],
    "016-008, 006, 007":   [("16", "8"), ("16", "6"), ("16", "7")],
    "017-002, 017-003":    [("17", "2"), ("17", "3")],
    "017-003, 003-1-1":    [("17", "3"), ("17", "3-1-1")],
    "017-005;12 7-15":     [("17", "5"), ("12", "7-15")],
    "017-009 017-010":     [("17", "9"), ("17", "10")],
    "13-12-1, 13-11-1":    [("13", "12-1"), ("13", "11-1")],
    "6-3-2-1,3-2-2,3-2":   [("6", "3-2-1"), ("6", "3-2-2"), ("6", "3-2")],
}


def parse_map_lot_tokens(raw: str) -> tuple[dict | None, list[dict]]:
    """Parse map-lot string into primary map_lot dict + list of additional lots on same account."""
    if not raw:
        return None, []
    s = raw.strip()
    if s in MULTI_LOT_OVERRIDES:
        lots = MULTI_LOT_OVERRIDES[s]
        def _mk_ov(mm, ll):
            pid = f"{mm}-{ll}"
            return {
                "map_num": mm,
                "lot": ll,
                "parcelid": pid,
                "is_sub_acct": False,
                "parent_parcelid": pid,
                "is_utility": False,
            }
        return _mk_ov(lots[0][0], lots[0][1]), [_mk_ov(mm, ll) for mm, ll in lots[1:]]
    # Skip obvious non-map-lot text (e.g. PO Box, street lines)
    if re.search(r"\b(ROAD|RD|STREET|ST|AVE|LANE|LN|BOX|ME\s+0\d{4}|ATHENS)\b", s, re.I):
        return None, []
    # Strip trailing asterisks / annotation parens like "(A)" or "(LOT 1)" and normalize spaces between M-L pairs
    s_norm = re.sub(r"\*", "", s)
    s_norm = re.sub(r"\s*\(\s*([A-Z])\s*\)", r"-\1", s_norm, flags=re.I)
    s_norm = re.sub(r"\s*\([^)]*\)", "", s_norm).strip()
    # Convert space-separated full map-lot tokens like "017-009 017-010" into comma-separated
    s_norm = re.sub(r"(\d{1,3}-\d+[A-Za-z0-9-]*)\s+(?=\d{1,3}-\d)", r"\1, ", s_norm)
    m0 = re.match(r"^(\d{1,3})\s*-\s*(\d+[A-Za-z0-9-]*)", s_norm)
    if not m0:
        return None, []
    map_num = str(int(m0.group(1)))
    if map_num == "999" or int(map_num) > 17:
        return {
            "map_num": map_num,
            "lot": _norm_segs(m0.group(2)),
            "parcelid": f"{map_num}-{_norm_segs(m0.group(2))}",
            "is_sub_acct": False,
            "parent_parcelid": f"{map_num}-{_norm_segs(m0.group(2))}",
            "is_utility": map_num == "999",
        }, []

    # Split remaining multi-lot expressions on comma, semicolon, or '&'
    chunks = [c.strip() for c in re.split(r"[,;&]", s_norm) if c.strip()]
    lots = []
    cur_map = map_num
    for i, ch in enumerate(chunks):
        # Clean stray words like "ON", "PART", "OF", "LOT", "MAP", "P/O"
        ch_clean = re.sub(r"\b(P/O|PART OF|MAP|LOT|ON|AND|PLUS)\b", " ", ch, flags=re.I).strip()
        ch_clean = re.sub(r"\s+", " ", ch_clean)
        if not ch_clean:
            continue
        # Case 1: "12 7-15" (space-separated map and lot after semicolon)
        ms = re.match(r"^(\d{1,2})\s+(\d+[A-Za-z0-9-]*)$", ch_clean)
        if ms and 1 <= int(ms.group(1)) <= 17:
            cur_map = str(int(ms.group(1)))
            lot = _norm_segs(ms.group(2))
            lots.append((cur_map, lot))
            continue
        # Case 2: full "M-L..." (if first token, or if 2+ segments and looks like explicit map 1..17)
        mf = re.match(r"^(\d{1,3})\s*-\s*(\d+[A-Za-z0-9-]*)$", ch_clean)
        if mf:
            first_n = int(mf.group(1))
            rest = mf.group(2)
            if i == 0:
                cur_map = str(first_n)
                lots.append((cur_map, _norm_segs(rest)))
            elif "-" in rest and 1 <= first_n <= 17 and re.match(r"^\d{2}", mf.group(1)) is None:
                # e.g. "3-2-2" or "13-11-1" -> explicit map-lot!
                cur_map = str(first_n)
                lots.append((cur_map, _norm_segs(rest)))
            elif len(mf.group(1)) == 2 and 1 <= first_n <= 17 and i > 0 and ("-" in rest or first_n == int(cur_map)):
                # e.g. "13-11-1"
                cur_map = str(first_n)
                lots.append((cur_map, _norm_segs(rest)))
            elif i > 0 and "-" in rest and len(mf.group(1)) <= 2 and 1 <= first_n <= 17:
                cur_map = str(first_n)
                lots.append((cur_map, _norm_segs(rest)))
            else:
                # Same-map continuation like "15-2", "16-2", "3-2" after "002-015"
                lots.append((cur_map, _norm_segs(ch_clean)))
            continue
        # Case 3: bare lot token like "006" after "002-016-005 &"
        mb = re.match(r"^(\d+[A-Za-z0-9]*)$", ch_clean)
        if mb and lots:
            prev_lot = lots[-1][1]
            if "-" in prev_lot:
                prefix = prev_lot.rsplit("-", 1)[0]
                lots.append((cur_map, f"{prefix}-{_norm_segs(mb.group(1))}"))
            else:
                lots.append((cur_map, _norm_segs(mb.group(1))))

    if not lots:
        return None, []

    def _mk(mm, ll):
        pid = f"{mm}-{ll}"
        parent = pid
        is_sub = False
        m_sub = re.match(r"^(\d+[A-Z]?)-([A-Z])$", ll)
        if m_sub:
            # Don't conflate sub-letters unless clearly sub-acct
            pass
        return {
            "map_num": mm,
            "lot": ll,
            "parcelid": pid,
            "is_sub_acct": is_sub,
            "parent_parcelid": parent,
            "is_utility": False,
        }

    primary = _mk(lots[0][0], lots[0][1])
    extras = [_mk(mm, ll) for mm, ll in lots[1:] if f"{mm}-{ll}" != primary["parcelid"]]
    return primary, extras


def parse_block(header_m: re.Match, body_lines: list[str]) -> dict:
    account = int(header_m.group(1))
    owner_parts = [header_m.group(2).strip()]
    land_val = _to_int(header_m.group(3))
    bldg_val = _to_int(header_m.group(4))
    exempt_val = _to_int(header_m.group(5))
    total_val = _to_int(header_m.group(6))
    tax_amt = _to_float(header_m.group(7))

    acres = None
    exemptions = []
    addr_lines = []
    deed_lines = []
    map_lot_raw = None
    situs_addr = None

    # Clean trailing blank lines
    lines = [ln.rstrip() for ln in body_lines if ln.strip()]

    # Separate Acres/Exemptions from left-column lines
    left_lines = []
    for ln in lines:
        ma = ACRES_RE.search(ln)
        if ma:
            acres = _to_float(ma.group(1))
            left = ln[: ma.start()].strip()
            rest = ln[ma.end():].strip()
            if rest:
                me = EXEMPT_RE.search(rest)
                if me:
                    exemptions.append(me.group(1).strip())
                else:
                    exemptions.append(rest)
            if left:
                left_lines.append(left)
            continue
        me = EXEMPT_RE.search(ln)
        if me and ln.index(me.group(1)) > 35:
            left = ln[: me.start()].strip()
            exemptions.append(me.group(1).strip())
            if left:
                left_lines.append(left)
            continue
        left_lines.append(ln.strip())

    # Identify map-lot line (usually second-to-last or last before deed BxxxPxxx)
    ml_idx = None
    for i in range(len(left_lines) - 1, -1, -1):
        cand = left_lines[i]
        if DEED_RE.search(cand):
            continue
        # Skip pure date/page continuation like "10/18/2012"
        if re.match(r"^\d{2}/\d{2}/\d{4}(\s|$)", cand):
            continue
        if ML_LINE_RE.match(cand) and not re.search(r"\b(ROAD|RD|STREET|ST|AVE|LANE|LN|DR|DRIVE|CT|BOX|WAY|CIRCLE|LOOP|HIGHWAY|HWY|RTE|ROUTE|ME\s+0\d{4})\b", cand, re.I):
            # Make sure it's not a street address or zip "04912-1234" or phone/LLC
            if not re.match(r"^\d{5}-\d{4}$", cand) and "LLC" not in cand.upper():
                ml_idx = i
                break

    if ml_idx is not None:
        map_lot_raw = left_lines[ml_idx].strip()
        if ml_idx > 0:
            # Line immediately preceding map_lot_raw is usually situs address (after ZIP line)
            prev = left_lines[ml_idx - 1].strip()
            if not re.search(r"\b[A-Z]{2}\s+\d{5}(-\d{4})?$", prev):
                situs_addr = prev
        deed_lines = left_lines[ml_idx + 1:]
        prefix = left_lines[: ml_idx - (1 if situs_addr else 0)]
    else:
        prefix = left_lines

    # Split prefix into owner continuation(s) vs mailing address
    for ln in prefix:
        if not addr_lines and not re.search(r"\d|PO BOX|P\.?\s*O\.?\s*BOX|C/O|BOX\s+\d", ln, re.I):
            # Likely co-owner name
            if ln.upper() == ln or "," in ln:
                owner_parts.append(ln)
                continue
        addr_lines.append(ln)

    ml, extra_lots = parse_map_lot_tokens(map_lot_raw or "")
    deed_ref = " ".join(deed_lines).strip() or None
    owner = "; ".join(p for p in owner_parts if p).strip()
    mailing_addr = ", ".join(addr_lines).strip() or None

    return {
        "account": account,
        "owner": owner,
        "mailing_addr": mailing_addr,
        "situs_addr": situs_addr,
        "taxacres": acres,
        "land_value": land_val,
        "building_value": bldg_val,
        "exempt_value": exempt_val,
        "total_value": total_val,
        "tax_amount": tax_amt,
        "exemptions": exemptions,
        "map_lot_raw": map_lot_raw,
        "map_lot": ml,
        "extra_lots": extra_lots,
        "parcelid": ml["parcelid"] if ml else None,
        "deed_ref": deed_ref,
    }


def main():
    C.ensure_dirs()
    txt = subprocess.check_output(
        ["pdftotext", "-layout", C.COMMITMENT_PDF, "-"], text=True
    )
    pages = txt.split("\x0c")
    records = []
    printed_totals = None

    for pno, page in enumerate(pages, 1):
        lines = page.splitlines()
        cur_m = None
        cur_body: list[str] = []
        for ln in lines:
            # Skip headers/footers
            if "Real Estate Tax Commitment Book" in ln or "2026 Real Estate Commitment" in ln:
                continue
            if "Account Name & Address" in ln:
                continue
            if re.match(r"^\s*Land\s+Building\s+Exempt\s+Total\s+Tax\s*$", ln):
                continue
            if ln.strip().startswith("Page Totals:") or ln.strip().startswith("Subtotals:"):
                if cur_m is not None:
                    records.append(parse_block(cur_m, cur_body))
                    cur_m = None
                    cur_body = []
                continue
            mf = FINAL_RE.search(ln)
            if mf:
                printed_totals = {
                    "land": _to_int(mf.group(1)),
                    "building": _to_int(mf.group(2)),
                    "exempt": _to_int(mf.group(3)),
                    "total": _to_int(mf.group(4)),
                    "tax": _to_float(mf.group(5)),
                }
                if cur_m is not None:
                    records.append(parse_block(cur_m, cur_body))
                    cur_m = None
                    cur_body = []
                continue

            ma = ACCT_RE.match(ln)
            if ma:
                if cur_m is not None:
                    records.append(parse_block(cur_m, cur_body))
                cur_m = ma
                cur_body = []
            elif cur_m is not None:
                cur_body.append(ln)
        if cur_m is not None:
            records.append(parse_block(cur_m, cur_body))

    comp = {
        "land": sum(r["land_value"] for r in records),
        "building": sum(r["building_value"] for r in records),
        "exempt": sum(r["exempt_value"] for r in records),
        "total": sum(r["total_value"] for r in records),
        "tax": round(sum(r["tax_amount"] for r in records), 2),
    }

    with_ml = [r for r in records if r["map_lot"] and not r["map_lot"].get("is_utility")]
    no_ml = [r for r in records if not r["map_lot"]]
    utility = [r for r in records if r["map_lot"] and r["map_lot"].get("is_utility")]

    # Group expected lots per map (include extra_lots on multi-lot accounts!)
    by_map: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in with_ml:
        all_lots = [r["map_lot"]] + (r["extra_lots"] or [])
        for ml in all_lots:
            if ml["map_num"] in C.ALL_MAPS:
                by_map[ml["map_num"]][ml["lot"]].append({
                    "account": r["account"],
                    "owner": r["owner"],
                    "taxacres": r["taxacres"],
                    "total_value": r["total_value"],
                    "is_extra": ml != r["map_lot"],
                })

    for m in C.ALL_MAPS:
        mp = os.path.join(C.WORK_DIR, f"map_{int(m):02d}.expected_roll.json")
        with open(mp, "w") as f:
            json.dump({"map": m, "lots": by_map.get(m, {})}, f, indent=2)

    out = {
        "town": C.TOWN_NAME,
        "tax_year": C.TAX_YEAR,
        "mil_rate": C.MIL_RATE,
        "source_url": C.COMMITMENT_URL,
        "account_count": len(records),
        "with_map_lot_non_utility": len(with_ml),
        "utility_accounts": len(utility),
        "without_map_lot": len(no_ml),
        "multi_lot_accounts": sum(1 for r in with_ml if r["extra_lots"]),
        "printed_totals": printed_totals,
        "computed_totals": comp,
        "totals_match": (
            printed_totals is not None
            and comp["land"] == printed_totals["land"]
            and comp["building"] == printed_totals["building"]
            and comp["exempt"] == printed_totals["exempt"]
            and comp["total"] == printed_totals["total"]
            and abs(comp["tax"] - printed_totals["tax"]) < 0.01
        ),
        "records": records,
    }
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Parsed {len(records)} accounts (non-utility M-L={len(with_ml)}, utility={len(utility)}, no-ML={len(no_ml)}, multi-lot={out['multi_lot_accounts']})")
    print("Printed :", printed_totals)
    print("Computed:", comp)
    print("Exact match:", out["totals_match"])
    print("Lots per map:", {m: len(by_map.get(m, {})) for m in C.ALL_MAPS})
    if no_ml:
        print("Sample no-ML:", [(r["account"], r["owner"], r["map_lot_raw"], r["total_value"]) for r in no_ml[:10]])


if __name__ == "__main__":
    main()
