"""Parse New Portland, ME 2026 Real Estate Tax Commitment Book PDF into structured JSON.

Verifies computed column sums against printed Final Totals:
  Land:     78,873,600
  Building: 76,337,100
  Exempt:   11,090,000
  Total:   144,120,700
  Tax:       1,815,920.82

Outputs:
  * data/newportland/work/tax_roll_2026.json
  * data/newportland/work/map_XX.expected_roll.json (for Maps 1..24)
"""
from __future__ import annotations
import json
import os
import re
import subprocess
from collections import defaultdict
import config as C

ACCT_RE = re.compile(
    r"^\s*(\d+)\s+(.+?)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})\s*$"
)
FINAL_RE = re.compile(
    r"Final Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})"
)
ACRES_RE = re.compile(r"Acres\s+([\d,]+\.\d+|\d+)")
FOREST_RE = re.compile(r"(?:Soft|Mixed|Hard):\s+[\d,]+\.\d+\s+[\d,]+")
EXEMPT_RE = re.compile(
    r"(\d{2}\s+(?:Homestead|Veteran|WW2|Korea|Vietnam|Blind|Parsonage|Municipal|Tree Growth|"
    r"Farmland|Open Space|Solar|Renewable|Charitable|Benevolent|Literary|Fraternal|Cemetery|"
    r"Church|School|Non[- ]?Profit|State|Federal|County|Veterans|Widow|Exempt).*)$",
    re.I,
)
DEED_RE = re.compile(r"\bB\d+P\d+\b")
ML_LINE_RE = re.compile(r"^\s*(\d{1,4})\s*-\s*([0-9A-Za-z].*)$")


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


# Explicit disambiguation for shorthand multi-lot / combined entries in the 2026 commitment book
MULTI_LOT_OVERRIDES = {
    "001-014 & 015":     [("1", "14"), ("1", "15")],
    "001-045&046":       [("1", "45"), ("1", "46")],
    "002-022&023":       [("2", "22"), ("2", "23")],
    "002-030-001&017":   [("2", "30-1"), ("2", "17")],
    "003-009&004":       [("3", "9"), ("3", "4")],
    "003-028&026":       [("3", "28"), ("3", "26")],
    "003-037&039":       [("3", "37"), ("3", "39")],
    "005-004&006":       [("5", "4"), ("5", "6")],
    "006-007+006-008-1": [("6", "7"), ("6", "8-1")],
    "008-006&015-001":   [("8", "6"), ("15", "1")],
    "008-008&015-003":   [("8", "8"), ("15", "3")],
    "008-011&014-001":   [("8", "11"), ("14", "1")],
    "012-028-003 & 002": [("12", "28-3"), ("12", "28-2")],
    "012-043 & 045":     [("12", "43"), ("12", "45")],
    "012-051&019-010":   [("12", "51"), ("19", "10")],
    "014-020 & 019":     [("14", "20"), ("14", "19")],
    "015-019+019-001":   [("15", "19"), ("19", "1")],
    "016-022-001&024-1": [("16", "22-1"), ("24", "1")],
    "017-036&014-007":   [("17", "36"), ("14", "7")],
    "017-078&023-003":   [("17", "78"), ("23", "3")],
    "019-011+12":        [("19", "11"), ("19", "12")],
    "021-005-1-2-3-4":   [("21", "5-1"), ("21", "5-2"), ("21", "5-3"), ("21", "5-4")],
    "022-012&019":       [("22", "12"), ("22", "19")],
    "022-015&023-020":   [("22", "15"), ("23", "20")],
    "023-010-001+024-1": [("23", "10-1"), ("24", "1")],
    "024-012&016-043":   [("24", "12"), ("16", "43")],
}


def parse_map_lot_tokens(raw: str) -> tuple[dict | None, list[dict]]:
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

    # Skip obvious non-map-lot text (street addresses like "801-644 MAIN STREET")
    if re.search(r"\b(ROAD|RD|STREET|ST|AVE|LANE|LN|DR|DRIVE|BOX|ME\s+0\d{4}|NEW PORTLAND)\b", s, re.I):
        return None, []

    # Strip building-on-leased-land marker ("-ON" / " ON")
    is_sub = False
    s_clean = re.sub(r"[\s-]+ON\s*$", "", s, flags=re.I).strip()
    if s_clean != s:
        is_sub = True

    s_clean = re.sub(r"\*", "", s_clean)
    s_clean = re.sub(r"\s*\([^)]*\)", "", s_clean).strip()
    m0 = re.match(r"^(\d{1,4})\s*-\s*([0-9][0-9A-Za-z-]*)$", s_clean)
    if not m0:
        # Handle fallback separators '+' / '&' / ','
        chunks = [c.strip() for c in re.split(r"[,;&+]", s_clean) if c.strip()]
        lots = []
        cur_map = None
        for ch in chunks:
            mf = re.match(r"^(\d{1,3})\s*-\s*([0-9][0-9A-Za-z-]*)$", ch)
            if mf:
                mn = int(mf.group(1))
                if 1 <= mn <= 24:
                    cur_map = str(mn)
                    lots.append((cur_map, _norm_segs(mf.group(2))))
            elif cur_map and re.match(r"^\d+[A-Za-z0-9-]*$", ch):
                lots.append((cur_map, _norm_segs(ch)))
        if not lots:
            return None, []
        def _mk_f(mm, ll):
            pid = f"{mm}-{ll}"
            return {"map_num": mm, "lot": ll, "parcelid": pid, "is_sub_acct": is_sub, "parent_parcelid": pid, "is_utility": False}
        return _mk_f(*lots[0]), [_mk_f(*x) for x in lots[1:] if f"{x[0]}-{x[1]}" != f"{lots[0][0]}-{lots[0][1]}"]

    map_num = str(int(m0.group(1)))
    lot = _norm_segs(m0.group(2))
    pid = f"{map_num}-{lot}"
    is_util = int(map_num) > 24
    return {
        "map_num": map_num,
        "lot": lot,
        "parcelid": pid,
        "is_sub_acct": is_sub,
        "parent_parcelid": pid,
        "is_utility": is_util,
    }, []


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
    left_lines = []

    for ln in body_lines:
        if not ln.strip():
            continue
        # Strip right-column Acres / Soft: / Mixed: / Hard: / exemption codes
        work = ln.rstrip()
        ma = ACRES_RE.search(work)
        if ma:
            acres = _to_float(ma.group(1))
            left = work[: ma.start()].strip()
            rest = work[ma.end():].strip()
            if rest:
                me = EXEMPT_RE.search(rest)
                exemptions.append(me.group(1).strip() if me else rest)
            if left:
                left_lines.append(left)
            continue
        mf = FOREST_RE.search(work)
        if mf:
            left = work[: mf.start()].strip()
            rest = work[mf.end():].strip()
            if rest:
                me = EXEMPT_RE.search(rest)
                if me:
                    exemptions.append(me.group(1).strip())
            if left:
                left_lines.append(left)
            continue
        me = EXEMPT_RE.search(work)
        if me and work.index(me.group(1)) > 35:
            left = work[: me.start()].strip()
            exemptions.append(me.group(1).strip())
            if left:
                left_lines.append(left)
            continue
        # Skip trailing pure-numeric exemption value columns (e.g. "   11,393")
        s_strip = work.strip()
        if re.match(r"^[\d,]+\s*$", s_strip) and len(work) - len(work.lstrip()) > 35:
            continue
        # Strip right-column stray numbers far past left text
        left_only = re.split(r"\s{5,}(?=[\d,]+\s*$|\d{2}\s+[A-Za-z])", work)[0].strip()
        if left_only:
            left_lines.append(left_only)

    # Locate map-lot line (from bottom, skipping deed references)
    ml_idx = None
    for i in range(len(left_lines) - 1, -1, -1):
        cand = left_lines[i]
        if DEED_RE.search(cand):
            continue
        if re.match(r"^\d{2}/\d{2}/\d{4}(\s|$)", cand):
            continue
        if re.search(r"\b(ROAD|RD|STREET|ST|AVE|LANE|LN|DR|DRIVE|CT|BOX|WAY|CIRCLE|LOOP|HIGHWAY|HWY|RTE|ROUTE|ME\s+0\d{4})\b", cand, re.I):
            continue
        if ML_LINE_RE.match(cand) and not re.match(r"^\d{5}-\d{4}$", cand) and "LLC" not in cand.upper():
            ml_idx = i
            break

    map_lot_raw = None
    situs_addr = None
    deed_lines = []
    if ml_idx is not None:
        map_lot_raw = left_lines[ml_idx].strip()
        if ml_idx > 0:
            prev = left_lines[ml_idx - 1].strip()
            if not re.search(r"\b[A-Z]{2}\s+\d{5}(-\d{4})?$", prev) and not re.match(r"^\d{4}$", prev):
                situs_addr = prev
        deed_lines = left_lines[ml_idx + 1:]
        prefix = left_lines[: ml_idx - (1 if situs_addr else 0)]
    else:
        prefix = left_lines

    addr_lines = []
    for ln in prefix:
        if not addr_lines and not re.search(r"\d|PO BOX|P\.?\s*O\.?\s*BOX|C/O|BOX\s+\d", ln, re.I):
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
            if "Real Estate Tax Commitment Book" in ln or "TAX COMMITMENT" in ln:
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

    print(
        f"Parsed {len(records)} accounts (non-utility M-L={len(with_ml)}, utility={len(utility)}, "
        f"no-ML={len(no_ml)}, multi-lot={out['multi_lot_accounts']})"
    )
    print("Printed :", printed_totals)
    print("Computed:", comp)
    print("Exact match:", out["totals_match"])
    print("Lots per map:", {m: len(by_map.get(m, {})) for m in C.ALL_MAPS})
    if no_ml:
        print("Sample no-ML:", [(r["account"], r["owner"], r["map_lot_raw"], r["total_value"]) for r in no_ml[:10]])


if __name__ == "__main__":
    main()
