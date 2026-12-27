"""Parse Jackman, ME 2026 Real Estate Tax Commitment Book PDF into structured JSON.

Verifies computed column sums against printed Final Totals:
  Land:      80,007,800
  Building: 134,768,900
  Exempt:    41,967,000
  Total:    172,809,700
  Tax:        2,172,218.34

Outputs:
  * data/jackman/work/tax_roll_2026.json
  * data/jackman/work/map_XX.expected_roll.json (for Maps 1..15)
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
EXEMPT_RE = re.compile(
    r"(\d{2}\s+(?:Homestead|Veteran|Blind|Parsonage|Municipal|Tree Growth|Farmland|Open Space|Solar|Renewable|Charitable|Benevolent|Literary|Fraternal|Cemetery|Church|School|Non[- ]?Profit|State|Federal|Town|County|Public|District|Hospital|Water|Sewer|Airport).*)$",
    re.I,
)
DEED_RE = re.compile(r"\bB\d+P\d+\b")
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


MULTI_LOT_OVERRIDES: dict[str, list[tuple[str, str]]] = {
    "013-027+26": [("13", "27"), ("13", "26")],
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
                "is_on_leased": False,
            }

        return _mk_ov(lots[0][0], lots[0][1]), [_mk_ov(mm, ll) for mm, ll in lots[1:]]

    # Campground / mobile-home-park leased spaces (e.g. "003-041-08 KOLM", "005-009-ON-3", "004-015 B02")
    m_camp = re.match(r"^003-041-\d+\s+[A-Z]+$", s, re.I)
    if m_camp:
        return {
            "map_num": "3", "lot": "41", "parcelid": "3-41",
            "is_sub_acct": True, "parent_parcelid": "3-41",
            "is_utility": False, "is_on_leased": True,
        }, []
    m_on_n = re.match(r"^(\d{1,3})-(\d+)-ON-\d+$", s, re.I)
    if m_on_n:
        mm, ll = str(int(m_on_n.group(1))), _norm_segs(m_on_n.group(2))
        pid = f"{mm}-{ll}"
        return {
            "map_num": mm, "lot": ll, "parcelid": pid,
            "is_sub_acct": True, "parent_parcelid": pid,
            "is_utility": False, "is_on_leased": True,
        }, []
    m_sub_sp = re.match(r"^(\d{1,3})-(\d+[A-Z0-9-]*)\s+(?:[A-Z]|[A-Z]\d{2})$", s, re.I)
    if m_sub_sp:
        mm, ll = str(int(m_sub_sp.group(1))), _norm_segs(m_sub_sp.group(2))
        pid = f"{mm}-{ll}"
        return {
            "map_num": mm, "lot": ll, "parcelid": pid,
            "is_sub_acct": True, "parent_parcelid": pid,
            "is_utility": False, "is_on_leased": True,
        }, []

    if re.search(r"\b(ROAD|RD|STREET|ST|AVE|LANE|LN|BOX|ME\s+0\d{4}|JACKMAN)\b", s, re.I):
        return None, []

    is_on_leased = bool(re.search(r"\bON\b\s*$", s, re.I))
    s_norm = re.sub(r"\*", "", s)
    s_norm = re.sub(r"\b(ON|LOT|MH|BLDG|GARAGE|CAMP|BLDGS|ONLY)\b", " ", s_norm, flags=re.I)
    s_norm = re.sub(r"\s*\(\s*([A-Z])\s*\)", r"-\1", s_norm, flags=re.I)
    s_norm = re.sub(r"\s*\([^)]*\)", "", s_norm).strip()
    # Expand compact "011-027&028" -> "011-027 & 028"
    s_norm = re.sub(r"\s*([&,;])\s*", r" \1 ", s_norm)
    s_norm = re.sub(r"(\d{1,3}-\d+[A-Za-z0-9-]*)\s+(?=\d{1,3}-\d)", r"\1, ", s_norm)
    s_norm = re.sub(r"\s+", " ", s_norm).strip()

    m0 = re.match(r"^(\d{1,3})\s*-\s*(\d+[A-Za-z0-9-]*)", s_norm)
    if not m0:
        return None, []
    map_num = str(int(m0.group(1)))
    if map_num == "999" or int(map_num) > 15 or int(map_num) < 1:
        return {
            "map_num": map_num,
            "lot": _norm_segs(m0.group(2)),
            "parcelid": f"{map_num}-{_norm_segs(m0.group(2))}",
            "is_sub_acct": is_on_leased,
            "parent_parcelid": f"{map_num}-{_norm_segs(m0.group(2))}",
            "is_utility": map_num in ("999", "0") or int(map_num) > 15,
            "is_on_leased": is_on_leased,
        }, []

    chunks = [c.strip() for c in re.split(r"[,;&]", s_norm) if c.strip()]
    lots: list[tuple[str, str]] = []
    cur_map = map_num
    for i, ch in enumerate(chunks):
        ch_clean = re.sub(r"\b(P/O|PART OF|MAP|LOT|ON|AND|PLUS)\b", " ", ch, flags=re.I).strip()
        ch_clean = re.sub(r"\s+", " ", ch_clean)
        if not ch_clean:
            continue
        mf = re.match(r"^(\d{1,3})\s*-\s*(\d+[A-Za-z0-9-]*)$", ch_clean)
        if mf:
            first_n = int(mf.group(1))
            rest = mf.group(2)
            if i == 0:
                cur_map = str(first_n)
                lots.append((cur_map, _norm_segs(rest)))
            elif "-" in rest and 1 <= first_n <= 15 and len(mf.group(1)) == 3:
                cur_map = str(first_n)
                lots.append((cur_map, _norm_segs(rest)))
            elif len(mf.group(1)) == 3 and 1 <= first_n <= 15:
                cur_map = str(first_n)
                lots.append((cur_map, _norm_segs(rest)))
            elif "-" in rest and 1 <= first_n <= 15 and len(mf.group(1)) <= 2 and first_n == int(cur_map):
                lots.append((cur_map, _norm_segs(rest)))
            else:
                lots.append((cur_map, _norm_segs(ch_clean)))
            continue
        mb = re.match(r"^(\d+[A-Za-z0-9]*)$", ch_clean)
        if mb and lots:
            prev_lot = lots[-1][1]
            if "-" in prev_lot and len(mb.group(1)) <= 3:
                prefix = prev_lot.rsplit("-", 1)[0]
                lots.append((cur_map, f"{prefix}-{_norm_segs(mb.group(1))}"))
            else:
                lots.append((cur_map, _norm_segs(mb.group(1))))

    if not lots:
        return None, []

    def _mk(mm, ll):
        pid = f"{mm}-{ll}"
        return {
            "map_num": mm,
            "lot": ll,
            "parcelid": pid,
            "is_sub_acct": is_on_leased,
            "parent_parcelid": pid,
            "is_utility": False,
            "is_on_leased": is_on_leased,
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

    lines = [ln.rstrip() for ln in body_lines if ln.strip()]

    left_lines = []
    for ln in lines:
        ma = ACRES_RE.search(ln)
        if ma:
            acres = _to_float(ma.group(1))
            left = ln[: ma.start()].strip()
            rest = ln[ma.end():].strip()
            if rest:
                me = EXEMPT_RE.search(rest)
                exemptions.append(me.group(1).strip() if me else rest)
            if left:
                left_lines.append(left)
            continue
        # Strip right-column Soft:/Mixed:/Hard: lines & remarks
        m_tree = re.search(r"\b(?:Soft|Mixed|Hard):\s*[\d,.]+", ln)
        if m_tree:
            left = ln[: m_tree.start()].strip()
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
        # Skip pure right-column note lines (indented >= 30 spaces and not map-lot/deed)
        stripped = ln.strip()
        leading_sp = len(ln) - len(ln.lstrip())
        if leading_sp >= 30 and not ML_LINE_RE.match(stripped) and not DEED_RE.search(stripped):
            continue
        left_lines.append(stripped)

    ml_idx = None
    for i in range(len(left_lines) - 1, -1, -1):
        cand = left_lines[i]
        if DEED_RE.search(cand):
            continue
        if re.match(r"^\d{2}/\d{2}/\d{4}(\s|$)", cand):
            continue
        if ML_LINE_RE.match(cand) and not re.search(
            r"\b(ROAD|RD|STREET|ST|AVE|LANE|LN|DR|DRIVE|CT|BOX|WAY|CIRCLE|LOOP|HIGHWAY|HWY|RTE|ROUTE|ME\s+0\d{4})\b",
            cand,
            re.I,
        ):
            if not re.match(r"^\d{5}-\d{4}$", cand) and "LLC" not in cand.upper():
                ml_idx = i
                break

    if ml_idx is not None:
        map_lot_raw = left_lines[ml_idx].strip()
        if ml_idx > 0:
            prev = left_lines[ml_idx - 1].strip()
            if not re.search(r"\b[A-Z]{2}\s+\d{5}(?:[-\s]\d{4})?$", prev) and not re.search(r"\b[A-Z]{2}\s+[A-Z]\d[A-Z]\s*\d[A-Z]\d$", prev):
                situs_addr = prev
        deed_lines = left_lines[ml_idx + 1:]
        prefix = left_lines[: ml_idx - (1 if situs_addr else 0)]
    else:
        prefix = left_lines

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

    for page in pages:
        lines = page.splitlines()
        cur_m = None
        cur_body: list[str] = []
        for ln in lines:
            if "Real Estate Tax Commitment Book" in ln or "2026 TAX COMMITMENT" in ln:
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
                    "is_on_leased": ml.get("is_on_leased", False),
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
        "on_leased_accounts": sum(1 for r in with_ml if r["map_lot"].get("is_on_leased")),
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
        f"no-ML={len(no_ml)}, multi-lot={out['multi_lot_accounts']}, leased-ON={out['on_leased_accounts']})"
    )
    print("Printed :", printed_totals)
    print("Computed:", comp)
    print("Exact match:", out["totals_match"])
    print("Lots per map:", {m: len(by_map.get(m, {})) for m in C.ALL_MAPS})
    if no_ml:
        print("Sample no-ML:", [(r["account"], r["owner"], r["map_lot_raw"], r["total_value"]) for r in no_ml[:20]])
    if utility:
        print("Utility:", [(r["account"], r["owner"], r["map_lot_raw"], r["total_value"]) for r in utility[:15]])


if __name__ == "__main__":
    main()
