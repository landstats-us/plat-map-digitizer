"""Parse Oakfield 2020 Real Estate Tax Commitment Book (TRIO PDF) into structured JSON."""
from __future__ import annotations
import json
import os
import re
from collections import Counter
import pymupdf
import config as C

# Matches standard TRIO map-lot codes AND Oakfield variants:
# '017-036', '025-019A', '002-008-E', '23A-012', '22A-012', '008-13.6',
# '004 010-C', '008-08.5.6,7', '009-003.8A', '007-001-ON', '013-004,005', '13A-002'
_MAP_LOT_RE = re.compile(
    r"^(?:\d{2,3}[A-Z]?)[-\s]+\d{1,3}(?:[A-Z0-9.,&/\s-]*)$",
    re.I,
)
_MAP_LOT_STRICT_RE = re.compile(
    r"^(?:0?\d{2}[A-Z]?|00\d)[-\s]\d{1,3}(?:[-.][0-9A-Z]+)*(?:[,&/]\s*[0-9A-Z.-]+)*$",
    re.I,
)
_STREET_WORD_RE = re.compile(
    r"\b(RD|ROAD|ST|STREET|AVE|AVENUE|LN|LANE|DR|DRIVE|WAY|HWY|PKWY|BLVD|CIR|CT|PL|"
    r"LAKE|LK|SPAULD|SPAULDING|TIMON|TIMONEY|SKITACOOK|LAND|LOT|ISLAND|MT|RIDGE|HILL|"
    r"SETTLEMENT|SOUTH|NORTH|EAST|WEST|MAIN|RIVER|SCHOOL|CHURCH|OLD|NEW|MILL|OAK|"
    r"BROOK|POND|FIELD|TOWN|SMYRNA|OAKFIELD|BROOKS|THOMPSON|BROWN|GULCH|NADEAU|CALVIN|CLARK|"
    r"HOUSE|CAMP|GARAGE|BLDG|BARN|SHED|MOBILE|MH|APT|UNIT|ROUTE|RT|RTE|EXT|TRAIL|TRL|"
    r"CROSSING|CEMETERY|BALL|PARK|BRIDGE|FOREST|WOODS|SWAMP|DAM|COVE|POINT|PT|BEACH|CREEK)\b",
    re.I,
)
_INT_RE = re.compile(r"^-?\d{1,3}(?:,\d{3})*$")
_NUM_RE = re.compile(r"^-?\d{1,3}(?:,\d{3})*\.\d{2}$")
_DEED_RE = re.compile(r"\bB\d+P\d+\b|\b\d{2}/\d{2}/\d{4}\b")


def _parse_int(s: str) -> int:
    return int(s.replace(",", "").strip())


def _parse_float(s: str) -> float:
    return float(s.replace(",", "").strip())


def _looks_like_map_lot(s: str) -> bool:
    s = s.strip()
    if not s or _STREET_WORD_RE.search(s):
        return False
    # Exclude PO box, zip codes, phone numbers, dates, deed refs
    if re.search(r"\b(PO|BOX|ME|04\d{3})\b", s, re.I):
        return False
    if re.fullmatch(r"\d{3}-\d{3}-\d{4}", s):
        return False
    if re.fullmatch(r"\d{2}/\d{2}/\d{4}", s):
        return False
    if re.match(r"^\d{3}[A-Z]?[-\s]\d{2,3}", s, re.I):
        return True
    if re.match(r"^\d{1,2}[A-Z]-\d{2,3}", s, re.I):
        return True
    return False


def _norm_lot_parts(raw: str):
    raw = raw.strip().upper().rstrip("-.,")
    is_sub_on = bool(re.search(r"[-.]0?ON\d*$", raw))
    # Replace first space separating map from lot e.g. '004 010-C' -> '004-010-C'
    raw = re.sub(r"^(\d{2,3}[A-Z]?)\s+(\d)", r"\1-\2", raw)
    # Normalize dot sub-lot separators ('008-13.6' -> '008-13-6', '008-08.5.6,7' -> '008-08-5')
    m_head = re.match(r"^([0-9]+[A-Z]?)-(.+)$", raw)
    if not m_head:
        return None, None, None, None, is_sub_on
    mp, rest = m_head.group(1), m_head.group(2)
    m_mp = re.fullmatch(r"0*(\d+)([A-Z]?)", mp)
    m_str = f"{int(m_mp.group(1))}{m_mp.group(2)}" if m_mp else (mp.lstrip("0") or "0")

    # Split rest on first comma/&/slash for primary lot token
    primary_rest = re.split(r"[,&/]", rest)[0].strip()
    # Replace dots with dashes inside sublots
    primary_rest = primary_rest.replace(".", "-")
    parts = [p.strip() for p in primary_rest.split("-") if p.strip()]
    if not parts:
        return m_str, None, None, None, is_sub_on
    m_p0 = re.fullmatch(r"0*(\d+)([A-Z]*)", parts[0])
    l_base = f"{int(m_p0.group(1))}{m_p0.group(2)}" if m_p0 else parts[0]
    if len(parts) == 1:
        return m_str, l_base, l_base, l_base, is_sub_on
    p1 = parts[1]
    if p1 in ("000", "0"):
        if len(parts) >= 3:
            p2 = parts[2]
            if re.fullmatch(r"0?ON\d*", p2):
                return m_str, l_base, f"{l_base}-{p2}", l_base, True
            return m_str, l_base, f"{l_base}-{p2}", l_base, False
        return m_str, l_base, l_base, l_base, False
    if re.fullmatch(r"0?ON\d*", p1):
        return m_str, l_base, f"{l_base}-{p1}", l_base, True
    if re.fullmatch(r"[A-Z]", p1) and len(parts) == 2:
        # e.g. '002-008-E' -> '8E' (or keep '8-E' too? normalize consistently!)
        return m_str, f"{l_base}-{p1}", f"{l_base}-{p1}", l_base, False
    m_s = re.fullmatch(r"0*(\d+)([A-Z]*)", p1)
    sub = f"{int(m_s.group(1))}{m_s.group(2)}" if m_s else p1
    if len(parts) >= 3:
        if re.fullmatch(r"0?ON\d*", parts[2]):
            return m_str, f"{l_base}-{sub}", f"{l_base}-{sub}-{parts[2]}", l_base, True
        if re.fullmatch(r"[A-Z]", parts[2]):
            return m_str, f"{l_base}-{sub}{parts[2]}", f"{l_base}-{sub}{parts[2]}", l_base, False
        return m_str, f"{l_base}-{sub}-{parts[2]}", f"{l_base}-{sub}-{parts[2]}", l_base, is_sub_on
    return m_str, f"{l_base}-{sub}", f"{l_base}-{sub}", l_base, is_sub_on


def _group_rows(words, y_tol=2.5):
    words_sorted = sorted(words, key=lambda w: (w[1], w[0]))
    rows = []
    for w in words_sorted:
        if rows and abs(w[1] - rows[-1]["y"]) <= y_tol:
            rows[-1]["words"].append(w)
        else:
            rows.append({"y": w[1], "words": [w]})
    for r in rows:
        r["words"].sort(key=lambda w: w[0])
    return rows


def parse(pdf_path: str = C.COMMITMENT_PDF, out_path: str = C.TAX_ROLL_JSON):
    C.ensure_dirs()
    doc = pymupdf.open(pdf_path)
    accounts = []
    final_totals = None
    blank_accounts = 0

    for pno in range(len(doc)):
        words = doc[pno].get_text("words")
        rows = _group_rows(words)
        body_rows = []
        for r in rows:
            txt = " ".join(w[4] for w in r["words"])
            # Header ends around y=55; first account on page starts at y=63.9
            if r["y"] < 57:
                continue
            if "Final Totals:" in txt:
                vals = [w[4] for w in r["words"] if _INT_RE.match(w[4]) or _NUM_RE.match(w[4])]
                if len(vals) >= 5:
                    final_totals = {
                        "land": _parse_int(vals[0]),
                        "building": _parse_int(vals[1]),
                        "exempt": _parse_int(vals[2]),
                        "total": _parse_int(vals[3]),
                        "tax": _parse_float(vals[4]),
                    }
                continue
            if "Page Totals:" in txt or "Subtotals:" in txt or r["y"] > 715:
                continue
            body_rows.append(r)

        starts = []
        for i, r in enumerate(body_rows):
            ws = r["words"]
            acct_ws = [w for w in ws if w[0] < 80 and re.fullmatch(r"\d+", w[4])]
            num_ws = [w for w in ws if w[0] >= 200 and (_INT_RE.match(w[4]) or _NUM_RE.match(w[4]))]
            if acct_ws and len(num_ws) >= 4:
                starts.append(i)

        for bi, si in enumerate(starts):
            ei = starts[bi + 1] if bi + 1 < len(starts) else len(body_rows)
            block = body_rows[si:ei]
            first = block[0]["words"]
            acct_num = int([w for w in first if w[0] < 80 and re.fullmatch(r"\d+", w[4])][0][4])

            land = bldg = exempt = total = 0
            tax = 0.0
            owner_parts = [w[4] for w in first if 80 <= w[0] < 205]
            money_ws = [(w[0], w[4]) for w in first if w[0] >= 205 and (_INT_RE.match(w[4]) or _NUM_RE.match(w[4]))]
            if len(money_ws) >= 5:
                land = _parse_int(money_ws[-5][1])
                bldg = _parse_int(money_ws[-4][1])
                exempt = _parse_int(money_ws[-3][1])
                total = _parse_int(money_ws[-2][1])
                tax = _parse_float(money_ws[-1][1])
            elif len(money_ws) == 4:
                land = _parse_int(money_ws[0][1])
                bldg = _parse_int(money_ws[1][1])
                exempt = _parse_int(money_ws[2][1])
                total = _parse_int(money_ws[3][1])

            left_lines = [" ".join(owner_parts)] if owner_parts else []
            acres = None
            exemptions = []
            deed_tokens = []
            map_lot_raw = None
            map_lot_line_idx = None

            for r in block[1:]:
                ws = r["words"]
                l_ws = [w[4] for w in ws if w[0] < 205]
                r_ws = [(w[0], w[4]) for w in ws if w[0] >= 205]
                l_txt = " ".join(l_ws).strip()
                r_txt = " ".join(t for _, t in r_ws).strip()

                if r_txt:
                    if re.search(r"\bAcres\b", r_txt):
                        m = re.search(r"Acres\s+([\d,]+\.\d+|\d+)", r_txt)
                        if m:
                            acres = _parse_float(m.group(1))
                        ex_txt = " ".join(t for x, t in r_ws if x >= 340).strip()
                        if ex_txt:
                            exemptions.append(ex_txt)
                    elif r_txt.startswith(("Soft:", "Mixed:", "Hard:")):
                        ex_txt = " ".join(
                            t for x, t in r_ws if x >= 355 and not _INT_RE.match(t) and not _NUM_RE.match(t)
                        ).strip()
                        if ex_txt:
                            exemptions.append(ex_txt)
                    elif re.search(r"Homestead|Veteran|Blind|Renewable|Betr|Tree|Farmland|Open Space", r_txt, re.I):
                        exemptions.append(r_txt)

                if l_txt:
                    if _DEED_RE.search(l_txt) and map_lot_line_idx is not None:
                        deed_tokens.append(l_txt)
                    else:
                        if map_lot_raw is None and _looks_like_map_lot(l_txt):
                            map_lot_raw = l_txt
                            map_lot_line_idx = len(left_lines)
                        elif map_lot_line_idx is not None:
                            deed_tokens.append(l_txt)
                        left_lines.append(l_txt)

            owner = left_lines[0] if left_lines else ""
            if not map_lot_raw and owner in (",", "") and land == 0 and bldg == 0 and total == 0:
                blank_accounts += 1
                continue

            pre_ml = left_lines[:map_lot_line_idx] if map_lot_line_idx is not None else left_lines
            csz_idx = None
            for idx_l, ln in enumerate(pre_ml):
                if re.search(r"\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b", ln):
                    csz_idx = idx_l
            situs_addr = None
            mailing_addr = None
            if csz_idx is not None:
                situs_lines = pre_ml[csz_idx + 1:]
                if situs_lines:
                    situs_addr = ", ".join(situs_lines)
                name_end = 1
                for k in range(1, csz_idx):
                    ln = pre_ml[k]
                    if re.search(r"^(PO\s|P\.O\.|BOX|\d+\s|C/O|RR\s|HC\s)", ln, re.I):
                        break
                    if re.search(r"\b(RD|ROAD|ST|STREET|AVE|AVENUE|DR|DRIVE|LN|LANE|WAY|CT|PL|BLVD|HWY|PKWY|CIR|TER|RTE|ROUTE)\b\.?$", ln, re.I):
                        break
                    if (
                        "," in ln
                        or re.search(r"\b(INC\.?|LLC|LTD|TRUST|TRUSTEE|TRUSTEES|CHURCH|ESTATE|HEIRS|J/T|\(JT\)|\(J/T\)|ET\s+AL|CO\.?)\b", ln, re.I)
                        or (k == 1 and re.fullmatch(r"[A-Z .'-]+", ln) and not re.search(r"\d", ln))
                    ):
                        name_end = k + 1
                    else:
                        break
                owner = " ".join(pre_ml[:name_end]).strip()
                mailing_addr = ", ".join(pre_ml[name_end:csz_idx + 1]).strip() or None
            else:
                if len(pre_ml) >= 2:
                    situs_addr = pre_ml[-1]
                    owner = " ".join(pre_ml[:-1]).strip()

            m_str, lot, lot_full, lot_base, is_sub_on = (
                _norm_lot_parts(map_lot_raw) if map_lot_raw else (None, None, None, None, False)
            )
            accounts.append({
                "account": acct_num,
                "owner": owner,
                "mailing_addr": mailing_addr,
                "situs_addr": situs_addr,
                "map_lot_raw": map_lot_raw,
                "map": m_str,
                "lot": lot,
                "lot_full": lot_full,
                "lot_base": lot_base,
                "is_sub_on": is_sub_on,
                "acres": acres,
                "land_value": land,
                "building_value": bldg,
                "exempt_value": exempt,
                "total_value": total,
                "tax_amount": round(tax, 2),
                "exemptions": exemptions,
                "deed_ref": " ".join(deed_tokens).strip() or None,
                "page": pno + 1,
            })

    sum_land = sum(a["land_value"] for a in accounts)
    sum_bldg = sum(a["building_value"] for a in accounts)
    sum_ex = sum(a["exempt_value"] for a in accounts)
    sum_tot = sum(a["total_value"] for a in accounts)
    sum_tax = round(sum(a["tax_amount"] for a in accounts), 2)
    by_map = Counter(a["map"] for a in accounts if a["map"])

    out = {
        "tax_year": C.TAX_YEAR,
        "source_pdf": os.path.basename(pdf_path),
        "source_url": C.COMMITMENT_URL,
        "pages": len(doc),
        "n_accounts": len(accounts),
        "n_blank_skipped": blank_accounts,
        "n_with_map_lot": sum(1 for a in accounts if a["map_lot_raw"]),
        "n_distinct_map_lots": len({a["map_lot_raw"] for a in accounts if a["map_lot_raw"]}),
        "total_acres": round(sum(a["acres"] or 0.0 for a in accounts), 2),
        "sums": {
            "land": sum_land,
            "building": sum_bldg,
            "exempt": sum_ex,
            "total": sum_tot,
            "tax": sum_tax,
        },
        "pdf_final_totals": final_totals,
        "by_map": dict(sorted(by_map.items(), key=lambda kv: (int(re.sub(r"\D", "", kv[0]) or 999), kv[0]))),
        "accounts": accounts,
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(
        f"Parsed {len(accounts)} accounts (skipped {blank_accounts} blank), "
        f"{out['n_with_map_lot']} w/ map-lot ({out['n_distinct_map_lots']} distinct), "
        f"acres={out['total_acres']}"
    )
    print(f"  Parsed sums: land={sum_land:,} bldg={sum_bldg:,} ex={sum_ex:,} tot={sum_tot:,} tax={sum_tax:,.2f}")
    if final_totals:
        print(
            f"  PDF totals : land={final_totals['land']:,} bldg={final_totals['building']:,} "
            f"ex={final_totals['exempt']:,} tot={final_totals['total']:,} tax={final_totals['tax']:,.2f}"
        )
        ok = (
            sum_land == final_totals["land"]
            and sum_bldg == final_totals["building"]
            and sum_ex == final_totals["exempt"]
            and sum_tot == final_totals["total"]
            and abs(sum_tax - final_totals["tax"]) < 0.02
        )
        print(f"  CHECKSUM EXACT MATCH: {ok}")
    print(f"  By map: {out['by_map']}")
    no_ml = [a for a in accounts if not a["map_lot_raw"]]
    if no_ml:
        print(f"  Without map-lot ({len(no_ml)}):")
        for a in no_ml[:20]:
            print(f"    acct={a['account']} owner={a['owner']!r} situs={a['situs_addr']!r} tot={a['total_value']}")


if __name__ == "__main__":
    parse()
