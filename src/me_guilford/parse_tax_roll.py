"""Parse Guilford 2025 Real Estate Tax Commitment Book (TRIO PDF) into structured JSON."""
from __future__ import annotations
import json
import os
import re
from collections import Counter
import pymupdf
import config as C

_MAP_LOT_RE = re.compile(r"^(\d{3})-(\d{2,3})(?:[-,]([A-Z0-9&,\s-]+))?$", re.I)
_INT_RE = re.compile(r"^-?\d{1,3}(?:,\d{3})*$")
_NUM_RE = re.compile(r"^-?\d{1,3}(?:,\d{3})*\.\d{2}$")
_DEED_RE = re.compile(r"\bB\d+P\d+\b|\b\d{2}/\d{2}/\d{4}\b")


def _parse_int(s: str) -> int:
    return int(s.replace(",", "").strip())


def _parse_float(s: str) -> float:
    return float(s.replace(",", "").strip())


def _norm_lot_parts(raw: str):
    """'004-039-000' -> map='4', lot='39', lot_full='39', lot_base='39', is_sub_on=False.
       '002-006-002' -> map='2', lot='6-2', lot_full='6-2', lot_base='6', is_sub_on=False.
       '001-041-ON'  -> map='1', lot='41', lot_full='41-ON', lot_base='41', is_sub_on=True.
    """
    raw = raw.strip().upper().rstrip("-")
    is_sub_on = bool(re.search(r"-0?ON\d*$", raw))
    # Handle multi-lot strings like '005-015-003&004', '004-040,040-1,041', '009-001-006 & 007'
    parts = raw.split("-")
    if len(parts) < 2:
        return None, None, None, None, is_sub_on
    m_str = str(int(parts[0])) if parts[0].isdigit() else parts[0].lstrip("0") or "0"
    p1 = re.split(r"[,&]", parts[1])[0].strip()
    l_base = str(int(p1)) if p1.isdigit() else re.sub(r"^0+", "", p1) or "0"
    if len(parts) == 2 or not parts[2]:
        return m_str, l_base, l_base, l_base, is_sub_on
    p2 = parts[2].strip()
    if p2 in ("000", "0"):
        if len(parts) >= 4:
            p3 = parts[3].strip()
            if re.fullmatch(r"0?ON\d*", p3):
                return m_str, l_base, f"{l_base}-{p3}", l_base, True
            return m_str, l_base, f"{l_base}-{p3}", l_base, p3 in ("001", "002") and False
        return m_str, l_base, l_base, l_base, False
    if re.fullmatch(r"0?ON\d*", p2):
        return m_str, l_base, f"{l_base}-{p2}", l_base, True
    if "&" in p2 or "," in p2 or len(parts) >= 4:
        if len(parts) >= 4 and re.fullmatch(r"0?ON\d*", parts[3].strip()):
            sub = str(int(p2)) if p2.isdigit() else p2
            return m_str, f"{l_base}-{sub}", f"{l_base}-{sub}-{parts[3].strip()}", l_base, True
        # e.g. 003-019-002-A -> 19-2A ; 005-015-003&004 -> first token 15-3
        first_p2 = re.split(r"[,&]", p2)[0].strip()
        sub = str(int(first_p2)) if first_p2.isdigit() else first_p2
        if len(parts) >= 4 and re.fullmatch(r"[A-Z]", parts[3].strip()):
            return m_str, f"{l_base}-{sub}{parts[3].strip()}", f"{l_base}-{sub}{parts[3].strip()}", l_base, False
        if len(parts) >= 4 and parts[3].strip().isdigit():
            return m_str, f"{l_base}-{sub}", f"{l_base}-{sub}-{parts[3].strip()}", l_base, False
        return m_str, f"{l_base}-{sub}", f"{l_base}-{sub}", l_base, is_sub_on
    # Check trailing letter e.g. 001-026-002B
    m_al = re.fullmatch(r"0*(\d+)([A-Z]*)", p2)
    sub = f"{int(m_al.group(1))}{m_al.group(2)}" if m_al else p2
    lot_full = f"{l_base}-{sub}"
    return m_str, lot_full, lot_full, l_base, is_sub_on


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
        # Filter header (y < 68) and footer (y > 715)
        body_rows = []
        for r in rows:
            txt = " ".join(w[4] for w in r["words"])
            if r["y"] < 66:
                continue
            if txt.startswith("Final Totals:") or "Final Totals:" in txt:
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
            if r["y"] > 715:
                continue
            body_rows.append(r)

        # Split body_rows into account blocks starting with an account number (x0 < 80, integer digits)
        # AND right-side 5 numeric columns (land, bldg, exempt, total, tax)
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

            # Assign header row money values by x0
            land = bldg = exempt = total = 0
            tax = 0.0
            owner_parts = []
            for w in first:
                x0, txt = w[0], w[4]
                if x0 < 80:
                    continue
                elif x0 < 205:
                    owner_parts.append(txt)
                elif 205 <= x0 < 292 and _INT_RE.match(txt):
                    land = _parse_int(txt)
                elif 292 <= x0 < 365 and _INT_RE.match(txt):
                    bldg = _parse_int(txt)
                elif 365 <= x0 < 440 and _INT_RE.match(txt):
                    exempt = _parse_int(txt)
                elif 440 <= x0 < 515 and _INT_RE.match(txt):
                    total = _parse_int(txt)
                elif x0 >= 515 and (_NUM_RE.match(txt) or _INT_RE.match(txt)):
                    tax = _parse_float(txt)

            # Collect left-column lines (x0 < 205) and acres/exemptions from middle/right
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
                        # Any exemption label on same line (x0 >= 340)
                        ex_txt = " ".join(t for x, t in r_ws if x >= 340).strip()
                        if ex_txt:
                            exemptions.append(ex_txt)
                    elif r_txt.startswith(("Soft:", "Mixed:", "Hard:")):
                        # Possible exemption continuing at x >= 360? Check non-numeric words
                        ex_txt = " ".join(t for x, t in r_ws if x >= 355 and not _INT_RE.match(t) and not _NUM_RE.match(t)).strip()
                        if ex_txt:
                            exemptions.append(ex_txt)
                    elif re.search(r"Homestead|Veteran|Blind|Renewable|Betr|Tree|Farmland|Open Space", r_txt, re.I):
                        exemptions.append(r_txt)

                if l_txt:
                    if _DEED_RE.search(l_txt) and map_lot_line_idx is not None:
                        deed_tokens.append(l_txt)
                    else:
                        if _MAP_LOT_RE.match(l_txt) and map_lot_raw is None:
                            map_lot_raw = l_txt
                            map_lot_line_idx = len(left_lines)
                        elif map_lot_line_idx is not None:
                            deed_tokens.append(l_txt)
                        left_lines.append(l_txt)

            # Separate owner, mailing address, situs address
            owner = left_lines[0] if left_lines else ""
            if not map_lot_raw and owner in (",", "") and land == 0 and bldg == 0 and total == 0:
                blank_accounts += 1
                continue

            pre_ml = left_lines[:map_lot_line_idx] if map_lot_line_idx is not None else left_lines
            # Find mailing city/state/zip line index (e.g. 'GUILFORD ME 04443')
            csz_idx = None
            for idx_l, ln in enumerate(pre_ml):
                if re.search(r"\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b", ln):
                    csz_idx = idx_l
            situs_addr = None
            mailing_addr = None
            if csz_idx is not None:
                # Lines after csz_idx and before map_lot_raw are situs_addr
                situs_lines = pre_ml[csz_idx + 1:]
                if situs_lines:
                    situs_addr = ", ".join(situs_lines)
                # Usually owner can wrap onto line 1 (e.g. 'INC.' or joint owner 'ABBOTT, SHAWNA'),
                # mailing starts at street/PO Box line. Keep concise join for mailing_addr.
                # Heuristic: mailing street line is 1..csz_idx; if line 1 looks like joint owner/LLC suffix keep in owner.
                name_end = 1
                for k in range(1, csz_idx):
                    ln = pre_ml[k]
                    if re.search(r"^(PO\s|P\.O\.|BOX|\d+\s|C/O|RR\s|HC\s)", ln, re.I):
                        break
                    if re.search(r"\b(RD|ROAD|ST|STREET|AVE|AVENUE|DR|DRIVE|LN|LANE|WAY|CT|PL|BLVD|HWY|PKWY|CIR|TER|RTE|ROUTE)\b\.?$", ln, re.I):
                        break
                    if "," in ln or re.search(r"\b(INC\.?|LLC|LTD|TRUST|TRUSTEE|TRUSTEES|CHURCH|ESTATE|HEIRS|J/T|\(JT\)|\(J/T\)|ET\s+AL|CO\.?)\b", ln, re.I) or (k == 1 and re.fullmatch(r"[A-Z .'-]+", ln) and not re.search(r"\d", ln)):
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
        "by_map": dict(sorted(by_map.items(), key=lambda kv: (int(kv[0]) if kv[0].isdigit() else 999, kv[0]))),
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


if __name__ == "__main__":
    parse()
