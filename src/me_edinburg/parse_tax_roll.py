"""Parse Town of Edinburg 2026 ValuationBook.PDF ('Maine Tax Book' layout) into JSON.

Reconciles extracted Land / Building / Total / Exempt / Net / Personal / Tax sums
directly against page 24 Grand Totals.
"""
from __future__ import annotations
import json
import re
import pymupdf
import config as C

_MONEY_RE = re.compile(r"^-?\$?[\d,]+(?:\.\d{2})?$")
_MAP_LOT_RE = re.compile(r"^(\d{1,2})-([0-9A-Za-z]+)(?:-([0-9A-Za-z]+))?(?:-([0-9A-Za-z]+))?$")


def _parse_money_int(s: str | None) -> int:
    if not s:
        return 0
    t = s.replace("$", "").replace(",", "").strip()
    return int(round(float(t))) if t else 0


def _parse_money_float(s: str | None) -> float:
    if not s:
        return 0.0
    t = s.replace("$", "").replace(",", "").strip()
    return float(t) if t else 0.0


def canonical_map_lot(map_num: str, lot_str: str) -> str:
    """Normalize (map='04', lot='11-05') -> '4-11-5'."""
    m = str(int(map_num))
    parts = [p.strip().upper() for p in str(lot_str).split("-") if p.strip()]
    norm = []
    for p in parts:
        mm = re.fullmatch(r"0*(\d+)([A-Z]*)", p)
        norm.append(f"{int(mm.group(1))}{mm.group(2)}" if mm else p)
    while len(norm) > 1 and norm[-1] == "0":
        norm.pop()
    return f"{m}-{'-'.join(norm)}"


def loose_lot_key(ck: str | None) -> str | None:
    if not ck:
        return None
    return re.sub(r"[^0-9A-Z]", "", ck.upper())


def _parse_map_lot(raw: str | None):
    """Parse '04-11-05-00' -> ('4', '11-5', '11-5', '11', False)."""
    if not raw:
        return None, None, None, None, False
    s = raw.strip().upper()
    m = _MAP_LOT_RE.fullmatch(s)
    if not m:
        return None, None, None, None, False
    m_num = str(int(m.group(1)))
    p1, p2, p3 = m.group(2), m.group(3), m.group(4)
    segs = [p1, p2, p3]
    is_sub = False
    if p3 and re.fullmatch(r"9\d|09\d|9\d\d", p3):
        is_sub = True
    elif p2 and p3 in (None, "00", "0", "000") and re.fullmatch(r"9\d|09\d", p2):
        is_sub = True
    cleaned = [seg.strip().upper() if seg is not None else "00" for seg in segs]
    while len(cleaned) > 1 and re.fullmatch(r"0+", cleaned[-1]):
        cleaned.pop()
    norm_parts = []
    for seg in cleaned:
        mm = re.fullmatch(r"0*(\d+)([A-Z]*)", seg)
        norm_parts.append(f"{int(mm.group(1))}{mm.group(2)}" if mm else seg)
    lot_full = "-".join(norm_parts)
    lot_parent = lot_full
    if is_sub and len(norm_parts) >= 2:
        parent_parts = norm_parts[:-1]
        while len(parent_parts) > 1 and parent_parts[-1] == "0":
            parent_parts.pop()
        lot_parent = "-".join(parent_parts)
    return m_num, lot_full, lot_parent, norm_parts[0], is_sub


def _join_line(words):
    return " ".join(w[4] for w in sorted(words, key=lambda t: t[0])).strip()


def _parse_record(rec_words, account_seq: int, page_num: int):
    y_min = min(w[1] for w in rec_words)
    rows_map: list[list] = []
    for w in sorted(rec_words, key=lambda t: (t[1], t[0])):
        if not rows_map or abs(w[1] - rows_map[-1][0][1]) > 4.5:
            rows_map.append([w])
        else:
            rows_map[-1].append(w)

    row0 = sorted(rows_map[0], key=lambda t: t[0])
    left0 = [w[4] for w in row0 if w[0] < 115]
    map_lot_raw = " ".join(left0).strip() or None
    mid0 = [w[4] for w in row0 if 115 <= w[0] < 200]
    deed_txt = " ".join(mid0).strip()
    m_deed = re.search(r"B\s*(\S+)\s+P\s*(\S+)", deed_txt)
    deed_ref = f"B {m_deed.group(1)} P {m_deed.group(2)}" if (m_deed and m_deed.group(1) != "P") else None
    if deed_ref and ("B P" in deed_ref or not re.search(r"\d", deed_ref)):
        deed_ref = None

    owner_lines = []
    land_val = bldg_val = total_val = exempt_val = net_val = pers_val = 0
    real_tax = pers_tax = total_tax = 0.0
    acres = None
    situs_parts = []
    exemptions_note = []

    for r in rows_map[1:]:
        r = sorted(r, key=lambda t: t[0])
        dy = r[0][1] - y_min
        left_ws = [
            w for w in r
            if w[0] < 196 and not (w[0] >= 145 and dy >= 48 and re.fullmatch(r"\d+(?:,\d+)*(?:\.\d+)?", w[4]))
        ]
        if left_ws and dy <= 70:
            txt_l = _join_line(left_ws)
            if txt_l.startswith("(") and ("Tree Growth" in txt_l or "Exempt" in txt_l or "Veteran" in txt_l or "Farmland" in txt_l or "Open Space" in txt_l):
                exemptions_note.append(txt_l.strip("()"))
            elif not (len(left_ws) == 1 and re.fullmatch(r"\d+(?:,\d+)*(?:\.\d+)?", left_ws[0][4]) and left_ws[0][0] > 145):
                if dy <= 58:
                    owner_lines.append(txt_l)
        for w in r:
            if 150 <= w[0] < 200 and 54 <= dy <= 66:
                if re.fullmatch(r"\d{1,5}(?:,\d{3})*(?:\.\d+)?", w[4]):
                    try:
                        acres = float(w[4].replace(",", ""))
                    except ValueError:
                        pass

        re_ws = [w for w in r if 200 <= w[0] < 298]
        if re_ws:
            lbl = re_ws[0][4]
            val_ws = [w[4] for w in re_ws if _MONEY_RE.fullmatch(w[4])]
            if val_ws:
                v = _parse_money_int(val_ws[-1])
                if lbl == "Land":
                    land_val = v
                elif lbl == "Buildings":
                    bldg_val = v
                elif lbl == "Total":
                    total_val = v
                elif lbl == "Exempt":
                    exempt_val = v
                elif lbl == "Net":
                    net_val = v

        pp_ws = [w for w in r if 299 <= w[0] < 382]
        if pp_ws and pp_ws[0][4] == "Total":
            val_ws = [w[4] for w in pp_ws if _MONEY_RE.fullmatch(w[4])]
            if val_ws:
                pers_val = _parse_money_int(val_ws[-1])

        if dy >= 52:
            sw = [w for w in r if w[0] >= 382 and w[4] not in ("(PHYSICAL", "LOCATION)", "Bete", "Solor", "$0", "$0.00")]
            # Stop before Bete/Solor line
            line_all = _join_line([w for w in r if w[0] >= 382])
            if "Bete" not in line_all and "Solor" not in line_all and sw:
                txt = _join_line(sw)
                if txt and not _MONEY_RE.fullmatch(txt):
                    situs_parts.append(txt)

        if dy < 50:
            tx_ws = [w for w in r if w[0] >= 480]
            if tx_ws:
                lbl = tx_ws[0][4]
                val_ws = [w[4] for w in tx_ws if _MONEY_RE.fullmatch(w[4])]
                if val_ws:
                    fv = _parse_money_float(val_ws[-1])
                    if lbl == "Real":
                        real_tax = fv
                    elif lbl == "Personal":
                        pers_tax = fv
                    elif lbl == "Total":
                        total_tax = fv

    owner = None
    mailing = None
    if owner_lines:
        mail_idx = None
        for i, ln in enumerate(owner_lines):
            if i == 0:
                continue
            if (
                re.search(r"\b(ME|NH|VT|MA|CT|RI|NY|NJ|PA|FL|CA|TX|NC|SC|GA|VA|MD|OH|MI|IL|WI|MN|CO|AZ|WA|OR|UK|ON|NB|NS|QC|PO\s*BOX|P\.O\.\s*BOX)\b", ln)
                or re.match(r"^\d+\s+[A-Z]", ln)
            ):
                mail_idx = i
                break
        if mail_idx is None:
            owner = " / ".join(owner_lines)
        else:
            owner = " / ".join(owner_lines[:mail_idx])
            mailing = ", ".join(owner_lines[mail_idx:])

    m_num, lot_full, lot_parent, lot_base, is_sub = _parse_map_lot(map_lot_raw)
    ck = f"{m_num}-{lot_full}" if (m_num and lot_full) else None
    ck_parent = f"{m_num}-{lot_parent}" if (m_num and lot_parent) else None
    situs = " ".join(situs_parts).strip() or None

    is_utility = bool(
        (m_num is None and (pers_val > 0 or (owner and re.search(r"POWER|ELECTRIC|VERSANT|BANGOR HYDRO|CMP|UTILITY", owner, re.I))))
        or (owner and re.search(r"\b(VERSANT|CENTRAL MAINE POWER|BANGOR HYDRO|SPECTRUM|TIME WARNER|CONSOLIDATED COMM|FAIRPOINT|EMERA)\b", owner, re.I) and (acres is None or acres == 0))
    )

    if exempt_val == 25000 and "Homestead" not in exemptions_note:
        exemptions_note.append("Homestead")
    elif exempt_val == 6000 and "Veteran" not in exemptions_note:
        exemptions_note.append("Veteran")
    elif exempt_val == 31000:
        exemptions_note.extend([x for x in ("Homestead", "Veteran") if x not in exemptions_note])
    elif exempt_val > 0 and net_val == 0 and "Tax-exempt" not in exemptions_note:
        exemptions_note.append("Tax-exempt")

    return {
        "account": account_seq,
        "page": page_num,
        "map_lot_raw": map_lot_raw,
        "map": m_num,
        "lot_full": lot_full,
        "lot": lot_parent,
        "lot_base": lot_base,
        "canonical_key": ck,
        "parent_key": ck_parent,
        "loose_key": loose_lot_key(ck),
        "is_sub_on": is_sub,
        "is_utility": is_utility,
        "owner": owner,
        "mailing_addr": mailing,
        "situs_addr": situs,
        "deed_ref": deed_ref,
        "acres": acres,
        "land_value": land_val,
        "building_value": bldg_val,
        "total_value": total_val,
        "exempt_value": exempt_val,
        "net_value": net_val,
        "personal_value": pers_val,
        "real_tax": round(real_tax, 2),
        "personal_tax": round(pers_tax, 2),
        "tax_amount": round(total_tax, 2),
        "exemptions": exemptions_note,
    }


def parse():
    C.ensure_dirs()
    doc = pymupdf.open(C.COMMITMENT_PDF)
    accounts = []
    seq = 0
    for pi in range(len(doc)):
        pg = doc[pi]
        txt = pg.get_text("text")
        if "Valuation Summary" in txt or "Grand Totals" in txt or "Base Acres and Footage" in txt:
            continue
        words = pg.get_text("words")
        anchors = sorted(w[1] for w in words if w[4] == "Value" and 205 <= w[0] <= 222 and w[1] > 42)
        uniq = []
        for y in anchors:
            if not uniq or abs(y - uniq[-1]) > 15:
                uniq.append(y)
        for ai, ay in enumerate(uniq):
            y_lo = ay - 6.0
            y_hi = uniq[ai + 1] - 6.0 if ai + 1 < len(uniq) else pg.rect.height - 20.0
            rec_ws = [w for w in words if y_lo <= w[1] < y_hi]
            seq += 1
            accounts.append(_parse_record(rec_ws, seq, pi + 1))

    expected = {
        "land_value": 8573186,
        "building_value": 11024160,
        "total_value": 19597346,
        "exempt_value": 1426900,
        "net_value": 18170446,
        "personal_value": 0,
        "total_tax": 261654.36,
    }
    totals = {
        "land_value": sum(a["land_value"] for a in accounts),
        "building_value": sum(a["building_value"] for a in accounts),
        "total_value": sum(a["total_value"] for a in accounts),
        "exempt_value": sum(a["exempt_value"] for a in accounts),
        "net_value": sum(a["net_value"] for a in accounts),
        "personal_value": sum(a["personal_value"] for a in accounts),
        "real_tax": round(sum(a["real_tax"] for a in accounts), 2),
        "personal_tax": round(sum(a["personal_tax"] for a in accounts), 2),
        "total_tax": round(sum(a["tax_amount"] for a in accounts), 2),
    }
    by_map = {}
    for a in accounts:
        k = a["map"] or "NONE"
        by_map[k] = by_map.get(k, 0) + 1

    out = {
        "town": C.TOWN_NAME,
        "tax_year": C.TAX_YEAR,
        "book_date": C.BOOK_DATE,
        "source_url": C.COMMITMENT_URL,
        "n_accounts": len(accounts),
        "totals": totals,
        "expected_totals": expected,
        "by_map_counts": dict(sorted(by_map.items(), key=lambda kv: (999 if kv[0] == "NONE" else int(kv[0])))),
        "sum_acres": round(sum(a["acres"] or 0.0 for a in accounts), 2),
        "accounts": accounts,
    }
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Parsed {len(accounts)} accounts (sum_acres={out['sum_acres']}) -> {C.TAX_ROLL_JSON}")
    print(f"  By map: {out['by_map_counts']}")
    for k, exp in expected.items():
        got = totals[k]
        diff = round(got - exp, 2)
        print(f"  {k:16s}: got={got:>12}  exp={exp:>12}  [{'OK' if abs(diff) < 0.02 else f'DIFF={diff:+}'}]")
    return out


if __name__ == "__main__":
    parse()
