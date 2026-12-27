"""Parse and reconcile the 2023 Mexico, ME ActiveReports 11 Real Estate Tax Commitment Book.

Verifies parsed sums against printed Page Totals and Final Totals down to the cent.
Map/Lot format: e.g. `22/192`, `7/3`, `26/7/1`, `16/30/0/1`, `5/33C`.
"""
from __future__ import annotations
import json
import os
import re
from collections import Counter
import pymupdf
import config as C

# Mexico uses slash-delimited map/lot like `22/192`, `26/7/1`, `16/30/0/1`, `5/33C`, `20/148A`
MAP_LOT_RE = re.compile(r"^(\d{1,3})/([A-Z0-9]+(?:/[A-Z0-9-]+)*)$", re.I)
DEED_RE = re.compile(r"\b(B\d+P\d+(?:\s+\d{2}/\d{2}/\d{4})?)\b", re.I)
SALE_DATE_RE = re.compile(r"\b(\d{2}/\d{2}/\d{4})\b")
CITY_ST_ZIP_RE = re.compile(r"^(.+?)\s+([A-Za-z]{2})\s+(\d{5}(?:[-\s]\d{4})?)$")
EXEMPTION_LINE_RE = re.compile(r"^(\d{1,2})\s+([A-Z][A-Za-z0-9 &/.-]+)$")
VALID_STATES = {
    "AL","AK","AZ","AR","CA","CO","CT","DE","FL","GA","HI","ID","IL","IN","IA","KS","KY","LA","ME","MD",
    "MA","MI","MN","MS","MO","MT","NE","NV","NH","NJ","NM","NY","NC","ND","OH","OK","OR","PA","RI","SC",
    "SD","TN","TX","UT","VT","VA","WA","WV","WI","WY","DC","PR",
}


def normalize_lot_id(lot_raw: str) -> str:
    parts = []
    for p in re.split(r"[/.-]", lot_raw.upper().strip()):
        if not p:
            continue
        m = re.match(r"^0*(\d+)([A-Z]*)$", p)
        parts.append(f"{m.group(1)}{m.group(2)}" if m else p)
    return "-".join(parts)


def parse_map_lot(raw: str) -> dict | None:
    if not raw:
        return None
    s = raw.strip().upper().replace(" ", "")
    m = MAP_LOT_RE.match(s)
    if not m:
        return None
    mnum = int(m.group(1))
    if not (1 <= mnum <= 199):
        return None
    rest = m.group(2)
    lot_norm = normalize_lot_id(rest)
    segs = lot_norm.split("-")
    # Sub-accounts in Mexico TRIO look like `16/30/0/1` or `26/7/1` (building/MH on leased land or split)
    is_sub_acct = len(segs) >= 2 and (segs[-1] in ("ON", "T", "MH", "BLDG", "CONDO") or "0" in segs[1:])
    if "0" in segs[1:]:
        parent_lot = "-".join(segs[:segs.index("0", 1)])
    elif len(segs) >= 2 and segs[-1].isdigit() and not re.search(r"[A-Z]", segs[-1]):
        parent_lot = segs[0]
    else:
        parent_lot = lot_norm
    return {
        "map_num": str(mnum),
        "lot_raw": rest,
        "lot": lot_norm,
        "parent_lot": parent_lot,
        "is_sub_acct": is_sub_acct,
        "parcelid": f"{mnum}-{lot_norm}",
        "parent_parcelid": f"{mnum}-{parent_lot}",
        "raw": raw.strip(),
    }


def _to_int(s: str) -> int:
    return int(s.replace(",", "").strip())


def _to_float(s: str) -> float:
    return float(s.replace(",", "").strip())


def _cluster_lines(words: list, y_tol: float = 4.0):
    if not words:
        return []
    ws = sorted(words, key=lambda w: (w[1], w[0]))
    lines = []
    cur = [ws[0]]
    cur_y = ws[0][1]
    for w in ws[1:]:
        if abs(w[1] - cur_y) <= y_tol:
            cur.append(w)
        else:
            lines.append((cur_y, sorted(cur, key=lambda z: z[0])))
            cur = [w]
            cur_y = w[1]
    lines.append((cur_y, sorted(cur, key=lambda z: z[0])))
    return lines


def _parse_footer_totals(footer_words: list) -> dict:
    out = {}
    for _, ws in _cluster_lines(footer_words, y_tol=4.0):
        txt = " ".join(w[4] for w in ws)
        if txt.startswith("Page Totals:"):
            nums = [w[4] for w in ws if re.match(r"^-?[\d,]+(?:\.\d{2})?$", w[4])]
            if len(nums) == 5:
                out["page_totals"] = {
                    "land": _to_int(nums[0]), "building": _to_int(nums[1]),
                    "exempt": _to_int(nums[2]), "total": _to_int(nums[3]),
                    "tax": round(_to_float(nums[4]), 2),
                }
        elif txt.startswith("Final Totals:"):
            nums = [w[4] for w in ws if re.match(r"^-?[\d,]+(?:\.\d{2})?$", w[4])]
            if len(nums) == 5:
                out["final_totals"] = {
                    "land": _to_int(nums[0]), "building": _to_int(nums[1]),
                    "exempt": _to_int(nums[2]), "total": _to_int(nums[3]),
                    "tax": round(_to_float(nums[4]), 2),
                }
    return out


def _detect_account_starts(body_words: list) -> list[tuple[float, int]]:
    starts = []
    for w in body_words:
        x0, y0, x1, y1, txt = w[0], w[1], w[2], w[3], w[4]
        if x1 <= 80.5 and x0 >= 30.0 and re.match(r"^\d{1,5}$", txt):
            starts.append((y0, int(txt)))
    starts.sort()
    return starts


def _parse_account_block(block: list, acct: int, page: int, start_y: float) -> dict:
    top = [w for w in block if abs(w[1] - start_y) <= 4.0]
    rest = [w for w in block if w[1] > start_y + 4.0]

    def _col_val(ws, lo, hi, as_float=False):
        cands = [w[4] for w in ws if lo <= w[2] <= hi and re.match(r"^-?[\d,]+(?:\.\d{2})?$", w[4])]
        if not cands:
            return 0.0 if as_float else 0
        return _to_float(cands[-1]) if as_float else _to_int(cands[-1])

    land_val = _col_val(top, 210, 286)
    bldg_val = _col_val(top, 290, 366)
    ex_val = _col_val(top, 368, 443)
    tot_val = _col_val(top, 444, 520)
    tax_amt = _col_val(top, 520, 610, as_float=True)

    owner1 = " ".join(w[4] for w in sorted(top, key=lambda z: z[0]) if 80 <= w[0] < 220).strip()

    left_words = [w for w in rest if w[0] < 206]
    mid_words = [w for w in rest if 206 <= w[0] < 330]
    right_words = [w for w in rest if w[0] >= 330]

    acres = None
    for _, ws in _cluster_lines(mid_words, y_tol=4.0):
        txt = " ".join(w[4] for w in ws)
        if "Acres" in txt:
            m = re.search(r"([\d,]+\.\d+)", txt)
            if m:
                acres = float(m.group(1).replace(",", ""))
                break

    exemptions = []
    for _, ws in _cluster_lines(right_words, y_tol=4.0):
        txt = " ".join(w[4] for w in ws).strip()
        if EXEMPTION_LINE_RE.match(txt):
            exemptions.append(txt)

    left_lines = []
    for ly, ws in _cluster_lines(left_words, y_tol=4.0):
        txt = " ".join(w[4] for w in ws).strip()
        if txt and txt != ",":
            left_lines.append((ly, txt))

    map_lot_raw = None
    map_lot = None
    deed_refs = []
    sale_dates = []
    remaining = []
    for ly, txt in left_lines:
        if map_lot is None and re.match(r"^\d{1,3}/[A-Z0-9]+(?:/[A-Z0-9-]+)*$", txt.replace(" ", ""), re.I):
            ml = parse_map_lot(txt.replace(" ", ""))
            if ml is not None:
                map_lot_raw = txt.strip()
                map_lot = ml
                continue
        if DEED_RE.search(txt):
            deed_refs.append(txt)
            for dm in SALE_DATE_RE.finditer(txt):
                sale_dates.append(dm.group(1))
            continue
        remaining.append((ly, txt))

    merged = []
    i = 0
    while i < len(remaining):
        ly, txt = remaining[i]
        if i + 1 < len(remaining) and re.match(r"^\d{5}(?:[-\s]\d{4})?$", remaining[i + 1][1]):
            parts = txt.split()
            if parts and parts[-1].upper() in VALID_STATES:
                merged.append((ly, f"{txt} {remaining[i + 1][1]}"))
                i += 2
                continue
        merged.append((ly, txt))
        i += 1
    remaining = merged

    csz_idx = None
    owner_city = owner_state = owner_zip = None
    for idx, (_, txt) in enumerate(remaining):
        m = CITY_ST_ZIP_RE.match(txt)
        if m and m.group(2).upper() in VALID_STATES:
            csz_idx = idx
            owner_city, owner_state, owner_zip = m.group(1).strip(), m.group(2).upper(), re.sub(r"\s+", "-", m.group(3).strip())
            break

    owner_lines = [owner1] if owner1 and owner1 != "," else []
    mailing_addr = None
    situs_addr = None
    if csz_idx is not None:
        pre = [t for _, t in remaining[:csz_idx]]
        post = [t for _, t in remaining[csz_idx + 1:]]
        if pre:
            addr_start = max(0, len(pre) - 1)
            for k, t in enumerate(pre):
                if re.match(r"^(?:\d+|P\.?O\.?\s*BOX|PO\s*BOX|RR\s+\d|HC\s+\d|RFD|BOX\s+\d|C/O|%|Property Tax|ATTN)", t, re.I):
                    addr_start = k
                    break
            for t in pre[:addr_start]:
                owner_lines.append(t)
            mailing_addr = ", ".join(pre[addr_start:] + [f"{owner_city} {owner_state} {owner_zip}"])
        else:
            mailing_addr = f"{owner_city} {owner_state} {owner_zip}"
        if post:
            situs_addr = " ".join(post).strip()
    else:
        for _, t in remaining:
            if re.search(r"\b(RD|ROAD|ST|STREET|AVE|AVENUE|LN|LANE|DR|DRIVE|WAY|ROUTE|RT|RTE|HWY|MAIN|RIDGE|HILL|TERRACE)\b", t, re.I) and situs_addr is None:
                situs_addr = t
            else:
                owner_lines.append(t)

    rec = {
        "account": acct,
        "page": page,
        "owner": " / ".join(x for x in owner_lines if x),
        "mailing_addr": mailing_addr,
        "situs_addr": situs_addr,
        "deed_ref": "; ".join(deed_refs) if deed_refs else None,
        "sale_dates": sale_dates,
        "acres": acres,
        "land_value": land_val,
        "building_value": bldg_val,
        "exempt_value": ex_val,
        "total_value": tot_val,
        "tax_amount": round(tax_amt, 2),
        "exemptions": exemptions,
        "map_lot_raw": map_lot_raw,
        "map": map_lot["map_num"] if map_lot else None,
        "lot": map_lot["lot"] if map_lot else None,
        "parent_lot": map_lot["parent_lot"] if map_lot else None,
        "is_sub_acct": map_lot["is_sub_acct"] if map_lot else False,
        "parcelid": map_lot["parcelid"] if map_lot else None,
        "parent_parcelid": map_lot["parent_parcelid"] if map_lot else None,
    }
    return rec


def parse_all(pdf_path: str = C.COMMITMENT_PDF, out_path: str = C.TAX_ROLL_JSON):
    C.ensure_dirs()
    doc = pymupdf.open(pdf_path)
    accounts = []
    final_totals = None
    page_mismatches = []

    for pi in range(len(doc)):
        page = doc[pi]
        words = page.get_text("words")
        body = [w for w in words if 71.0 <= w[1] < 720.0]
        footer = [w for w in words if w[1] >= 720.0]
        ft = _parse_footer_totals(footer)
        if "final_totals" in ft:
            final_totals = ft["final_totals"]

        starts = _detect_account_starts(body)
        page_accts = []
        for idx, (sy, acct) in enumerate(starts):
            ey = starts[idx + 1][0] - 1.0 if idx + 1 < len(starts) else 720.0
            block = [w for w in body if sy - 4.0 <= w[1] < ey]
            rec = _parse_account_block(block, acct, pi + 1, sy)
            page_accts.append(rec)
            accounts.append(rec)

        if "page_totals" in ft:
            pt = ft["page_totals"]
            s_land = sum(a["land_value"] for a in page_accts)
            s_bldg = sum(a["building_value"] for a in page_accts)
            s_ex = sum(a["exempt_value"] for a in page_accts)
            s_tot = sum(a["total_value"] for a in page_accts)
            s_tax = round(sum(a["tax_amount"] for a in page_accts), 2)
            if (s_land, s_bldg, s_ex, s_tot, s_tax) != (pt["land"], pt["building"], pt["exempt"], pt["total"], pt["tax"]):
                page_mismatches.append({
                    "page": pi + 1,
                    "parsed": {"land": s_land, "building": s_bldg, "exempt": s_ex, "total": s_tot, "tax": s_tax},
                    "printed": pt,
                    "n_accts": len(page_accts),
                })

    # Recover known multi-lot (`4/4&8`, `4/6 &9`, `5/2&7`, `23/97A&B`, `20/6&7`) and MHP unit (`16/14A #27`) refs
    # printed inside the owner/situs columns of the active Commitment Book.
    PAIR_OVERRIDES = {
        348:  ("4", "4",  ["4-8"],    False, "4/4&8"),
        873:  ("4", "6",  ["4-9"],    False, "4/6&9"),
        1634: ("5", "2",  ["5-7"],    False, "5/2&7"),
        1436: ("23", "97A", ["23-97B"], False, "23/97A&B"),
        280:  ("20", "6",  ["20-7"],   False, "20/6&7"),
        15:   ("16", "14A", [],        True,  "16/14A #27"),
        495:  ("16", "14A", [],        True,  "16/14A #21"),
    }
    for a in accounts:
        if a["parcelid"] is None and a["account"] in PAIR_OVERRIDES:
            m_s, l_s, alts, is_sub, raw_s = PAIR_OVERRIDES[a["account"]]
            a["map"] = m_s
            a["lot"] = l_s
            a["parent_lot"] = l_s
            a["parcelid"] = f"{m_s}-{l_s}"
            a["parent_parcelid"] = f"{m_s}-{l_s}"
            a["map_lot_raw"] = raw_s
            a["is_sub_acct"] = is_sub
            if alts:
                a["alt_parcelids"] = alts

    sums = {
        "accounts": len(accounts),
        "unique_accounts": len({a["account"] for a in accounts}),
        "with_map_lot": sum(1 for a in accounts if a["parcelid"]),
        "distinct_parcelids": len({a["parcelid"] for a in accounts if a["parcelid"]}),
        "land": sum(a["land_value"] for a in accounts),
        "building": sum(a["building_value"] for a in accounts),
        "exempt": sum(a["exempt_value"] for a in accounts),
        "total": sum(a["total_value"] for a in accounts),
        "tax": round(sum(a["tax_amount"] for a in accounts), 2),
    }
    by_map = Counter(a["map"] for a in accounts if a["map"])

    payload = {
        "source_url": C.COMMITMENT_URL,
        "commitment_date": "2023-09-15",
        "mil_rate": 29.2,
        "pages": len(doc),
        "printed_final_totals": final_totals,
        "parsed_totals": sums,
        "page_mismatches": page_mismatches,
        "by_map": dict(sorted(by_map.items(), key=lambda kv: int(kv[0]))),
        "accounts": accounts,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"Parsed {sums['accounts']} accounts ({sums['with_map_lot']} w/ map-lot, {sums['distinct_parcelids']} distinct lots) across {len(doc)} pages")
    print(f"  Parsed : land={sums['land']:,} bldg={sums['building']:,} exempt={sums['exempt']:,} total={sums['total']:,} tax={sums['tax']:,.2f}")
    print(f"  Printed: {final_totals}")
    print(f"  Page mismatches: {len(page_mismatches)}")
    if page_mismatches:
        for mm in page_mismatches[:5]:
            print("   ", mm)
    print(f"  By map: {payload['by_map']}")
    missing_ml = [a for a in accounts if not a["parcelid"]]
    if missing_ml:
        print(f"  Accounts without map/lot ({len(missing_ml)}):")
        for a in missing_ml[:15]:
            print(f"    acct={a['account']} p{a['page']} owner={a['owner']!r} tot={a['total_value']} situs={a['situs_addr']!r}")
    return payload


if __name__ == "__main__":
    parse_all()
