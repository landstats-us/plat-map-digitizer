"""Parse and reconcile the 2026 Lowell, ME ActiveReports 11 / TRIO Real Estate Tax Commitment Book.

Verifies parsed sums against printed Page Totals and Final Totals down to the cent.
Map/Lot format: e.g. `010-001`, `011-020-01`, `007-001-010A`, `004-020A`.
"""
from __future__ import annotations
import json
import os
import re
from collections import Counter
import pymupdf
import config as C

MAP_LOT_RE = re.compile(r"^(\d{3})\s*[-\s]\s*([A-Z0-9]+(?:[-/.][A-Z0-9]+)*)(?:\((?:LOT\s*)?([A-Z0-9]+)\))?(?:\s*ON)?$", re.I)
DEED_RE = re.compile(r"\b(B\d+P\d+(?:\s+\d{2}/\d{2}/\d{4})?)\b", re.I)
SALE_DATE_RE = re.compile(r"\b(\d{2}/\d{2}/\d{4})\b")
CITY_ST_ZIP_RE = re.compile(r"^(.+?)\s+([A-Za-z]{2})\s+(\d{5}(?:[-\s]\d{4})?)$")
EXEMPTION_LINE_RE = re.compile(r"^(\d{1,2})\s+([A-Z][A-Z0-9 &/.-]+)$")
VALID_STATES = {
    "AL","AK","AZ","AR","CA","CO","CT","DE","FL","GA","HI","ID","IL","IN","IA","KS","KY","LA","ME","MD",
    "MA","MI","MN","MS","MO","MT","NE","NV","NH","NJ","NM","NY","NC","ND","OH","OK","OR","PA","RI","SC",
    "SD","TN","TX","UT","VT","VA","WA","WV","WI","WY","DC","PR",
}


def normalize_lot_id(lot_raw: str) -> str:
    parts = []
    for p in re.split(r"[-.]", lot_raw.upper().strip()):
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
    if not (1 <= mnum <= 99):
        return None
    rest = m.group(2)
    mhp_lot = m.group(3)
    mcode = f"{mnum:03d}"
    sheet = f"{mnum:02d}"
    lot_norm = normalize_lot_id(rest)
    segs = lot_norm.split("-")
    is_on = ("ON" in segs[1:]) or (mhp_lot is not None)
    is_sub_acct = (
        is_on
        or segs[-1] in ("99", "98", "ON", "T", "MH", "BLDG", "CONDO")
        or (len(segs) >= 2 and segs[-1].startswith("ON"))
    )
    if mhp_lot is not None:
        parent_lot = lot_norm
        lot_norm = f"{lot_norm}-LOT{mhp_lot.upper()}"
    elif "ON" in segs[1:]:
        parent_lot = "-".join(segs[:segs.index("ON", 1)])
    else:
        parent_segs = list(segs)
        while len(parent_segs) >= 2 and parent_segs[-1] in ("00", "0", "99", "98", "ON", "T", "MH", "BLDG"):
            parent_segs.pop()
        parent_lot = "-".join(parent_segs)
    return {
        "map_num": str(mnum),
        "map_code": mcode,
        "sheet": sheet,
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
    also_lots = []
    deed_refs = []
    sale_dates = []
    remaining = []
    for ly, txt in left_lines:
        if map_lot is None:
            t_ns = txt.strip()
            # Standard dashed or space-separated (e.g. "013 003", "011 021C", "011 018-3 ON")
            m_std = re.match(r"^(\d{3})\s*[-\s]\s*([A-Z0-9]+(?:[-/.][A-Z0-9]+)*(?:\((?:LOT)?[A-Z0-9]+\))?(?:\s+ON)?)$", t_ns, re.I)
            # Multi-lot shorthand (e.g. "010-011&011B", "006-002 & 028", "004-,25,26,27,")
            m_multi = re.match(r"^(\d{3})\s*[-,]\s*[,&\s]*([A-Z0-9]+(?:[-/.][A-Z0-9]+)*(?:\s*[,&]\s*[A-Z0-9]+(?:[-/.][A-Z0-9]+)*)+)[,\s]*$", t_ns, re.I)
            if m_std:
                mnum_s, rest_s = m_std.group(1), re.sub(r"\s+ON$", "", m_std.group(2), flags=re.I)
                cand = f"{mnum_s}-{rest_s.replace(' ', '')}"
                ml = parse_map_lot(cand)
                if ml is not None:
                    if re.search(r"\bON$", t_ns, re.I):
                        ml["is_sub_acct"] = True
                    map_lot_raw = t_ns
                    map_lot = ml
                    continue
            elif m_multi:
                mnum_s = m_multi.group(1)
                parts = [p.strip() for p in re.split(r"[,&]+", m_multi.group(2)) if p.strip()]
                if parts:
                    ml = parse_map_lot(f"{mnum_s}-{parts[0]}")
                    if ml is not None:
                        map_lot_raw = t_ns
                        map_lot = ml
                        also_lots = [f"{int(mnum_s)}-{normalize_lot_id(p)}" for p in parts[1:]]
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
                if re.match(r"^(?:\d+|P\.?O\.?\s*BOX|PO\s*BOX|RR\s+\d|HC\s+\d|RFD|BOX\s+\d|C/O|Property Tax|ATTN)", t, re.I):
                    addr_start = k
                    break
            for t in pre[:addr_start]:
                owner_lines.append(t)
            mailing_addr = ", ".join(pre[addr_start:])
        if post:
            # Handle Lowell's reversed mailing street after city/state/zip (e.g. 25 KENMORE ST. then 31 SCOUT LANE)
            if len(post) >= 2 and not mailing_addr:
                mailing_addr = post[0]
                situs_addr = " ".join(post[1:]).strip()
            else:
                situs_addr = " ".join(post).strip()
    else:
        for _, t in remaining:
            if re.search(r"\b(RD|ROAD|ST|STREET|AVE|AVENUE|LN|LANE|DR|DRIVE|WAY|ROUTE|RT|HWY|MAIN|RIDGE|HILL|VALLEY|POND)\b", t, re.I) and situs_addr is None:
                situs_addr = t
            else:
                owner_lines.append(t)

    sale_date_iso = None
    if sale_dates:
        mm, dd, yyyy = sale_dates[0].split("/")
        sale_date_iso = f"{yyyy}-{mm}-{dd}"

    return {
        "account": acct,
        "page": page,
        "map_lot_raw": map_lot_raw,
        "map_lot": map_lot,
        "also_lots": also_lots,
        "parcelid": map_lot["parcelid"] if map_lot else None,
        "owner": " & ".join(owner_lines) if owner_lines else None,
        "mailing_addr": mailing_addr,
        "owner_city": owner_city,
        "owner_state": owner_state,
        "owner_zip": owner_zip,
        "situs_addr": situs_addr,
        "land_value": land_val,
        "building_value": bldg_val,
        "exempt_value": ex_val,
        "total_value": tot_val,
        "tax_amount": round(tax_amt, 2),
        "taxacres": acres,
        "exemptions": exemptions,
        "deed_ref": "; ".join(deed_refs) if deed_refs else None,
        "sale_date": sale_date_iso,
    }


def parse_commitment_book(pdf_path: str, source_url: str, tax_year: int = 2026) -> dict:
    doc = pymupdf.open(pdf_path)
    records = []
    page_mismatches = []
    final_totals = None
    mil_rate = None
    header_y_cutoff = 62.0

    for w in doc[0].get_text("words"):
        if w[4] == "Account" and w[1] < 80:
            header_y_cutoff = w[1] + 8.0
        if re.match(r"^\d{2}\.\d{3}$", w[4]) and w[1] < 60:
            mil_rate = float(w[4])

    for pno in range(len(doc)):
        pg = doc[pno]
        words = pg.get_text("words")
        footer_y = pg.rect.height - 20.0
        for w in words:
            if w[4] in ("Page", "Subtotals:", "Final", "Totals:") and w[1] > 650:
                footer_y = min(footer_y, w[1] - 12.0)
            if w[4] == "Land" and w[1] > 650:
                footer_y = min(footer_y, w[1] - 4.0)

        body = [w for w in words if header_y_cutoff <= w[1] < footer_y]
        footer = [w for w in words if w[1] >= footer_y]
        ft = _parse_footer_totals(footer)
        if "final_totals" in ft:
            final_totals = ft["final_totals"]

        starts = _detect_account_starts(body)
        page_recs = []
        for idx, (sy, acct) in enumerate(starts):
            ey = starts[idx + 1][0] - 2.0 if idx + 1 < len(starts) else footer_y
            block = [w for w in body if sy - 3.0 <= w[1] < ey]
            rec = _parse_account_block(block, acct, pno + 1, sy)
            page_recs.append(rec)
            records.append(rec)

        if "page_totals" in ft:
            pt = ft["page_totals"]
            s_land = sum(r["land_value"] for r in page_recs)
            s_bldg = sum(r["building_value"] for r in page_recs)
            s_ex = sum(r["exempt_value"] for r in page_recs)
            s_tot = sum(r["total_value"] for r in page_recs)
            s_tax = round(sum(r["tax_amount"] for r in page_recs), 2)
            if (s_land, s_bldg, s_ex, s_tot) != (pt["land"], pt["building"], pt["exempt"], pt["total"]) or abs(s_tax - pt["tax"]) > 0.02:
                page_mismatches.append({
                    "page": pno + 1, "expected": pt,
                    "got": {"land": s_land, "building": s_bldg, "exempt": s_ex, "total": s_tot, "tax": s_tax},
                })

    ct = {
        "land": sum(r["land_value"] for r in records),
        "building": sum(r["building_value"] for r in records),
        "exempt": sum(r["exempt_value"] for r in records),
        "total": sum(r["total_value"] for r in records),
        "tax": round(sum(r["tax_amount"] for r in records), 2),
    }
    with_ml = sum(1 for r in records if r["map_lot"])
    return {
        "pdf": os.path.basename(pdf_path),
        "source_url": source_url,
        "tax_year": tax_year,
        "mil_rate": mil_rate,
        "pages": len(doc),
        "record_count": len(records),
        "unique_accounts": len({r["account"] for r in records}),
        "with_map_lot": with_ml,
        "without_map_lot": len(records) - with_ml,
        "final_totals": final_totals,
        "computed_totals": ct,
        "reconciled": (
            final_totals is not None
            and (ct["land"], ct["building"], ct["exempt"], ct["total"]) == (
                final_totals["land"], final_totals["building"], final_totals["exempt"], final_totals["total"]
            )
            and abs(ct["tax"] - final_totals["tax"]) <= 0.05
        ),
        "page_total_mismatches": page_mismatches,
        "records": records,
    }


def main():
    C.ensure_dirs()
    res = parse_commitment_book(C.COMMITMENT_PDF, C.COMMITMENT_URL, C.TAX_YEAR)
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(res, f, indent=2)
    print(
        f"{res['pdf']}: recs={res['record_count']} (uniq={res['unique_accounts']}) "
        f"with_ml={res['with_map_lot']} no_ml={res['without_map_lot']} "
        f"mil={res['mil_rate']} reconciled={res['reconciled']} page_mismatches={len(res['page_total_mismatches'])}"
    )
    print(f"  computed={res['computed_totals']}")
    print(f"  final   ={res['final_totals']}")
    if res["page_total_mismatches"]:
        print("  first 5 mismatches:", res["page_total_mismatches"][:5])
    by_map = Counter(r["map_lot"]["map_code"] for r in res["records"] if r["map_lot"])
    print("  by map:", dict(sorted(by_map.items())))
    extra_maps = {k: v for k, v in by_map.items() if k[1:] not in C.SHEETS}
    if extra_maps:
        print("  non-sheet maps:", extra_maps)
        for r in res["records"]:
            if r["map_lot"] and r["map_lot"]["map_code"][1:] not in C.SHEETS:
                print(f"    acct={r['account']} ml={r['map_lot_raw']} owner={r['owner']!r} ac={r['taxacres']} val={r['total_value']}")
    no_ml = [(r["account"], r["owner"], r["total_value"], r["page"]) for r in res["records"] if not r["map_lot"]]
    if no_ml:
        print(f"  no map_lot ({len(no_ml)}):", no_ml[:15])

    for s in C.ALL_SHEETS:
        mcode = C.SHEETS[s]["map_code"]
        by_lot = {}
        for rec in res["records"]:
            ml = rec.get("map_lot")
            if not ml or ml["map_code"] != mcode:
                continue
            by_lot.setdefault(ml["lot"], []).append({
                "account": rec["account"],
                "parcelid": rec["parcelid"],
                "map_lot_raw": rec["map_lot_raw"],
                "parent_lot": ml["parent_lot"],
                "is_sub_acct": ml["is_sub_acct"],
                "owner": rec["owner"],
                "taxacres": rec["taxacres"],
                "situs_addr": rec["situs_addr"],
                "total_value": rec["total_value"],
            })
        with open(os.path.join(C.WORK_DIR, f"{s}.expected_roll.json"), "w") as f:
            json.dump(
                {
                    "sheet": s,
                    "map_num": C.SHEETS[s]["map_num"],
                    "expected_lot_count": len(by_lot),
                    "expected_account_count": sum(len(v) for v in by_lot.values()),
                    "lots": dict(sorted(by_lot.items())),
                },
                f,
                indent=2,
            )


if __name__ == "__main__":
    main()
