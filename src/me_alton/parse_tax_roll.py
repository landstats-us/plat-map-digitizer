"""Parse and reconcile the 2026 Alton Real Estate Tax Commitment Book (TRIO / ActiveReports)
and the 2021 Trio Account List by Map/Lot XLS.
"""
from __future__ import annotations
import json
import re
from collections import defaultdict
import pymupdf
import xlrd
import config as C

# Alton TRIO format: MM-LL-SS-UU (e.g. '07-18-01-00', '08-58-10-00', '01-04-02', '04-01-00-97')
_MAP_LOT_RE = re.compile(r"^(\d{1,3})-(\d{1,3}[A-Za-z]?)(?:-([A-Za-z0-9]+))?(?:-([A-Za-z0-9]+))?$")
_MONEY_INT_RE = re.compile(r"^-?[\d,]+$")
_MONEY_DEC_RE = re.compile(r"^-?[\d,]+\.\d{2}$")
_STATE_ZIP_RE = re.compile(r"\b([A-Z]{2})\s+(\d{5})(?:-\d{4})?$")


def _to_int(s: str) -> int:
    return int(s.replace(",", ""))


def _to_float(s: str) -> float:
    return float(s.replace(",", ""))


def normalize_lot_code(seg: str) -> str:
    seg = seg.strip().upper()
    m = re.fullmatch(r"0*(\d+)([A-Z]*)", seg)
    if m:
        return f"{int(m.group(1))}{m.group(2)}"
    return seg.lstrip("0") or "0"


def parse_map_lot(raw: str):
    """Parse Alton TRIO map-lot code like '07-18-01-00', '04-01-00-97', '08-58-10-00'."""
    s = raw.strip().upper()
    m = _MAP_LOT_RE.fullmatch(s)
    if not m:
        return None
    map_num = str(int(m.group(1)))
    lot_base = normalize_lot_code(m.group(2))
    sub1 = normalize_lot_code(m.group(3)) if m.group(3) is not None else "0"
    sub2 = normalize_lot_code(m.group(4)) if m.group(4) is not None else "0"

    if sub1 != "0":
        lot = f"{lot_base}-{sub1}"
    else:
        lot = lot_base

    # Trailing non-zero sub2 (e.g. -00-97, -00-99) denotes building/mobile-home/leased unit on lot
    is_sub_on = (sub2 != "0")
    parts = [lot_base]
    if sub1 != "0" or sub2 != "0":
        parts.append(sub1)
    if sub2 != "0":
        parts.append(sub2)
    return {
        "map": map_num,
        "lot_base": lot_base,
        "lot": lot,
        "lot_full": "-".join(parts),
        "sub1": sub1,
        "sub2": sub2,
        "is_sub_on": is_sub_on,
    }


def _group_lines(words, y_tol: float = 2.5):
    ws = sorted(words, key=lambda w: (round(w[1], 1), w[0]))
    lines = []
    for w in ws:
        cy = 0.5 * (w[1] + w[3])
        if lines and abs(cy - lines[-1]["cy"]) <= y_tol:
            lines[-1]["words"].append(w)
            lines[-1]["cy"] = sum(0.5 * (x[1] + x[3]) for x in lines[-1]["words"]) / len(lines[-1]["words"])
        else:
            lines.append({"cy": cy, "words": [w]})
    for ln in lines:
        ln["words"].sort(key=lambda x: x[0])
    return lines


def parse_trio_2021(xls_path: str = C.TRIO_2021_XLS):
    wb = xlrd.open_workbook(xls_path)
    sh = wb.sheet_by_index(0)
    rows = []
    for r in range(3, sh.nrows):
        ml = str(sh.cell_value(r, 1)).strip()
        if not ml or not re.match(r"^\d", ml):
            continue
        acct_val = sh.cell_value(r, 2)
        acct = int(round(float(acct_val))) if acct_val != "" else None
        owner = str(sh.cell_value(r, 3)).strip() or None
        loc = re.sub(r"\s+", " ", str(sh.cell_value(r, 4)).strip()) or None
        pml = parse_map_lot(ml)
        rows.append({
            "map_lot_raw": ml.upper(),
            "map": pml["map"] if pml else None,
            "lot": pml["lot"] if pml else None,
            "lot_base": pml["lot_base"] if pml else None,
            "lot_full": pml["lot_full"] if pml else None,
            "is_sub_on": pml["is_sub_on"] if pml else False,
            "account": acct,
            "owner": owner,
            "situs_addr": loc,
        })
    C.ensure_dirs()
    with open(C.TRIO_2021_JSON, "w") as f:
        json.dump({"source_url": C.TRIO_2021_XLS_URL, "n_rows": len(rows), "accounts": rows}, f, indent=2)
    print(f"Parsed 2021 Trio XLS: {len(rows)} accounts")
    return rows


def parse_commitment(pdf_path: str = C.COMMITMENT_PDF):
    doc = pymupdf.open(pdf_path)
    records = []
    page_mismatches = []
    final_expected = None
    mil_rate = None

    for pno, page in enumerate(doc, 1):
        words = page.get_text("words")
        lines = _group_lines(words, y_tol=2.5)
        if mil_rate is None:
            for ln in lines:
                txt = " ".join(w[4] for w in ln["words"])
                mm = re.search(r"Book\s*-\s*(\d+\.\d+)", txt)
                if mm:
                    mil_rate = float(mm.group(1))
                    break

        body_start_y = 70.0
        pt_y = None
        page_tot_reported = None
        for ln in lines:
            txt = " ".join(w[4] for w in ln["words"])
            if "Page Totals:" in txt:
                pt_y = ln["cy"]
                nums = [w[4] for w in ln["words"] if _MONEY_INT_RE.match(w[4]) or _MONEY_DEC_RE.match(w[4])]
                if len(nums) == 5:
                    page_tot_reported = (
                        _to_int(nums[0]), _to_int(nums[1]), _to_int(nums[2]),
                        _to_int(nums[3]), _to_float(nums[4])
                    )
            elif "Final Totals:" in txt:
                nums = [w[4] for w in ln["words"] if _MONEY_INT_RE.match(w[4]) or _MONEY_DEC_RE.match(w[4])]
                if len(nums) == 5:
                    final_expected = (
                        _to_int(nums[0]), _to_int(nums[1]), _to_int(nums[2]),
                        _to_int(nums[3]), _to_float(nums[4])
                    )

        body_words = [w for w in words if body_start_y <= 0.5 * (w[1] + w[3]) < (pt_y - 2.0 if pt_y else 760.0)]
        body_lines = _group_lines(body_words, y_tol=2.5)

        starts = []
        for idx, ln in enumerate(body_lines):
            acct_ws = [w for w in ln["words"] if 35 <= w[0] and w[2] <= 79 and re.fullmatch(r"\d+", w[4])]
            tax_ws = [w for w in ln["words"] if w[0] >= 505 and _MONEY_DEC_RE.match(w[4])]
            if acct_ws and tax_ws:
                starts.append(idx)

        page_records = []
        for si, li in enumerate(starts):
            end_li = starts[si + 1] if si + 1 < len(starts) else len(body_lines)
            blk = body_lines[li:end_li]
            top_ws = blk[0]["words"]

            acct = int([w for w in top_ws if w[2] <= 79 and re.fullmatch(r"\d+", w[4])][0][4])
            land = building = exempt = total = 0
            tax = 0.0
            name_parts = []
            for w in top_ws:
                cx = 0.5 * (w[0] + w[2])
                if 79 <= w[0] and w[2] < 208 and cx < 210:
                    name_parts.append(w[4])
                elif 208 <= cx < 290 and _MONEY_INT_RE.match(w[4]):
                    land = _to_int(w[4])
                elif 290 <= cx < 365 and _MONEY_INT_RE.match(w[4]):
                    building = _to_int(w[4])
                elif 365 <= cx < 445 and _MONEY_INT_RE.match(w[4]):
                    exempt = _to_int(w[4])
                elif 445 <= cx < 515 and _MONEY_INT_RE.match(w[4]):
                    total = _to_int(w[4])
                elif cx >= 515 and _MONEY_DEC_RE.match(w[4]):
                    tax = _to_float(w[4])
                elif 79 <= w[0] < 208:
                    name_parts.append(w[4])

            left_lines = []
            if name_parts:
                left_lines.append(" ".join(name_parts))
            acres = None
            exemptions = []
            for ln in blk[1:]:
                lw = [w[4] for w in ln["words"] if 79 <= w[0] < 205]
                if lw:
                    left_lines.append(" ".join(lw))
                aw = [w[4] for w in ln["words"] if 205 <= w[0] < 310]
                if aw and "Acres" in aw:
                    nums = [a for a in aw if re.fullmatch(r"[\d,]+(?:\.\d+)?", a)]
                    if nums:
                        acres = _to_float(nums[-1])
                ew = [w[4] for w in ln["words"] if 335 <= w[0] < 480]
                if ew:
                    etxt = " ".join(ew).strip()
                    if etxt and not _MONEY_INT_RE.match(etxt):
                        exemptions.append(etxt)

            map_lot_raw = None
            map_lot_idx = None
            deed_lines = []
            for j, ltxt in enumerate(left_lines):
                cand = ltxt.strip()
                if _MAP_LOT_RE.fullmatch(cand):
                    map_lot_raw = cand.upper()
                    map_lot_idx = j
                elif map_lot_idx is None and re.match(r"^\d{1,3}-\d{1,3}[A-Za-z]?(?:-[A-Za-z0-9]+){1,2}\b", cand):
                    mm = re.match(r"^(\d{1,3}-\d{1,3}[A-Za-z]?(?:-[A-Za-z0-9]+){1,2})\s*(.*)$", cand)
                    map_lot_raw = mm.group(1).upper()
                    map_lot_idx = j
                    if mm.group(2).strip():
                        deed_lines.append(mm.group(2).strip())
                elif map_lot_idx is not None and j > map_lot_idx:
                    deed_lines.append(cand)

            above = left_lines[:map_lot_idx] if map_lot_idx is not None else left_lines
            zip_idx = None
            for j, ltxt in enumerate(above):
                if _STATE_ZIP_RE.search(ltxt):
                    zip_idx = j
            if zip_idx is not None:
                owner_mail = above[:zip_idx + 1]
                situs = " ".join(above[zip_idx + 1:]).strip() or None
            else:
                owner_mail = above
                situs = None

            owner = owner_mail[0] if owner_mail else None
            mail_start = None
            for j in range(1, len(owner_mail)):
                if re.match(r"^(\d+|P\.?\s*O\.?\s*BOX|PO\s+BOX|C/O\b|ATTN\b|RR\s+\d|HC\s+\d|BOX\s+\d)", owner_mail[j], re.I):
                    mail_start = j
                    break
            if mail_start is None and len(owner_mail) >= 2:
                mail_start = 1
            if mail_start is not None:
                co_owners = [x for x in owner_mail[1:mail_start] if x.strip(", ")]
                if co_owners:
                    owner = "; ".join([owner] + co_owners) if owner else "; ".join(co_owners)
                mailing = ", ".join(x for x in owner_mail[mail_start:] if x.strip(", ")) or None
            else:
                mailing = None

            if owner and owner.strip(", ") == "":
                owner = None

            parsed_ml = parse_map_lot(map_lot_raw) if map_lot_raw else None
            rec = {
                "account": acct,
                "page": pno,
                "owner": owner,
                "mailing_addr": mailing,
                "situs_addr": situs,
                "map_lot_raw": map_lot_raw,
                "map": parsed_ml["map"] if parsed_ml else None,
                "lot": parsed_ml["lot"] if parsed_ml else None,
                "lot_base": parsed_ml["lot_base"] if parsed_ml else None,
                "lot_full": parsed_ml["lot_full"] if parsed_ml else None,
                "sub1": parsed_ml["sub1"] if parsed_ml else None,
                "sub2": parsed_ml["sub2"] if parsed_ml else None,
                "is_sub_on": parsed_ml["is_sub_on"] if parsed_ml else False,
                "acres": acres,
                "land_value": land,
                "building_value": building,
                "exempt_value": exempt,
                "total_value": total,
                "tax_amount": tax,
                "exemptions": exemptions,
                "deed_ref": " ".join(deed_lines).strip() or None,
            }
            page_records.append(rec)

        calc_pt = (
            sum(r["land_value"] for r in page_records),
            sum(r["building_value"] for r in page_records),
            sum(r["exempt_value"] for r in page_records),
            sum(r["total_value"] for r in page_records),
            round(sum(r["tax_amount"] for r in page_records), 2),
        )
        if page_tot_reported and calc_pt != page_tot_reported:
            page_mismatches.append({"page": pno, "calc": calc_pt, "reported": page_tot_reported})
        records.extend(page_records)

    grand = (
        sum(r["land_value"] for r in records),
        sum(r["building_value"] for r in records),
        sum(r["exempt_value"] for r in records),
        sum(r["total_value"] for r in records),
        round(sum(r["tax_amount"] for r in records), 2),
    )

    by_map = defaultdict(int)
    with_ml = with_ac = sub_on = 0
    for r in records:
        if r["map_lot_raw"]:
            with_ml += 1
            by_map[r["map"]] += 1
        if r["acres"] is not None:
            with_ac += 1
        if r["is_sub_on"]:
            sub_on += 1

    out = {
        "source_url": C.COMMITMENT_URL,
        "tax_year": C.TAX_YEAR,
        "mil_rate": mil_rate,
        "pages": len(doc),
        "n_accounts": len(records),
        "n_unique_accounts": len({r["account"] for r in records}),
        "n_with_map_lot": with_ml,
        "n_with_acres": with_ac,
        "n_sub_on": sub_on,
        "totals_calc": {
            "land": grand[0], "building": grand[1], "exempt": grand[2],
            "total": grand[3], "tax": grand[4],
        },
        "totals_reported": {
            "land": final_expected[0], "building": final_expected[1], "exempt": final_expected[2],
            "total": final_expected[3], "tax": final_expected[4],
        } if final_expected else None,
        "page_mismatches": page_mismatches,
        "by_map": dict(sorted(by_map.items(), key=lambda kv: int(kv[0]) if kv[0] and kv[0].isdigit() else 999)),
        "accounts": records,
    }
    C.ensure_dirs()
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Parsed {len(records)} accounts ({out['n_unique_accounts']} unique) from {len(doc)} pages (mil={mil_rate})")
    print(f"  with map_lot={with_ml}, with acres={with_ac}, sub/ON={sub_on}")
    print(f"  by_map: {out['by_map']}")
    print(f"  calc     = {grand}")
    print(f"  reported = {final_expected}")
    print(f"  page_mismatches = {len(page_mismatches)}")
    if page_mismatches:
        for mm in page_mismatches[:10]:
            print("   MISMATCH:", mm)
    if final_expected and grand != final_expected:
        raise RuntimeError(f"Grand total mismatch: calc={grand} vs reported={final_expected}")
    return out


if __name__ == "__main__":
    parse_trio_2021()
    parse_commitment()
