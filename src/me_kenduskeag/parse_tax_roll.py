"""Parse and reconcile the 2026 Kenduskeag Real Estate Tax Commitment Book (PDFium / TRIO 11.800)."""
from __future__ import annotations
import json
import os
import re
from collections import defaultdict
import pymupdf
import config as C

_MAP_LOT_RE = re.compile(r"^(\d{3})-(\d{2,3}[A-Za-z]?)(?:[-]([A-Za-z0-9]+))?(?:[-]([A-Za-z0-9]+))?(?:\s*&\s*[A-Za-z0-9-]+)?$")
_MONEY_INT_RE = re.compile(r"^-?[\d,]+$")
_MONEY_DEC_RE = re.compile(r"^-?[\d,]+\.\d{2}$")
_DEED_RE = re.compile(r"^B\d+P\d+|^BK\d+|\d{2}/\d{2}/\d{4}")
_STATE_ZIP_RE = re.compile(r"\b([A-Z]{2})\s+(\d{5})(?:-\d{4})?$")


def _to_int(s: str) -> int:
    return int(s.replace(",", ""))


def _to_float(s: str) -> float:
    return float(s.replace(",", ""))


def normalize_lot_code(seg: str) -> str:
    """Strip leading zeros from numeric segments while preserving letters (e.g. '001A' -> '1A', '000' -> '0')."""
    seg = seg.strip().upper()
    m = re.fullmatch(r"0*(\d+)([A-Z]*)", seg)
    if m:
        return f"{int(m.group(1))}{m.group(2)}"
    return seg.lstrip("0") or "0"


def parse_map_lot(raw: str):
    """Parse TRIO map-lot code like '001-012-001', '007-067-000-099', '003-004-003-022'."""
    s = raw.strip().upper()
    m = re.fullmatch(r"(\d{3})-(\d{2,3}[A-Za-z]?)(?:-([A-Za-z0-9]+))?(?:-([A-Za-z0-9]+))?(?:\s*&\s*([A-Za-z0-9-]+))?", s)
    if not m:
        return None
    map_num = str(int(m.group(1)))
    lot_base = normalize_lot_code(m.group(2))
    sub1 = m.group(3)
    sub2 = m.group(4)
    alt = m.group(5)
    parts = [lot_base]
    sub_suffix = None
    if sub1 is not None:
        s1 = normalize_lot_code(sub1)
        if sub2 is not None:
            s2 = normalize_lot_code(sub2)
            if s1 == "0":
                sub_suffix = f"0-{s2}"
            else:
                parts.append(s1)
                sub_suffix = s2
        else:
            parts.append(s1)
    lot = "-".join(parts)
    seg_raw = s.split("&")[0].strip().split("-")[1:]
    return {
        "map": map_num,
        "lot_base": lot_base,
        "lot": lot,
        "lot_full": "-".join([normalize_lot_code(p) for p in seg_raw]),
        "alt_lot": alt.strip().upper() if alt else None,
        "is_sub_on": (sub2 is not None),
        "sub1": normalize_lot_code(sub1) if sub1 else None,
        "sub2": normalize_lot_code(sub2) if sub2 else None,
    }


def _group_lines(words, y_tol: float = 2.5):
    """Group PyMuPDF word tuples into horizontal lines sorted by y then x."""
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

        # Separate header, body, footer (page totals / final totals)
        body_start_y = 66.0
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

        # Identify start of each account: line has an integer account # in x < 79 AND tax decimal at x > 510
        starts = []
        for idx, ln in enumerate(body_lines):
            acct_ws = [w for w in ln["words"] if 40 <= w[0] and w[2] <= 79 and re.fullmatch(r"\d+", w[4])]
            tax_ws = [w for w in ln["words"] if w[0] >= 505 and _MONEY_DEC_RE.match(w[4])]
            if acct_ws and tax_ws:
                starts.append(idx)

        page_records = []
        for si, li in enumerate(starts):
            end_li = starts[si + 1] if si + 1 < len(starts) else len(body_lines)
            blk = body_lines[li:end_li]
            top_ws = blk[0]["words"]

            acct = int([w for w in top_ws if w[2] <= 79 and re.fullmatch(r"\d+", w[4])][0][4])
            # Extract numeric columns on the first line by x-center
            land = building = exempt = total = 0
            tax = 0.0
            name_parts = []
            for w in top_ws:
                cx = 0.5 * (w[0] + w[2])
                if 79 <= w[0] and w[2] < 208 and not (cx > 210):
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

            # Parse left column (x < 205), acres (x 205..295), exemptions (x 330..465)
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

            # Also check first line for Acres / exemption (rare)
            # Extract map-lot, deed, situs, mailing, owner from left_lines
            map_lot_raw = None
            map_lot_idx = None
            deed_lines = []
            for j, ltxt in enumerate(left_lines):
                cand = ltxt.strip()
                if _MAP_LOT_RE.fullmatch(cand):
                    map_lot_raw = cand.upper()
                    map_lot_idx = j
                elif map_lot_idx is None and re.match(r"^\d{3}-\d{2,3}[A-Za-z]?(?:-[A-Za-z0-9]+)*(?:\s*&\s*[A-Za-z0-9-]+)?\b", cand):
                    # Line where map_lot and deed start together (e.g. '006-003J', '007-099 & 96-2 B6841P148 ...')
                    mm = re.match(r"^(\d{3}-\d{2,3}[A-Za-z]?(?:-[A-Za-z0-9]+)*(?:\s*&\s*[A-Za-z0-9-]+)?)\s*(.*)$", cand)
                    map_lot_raw = mm.group(1).upper()
                    map_lot_idx = j
                    if mm.group(2).strip():
                        deed_lines.append(mm.group(2).strip())
                elif map_lot_idx is not None and j > map_lot_idx:
                    deed_lines.append(cand)

            # Split above map_lot_idx into owner/mailing (ends at STATE ZIP) and situs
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
            # Handle co-owner / mailing split: find first line starting with digit/PO BOX/C/O/#
            mail_start = None
            for j in range(1, len(owner_mail)):
                if re.match(r"^(\d+|P\.?\s*O\.?\s*BOX|PO\s+BOX|C/O\b|ATTN\b|RR\s+\d|HC\s+\d|BOX\s+\d)", owner_mail[j], re.I):
                    mail_start = j
                    break
            if mail_start is None and len(owner_mail) >= 2:
                mail_start = 1
            if mail_start is not None:
                # Filter out standalone comma placeholder (acct 953)
                co_owners = [x for x in owner_mail[1:mail_start] if x.strip(", ")]
                if co_owners:
                    owner = "; ".join([owner] + co_owners) if owner else "; ".join(co_owners)
                mailing = ", ".join(x for x in owner_mail[mail_start:] if x.strip(", ")) or None
            else:
                mailing = None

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
                "alt_lot": parsed_ml["alt_lot"] if parsed_ml else None,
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
    with_ml = 0
    with_ac = 0
    sub_on = 0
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
    parse_commitment()
