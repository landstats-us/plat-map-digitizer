"""Parse Passadumkeag, ME 2025 Real Estate Tax Commitment Report PDF into JSON.

Uses PyMuPDF visual coordinates (applying page rotation_matrix) to assign every
word to its exact column and record row, even when records wrap across page breaks
(e.g. Larry York Jr) or MapLot tokens wrap (Map01Lot16A- / 01 and 02).

Reconciles exactly against the PDF's printed TOTALS block on page 51:
  Acreage:       13,829.15 ac
  LandVal:      $17,233,534.69
  BldgVal:      $17,901,598.49
  Exemptions:    $3,126,641.00
  TotalTaxable: $31,410,355.67
  TotalTax:        $714,915.37
  Net Tax Due:     $705,216.23
  PersonalProp:    $109,701

Outputs:
  * data/passadumkeag/work/tax_roll_2025.json
"""
from __future__ import annotations
import json
import os
import re
from collections import Counter
import pymupdf
import config as C

TAX_ROLL_JSON = C.TAX_ROLL_JSON

LIGATURE_MAP = str.maketrans({
    "\u019f": "ti",   # Ɵ
    "\u01a9": "tt",   # Ʃ
    "\ufb00": "ff",   # ﬀ
    "\ufb01": "fi",   # ﬁ
    "\ufb02": "fl",   # ﬂ
    "\u01ab": "tti",  # ƫ (Patti)
    "\u019e": "tf",   # ƞ (Hartford, Westfall)
})

_COL_BOUNDS = [
    ("name", 0.0, 180.0),
    ("maplot", 180.0, 275.0),
    ("val", 275.0, 365.0),
    ("flags", 365.0, 485.0),
    ("taxable", 485.0, 575.0),
    ("tax", 575.0, 680.0),
    ("pp", 680.0, 9999.0),
]

_MAPLOT_RE = re.compile(
    r"^MAP0*(\d+)LOT0*(\d+[A-Z]?)(?:-([0-9A-Z]+))?$", re.I
)


def _clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.translate(LIGATURE_MAP)).strip()


def _parse_money(s: str | None) -> float | None:
    if not s:
        return None
    m = re.search(r"(-?[\d,]+\.?\d*)", s.replace("$", ""))
    return float(m.group(1).replace(",", "")) if m else None


def normalize_passadumkeag_map_lot(raw: str) -> dict | None:
    s = re.sub(r"\s+", "", raw.strip()).upper()
    m = _MAPLOT_RE.fullmatch(s)
    if not m:
        return None
    map_s = str(int(m.group(1)))
    lot_part = m.group(2).upper()
    sub = (m.group(3) or "").upper()
    if not sub:
        lot_label = lot_part
    elif re.fullmatch(r"0*([A-Z]+)", sub):
        lot_label = f"{lot_part}{re.fullmatch(r'0*([A-Z]+)', sub).group(1)}"
    elif re.fullmatch(r"0*(\d+)([A-Z]*)", sub):
        ms = re.fullmatch(r"0*(\d+)([A-Z]*)", sub)
        lot_label = f"{lot_part}-{int(ms.group(1))}{ms.group(2)}"
    else:
        lot_label = f"{lot_part}-{sub}"
    ck = f"{map_s}-{lot_label}"
    lk = ck.replace("-", "").replace("(", "").replace(")", "")
    return {
        "map": map_s,
        "lot": lot_label,
        "canonical_key": ck,
        "loose_key": lk,
    }


def canonical_map_lot(map_num: str, lot_str: str | None) -> str | None:
    if not lot_str or not map_num:
        return None
    s = re.sub(r"\s+", "", str(lot_str).strip().upper())
    s = re.sub(r"\([A-Z0-9]+\)$", "", s)
    m_let = re.fullmatch(r"0*(\d+)-([A-Z]+)", s)
    if m_let:
        nl = f"{int(m_let.group(1))}{m_let.group(2)}"
    else:
        m_num = re.fullmatch(r"0*(\d+)-0*(\d+[A-Z]*)", s)
        if m_num:
            nl = f"{int(m_num.group(1))}-{int(re.match(r'\d+', m_num.group(2)).group(0))}{re.sub(r'^\d+', '', m_num.group(2))}"
        else:
            m_plain = re.fullmatch(r"0*(\d+)([A-Z]*)", s)
            nl = f"{int(m_plain.group(1))}{m_plain.group(2)}" if m_plain else s
    m_s = str(int(map_num)) if str(map_num).strip().isdigit() else str(map_num).strip()
    return f"{m_s}-{nl}"


def loose_lot_key(map_num: str, lot_str: str | None) -> str | None:
    ck = canonical_map_lot(map_num, lot_str)
    return ck.replace("-", "").replace("(", "").replace(")", "") if ck else None


def _col_of(x0: float) -> str:
    for name, a, b in _COL_BOUNDS:
        if a <= x0 < b:
            return name
    return "pp"


def parse_pdf(pdf_path: str = C.COMMITMENT_PDF) -> dict:
    doc = pymupdf.open(pdf_path)
    # Build continuous visual lines across all pages (skipping header rows)
    all_rows = []  # list of (page_num, y_global, cols_dict)
    for pno, pg in enumerate(doc, 1):
        mat = pg.rotation_matrix
        words = []
        for w in pg.get_text("words"):
            p0 = pymupdf.Point(w[0], w[1]) * mat
            p1 = pymupdf.Point(w[2], w[3]) * mat
            x0, x1 = min(p0.x, p1.x), max(p0.x, p1.x)
            y0, y1 = min(p0.y, p1.y), max(p0.y, p1.y)
            txt = _clean_text(w[4])
            if not txt:
                continue
            words.append((y0, x0, x1, y1, txt))
        if not words:
            continue
        # Cluster into horizontal lines by y0 proximity (~4 pt)
        words.sort(key=lambda t: (t[0], t[1]))
        lines = []
        for w in words:
            if lines and abs(w[0] - lines[-1][0]) < 5.0:
                lines[-1][1].append(w)
            else:
                lines.append([w[0], [w]])
        for y0, ws in lines:
            if y0 < 100.0:  # header block
                continue
            cols = {name: [] for name, _, _ in _COL_BOUNDS}
            ws.sort(key=lambda t: t[1])
            for _, x0, _, _, txt in ws:
                cols[_col_of(x0)].append(txt)
            col_txt = {k: " ".join(v).strip() for k, v in cols.items()}
            # Skip empty or pure '$' placeholder rows
            if all(v in ("", "$") for v in col_txt.values()):
                continue
            all_rows.append((pno, y0, col_txt))

    # Group rows into records using horizontal record dividers? Even simpler:
    # each record starts on a row where taxable == '2025' or starts with TOTALS!
    records = []
    totals_rows = []
    in_totals = False
    cur = None

    def flush():
        nonlocal cur
        if cur is None:
            return
        rows = cur["rows"]
        pno = cur["page"]
        name_lines = [r["name"] for r in rows if r["name"]]
        ml_lines = [r["maplot"] for r in rows if r["maplot"]]
        val_lines = [r["val"] for r in rows if r["val"]]
        flag_lines = [r["flags"] for r in rows if r["flags"]]
        tax_lbl_lines = [r["taxable"] for r in rows if r["taxable"]]
        tax_lines = [r["tax"] for r in rows if r["tax"]]
        pp_lines = [r["pp"] for r in rows if r["pp"]]

        # Parse MapLot (handle wrapped 'Map01Lot16A-' + '01')
        ml_raw = ""
        situs_parts = []
        if ml_lines:
            ml_raw = ml_lines[0]
            rest_start = 1
            if ml_raw.endswith("-") and len(ml_lines) > 1 and re.fullmatch(r"\d+[A-Z]?", ml_lines[1]):
                ml_raw = ml_raw + ml_lines[1]
                rest_start = 2
            situs_parts = ml_lines[rest_start:]

        # Parse Acreage, LandVal, BldgVal
        acreage = None
        land_val = None
        bldg_val = None
        vals_money = []
        for vl in val_lines:
            m_ac = re.fullmatch(r"([\d,]+\.?\d*)\s*ac", vl, re.I)
            if m_ac:
                acreage = float(m_ac.group(1).replace(",", ""))
            else:
                v = _parse_money(vl)
                if v is not None:
                    vals_money.append(v)
        if len(vals_money) >= 1:
            land_val = vals_money[0]
        if len(vals_money) >= 2:
            bldg_val = vals_money[1]

        # Parse Exemptions & Total Taxable (tax_lbl_lines[0] is '2025')
        exempt_val = None
        total_taxable = None
        taxable_nums = [_parse_money(t) for t in tax_lbl_lines[1:]]
        taxable_nums = [x for x in taxable_nums if x is not None]
        if len(taxable_nums) >= 1:
            exempt_val = taxable_nums[0]
        if len(taxable_nums) >= 2:
            total_taxable = taxable_nums[1]

        # Parse TotalTax & Net Tax Due
        tax_nums = [_parse_money(t) for t in tax_lines]
        tax_nums = [x for x in tax_nums if x is not None]
        total_tax = tax_nums[0] if len(tax_nums) >= 1 else None
        net_tax_due = tax_nums[1] if len(tax_nums) >= 2 else total_tax

        # Personal property
        pp_val = None
        pp_tax = None
        pp_nums = [_parse_money(t) for t in pp_lines if t != "$"]
        pp_nums = [x for x in pp_nums if x is not None]
        if len(pp_nums) >= 1:
            pp_val = pp_nums[0]
        if len(pp_nums) >= 2:
            pp_tax = pp_nums[1]

        # Flags (TreeGrowth / classification, Homestead?, Veteran?)
        # Heuristic: last two booleans are Homestead? and Veteran?, everything before is class/tree_growth
        bools = [fl for fl in flag_lines if fl.lower() in ("true", "false")]
        class_parts = [fl for fl in flag_lines if fl.lower() not in ("true", "false")]
        homestead = (bools[0].lower() == "true") if len(bools) >= 1 else None
        veteran = (bools[1].lower() == "true") if len(bools) >= 2 else None
        land_class = " ".join(class_parts).strip() or None
        exemptions = []
        if homestead:
            exemptions.append("Homestead")
        if veteran:
            exemptions.append("Veteran")
        if land_class and "tree growth" in land_class.lower():
            exemptions.append("TreeGrowth")

        # Separate owner name vs mailing address:
        # Mailing address usually starts at a PO box, street number, C/O, or line before City, ME ZIP
        # Keep full name_lines for safety; split at first line matching PO Box / digit / c/o after line 0
        owner_parts = []
        mail_parts = []
        in_mail = False
        for idx, nl in enumerate(name_lines):
            if idx > 0 and (
                re.match(r"^(?:P\.?\s*O\.?\s*Box|\d+\s|C/O\b|ATTN\b|RR\s*\d|HCR\s*\d)", nl, re.I)
                or re.search(r",\s*[A-Z]{2}\s+\d{5}", nl)
            ):
                in_mail = True
            if in_mail:
                mail_parts.append(nl)
            else:
                owner_parts.append(nl)
        owner = " / ".join(owner_parts) if owner_parts else (name_lines[0] if name_lines else "")
        mailing_addr = ", ".join(mail_parts) if mail_parts else None
        situs_addr = " ".join(situs_parts).strip() or None

        is_pp = ml_raw.upper().startswith("PERSPROPTAX")
        parsed_ml = None if is_pp else normalize_passadumkeag_map_lot(ml_raw)

        # Total assessed = land + bldg
        total_val = round((land_val or 0.0) + (bldg_val or 0.0), 2)

        records.append({
            "account": len(records) + 1,
            "page": pno,
            "owner": owner,
            "mailing_addr": mailing_addr,
            "map_lot_raw": ml_raw,
            "map": parsed_ml["map"] if parsed_ml else None,
            "lot": parsed_ml["lot"] if parsed_ml else None,
            "canonical_key": parsed_ml["canonical_key"] if parsed_ml else None,
            "loose_key": parsed_ml["loose_key"] if parsed_ml else None,
            "is_personal_property": is_pp,
            "situs_addr": situs_addr,
            "taxacres": acreage,
            "land_class": land_class,
            "homestead": homestead,
            "veteran": veteran,
            "exemptions": exemptions,
            "land_value": land_val,
            "building_value": bldg_val,
            "total_value": total_val,
            "exempt_value": exempt_val,
            "taxable_value": total_taxable,
            "total_tax": total_tax,
            "tax_amount": net_tax_due,
            "personal_prop_value": pp_val,
            "personal_prop_tax": pp_tax,
        })
        cur = None

    for pno, y0, col_txt in all_rows:
        # Stop before the page-51 summary TOTALS block (its '2025' line precedes 'TOTALS')
        if "TOTALS" in col_txt["name"].upper() or (
            pno == len(doc) and col_txt["taxable"] == "2025" and not col_txt["name"] and not col_txt["maplot"]
        ):
            flush()
            in_totals = True
        if in_totals:
            totals_rows.append(col_txt)
            continue
        is_start = (col_txt["taxable"] == "2025")
        if is_start:
            flush()
            cur = {"page": pno, "rows": [col_txt]}
        else:
            if cur is not None:
                cur["rows"].append(col_txt)
    flush()

    # Extract printed TOTALS (each column contains fixed values in page-51 summary block)
    tot_val = [_parse_money(r["val"]) for r in totals_rows if r["val"]]
    tot_val = [x for x in tot_val if x is not None]
    tot_txb = [_parse_money(r["taxable"]) for r in totals_rows if r["taxable"] and r["taxable"] != "2025"]
    tot_txb = [x for x in tot_txb if x is not None]
    tot_tax = [_parse_money(r["tax"]) for r in totals_rows if r["tax"]]
    tot_tax = [x for x in tot_tax if x is not None]
    tot_pp = [_parse_money(r["pp"]) for r in totals_rows if r["pp"] and r["pp"] != "$"]
    tot_pp = [x for x in tot_pp if x is not None]

    # Note: totals_rows first line is '2025' row containing acreage (val), total_tax (tax), pp (pp)
    expected = {
        "acres": tot_val[0] if len(tot_val) > 0 else None,
        "land_value": tot_val[1] if len(tot_val) > 1 else None,
        "building_value": tot_val[2] if len(tot_val) > 2 else None,
        "exempt_value": tot_txb[0] if len(tot_txb) > 0 else None,
        "taxable_value": tot_txb[1] if len(tot_txb) > 1 else None,
        "total_tax": tot_tax[0] if len(tot_tax) > 0 else None,
        "net_tax_due": tot_tax[1] if len(tot_tax) > 1 else None,
        "personal_prop": tot_pp[0] if len(tot_pp) > 0 else None,
    }

    # Note: Check sums!
    got = {
        "acres": round(sum(r["taxacres"] or 0.0 for r in records), 2),
        "land_value": round(sum(r["land_value"] or 0.0 for r in records), 2),
        "building_value": round(sum(r["building_value"] or 0.0 for r in records), 2),
        "exempt_value": round(sum(r["exempt_value"] or 0.0 for r in records), 2),
        "taxable_value": round(sum(r["taxable_value"] or 0.0 for r in records), 2),
        "total_tax": round(sum(r["total_tax"] or 0.0 for r in records), 2),
        "net_tax_due": round(sum(r["tax_amount"] or 0.0 for r in records), 2),
        "personal_prop": round(sum(r["personal_prop_value"] or 0.0 for r in records), 2),
    }

    re_recs = [r for r in records if not r["is_personal_property"]]
    pp_recs = [r for r in records if r["is_personal_property"]]
    unparsed = [r for r in re_recs if not r["canonical_key"]]
    dups = {k: v for k, v in Counter(r["canonical_key"] for r in re_recs if r["canonical_key"]).items() if v > 1}

    out = {
        "source_pdf": os.path.basename(pdf_path),
        "tax_year": 2025,
        "n_accounts": len(records),
        "n_real_estate": len(re_recs),
        "n_personal_property": len(pp_recs),
        "n_distinct_keys": len(set(r["canonical_key"] for r in re_recs if r["canonical_key"])),
        "duplicate_keys": dups,
        "unparsed_re": unparsed,
        "expected_totals": expected,
        "parsed_totals": got,
        "records": records,
    }
    C.ensure_dirs()
    with open(TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)
    return out


def main():
    d = parse_pdf()
    print(f"Accounts: {d['n_accounts']} total ({d['n_real_estate']} real estate, {d['n_personal_property']} personal property)")
    print(f"Distinct RE canonical keys: {d['n_distinct_keys']} | duplicate keys: {d['duplicate_keys']}")
    if d["unparsed_re"]:
        print(f"UNPARSED RE ({len(d['unparsed_re'])}):")
        for r in d["unparsed_re"]:
            print(" ", r["account"], r["map_lot_raw"], r["owner"])
    print("\nReconciliation:")
    for k in d["expected_totals"]:
        e = d["expected_totals"][k]
        g = d["parsed_totals"][k]
        diff = round((g or 0) - (e or 0), 2)
        print(f"  {k:16s}: parsed={g!r:>14}  expected={e!r:>14}  diff={diff:+.2f}")
    by_map = Counter(r["map"] for r in d["records"] if r["map"])
    print("\nRE accounts by map:", sorted(by_map.items()))
    print(f"Wrote {TAX_ROLL_JSON}")


if __name__ == "__main__":
    main()
