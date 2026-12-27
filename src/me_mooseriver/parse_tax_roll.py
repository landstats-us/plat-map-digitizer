"""Parse Moose River, ME 2026 ValuationBook.PDF into structured JSON.

Note: ValuationBook.PDF is complete and intact (31 pp., dated 08-19-2026), unlike
Mooseriver Map 1.PDF and Map 2.PDF which are server-truncated on hamlinassociatesinc.com.
"""
from __future__ import annotations
import json
import os
import re
import subprocess
from collections import Counter
import config as C
from geo_utils import id_to_parcelid

REC_START_RE = re.compile(r"^\s{0,6}(\d{2}-\d{2,3}-\d{2}-\d{2}[A-Z0-9-]*)\s+(.*)$")
DEED_BOOK_RE = re.compile(r"\bB\s*(\d+)\s*P\s*(\d+)\b", re.I)
MONEY_RE = re.compile(r"\$?([\d,]+(?:\.\d{2})?)")
STATE_ZIP_RE = re.compile(r"^(.+?)\s+([A-Z]{2})\s+(\d{5}(?:-\d{4})?)\s*$")


def _money_int(text: str | None) -> int | None:
    if not text:
        return None
    m = MONEY_RE.search(text)
    return int(round(float(m.group(1).replace(",", "")))) if m else None


def _money_float(text: str | None) -> float | None:
    if not text:
        return None
    m = MONEY_RE.search(text)
    return float(m.group(1).replace(",", "")) if m else None


def extract_text() -> str:
    C.ensure_dirs()
    if not os.path.exists(C.TAX_ROLL_TXT):
        subprocess.run(["pdftotext", "-layout", C.COMMITMENT_PDF, C.TAX_ROLL_TXT], check=True)
    with open(C.TAX_ROLL_TXT) as f:
        return f.read()


def parse_valuation_book(text: str) -> tuple[list[dict], dict]:
    gt_idx = text.find("Grand Totals")
    body = text[:gt_idx] if gt_idx != -1 else text
    lines = body.splitlines()

    blocks: list[list[str]] = []
    cur: list[str] | None = None
    for line in lines:
        cleaned = line.replace("\f", "")
        if "Valuation Book" in cleaned or "For the Town of Moose River" in cleaned or "Maine Tax Book" in cleaned:
            continue
        m = REC_START_RE.match(cleaned)
        if m:
            if cur is not None:
                blocks.append(cur)
            cur = [cleaned]
        elif cur is not None:
            cur.append(cleaned)
    if cur is not None:
        blocks.append(cur)

    records = []
    for blk in blocks:
        head = blk[0]
        m = REC_START_RE.match(head)
        assert m
        raw_id = m.group(1).strip()
        tail = m.group(2)
        deed_m = DEED_BOOK_RE.search(tail)
        deed_ref = f"B{deed_m.group(1)} P{deed_m.group(2)}" if deed_m else None
        _, map_num, lot_norm = id_to_parcelid(raw_id)

        owners, addr_lines, exemptions, situs_lines = [], [], [], []
        taxacres = None
        land_val = bldg_val = total_val = exempt_val = net_val = None
        pers_total = net_taxable_re = None
        tax_real = tax_total = None
        in_situs = False
        row_idx = 0

        for line in blk[1:]:
            if not line.strip():
                continue
            re_m = re.search(r"\b(Land|Buildings|Total|Exempt|Net)\b", line)
            left_part = line[: re_m.start()].rstrip() if re_m else line[:35].rstrip()
            right_part = line[re_m.start() :] if re_m else ""

            if left_part:
                lp = left_part.strip()
                ex_matches = re.findall(r"\(([^)]+)\)", lp)
                if ex_matches:
                    for em in ex_matches:
                        if "PHYSICAL" not in em.upper():
                            exemptions.append(em.strip())
                    lp_no_ex = re.sub(r"\([^)]*\)", "", lp).strip()
                    if lp_no_ex:
                        if re.match(r"^\d+(?:\.\d+)?$", lp_no_ex):
                            taxacres = float(lp_no_ex)
                        elif row_idx < 2:
                            owners.append(lp_no_ex)
                        else:
                            addr_lines.append(lp_no_ex)
                elif re.match(r"^\d+(?:\.\d+)?$", lp) and row_idx >= 3:
                    taxacres = float(lp)
                elif row_idx <= 1:
                    if row_idx == 1 and re.match(r"^(\d+|PO\s+BOX|P\.?O\.?\s+BOX|RR\s+\d+|HCR\s+\d+)", lp, re.I):
                        addr_lines.append(lp)
                    else:
                        owners.append(lp)
                else:
                    am2 = re.match(r"^(.*?)\s{2,}(\d+(?:\.\d+)?)$", left_part)
                    if am2 and STATE_ZIP_RE.match(am2.group(1).strip()):
                        addr_lines.append(am2.group(1).strip())
                        taxacres = float(am2.group(2))
                    else:
                        addr_lines.append(lp)

            if right_part:
                if re_m:
                    lbl = re_m.group(1)
                    val_m = re.match(r"^(Land|Buildings|Total|Exempt|Net)\s+(\$[\d,]+(?:\.\d{2})?)?", right_part)
                    val_num = _money_int(val_m.group(2)) if val_m and val_m.group(2) else None
                    if lbl == "Land":
                        land_val = val_num
                        tm = re.search(r"Real\s+\$?([\d,]+)\s+Real\s+\$?([\d,]+\.\d{2})", right_part)
                        if tm:
                            net_taxable_re = _money_int(tm.group(1))
                            tax_real = _money_float(tm.group(2))
                    elif lbl == "Buildings":
                        bldg_val = val_num
                    elif lbl == "Total" and total_val is None and "Other" in right_part:
                        total_val = val_num
                        tm = re.search(r"Total\s+\$?([\d,]+)\s+Total\s+\$?([\d,]+\.\d{2})", right_part)
                        if tm:
                            tax_total = _money_float(tm.group(2))
                    elif lbl == "Total":
                        pm = re.search(r"Total\s+\$?([\d,]+)\s*$", right_part)
                        if pm:
                            pers_total = _money_int(pm.group(1))
                    elif lbl == "Exempt":
                        exempt_val = val_num
                        if "(PHYSICAL LOCATION)" in right_part:
                            in_situs = True
                    elif lbl == "Net":
                        net_val = val_num
                        if in_situs:
                            sm = re.search(r"Solor\s+\$?[\d,.]+\s+(.+?)\s*$", right_part)
                            if sm:
                                situs_lines.append(sm.group(1).strip())
                elif in_situs and row_idx >= 5:
                    st = right_part.strip()
                    if st and not st.startswith("Total"):
                        situs_lines.append(st)
            row_idx += 1

        if taxacres is None and addr_lines and re.match(r"^\d+(?:\.\d+)?$", addr_lines[-1]):
            taxacres = float(addr_lines.pop())

        if not situs_lines:
            phys_seen = False
            for line in blk[1:]:
                if "(PHYSICAL LOCATION)" in line:
                    phys_seen = True
                    continue
                if phys_seen:
                    sm = re.search(r"Solor\s+\$?[\d,.]+\s{2,}(.+?)\s*$", line)
                    if sm:
                        situs_lines.append(sm.group(1).strip())
                    else:
                        sm2 = re.search(r"Total\s+\$?[\d,]+\s{2,}(.+?)\s*$", line)
                        if sm2:
                            situs_lines.append(sm2.group(1).strip())

        owner = " & ".join(o.rstrip("&").strip() for o in owners if o.strip()) or None
        if owner:
            owner = re.sub(r"\s+", " ", owner)
        mailing_addr = ", ".join(re.sub(r"\s+", " ", a) for a in addr_lines if a.strip()) or None
        situs_addr = " ".join(situs_lines).strip() or None

        records.append({
            "raw_id": raw_id,
            "map": map_num,
            "lot": lot_norm,
            "deed_ref": deed_ref,
            "owner": owner,
            "mailing_addr": mailing_addr,
            "situs_addr": situs_addr,
            "taxacres": taxacres,
            "land_value": land_val,
            "building_value": bldg_val,
            "total_value": total_val,
            "exempt_value": exempt_val,
            "net_value": net_val,
            "net_taxable_re": net_taxable_re,
            "personal_property_value": pers_total,
            "tax_amount": tax_total if tax_total is not None else tax_real,
            "exemptions": sorted(set(exemptions)) if exemptions else [],
        })

    expected = {
        "total_land_value": 10898560,
        "total_building_value": 28046750,
        "total_value": 38945310,
        "total_exempt_amount": 4736840,
        "total_net_value": 34208470,
        "total_tax": 636015.49,
        "total_personal_property_value": 4930940,
    }
    summary = {
        "count": len(records),
        "by_map": dict(sorted(Counter(r["map"] for r in records).items())),
        "real_estate_count": sum(1 for r in records if r["map"] in ("1", "2")),
        "personal_property_map3_count": sum(1 for r in records if r["map"] == "3"),
        "sum_land_value": sum(r["land_value"] or 0 for r in records),
        "sum_building_value": sum(r["building_value"] or 0 for r in records),
        "sum_total_value": sum(r["total_value"] or 0 for r in records),
        "sum_exempt_value": sum(r["exempt_value"] or 0 for r in records),
        "sum_net_value": sum(r["net_value"] or 0 for r in records),
        "sum_tax_amount": round(sum(r["tax_amount"] or 0 for r in records), 2),
        "sum_taxacres": round(sum(r["taxacres"] or 0 for r in records), 2),
        "with_taxacres": sum(1 for r in records if r["taxacres"] is not None),
        "expected_from_pdf": expected,
    }
    summary["diffs_vs_pdf"] = {
        "land_value": summary["sum_land_value"] - expected["total_land_value"],
        "building_value": summary["sum_building_value"] - expected["total_building_value"],
        "total_value": summary["sum_total_value"] - expected["total_value"],
        "exempt_value": summary["sum_exempt_value"] - expected["total_exempt_amount"],
        "net_value": summary["sum_net_value"] - expected["total_net_value"],
        "tax_amount": round(summary["sum_tax_amount"] - expected["total_tax"], 2),
    }
    return records, summary


def main():
    text = extract_text()
    records, summary = parse_valuation_book(text)
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
