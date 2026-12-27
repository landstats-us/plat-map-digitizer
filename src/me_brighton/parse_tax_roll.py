"""Parse Brighton Plantation, ME 2026 ValuationBook.PDF into structured JSON."""
from __future__ import annotations
import json
import os
import re
import subprocess
from collections import Counter
import config as C
from geo_utils import id_to_parcelid


REC_START_RE = re.compile(r"^\s{0,6}(\d{2}-\d{2}-\d{2}-\d{2}[A-Z0-9-]*)\s+(.*)$")
DEED_BOOK_RE = re.compile(r"\bB\s*(\d+)\s*P\s*(\d+)\b", re.I)
MONEY_RE = re.compile(r"\$?([\d,]+(?:\.\d{2})?)")
ACRES_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*$")
STATE_ZIP_RE = re.compile(r"^(.+?)\s+([A-Z]{2})\s+(\d{5}(?:-\d{4})?)\s*$")


def _money_int(text: str | None) -> int | None:
    if not text:
        return None
    m = MONEY_RE.search(text)
    if not m:
        return None
    return int(round(float(m.group(1).replace(",", ""))))


def _money_float(text: str | None) -> float | None:
    if not text:
        return None
    m = MONEY_RE.search(text)
    if not m:
        return None
    return float(m.group(1).replace(",", ""))


def extract_text() -> str:
    C.ensure_dirs()
    if not os.path.exists(C.TAX_ROLL_TXT):
        subprocess.run(
            ["pdftotext", "-layout", C.COMMITMENT_PDF, C.TAX_ROLL_TXT],
            check=True,
        )
    with open(C.TAX_ROLL_TXT) as f:
        return f.read()


def parse_valuation_book(text: str) -> tuple[list[dict], dict]:
    # Stop before Grand Totals on page 35
    gt_idx = text.find("Grand Totals")
    body = text[:gt_idx] if gt_idx != -1 else text
    lines = body.splitlines()

    # Split into raw record blocks
    blocks: list[list[str]] = []
    cur: list[str] | None = None
    for line in lines:
        if "Valuation Book" in line or "For the Town of Brighton" in line or "\f" in line:
            cleaned = line.replace("\f", "")
            if "Valuation Book" in cleaned or "For the Town of Brighton" in cleaned:
                continue
            line = cleaned
        m = REC_START_RE.match(line)
        if m:
            if cur is not None:
                blocks.append(cur)
            cur = [line]
        elif cur is not None:
            cur.append(line)
    if cur is not None:
        blocks.append(cur)

    records = []
    for blk in blocks:
        # Column boundaries observed in pdftotext -layout:
        # Left col (0..35): owner, address, exemptions, acres
        # Value of Real Estate col (36..61): Land, Buildings, Total, Exempt, Net
        # Pers. Prop. col (61..82)
        # Net Taxable col (82..105)
        # Taxes col (105..end)
        head = blk[0]
        m = REC_START_RE.match(head)
        assert m
        raw_id = m.group(1).strip()
        tail = m.group(2)
        deed_m = DEED_BOOK_RE.search(tail)
        deed_ref = f"B{deed_m.group(1)} P{deed_m.group(2)}" if deed_m else None

        _, map_num, lot_norm = id_to_parcelid(raw_id)

        owners = []
        addr_lines = []
        exemptions = []
        taxacres = None
        land_val = bldg_val = total_val = exempt_val = net_val = None
        pers_total = None
        net_taxable_re = None
        tax_real = tax_total = None
        situs_lines = []
        in_situs = False
        row_idx = 0

        for line in blk[1:]:
            if not line.strip():
                continue
            # Use dynamic anchor keywords for numeric columns (column widths vary slightly per page!)
            # Find 'Land ', 'Buildings', 'Total ', 'Exempt ', 'Net '
            re_m = re.search(r"\b(Land|Buildings|Total|Exempt|Net)\b", line)
            left_part = line[: re_m.start()].rstrip() if re_m else line[:35].rstrip()
            right_part = line[re_m.start() :] if re_m else ""

            if left_part:
                lp = left_part.strip()
                # Exemptions appear in parentheses like (Tree Growth), (Homestead), (Veteran), (Farmland)
                ex_matches = re.findall(r"\(([^)]+)\)", lp)
                if ex_matches:
                    for em in ex_matches:
                        if "PHYSICAL" not in em.upper():
                            exemptions.append(em.strip())
                    lp_no_ex = re.sub(r"\([^)]*\)", "", lp).strip()
                    if lp_no_ex:
                        # Might also have trailing acreage!
                        am = re.match(r"^(\d+(?:\.\d+)?)$", lp_no_ex)
                        if am:
                            taxacres = float(am.group(1))
                        elif row_idx < 2:
                            owners.append(lp_no_ex)
                        else:
                            addr_lines.append(lp_no_ex)
                elif re.match(r"^\d+(?:\.\d+)?$", lp) and row_idx >= 3:
                    taxacres = float(lp)
                else:
                    # First 2 non-empty left lines are owner(s) unless row_idx >= 2
                    # Note: some records have 1 owner + blank line + street + city/state/zip
                    # Use line index within block (row_idx)
                    if row_idx <= 1:
                        # Check if it looks like a street address already (rare 1-owner without blank line)
                        if row_idx == 1 and re.match(r"^(\d+|PO\s+BOX|P\.?O\.?\s+BOX|RR\s+\d+|HCR\s+\d+)", lp, re.I):
                            addr_lines.append(lp)
                        else:
                            owners.append(lp)
                    else:
                        # Watch for trailing acreage attached on same line
                        am2 = re.match(r"^(.*?)\s{2,}(\d+(?:\.\d+)?)$", left_part)
                        if am2 and STATE_ZIP_RE.match(am2.group(1).strip()):
                            addr_lines.append(am2.group(1).strip())
                            taxacres = float(am2.group(2))
                        else:
                            addr_lines.append(lp)

            if right_part:
                # Parse Real Estate values
                if re_m:
                    lbl = re_m.group(1)
                    # Split right_part into columns by keywords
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

        # Clean trailing acreage from addr_lines if somehow placed there
        if taxacres is None and addr_lines and re.match(r"^\d+(?:\.\d+)?$", addr_lines[-1]):
            taxacres = float(addr_lines.pop())

        # Also check the raw block for situs after (PHYSICAL LOCATION)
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
                        # Sometimes situs is on the line after Solor (Total $0 <situs>)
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
            "tax_amount": tax_total if tax_total is not None else tax_real,
            "exemptions": sorted(set(exemptions)) if exemptions else [],
        })

    # Recompute check totals
    tot_land = sum(r["land_value"] or 0 for r in records)
    tot_bldg = sum(r["building_value"] or 0 for r in records)
    tot_val = sum(r["total_value"] or 0 for r in records)
    tot_exempt = sum(r["exempt_value"] or 0 for r in records)
    tot_net = sum(r["net_value"] or 0 for r in records)
    tot_tax = round(sum(r["tax_amount"] or 0 for r in records), 2)
    tot_acres = round(sum(r["taxacres"] or 0 for r in records), 2)
    by_map = dict(sorted(Counter(r["map"] for r in records).items()))

    summary = {
        "count": len(records),
        "by_map": by_map,
        "sum_land_value": tot_land,
        "sum_building_value": tot_bldg,
        "sum_total_value": tot_val,
        "sum_exempt_value": tot_exempt,
        "sum_net_value": tot_net,
        "sum_tax_amount": tot_tax,
        "sum_taxacres": tot_acres,
        "expected_from_pdf": {
            "total_land_value": 10288380,
            "total_building_value": 10799180,
            "total_value": 21087560,
            "total_exempt_amount": 1184530,
            "total_net_value": 19903030,
            "total_tax": 240838.52,
        },
    }
    return records, summary


def main():
    text = extract_text()
    records, summary = parse_valuation_book(text)
    out = {"summary": summary, "records": records}
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(summary, indent=2))
    # Show anomalies (01-99, 05-*, *-99, missing acres, etc.)
    print("\nSpecial IDs (-99, map 5, or missing acres):")
    for r in records:
        if r["raw_id"].endswith("-99") or r["map"] == "5" or r["taxacres"] is None:
            print(f"  {r['raw_id']:14s} ac={r['taxacres']} val={r['total_value']} owner={r['owner']}")
    print("\nLargest 10 parcels by taxacres:")
    for r in sorted(records, key=lambda x: x["taxacres"] or 0, reverse=True)[:10]:
        print(f"  {r['raw_id']:14s} map={r['map']} lot={r['lot']:10s} ac={r['taxacres']:>9} val={r['total_value']:>9} owner={r['owner']}")


if __name__ == "__main__":
    main()
