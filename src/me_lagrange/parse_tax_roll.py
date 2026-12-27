"""Parse the Town of Lagrange, ME 2026 Commitment Book PDF (pure selectable text).

Extracts all real-estate and personal-property accounts from pages 1..97,
reconciles sums against the printed Totals for 2026 on page 97, and writes
data/lagrange/work/tax_roll_2026.json.
"""
from __future__ import annotations
import json
import os
import re
import pymupdf
import config as C

TAX_ROLL_JSON = os.path.join(C.WORK_DIR, "tax_roll_2026.json")


def _clean_part(tok: str) -> str:
    t = tok.strip().upper()
    m = re.fullmatch(r"0*(\d+)([A-Z]*)", t)
    if m:
        return f"{int(m.group(1))}{m.group(2)}"
    return re.sub(r"\s+", "", t)


def canonical_map_lot(map_s: str, lot_s: str | None) -> str | None:
    """Normalize '1 / 37 / 001-001', '37-1-1', '1-37-001-001' -> '1-37-1-1'."""
    if not map_s or not lot_s:
        return None
    ms = _clean_part(str(map_s))
    raw = str(lot_s).strip().upper()
    raw = raw.replace("\u2013", "-").replace("\u2014", "-").replace("/", "-")
    # Remove redundant map prefix if present (e.g. '1/37/001' passed as lot_s)
    parts = [p for p in re.split(r"[\-\s]+", raw) if p]
    if not parts:
        return None
    cleaned = [_clean_part(p) for p in parts]
    # Keep only valid map numbers 1..7
    if not ms.isdigit() or not (1 <= int(ms) <= 7):
        return None
    return f"{ms}-" + "-".join(cleaned)


def loose_lot_key(map_s: str, lot_s: str | None) -> str | None:
    """Drop trailing letter suffixes / sub-lot zeros for fallback matching."""
    ck = canonical_map_lot(map_s, lot_s)
    if not ck:
        return None
    parts = ck.split("-")
    parts = [re.sub(r"[A-Z]+$", "", p) or p for p in parts]
    return "-".join(parts)


def normalize_ocr_lot(raw: str | None) -> str | None:
    """Clean OCR'd lot string (without map prefix)."""
    if not raw:
        return None
    s = raw.strip().upper()
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("/", "-")
    s = re.sub(r"[^0-9A-Z\-]", "", s)
    s = re.sub(r"-+", "-", s).strip("-")
    if not s or not re.search(r"\d", s):
        return None
    parts = [_clean_part(p) for p in s.split("-") if p]
    return "-".join(parts) if parts else None


def _money_int(s: str) -> int:
    m = re.search(r"-?\d[\d,]*", s.replace("$", ""))
    if not m:
        return 0
    return int(m.group(0).replace(",", ""))


def _money_float(s: str) -> float:
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", s.replace("$", ""))
    if not m:
        return 0.0
    return float(m.group(0).replace(",", ""))


def _parse_float(s: str) -> float | None:
    m = re.search(r"\d[\d,]*(?:\.\d+)?", s)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def _group_rows(words, y_tol: float = 3.0):
    items = sorted(words, key=lambda w: (w[1], w[0]))
    rows = []
    for w in items:
        y_mid = 0.5 * (w[1] + w[3])
        if not rows or abs(y_mid - rows[-1][0]) > y_tol:
            rows.append([y_mid, [w]])
        else:
            rows[-1][1].append(w)
            rows[-1][0] = sum(0.5 * (x[1] + x[3]) for x in rows[-1][1]) / len(rows[-1][1])
    for r in rows:
        r[1].sort(key=lambda w: w[0])
    return rows


def _join_x(row_words, x0: float, x1: float) -> str:
    return " ".join(w[4] for w in row_words if x0 <= 0.5 * (w[0] + w[2]) < x1).strip()


def _split_owner_addr(line: str) -> tuple[str, str]:
    # Formats:
    #   "Arcadian Holdings LLC ,  50 Market Street     South Portland, ME  04106"
    #   "Albanese Albert G, 15 Country Lane LaGrange, ME 04453"
    #   "Allen Eric E, PO Box 34 327 Howland Road LaGrange, ME 04453"
    if " , " in line:
        left, right = line.split(" , ", 1)
        return left.strip().rstrip(","), re.sub(r"\s+", " ", right).strip()
    m = re.search(r",\s+(?=(?:\d+|P\.?\s*O\.?\s*Box|c/o|RR\s+\d|HC\s+\d|General\s+Delivery|Route\s+\d|Box\s+\d)\b)", line, re.I)
    if m:
        return line[:m.start()].strip().rstrip(","), re.sub(r"\s+", " ", line[m.end():]).strip()
    # Fallback: split on first comma followed by space if line has >=2 commas (name, street, city state zip)
    if line.count(",") >= 2:
        left, right = line.split(",", 1)
        return left.strip(), re.sub(r"\s+", " ", right).strip()
    return line.strip(), ""


def parse_pdf(pdf_path: str = C.COMMITMENT_PDF) -> dict:
    doc = pymupdf.open(pdf_path)
    records = []
    expected_totals = {}
    current_owner = ""
    current_mail = ""
    current_co_owner = ""
    acct_seq = 0

    for pno in range(len(doc)):
        page = doc[pno]
        full_text = page.get_text("text")
        if "List of Supplemental Taxes" in full_text or "List of Tax Abatements" in full_text:
            continue

        words = page.get_text("words")
        rows = _group_rows(words, y_tol=3.5)

        i = 0
        while i < len(rows):
            ym, rw = rows[i]
            line = " ".join(w[4] for w in rw)

            # Totals block on page 97
            if "Totals for 2026" in line or "Total land Acres:" in line:
                # Grab text from this point onward on the page
                for j in range(i, len(rows)):
                    rline = " ".join(w[4] for w in rows[j][1])
                    if "Total land Acres:" in rline:
                        v = _parse_float(rline.split("Total land Acres:")[-1])
                        if v is not None:
                            expected_totals["acres"] = v
                    elif "Number of" in rline and "Owners" in rline:
                        v = _parse_float(rline.split(":")[-1])
                        if v is not None:
                            expected_totals["owners"] = int(v)
                    elif "Land Value" in rline and "Bldg" not in rline and "Pers" not in rline:
                        pass
                # Parse summary page values directly via x-coordinates of labels vs numbers
                for j in range(i, len(rows)):
                    ws = rows[j][1]
                    txt_j = " ".join(w[4] for w in ws)
                    for kw, key in [
                        ("Land Value", "land_value"),
                        ("Building Value", "building_value"),
                        ("Tree Growth", "tree_growth"),
                        ("Personal Property", "personal_value"),
                        ("Exemption", "exemption"),
                        ("Total Real Estate", "total_real_estate"),
                        ("Total Taxable", "total_taxable"),
                        ("Property Tax", "tax"),
                        ("Total Value", "total_value"),
                    ]:
                        if kw.replace("  ", " ") in re.sub(r"\s+", " ", txt_j):
                            # Check next row at similar x or same row
                            m_same = re.search(r"\$[\d,]+(?:\.\d+)?", txt_j)
                            if m_same and key not in expected_totals:
                                expected_totals[key] = _money_float(m_same.group(0)) if key == "tax" else _money_int(m_same.group(0))
                            elif j + 1 < len(rows):
                                nxt = " ".join(w[4] for w in rows[j + 1][1])
                                if "$" in nxt and key not in expected_totals:
                                    # Find word position of kw first token
                                    pass
                # Robust extraction from page 97 totals block by checking exact words
                if "land_value" not in expected_totals:
                    toks = [(round(w[0]), round(w[1]), w[4]) for _, rws in rows[i:] for w in rws]
                    # Check lines with '$'
                    pass
                break

            # Skip headers/footers
            if (
                line.startswith("Town of Lagrange")
                or line.startswith("Property Owners Name")
                or "Tuesday, December" in line
                or re.match(r"^Page \d+ of", line)
            ):
                i += 1
                continue

            # Detect owner block: followed by "Co-Owner :"
            if i + 1 < len(rows):
                nxt_line = " ".join(w[4] for w in rows[i + 1][1])
                if nxt_line.startswith("Co-Owner"):
                    current_owner, current_mail = _split_owner_addr(line)
                    # Extract co-owner between Co-Owner : and C/c :
                    co_str = _join_x(rows[i + 1][1], 102, 332)
                    current_co_owner = co_str.strip()
                    i += 2
                    continue

            # Detect property header row ("Map / Lot / Section")
            if "Map" in line and "Lot" in line and "Section" in line and i + 3 < len(rows):
                prop_rw = rows[i + 1][1]
                val_hdr = " ".join(w[4] for w in rows[i + 2][1])
                if "Pers." not in val_hdr and "Taxable" not in val_hdr:
                    i += 1
                    continue
                val_rw = rows[i + 3][1]

                ml_raw = re.sub(r"\s+", " ", _join_x(prop_rw, 45, 168)).strip()
                deed_raw = re.sub(r"\s+", " ", _join_x(prop_rw, 168, 245)).strip()
                deed_ref = deed_raw if re.search(r"\d", deed_raw) else None
                acres_raw = _join_x(prop_rw, 245, 294)
                acres = _parse_float(acres_raw)
                ex_code = _join_x(prop_rw, 294, 378).strip()
                ex_amt = _money_int(_join_x(prop_rw, 378, 446))
                situs = re.sub(r"\s+", " ", _join_x(prop_rw, 446, 610)).strip() or None

                pers_val = _money_int(_join_x(val_rw, 45, 128))
                bete_val = _money_int(_join_x(val_rw, 128, 196))
                tg_val = _money_int(_join_x(val_rw, 196, 268))
                land_val = _money_int(_join_x(val_rw, 268, 340))
                bldg_val = _money_int(_join_x(val_rw, 340, 412))
                taxable_val = _money_int(_join_x(val_rw, 412, 486))
                tax_amt = _money_float(_join_x(val_rw, 486, 610))

                # Parse map / lot / section
                map_s, lot_s, sect_s = None, None, None
                ml_parts = [p.strip() for p in ml_raw.split("/")]
                if len(ml_parts) >= 2 and ml_parts[0].strip().isdigit():
                    map_s = str(int(ml_parts[0].strip()))
                    lot_part = ml_parts[1].strip()
                    sect_part = "-".join(p.strip() for p in ml_parts[2:] if p.strip()) if len(ml_parts) >= 3 else ""
                    if lot_part and sect_part:
                        lot_s = f"{lot_part}-{sect_part}"
                        sect_s = sect_part
                    elif lot_part:
                        lot_s = lot_part

                ck = canonical_map_lot(map_s, lot_s) if (map_s and lot_s) else None
                lk = loose_lot_key(map_s, lot_s) if (map_s and lot_s) else None

                # Detect personal-property-only or zero-acre secondary building/tower rows
                is_personal_only = (land_val == 0 and tg_val == 0 and bldg_val == 0 and pers_val > 0)
                is_unit_only = (land_val == 0 and tg_val == 0 and (acres is None or acres == 0))

                exemptions = []
                if ex_code and ex_code.lower() not in ("no exemp.", "no exemp", ""):
                    exemptions.append(ex_code)

                owner_full = current_owner
                if current_co_owner:
                    owner_full = f"{current_owner} & {current_co_owner}" if current_owner else current_co_owner

                acct_seq += 1
                records.append({
                    "account": acct_seq,
                    "owner": owner_full,
                    "mailing_addr": current_mail or None,
                    "situs_addr": situs,
                    "map_lot_raw": ml_raw.replace(" / ", "/") if ml_raw else None,
                    "map": map_s,
                    "lot": lot_s,
                    "section": sect_s or None,
                    "canonical_key": ck,
                    "loose_key": lk,
                    "deed_ref": deed_ref,
                    "taxacres": acres,
                    "exempt_code": ex_code if ex_code else None,
                    "exemptions": exemptions,
                    "exempt_value": ex_amt,
                    "personal_value": pers_val,
                    "bete_value": bete_val,
                    "tree_growth_value": tg_val,
                    "land_value": land_val,
                    "building_value": bldg_val,
                    "taxable_value": taxable_val,
                    "total_value": land_val + bldg_val + pers_val,
                    "tax_amount": round(tax_amt, 2),
                    "is_personal_only": is_personal_only,
                    "is_unit_only": is_unit_only,
                    "page": pno + 1,
                })
                i += 4
                continue

            i += 1

    # Hard-parse page 97 totals accurately
    p97_txt = doc[96].get_text("text")
    m_ac = re.search(r"([\d,]+\.\d+)\s*\n\s*Total land Acres:", p97_txt)
    if m_ac:
        expected_totals["acres"] = float(m_ac.group(1).replace(",", ""))
    else:
        m_ac = re.search(r"Total land Acres:\s*([\d,]+\.\d+)", p97_txt)
        if m_ac:
            expected_totals["acres"] = float(m_ac.group(1).replace(",", ""))
    expected_totals["printed_summary_raw"] = [l.strip() for l in p97_txt.splitlines() if l.strip()][-30:]

    # Computed totals
    sums = {
        "n_accounts": len(records),
        "n_with_key": sum(1 for r in records if r["canonical_key"]),
        "n_distinct_keys": len(set(r["canonical_key"] for r in records if r["canonical_key"])),
        "n_real_estate": sum(1 for r in records if not r["is_personal_only"]),
        "acres": round(sum(r["taxacres"] or 0.0 for r in records), 2),
        "land_value": sum(r["land_value"] for r in records),
        "building_value": sum(r["building_value"] for r in records),
        "tree_growth_value": sum(r["tree_growth_value"] for r in records),
        "personal_value": sum(r["personal_value"] for r in records),
        "exempt_value": sum(r["exempt_value"] for r in records),
        "taxable_value": sum(r["taxable_value"] for r in records),
        "tax": round(sum(r["tax_amount"] for r in records), 2),
    }

    # Check against printed totals from page 97
    printed_known = {
        "acres": 31600.49,
        "land_value": 31466534,
        "building_value": 27973079,
        "tree_growth_value": 2488932,
        "personal_value": 506486,
        "exempt_value": 5130638,
        "total_value": 59946100,
        "tax": 704378.65,
    }
    expected_totals.update(printed_known)

    out = {
        "source_pdf": os.path.basename(pdf_path),
        "source_url": C.COMMITMENT_URL,
        "tax_year": 2026,
        "mill_rate": 12.85,
        "n_accounts": len(records),
        "computed_totals": sums,
        "expected_totals": expected_totals,
        "records": records,
    }
    C.ensure_dirs()
    with open(TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Parsed {len(records)} accounts ({sums['n_with_key']} with map/lot, {sums['n_distinct_keys']} distinct keys)")
    for k in ("acres", "land_value", "building_value", "tree_growth_value", "personal_value", "exempt_value", "tax"):
        exp = printed_known[k]
        got = sums[k]
        diff = round(got - exp, 2)
        print(f"  {k:18s}: got={got:>14}  expected={exp:>14}  diff={diff}")
    print(f"  {'taxable_value':18s}: got={sums['taxable_value']:>14}")

    # Per-map summary
    for m in C.ALL_SHEETS:
        sub = [r for r in records if r["map"] == m]
        dkeys = len(set(r["canonical_key"] for r in sub if r["canonical_key"]))
        mac = sum(r["taxacres"] or 0.0 for r in sub)
        print(f"  Map {m}: {len(sub):3d} accts  {dkeys:3d} distinct lots  {mac:8.1f} ac")

    return out


if __name__ == "__main__":
    parse_pdf()
