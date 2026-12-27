"""Parse Palmyra, ME 2026 Real Estate Commitment Book (M&L, TRIO PDF)
and Tree Growth Breakdown PDF into structured JSON.
"""
from __future__ import annotations

import json
import re
import subprocess

import config as C

# Example first line of a record:
#       4 WHITMAN, SCOTT D &                   12,990                 0               0          12,990        151.98
_REC_HEAD_RE = re.compile(
    r"^\s{0,10}(\d{1,5})\s+"
    r"(.+?)\s{2,}"
    r"([\d,]+)\s+"
    r"([\d,]+)\s+"
    r"([\d,]+)\s+"
    r"([\d,]+)\s+"
    r"([\d,]+\.\d{2})\s*$"
)
_ACRES_RE = re.compile(r"Acres\s+([\d,]+\.\d+)")
_EXEMPT_RE = re.compile(r"Acres\s+[\d,]+\.\d+\s+(\d{2}\s+[A-Z0-9 /'\-()]+?)(?:\s{2,}|$)")
_MBL_RE = re.compile(r"^\s*(\d{3}-\d{3}(?:-[0-9A-Za-z]+)*(?:\s+[A-Z0-9]{1,3}|[A-Z]{1,2})?)\s*$")
_CSZ_RE = re.compile(r"^\s*([A-Za-z .'\-]+?)\s+([A-Z]{2})\s+(\d{5}(?:[- ]\d{4})?)\s*$")
_BP_TOKEN_RE = re.compile(r"B(\d+)\s*P([0-9A-Za-z\-]+)", re.I)
_DATE_RE = re.compile(r"\b(\d{2})/(\d{2})/(\d{2,4})\b")
_FINAL_RE = re.compile(
    r"Final Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})"
)
_PAGE_TOTAL_RE = re.compile(
    r"Page Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})"
)

# Tree Growth PDF patterns
_TG_HEAD_RE = re.compile(r"^\s*(\d{1,5})\s+(.+?)\s{2,}(\d{3}-\d{3}(?:-[0-9A-Za-z]+)*)\s*$")
_TG_VALS_RE = re.compile(
    r"^\s*([\d,]+\.\d{2})\s+([\d,]+\.\d{2})\s+([\d,]+\.\d{2})\s+([\d,]+\.\d{2})\s+"
    r"([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s*$"
)
_TG_TOTAL_RE = re.compile(
    r"^Total\s+([\d,]+\.\d{2})\s+([\d,]+\.\d{2})\s+([\d,]+\.\d{2})\s+([\d,]+\.\d{2})\s+"
    r"([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s*$"
)


def _to_int(s: str) -> int:
    return int(s.replace(",", ""))


def _to_float(s: str) -> float:
    return float(s.replace(",", ""))


def _parse_block(lines: list[str]) -> dict | None:
    if not lines:
        return None
    head = lines[0]
    m = _REC_HEAD_RE.match(head)
    if not m:
        return None
    acct = int(m.group(1))
    owner = m.group(2).strip()
    land_val = _to_int(m.group(3))
    bldg_val = _to_int(m.group(4))
    exempt_val = _to_int(m.group(5))
    net_assess = _to_int(m.group(6))
    tax_amt = _to_float(m.group(7))

    # Right column (exemption labels) typically begins around column 60+; detect from "Acres" or "Exemption"
    acres = None
    exempt_parts: list[str] = []
    exempt_col = None
    left_lines: list[str] = []

    for ln in lines[1:]:
        ln_r = ln.rstrip()
        if not ln_r.strip():
            continue
        if "Page Totals:" in ln_r or "Subtotals:" in ln_r or "Final Totals:" in ln_r:
            break
        if ln_r.strip().startswith("Land ") and "Building" in ln_r:
            break
        am = _ACRES_RE.search(ln_r)
        if am:
            acres = _to_float(am.group(1))
            em = _EXEMPT_RE.search(ln_r)
            if em:
                exempt_parts.append(em.group(1).strip())
                exempt_col = em.start(1)
            left_part = ln_r[: am.start()].strip()
            if left_part:
                left_lines.append(left_part)
            continue
        # Handle continuation exemption lines in the right column (e.g. "10 All other veterans (or" / "Widow)")
        if exempt_col is not None and len(ln_r) > exempt_col - 6:
            # Check if there is a wide gap separating left and right columns, or line starts past column 55
            stripped_lead = len(ln_r) - len(ln_r.lstrip())
            if stripped_lead >= max(50, exempt_col - 8):
                exempt_parts.append(ln_r.strip())
                continue
            gap_m = re.search(r"\s{6,}(\d{2}\s+[A-Za-z].*|[A-Za-z][^\t]{0,40})$", ln_r)
            if gap_m and gap_m.start(1) >= max(50, exempt_col - 8):
                exempt_parts.append(gap_m.group(1).strip())
                left_part = ln_r[: gap_m.start(1)].strip()
                if left_part:
                    left_lines.append(left_part)
                continue
        # Standalone right-column exemption code even if acres line didn't have one
        if len(ln_r) - len(ln_r.lstrip()) >= 55 and re.match(r"^\s*\d{2}\s+[A-Za-z]", ln_r):
            exempt_parts.append(ln_r.strip())
            exempt_col = len(ln_r) - len(ln_r.lstrip())
            continue
        left_lines.append(ln_r.strip())

    exempt_code = "; ".join(exempt_parts) if exempt_parts else None

    # Identify map-lot line (usually near end of left_lines)
    mbl = None
    mbl_idx = None
    for i in range(len(left_lines) - 1, -1, -1):
        mm = _MBL_RE.match(left_lines[i])
        if mm:
            mbl = mm.group(1).strip()
            mbl_idx = i
            break

    situs = None
    addr_lines: list[str] = []
    after_mbl: list[str] = []
    if mbl_idx is not None:
        before_mbl = [x for x in left_lines[:mbl_idx] if x.strip()]
        after_mbl = [x.strip() for x in left_lines[mbl_idx + 1 :] if x.strip()]
        if before_mbl and not _CSZ_RE.match(before_mbl[-1]):
            situs = before_mbl[-1].strip()
            addr_lines = [x.strip() for x in before_mbl[:-1]]
        else:
            addr_lines = [x.strip() for x in before_mbl]
    else:
        addr_lines = [x.strip() for x in left_lines]

    deed_ref = book = page = sale_date = None
    if after_mbl:
        deed_ref = " ".join(after_mbl).strip()
        mb = _BP_TOKEN_RE.search(deed_ref)
        if mb:
            book, page = mb.group(1), mb.group(2)
        md = _DATE_RE.search(deed_ref)
        if md:
            mm_, dd_, yy_ = md.group(1), md.group(2), md.group(3)
            if len(yy_) == 2:
                yy_ = ("20" if int(yy_) <= 30 else "19") + yy_
            sale_date = f"{mm_}/{dd_}/{yy_}"

    # Split addr_lines into optional co-owner + street + city/state/zip
    co_owner_parts: list[str] = []
    street_parts: list[str] = []
    mailing_city = mailing_state = mailing_zip = None
    csz_idx = None
    for i in range(len(addr_lines) - 1, -1, -1):
        cm = _CSZ_RE.match(addr_lines[i])
        if cm:
            mailing_city = cm.group(1).strip()
            mailing_state = cm.group(2).strip()
            mailing_zip = cm.group(3).strip().replace(" ", "-")
            csz_idx = i
            break
    head_addr = addr_lines[:csz_idx] if csz_idx is not None else addr_lines
    if head_addr:
        # Walk leading non-address lines (no digit, not PO BOX/C/O) as co-owner/trust continuation
        i = 0
        while (
            i < len(head_addr) - 1
            and not re.search(r"\d", head_addr[i])
            and not re.match(r"^(PO\s*BOX|P\.O\.\s*BOX|RR\s|HC\s)", head_addr[i].upper())
        ):
            co_owner_parts.append(head_addr[i])
            i += 1
        street_parts = head_addr[i:]

    co_owner = " ".join(co_owner_parts) if co_owner_parts else None
    mailing_street = ", ".join(street_parts) if street_parts else None

    mailing_full = None
    if mailing_street and mailing_city:
        mailing_full = f"{mailing_street}, {mailing_city}, {mailing_state} {mailing_zip}"
    elif mailing_city:
        mailing_full = f"{mailing_city}, {mailing_state} {mailing_zip}"
    elif mailing_street:
        mailing_full = mailing_street

    return {
        "account": acct,
        "owner": owner,
        "co_owner": co_owner,
        "mailing_addr": mailing_full,
        "mailing_city": mailing_city,
        "mailing_state": mailing_state,
        "mailing_zip": mailing_zip,
        "situs_addr": situs,
        "map_lot": mbl,
        "acres": acres,
        "land_value": land_val,
        "building_value": bldg_val,
        "exempt_value": exempt_val,
        "exempt_code": exempt_code,
        "net_assess": net_assess,
        "total_value": land_val + bldg_val,
        "tax_2026": tax_amt,
        "deed_ref": deed_ref,
        "book": book,
        "page": page,
        "sale_date": sale_date,
    }


def _parse_tree_growth() -> tuple[dict[str, dict], dict | None, dict]:
    txt = subprocess.check_output(
        ["pdftotext", "-layout", C.TREE_GROWTH_PDF, "-"],
        text=True,
        errors="replace",
    )
    tg_by_acct: dict[str, dict] = {}
    pdf_totals = None
    cur_acct = None
    for ln in txt.splitlines():
        tm = _TG_TOTAL_RE.match(ln.strip())
        if tm:
            pdf_totals = {
                "softwood_acres": _to_float(tm.group(1)),
                "mixedwood_acres": _to_float(tm.group(2)),
                "hardwood_acres": _to_float(tm.group(3)),
                "other_acres": _to_float(tm.group(4)),
                "softwood_val": _to_int(tm.group(5)),
                "mixedwood_val": _to_int(tm.group(6)),
                "hardwood_val": _to_int(tm.group(7)),
                "other_val": _to_int(tm.group(8)),
            }
            continue
        hm = _TG_HEAD_RE.match(ln)
        if hm:
            cur_acct = hm.group(1)
            continue
        if cur_acct is not None:
            vm = _TG_VALS_RE.match(ln)
            if vm:
                prev = tg_by_acct.setdefault(
                    cur_acct,
                    {
                        "softwood_acres": 0.0,
                        "mixedwood_acres": 0.0,
                        "hardwood_acres": 0.0,
                        "other_acres": 0.0,
                    },
                )
                prev["softwood_acres"] = round(prev["softwood_acres"] + _to_float(vm.group(1)), 2)
                prev["mixedwood_acres"] = round(prev["mixedwood_acres"] + _to_float(vm.group(2)), 2)
                prev["hardwood_acres"] = round(prev["hardwood_acres"] + _to_float(vm.group(3)), 2)
                prev["other_acres"] = round(prev["other_acres"] + _to_float(vm.group(4)), 2)
                cur_acct = None
    parsed = {
        "count": len(tg_by_acct),
        "softwood_acres": round(sum(v["softwood_acres"] for v in tg_by_acct.values()), 2),
        "mixedwood_acres": round(sum(v["mixedwood_acres"] for v in tg_by_acct.values()), 2),
        "hardwood_acres": round(sum(v["hardwood_acres"] for v in tg_by_acct.values()), 2),
        "other_acres": round(sum(v["other_acres"] for v in tg_by_acct.values()), 2),
    }
    return tg_by_acct, pdf_totals, parsed


def run() -> dict:
    C.ensure_dirs()
    txt = subprocess.check_output(
        ["pdftotext", "-layout", C.COMMITMENT_ML_PDF, "-"],
        text=True,
        errors="replace",
    )
    pages = txt.split("\f")
    records: list[dict] = []
    final_totals = None
    page_mismatches: list[dict] = []

    for pnum, page in enumerate(pages, 1):
        if not page.strip():
            continue
        fm = _FINAL_RE.search(page)
        if fm:
            final_totals = {
                "land": _to_int(fm.group(1)),
                "building": _to_int(fm.group(2)),
                "exempt": _to_int(fm.group(3)),
                "net_assess": _to_int(fm.group(4)),
                "tax": _to_float(fm.group(5)),
            }
        pm = _PAGE_TOTAL_RE.search(page)
        page_pdf = (
            {
                "land": _to_int(pm.group(1)),
                "building": _to_int(pm.group(2)),
                "exempt": _to_int(pm.group(3)),
                "net_assess": _to_int(pm.group(4)),
                "tax": _to_float(pm.group(5)),
            }
            if pm
            else None
        )
        raw_lines = page.splitlines()
        start = 0
        for idx, ln in enumerate(raw_lines):
            if "Account Name & Address" in ln:
                start = idx + 1
                break
        page_recs: list[dict] = []
        block: list[str] = []
        for ln in raw_lines[start:]:
            if "Page Totals:" in ln or "Subtotals:" in ln or "Final Totals:" in ln:
                if block:
                    rec = _parse_block(block)
                    if rec:
                        page_recs.append(rec)
                    block = []
                break
            if _REC_HEAD_RE.match(ln):
                if block:
                    rec = _parse_block(block)
                    if rec:
                        page_recs.append(rec)
                block = [ln]
            elif block:
                block.append(ln)
        if block:
            rec = _parse_block(block)
            if rec:
                page_recs.append(rec)
        if page_pdf is not None:
            p_land = sum(r["land_value"] for r in page_recs)
            p_bldg = sum(r["building_value"] for r in page_recs)
            p_ex = sum(r["exempt_value"] for r in page_recs)
            p_net = sum(r["net_assess"] for r in page_recs)
            p_tax = round(sum(r["tax_2026"] for r in page_recs), 2)
            if (
                p_land != page_pdf["land"]
                or p_bldg != page_pdf["building"]
                or p_ex != page_pdf["exempt"]
                or p_net != page_pdf["net_assess"]
                or abs(p_tax - page_pdf["tax"]) >= 0.01
            ):
                page_mismatches.append(
                    {
                        "page": pnum,
                        "pdf": page_pdf,
                        "parsed": {
                            "n": len(page_recs),
                            "land": p_land,
                            "building": p_bldg,
                            "exempt": p_ex,
                            "net_assess": p_net,
                            "tax": p_tax,
                        },
                    }
                )
        records.extend(page_recs)

    tg_by_acct, tg_pdf_totals, tg_parsed = _parse_tree_growth()
    for r in records:
        tg = tg_by_acct.get(str(r["account"]))
        r["softwood_acres"] = tg["softwood_acres"] if tg else None
        r["mixedwood_acres"] = tg["mixedwood_acres"] if tg else None
        r["hardwood_acres"] = tg["hardwood_acres"] if tg else None
        r["other_acres"] = tg["other_acres"] if tg else None

    sums = {
        "count": len(records),
        "land": sum(r["land_value"] for r in records),
        "building": sum(r["building_value"] for r in records),
        "exempt": sum(r["exempt_value"] for r in records),
        "net_assess": sum(r["net_assess"] for r in records),
        "tax": round(sum(r["tax_2026"] for r in records), 2),
        "with_mbl": sum(1 for r in records if r["map_lot"]),
        "with_acres": sum(1 for r in records if r["acres"] is not None),
        "with_mailing": sum(1 for r in records if r["mailing_addr"]),
        "with_situs": sum(1 for r in records if r["situs_addr"]),
        "with_deed": sum(1 for r in records if r["deed_ref"]),
        "with_tree_growth": sum(1 for r in records if r["softwood_acres"] is not None),
    }

    by_account = {str(r["account"]): r for r in records}
    by_mbl: dict[str, list[dict]] = {}
    for r in records:
        if r["map_lot"]:
            by_mbl.setdefault(r["map_lot"], []).append(r)

    out = {
        "tax_year": C.TAX_YEAR,
        "mill_rate": C.MILL_RATE,
        "source_pdf": C.COMMITMENT_ML_PDF,
        "source_url": C.COMMITMENT_ML_URL,
        "tree_growth_source_url": C.TREE_GROWTH_URL,
        "final_totals_pdf": final_totals,
        "parsed_totals": sums,
        "page_mismatch_count": len(page_mismatches),
        "page_mismatches": page_mismatches[:20],
        "totals_match": (
            final_totals is not None
            and sums["land"] == final_totals["land"]
            and sums["building"] == final_totals["building"]
            and sums["exempt"] == final_totals["exempt"]
            and sums["net_assess"] == final_totals["net_assess"]
            and abs(sums["tax"] - final_totals["tax"]) < 0.01
        ),
        "tree_growth_pdf_totals": tg_pdf_totals,
        "tree_growth_parsed": tg_parsed,
        "tree_growth_match": (
            tg_pdf_totals is not None
            and abs(tg_parsed["softwood_acres"] - tg_pdf_totals["softwood_acres"]) < 0.02
            and abs(tg_parsed["mixedwood_acres"] - tg_pdf_totals["mixedwood_acres"]) < 0.02
            and abs(tg_parsed["hardwood_acres"] - tg_pdf_totals["hardwood_acres"]) < 0.02
            and abs(tg_parsed["other_acres"] - tg_pdf_totals["other_acres"]) < 0.02
        ),
        "by_account": by_account,
        "records": records,
    }
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)

    print("PDF Final Totals:", final_totals)
    print("Parsed Totals:   ", sums)
    print("Exact match?     ", out["totals_match"], "| page mismatches:", len(page_mismatches))
    print("Tree Growth PDF: ", tg_pdf_totals)
    print("Tree Growth got: ", tg_parsed, "| match?", out["tree_growth_match"])
    print("Duplicate accounts:", len(records) - len(by_account))
    print("Unique MBLs:       ", len(by_mbl))
    return out


if __name__ == "__main__":
    run()
