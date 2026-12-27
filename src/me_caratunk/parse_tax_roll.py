"""Parse Caratunk 2025 Real Estate Commitment Book (.xls) into normalized JSON."""
from __future__ import annotations

import json
import re

import xlrd

import config as C


def _clean(val) -> str | None:
    if val is None:
        return None
    if isinstance(val, float) and val.is_integer():
        s = str(int(val))
    else:
        s = str(val)
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


def _to_float(val) -> float | None:
    s = _clean(val)
    if s is None:
        return None
    try:
        return float(s.replace(",", "").replace("$", ""))
    except ValueError:
        return None


def _to_int_round(val) -> int | None:
    f = _to_float(val)
    if f is None:
        return None
    return int(round(f))


def norm_mls_key(s: str | None) -> str:
    return re.sub(r"\s+", "", s or "").upper()


def _format_owner(row: dict) -> str | None:
    parts = [
        _clean(row.get("FirstName")),
        _clean(row.get("MI")),
        _clean(row.get("LastName")),
        _clean(row.get("Suffix")),
    ]
    joined = " ".join(p for p in parts if p)
    return re.sub(r"\s+", " ", joined).strip() or None


def _format_co_owner(row: dict) -> str | None:
    parts = [_clean(row.get("CoOwnerFirstName")), _clean(row.get("CoOwnerLastName"))]
    joined = " ".join(p for p in parts if p)
    return re.sub(r"\s+", " ", joined).strip() or None


def _format_mailing(row: dict) -> str | None:
    care_of = _clean(row.get("C/c"))
    st1 = _clean(row.get("Street"))
    st2 = _clean(row.get("Street2"))
    city = _clean(row.get("City"))
    state = _clean(row.get("State"))
    zip_code = _clean(row.get("Zip"))

    lines = []
    if care_of:
        if care_of.lower().startswith(("c/o", "attn")):
            lines.append(care_of)
        else:
            lines.append(f"c/o {care_of}")
    if st1:
        lines.append(st1)
    if st2:
        lines.append(st2)
    csz = ""
    if city and state:
        csz = f"{city}, {state}"
    elif city or state:
        csz = city or state or ""
    if zip_code:
        csz = f"{csz} {zip_code}".strip()
    if csz:
        lines.append(csz)
    return ", ".join(lines) if lines else None


def _canonical_mbl_from_text64(t64: str | None) -> str | None:
    """Convert simple `Map/Lot`, `Map/Sub/Lot`, or `Map/Lot/Sub` Text64 strings to NNN-NNN-NNN
    when unambiguous (for matching unattributed KMZ MapBkLot values like 003-040-000 or 004-001-01A).
    """
    if not t64:
        return None
    s = norm_mls_key(t64)
    # 3-part like 4/1/1A -> 004-001-01A
    m3 = re.fullmatch(r"(\d+)/(\d+)/([0-9A-Za-z]+)", s)
    if m3:
        p1, p2, p3 = m3.group(1), m3.group(2), m3.group(3)
        return f"{int(p1):03d}-{int(p2):03d}-{p3.zfill(3)}"
    # 2-part like 3/40 -> 003-040-000
    m2 = re.fullmatch(r"(\d+)/(\d+)", s)
    if m2:
        return f"{int(m2.group(1)):03d}-{int(m2.group(2)):03d}-000"
    return None


def run() -> dict:
    C.ensure_dirs()
    wb = xlrd.open_workbook(C.COMMITMENT_XLS)
    sh = wb.sheet_by_index(0)
    headers = [str(sh.cell_value(0, c)).strip() for c in range(sh.ncols)]

    records = []
    by_mls_key: dict[str, dict] = {}
    by_canonical_mbl: dict[str, list[dict]] = {}

    sum_land = 0.0
    sum_bldg = 0.0
    sum_pp = 0.0
    sum_exempt = 0.0
    sum_taxable = 0.0
    sum_taxes = 0.0
    formula_mismatches = 0

    for r in range(1, sh.nrows):
        raw = {headers[c]: sh.cell_value(r, c) for c in range(sh.ncols)}
        t64 = _clean(raw.get("Text64"))
        mls_key = norm_mls_key(t64)
        if not mls_key:
            continue

        land_f = _to_float(raw.get("LandValue")) or 0.0
        bldg_f = _to_float(raw.get("BldgValue")) or 0.0
        pp_f = _to_float(raw.get("Perprop")) or 0.0
        ex_f = _to_float(raw.get("ExemptionValue")) or 0.0
        taxable_f = _to_float(raw.get("TaxableValue")) or 0.0
        taxes_f = _to_float(raw.get("TownTaxes")) or 0.0

        if abs((land_f + bldg_f + pp_f - ex_f) - taxable_f) > 1.0:
            formula_mismatches += 1

        sum_land += land_f
        sum_bldg += bldg_f
        sum_pp += pp_f
        sum_exempt += ex_f
        sum_taxable += taxable_f
        sum_taxes += taxes_f

        ex_code = _clean(raw.get("ExemptionCode"))
        if ex_code and ex_code.lower() == "exemption code":
            ex_code = None

        book = _clean(raw.get("Book1"))
        page = _clean(raw.get("Page1"))
        deed_ref = f"B{book}P{page}" if (book and page) else None

        rec = {
            "row_num": r,
            "mls_raw": t64,
            "mls_key": mls_key,
            "canonical_mbl": _canonical_mbl_from_text64(t64),
            "map_xls": _clean(raw.get("Map")),
            "section_xls": _clean(raw.get("Section")),
            "lot_xls": _clean(raw.get("Lot")),
            "owner": _format_owner(raw),
            "co_owner": _format_co_owner(raw),
            "mailing_addr": _format_mailing(raw),
            "prop_location": _clean(raw.get("PropLocation")),
            "acres": _to_float(raw.get("Acres")),
            "land_value": int(round(land_f)),
            "building_value": int(round(bldg_f)),
            "personal_prop_value": int(round(pp_f)) if pp_f else 0,
            "exempt_value": int(round(ex_f)),
            "exempt_code": ex_code,
            "net_assess": int(round(taxable_f)),
            "gross_total_value": int(round(land_f + bldg_f + pp_f)),
            "tax_2025": round(taxes_f, 2),
            "book": book,
            "page": page,
            "deed_ref": deed_ref,
        }
        records.append(rec)
        if mls_key in by_mls_key:
            raise ValueError(f"Duplicate Text64 key in XLS: {mls_key}")
        by_mls_key[mls_key] = rec
        if rec["canonical_mbl"]:
            by_canonical_mbl.setdefault(rec["canonical_mbl"], []).append(rec)

    payload = {
        "source_url": C.COMMITMENT_XLS_URL,
        "tax_year": C.TAX_YEAR,
        "row_count": len(records),
        "formula_mismatches_gt1": formula_mismatches,
        "totals": {
            "land_value": round(sum_land, 2),
            "building_value": round(sum_bldg, 2),
            "personal_prop_value": round(sum_pp, 2),
            "exempt_value": round(sum_exempt, 2),
            "net_assess": round(sum_taxable, 2),
            "tax_2025": round(sum_taxes, 2),
        },
        "implied_mill_rate": round(1000.0 * sum_taxes / sum_taxable, 4) if sum_taxable else None,
        "by_mls_key": by_mls_key,
        "by_canonical_mbl": {k: v[0]["mls_key"] for k, v in by_canonical_mbl.items() if len(v) == 1},
    }
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(payload, f, indent=2)

    print(
        json.dumps(
            {
                "row_count": payload["row_count"],
                "formula_mismatches_gt1": formula_mismatches,
                "totals": payload["totals"],
                "implied_mill_rate": payload["implied_mill_rate"],
            },
            indent=2,
        )
    )
    return payload


if __name__ == "__main__":
    run()
