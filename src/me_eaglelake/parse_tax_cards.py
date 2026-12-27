"""Parse all 7 official Eagle Lake, ME TRIO Property Tax Card PDFs (A-E .. W-Z,
mostly printed 11/29/2021 and 3/07/2022) into tax_cards.json for owner/address/
zone/year-built enrichment and multi-lot account matching against KMZ acct=0 parcels.
"""
from __future__ import annotations

import json
import re
import subprocess
from collections import Counter

import config as C

_HDR_RE = re.compile(
    r"Map\s+Lot\s+(.*?)\s+Account\s+(\d+)\s+Location\s+(.*?)\s+Card\s+(\d+)\s+Of\s+(\d+)\s+(\d{1,2}/\d{2}/\d{4})"
)
_YR_ROW_RE = re.compile(
    r"\b(20\d{2})\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s*$"
)
_BP_RE = re.compile(r"B(\d+)\s*P([0-9A-Za-z\-]+)", re.I)
_STATE_ZIP_RE = re.compile(r"\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b|\b[A-Z]{2}\s+[A-Z]\d[A-Z]\s*\d[A-Z]\d\b")
_CANADA_ZIP_RE = re.compile(r"\b(?:NB|QC|PQ|ON|NS|PE|BC|AB|MB|SK)\b.*\d[A-Z]\d", re.I)
_ADDR_LINE_RE = re.compile(
    r"^(?:\d|P\.?\s*O\.?\s*BOX|PO\s+BOX|C/O|ATTN|RR\s+\d|HC\s+\d|RTE\s+\d|BOX\s+\d|SUITE\b|UNIT\b)",
    re.I,
)
_DEED_LINE_RE = re.compile(r"^B\d+P[0-9A-Za-z\-]+(?:\s+B\d+P[0-9A-Za-z\-]+)*$", re.I)
_SPACE_RE = re.compile(r"\s+")


def _clean(s: str | None) -> str | None:
    if not s:
        return None
    s = _SPACE_RE.sub(" ", s).strip()
    return s or None


def _to_int(s: str | None) -> int | None:
    if not s:
        return None
    try:
        return int(s.replace(",", "").strip())
    except ValueError:
        return None


def _to_float(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return float(s.replace(",", "").strip())
    except ValueError:
        return None


def _pad_lot(lot: str) -> str:
    lot = lot.strip().upper()
    m = re.match(r"^(\d+)(?:-?([A-Z]))?$", lot)
    if m:
        num = f"{int(m.group(1)):03d}"
        return f"{num}-{m.group(2)}" if m.group(2) else num
    m2 = re.match(r"^(\d+)-(\d+)(?:-?([A-Z]))?$", lot)
    if m2:
        base = f"{int(m2.group(1)):03d}-{int(m2.group(2))}"
        return f"{base}-{m2.group(3)}" if m2.group(3) else base
    return lot


def norm_mbl(raw: str) -> str:
    raw = raw.strip().upper()
    m = re.match(r"^0*(\d+)-(.+)$", raw)
    if not m:
        return raw
    return f"{int(m.group(1)):02d}-{_pad_lot(m.group(2))}"


def expand_mbls(raw: str) -> list[str]:
    """Expand multi-lot card Map Lot strings like '05-006,007,008,09' or
    '06-023 & 23-1' into canonical normalized 'MM-LLL[-S]' tokens sharing the
    first token's map number.
    """
    s = re.sub(r"\b(LEASE|LEAS|BLDG|ONLY)\b", "", raw.upper()).strip()
    s = re.sub(r"\s*[&/]\s*", ",", s)
    s = re.sub(r"--+", "-", s)
    tokens = [t.strip() for t in re.split(r"[,]+", s) if t.strip()]
    out: list[str] = []
    cur_map: int | None = None
    cur_lot_num: int | None = None
    for tok in tokens:
        if cur_map is None:
            m_full = re.match(r"^0*(\d+)-(.+)$", tok)
            if m_full:
                cur_map = int(m_full.group(1))
                lot_str = m_full.group(2)
                m_ln = re.match(r"^(\d+)", lot_str)
                cur_lot_num = int(m_ln.group(1)) if m_ln else None
                out.append(f"{cur_map:02d}-{_pad_lot(lot_str)}")
            else:
                out.append(tok)
        else:
            if cur_lot_num is not None and cur_lot_num >= 100 and re.fullmatch(r"\d{2}", tok):
                # e.g. '15-124/25' -> '15-124', '15-125'
                tok = str((cur_lot_num // 100) * 100 + int(tok))
            out.append(f"{cur_map:02d}-{_pad_lot(tok)}")
    return out


def _left_col(line: str, cutoff: int = 44) -> str:
    # Stop before mid-column TRIO markers if they appear earlier than cutoff
    chunk = line[:cutoff]
    for marker in ("Property Data", "Neighborhood", "Tree Growth", "1ST MORTGAGE", "2ND MORTGAGE", "Zone/Land", "Secondary Zone", "Topography", "Utilities", "Street", "TG PLAN", "Tif District", "Previous Owner", "Sale Date:", "Sale Data", "Inspection"):
        idx = chunk.find(marker)
        if idx != -1:
            chunk = chunk[:idx]
    return chunk.strip()


def _parse_owner_block(lines: list[str]) -> tuple[str | None, str | None, str | None, str | None]:
    """Extract (owner, co_owner, mailing_addr, deed_ref) from left column of page 1."""
    left_lines: list[str] = []
    for ln in lines[1:22]:
        if any(mk in ln[:44] for mk in ("Previous Owner", "Sale Date:", "Inspection Witnessed")):
            break
        val = _left_col(ln, cutoff=46)
        if not val:
            continue
        # Ignore stray numbered legend tokens
        if re.match(r"^\d\.", val):
            continue
        left_lines.append(val)

    deed_ref = None
    kept: list[str] = []
    for val in left_lines:
        if _DEED_LINE_RE.match(val) or (val.startswith("B") and re.search(r"B\d+P\d+", val, re.I) and len(val) < 42 and "," not in val):
            deed_ref = val if not deed_ref else f"{deed_ref} {val}"
            continue
        kept.append(val)

    if not kept:
        return None, None, None, _clean(deed_ref)

    owner = _clean(kept[0])
    co_owner_parts: list[str] = []
    addr_parts: list[str] = []
    in_addr = False
    for val in kept[1:]:
        if not in_addr and (
            _ADDR_LINE_RE.match(val)
            or _STATE_ZIP_RE.search(val)
            or _CANADA_ZIP_RE.search(val)
        ):
            in_addr = True
        if in_addr:
            addr_parts.append(val)
        else:
            # Avoid picking up deed refs that slipped past
            if re.search(r"B\d+P\d+", val, re.I):
                deed_ref = val if not deed_ref else f"{deed_ref} {val}"
            elif not co_owner_parts and len(addr_parts) == 0:
                co_owner_parts.append(val)
            else:
                addr_parts.append(val)

    co_owner = _clean("; ".join(co_owner_parts)) if co_owner_parts else None
    mailing_addr = _clean(", ".join(addr_parts)) if addr_parts else None
    # Strip trailing deed lines accidentally appended to address
    if mailing_addr and re.search(r"\bB\d+P\d+", mailing_addr):
        m = re.search(r",?\s*(B\d+P[0-9A-Za-z\- ]+)$", mailing_addr)
        if m:
            if not deed_ref:
                deed_ref = m.group(1).strip()
            mailing_addr = mailing_addr[: m.start()].strip().rstrip(",") or None
    return owner, co_owner, mailing_addr, _clean(deed_ref)


def _norm_date(s: str | None) -> str | None:
    if not s:
        return None
    m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", s)
    if not m:
        return s.strip()
    return f"{int(m.group(1)):02d}/{int(m.group(2)):02d}/{m.group(3)}"


def run() -> dict:
    C.ensure_dirs()
    by_account: dict[str, dict] = {}
    by_mbl_norm: dict[str, list[str]] = {}
    file_counts = Counter()

    for pdf_path, fn in zip(C.TAX_CARD_PATHS, C.TAX_CARD_FILES):
        txt = subprocess.check_output(["pdftotext", "-layout", pdf_path, "-"]).decode(
            "utf-8", errors="replace"
        )
        pages = txt.split("\x0c")
        for pg in pages:
            if not pg.strip():
                continue
            m = _HDR_RE.search(pg)
            if not m:
                continue
            mbl_raw, acct, loc, card_no, card_of, card_date = m.groups()
            is_front = "Property Data" in pg and "Assessment Record" in pg
            is_back = "Year Built" in pg or "Building Style" in pg

            rec = by_account.get(acct)
            if rec is None:
                rec = {
                    "tax_account": int(acct),
                    "map_lot_raw": _clean(mbl_raw),
                    "expanded_mbls": expand_mbls(mbl_raw),
                    "source_pdf": fn,
                    "card_date": _norm_date(card_date),
                    "situs_addr": _clean(loc),
                    "owner": None,
                    "co_owner": None,
                    "mailing_addr": None,
                    "deed_ref": None,
                    "book": None,
                    "page": None,
                    "neighborhood": None,
                    "zone": None,
                    "sale_date": None,
                    "sale_price": None,
                    "card_acres": None,
                    "card_year": None,
                    "card_land": None,
                    "card_building": None,
                    "card_exempt": None,
                    "card_total": None,
                    "year_built": None,
                    "year_remodeled": None,
                    "sqft_footprint": None,
                }
                by_account[acct] = rec
                file_counts[fn] += 1
                for em in rec["expanded_mbls"]:
                    lst = by_mbl_norm.setdefault(em, [])
                    if acct not in lst:
                        lst.append(acct)

            if is_front and card_no == "1" and rec["owner"] is None:
                lines = pg.splitlines()
                owner, co_owner, mailing_addr, deed_ref = _parse_owner_block(lines)
                rec["owner"] = owner
                rec["co_owner"] = co_owner
                rec["mailing_addr"] = mailing_addr
                rec["deed_ref"] = deed_ref
                if deed_ref:
                    mb = _BP_RE.search(deed_ref)
                    if mb:
                        rec["book"], rec["page"] = mb.group(1), mb.group(2)

                nb_m = re.search(r"Neighborhood\s+(.*?)\s{2,}Year\b", pg)
                if nb_m:
                    rec["neighborhood"] = _clean(nb_m.group(1))
                zn_m = re.search(r"Zone/Land Use[ \t]+([^\n]{1,42}?)(?:[ \t]{3,}|$)", pg, re.M)
                if zn_m:
                    zval = _clean(zn_m.group(1))
                    if zval and zval != "Secondary Zone":
                        rec["zone"] = zval

                sd_m = re.search(r"Sale Data.*?Sale Date\s+(\d{1,2}/\d{2}/\d{4})", pg, re.S)
                if sd_m:
                    rec["sale_date"] = _norm_date(sd_m.group(1))
                sp_m = re.search(r"\bPrice\s+([\d,]+)\b", pg)
                if sp_m:
                    sp = _to_int(sp_m.group(1))
                    if sp and sp > 0:
                        rec["sale_price"] = sp

                ac_m = re.search(r"Total Acreage\s+([\d.,]+)", pg)
                if ac_m:
                    ac = _to_float(ac_m.group(1))
                    if ac and ac > 0:
                        rec["card_acres"] = ac

                yr_rows = [m.groups() for m in (_YR_ROW_RE.search(ln) for ln in pg.splitlines()) if m]
                if yr_rows:
                    yr, cl, cb, ce, ct = yr_rows[-1]
                    rec["card_year"] = int(yr)
                    rec["card_land"] = _to_int(cl)
                    rec["card_building"] = _to_int(cb)
                    rec["card_exempt"] = _to_int(ce)
                    rec["card_total"] = _to_int(ct)

            if is_back and rec["year_built"] is None:
                yb_m = re.search(r"Year Built\s+(1[789]\d{2}|20\d{2})\b", pg)
                if yb_m:
                    rec["year_built"] = int(yb_m.group(1))
                yr_m = re.search(r"Year Remodeled\s+(1[789]\d{2}|20\d{2})\b", pg)
                if yr_m:
                    rec["year_remodeled"] = int(yr_m.group(1))
                sf_m = re.search(r"SQFT \(Footprint\)\s+([\d,]+)", pg)
                if sf_m:
                    sf = _to_int(sf_m.group(1))
                    if sf and sf > 0:
                        rec["sqft_footprint"] = sf

    out = {
        "source_url": C.TAX_CARDS_URL,
        "file_counts": dict(file_counts),
        "total_accounts": len(by_account),
        "multi_lot_accounts": sum(1 for r in by_account.values() if len(r["expanded_mbls"]) > 1),
        "with_owner": sum(1 for r in by_account.values() if r["owner"]),
        "with_mailing_addr": sum(1 for r in by_account.values() if r["mailing_addr"]),
        "with_zone": sum(1 for r in by_account.values() if r["zone"]),
        "with_year_built": sum(1 for r in by_account.values() if r["year_built"]),
        "with_sale_date": sum(1 for r in by_account.values() if r["sale_date"]),
        "with_sale_price": sum(1 for r in by_account.values() if r["sale_price"]),
        "by_account": by_account,
        "by_mbl_norm": by_mbl_norm,
    }
    with open(C.TAX_CARDS_JSON, "w") as f:
        json.dump(out, f, indent=2)

    summary = {k: v for k, v in out.items() if k not in ("by_account", "by_mbl_norm")}
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
