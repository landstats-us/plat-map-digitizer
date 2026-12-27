"""Parse Leeds, ME 2027 Real Estate Tax Commitment Book PDF (TRIO format).

Source: https://townofleeds.com/wp-content/uploads/2026/09/2027-Commitment-book.pdf
(286 pages, dated 08/20/2026, mil rate 12.700).

Reconciles EVERY page subtotal AND final grand totals (land, building, exemption,
total assessment, tax) to the penny. Normalizes map/lot IDs cleanly while preserving
raw strings and flagging utility accounts and "-ON" (building-on-leased-land)
secondary accounts.

Output: data/leeds/tax_roll/roll_2027.json
"""
from __future__ import annotations
import json, re
from collections import Counter
import pymupdf
import config as C

# Strict map-lot regex for Leeds TRIO commitment book: e.g. 0015-0008, 0009-0001-A-2,
# 0004-0060A-01, 0006-0005-"ON", 0005-0001-ON, 0000-FPL, 0000-CMP, 000-NECEC
MAP_LOT_RE = re.compile(r"^(0\d{2,3})-([A-Za-z0-9\"'\-/\s()]+)$")
CITY_ST_ZIP_RE = re.compile(r"^(.+?)\s+([A-Z]{2})\s+(\d{5}(?:-\d{4})?)$")
DEED_RE = re.compile(r"\b(B\d+P\d+)\b(?:\s+(\d{2}/\d{2}/\d{4}))?")
EXEMPT_LINE_RE = re.compile(r"^(\d{2})\s+(.+)$")


def _money_int(s: str) -> int:
    return int(s.replace(",", ""))


def _money_float(s: str) -> float:
    return float(s.replace(",", ""))


def normalize_lot_key(s: str) -> str:
    """Canonicalize a lot string for matching map OCR against TRIO lot strings.
    Strips leading zeros from purely numeric dash-separated tokens, uppercases,
    removes quotes/spaces. E.g. '0001-A-02' -> '1-A-2', '0060A-01' -> '60A-1'.
    """
    s = s.upper().replace('"', "").replace("'", "").replace(" ", "").strip("-")
    parts = []
    for tok in s.split("-"):
        if not tok:
            continue
        m = re.match(r"^0*(\d+)([A-Z]*)$", tok)
        if m:
            parts.append(m.group(1) + m.group(2))
        else:
            parts.append(tok)
    return "-".join(parts)


def parse_map_lot(raw: str | None):
    """Return (map_str, lot_str, base_parcelid, is_on_account, is_utility)."""
    if not raw:
        return None, None, None, False, False
    cleaned = raw.strip().replace('"', "").replace("'", "")
    # strip trailing fractional ownership annotations like "1/2 INT", "(1/2)"
    cleaned = re.sub(r"\s*\(?\b1/\d+\b(?:\s*INT)?\)?\s*$", "", cleaned, flags=re.I)
    # strip trailing /0 artifact (e.g. 0009-0002-4/0)
    cleaned = re.sub(r"/0$", "", cleaned)
    # normalize space before -ON (e.g. 0001-0036-6 -ON)
    cleaned = re.sub(r"\s+(?=-?ON\d*$)", "", cleaned, flags=re.I)
    m = re.match(r"^0*(\d+)-(.+)$", cleaned)
    if not m:
        return None, None, None, False, True
    mp_num = int(m.group(1))
    if mp_num == 0:
        return "0", cleaned.split("-", 1)[1], None, False, True
    mp = str(mp_num)
    rest = m.group(2)
    is_on = False
    # detect trailing ON / -ON / ON1 / -SOLAR etc. (building/equipment on leased land)
    if re.search(r"(?:^|-)(?:ON\d*|SOLAR)$", rest, re.I):
        is_on = True
        base_rest = re.sub(r"-?(?:ON\d*|SOLAR)$", "", rest, flags=re.I).strip("-")
    else:
        base_rest = rest
    lot_norm = normalize_lot_key(base_rest)
    lot_full = normalize_lot_key(rest)
    base_pid = f"{mp}-{lot_norm}" if lot_norm else None
    return mp, lot_full, base_pid, is_on, False


def _cluster_lines(words, y_tol=4.5):
    words = sorted(words, key=lambda w: (w[1], w[0]))
    lines = []
    for w in words:
        if lines and abs(w[1] - lines[-1][0]) < y_tol:
            lines[-1][1].append(w)
        else:
            lines.append([w[1], [w]])
    return [(y, sorted(ws, key=lambda w: w[0])) for y, ws in lines]


def parse_pdf(pdf_path: str):
    doc = pymupdf.open(pdf_path)
    records = []
    page_errs = []
    unparsed = []
    final_totals = None
    header_meta = {}

    for pi, page in enumerate(doc):
        words = page.get_text("words")
        if pi == 0:
            ptxt = page.get_text("text")
            mr = re.search(r"Real Estate Tax Commitment Book\s*-\s*([\d.]+)", ptxt)
            yr = re.search(r"(\d{4})\s+Tax Commitment", ptxt)
            dt = re.search(r"Page\s*\n\s*(\d{2}/\d{2}/\d{4})", ptxt)
            if not dt:
                all_dts = re.findall(r"\b(\d{2}/\d{2}/202[5-9])\b", ptxt)
                dt_str = all_dts[-1] if all_dts else None
            else:
                dt_str = dt.group(1)
            header_meta = {
                "mil_rate": float(mr.group(1)) if mr else C.MIL_RATE,
                "tax_year": int(yr.group(1)) if yr else C.TAX_YEAR,
                "commitment_date": dt_str,
                "pages": len(doc),
            }

        page_totals = None
        cutoff_y = 9999.0
        for w in words:
            if w[4] == "Totals:":
                row = sorted([ww for ww in words if abs(ww[1] - w[1]) < 4], key=lambda ww: ww[0])
                txt = " ".join(ww[4] for ww in row)
                nums = [ww[4] for ww in row if re.match(r"^-?[\d,]+(?:\.\d{2})?$", ww[4])]
                if "Page Totals:" in txt and len(nums) == 5:
                    cutoff_y = min(cutoff_y, w[1] - 3)
                    page_totals = (_money_int(nums[0]), _money_int(nums[1]),
                                   _money_int(nums[2]), _money_int(nums[3]), _money_float(nums[4]))
                elif "Final Totals:" in txt and len(nums) == 5:
                    cutoff_y = min(cutoff_y, w[1] - 3)
                    final_totals = (_money_int(nums[0]), _money_int(nums[1]),
                                    _money_int(nums[2]), _money_int(nums[3]), _money_float(nums[4]))

        body = [w for w in words if 45 < w[1] < cutoff_y]
        starts = []
        for w in body:
            if 20 <= w[0] <= 78 and re.match(r"^\d+$", w[4]):
                same_y = [ww for ww in body if abs(ww[1] - w[1]) < 3]
                if any(200 <= ww[0] <= 275 and re.match(r"^-?[\d,]+$", ww[4]) for ww in same_y) and \
                   any(450 <= ww[0] <= 515 and re.match(r"^-?[\d,]+$", ww[4]) for ww in same_y):
                    starts.append((w[1], int(w[4])))
        starts.sort()

        p_land = p_bldg = p_ex = p_tot = 0
        p_tax = 0.0
        for si, (sy, acct) in enumerate(starts):
            ey = starts[si + 1][0] - 2 if si + 1 < len(starts) else cutoff_y
            rw = [w for w in body if sy - 2 <= w[1] < ey]
            top = sorted([w for w in rw if abs(w[1] - sy) < 3], key=lambda w: w[0])

            def col_val(xlo, xhi, pat):
                hits = [w[4] for w in top if xlo <= w[2] <= xhi and re.match(pat, w[4])]
                return hits[0] if hits else None

            land_s = col_val(220, 275, r"^-?[\d,]+$")
            bldg_s = col_val(300, 355, r"^-?[\d,]+$")
            ex_s = col_val(380, 435, r"^-?[\d,]+$")
            tot_s = col_val(455, 515, r"^-?[\d,]+$")
            tax_s = col_val(520, 585, r"^-?[\d,]+\.\d{2}$")
            if None in (land_s, bldg_s, ex_s, tot_s, tax_s):
                unparsed.append({"page": pi + 1, "account": acct})
                continue
            land = _money_int(land_s)
            bldg = _money_int(bldg_s)
            ex = _money_int(ex_s)
            tot = _money_int(tot_s)
            tax = _money_float(tax_s)
            p_land += land; p_bldg += bldg; p_ex += ex; p_tot += tot; p_tax += tax

            # Left text column: owner, co-owner/c/o, mailing, city/st/zip, situs, map-lot, deed
            tw = [w for w in rw if 80 <= w[0] < 205]
            tlines = [(y - sy, " ".join(w[4] for w in ws)) for y, ws in _cluster_lines(tw)]
            # Strip trailing footer noise if any crept above cutoff
            clean_lines = []
            for dy, txt in tlines:
                if txt in ("Land", "Account Name & Address", "Page"):
                    break
                clean_lines.append((dy, txt))

            # Identify map_lot_raw line strictly
            ml_idx = None
            ml_raw = None
            for idx, (dy, txt) in enumerate(clean_lines):
                if dy >= 35 and MAP_LOT_RE.match(txt.strip()):
                    ml_idx = idx
                    ml_raw = txt.strip()
                    break
            if ml_raw is None:
                for idx, (dy, txt) in enumerate(clean_lines):
                    if MAP_LOT_RE.match(txt.strip()):
                        ml_idx = idx
                        ml_raw = txt.strip()
                        break

            # Identify city/state/zip line
            csz_idx = None
            owner_city = owner_state = owner_zip = None
            for idx, (dy, txt) in enumerate(clean_lines):
                if ml_idx is not None and idx >= ml_idx:
                    break
                cm = CITY_ST_ZIP_RE.match(txt.strip())
                if cm:
                    csz_idx = idx
                    owner_city, owner_state, owner_zip = cm.group(1).strip(), cm.group(2), cm.group(3)
                    break

            # Deed ref + sale date (look in lines after map_lot, plus wider x at same y)
            deed_ref = book = pg_num = sale_date = None
            deed_blob = " ".join(txt for idx, (_, txt) in enumerate(clean_lines) if ml_idx is not None and idx > ml_idx)
            # also pick up overflow deed tokens on the right side (y > sy + 60, x >= 200)
            ovf = [w[4] for w in rw if w[0] >= 200 and w[1] > sy + 55 and re.match(r"^(?:B\d+P\d+|\d{2}/\d{2}/\d{4})$", w[4])]
            deed_blob = (deed_blob + " " + " ".join(ovf)).strip()
            dm = DEED_RE.search(deed_blob)
            if dm:
                deed_ref = dm.group(1)
                bp = re.match(r"^B(\d+)P(\d+)$", deed_ref)
                if bp:
                    book, pg_num = bp.group(1), bp.group(2)
                sale_date = dm.group(2)

            # Owner vs mailing vs situs
            # Wrapped continuation lines use tighter line spacing (~9.0pt vs 11.2pt)
            pre_csz = [(dy, txt) for idx, (dy, txt) in enumerate(clean_lines) if csz_idx is not None and idx < csz_idx]
            owner_parts = []
            mailing_parts = []
            if pre_csz:
                owner_parts.append(pre_csz[0][1])
                prev_dy = pre_csz[0][0]
                for dy, ln in pre_csz[1:]:
                    is_tight_wrap = (dy - prev_dy) < 10.2
                    is_addr = bool(re.match(r"^(?:\d+\s+[A-Za-z]|P\.?\s*O\.?\s*BOX|PO\s+BOX|C/O|ATTN|RR\s+\d|HC\s+\d)", ln, re.I))
                    prev_open = bool(re.search(r"(&|\(|/|\bOF|\bAND|\bOR)$", owner_parts[-1].strip(), re.I))
                    if not mailing_parts and (is_tight_wrap or prev_open or (not is_addr and (
                        "," in ln or re.search(r"\b(LLC|INC|CORP|TRUST|TRUSTEE|ESTATE|DEVISEES|JR|SR|II|III|CO|HOLDINGS|ASSOC|INT)\b", ln, re.I)
                    ))):
                        owner_parts.append(ln)
                        prev_dy = dy
                    else:
                        mailing_parts.append(ln)
                        prev_dy = dy
            elif clean_lines:
                owner_parts.append(clean_lines[0][1])
            owner = "; ".join(owner_parts) if len(owner_parts) > 1 and "," in owner_parts[0] and "," in owner_parts[1] else " ".join(owner_parts)
            owner = re.sub(r"\s+", " ", owner).strip()
            mailing_addr = ", ".join(mailing_parts) if mailing_parts else None
            if mailing_addr and owner_city:
                mailing_full = f"{mailing_addr}, {owner_city}, {owner_state} {owner_zip}"
            else:
                mailing_full = mailing_addr

            situs_addr = None
            if csz_idx is not None and ml_idx is not None and ml_idx > csz_idx + 1:
                situs_addr = " ".join(txt for _, txt in clean_lines[csz_idx + 1:ml_idx]).strip() or None

            # Acres
            acres = None
            ac_words = [w for w in rw if 200 <= w[0] <= 305 and w[1] > sy + 4]
            for w in ac_words:
                if w[4] == "Acres":
                    nums = [ww[4] for ww in ac_words if abs(ww[1] - w[1]) < 4 and re.match(r"^\d+(?:\.\d+)?$", ww[4])]
                    if nums:
                        acres = float(nums[0])
                        break

            # Exemptions (x in [345, 500], y > sy + 4)
            ex_words = [w for w in rw if 345 <= w[0] <= 500 and w[1] > sy + 4]
            exemptions = []
            for _, ws in _cluster_lines(ex_words):
                txt = " ".join(w[4] for w in ws).strip()
                if EXEMPT_LINE_RE.match(txt) and "Building" not in txt and "Exempt Total" not in txt:
                    exemptions.append(txt)

            mp, lot, base_pid, is_on, is_util = parse_map_lot(ml_raw)
            records.append({
                "tax_account": acct,
                "page": pi + 1,
                "owner": owner,
                "mailing_addr": mailing_full,
                "owner_city": owner_city,
                "owner_state": owner_state,
                "owner_zip": owner_zip,
                "situs_addr": situs_addr,
                "map_lot_raw": ml_raw,
                "map": mp,
                "lot": lot,
                "base_parcelid": base_pid,
                "is_on_account": is_on,
                "is_utility": is_util,
                "taxacres": acres,
                "land_value": land,
                "building_value": bldg,
                "exempt_value": ex,
                "total_value": tot,
                "tax_amount": tax,
                "exemptions": exemptions,
                "deed_ref": deed_ref,
                "book": book,
                "page_deed": pg_num,
                "sale_date": sale_date,
                "taxyear": header_meta["tax_year"],
            })

        if page_totals is not None:
            got = (p_land, p_bldg, p_ex, p_tot, round(p_tax, 2))
            if got != page_totals:
                page_errs.append({"page": pi + 1, "got": got, "expected": page_totals})

    sum_land = sum(r["land_value"] for r in records)
    sum_bldg = sum(r["building_value"] for r in records)
    sum_ex = sum(r["exempt_value"] for r in records)
    sum_tot = sum(r["total_value"] for r in records)
    sum_tax = round(sum(r["tax_amount"] for r in records), 2)
    recon = {
        "accounts": len(records),
        "mappable_accounts": sum(1 for r in records if not r["is_utility"] and r["base_parcelid"]),
        "on_accounts": sum(1 for r in records if r["is_on_account"]),
        "utility_accounts": sum(1 for r in records if r["is_utility"]),
        "unique_base_parcelids": len({r["base_parcelid"] for r in records if r["base_parcelid"]}),
        "page_errors": len(page_errs),
        "unparsed_accounts": len(unparsed),
        "parsed_totals": {"land": sum_land, "building": sum_bldg, "exempt": sum_ex, "total": sum_tot, "tax": sum_tax},
        "pdf_final_totals": (
            {"land": final_totals[0], "building": final_totals[1], "exempt": final_totals[2],
             "total": final_totals[3], "tax": final_totals[4]} if final_totals else None
        ),
        "exact_match": (
            final_totals is not None
            and (sum_land, sum_bldg, sum_ex, sum_tot, sum_tax) == final_totals
            and len(page_errs) == 0 and len(unparsed) == 0
        ),
    }
    return {"meta": header_meta, "source_url": C.TAX_ROLL_URL, "reconciliation": recon, "records": records}


def main():
    out = parse_pdf(C.TAX_ROLL_PDF)
    json.dump(out, open(C.TAX_ROLL_JSON, "w"), indent=1)
    r = out["reconciliation"]
    print(f"Parsed {r['accounts']} accounts ({r['mappable_accounts']} mappable, {r['on_accounts']} '-ON', {r['utility_accounts']} utility)")
    print(f"Unique base parcelids: {r['unique_base_parcelids']}")
    print(f"Page errs: {r['page_errors']}, unparsed: {r['unparsed_accounts']}, exact_match: {r['exact_match']}")
    print(f"Parsed totals: {r['parsed_totals']}")
    print(f"PDF totals:    {r['pdf_final_totals']}")
    # Show duplicate base_parcelids
    c = Counter(rec["base_parcelid"] for rec in out["records"] if rec["base_parcelid"])
    dups = {k: v for k, v in c.items() if v > 1}
    print(f"Base parcelids with >1 account (secondary/-ON): {len(dups)} -> {sorted(dups.items())[:15]}")
    by_map = Counter(rec["map"] for rec in out["records"] if rec["map"])
    print("By map:", dict(sorted(by_map.items(), key=lambda kv: int(kv[0]))))
    if not r["exact_match"]:
        raise SystemExit("RECONCILIATION FAILED!")


if __name__ == "__main__":
    main()
