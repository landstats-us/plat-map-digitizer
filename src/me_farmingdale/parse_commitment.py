"""Parse Town of Farmingdale FY2026/2027 Real Estate Tax Commitment Book PDF.

Source:
  https://www.farmingdalemaine.org/vertical/sites/%7B32B44972-31FB-40C4-A8E7-7D872AE7C7A6%7D/uploads/2027_RE_Alpha_Tax_Commitment_Book.pdf
Committed: 08/05/2026, mil rate 11.500, town-wide 2026 revaluation.

Reconciles EVERY page total (249 pages) and the grand totals:
  Land       $141,527,500
  Building   $327,355,700
  Exempt     $ 42,095,800
  Total      $426,787,400
  Tax        $  4,908,055.10

Outputs:
  data/farmingdale/roll/commitment_2027.json
"""
from __future__ import annotations

import json
import os
import re
import pymupdf
import config as C

TAX_ROLL_URL = (
    "https://www.farmingdalemaine.org/vertical/sites/"
    "%7B32B44972-31FB-40C4-A8E7-7D872AE7C7A6%7D/uploads/"
    "2027_RE_Alpha_Tax_Commitment_Book.pdf"
)
ROLL_PDF = os.path.join(C.DATA_DIR, "roll", "2027_RE_Alpha_Tax_Commitment_Book.pdf")
OUT_JSON = os.path.join(C.DATA_DIR, "roll", "commitment_2027.json")
TAX_YEAR = 2027  # FY2026/2027 ("2027 Tax Commitment", fixed as of April 1, 2026)

NUM_RE = re.compile(r"^-?[\d,]+(?:\.\d+)?$")
MAPLOT_RE = re.compile(r'^(\d{1,2})-([A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)(?:-"([^"]+)")?$')
DEED_RE = re.compile(r"B(\d+)P(\d+)(?:\s+(\d{2}/\d{2}/\d{4}))?")
CSZ_RE = re.compile(r"^(.+?)\s+(ME|Maine|[A-Z]{2})\s+(\d{5}(?:\s*-\s*\d{4}|\s+\d{4})?|\d{5}\s+\d|\d{4}\s+\d)$", re.I)
# Also handle wrapped zip where the street/situs line got merged into the same visual row (rare Trio wrap)
CSZ_NOZIP_RE = re.compile(r"^(.+?)\s+(ME)\s*$", re.I)
MULTI_MAPLOT_RE = re.compile(r"(\d{1,2}-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)\s*&\s*([A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)")
STATE_NAME_MAP = {"MAINE": "ME"}
STREET_START_RE = re.compile(
    r"^(?:\d|P\.?\s*O\.?\s*BOX|PO\s+BOX|ATTN:|C/O|%\s)", re.I
)
CO_OWNER_HINT_RE = re.compile(
    r"(?:,|^\s*(?:JR|SR|II|III|IV|TRUSTEE|TRUST|ET\s*AL|ESTATE|HEIRS|LIFE\s+ESTATE|DIV|DEPT|ATTN|SUITE|UNIT|APT|BLDG|ROAD|RD|ST|AVE|LN|DR|CT)\b)",
    re.I,
)


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def _int(s: str) -> int:
    return int(s.replace(",", ""))


def norm_maplot(raw: str) -> tuple[str | None, str | None, str | None, bool]:
    """Return (canonical_parcelid, map2, lot_norm, is_on_secondary)."""
    if not raw:
        return None, None, None, False
    m = MAPLOT_RE.match(raw.strip())
    if not m:
        return None, None, None, False
    mp_i = int(m.group(1))
    mp = f"{mp_i:02d}"
    lot_raw = m.group(2).upper()
    on_suffix = m.group(3)
    # Normalize numeric lot segments: "006" -> "6", "001-003" -> "1-3", "003-B" -> "3-B", "008-A" -> "8A"?
    # Keep hyphen between sublot parts cleanly, stripping leading zeros on purely numeric segments
    parts = lot_raw.split("-")
    norm_parts = []
    for p in parts:
        if p.isdigit():
            norm_parts.append(str(int(p)))
        else:
            m_lead = re.fullmatch(r"0+(\d+[A-Z]+)", p)
            norm_parts.append(m_lead.group(1) if m_lead else p)
    lot_norm = "-".join(norm_parts)
    pid = f"{mp_i}-{lot_norm}"
    return pid, mp, lot_norm, bool(on_suffix)


def _split_mailing_and_situs(rows: list[tuple[float, str]]):
    """Split Trio account detail rows into (top_mailing, bottom_situs_maplot_deed)."""
    raw_ne = [(y, t.strip()) for y, t in rows if t.strip()]
    # Join wrapped ZIP+4 like ("Farmingdale ME 04344-", "1673")
    ne: list[tuple[float, str]] = []
    i = 0
    while i < len(raw_ne):
        y, t = raw_ne[i]
        if i + 1 < len(raw_ne) and re.search(r"\b\d{5}-$", t) and re.fullmatch(r"\d{4}", raw_ne[i + 1][1]):
            ne.append((y, f"{t}{raw_ne[i + 1][1]}"))
            i += 2
        else:
            ne.append((y, t))
            i += 1
    if not ne:
        return [], []
    csz_idx = None
    for i, (_, t) in enumerate(ne):
        if CSZ_RE.match(t.strip()) or CSZ_NOZIP_RE.match(t.strip()):
            csz_idx = i
            break
    if csz_idx is not None:
        return [t for _, t in ne[: csz_idx + 1]], [t for _, t in ne[csz_idx + 1 :]]
    # Fallback: largest vertical gap > 25pt (skipping smaller gaps before situs)
    best_i = None
    best_g = 25.0
    for i in range(1, len(ne)):
        g = ne[i][0] - ne[i - 1][0]
        if g > best_g:
            best_g = g
            best_i = i
    if best_i is not None:
        return [t for _, t in ne[:best_i]], [t for _, t in ne[best_i:]]
    return [t for _, t in ne], []


def _parse_detail(owner_first: str, rows: list[tuple[float, str]]):
    top, bot = _split_mailing_and_situs(rows)
    city = state = zipcode = None
    mail_lines = top[:]
    if top:
        m = CSZ_RE.match(top[-1].strip())
        if m:
            city = m.group(1).strip()
            st_raw = m.group(2).upper()
            state = STATE_NAME_MAP.get(st_raw, st_raw)
            zipcode = re.sub(r"\s+", "", m.group(3))
            if state == "ME" and zipcode == "004344":
                zipcode = "04344"
            mail_lines = top[:-1]
        else:
            m2 = CSZ_NOZIP_RE.match(top[-1].strip())
            if m2:
                city = m2.group(1).strip()
                state = "ME"
                mail_lines = top[:-1]

    # Separate co-owner lines from mailing address lines
    owners = [owner_first.strip()] if owner_first.strip() else []
    addr_lines = []
    in_addr = False
    for line in mail_lines:
        ls = line.strip()
        if not ls:
            continue
        if not in_addr and (STREET_START_RE.match(ls) or re.search(r"\b(?:BOX|STREET|ST\.?|AVE\.?|AVENUE|ROAD|RD\.?|LANE|LN\.?|DRIVE|DR\.?|WAY|CT\.?|COURT|CIR\.?|CIRCLE|BLVD|HWY|TURNPIKE|PIKE|ROUTE|RT\.?|TERR?)\b", ls, re.I)):
            in_addr = True
        if in_addr:
            addr_lines.append(ls)
        else:
            # Handle trailing "Jr" / "Sr" / "III" or co-owner name
            if ls.lower() in {"jr", "sr", "jr.", "sr.", "ii", "iii", "iv", "trustee", "trustees", "et al", "et al."}:
                if owners:
                    owners[-1] = f"{owners[-1]} {ls}"
            else:
                owners.append(ls)

    owner_full = "; ".join(owners) if owners else None
    mailing_addr = ", ".join(addr_lines) if addr_lines else None

    map_lot_raw = None
    deed_lines = []
    situs_lines = []
    for line in bot:
        ls = line.strip()
        if not ls:
            continue
        if map_lot_raw is None and MAPLOT_RE.match(ls):
            map_lot_raw = ls
        elif DEED_RE.search(ls):
            deed_lines.append(ls)
        elif re.fullmatch(r"\d{2}/\d{2}/\d{4}", ls) and deed_lines:
            deed_lines[-1] = f"{deed_lines[-1]} {ls}"
        else:
            situs_lines.append(ls)

    if map_lot_raw is None:
        for line in reversed(top + bot):
            if MAPLOT_RE.match(line.strip()):
                map_lot_raw = line.strip()
                break
    if map_lot_raw is None:
        for line in reversed(bot):
            mm = MULTI_MAPLOT_RE.search(line)
            if mm:
                map_lot_raw = mm.group(1).strip()
                situs_lines = [s.replace(mm.group(0), "").strip() for s in situs_lines if s.replace(mm.group(0), "").strip()]
                break

    deed_ref = " ".join(deed_lines).strip() or None
    book = page = sale_date = None
    if deed_ref:
        dm = DEED_RE.search(deed_ref)
        if dm:
            book = dm.group(1)
            page = dm.group(2)
            sale_date = dm.group(3)

    situs_addr = " ".join(situs_lines).strip() or None
    return {
        "owner": owner_full,
        "mailing_addr": mailing_addr,
        "owner_city": city,
        "owner_state": state,
        "owner_zip": zipcode,
        "situs_addr": situs_addr,
        "map_lot_raw": map_lot_raw,
        "deed_ref": deed_ref,
        "book": book,
        "page": page,
        "sale_date": sale_date,
    }


def parse_pdf(pdf_path: str = ROLL_PDF) -> dict:
    doc = pymupdf.open(pdf_path)
    accounts = []
    page_mismatches = []
    printed_final = None

    for pno in range(len(doc)):
        words = doc[pno].get_text("words")
        rows = []
        for w in sorted(words, key=lambda z: (z[1], z[0])):
            if not rows or abs(w[1] - rows[-1][0]) > 3.0:
                rows.append([w[1], [w]])
            else:
                rows[-1][1].append(w)

        body_rows = []
        printed_page_tot = None
        for y, ws in rows:
            ws.sort(key=lambda z: z[0])
            txt = " ".join(w[4] for w in ws)
            if y < 65:
                continue
            if txt.startswith("Page Totals:"):
                printed_page_tot = [_num(w[4]) for w in ws if NUM_RE.match(w[4])]
                continue
            if txt.startswith("Final Totals:"):
                printed_final = [_num(w[4]) for w in ws if NUM_RE.match(w[4])]
                continue
            if txt.startswith(("Subtotals:", "Land Building Exempt")):
                continue
            if y > 715:
                continue
            body_rows.append((y, ws))

        cur = None
        page_accts = []
        for y, ws in body_rows:
            has_acct = len(ws) >= 5 and ws[0][0] < 78 and re.fullmatch(r"\d+", ws[0][4])
            right_nums = [w for w in ws if w[0] >= 210 and NUM_RE.match(w[4])]
            if has_acct and len(right_nums) >= 5:
                if cur is not None:
                    page_accts.append(cur)
                rn = sorted(right_nums, key=lambda z: z[0])
                cutoff_x = rn[-5][0]
                owner_first = " ".join(w[4] for w in ws if 78 <= w[0] < cutoff_x)
                cur = {
                    "pdf_page": pno + 1,
                    "tax_account": int(ws[0][4]),
                    "owner_first": owner_first,
                    "rows": [],
                    "land_value": _int(rn[-5][4]),
                    "building_value": _int(rn[-4][4]),
                    "exempt_value": _int(rn[-3][4]),
                    "total_value": _int(rn[-2][4]),
                    "tax_amount": _num(rn[-1][4]),
                    "taxacres": None,
                    "exemptions": [],
                }
            elif cur is not None:
                has_acres = any(w[4] == "Acres" for w in ws)
                if has_acres:
                    ai = next(i for i, w in enumerate(ws) if w[4] == "Acres")
                    ltxt = " ".join(w[4] for w in ws[:ai] if w[0] < 206).strip()
                    if ai + 1 < len(ws) and NUM_RE.match(ws[ai + 1][4]):
                        cur["taxacres"] = _num(ws[ai + 1][4])
                    ex_ws = [w[4] for w in ws[ai + 1 :] if w[0] >= 330]
                    if ex_ws:
                        cur["exemptions"].append(" ".join(ex_ws))
                else:
                    ex_words = [w for w in ws if 330 <= w[0] < 460 and w[4] not in ("(1)", "(2)")]
                    ex_txt = " ".join(w[4] for w in ex_words if not re.fullmatch(r"[\d,]+(?:\.\d+)?", w[4]) or w[0] < 365).strip()
                    if ex_txt and not re.fullmatch(r"[\d,]+(?:\.\d+)?", ex_txt):
                        cur["exemptions"].append(ex_txt)
                    ltxt = " ".join(w[4] for w in ws if 78 <= w[0] < 328).strip()
                cur["rows"].append((y, ltxt))
        if cur is not None:
            page_accts.append(cur)

        if printed_page_tot and len(printed_page_tot) == 5:
            got = [
                sum(a["land_value"] for a in page_accts),
                sum(a["building_value"] for a in page_accts),
                sum(a["exempt_value"] for a in page_accts),
                sum(a["total_value"] for a in page_accts),
                round(sum(a["tax_amount"] for a in page_accts), 2),
            ]
            exp = [
                int(printed_page_tot[0]),
                int(printed_page_tot[1]),
                int(printed_page_tot[2]),
                int(printed_page_tot[3]),
                round(printed_page_tot[4], 2),
            ]
            if got != exp:
                page_mismatches.append({"page": pno + 1, "got": got, "expected": exp})
        accounts.extend(page_accts)

    n_pages = len(doc)
    doc.close()

    parsed = []
    for a in accounts:
        det = _parse_detail(a["owner_first"], a["rows"])
        pid, mp, lot_norm, is_on = norm_maplot(det["map_lot_raw"])
        parsed.append({
            "tax_account": a["tax_account"],
            "parcelid": pid,
            "map": mp,
            "lot": lot_norm,
            "is_on_secondary": is_on,
            "map_lot_raw": det["map_lot_raw"],
            "taxyear": TAX_YEAR,
            "owner": det["owner"],
            "mailing_addr": det["mailing_addr"],
            "owner_city": det["owner_city"],
            "owner_state": det["owner_state"],
            "owner_zip": det["owner_zip"],
            "situs_addr": det["situs_addr"],
            "taxacres": a["taxacres"],
            "land_value": a["land_value"],
            "building_value": a["building_value"],
            "exempt_value": a["exempt_value"],
            "total_value": a["total_value"],
            "tax_amount": a["tax_amount"],
            "exemptions": a["exemptions"],
            "deed_ref": det["deed_ref"],
            "book": det["book"],
            "page": det["page"],
            "sale_date": det["sale_date"],
            "pdf_page": a["pdf_page"],
        })

    totals = {
        "accounts": len(parsed),
        "unique_accounts": len({r["tax_account"] for r in parsed}),
        "land_value": sum(r["land_value"] for r in parsed),
        "building_value": sum(r["building_value"] for r in parsed),
        "exempt_value": sum(r["exempt_value"] for r in parsed),
        "total_value": sum(r["total_value"] for r in parsed),
        "tax_amount": round(sum(r["tax_amount"] for r in parsed), 2),
    }
    expected_final = {
        "land_value": int(printed_final[0]),
        "building_value": int(printed_final[1]),
        "exempt_value": int(printed_final[2]),
        "total_value": int(printed_final[3]),
        "tax_amount": round(printed_final[4], 2),
    }
    assert not page_mismatches, f"Page total mismatches: {page_mismatches[:5]}"
    for k, v in expected_final.items():
        assert totals[k] == v, f"Grand total mismatch for {k}: got {totals[k]} expected {v}"

    out = {
        "source_pdf": os.path.basename(pdf_path),
        "tax_roll_url": TAX_ROLL_URL,
        "tax_year": TAX_YEAR,
        "fiscal_year": "FY2026/2027",
        "committed_date": "2026-08-05",
        "mil_rate": 11.5,
        "pages": n_pages,
        "page_mismatches": len(page_mismatches),
        "reconciled": True,
        "totals": totals,
        "expected_final_totals": expected_final,
        "accounts": parsed,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=1)
    return out


def main():
    out = parse_pdf()
    t = out["totals"]
    print(
        f"Reconciled 100% ({out['pages']} pages, {t['accounts']} accounts, "
        f"0 mismatches): land=${t['land_value']:,} bldg=${t['building_value']:,} "
        f"exempt=${t['exempt_value']:,} net=${t['total_value']:,} tax=${t['tax_amount']:,.2f}"
    )
    missing_pid = [a for a in out["accounts"] if not a["parcelid"]]
    sec_on = [a for a in out["accounts"] if a["is_on_secondary"]]
    print(f"Missing parcelid: {len(missing_pid)}, secondary -\"ON\" accounts: {len(sec_on)}")
    print(f"Missing owner_city: {sum(1 for a in out['accounts'] if not a['owner_city'])}")
    print(f"With taxacres: {sum(1 for a in out['accounts'] if a['taxacres'] is not None)}")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
