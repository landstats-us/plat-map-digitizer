"""Parse Windsor, ME 2026-2027 Real Estate Tax Commitment Book PDF (ActiveReports Trio format)
and reconcile every total (land, building, exempt, total taxable, tax) against the
printed Final Totals on the last page.

Outputs: data/windsor/work/tax_roll_2027.json
"""
from __future__ import annotations
import collections
import json
import os
import re
import sys
import pymupdf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

INT_RE = re.compile(r"^-?\d[\d,]*$")
DEC2_RE = re.compile(r"^-?\d[\d,]*\.\d{0,2}$")
CSZ_RE = re.compile(r"^(.+?)\s+([A-Z]{2})\s+(\d{5}(?:-\d{4})?)$")
DEED_RE = re.compile(r"B\d+\s*P\d+", re.I)
MAP_LOT_RE = re.compile(r"^(U\d{1,2}|\d{1,2})-([A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)$", re.I)
EXEMPT_RE = re.compile(r"^\d{2}\s+[A-Z]")


def _int(s: str) -> int:
    return int(s.replace(",", ""))


def _float(s: str) -> float:
    return float(s.replace(",", ""))


def normalize_map_lot(raw: str | None) -> tuple[str | None, str | None, str | None]:
    """Normalize Trio map-lot string like '02-137-A', '11-046-2', 'U1-004' -> (map, lot, canonical)."""
    if not raw:
        return None, None, None
    s = raw.strip().upper().replace(" ", "")
    m = re.match(r"^(U\d+|\d+)-(.+)$", s)
    if not m:
        return None, None, s
    mp_raw, lot_raw = m.group(1), m.group(2)
    if mp_raw.startswith("U"):
        mp = f"U{int(mp_raw[1:]):02d}"
    else:
        mp = f"R{int(mp_raw):02d}"
    # Normalize leading zeros on numeric parts of lot (e.g. 046-2 -> 46-2, 008-12 -> 8-12, 137-A -> 137A)
    parts = lot_raw.split("-")
    norm_parts = []
    for p in parts:
        pm = re.match(r"^0*(\d+)([A-Z]*)$", p)
        if pm:
            norm_parts.append(f"{pm.group(1)}{pm.group(2)}")
        else:
            norm_parts.append(p)
    lot = "-".join(norm_parts)
    return mp, lot, f"{mp}-{lot}"


def parse_pdf(pdf_path: str) -> dict:
    doc = pymupdf.open(pdf_path)
    records = []
    page_totals = []
    final_totals = None
    header_info = {}

    for pno in range(len(doc)):
        page = doc[pno]
        words = page.get_text("words")  # (x0, y0, x1, y1, word, block, line, word_no)
        # Filter out footer/header region (y >= 700 is footer on Letter 792pt page)
        body_words = []
        footer_words = []
        for w in words:
            if w[1] >= 695:
                footer_words.append(w)
            else:
                body_words.append(w)

        # Parse footer for Page Totals / Final Totals on last page
        footer_lines = collections.defaultdict(list)
        for w in footer_words:
            footer_lines[round(w[1] / 3.0)].append(w)
        for _, ws in sorted(footer_lines.items()):
            ws.sort(key=lambda t: t[0])
            txt = " ".join(t[4] for t in ws)
            if pno == 0 and "Property Tax Commitment" in txt:
                header_info["commitment_title"] = txt
            if "Real Estate Tax Commitment Book" in txt:
                header_info["book_title"] = txt
            if "Page Totals:" in txt:
                nums = [t[4] for t in ws if INT_RE.match(t[4]) or DEC2_RE.match(t[4])]
                if len(nums) == 5:
                    page_totals.append({
                        "page": pno + 1,
                        "land": _int(nums[0]),
                        "building": _int(nums[1]),
                        "exempt": _int(nums[2]),
                        "total": _int(nums[3]),
                        "tax": _float(nums[4]),
                    })
            elif "Final Totals:" in txt:
                nums = [t[4] for t in ws if INT_RE.match(t[4]) or DEC2_RE.match(t[4])]
                if len(nums) == 5:
                    final_totals = {
                        "land": _int(nums[0]),
                        "building": _int(nums[1]),
                        "exempt": _int(nums[2]),
                        "total": _int(nums[3]),
                        "tax": _float(nums[4]),
                    }

        # Group body words into horizontal rows (cluster within 3pt)
        body_words.sort(key=lambda w: (w[1], w[0]))
        rows = []
        for w in body_words:
            if not rows or abs(w[1] - rows[-1][0][1]) > 3.0:
                rows.append([w])
            else:
                rows[-1].append(w)
        for r in rows:
            r.sort(key=lambda w: w[0])

        # Find record anchor rows: account integer at x1 <= 78 and money columns on same row
        starts = []
        for ri, r in enumerate(rows):
            acct_toks = [w for w in r if w[2] <= 79.0 and w[4].isdigit()]
            land_toks = [w for w in r if 220 <= w[2] <= 273 and INT_RE.match(w[4])]
            bldg_toks = [w for w in r if 300 <= w[2] <= 354 and INT_RE.match(w[4])]
            tot_toks = [w for w in r if 450 <= w[2] <= 512 and INT_RE.match(w[4])]
            if acct_toks and (land_toks or bldg_toks) and tot_toks:
                starts.append(ri)

        for si, r0 in enumerate(starts):
            r1 = starts[si + 1] if si + 1 < len(starts) else len(rows)
            rec_rows = rows[r0:r1]
            top = rec_rows[0]

            acct = int([w for w in top if w[2] <= 79.0 and w[4].isdigit()][0][4])
            land_w = [w for w in top if 220 <= w[2] <= 273 and INT_RE.match(w[4])]
            bldg_w = [w for w in top if 300 <= w[2] <= 354 and INT_RE.match(w[4])]
            exem_w = [w for w in top if 380 <= w[2] <= 432 and INT_RE.match(w[4])]
            tot_w = [w for w in top if 450 <= w[2] <= 512 and INT_RE.match(w[4])]
            tax_w = [w for w in top if w[2] >= 530 and DEC2_RE.match(w[4])]

            land = _int(land_w[0][4]) if land_w else 0
            bldg = _int(bldg_w[0][4]) if bldg_w else 0
            exempt = _int(exem_w[0][4]) if exem_w else 0
            total = _int(tot_w[0][4]) if tot_w else (land + bldg - exempt)
            tax = _float(tax_w[0][4]) if tax_w else 0.0

            # Left column (x0 >= 79 and x0 < 204): owner, mailing, csz, situs, map_lot, deed
            # Wait: deed lines can spill past x=204 on the bottom row (e.g. y of deed row)!
            name_lines = []
            top_name = " ".join(w[4] for w in top if 79 <= w[0] < 205)
            if top_name:
                name_lines.append(top_name)

            left_sub = []
            acres = None
            exemptions = []
            extra_deeds = []
            tree_growth = {"soft": 0.0, "mixed": 0.0, "hard": 0.0}

            for r in rec_rows[1:]:
                r_y = r[0][1]
                # Check if continuation of name (right beneath top row, < 11pt below)
                left_ws = [w for w in r if 79 <= w[0] < 205]
                left_txt = " ".join(w[4] for w in left_ws).strip()
                mid_ws = [w for w in r if 205 <= w[0] < 353]
                mid_txt = " ".join(w[4] for w in mid_ws).strip()
                ex_ws = [w for w in r if 353 <= w[0] < 508]
                ex_txt = " ".join(w[4] for w in ex_ws).strip()

                # Acres row
                if "Acres" in mid_txt:
                    m_ac = re.search(r"(\d[\d,]*\.\d+)", mid_txt)
                    if m_ac:
                        acres = _float(m_ac.group(1))
                elif mid_txt.startswith("Soft:"):
                    m_ac = re.search(r"(\d[\d,]*\.\d+)", mid_txt)
                    if m_ac:
                        tree_growth["soft"] = _float(m_ac.group(1))
                elif mid_txt.startswith("Mixed:"):
                    m_ac = re.search(r"(\d[\d,]*\.\d+)", mid_txt)
                    if m_ac:
                        tree_growth["mixed"] = _float(m_ac.group(1))
                elif mid_txt.startswith("Hard:"):
                    m_ac = re.search(r"(\d[\d,]*\.\d+)", mid_txt)
                    if m_ac:
                        tree_growth["hard"] = _float(m_ac.group(1))
                elif mid_txt and DEED_RE.search(mid_txt):
                    extra_deeds.append(mid_txt)

                if ex_txt and EXEMPT_RE.match(ex_txt):
                    exemptions.append(ex_txt)

                if left_txt:
                    left_sub.append((round(r_y - top[0][1], 1), left_txt, r))

            # Parse left_sub into owner continuation, mailing_addr, city/st/zip, situs, map_lot, deed
            # Typical dy from top[1]:
            #   no wrap: dy=11.6 addr1, [dy=23.2 addr2], dy=34.8 CSZ, dy=69.4 situs, dy=81.0 map_lot, dy=92.6 deed
            #   1 wrap:  dy=9.7 owner2, dy=21.3 addr1, [dy=32.9 addr2], dy=44.5 CSZ, dy=79.1 situs, dy=90.7 map_lot, dy=102.3 deed
            owner_parts = list(name_lines)
            mailing_parts = []
            owner_city = owner_state = owner_zip = None
            situs = None
            map_lot_raw = None
            deed_parts = []

            csz_idx = None
            for i, (dy, txt, _) in enumerate(left_sub):
                if CSZ_RE.match(txt):
                    csz_idx = i
                    m = CSZ_RE.match(txt)
                    owner_city, owner_state, owner_zip = m.group(1).strip(), m.group(2), m.group(3)
                    break

            if csz_idx is not None:
                before = left_sub[:csz_idx]
                after = left_sub[csz_idx + 1:]
                # Any line with dy <= 10.2 (or tight 9.7pt line spacing after top) is owner continuation
                # Actually check vertical spacing: owner wrap spacing is ~9.7pt vs address ~11.6pt!
                prev_dy = 0.0
                in_owner = True
                for dy, txt, _ in before:
                    gap = dy - prev_dy
                    if in_owner and gap <= 10.6:
                        owner_parts.append(txt)
                    else:
                        in_owner = False
                        mailing_parts.append(txt)
                    prev_dy = dy
                for dy, txt, r in after:
                    full_after = " ".join(w[4] for w in r if w[0] >= 79 and w[0] < 508).strip()
                    if DEED_RE.search(txt) or (re.search(r"\d{2}/\d{2}/\d{4}", txt) and re.search(r"B\d+", txt, re.I)):
                        deed_parts.append(full_after if DEED_RE.search(full_after) else txt)
                    elif map_lot_raw is None and re.match(r"^(U\d{1,2}|\d{1,2})-[A-Za-z0-9]", txt, re.I):
                        map_lot_raw = txt.strip()
                    elif situs is None:
                        situs = txt.strip()
                    else:
                        # Sometimes map_lot is blank or weird, or there's a second situs/deed line
                        if re.search(r"^(U\d|\d{1,2})-", txt, re.I) and map_lot_raw is None:
                            map_lot_raw = txt.strip()
                        else:
                            deed_parts.append(txt.strip())
            else:
                # Rare edge case (foreign address without standard US CSZ)
                for dy, txt, r in left_sub:
                    if DEED_RE.search(txt):
                        full_after = " ".join(w[4] for w in r if w[0] >= 79 and w[0] < 508).strip()
                        deed_parts.append(full_after)
                    elif map_lot_raw is None and re.match(r"^(U\d{1,2}|\d{1,2})-[A-Za-z0-9]", txt, re.I):
                        map_lot_raw = txt.strip()
                    elif dy < 50:
                        mailing_parts.append(txt)
                    elif situs is None:
                        situs = txt

            # Combine deed info (dedupe while preserving order)
            deed_all = []
            for dstr in deed_parts + extra_deeds:
                if dstr and dstr not in deed_all:
                    deed_all.append(dstr)
            deed_ref = "; ".join(deed_all) if deed_all else None
            book = page_no = sale_date = None
            if deed_ref:
                bm = re.search(r"B0*(\d+)\s*P0*(\d+)(?:\s+(\d{2}/\d{2}/\d{4}))?", deed_ref, re.I)
                if bm:
                    book, page_no = bm.group(1), bm.group(2)
                    sale_date = bm.group(3)

            owner = " ".join(owner_parts).strip()
            mailing_addr = ", ".join(mailing_parts) if mailing_parts else None
            if owner_city and owner_state and owner_zip:
                mailing_full = f"{mailing_addr}, {owner_city}, {owner_state} {owner_zip}" if mailing_addr else f"{owner_city}, {owner_state} {owner_zip}"
            else:
                mailing_full = mailing_addr

            mp, lot, parcelid = normalize_map_lot(map_lot_raw)
            records.append({
                "account": acct,
                "owner": owner,
                "mailing_addr": mailing_full,
                "owner_city": owner_city,
                "owner_state": owner_state,
                "owner_zip": owner_zip,
                "situs_addr": situs,
                "map_lot_raw": map_lot_raw,
                "map": mp,
                "lot": lot,
                "parcelid": parcelid,
                "acres": acres,
                "land_value": land,
                "building_value": bldg,
                "exempt_value": exempt,
                "total_value": total,
                "tax_amount": tax,
                "exemptions": exemptions or None,
                "deed_ref": deed_ref,
                "book": book,
                "page": page_no,
                "sale_date": sale_date,
                "tree_growth": tree_growth if any(tree_growth.values()) else None,
                "pdf_page": pno + 1,
                "taxyear": C.TAX_YEAR,
            })

    # Reconcile totals!
    sum_land = sum(r["land_value"] for r in records)
    sum_bldg = sum(r["building_value"] for r in records)
    sum_exem = sum(r["exempt_value"] for r in records)
    sum_tot = sum(r["total_value"] for r in records)
    sum_tax = round(sum(r["tax_amount"] for r in records), 2)

    pt_land = sum(p["land"] for p in page_totals)
    pt_bldg = sum(p["building"] for p in page_totals)
    pt_exem = sum(p["exempt"] for p in page_totals)
    pt_tot = sum(p["total"] for p in page_totals)
    pt_tax = round(sum(p["tax"] for p in page_totals), 2)

    # Check page-level discrepancies if any
    by_page = collections.defaultdict(list)
    for r in records:
        by_page[r["pdf_page"]].append(r)
    page_mismatches = []
    for pt in page_totals:
        pg_recs = by_page[pt["page"]]
        pl = sum(r["land_value"] for r in pg_recs)
        pb = sum(r["building_value"] for r in pg_recs)
        pe = sum(r["exempt_value"] for r in pg_recs)
        ptot = sum(r["total_value"] for r in pg_recs)
        ptax = round(sum(r["tax_amount"] for r in pg_recs), 2)
        if (pl, pb, pe, ptot, ptax) != (pt["land"], pt["building"], pt["exempt"], pt["total"], pt["tax"]):
            page_mismatches.append({
                "page": pt["page"],
                "parsed_n": len(pg_recs),
                "parsed": (pl, pb, pe, ptot, ptax),
                "expected": (pt["land"], pt["building"], pt["exempt"], pt["total"], pt["tax"]),
            })

    reconciliation = {
        "n_pages": len(doc),
        "n_page_totals": len(page_totals),
        "n_accounts": len(records),
        "n_unique_accounts": len({r["account"] for r in records}),
        "n_with_map_lot": sum(1 for r in records if r["map_lot_raw"]),
        "n_unique_parcelid": len({r["parcelid"] for r in records if r["parcelid"]}),
        "sum_acres": round(sum(r["acres"] or 0 for r in records), 2),
        "parsed": {"land": sum_land, "building": sum_bldg, "exempt": sum_exem, "total": sum_tot, "tax": sum_tax},
        "page_totals_sum": {"land": pt_land, "building": pt_bldg, "exempt": pt_exem, "total": pt_tot, "tax": pt_tax},
        "final_totals": final_totals,
        "exact_match_final": (
            final_totals is not None
            and sum_land == final_totals["land"]
            and sum_bldg == final_totals["building"]
            and sum_exem == final_totals["exempt"]
            and sum_tot == final_totals["total"]
            and abs(sum_tax - final_totals["tax"]) < 0.01
        ),
        "page_mismatches": page_mismatches[:20],
        "n_page_mismatches": len(page_mismatches),
    }

    by_map = collections.Counter(r["map"] for r in records)
    reconciliation["by_map"] = dict(sorted(by_map.items(), key=lambda x: str(x[0])))

    return {
        "source_pdf": os.path.basename(pdf_path),
        "source_url": C.COMMITMENT_URL,
        "taxyear": C.TAX_YEAR,
        "header": header_info,
        "reconciliation": reconciliation,
        "records": records,
    }


def main():
    res = parse_pdf(C.COMMITMENT_PDF)
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(res, f, indent=2)
    rec = res["reconciliation"]
    print(f"Parsed {rec['n_accounts']} accounts ({rec['n_unique_accounts']} unique) from {res['source_pdf']}")
    print(f"With map/lot: {rec['n_with_map_lot']}  Unique parcelid: {rec['n_unique_parcelid']}  Sum acres: {rec['sum_acres']}")
    print(f"Parsed totals: {rec['parsed']}")
    print(f"Final totals:  {rec['final_totals']}")
    print(f"EXACT MATCH FINAL: {rec['exact_match_final']}  Page mismatches: {rec['n_page_mismatches']}")
    if rec["page_mismatches"]:
        for m in rec["page_mismatches"][:10]:
            print("  MISMATCH:", m)
    print(f"By map: {rec['by_map']}")
    # Show sample records without map_lot or unusual map formats
    no_ml = [r for r in res["records"] if not r["map_lot_raw"]]
    print(f"No map_lot_raw: {len(no_ml)}")
    for r in no_ml[:5]:
        print("  NO ML:", r["account"], r["owner"], r["situs_addr"], r["total_value"])
    weird_ml = [r for r in res["records"] if r["map_lot_raw"] and not MAP_LOT_RE.match(r["map_lot_raw"].strip())]
    print(f"Unusual map_lot_raw: {len(weird_ml)}")
    for r in weird_ml[:10]:
        print("  WEIRD ML:", r["account"], repr(r["map_lot_raw"]), r["owner"])


if __name__ == "__main__":
    main()
