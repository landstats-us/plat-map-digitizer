"""Parse all downloaded Ashland, ME tax card PDFs into data/ashland/intermediate/tax_roll.json.

Every card is a text-selectable municipal assessing form with fixed coordinates:
  * Header row (y ~ 20..36): Map Lot, Account, Location, Card X Of Y, Print Date
  * Owner/mailing/deed box (x < 285, y ~ 40..130)
  * Zone/Land Use (x ~ 290..430, y ~ 115..140)
  * Sale Data (x ~ 290..430, y ~ 335..385)
  * Assessment table (x ~ 430..760, y ~ 50..200): Year | Land | Buildings | Exempt | Total
  * Total Acreage (x ~ 530..700, y ~ 535..570)
"""
from __future__ import annotations
import glob
import json
import os
import re
import pymupdf
import config as C
from geo_utils import norm_lot, norm_map


def _parse_int(s: str | None) -> int | None:
    if not s:
        return None
    s = s.replace(",", "").replace("$", "").strip()
    if re.match(r"^-?\d+$", s):
        return int(s)
    return None


def _parse_float(s: str | None) -> float | None:
    if not s:
        return None
    s = s.replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def _words_in(words, x0, y0, x1, y1):
    return [w for w in words if x0 <= (w[0] + w[2]) * 0.5 <= x1 and y0 <= (w[1] + w[3]) * 0.5 <= y1]


def _group_lines(ws, y_tol=4.0):
    if not ws:
        return []
    ws = sorted(ws, key=lambda w: (w[1], w[0]))
    lines = []
    cur = [ws[0]]
    for w in ws[1:]:
        if abs(w[1] - cur[0][1]) <= y_tol:
            cur.append(w)
        else:
            lines.append(" ".join(x[4] for x in sorted(cur, key=lambda z: z[0])))
            cur = [w]
    lines.append(" ".join(x[4] for x in sorted(cur, key=lambda z: z[0])))
    return lines


def parse_card(pdf_path: str) -> dict | None:
    doc = pymupdf.open(pdf_path)
    if len(doc) == 0:
        return None
    pg = doc[0]
    words = pg.get_text("words")
    if not words:
        return None

    # Header fields (y in 18..38)
    hdr = _words_in(words, 0, 18, 800, 38)
    hdr_txt = " ".join(w[4] for w in sorted(hdr, key=lambda z: z[0]))
    map_lot_raw = None
    m = re.search(r"Map\s+Lot\s+(\S+)", hdr_txt)
    if m:
        map_lot_raw = m.group(1).strip()

    # Fallback from filename/folder if header weirdly truncated
    folder_map = os.path.basename(os.path.dirname(pdf_path)).replace("map_", "")
    account = None
    m = re.search(r"Account\s+(\d+)", hdr_txt)
    if m:
        account = int(m.group(1))

    situs_ws = _words_in(words, 350, 18, 560, 38)
    situs = " ".join(w[4] for w in sorted(situs_ws, key=lambda z: z[0])).strip() or None
    # Strip trailing direction suffix like S-S, E-S, N-S, W-S? Keep clean situs.

    card_num, card_of = 1, 1
    m = re.search(r"Card\s+(\d+)\s+Of\s+(\d+)", hdr_txt)
    if m:
        card_num, card_of = int(m.group(1)), int(m.group(2))

    # Parse map & lot
    map_val, lot_val = None, None
    if map_lot_raw:
        # Patterns: 001-001, 001-003-A, 001-003-D-ON, 002-017+018, 044-058-A
        parts = map_lot_raw.split("-", 1)
        if len(parts) == 2:
            map_val = norm_map(parts[0])
            lot_val = norm_lot(parts[1])
        else:
            map_val = norm_map(folder_map)
            lot_val = norm_lot(map_lot_raw)
    else:
        map_val = norm_map(folder_map)

    # Owner / mailing address / deed box (x < 286, y in 40..135)
    # Find where "Previous Owner" starts to avoid including previous owners
    prev_ys = [w[1] for w in words if w[0] < 150 and w[4] == "Previous" and w[1] > 70]
    own_ymax = min(prev_ys) - 1.0 if prev_ys else 145.0
    own_lines = _group_lines(_words_in(words, 0, 39, 286, own_ymax), y_tol=3.5)
    owner = own_lines[0].strip() if own_lines else None
    deed_ref = None
    mail_lines = []
    for ln in own_lines[1:]:
        if re.search(r"\bB\d+P\d+\b", ln) and not re.search(r"^\d+\s+[A-Z]+\s+(ST|RD|AVE|DR|LN)", ln):
            deed_ref = ln.strip()
        elif re.match(r"^[B]\d+\s*P\s*\d+", ln.strip()):
            deed_ref = ln.strip()
        else:
            mail_lines.append(ln.strip())
    mailing_addr = ", ".join(mail_lines) if mail_lines else None

    # Zone/Land Use (x 290..430, y 124..142)
    z_lines = _group_lines(_words_in(words, 290, 124, 430, 143), y_tol=3.0)
    zone_land_use = " ".join(z_lines).strip() or None
    if zone_land_use and "Zone/Land Use" in zone_land_use:
        zone_land_use = zone_land_use.replace("Zone/Land Use", "").strip() or None

    # Sale Data (x 290..430, y 330..382)
    sale_ws = _words_in(words, 290, 325, 430, 382)
    sale_lines = _group_lines(sale_ws, y_tol=3.5)
    sale_date, sale_price = None, None
    for ln in sale_lines:
        md = re.search(r"Sale\s+Date\s+(\d{1,2}/\d{1,2}/\d{4})", ln)
        if md:
            sale_date = md.group(1)
        mp = re.search(r"Price\s+([\d,]+)", ln)
        if mp:
            sale_price = _parse_int(mp.group(1))

    # Assessment Record table (x 430..770, y 70..230)
    # Column centers: Year ~447, Land ~515, Buildings ~600, Exempt ~665, Total ~725
    yr_ws = [w for w in _words_in(words, 430, 70, 470, 270) if re.match(r"^(19|20)\d{2}$", w[4])]
    latest_year = None
    land_val = bldg_val = exempt_val = total_val = None
    if yr_ws:
        # Pick highest year (or bottom-most row)
        yr_w = max(yr_ws, key=lambda w: (int(w[4]), w[1]))
        latest_year = int(yr_w[4])
        cy = 0.5 * (yr_w[1] + yr_w[3])
        row_ws = [w for w in words if 470 <= w[0] <= 770 and abs(0.5 * (w[1] + w[3]) - cy) <= 5.0]
        # Map by x-center
        for w in row_ws:
            cx = 0.5 * (w[0] + w[2])
            val = _parse_int(w[4])
            if val is None:
                continue
            if 470 <= cx < 560:
                land_val = val
            elif 560 <= cx < 635:
                bldg_val = val
            elif 635 <= cx < 695:
                exempt_val = val
            elif 695 <= cx <= 780:
                total_val = val

    # Total Acreage (search label "Total Acreage" and read number to its right)
    taxacres = None
    ta_ws = [w for w in words if w[4] == "Acreage" and w[1] > 450]
    if ta_ws:
        tw = ta_ws[0]
        cy = 0.5 * (tw[1] + tw[3])
        nums = [w for w in words if w[0] > tw[2] - 5 and abs(0.5 * (w[1] + w[3]) - cy) <= 8.0]
        nums = sorted(nums, key=lambda w: w[0])
        for nw in nums:
            v = _parse_float(nw[4])
            if v is not None:
                taxacres = v
                break

    # Check Square Feet land lines if acreage is 0 or missing
    if taxacres is None:
        txt_all = pg.get_text("text")
        m_sf = re.search(r"Square Feet\s+([\d,]+)", txt_all)
        if m_sf:
            sf = _parse_float(m_sf.group(1))
            if sf and sf > 0:
                taxacres = round(sf / 43560.0, 4)

    return {
        "file": os.path.basename(pdf_path),
        "folder_map": norm_map(folder_map),
        "map_lot_raw": map_lot_raw,
        "map": map_val,
        "lot": lot_val,
        "parcelid": f"{map_val}-{lot_val}" if (map_val and lot_val) else map_lot_raw,
        "account": account,
        "card_num": card_num,
        "card_of": card_of,
        "owner": owner,
        "mailing_addr": mailing_addr,
        "situs_addr": situs,
        "deed_ref": deed_ref,
        "zone_land_use": zone_land_use,
        "sale_date": sale_date,
        "sale_price": sale_price,
        "tax_year": latest_year,
        "land_value": land_val,
        "building_value": bldg_val,
        "exempt_value": exempt_val,
        "total_value": total_val,
        "taxacres": taxacres,
    }


def main():
    C.ensure_dirs()
    pdfs = sorted(glob.glob(os.path.join(C.RAW_CARDS_DIR, "map_*", "*.pdf")))
    print(f"Parsing {len(pdfs)} tax card PDFs...")
    records = []
    skipped = 0
    for fp in pdfs:
        try:
            rec = parse_card(fp)
            if rec:
                records.append(rec)
            else:
                skipped += 1
        except Exception as e:
            print(f"ERR {fp}: {e}")
            skipped += 1

    # Deduplicate/merge multi-card parcels (keep card 1 primary, sum building/total if needed? Usually card 1 holds total or repeat)
    by_key = {}
    multi_card = 0
    for r in records:
        key = r["map_lot_raw"] or r["parcelid"]
        if key not in by_key:
            by_key[key] = r
        else:
            multi_card += 1
            prev = by_key[key]
            # Keep lower card_num as primary; stash extras
            if (r["card_num"] or 99) < (prev["card_num"] or 99):
                r.setdefault("extra_cards", []).append(prev)
                by_key[key] = r
            else:
                prev.setdefault("extra_cards", []).append(r)

    out_records = list(by_key.values())
    with_ac = sum(1 for r in out_records if r["taxacres"] is not None and r["taxacres"] > 0)
    sum_ac = sum(r["taxacres"] for r in out_records if r["taxacres"] is not None)
    with_val = sum(1 for r in out_records if r["total_value"] is not None)
    sum_val = sum(r["total_value"] for r in out_records if r["total_value"] is not None)
    with_own = sum(1 for r in out_records if r["owner"])
    years = {}
    for r in out_records:
        years[r["tax_year"]] = years.get(r["tax_year"], 0) + 1

    by_map = {}
    for r in out_records:
        m = r["map"] or "?"
        by_map[m] = by_map.get(m, 0) + 1

    out = {
        "source": C.TAX_CARDS_DRIVE_URL,
        "total_pdfs": len(pdfs),
        "parsed_cards": len(records),
        "unique_parcels": len(out_records),
        "multi_card_extras": multi_card,
        "skipped": skipped,
        "with_taxacres": with_ac,
        "sum_taxacres": round(sum_ac, 2),
        "with_total_value": with_val,
        "sum_total_value": sum_val,
        "with_owner": with_own,
        "years": years,
        "by_map": dict(sorted(by_map.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 999)),
        "records": out_records,
    }
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Saved {C.TAX_ROLL_JSON}")
    print(f"  unique_parcels={len(out_records)} (from {len(records)} cards, {multi_card} extra cards, {skipped} skipped)")
    print(f"  with_owner={with_own}, with_taxacres={with_ac} (sum={sum_ac:,.2f} ac), with_value={with_val} (sum=${sum_val:,})")
    print(f"  years={years}")
    print(f"  maps_present={len(by_map)}: {out['by_map']}")


if __name__ == "__main__":
    main()
