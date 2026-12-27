"""Parse Weston, Maine 2026 Real Estate Tax Commitment Book PDF (TRIO format, 134 pages).

Outputs: output/weston/tax_roll_2026.json
Reconciles exact sums against Page 134 Final Totals:
  Land:     $56,847,000
  Building: $49,944,200
  Exempt:   $ 2,295,000
  Total:    $104,496,200
  Tax:      $1,285,303.26
"""
from __future__ import annotations
import json
import os
import re
import pymupdf
import config as C

_MONEY_RE = re.compile(r"^-?\d{1,3}(?:,\d{3})*(?:\.\d{2})?$")
_MAPLOG_RE = re.compile(r"^(\d{3}[A-Z]?)-(.+)$")
_STATE_ZIP_RE = re.compile(r"\b[A-Z]{2}\s+\d{5}(?:-\d{4})?$")
_CA_POSTAL_RE = re.compile(r"\b[A-Z]{2}\s+[A-Z]\d[A-Z]\s*\d[A-Z]\d$|\b(NB|NS|QC|ON|PE|BC|AB|MB|SK|NL)\b", re.I)
_DEED_RE = re.compile(r"^B\d+P\d+$|^\d{2}/\d{2}/\d{4}$|^BOOK\b|^PAGE\b", re.I)


def _to_int(s: str) -> int:
    return int(s.replace(",", "").strip())


def _to_float(s: str) -> float:
    return float(s.replace(",", "").strip())


def _norm_map(m: str) -> str:
    m = m.upper().strip()
    mm = re.fullmatch(r"0*(\d+)([A-Z]?)", m)
    if mm:
        return f"{int(mm.group(1))}{mm.group(2)}"
    return m


def _norm_lot_token(tok: str) -> str:
    t = re.sub(r"\s+", "", tok.upper().strip())
    # Keep decimals like 005.1 as 5.1, strip leading zeros per dash segment
    segs = []
    for seg in t.split("-"):
        m = re.fullmatch(r"0*(\d+)(\.\d+)?([A-Z]*)", seg)
        if m:
            segs.append(f"{int(m.group(1))}{m.group(2) or ''}{m.group(3)}")
        else:
            segs.append(seg)
    out = "-".join(segs)
    # Normalize e.g. 15-B -> 15B, 1-A -> 1A only when stored as lot_base; keep exact dashless variant too
    return out


def _expand_map_lots(raw: str) -> tuple[str | None, list[str]]:
    """Expand strings like '018-006 & 007', '014-015 & 014-016', '001-015 & 015-B', '007-004 & 5A'."""
    if not raw:
        return None, []
    s = raw.strip().upper()
    parts = [p.strip() for p in re.split(r"\s*&\s*", s) if p.strip()]
    m0 = _MAPLOG_RE.match(parts[0])
    if not m0:
        return None, []
    primary_map = _norm_map(m0.group(1))
    lots = [_norm_lot_token(m0.group(2))]
    for p in parts[1:]:
        mp = _MAPLOG_RE.match(p)
        if mp and _norm_map(mp.group(1)) == primary_map:
            lots.append(_norm_lot_token(mp.group(2)))
        elif not mp:
            lots.append(_norm_lot_token(p))
        else:
            # Cross-map secondary lot (keep as 'map-lot')
            lots.append(f"{_norm_map(mp.group(1))}:{_norm_lot_token(mp.group(2))}")
    return primary_map, lots


def _parse_page_records(page) -> list[dict]:
    words = page.get_text("words")
    if not words:
        return []
    # Find account start rows: integer at x in [45, 79], below header (y > 65) and above totals (y < 720)
    anchors = []
    for w in words:
        x0, y0, x1, y1, txt = w[:5]
        if 45.0 <= x0 <= 79.0 and 65.0 < y0 < 720.0 and re.fullmatch(r"\d+", txt):
            anchors.append((y0, int(txt)))
    anchors.sort(key=lambda t: t[0])

    # Determine cutoff y for Page Totals / Subtotals
    cutoff_y = 720.0
    for w in words:
        if w[0] < 80.0 and w[4] in ("Page", "Subtotals:", "Final") and w[1] > 600.0:
            cutoff_y = min(cutoff_y, w[1] - 4.0)

    records = []
    for idx, (ay, acct_num) in enumerate(anchors):
        y_lo = ay - 4.0
        y_hi = anchors[idx + 1][0] - 4.0 if idx + 1 < len(anchors) else cutoff_y
        bw = [w for w in words if y_lo <= w[1] < y_hi]

        # Group into lines by rounded y (tolerance 3 pt)
        lines_dict: dict[int, list] = {}
        for w in bw:
            key = round(w[1] / 3.0)
            lines_dict.setdefault(key, []).append(w)
        lines = []
        for k in sorted(lines_dict):
            ws = sorted(lines_dict[k], key=lambda t: t[0])
            lines.append((min(t[1] for t in ws), ws))

        # Top row has account, owner1, land, bldg, exempt, total, tax
        top_ws = [w for w in bw if abs(w[1] - ay) < 4.5]
        land = bldg = exempt = total = 0
        tax = 0.0
        owner_lines = []
        for w in sorted(top_ws, key=lambda t: t[0]):
            x0, txt = w[0], w[4]
            if 220.0 <= x0 <= 275.0 and _MONEY_RE.match(txt):
                land = _to_int(txt)
            elif 300.0 <= x0 <= 360.0 and _MONEY_RE.match(txt):
                bldg = _to_int(txt)
            elif 375.0 <= x0 <= 435.0 and _MONEY_RE.match(txt):
                exempt = _to_int(txt)
            elif 450.0 <= x0 <= 515.0 and _MONEY_RE.match(txt):
                total = _to_int(txt)
            elif x0 >= 520.0 and _MONEY_RE.match(txt):
                tax = _to_float(txt)

        # Left column (x in [80, 206]) holds: owner name(s), mailing address, situs address, map-lot, deed refs
        left_by_y: list[tuple[float, str]] = []
        for ly, ws in lines:
            lws = [w[4] for w in ws if 80.0 <= w[0] < 205.0]
            if lws:
                left_by_y.append((ly, " ".join(lws)))

        # Acres sits on y ~ ay + 11.7 at x in [255, 305]
        acres = None
        for w in bw:
            if w[0] >= 250.0 and w[0] <= 305.0 and abs(w[1] - (ay + 11.7)) < 4.0:
                if re.fullmatch(r"\d+(?:,\d{3})*(?:\.\d+)?", w[4]):
                    acres = _to_float(w[4])
                    break

        # Exemptions sit at x in [352, 435] below top row
        exemptions = []
        for ly, ws in lines:
            if ly <= ay + 4.0:
                continue
            ews = [w[4] for w in ws if 352.0 <= w[0] < 445.0]
            if ews:
                et = " ".join(ews)
                if not _MONEY_RE.match(et):
                    exemptions.append(et)

        # Tree growth acres: Soft/Mixed/Hard rows around y = ay+23..ay+47
        tree_growth = {}
        for label, dy in (("soft", 23.3), ("mixed", 34.9), ("hard", 46.5)):
            for w in bw:
                if 255.0 <= w[0] <= 305.0 and abs(w[1] - (ay + dy)) < 3.5 and re.fullmatch(r"\d+\.\d+", w[4]):
                    tree_growth[label] = _to_float(w[4])

        # Parse left column using vertical offsets relative to ay (TRIO uses fixed row pitch ~11.6 pt)
        # Typical TRIO offsets:
        #   0: owner1
        #  12: owner2 (or addr)
        #  23: addr1
        #  35: addr2 (optional)
        #  46: city state zip
        #  69: situs_addr (sometimes 58 or 69)
        #  81: map-lot raw (e.g. '015-023', '013A-012', '018-006 & 007')
        #  93+: deed refs (may span full width x>=80)
        map_lot_raw = None
        map_lot_y = None
        for ly, txt in left_by_y:
            if ly >= ay + 55.0 and re.match(r"^\d{3}[A-Z]?-", txt.strip()):
                map_lot_raw = txt.strip()
                map_lot_y = ly
                break
        if map_lot_raw is None:
            # Fallback: scan full width for map-lot line (just in case long text wraps)
            for ly, ws in lines:
                if ly < ay + 55.0:
                    continue
                ltxt = " ".join(w[4] for w in ws if w[0] >= 80.0 and w[0] < 320.0).strip()
                if re.match(r"^\d{3}[A-Z]?-\S+", ltxt):
                    map_lot_raw = ltxt
                    map_lot_y = ly
                    break

        # Collect deed lines (>= map_lot_y + 8)
        deed_parts = []
        if map_lot_y is not None:
            for ly, ws in lines:
                if ly > map_lot_y + 6.0:
                    dws = [w[4] for w in ws if w[0] >= 80.0 and not (230.0 <= w[0] <= 275.0 and _MONEY_RE.match(w[4]) and ly > map_lot_y + 18.0)]
                    # Filter out trailing exemption amounts
                    cleaned = []
                    for w in ws:
                        if w[0] < 80.0:
                            continue
                        if w[0] >= 220.0 and _MONEY_RE.match(w[4]) and not _DEED_RE.match(w[4]):
                            continue
                        cleaned.append(w[4])
                    if cleaned:
                        dt = " ".join(cleaned)
                        if re.search(r"B\d+P\d+|\d{2}/\d{2}/\d{4}", dt):
                            deed_parts.append(dt)

        # Split owner, mailing, situs from lines above map_lot_y
        pre_lines = [(ly, txt) for ly, txt in left_by_y if map_lot_y is None or ly < map_lot_y - 3.0]
        # Exclude deed-like lines if map_lot_raw missing
        owner = pre_lines[0][1] if pre_lines else None
        situs_addr = None
        mailing_parts = []
        # Situs usually sits right above map_lot_raw (~11.6 pt above, i.e., dy ~ 69 vs city/st/zip at dy ~ 46)
        city_idx = None
        for i_l, (ly, txt) in enumerate(pre_lines):
            if i_l >= 1 and (_STATE_ZIP_RE.search(txt) or _CA_POSTAL_RE.search(txt) or "CANADA" in txt.upper() or re.search(r"\b[A-Z]{2}\s+\d{5}\b", txt)):
                city_idx = i_l
        if city_idx is not None:
            mailing_parts = [t for _, t in pre_lines[1:city_idx + 1]]
            situs_parts = [t for _, t in pre_lines[city_idx + 1:]]
            # Check if owner2 leaked into mailing_parts[0] (usually contains comma like 'Abele, Jennifer' or 'C/O')
            if mailing_parts and re.match(r"^[A-Za-z' -]+,\s*[A-Za-z]", mailing_parts[0]) and not re.search(r"\d", mailing_parts[0]):
                owner = f"{owner}; {mailing_parts[0]}"
                mailing_parts = mailing_parts[1:]
            situs_addr = ", ".join(situs_parts) if situs_parts else None
        else:
            # No city/zip matched: keep middle as mailing, last line near map_lot_y as situs
            if len(pre_lines) >= 2:
                if map_lot_y is not None and abs(pre_lines[-1][0] - (map_lot_y - 11.7)) < 4.0:
                    situs_addr = pre_lines[-1][1]
                    mailing_parts = [t for _, t in pre_lines[1:-1]]
                else:
                    mailing_parts = [t for _, t in pre_lines[1:]]

        # Strip owner lines that are actually secondary owner in top? No, handled above.
        pmap, lots = _expand_map_lots(map_lot_raw)
        is_utility = bool(pmap == "99" or (map_lot_raw and map_lot_raw.startswith("099-")))
        lot_full = lots[0] if lots else None
        lot_base = re.sub(r"[^0-9A-Z.].*$", "", lot_full) if lot_full else None
        if lot_full:
            m_b = re.match(r"^(\d+)", lot_full)
            lot_base = m_b.group(1) if m_b else lot_full

        # Also check if map_lot_raw had something unexpected like trailing words
        records.append({
            "account": acct_num,
            "owner": owner,
            "mailing_addr": ", ".join(mailing_parts) if mailing_parts else None,
            "situs_addr": situs_addr,
            "map_lot_raw": map_lot_raw,
            "map": pmap,
            "lots": lots,
            "lot_full": lot_full,
            "lot_base": lot_base,
            "is_utility": is_utility,
            "acres": acres,
            "tree_growth_acres": tree_growth if any(v > 0 for v in tree_growth.values()) else None,
            "land_value": land,
            "building_value": bldg,
            "exempt_value": exempt,
            "total_value": total,
            "tax_amount": round(tax, 2),
            "exemptions": exemptions if exemptions else None,
            "deed_ref": " | ".join(deed_parts) if deed_parts else None,
            "page": page.number + 1,
        })
    return records


def main():
    C.ensure_dirs()
    doc = pymupdf.open(C.TAX_ROLL_PDF)
    accounts = []
    for pg in doc:
        accounts.extend(_parse_page_records(pg))
    doc.close()

    sum_land = sum(a["land_value"] for a in accounts)
    sum_bldg = sum(a["building_value"] for a in accounts)
    sum_exempt = sum(a["exempt_value"] for a in accounts)
    sum_total = sum(a["total_value"] for a in accounts)
    sum_tax = round(sum(a["tax_amount"] for a in accounts), 2)
    sum_ac = round(sum(a["acres"] or 0.0 for a in accounts), 2)

    expected = {"land": 56847000, "bldg": 49944200, "exempt": 2295000, "total": 104496200, "tax": 1285303.26}
    print(f"Parsed {len(accounts)} accounts from {C.TAX_ROLL_PDF}")
    print(f"  Land:     ${sum_land:>12,} (expected ${expected['land']:>12,}, diff={sum_land - expected['land']:+d})")
    print(f"  Building: ${sum_bldg:>12,} (expected ${expected['bldg']:>12,}, diff={sum_bldg - expected['bldg']:+d})")
    print(f"  Exempt:   ${sum_exempt:>12,} (expected ${expected['exempt']:>12,}, diff={sum_exempt - expected['exempt']:+d})")
    print(f"  Total:    ${sum_total:>12,} (expected ${expected['total']:>12,}, diff={sum_total - expected['total']:+d})")
    print(f"  Tax:      ${sum_tax:>12,.2f} (expected ${expected['tax']:>12,.2f}, diff={sum_tax - expected['tax']:+.2f})")
    print(f"  Acres:    {sum_ac:,.2f} ac ({sum(1 for a in accounts if a['acres'] is not None)}/{len(accounts)} with acres)")
    print(f"  With map_lot_raw: {sum(1 for a in accounts if a['map_lot_raw'])}/{len(accounts)}")
    missing_ml = [a for a in accounts if not a["map_lot_raw"]]
    if missing_ml:
        print("  MISSING map_lot:", [(a["account"], a["owner"], a["page"]) for a in missing_ml[:10]])

    # Per-map summary
    by_map = {}
    for a in accounts:
        m = a["map"] or "NONE"
        st = by_map.setdefault(m, {"n": 0, "acres": 0.0, "val": 0})
        st["n"] += 1
        st["acres"] = round(st["acres"] + (a["acres"] or 0.0), 2)
        st["val"] += a["total_value"]
    print("\nPer-map summary:")
    for m in sorted(by_map, key=lambda k: (999 if not re.match(r"^\d+", k) else int(re.match(r"\d+", k).group()), k)):
        st = by_map[m]
        print(f"  Map {m:>4s}: {st['n']:3d} accts  {st['acres']:8.2f} ac  ${st['val']:>12,}")

    out = {
        "town": C.TOWN_NAME,
        "year": 2026,
        "source_url": C.TAX_ROLL_URL,
        "n_accounts": len(accounts),
        "totals": {
            "land": sum_land,
            "building": sum_bldg,
            "exempt": sum_exempt,
            "total": sum_total,
            "tax": sum_tax,
            "acres": sum_ac,
        },
        "expected_totals": expected,
        "accounts": accounts,
    }
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {C.TAX_ROLL_JSON}")


if __name__ == "__main__":
    main()
