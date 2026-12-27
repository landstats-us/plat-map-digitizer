"""Parse Embden, ME 2026 Real Estate Tax Commitment Book PDF via `pdftotext -layout`
and reconcile exact dollar-for-dollar against printed Final Totals.

Output: data/embden/work/tax_roll_2026.json
"""
from __future__ import annotations
import json
import os
import re
import subprocess
from decimal import Decimal
import config as C

TAX_ROLL_JSON = os.path.join(C.WORK_DIR, "tax_roll_2026.json")

_HEADER_RE = re.compile(
    r"^\s*(\d+)\s+(.+?)\s{2,}([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})\s*$"
)
_FINAL_RE = re.compile(
    r"^\s*Final Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})\s*$"
)
_ACRES_RE = re.compile(r"\bAcres\s+([\d,]+\.\d+)")
_EXEMPT_RE = re.compile(r"\b(\d{2}\s+[A-Za-z][A-Za-z0-9 ./'-]+?)\s*$")
_ML_RE = re.compile(r"^(\d{3}-\S+(?:\s+ON)?)$", re.I)
_DEED_RE = re.compile(r"\bB\d+P\d+(?:\s+\d{2}/\d{2}/\d{4})?")
_MIL_RE = re.compile(r"Commitment Book\s*-\s*([\d.]+)")
_DATE_RE = re.compile(r"\b(\d{2}/\d{2}/\d{4})\b")


_ML_LINE_RE = re.compile(
    r"^\s*(\d{3}-\d{1,4}[A-Z0-9-]*(?:\s*(?:[,&]|THRU)\s*(?:\d{3}-)?[0-9A-Z-]+)*)"
    r"(?:\s*\([^)]*\)|\s+ON|\s+NOTE|\s+\(SEE\s+NOTE\)|\s*\+)*\s*$",
    re.I,
)


def canonical_part(part: str) -> str:
    """Strip leading zeros from numeric parts while preserving optional letter suffix."""
    p = part.strip().upper()
    m = re.match(r"^0*(\d+)([A-Z]*)$", p)
    if m:
        return f"{int(m.group(1))}{m.group(2)}"
    return p


def canonical_map_lot(raw: str | None) -> tuple[str | None, str | None, str | None, list[str], bool]:
    """Return (canonical_key, map_str, lot_str, alias_keys, is_building_only_on).

    Handles:
      * 014-002 -> ('14-2', '14', '2', [], False)
      * 006-054-001 -> ('6-54-1', '6', '54-1', [], False)
      * 001-048-ON / 011-022 ON -> ('1-48', '1', '48', [], True)
      * 007-009-003&002 -> primary '7-9-3', alias ['7-9-2']
      * 001-004-002,3,4,5 -> primary '1-4-2', alias ['1-4-3', '1-4-4', '1-4-5']
      * 009-041,045,046 -> primary '9-41', alias ['9-45', '9-46']
      * 013-012,13,31+ -> primary '13-12', alias ['13-13', '13-31']
      * 016-021(OLD19&21) -> primary '16-21', alias ['16-19']
      * 013-034 THRU 038 -> primary '13-34', aliases ['13-35', '13-36', '13-37', '13-38']
      * 004-048 &005-46-1 -> primary '4-48', alias ['5-46-1']
      * 006-002 NOTE / 004-002(SEE NOTE) -> primary '6-2' / '4-2'
      * 035-047 & 052&053 -> primary '35-47', aliases ['35-52', '35-53']
      * 015-020 & 021 -> primary '15-20', alias ['15-21']
    """
    if not raw:
        return None, None, None, [], False
    s = " ".join(raw.strip().upper().split())
    is_on = False
    if re.search(r"[-\s]ON\b", s):
        is_on = True
        s = re.sub(r"[-\s]ON\b", "", s).strip()

    aliases: list[str] = []
    old_m = re.search(r"\(OLD([^)]+)\)", s)
    if old_m:
        old_txt = old_m.group(1)
        s = re.sub(r"\(OLD[^)]+\)", "", s).strip()
        mc0 = canonical_part(s.split("-")[0])
        for tok in re.split(r"[&,]", old_txt):
            tok = tok.strip()
            if tok:
                aliases.append(f"{mc0}-{canonical_part(tok)}")

    s = re.sub(r"\((?:SEE\s+)?NOTE\)|\bNOTE\b", "", s).strip()
    s = s.rstrip("+").strip()
    if not s or "-" not in s:
        return None, None, None, [], is_on

    # Expand 'THRU' range: e.g. '013-034 THRU 038'
    tm = re.match(r"^(\d{3})-0*(\d+)\s+THRU\s+0*(\d+)$", s)
    if tm:
        mc = canonical_part(tm.group(1))
        a, b = int(tm.group(2)), int(tm.group(3))
        keys = [f"{mc}-{k}" for k in range(min(a, b), max(a, b) + 1)]
        return keys[0], mc, str(min(a, b)), keys[1:] + [x for x in aliases if x not in keys], is_on

    # Split multi-item expressions on '&' or ',' while keeping current map/prefix context
    tokens = [t.strip() for t in re.split(r"[&,]", s) if t.strip()]
    if len(tokens) > 1:
        keys: list[str] = []
        cur_mc = None
        cur_prefix = None
        for idx_t, tok in enumerate(tokens):
            if idx_t == 0:
                segs = tok.split("-")
                cur_mc = canonical_part(segs[0])
                lot_parts = [canonical_part(x) for x in segs[1:] if x.strip()]
                if len(lot_parts) >= 2:
                    cur_prefix = "-".join(lot_parts[:-1])
                else:
                    cur_prefix = None
                keys.append(f"{cur_mc}-{'-'.join(lot_parts)}")
            else:
                segs = tok.split("-")
                # Explicit cross-map item? e.g. '005-46-1' or '015-021' (only if first part is 3 digits AND differs or starts with 0)
                if len(segs) >= 3 and re.match(r"^\d{3}$", segs[0]):
                    cur_mc = canonical_part(segs[0])
                    lot_parts = [canonical_part(x) for x in segs[1:] if x.strip()]
                    cur_prefix = "-".join(lot_parts[:-1]) if len(lot_parts) >= 2 else None
                    keys.append(f"{cur_mc}-{'-'.join(lot_parts)}")
                elif len(segs) >= 2:
                    lot_parts = [canonical_part(x) for x in segs if x.strip()]
                    keys.append(f"{cur_mc}-{'-'.join(lot_parts)}")
                else:
                    # Single number: attach to cur_prefix if multi-level first token like 001-004-002,3,4,5
                    # EXCEPT when first lot was e.g. 013-018 & 39,40 (len==2) or 021-016 & 016-001
                    part = canonical_part(segs[0])
                    if cur_prefix is not None:
                        keys.append(f"{cur_mc}-{cur_prefix}-{part}")
                    else:
                        keys.append(f"{cur_mc}-{part}")
        first = keys[0]
        f_mc, f_lot = first.split("-", 1)
        dedup_aliases = []
        for k in keys[1:] + aliases:
            if k != first and k not in dedup_aliases:
                dedup_aliases.append(k)
        return first, f_mc, f_lot, dedup_aliases, is_on

    segs = s.split("-")
    mc = canonical_part(segs[0])
    lot_parts = [canonical_part(x) for x in segs[1:] if x.strip()]
    if not mc or not lot_parts:
        return None, None, None, aliases, is_on
    lot_s = "-".join(lot_parts)
    key = f"{mc}-{lot_s}"
    return key, mc, lot_s, [a for a in aliases if a != key], is_on


def _parse_block(account: int, name_first: str, land: int, bldg: int, exempt: int, total: int, tax: str, body: list[str]) -> dict:
    mail_lines = []
    acres = None
    exemptions = []
    situs = None
    map_lot_raw = None
    deed_parts = []
    in_lower = False

    # Find the index of the map-lot line (if any) so we cleanly handle accounts with NO `Acres` line!
    ml_idx = None
    for i, raw_line in enumerate(body):
        if "Page Totals:" in raw_line or "Subtotals:" in raw_line or "Final Totals:" in raw_line:
            continue
        if _ML_LINE_RE.match(raw_line):
            ml_idx = i
            break

    # Lower block starts at first blank line after mailing/acres (or one line before ml_idx if situs exists)
    lower_start = None
    if ml_idx is not None:
        # Walk backwards from ml_idx across non-blank lines (at most 2 lines for situs)
        # Wait: in this report, there is ALWAYS a blank line separating mailing from situs+map_lot!
        prev_blank = None
        for i in range(ml_idx - 1, -1, -1):
            if not body[i].strip():
                prev_blank = i
                break
        lower_start = (prev_blank + 1) if prev_blank is not None else ml_idx
    else:
        for i, raw_line in enumerate(body):
            if not raw_line.strip() and acres is not None:
                lower_start = i + 1
                break
            if _ACRES_RE.search(raw_line):
                acres = -1.0  # sentinel

    acres = None
    for i, raw_line in enumerate(body):
        if lower_start is not None and i >= lower_start:
            in_lower = True
        if not raw_line.strip():
            continue
        if "Page Totals:" in raw_line or "Subtotals:" in raw_line or "Final Totals:" in raw_line:
            continue
        if re.match(r"^\s*Land\s+Building\s+Exempt", raw_line):
            continue

        if not in_lower:
            am = _ACRES_RE.search(raw_line)
            if am:
                acres = float(am.group(1).replace(",", ""))
                left = raw_line[: am.start()].strip()
                right = raw_line[am.end():].strip()
                em = _EXEMPT_RE.search(right)
                if em:
                    exemptions.append(" ".join(em.group(1).split()))
                if left:
                    mail_lines.append(left)
                continue
            tg_m = re.search(r"\b(?:Soft|Mixed|Hard):", raw_line)
            if tg_m:
                left = raw_line[: tg_m.start()].strip()
                if left:
                    mail_lines.append(left)
                if re.search(r"\b\d{2}\s+(?:Homestead|Veteran|Blind|Tree|Farm|Open|Exempt)", raw_line[tg_m.start():], re.I):
                    ex_m = re.search(r"(\d{2}\s+[A-Za-z][A-Za-z0-9 ./'-]+?)\s*$", raw_line)
                    if ex_m:
                        exemptions.append(" ".join(ex_m.group(1).split()))
                continue
            if re.match(r"^\s{25,}\d{2}\s+[A-Za-z]", raw_line):
                exemptions.append(" ".join(raw_line.split()))
                continue
            stripped = raw_line.strip()
            if stripped and not re.match(r"^[\d,.]+$", stripped):
                left = re.split(r"\s{3,}", raw_line.lstrip())[0].strip()
                if left:
                    mail_lines.append(left)
        else:
            st = raw_line.strip()
            if not st:
                continue
            if map_lot_raw is None and _ML_LINE_RE.match(raw_line):
                map_lot_raw = " ".join(st.split()).upper()
            elif _DEED_RE.search(st):
                deed_parts.append(" ".join(st.split()))
            elif map_lot_raw is None and situs is None:
                situs = " ".join(st.split())
            elif map_lot_raw is not None:
                deed_parts.append(" ".join(st.split()))
            else:
                if re.match(r"^\d{2}/\d{2}/\d{4}", st):
                    deed_parts.append(st)
                else:
                    situs = (situs + " " + st).strip()

    # Check if owner name wrapped onto first line of mail_lines (heuristic: street/PO/c/o/% starts mailing)
    owner = " ".join(name_first.split())
    addr_start = 0
    if mail_lines and not re.match(
        r"^(?:\d|P\.?\s*O\.?\s*BOX|PO\s+BOX|C/O|ATTN|%|RR\s+\d|HC\s+\d|SUITE|STE\s|UNIT\s|APT\s|BOX\s)",
        mail_lines[0],
        re.I,
    ):
        # Owner continuation if second line exists and looks like address/city/state, or all-caps name suffix
        if len(mail_lines) >= 2 and (
            mail_lines[0].endswith((",", "&"))
            or owner.endswith((",", "&", "THE", "OF", "DE", "AND"))
            or re.match(r"^(?:LLC|INC\.?|JR\.?|SR\.?|II|III|TRUST|TRUSTEE|ESTATE|HEIRS|ET AL|LIVING TRUST|REVOCABLE|REALTY|PARTNERSHIP)\b", mail_lines[0], re.I)
            or ("," in mail_lines[0] and not re.search(r"\b[A-Z]{2}\s+\d{5}\b", mail_lines[0]))
        ):
            owner = f"{owner} {mail_lines[0]}".strip()
            addr_start = 1
    mailing_addr = ", ".join(mail_lines[addr_start:]) if mail_lines[addr_start:] else None

    key, map_s, lot_s, aliases, is_on = canonical_map_lot(map_lot_raw)
    return {
        "account": account,
        "owner": owner,
        "mailing_addr": mailing_addr,
        "situs_addr": situs,
        "map_lot_raw": map_lot_raw,
        "canonical_key": key,
        "map": map_s,
        "lot": lot_s,
        "alias_keys": aliases,
        "is_building_only_on": is_on,
        "taxacres": acres,
        "land_value": land,
        "building_value": bldg,
        "exempt_value": exempt,
        "total_value": total,
        "tax_amount": tax,
        "exemptions": exemptions,
        "deed_ref": " ".join(deed_parts) if deed_parts else None,
    }


def parse_commitment(pdf_path: str = C.COMMITMENT_PDF) -> dict:
    txt = subprocess.check_output(["pdftotext", "-layout", pdf_path, "-"], text=True)
    mil_m = _MIL_RE.search(txt)
    mil_rate = mil_m.group(1) if mil_m else None
    date_m = _DATE_RE.search(txt[:300])
    book_date = date_m.group(1) if date_m else None

    records = []
    printed_final = None
    cur_hdr = None
    cur_body: list[str] = []

    def flush():
        nonlocal cur_hdr, cur_body
        if cur_hdr is not None:
            records.append(_parse_block(*cur_hdr, cur_body))
            cur_hdr = None
            cur_body = []

    for page in txt.split("\f"):
        lines = page.splitlines()
        in_table = False
        for line in lines:
            if re.match(r"^\s*Account\s+Name\s*&\s*Address", line):
                in_table = True
                continue
            fm = _FINAL_RE.match(line)
            if fm:
                flush()
                printed_final = {
                    "land": int(fm.group(1).replace(",", "")),
                    "building": int(fm.group(2).replace(",", "")),
                    "exempt": int(fm.group(3).replace(",", "")),
                    "total": int(fm.group(4).replace(",", "")),
                    "tax": fm.group(5).replace(",", ""),
                }
                in_table = False
                continue
            if not in_table:
                continue
            if re.match(r"^\s*(?:Page Totals:|Subtotals:|Land\s+Building\s+Exempt)", line):
                flush()
                in_table = False
                continue
            hm = _HEADER_RE.match(line)
            if hm:
                flush()
                cur_hdr = (
                    int(hm.group(1)),
                    hm.group(2),
                    int(hm.group(3).replace(",", "")),
                    int(hm.group(4).replace(",", "")),
                    int(hm.group(5).replace(",", "")),
                    int(hm.group(6).replace(",", "")),
                    hm.group(7).replace(",", ""),
                )
                cur_body = []
            elif cur_hdr is not None:
                cur_body.append(line)
        flush()

    sum_land = sum(r["land_value"] for r in records)
    sum_bldg = sum(r["building_value"] for r in records)
    sum_exempt = sum(r["exempt_value"] for r in records)
    sum_total = sum(r["total_value"] for r in records)
    sum_tax = sum((Decimal(r["tax_amount"]) for r in records), Decimal("0.00"))
    total_acres = round(sum(r["taxacres"] or 0.0 for r in records), 2)

    reconciled = (
        printed_final is not None
        and sum_land == printed_final["land"]
        and sum_bldg == printed_final["building"]
        and sum_exempt == printed_final["exempt"]
        and sum_total == printed_final["total"]
        and str(sum_tax) == printed_final["tax"]
    )
    if not reconciled:
        raise RuntimeError(
            f"Tax roll FAILED reconciliation!\n"
            f"  parsed : land={sum_land} bldg={sum_bldg} ex={sum_exempt} tot={sum_total} tax={sum_tax}\n"
            f"  printed: {printed_final}"
        )

    out = {
        "source_pdf": os.path.basename(pdf_path),
        "source_url": C.COMMITMENT_URL,
        "book_date": book_date,
        "mil_rate": mil_rate,
        "record_count": len(records),
        "with_map_lot": sum(1 for r in records if r["canonical_key"]),
        "without_map_lot": [r["account"] for r in records if not r["canonical_key"]],
        "total_taxacres": total_acres,
        "totals_parsed": {
            "land": sum_land,
            "building": sum_bldg,
            "exempt": sum_exempt,
            "total": sum_total,
            "tax": str(sum_tax),
        },
        "totals_printed": printed_final,
        "reconciled": reconciled,
        "records": records,
    }
    C.ensure_dirs()
    with open(TAX_ROLL_JSON, "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    data = parse_commitment()
    print(f"Wrote {TAX_ROLL_JSON}")
    print(f"  records      : {data['record_count']} (with map/lot: {data['with_map_lot']}, missing: {len(data['without_map_lot'])})")
    print(f"  mil_rate     : {data['mil_rate']}  date={data['book_date']}")
    print(f"  total_acres  : {data['total_taxacres']}")
    print(f"  reconciled   : {data['reconciled']}  totals={data['totals_parsed']}")
    if data["without_map_lot"]:
        print("  missing map/lot accounts:")
        for r in data["records"]:
            if not r["canonical_key"]:
                print(f"    acct={r['account']} owner={r['owner']} ac={r['taxacres']} situs={r['situs_addr']} tot={r['total_value']} deed={r['deed_ref']}")
    print("  special/alias/ON accounts:")
    for r in data["records"]:
        if r["is_building_only_on"] or r["alias_keys"] or (r["map_lot_raw"] and re.search(r"[,&(+]", r["map_lot_raw"])) or (r["map_lot_raw"] and len(r["map_lot_raw"]) > 11):
            print(f"    acct={r['account']} raw={r['map_lot_raw']} key={r['canonical_key']} aliases={r['alias_keys']} ON={r['is_building_only_on']} ac={r['taxacres']} owner={r['owner'][:35]}")
    # Check railroad / CMP
    print("  CMP / Railroad accounts:")
    for r in data["records"]:
        if re.search(r"CENTRAL MAINE|RAILROAD|RAILWAY|MAINE CENTRAL", (r["owner"] or "") + " " + (r["situs_addr"] or ""), re.I):
            print(f"    acct={r['account']} raw={r['map_lot_raw']} key={r['canonical_key']} ac={r['taxacres']} owner={r['owner']}")
