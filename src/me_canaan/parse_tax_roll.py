"""Parse & reconcile Canaan, ME 2026 Real Estate Tax Commitment Book PDF."""
from __future__ import annotations
import json
import os
import re
from decimal import Decimal
from typing import Dict, List, Optional

import pymupdf

import config as C
from geo_utils import ensure_dir, norm_lot_code, norm_map_code


MONEY_RE = re.compile(r"^-?\d{1,3}(?:,\d{3})*$")
TAX_RE = re.compile(r"^-?\d{1,3}(?:,\d{3})*\.\d{2}$")
MAP_LOT_RE = re.compile(
    r"^(U?\d{1,3}[A-Z]?)-([A-Z0-9]+(?:-[A-Z0-9]+)*)$",
    re.IGNORECASE,
)
DEED_RE = re.compile(r"^B\d+P\d+", re.IGNORECASE)
ACRES_RE = re.compile(r"^\d+(?:\.\d+)?$")


def _to_int(s: str) -> int:
    return int(s.replace(",", ""))


def _to_dec(s: str) -> Decimal:
    return Decimal(s.replace(",", ""))


def _group_words_by_row(page: pymupdf.Page, y_tol: float = 2.5) -> List[List[tuple]]:
    words = page.get_text("words")
    words.sort(key=lambda w: (w[1], w[0]))
    rows: List[List[tuple]] = []
    for w in words:
        if not rows or abs(w[1] - rows[-1][0][1]) > y_tol:
            rows.append([w])
        else:
            rows[-1].append(w)
    for r in rows:
        r.sort(key=lambda w: w[0])
    return rows


def _is_account_header(row: List[tuple]) -> bool:
    """Detect row starting an account: acct int around x<80 + 5 right-col numeric values."""
    if len(row) < 6:
        return False
    if row[0][0] > 81.5:
        return False
    if not re.fullmatch(r"\d+", row[0][4]):
        return False
    # Rightmost 5 tokens must be Land, Building, Exemption, Assessment (int), Tax (decimal)
    tail = [w[4] for w in row[-5:]]
    if not (
        MONEY_RE.match(tail[0])
        and MONEY_RE.match(tail[1])
        and MONEY_RE.match(tail[2])
        and MONEY_RE.match(tail[3])
        and TAX_RE.match(tail[4])
    ):
        return False
    # Ensure rightmost token is in the Tax column (x0 >= 500)
    if row[-1][0] < 495:
        return False
    return True


def _parse_map_lot_token(raw: str) -> List[dict]:
    """Parse raw map_lot_raw field (may have comma, '&', or space-separated multi-lots)."""
    cleaned = raw.strip().upper()
    if not cleaned:
        return []
    # First detect leading map code for '&' continuations (e.g. '010-042-A&B', '001-064&65', '012-004 & 004-A')
    m_hdr = re.match(r"^(U?\d{1,3}[A-Z]?)-(.+)$", re.sub(r"\s+", " ", cleaned))
    if m_hdr and "&" in cleaned:
        mp = norm_map_code(m_hdr.group(1))
        rhs = m_hdr.group(2).strip()
        parts = [p.strip() for p in re.split(r"\s*&\s*", rhs) if p.strip()]
        out = []
        base_lot_num = None
        base_sub_prefix = None
        for idx, pt in enumerate(parts):
            pt_n = re.sub(r"\s+", "", pt)
            if re.fullmatch(r"\(\d+[A-Z]*\)", pt_n):
                continue
            is_on = bool(re.search(r"-ON\d*$", pt_n))
            pt_core = re.sub(r"-ON\d*$", "", pt_n)
            # Only treat pt as specifying a new map code if it matches the exact town map prefix format (e.g. 007-037)
            if idx > 0 and re.fullmatch(r"(?:U\d\d|0\d\d|\d\d[A-Z])-\d{3}(?:-[A-Z0-9]+)*", pt_core):
                mm, ll = pt_core.split("-", 1)
                mp_i = norm_map_code(mm)
                lt_i = norm_lot_code(ll)
            elif idx > 0 and base_lot_num and re.fullmatch(r"[A-Z]", pt_core):
                mp_i = mp
                lt_i = norm_lot_code(f"{base_lot_num}-{pt_core}")
            elif idx > 0 and base_sub_prefix and re.fullmatch(r"\d+[A-Z]", pt_core) and len(parts[0].split("-")) >= 2 and re.fullmatch(r"0\d[A-Z]?", pt_core):
                mp_i = mp
                lt_i = norm_lot_code(f"{base_sub_prefix}-{pt_core}")
            else:
                mp_i = mp
                lt_i = norm_lot_code(pt_core)
            if idx == 0:
                toks0 = lt_i.split("-")
                mb = re.match(r"^(\d+)", toks0[0])
                if mb:
                    base_lot_num = mb.group(1)
                if len(toks0) >= 2 and re.fullmatch(r"\d+[A-Z]?", toks0[1]):
                    base_sub_prefix = toks0[0]
            if lt_i:
                out.append({"raw": pt, "map": mp_i, "lot": lt_i, "is_on": is_on, "key": f"{mp_i}-{lt_i}"})
        if out:
            return out

    tokens = [t.strip() for t in re.split(r"[,;]+", cleaned) if t.strip()]
    out = []
    for tok in tokens:
        tok_n = re.sub(r"\s+", "", tok)
        is_on = bool(re.search(r"-ON\d*$", tok_n))
        m = MAP_LOT_RE.match(tok_n)
        if m:
            mp = norm_map_code(m.group(1))
            lt = norm_lot_code(m.group(2))
            if lt:
                out.append({
                    "raw": tok,
                    "map": mp,
                    "lot": lt,
                    "is_on": is_on,
                    "key": f"{mp}-{lt}",
                })
        else:
            m2 = re.match(r"^(U?\d{1,3}[A-Z]?)[-/ ]([A-Z0-9\-]+)$", tok.strip(), re.I)
            if m2:
                mp = norm_map_code(m2.group(1))
                lt = norm_lot_code(m2.group(2))
                if lt:
                    out.append({
                        "raw": tok,
                        "map": mp,
                        "lot": lt,
                        "is_on": is_on,
                        "key": f"{mp}-{lt}",
                    })
    return out


def parse_commitment_book(pdf_path: str = C.COMMITMENT_PDF_PATH) -> dict:
    doc = pymupdf.open(pdf_path)
    accounts: List[dict] = []
    page_mismatches = []
    final_totals = None
    mil_rate = None

    for p_idx in range(len(doc)):
        page = doc[p_idx]
        pno = p_idx + 1
        rows = _group_words_by_row(page)
        page_accounts: List[dict] = []
        page_tot_printed = None

        cur = None
        for r in rows:
            txt = " ".join(w[4] for w in r)
            if "Real Estate Tax Commitment Book" in txt and mil_rate is None:
                m = re.search(r"-\s*(\d+\.\d+)", txt)
                if m:
                    mil_rate = float(m.group(1))
                continue
            if (
                txt.startswith("Canaan Real Estate")
                or "Tax Commitment" in txt
                or txt.startswith("Account Name & Address")
                or re.fullmatch(r"Page\s+\d+", txt)
                or re.fullmatch(r"\d+\s+Page", txt)
                or re.fullmatch(r"\d{2}/\d{2}/\d{4}", txt)
                or re.fullmatch(r"\d+:\d+\s+[AP]M", txt)
                or txt in ("Land Building Exempt Total Tax", "Land Building Exemption Assessment Tax")
            ):
                continue

            if "Page Totals:" in txt:
                if cur is not None:
                    page_accounts.append(cur)
                    cur = None
                nums = [w[4] for w in r if MONEY_RE.match(w[4]) or TAX_RE.match(w[4])]
                if len(nums) == 5:
                    page_tot_printed = {
                        "land": _to_int(nums[0]),
                        "building": _to_int(nums[1]),
                        "exempt": _to_int(nums[2]),
                        "total": _to_int(nums[3]),
                        "tax": str(_to_dec(nums[4])),
                    }
                continue

            if "Final Totals:" in txt:
                if cur is not None:
                    page_accounts.append(cur)
                    cur = None
                nums = [w[4] for w in r if MONEY_RE.match(w[4]) or TAX_RE.match(w[4])]
                if len(nums) == 5:
                    final_totals = {
                        "land": _to_int(nums[0]),
                        "building": _to_int(nums[1]),
                        "exempt": _to_int(nums[2]),
                        "total": _to_int(nums[3]),
                        "tax": str(_to_dec(nums[4])),
                    }
                continue

            if _is_account_header(r):
                if cur is not None:
                    page_accounts.append(cur)
                acct_id = int(r[0][4])
                land, bldg, exmp, assmt = (_to_int(r[k][4]) for k in (-5, -4, -3, -2))
                tax_s = str(_to_dec(r[-1][4]))
                name_words = [w[4] for w in r[1:-5] if w[0] < 230]
                cur = {
                    "account": acct_id,
                    "page": pno,
                    "owner_lines": [" ".join(name_words).strip()] if name_words else [],
                    "addr_lines": [],
                    "left_lines": [],  # lines after tree-growth block: situs, map_lot, deed
                    "saw_tree_or_gap": False,
                    "acres": None,
                    "soft_acres": 0.0,
                    "mixed_acres": 0.0,
                    "hard_acres": 0.0,
                    "land_value": land,
                    "building_value": bldg,
                    "exempt_value": exmp,
                    "total_value": assmt,
                    "tax_amount": tax_s,
                    "exemptions": [],
                    "y_prev": r[0][1],
                }
                continue

            if cur is None:
                continue

            y_now = r[0][1]
            left_words = [w[4] for w in r if 75 <= w[0] < 205]
            mid_words = [w[4] for w in r if 205 <= w[0] < 350]
            right_words = [w[4] for w in r if w[0] >= 350]

            mid_txt = " ".join(mid_words).strip()
            if mid_txt.startswith("Acres ") or mid_txt == "Acres":
                nums = [w[4] for w in r if 240 <= w[0] < 340 and ACRES_RE.match(w[4])]
                if nums:
                    cur["acres"] = float(nums[0])
                cur["saw_tree_or_gap"] = True
            elif mid_txt.startswith("Soft:"):
                nums = [w[4] for w in r if 240 <= w[0] < 330 and ACRES_RE.match(w[4])]
                if nums:
                    cur["soft_acres"] = float(nums[0])
                cur["saw_tree_or_gap"] = True
            elif mid_txt.startswith("Mixed:"):
                nums = [w[4] for w in r if 240 <= w[0] < 330 and ACRES_RE.match(w[4])]
                if nums:
                    cur["mixed_acres"] = float(nums[0])
                cur["saw_tree_or_gap"] = True
            elif mid_txt.startswith("Hard:"):
                nums = [w[4] for w in r if 240 <= w[0] < 330 and ACRES_RE.match(w[4])]
                if nums:
                    cur["hard_acres"] = float(nums[0])
                cur["saw_tree_or_gap"] = True

            # Vertical gap >= 16 pt marks transition from mailing address to situs/map_lot/deed
            if (y_now - cur["y_prev"]) >= 16.0:
                cur["saw_tree_or_gap"] = True
            cur["y_prev"] = y_now

            if right_words:
                rt = " ".join(right_words).strip()
                if rt and not re.fullmatch(r"[\d,]+", rt):
                    cur["exemptions"].append(rt)

            if left_words:
                lt = " ".join(left_words).strip()
                if cur["saw_tree_or_gap"]:
                    cur["left_lines"].append(lt)
                else:
                    cur["addr_lines"].append(lt)

        if cur is not None:
            page_accounts.append(cur)

        # Reconcile page totals
        if page_tot_printed is not None:
            p_land = sum(a["land_value"] for a in page_accounts)
            p_bldg = sum(a["building_value"] for a in page_accounts)
            p_exmp = sum(a["exempt_value"] for a in page_accounts)
            p_tot = sum(a["total_value"] for a in page_accounts)
            p_tax = sum(_to_dec(a["tax_amount"]) for a in page_accounts)
            if (
                p_land != page_tot_printed["land"]
                or p_bldg != page_tot_printed["building"]
                or p_exmp != page_tot_printed["exempt"]
                or p_tot != page_tot_printed["total"]
                or p_tax != _to_dec(page_tot_printed["tax"])
            ):
                page_mismatches.append({
                    "page": pno,
                    "printed": page_tot_printed,
                    "parsed": {
                        "land": p_land,
                        "building": p_bldg,
                        "exempt": p_exmp,
                        "total": p_tot,
                        "tax": str(p_tax),
                    },
                    "n_accts": len(page_accounts),
                })

        accounts.extend(page_accounts)

    # Finalize fields for each account
    clean_accounts = []
    for a in accounts:
        owner = " ".join(a["owner_lines"]).strip()
        # Separate mailing address lines from any situs/map_lot/deed lines that slipped before gap
        all_left = a["addr_lines"] + a["left_lines"]
        # Identify map_lot_raw & deed_ref scanning from the end of left_lines (or all_left)
        situs = None
        map_lot_raw = None
        deed_ref = None
        map_lot_idx = None

        # Prefer scanning left_lines after mailing address
        cand_lines = a["left_lines"] if a["left_lines"] else all_left
        base_offset = len(a["addr_lines"]) if a["left_lines"] else 0

        for i in range(len(cand_lines) - 1, -1, -1):
            ln = cand_lines[i].strip()
            if deed_ref is None and DEED_RE.match(ln):
                deed_ref = ln
                continue
            if map_lot_raw is None and MAP_LOT_RE.match(re.sub(r"\s+", "", ln)):
                map_lot_raw = ln
                map_lot_idx = base_offset + i
                continue
            # Multi-lot comma- or ampersand-separated line
            if map_lot_raw is None and ("," in ln or "&" in ln) and _parse_map_lot_token(ln):
                map_lot_raw = ln
                map_lot_idx = base_offset + i
                continue

        # Also check last line before deed if map_lot has unusual pattern (e.g. "001-012 001-013")
        if map_lot_raw is None and a["left_lines"]:
            for i in range(len(a["left_lines"]) - 1, -1, -1):
                ln = a["left_lines"][i].strip()
                if DEED_RE.match(ln):
                    continue
                if re.search(r"\bU?\d{1,3}[A-Z]?-\d+", ln, re.I):
                    map_lot_raw = ln
                    map_lot_idx = base_offset + i
                    break

        if map_lot_idx is not None:
            mail_lines = a["addr_lines"]
            after_mail = [ln for idx, ln in enumerate(all_left) if idx >= len(mail_lines) and idx < map_lot_idx and not DEED_RE.match(ln)]
            if after_mail:
                situs = " ".join(after_mail).strip()
            mailing = ", ".join(mail_lines).strip() if mail_lines else None
        else:
            # No map/lot found (likely utility or special account)
            mail_lines = a["addr_lines"]
            mailing = ", ".join(mail_lines).strip() if mail_lines else None
            if a["left_lines"]:
                rem = [ln for ln in a["left_lines"] if not DEED_RE.match(ln)]
                if rem:
                    situs = " ".join(rem).strip()

        # Check if mailing actually absorbed situs when no gap existed (rare)
        lots = _parse_map_lot_token(map_lot_raw) if map_lot_raw else []
        clean_accounts.append({
            "account": a["account"],
            "page": a["page"],
            "owner": owner,
            "mailing_addr": mailing,
            "situs_addr": situs,
            "map_lot_raw": map_lot_raw,
            "map_lots": lots,
            "map": lots[0]["map"] if lots else None,
            "lot": lots[0]["lot"] if lots else None,
            "is_on": any(x["is_on"] for x in lots),
            "deed_ref": deed_ref,
            "acres": a["acres"],
            "tree_growth_acres": round(a["soft_acres"] + a["mixed_acres"] + a["hard_acres"], 4),
            "land_value": a["land_value"],
            "building_value": a["building_value"],
            "exempt_value": a["exempt_value"],
            "total_value": a["total_value"],
            "tax_amount": a["tax_amount"],
            "exemptions": a["exemptions"],
        })

    # Reconcile final totals
    s_land = sum(a["land_value"] for a in clean_accounts)
    s_bldg = sum(a["building_value"] for a in clean_accounts)
    s_exmp = sum(a["exempt_value"] for a in clean_accounts)
    s_tot = sum(a["total_value"] for a in clean_accounts)
    s_tax = sum(_to_dec(a["tax_amount"]) for a in clean_accounts)

    exact_match = (
        final_totals is not None
        and s_land == final_totals["land"]
        and s_bldg == final_totals["building"]
        and s_exmp == final_totals["exempt"]
        and s_tot == final_totals["total"]
        and s_tax == _to_dec(final_totals["tax"])
    )

    map_counts: Dict[str, int] = {}
    no_ml = []
    for a in clean_accounts:
        if a["map_lots"]:
            for ml in a["map_lots"]:
                map_counts[ml["map"]] = map_counts.get(ml["map"], 0) + 1
        else:
            no_ml.append({
                "account": a["account"],
                "owner": a["owner"],
                "situs": a["situs_addr"],
                "total_value": a["total_value"],
                "page": a["page"],
            })

    summary = {
        "source_pdf": os.path.basename(pdf_path),
        "source_url": C.COMMITMENT_URL,
        "pages": len(doc),
        "mil_rate": mil_rate,
        "n_accounts": len(clean_accounts),
        "n_unique_accounts": len({a["account"] for a in clean_accounts}),
        "n_with_map_lot": sum(1 for a in clean_accounts if a["map_lots"]),
        "n_without_map_lot": len(no_ml),
        "n_is_on": sum(1 for a in clean_accounts if a["is_on"]),
        "n_multi_lot": sum(1 for a in clean_accounts if len(a["map_lots"]) > 1),
        "page_mismatches": page_mismatches,
        "final_totals_printed": final_totals,
        "final_totals_parsed": {
            "land": s_land,
            "building": s_bldg,
            "exempt": s_exmp,
            "total": s_tot,
            "tax": str(s_tax),
        },
        "exact_reconciliation": exact_match,
        "map_counts": dict(sorted(map_counts.items())),
        "non_map_lot_accounts": no_ml,
    }

    ensure_dir(C.WORK_DIR)
    payload = {"summary": summary, "accounts": clean_accounts}
    with open(C.TAX_ROLL_JSON, "w") as f:
        json.dump(payload, f, indent=2)

    print(
        f"Parsed {len(clean_accounts)} accounts ({summary['n_unique_accounts']} unique) "
        f"from {len(doc)} pages (mil={mil_rate})."
    )
    print(f"  With map/lot: {summary['n_with_map_lot']} | Without: {summary['n_without_map_lot']} | -ON: {summary['n_is_on']} | multi-lot: {summary['n_multi_lot']}")
    print(f"  Page mismatches: {len(page_mismatches)} | Final totals exact match: {exact_match}")
    print(f"  Parsed totals: land=${s_land:,}, bldg=${s_bldg:,}, exempt=${s_exmp:,}, total=${s_tot:,}, tax=${s_tax:,.2f}")
    if final_totals:
        print(f"  Printed totals: {final_totals}")
    print(f"  Map counts: {summary['map_counts']}")
    if no_ml:
        print(f"  No map/lot accounts: {no_ml[:15]}")
    return payload


if __name__ == "__main__":
    parse_commitment_book()
