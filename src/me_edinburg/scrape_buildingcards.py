"""Scrape all building cards from http://hamlinassociatesinc.com/Edinburg/BuildingCard.aspx.

Caches raw HTML under data/edinburg/work/buildingcards_html/ and writes structured
JSON to data/edinburg/work/buildingcards_2026.json.
"""
from __future__ import annotations

import http.cookiejar
import json
import os
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime
from bs4 import BeautifulSoup

import config as C

BLDGCARD_URL = "http://hamlinassociatesinc.com/Edinburg/BuildingCard.aspx"
OUT_JSON = os.path.join(C.WORK_DIR, "buildingcards_2026.json")
HTML_DIR = os.path.join(C.WORK_DIR, "buildingcards_html")


def _clean(s: str | None) -> str:
    return re.sub(r"\s+", " ", (s or "").replace("\xa0", " ")).strip()


def _int_val(s: str | None) -> int | None:
    s = _clean(s).replace("$", "").replace(",", "")
    if not s:
        return None
    try:
        return int(round(float(s)))
    except ValueError:
        return None


def _float_val(s: str | None) -> float | None:
    s = _clean(s).replace("$", "").replace(",", "")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _hidden_fields(soup: BeautifulSoup) -> dict[str, str]:
    return {
        i["name"]: i.get("value", "")
        for i in soup.find_all("input")
        if i.get("name") and i.get("type") == "hidden"
    }


def _post(opener, data: dict[str, str], retries: int = 3) -> str:
    body = urllib.parse.urlencode(data).encode("utf-8")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                BLDGCARD_URL,
                data=body,
                headers={
                    "User-Agent": "landstats-digitizer/1.0",
                    "Content-Type": "application/x-www-form-urlencoded",
                },
            )
            return opener.open(req, timeout=45).read().decode("utf-8", "replace")
        except Exception as e:
            if attempt == retries - 1:
                raise
            print(f"  retry {attempt + 1} after {e}", flush=True)
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def _extract_grid_rows(soup: BeautifulSoup) -> tuple[list[dict], list[int]]:
    tbl = soup.find("table", id="GridView1")
    if not tbl:
        return [], []
    rows = []
    pages = set()
    for tr in tbl.find_all("tr", recursive=False):
        tds = tr.find_all("td", recursive=False)
        if not tds:
            continue
        page_links = tr.find_all("a", href=re.compile(r"Page\$(\d+)"))
        if page_links:
            for a in page_links:
                m = re.search(r"Page\$(\d+)", a.get("href", ""))
                if m:
                    pages.add(int(m.group(1)))
            continue
        sel = tr.find("a", href=re.compile(r"Select\$(\d+)"))
        if not sel:
            continue
        m = re.search(r"Select\$(\d+)", sel.get("href", ""))
        vals = [_clean(td.get_text(" ")) for td in tds]
        if len(vals) < 8:
            continue
        rows.append({
            "select_arg": f"Select${m.group(1)}",
            "id": vals[1],
            "account_num": vals[2],
            "name": vals[3],
            "address1": vals[4],
            "city": vals[5],
            "state": vals[6],
            "zip": vals[7],
        })
    return rows, sorted(pages)


def _parse_stories(s: str | None) -> float | None:
    if not s:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    return float(m.group(1)) if m else None


def _parse_baths(plumbing_str: str | None, bathrooms_str: str | None) -> tuple[int | None, int | None]:
    full, half = None, None
    if bathrooms_str:
        m = re.search(r"(\d+)(?:\.(\d+))?", bathrooms_str)
        if m:
            full = int(m.group(1))
            if m.group(2) and int(m.group(2)) > 0:
                half = 1
    if plumbing_str and full is None:
        # e.g., "1 (1/2) Baths", "2 Baths", "1 Full 1 Half", "1 (3/4)"
        m = re.search(r"(\d+)\s*\(\s*1/2\s*\)", plumbing_str)
        if m:
            full = int(m.group(1))
            half = 1
        else:
            m2 = re.search(r"(\d+(?:\.\d+)?)\s*Bath", plumbing_str, re.I)
            if m2:
                val = float(m2.group(1))
                full = int(val)
                if val - full >= 0.4:
                    half = 1
            elif re.search(r"\b1\s*Bath\b", plumbing_str, re.I):
                full = 1
        mh = re.search(r"(\d+)\s*Half", plumbing_str, re.I)
        if mh:
            half = int(mh.group(1))
    if re.search(r"2pc\s*Bath", plumbing_str or "", re.I) and full is None:
        full, half = 0, 1
    return full, half


def parse_bldg_html(html: str, grid_row: dict) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    spans = {}
    for el in soup.find_all("span"):
        sid = el.get("id")
        if sid and sid.startswith("FormView1_"):
            spans[sid.replace("FormView1_", "")] = _clean(el.get_text(" "))

    def g(key: str) -> str | None:
        v = spans.get(key)
        return v if v else None

    # Story/Area rows (up to 6 rows in FormView1)
    story_rows = [
        ("Label62", "Label63", "Label64", "Label65"),
        ("Label66", "Label67", "Label68", "Label69"),
        ("Label70", "Label71", "Label72", "Label73"),  # note: inspect if Label72/73 shifted
        ("Label74", "Label75", "Label76", "Label77"),
        ("Label78", "Label79", "Label80", "Label81"),
        ("Label82", "Label83", "Label84", "Label85"),
    ]
    components = []
    for k_st, k_gr, k_ar, k_cr in story_rows:
        st, gr, ar, cr = g(k_st), g(k_gr), _int_val(g(k_ar)), _int_val(g(k_cr))
        if st or (ar and ar > 0) or (cr and cr > 0):
            components.append({"code": st, "grade": gr, "area": ar, "cost_rep": cr})

    # Compute main living area vs porches/decks/etc.
    non_living_codes = {"EP", "OP", "CP", "DK", "DECK", "PATIO", "GAR", "ATT", "SHED", "BSM", "FB", "UB", "SP", "P", "PAV", "PORCH", "ENC", "WOOD"}
    living_sqft = 0
    total_comp_sqft = 0
    main_stories = None
    for comp in components:
        code_u = (comp["code"] or "").upper().strip()
        ar = comp["area"] or 0
        total_comp_sqft += ar
        if main_stories is None and re.match(r"^\d+(?:\.\d+)?\s*ST", code_u):
            main_stories = _parse_stories(code_u)
        if code_u not in non_living_codes and re.match(r"^(?:\d+(?:\.\d+)?\s*ST|MH|DW|SW|CAPE|COL|RANCH|CONDO|CAMP|CABIN|OFF|COMM|RET|RES|APT|DUP)", code_u):
            living_sqft += ar

    # Also support mobile-home dimensions stored in Label86 (type), Label87 (L), Label88 (W)
    mh_type, mh_l, mh_w = g("Label86"), _float_val(g("Label87")), _float_val(g("Label88"))
    mh_sqft = int(round(mh_l * mh_w)) if (mh_type and mh_l and mh_w and mh_l > 0 and mh_w > 0) else None
    if mh_sqft and not living_sqft:
        living_sqft = mh_sqft
        total_comp_sqft = (total_comp_sqft or 0) + mh_sqft
        if main_stories is None:
            main_stories = 1.0

    # Check labeled Year Built / First Floor / Second Floor / Bedrooms / Bathrooms
    year_built = _int_val(g("Label123"))
    first_floor = _int_val(g("Label124"))
    second_floor = _int_val(g("Label125"))
    bedrooms = _int_val(g("Label126"))
    bathrooms_raw = g("Label127")

    # Sanity-check label positions using HTML table adjacency in case IDs differ
    plumbing = g("Label36")
    full_baths, half_baths = _parse_baths(plumbing, bathrooms_raw)

    # Parse outbuildings (rows starting at Label185, 206, 227/228, 248, 269)
    # Use HTML text lines between "Outbuilding" and "Return" for safe extraction too
    text_lines = [_clean(l) for l in soup.get_text("\n").splitlines() if _clean(l)]
    outb_names = []
    for k_nm, k_sz, k_ar, k_rcn in [
        ("Label185", "Label196", "Label197", "Label203"),
        ("Label206", "Label217", "Label218", "Label226"),
        ("Label228", "Label238", "Label239", "Label247"),
        ("Label248", "Label259", "Label260", "Label268"),
        ("Label269", "Label280", "Label281", "Label289"),
    ]:
        nm = g(k_nm)
        ar = _int_val(g(k_ar))
        rcn = _float_val(g(k_rcn))
        if nm or (rcn and rcn > 0):
            outb_names.append({"type": nm, "size": g(k_sz), "area": ar, "rcnld": rcn})

    bldg_val = _int_val(g("Label117"))
    outb_val = _int_val(g("Label116"))
    cost_less_dep = _int_val(g("Label115"))
    grade = g("Label17")

    return {
        "grid_id": grid_row["id"],
        "account_num": g("lblAccount") or grid_row["account_num"],
        "owner_name": g("Label57") or grid_row["name"],
        "foundation": g("Label1"),
        "basement": g("Label29"),
        "framing": g("Label30"),
        "roof": g("Label31"),
        "interior": g("Label32"),
        "exterior": g("Label33"),
        "floors": g("Label34"),
        "heating": g("Label35"),
        "plumbing": plumbing,
        "lighting": g("Label37"),
        "grade": grade,
        "stories_raw": g("Label62"),
        "num_floors": main_stories,
        "main_area_sqft": living_sqft or None,
        "mh_size": f"{int(mh_l)}x{int(mh_w)}" if mh_sqft else None,
        "total_comp_sqft": total_comp_sqft or None,
        "first_floor_sqft": first_floor,
        "second_floor_sqft": second_floor,
        "year_built": year_built,
        "bedrooms": bedrooms,
        "bathrooms_raw": bathrooms_raw,
        "full_baths": full_baths,
        "half_baths": half_baths,
        "components": components,
        "outbuildings": outb_names,
        "cost_less_dep": cost_less_dep,
        "outbuildings_value": outb_val,
        "total_building_value": bldg_val,
        "condition_pct": _int_val(g("Label112")),
        "raw_spans": {k: v for k, v in spans.items() if v},
    }


def main():
    os.makedirs(HTML_DIR, exist_ok=True)
    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))

    print(f"Fetching {BLDGCARD_URL} ...", flush=True)
    page1_html = opener.open(BLDGCARD_URL, timeout=45).read().decode("utf-8", "replace")
    soup1 = BeautifulSoup(page1_html, "html.parser")
    rows1, other_pages = _extract_grid_rows(soup1)
    all_pages = sorted(set([1] + other_pages))
    print(f"Found pages: {all_pages} (page 1 has {len(rows1)} rows)", flush=True)

    all_cards = []
    for pno in all_pages:
        if pno == 1:
            page_html = page1_html
        else:
            data = _hidden_fields(soup1)
            data["__EVENTTARGET"] = "GridView1"
            data["__EVENTARGUMENT"] = f"Page${pno}"
            page_html = _post(opener, data)
        soup_p = BeautifulSoup(page_html, "html.parser")
        rows_p, _ = _extract_grid_rows(soup_p)
        print(f"Page {pno}: {len(rows_p)} rows", flush=True)
        for gr in rows_p:
            cache_path = os.path.join(HTML_DIR, f"{gr['account_num']}_{gr['id']}.html")
            if os.path.exists(cache_path) and os.path.getsize(cache_path) > 1000:
                card_html = open(cache_path, "r", encoding="utf-8").read()
            else:
                data = _hidden_fields(soup_p)
                data["__EVENTTARGET"] = "GridView1"
                data["__EVENTARGUMENT"] = gr["select_arg"]
                card_html = _post(opener, data)
                with open(cache_path, "w", encoding="utf-8") as f:
                    f.write(card_html)
                time.sleep(0.08)
            all_cards.append(parse_bldg_html(card_html, gr))
        print(f"  -> total building cards so far: {len(all_cards)}", flush=True)

    out = {
        "source_url": BLDGCARD_URL,
        "scraped_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_cards": len(all_cards),
        "cards": all_cards,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(
        f"Saved {OUT_JSON}: {len(all_cards)} cards | "
        f"bldg_val>0={sum(1 for c in all_cards if (c['total_building_value'] or 0) > 0)} | "
        f"sqft={sum(1 for c in all_cards if c['main_area_sqft'])} | "
        f"yr={sum(1 for c in all_cards if c['year_built'])} | "
        f"beds={sum(1 for c in all_cards if c['bedrooms'])} | "
        f"full_bath={sum(1 for c in all_cards if c['full_baths'] is not None)} | "
        f"half_bath={sum(1 for c in all_cards if c['half_baths'] is not None)} | "
        f"floors={sum(1 for c in all_cards if c['num_floors'])} | "
        f"heating={sum(1 for c in all_cards if c['heating'])} | "
        f"roof={sum(1 for c in all_cards if c['roof'])} | "
        f"found={sum(1 for c in all_cards if c['foundation'])} | "
        f"ext={sum(1 for c in all_cards if c['exterior'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
