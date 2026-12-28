"""Scrape all property record cards from http://hamlinassociatesinc.com/Edinburg/LandCard.aspx.

Caches raw HTML pages under data/edinburg/work/landcards_html/ and parses exact
ASP.NET FormView1_* span IDs into data/edinburg/work/landcards_2026.json.
"""
from __future__ import annotations

import glob
import http.cookiejar
import json
import os
import re
import time
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from bs4 import BeautifulSoup

import config as C

LANDCARD_URL = "http://hamlinassociatesinc.com/Edinburg/LandCard.aspx"
OUT_JSON = os.path.join(C.WORK_DIR, "landcards_2026.json")
HTML_DIR = os.path.join(C.WORK_DIR, "landcards_html")


def _clean(s: str | None) -> str:
    return re.sub(r"\s+", " ", (s or "").replace("\xa0", " ")).strip()


def _money(s: str | None) -> int | None:
    s = _clean(s).replace("$", "").replace(",", "")
    if not s or s in ("-", "--"):
        return None
    try:
        return int(round(float(s)))
    except ValueError:
        return None


def _float(s: str | None) -> float | None:
    s = _clean(s).replace("$", "").replace(",", "").replace("ac", "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_date(s: str | None) -> str | None:
    s = _clean(s)
    if not s:
        return None
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%m/%d/%Y", "%m-%d-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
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
                LANDCARD_URL,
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


def parse_card_html(html: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    sp: dict[str, str] = {}
    for el in soup.find_all("span"):
        sid = el.get("id") or ""
        if sid.startswith("FormView1_"):
            v = _clean(el.get_text(" "))
            if v:
                sp[sid.replace("FormView1_", "")] = v
    g = sp.get

    sales = []
    for k_ow, k_dt, k_bk, k_pg, k_pr in [
        ("Label37", "Label53", "Label43", "Label48", "Label59"),
        ("Label38", "Label54", "Label44", "Label49", "Label60"),
        ("Label39", "Label55", "Label45", "Label50", "Label61"),
        ("Label42", "Label65", "Label30", "Label31", "Label64"),
    ]:
        ow, dt, bk, pg, pr = g(k_ow), g(k_dt), g(k_bk), g(k_pg), _money(g(k_pr))
        if ow or dt or bk or pg or pr:
            sales.append({
                "owner": ow,
                "date_raw": dt,
                "date": _parse_date(dt),
                "book": bk,
                "page": pg,
                "sale_price": pr,
            })

    dated = [s for s in sales if s["date"]]
    priced = [s for s in sales if s["date"] and (s["sale_price"] or 0) > 0]
    bp = [s for s in sales if s["book"] and s["page"]]
    latest_transfer = max(dated, key=lambda s: (s["date"], s["sale_price"] or 0)) if dated else None
    latest_sale = max(priced, key=lambda s: s["date"]) if priced else None
    latest_bp = (
        latest_transfer
        if (latest_transfer and latest_transfer["book"] and latest_transfer["page"])
        else (bp[-1] if bp else None)
    )

    mp, lt, sf, oc = g("MapLabel") or "", g("Label2") or "", g("Label3") or "00", g("Label4") or "00"
    mlr = f"{mp.zfill(2)}-{lt.zfill(2)}-{sf.zfill(2)}-{oc.zfill(2)}"
    return {
        "map_lot_raw": mlr,
        "account_num": g("Label9"),
        "map": mp,
        "lot": lt,
        "suffix": sf,
        "on_code": oc,
        "owner_name": g("NameLabel"),
        "co_owner": g("Label5"),
        "mail_addr1": g("Label1"),
        "mail_city": g("Label6"),
        "mail_state": g("Label7"),
        "mail_zip": g("Label8"),
        "situs_addr": g("PhysLocLabel"),
        "parcel_acres": _float(g("Label77")),
        "base_type": g("Label78"),
        "waterfront_ff": _float(g("Label81")),
        "waterfront_acres": _float(g("Label17")),
        "waterfront_value": _money(g("Label29")),
        "tree_growth_sw_ac": _float(g("Label19")),
        "tree_growth_mw_ac": _float(g("Label20")),
        "tree_growth_hw_ac": _float(g("Label22")),
        "tree_growth_year": g("Label106"),
        "tree_growth_notes": g("Label108"),
        "general_notes": g("Label109"),
        "property_type": g("Label25"),
        "land_value": _money(g("Label26")),
        "building_value": _money(g("Label27")),
        "additional_cards_value": _money(g("Label58")),
        "total_value": _money(g("Label86")),
        "sales": sales,
        "latest_sale": latest_sale,
        "latest_transfer": latest_transfer,
        "latest_deed_bp": {"book": latest_bp["book"], "page": latest_bp["page"]} if latest_bp else None,
    }


def main(reparse_only: bool = False):
    os.makedirs(HTML_DIR, exist_ok=True)
    if not reparse_only:
        cj = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
        page1_html = opener.open(LANDCARD_URL, timeout=45).read().decode("utf-8", "replace")
        soup1 = BeautifulSoup(page1_html, "html.parser")
        _, other_pages = _extract_grid_rows(soup1)
        for pno in sorted(set([1] + other_pages)):
            if pno == 1:
                page_html = page1_html
            else:
                data = _hidden_fields(soup1)
                data["__EVENTTARGET"] = "GridView1"
                data["__EVENTARGUMENT"] = f"Page${pno}"
                page_html = _post(opener, data)
            soup_p = BeautifulSoup(page_html, "html.parser")
            rows_p, _ = _extract_grid_rows(soup_p)
            for gr in rows_p:
                cache_path = os.path.join(HTML_DIR, f"{gr['account_num']}_{gr['id']}.html")
                if os.path.exists(cache_path) and os.path.getsize(cache_path) > 1000:
                    continue
                data = _hidden_fields(soup_p)
                data["__EVENTTARGET"] = "GridView1"
                data["__EVENTARGUMENT"] = gr["select_arg"]
                html = _post(opener, data)
                with open(cache_path, "w", encoding="utf-8") as f:
                    f.write(html)
                time.sleep(0.08)

    cards = [parse_card_html(open(p, encoding="utf-8").read()) for p in sorted(glob.glob(os.path.join(HTML_DIR, "*.html")))]
    out = {
        "source_url": LANDCARD_URL,
        "scraped_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_cards": len(cards),
        "cards": cards,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(
        f"Saved {OUT_JSON}: {len(cards)} cards | "
        f"situs={sum(1 for c in cards if c['situs_addr'])} | "
        f"sales={sum(1 for c in cards if c['sales'])} | "
        f"priced={sum(1 for c in cards if c['latest_sale'])} | "
        f"bp={sum(1 for c in cards if c['latest_deed_bp'])}"
    )


if __name__ == "__main__":
    import sys
    main(reparse_only="--reparse" in sys.argv)
