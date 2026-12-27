"""Fetch and parse all 2026 Livermore, ME property assessment cards from jeodonnell.com."""
from __future__ import annotations
import concurrent.futures
import html as html_mod
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request

SOURCE_URL = "https://jeodonnell.com/cama/livermore/"
TAX_ROLL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "livermore", "tax_roll",
)
JEO_CAMA_JSON = os.path.join(TAX_ROLL_DIR, "jeo_cama_summary.json")
JEO_CARDS_JSONL = os.path.join(TAX_ROLL_DIR, "jeo_cards.jsonl")

_RE_MONEY = re.compile(r"-?\$?([\d,]+(?:\.\d+)?)")
_RE_AC = re.compile(r"([\d,]+(?:\.\d+)?)\s*Ac", re.I)


def _clean_text(s: str) -> str:
    s = re.sub(r"<br\s*/?>", ", ", s, flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    s = html_mod.unescape(s)
    return re.sub(r"\s+", " ", s).strip(" ,")


def _parse_int_money(s: str | None) -> int | None:
    if not s:
        return None
    m = _RE_MONEY.search(s)
    if not m:
        return None
    val = int(round(float(m.group(1).replace(",", ""))))
    return -val if "-" in s else val


def _parse_float_money(s: str | None) -> float | None:
    if not s:
        return None
    m = _RE_MONEY.search(s)
    if not m:
        return None
    val = float(m.group(1).replace(",", ""))
    return -val if "-" in s else val


def _parse_dl_pairs(section_html: str) -> dict[str, str]:
    out = {}
    for k, v in re.findall(r"<dt>\s*(.*?)\s*</dt>\s*<dd>\s*(.*?)\s*</dd>", section_html, re.S | re.I):
        key = _clean_text(k)
        val = _clean_text(v)
        if key:
            out[key] = val
    return out


def parse_card_html(key: str, raw_html: str, url: str) -> dict:
    rec = {
        "key": key,
        "url": url,
        "situs_addr": None,
        "tax_account": None,
        "tax_year": None,
        "owner1": None,
        "owner2": None,
        "owner": None,
        "mailing_addr": None,
        "land_value": None,
        "building_value": None,
        "total_real_value": None,
        "exempt_value": None,
        "net_taxable_value": None,
        "tax_amount": None,
        "book": None,
        "page": None,
        "deed_ref": None,
        "owner_since": None,
        "purchase_price": None,
        "taxacres": None,
        "land_rows": [],
        "tree_growth": False,
        "exemptions": [],
        "site_raw": None,
    }
    m_situs = re.search(r'<h2 class="property-key">\s*(.*?)\s*</h2>', raw_html, re.S | re.I)
    if m_situs:
        s = _clean_text(m_situs.group(1))
        if s:
            rec["situs_addr"] = s

    boxes = re.findall(
        r'<div class="property-box">\s*<h3>(.*?)</h3>(.*?)</div>\s*(?=<div class="property-box">|</div>|$)',
        raw_html, re.S | re.I,
    )
    kv = {}
    for heading, body in boxes:
        h = _clean_text(heading)
        if h in ("Property Information", "Owner Information"):
            kv.update(_parse_dl_pairs(body))
        elif h == "Land Information":
            m_tb = re.search(r"<tbody>(.*?)</tbody>", body, re.S | re.I)
            if m_tb:
                for tr in re.findall(r"<tr>(.*?)</tr>", m_tb.group(1), re.S | re.I):
                    tds = [_clean_text(td) for td in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S | re.I)]
                    if len(tds) >= 3:
                        rec["land_rows"].append({"type": tds[0], "size": tds[1], "value": _parse_int_money(tds[2])})
                        if "tree growth" in tds[0].lower():
                            rec["tree_growth"] = True
            m_tf = re.search(r"<tfoot>(.*?)</tfoot>", body, re.S | re.I)
            if m_tf:
                m_ac = _RE_AC.search(_clean_text(m_tf.group(1)))
                if m_ac:
                    rec["taxacres"] = round(float(m_ac.group(1).replace(",", "")), 4)
            elif rec["land_rows"]:
                tot_ac = 0.0
                got_ac = False
                for lr in rec["land_rows"]:
                    m_ac = _RE_AC.search(lr["size"])
                    if m_ac:
                        tot_ac += float(m_ac.group(1).replace(",", ""))
                        got_ac = True
                if got_ac:
                    rec["taxacres"] = round(tot_ac, 4)
            if "tree growth" in body.lower():
                rec["tree_growth"] = True
        elif "exemption" in h.lower():
            m_tb = re.search(r"<tbody>(.*?)</tbody>", body, re.S | re.I)
            if m_tb:
                for tr in re.findall(r"<tr>(.*?)</tr>", m_tb.group(1), re.S | re.I):
                    tds = [_clean_text(td) for td in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S | re.I)]
                    if tds and tds[0]:
                        rec["exemptions"].append(tds[0])

    if not kv:
        kv = _parse_dl_pairs(raw_html)

    rec["site_raw"] = kv.get("Site")
    if kv.get("Tax Year", "").isdigit():
        rec["tax_year"] = int(kv["Tax Year"])
    if kv.get("Trio Account #", "").isdigit():
        rec["tax_account"] = int(kv["Trio Account #"])
    rec["owner1"] = kv.get("Owner #1") or kv.get("Owner")
    rec["owner2"] = kv.get("Owner #2")
    if rec["owner1"] and rec["owner2"]:
        rec["owner"] = f"{rec['owner1']}; {rec['owner2']}"
    else:
        rec["owner"] = rec["owner1"]
    rec["mailing_addr"] = kv.get("Mailing Address")
    rec["land_value"] = _parse_int_money(kv.get("Land Value"))
    rec["building_value"] = _parse_int_money(kv.get("Building Value"))
    rec["total_real_value"] = _parse_int_money(kv.get("Total Real Value"))
    rec["exempt_value"] = _parse_int_money(kv.get("Exemption Value"))
    rec["net_taxable_value"] = _parse_int_money(kv.get("Net Taxable Real Value"))
    rec["tax_amount"] = _parse_float_money(kv.get("Last Committed Tax"))
    rec["book"] = kv.get("Book")
    rec["page"] = kv.get("Page")
    if rec["book"] and rec["page"]:
        rec["deed_ref"] = f"B{rec['book']}/P{rec['page']}"
    elif rec["book"]:
        rec["deed_ref"] = f"B{rec['book']}"
    rec["owner_since"] = kv.get("Owner Since")
    rec["purchase_price"] = _parse_int_money(kv.get("Purchase Price"))
    if rec["exempt_value"] and rec["exempt_value"] > 0 and not rec["exemptions"]:
        rec["exemptions"].append(f"EXEMPT_{rec['exempt_value']}")
    return rec


def _fetch_one(row: dict) -> dict:
    key = row["Key"]
    url = f"{SOURCE_URL}{urllib.parse.quote(key)}/"
    last_err = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0 (compatible; landstats-digitizer)"}
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                raw_html = resp.read().decode("utf-8", "replace")
            time.sleep(0.05)
            rec = parse_card_html(key, raw_html, url)
            rec["summary_row"] = row
            return rec
        except Exception as e:
            last_err = str(e)
            time.sleep(0.5 * (attempt + 1))
    return {"key": key, "url": url, "error": last_err, "summary_row": row}


def main():
    os.makedirs(TAX_ROLL_DIR, exist_ok=True)
    ds = json.load(open(JEO_CAMA_JSON))["dataSet"]
    done = {}
    if os.path.exists(JEO_CARDS_JSONL):
        with open(JEO_CARDS_JSONL) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if not r.get("error"):
                    done[r["key"]] = r
    todo = [r for r in ds if r["Key"] not in done]
    print(f"JEO cards: {len(ds)} total, {len(done)} cached, {len(todo)} to fetch", flush=True)
    if todo:
        lock = threading.Lock()
        n_ok = len(done)
        n_err = 0
        with open(JEO_CARDS_JSONL, "a") as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = {ex.submit(_fetch_one, row): row["Key"] for row in todo}
                for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    rec = fut.result()
                    with lock:
                        fout.write(json.dumps(rec, separators=(",", ":")) + "\n")
                        if i % 50 == 0 or i == len(todo):
                            fout.flush()
                        if rec.get("error"):
                            n_err += 1
                            print(f"  ERROR {rec['key']}: {rec['error']}", flush=True)
                        else:
                            n_ok += 1
                        if i % 100 == 0 or i == len(todo):
                            print(f"  progress {i}/{len(todo)} (ok={n_ok}, err={n_err})", flush=True)
    recs = {}
    with open(JEO_CARDS_JSONL) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if not r.get("error"):
                    recs[r["key"]] = r
    tot_land = sum(r.get("land_value") or 0 for r in recs.values())
    tot_bldg = sum(r.get("building_value") or 0 for r in recs.values())
    tot_real = sum(r.get("total_real_value") or 0 for r in recs.values())
    tot_ex = sum(r.get("exempt_value") or 0 for r in recs.values())
    tot_net = sum(r.get("net_taxable_value") or 0 for r in recs.values())
    tot_tax = sum(r.get("tax_amount") or 0.0 for r in recs.values())
    print(
        f"Done: {len(recs)}/{len(ds)} cards fetched. "
        f"with_acct={sum(1 for r in recs.values() if r.get('tax_account') is not None)}, "
        f"with_taxacres={sum(1 for r in recs.values() if r.get('taxacres') is not None)}, "
        f"with_tax={sum(1 for r in recs.values() if r.get('tax_amount') is not None)} | "
        f"land=${tot_land:,} bldg=${tot_bldg:,} real=${tot_real:,} exempt=${tot_ex:,} "
        f"net=${tot_net:,} tax=${tot_tax:,.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
