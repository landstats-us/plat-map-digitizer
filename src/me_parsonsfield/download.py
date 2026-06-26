"""Stage 0: download the Parsonsfield, ME 2025 tax-map PDFs and extract the
Census TIGER county-subdivision boundary for Parsonsfield (cousubfp=56870).

Source page: https://www.parsonsfield.org/assessing/page/2025-tax-maps
The town site is a CivicPlus install fronted by a Cloudflare *managed challenge*
(JS challenge), so plain urllib/curl gets a 403. We drive a real headless
browser (Playwright/Chromium) to clear the challenge, then fetch every PDF using
the same browser context (which carries the cf_clearance cookie).

35 parcel sheets: R1..R21 (rural) + U1..U14 (urban). Each anchor points at a
CivicPlus media path /sites/g/files/.../file/<id>/<name>.pdf; R7 is a /media/<id>
redirect. We resolve links live from the page rather than hard-coding the file
ids so a site re-upload doesn't silently break us.
"""
from __future__ import annotations
import os, re, subprocess, sys, time
import config as C

PAGE_URL = "https://www.parsonsfield.org/assessing/page/2025-tax-maps"
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")


def _clear_challenge(page):
    for _ in range(30):
        if "moment" not in page.title().lower():
            return True
        time.sleep(2)
    return "moment" not in page.title().lower()


def download_pdfs():
    have = [s for s in C.PARCEL_SHEETS if os.path.exists(C.pdf_path(s))
            and os.path.getsize(C.pdf_path(s)) > 20000]
    if len(have) == len(C.PARCEL_SHEETS):
        print(f"all {len(have)} PDFs already present"); return
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True,
                                    args=["--disable-blink-features=AutomationControlled"])
        ctx = browser.new_context(user_agent=UA, viewport={"width": 1440, "height": 900},
                                  locale="en-US", accept_downloads=True)
        page = ctx.new_page()
        page.goto(PAGE_URL, wait_until="domcontentloaded", timeout=90000)
        if not _clear_challenge(page):
            raise RuntimeError("Cloudflare challenge did not clear")
        try:
            page.wait_for_load_state("networkidle", timeout=20000)
        except Exception:
            pass
        # map sheet label -> absolute href
        links = page.eval_on_selector_all(
            "a", "els => els.map(e => ({href: e.href, text: e.textContent.trim()}))")
        href = {}
        for l in links:
            t = l["text"].strip()
            if re.fullmatch(r"[RU]\d+", t) and t in C.PARCEL_SHEETS and t not in href:
                href[t] = l["href"]
        missing_links = [s for s in C.PARCEL_SHEETS if s not in href]
        if missing_links:
            raise RuntimeError(f"no link found on page for: {missing_links}")
        for sheet in C.PARCEL_SHEETS:
            dest = C.pdf_path(sheet)
            if os.path.exists(dest) and os.path.getsize(dest) > 20000:
                continue
            resp = ctx.request.get(href[sheet], timeout=120000)
            body = resp.body() if resp.ok else b""
            if body[:4] == b"%PDF":
                with open(dest, "wb") as f:
                    f.write(body)
                print(f"  downloaded {sheet}.pdf ({len(body)//1024} KB)")
                continue
            # Some links (e.g. R7) are /media/<id> redirect nodes that 403 on a bare
            # request but resolve when the in-page anchor is clicked in the browser.
            try:
                with page.expect_download(timeout=45000) as di:
                    page.eval_on_selector_all(
                        "a", "(els,t)=>{const a=els.find(e=>e.textContent.trim()===t);"
                             "a.target='_self'; a.click();}", sheet)
                di.value.save_as(dest)
                print(f"  downloaded {sheet}.pdf via click ({os.path.getsize(dest)//1024} KB)")
            except Exception as e:
                print(f"  !! {sheet}: failed ({resp.status}) and click fallback failed: {repr(e)[:80]}")
        browser.close()
    got = sum(1 for s in C.PARCEL_SHEETS
              if os.path.exists(C.pdf_path(s)) and os.path.getsize(C.pdf_path(s)) > 20000)
    print(f"PDFs present: {got}/{len(C.PARCEL_SHEETS)}")


def extract_cousub():
    shp = C.TIGER_COUSUB_SHP
    if not os.path.exists(shp):
        raise FileNotFoundError(
            f"{shp} missing — fetch tl_2024_23_cousub.zip from "
            "https://www2.census.gov/geo/tiger/TIGER2024/COUSUB/ and unzip into "
            f"{C.SHARED_REF_DIR}")
    for crs, out in [(C.CRS_GEO, C.COUSUB_GEO), (C.CRS_WORK, C.COUSUB_UTM)]:
        if os.path.exists(out):
            os.remove(out)
        subprocess.run(["ogr2ogr", "-f", "GeoJSON", out, shp,
                        "-where", f"COUSUBFP='{C.COUSUBFP}'", "-t_srs", crs], check=True)
    print("Parsonsfield cousub extracted ->", os.path.basename(C.COUSUB_GEO),
          "+", os.path.basename(C.COUSUB_UTM))


def main():
    download_pdfs()
    extract_cousub()


if __name__ == "__main__":
    main()
