"""Stage 0: download the Newfield, ME tax-map PDFs and extract the Census TIGER
county-subdivision boundary for Newfield (cousubfp=48750, York County).

Source page: https://newfieldme.org/tax_maps.php  (Revize CMS). The 65 tax-map
PDFs live under a "Document Center/Department/Assessing/Tax Maps/" path that 302-
redirects to a Revize CDN (webgen1files1.revize.com), so we follow redirects.
The page links every file as "Map N-compressed.pdf" (N=1..63) plus "Map Index"
and "Map of Newfield"; we save them as Map_1..Map_63, Index, Overview.
"""
from __future__ import annotations
import os, subprocess, urllib.parse, urllib.request
import config as C

PAGE = "https://newfieldme.org/tax_maps.php"
BASE = "https://newfieldme.org/Document Center/Department/Assessing/Tax Maps"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"

# local sheet name -> source basename (spaces get URL-encoded on fetch)
SRC = {"Index": "Map Index-compressed.pdf", "Overview": "Map of Newfield-compressed.pdf",
       **{f"Map_{n}": f"Map {n}-compressed.pdf" for n in range(1, C.N_SHEETS + 1)}}


def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 5000:
        return False
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=90) as r, open(dest, "wb") as f:
        f.write(r.read())   # urllib follows the 302 to the CDN automatically
    if open(dest, "rb").read(5) != b"%PDF-":
        raise RuntimeError(f"not a PDF: {url}")
    print("  downloaded", os.path.basename(dest))
    return True


def download_pdfs():
    n = 0
    for local, src in SRC.items():
        url = f"{BASE}/{urllib.parse.quote(src)}"
        fetch(url, C.pdf_path(local)); n += 1
    print(f"PDFs present: {len(SRC)} ({n} checked)")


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
    print("Newfield cousub extracted ->", os.path.basename(C.COUSUB_GEO),
          "+", os.path.basename(C.COUSUB_UTM))


def main():
    download_pdfs()
    extract_cousub()


if __name__ == "__main__":
    main()
