"""Stage 0: download the Cornish, ME 2024 tax-map PDFs and extract the Census
TIGER county-subdivision boundary for Cornish (cousubfp=14485, York County).

Source page:  https://www.cornishme.com/2024-tax-maps/
PDFs live under the town's WordPress uploads dir with clean
"Cornish-2024-<sheet>.pdf" names (same vendor/scheme as Windsor's town site).
"""
from __future__ import annotations
import os, subprocess, urllib.request
import config as C

BASE = "https://www.cornishme.com/wp-content/uploads/2024/09"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"


def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 5000:
        return False
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=90) as r, open(dest, "wb") as f:
        f.write(r.read())
    print("  downloaded", os.path.basename(dest))
    return True


def download_pdfs():
    for s in C.ALL_SHEETS:
        fetch(f"{BASE}/{C.PREFIX}{s}.pdf", C.pdf_path(s))
    have = sum(1 for s in C.ALL_SHEETS if os.path.exists(C.pdf_path(s)))
    print(f"PDFs present: {have}/{len(C.ALL_SHEETS)}")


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
    print("Cornish cousub extracted ->", os.path.basename(C.COUSUB_GEO),
          "+", os.path.basename(C.COUSUB_UTM))


def main():
    download_pdfs()
    extract_cousub()


if __name__ == "__main__":
    main()
