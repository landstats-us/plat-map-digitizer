"""Stage 0: download the Town of Temple, ME 2005 tax-map PDFs and extract the Census
TIGER references for Temple (cousubfp=75980, Franklin County): the county-subdivision
boundary + the AREAWATER mask used to exclude the town's small ponds.

Source page : https://townoftemple.org/tax-maps/
PDFs        : https://townoftemple.org/wp-content/uploads/2020/06/Temple_2005-<sheet>.pdf
              (R-001..R-009, U-001, U-002, U-004, U-006 -- 13 files; U-003/U-005 absent)
"""
from __future__ import annotations
import os, subprocess, urllib.request, zipfile
import config as C

BASE = "https://townoftemple.org/wp-content/uploads/2020/06"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"


def _get(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        f.write(r.read())


def fetch_pdf(sheet, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 5000:
        return False
    url = f"{BASE}/{os.path.basename(dest)}"
    try:
        _get(url, dest)
        print("  downloaded", os.path.basename(dest), f"({os.path.getsize(dest)//1024} KB)")
        return True
    except Exception as e:
        print(f"  FAILED {sheet}: {e}")
        return False


def download_pdfs():
    for s in C.ALL_SHEETS:
        fetch_pdf(s, C.pdf_path(s))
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
    print("Temple cousub ->", os.path.basename(C.COUSUB_GEO), "+", os.path.basename(C.COUSUB_UTM))


def extract_water():
    """Clip Franklin-County AREAWATER to the cousub (UTM) -> the authoritative water
    mask. Downloads the AREAWATER zip into the shared ref dir if missing."""
    shp = C.TIGER_AREAWATER_SHP
    if not os.path.exists(shp):
        zpath = os.path.join(C.SHARED_REF_DIR, "tl_2024_23007_areawater.zip")
        if not os.path.exists(zpath):
            print("  fetching AREAWATER zip ...")
            _get(C.AREAWATER_URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(C.SHARED_REF_DIR)
    if os.path.exists(C.WATER_UTM):
        os.remove(C.WATER_UTM)
    subprocess.run(["ogr2ogr", "-f", "GeoJSON", C.WATER_UTM, shp,
                    "-t_srs", C.CRS_WORK, "-clipsrc", C.COUSUB_UTM], check=True)
    print("Temple water mask ->", os.path.basename(C.WATER_UTM))


def main():
    download_pdfs()
    extract_cousub()
    extract_water()


if __name__ == "__main__":
    main()
