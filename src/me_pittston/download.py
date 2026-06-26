"""Stage 0: download the Pittston, ME tax-map PDFs (as of Oct 2025) and extract
the Census TIGER county-subdivision boundary for Pittston (cousubfp=59110).

Source page:
  https://www.pittstonmaine.org/index.asp?SEC=CB83BD18-A852-41E8-8994-6788223C5272&Type=B_BASIC
PDFs live under a CivicPlus "vertical/sites/{GUID}/uploads/" path; a few have
irregular "(1)" suffixes, so we map clean local names -> exact source basenames.
"""
from __future__ import annotations
import os, subprocess, urllib.request
import config as C

BASE = ("https://www.pittstonmaine.org/vertical/sites/"
        "%7BF1402113-3B83-4A06-953D-8E17FF543E57%7D/uploads")
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"

# local sheet name -> exact source filename (parens get URL-encoded on fetch)
SRC = {
    "Index": "Index_Map.pdf", "RoadMap": "map_pic.pdf",
    **{f"R-{n}": f"Tax_Map_R-{n}.pdf" for n in range(1, 11)},
    "R-11": "Tax_Map_R-11(1).pdf", "R-12": "Tax_Map_R-12(1).pdf",
    "R-13": "Tax_Map_R-13(1).pdf",
    **{f"U-{n}": f"Tax_Map_U-{n}.pdf" for n in range(1, 27) if n not in (20, 26)},
    "U-20": "Tax_Map_U-20(1).pdf", "U-26": "Tax_Map_U-26_(1).pdf",
}


def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 5000:
        return
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        f.write(r.read())
    print("  downloaded", os.path.basename(dest))


def download_pdfs():
    for local, src in SRC.items():
        enc = src.replace("(", "%28").replace(")", "%29")
        fetch(f"{BASE}/{enc}", C.pdf_path(local))
    print(f"PDFs present: {len(SRC)}")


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
    print("Pittston cousub extracted ->", os.path.basename(C.COUSUB_GEO),
          "+", os.path.basename(C.COUSUB_UTM))


def main():
    download_pdfs()
    extract_cousub()


if __name__ == "__main__":
    main()
