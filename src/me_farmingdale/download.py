"""Stage 0: download the Town of Farmingdale, ME tax-map PDFs (revised Apr 1, 2024)
and extract the Census TIGER county-subdivision boundary for Farmingdale
(cousubfp=24670, Kennebec County) in WGS84, UTM 19N, and Maine State Plane West.

Source page:
  https://www.farmingdalemaine.org/index.asp?SEC=1669CBB4-D22B-4FA7-A38F-65D7C1185D74
PDFs live under a CivicPlus "vertical/sites/{GUID}/uploads/" path; the basenames
carry irregular "(1)"/"(2)" suffixes, so we map clean local names -> exact source
basenames (parens get URL-encoded on fetch).
"""
from __future__ import annotations
import os, urllib.request, subprocess
import config as C

BASE = ("https://www.farmingdalemaine.org/vertical/sites/"
        "%7B32B44972-31FB-40C4-A8E7-7D872AE7C7A6%7D/uploads")
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"

# local sheet name -> exact source filename
SRC = {"Index": "Map00Index_Final.pdf", "Map07": "Map07_Final.pdf",
       "Map28": "Map28_Final(2).pdf"}
for _n in range(1, 34):
    SRC.setdefault(f"Map{_n:02d}", f"Map{_n:02d}_Final(1).pdf")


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
    print(f"PDFs present: {len(SRC)} ({len(C.PARCEL_SHEETS)} parcel sheets + Index)")


def extract_cousub():
    shp = C.TIGER_COUSUB_SHP
    if not os.path.exists(shp):
        raise FileNotFoundError(
            f"{shp} missing — fetch tl_2024_23_cousub.zip from "
            "https://www2.census.gov/geo/tiger/TIGER2024/COUSUB/ and unzip into "
            f"{C.SHARED_REF_DIR}")
    for crs, out in [(C.CRS_GEO, C.COUSUB_GEO), (C.CRS_UTM, C.COUSUB_UTM),
                     (C.CRS_WORK, C.COUSUB_WORK)]:
        if os.path.exists(out):
            os.remove(out)
        subprocess.run(["ogr2ogr", "-f", "GeoJSON", out, shp,
                        "-where", f"COUSUBFP='{C.COUSUBFP}'", "-t_srs", crs], check=True)
    print("Farmingdale cousub extracted -> 4326 / UTM19N / Maine-SP-West")


def main():
    download_pdfs()
    extract_cousub()


if __name__ == "__main__":
    main()
