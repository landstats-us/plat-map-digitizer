"""Stage 0: download the Town of Livermore, ME 2025 tax-map PDFs and extract the
Census TIGER county-subdivision boundary for Livermore (cousubfp=40665,
Androscoggin County).

Source page:  https://jeodonnell.com/cama/livermore/
The 45 PDFs are hosted on the vendor's S3 bucket with clean, predictable names
"Livermore 2025 <sheet>.PDF" (space-separated; .PDF uppercase in the URL). We save
them locally as "Livermore 2025 <sheet>.pdf" (matching config.pdf_path).
"""
from __future__ import annotations
import os, subprocess, urllib.request, urllib.parse
import config as C

BASE = "https://jeo-cama-files.s3.amazonaws.com/livermore"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"


def map_url(sheet: str) -> str:
    # remote filename uses an uppercase .PDF extension
    name = f"{C.PREFIX}{sheet}.PDF"
    return f"{BASE}/{urllib.parse.quote(name)}"


def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 5000:
        return False
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        f.write(r.read())
    print("  downloaded", os.path.basename(dest), f"({os.path.getsize(dest)//1024} KB)")
    return True


def download_pdfs():
    for s in C.ALL_SHEETS:
        try:
            fetch(map_url(s), C.pdf_path(s))
        except Exception as e:
            print(f"  !! {s}: {e}")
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
    print("Livermore cousub extracted ->", os.path.basename(C.COUSUB_GEO),
          "+", os.path.basename(C.COUSUB_UTM))


def extract_water():
    """Clip the county TIGER AREAWATER to the cousub (UTM + WGS84) for honest
    land-coverage accounting and to drop open-water 'parcels'."""
    shp = C.TIGER_WATER_SHP
    if not os.path.exists(shp):
        print(f"  (no AREAWATER shp at {shp}; skipping water layer)")
        return
    for crs, out, clip in [(C.CRS_WORK, C.WATER_UTM, C.COUSUB_UTM),
                           (C.CRS_GEO, C.WATER_GEO, C.COUSUB_GEO)]:
        if os.path.exists(out):
            os.remove(out)
        subprocess.run(["ogr2ogr", "-f", "GeoJSON", out, shp,
                        "-t_srs", crs, "-clipsrc", clip], check=True)
    print("Livermore in-town water extracted ->", os.path.basename(C.WATER_UTM))


def main():
    download_pdfs()
    extract_cousub()
    extract_water()


if __name__ == "__main__":
    main()
