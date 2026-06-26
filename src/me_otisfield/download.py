"""Stage 0: download the Otisfield, ME 2026 tax-map PDFs from John E. O'Donnell &
Associates' CAMA file host, and extract the Census TIGER references for Otisfield
(cousubfp=55960, Oxford County): the county-subdivision boundary + the AREAWATER
mask used to exclude the town's lakes/ponds from the parcel fabric.

Source page : https://jeodonnell.com/cama/otisfield/
PDFs        : https://jeo-cama-files.s3.amazonaws.com/otisfield/Otisfield%202026%20<sheet>.PDF
              (mixed-case extension on S3: most ".PDF", R02 ".pdf" -> try both)
"""
from __future__ import annotations
import os, subprocess, urllib.request, urllib.parse, zipfile
import config as C

S3_BASE = "https://jeo-cama-files.s3.amazonaws.com/otisfield"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"


def _get(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        f.write(r.read())


def fetch_pdf(sheet, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 5000:
        return False
    # try the recorded extension first, then the other case (S3 is case-sensitive)
    exts = [C.REMOTE_EXT.get(sheet, "PDF")]
    exts += [e for e in ("PDF", "pdf") if e not in exts]
    last = None
    for ext in exts:
        name = urllib.parse.quote(f"{C.PREFIX}{sheet}.{ext}")
        try:
            _get(f"{S3_BASE}/{name}", dest)
            print("  downloaded", os.path.basename(dest), f"({ext})")
            return True
        except Exception as e:                     # 403/404 -> try other case
            last = e
    print(f"  FAILED {sheet}: {last}")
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
    print("Otisfield cousub ->", os.path.basename(C.COUSUB_GEO), "+",
          os.path.basename(C.COUSUB_UTM))


def extract_water():
    """Clip Oxford-County AREAWATER to the cousub (UTM) -> the authoritative water
    mask. Downloads the AREAWATER zip into the shared ref dir if missing."""
    shp = C.TIGER_AREAWATER_SHP
    if not os.path.exists(shp):
        zpath = os.path.join(C.SHARED_REF_DIR, "tl_2024_23017_areawater.zip")
        if not os.path.exists(zpath):
            print("  fetching AREAWATER zip ...")
            _get(C.AREAWATER_URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(C.SHARED_REF_DIR)
    if os.path.exists(C.WATER_UTM):
        os.remove(C.WATER_UTM)
    # reproject AREAWATER to UTM and clip to the cousub bbox-ish via -clipsrc cousub
    subprocess.run(["ogr2ogr", "-f", "GeoJSON", C.WATER_UTM, shp,
                    "-t_srs", C.CRS_WORK,
                    "-clipsrc", C.COUSUB_UTM], check=True)
    print("Otisfield water mask ->", os.path.basename(C.WATER_UTM))


def main():
    download_pdfs()
    extract_cousub()
    extract_water()


if __name__ == "__main__":
    main()
