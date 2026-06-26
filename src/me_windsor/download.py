"""Stage 0: download the Windsor, ME 2026 tax-map PDFs and the Census TIGER
county-subdivision boundary (cousubfp=86165), and extract the Windsor feature.
"""
from __future__ import annotations
import os, subprocess, zipfile
import urllib.request
import src.me_windsor.config as C

PDF_BASE = "https://windsor.maine.gov/wp-content/uploads/2026/01"
TIGER_URL = "https://www2.census.gov/geo/tiger/TIGER2024/COUSUB/tl_2024_23_cousub.zip"


def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        return
    print("  download", os.path.basename(dest))
    urllib.request.urlretrieve(url, dest)


def main():
    os.makedirs(C.PDF_DIR, exist_ok=True)
    for s in C.ALL_SHEETS:
        fetch(f"{PDF_BASE}/{C.PREFIX}{s}.pdf", C.pdf_path(s))
    zp = os.path.join(C.REF_DIR, "tl_2024_23_cousub.zip")
    fetch(TIGER_URL, zp)
    with zipfile.ZipFile(zp) as z:
        z.extractall(C.REF_DIR)
    # extract Windsor feature -> WGS84 + UTM19N GeoJSON
    shp = os.path.join(C.REF_DIR, "tl_2024_23_cousub.shp")
    for crs, name in [(C.CRS_GEO, "windsor_4326.geojson"),
                      (C.CRS_WORK, "windsor_utm19n.geojson")]:
        out = os.path.join(C.REF_DIR, name)
        if os.path.exists(out):
            os.remove(out)
        subprocess.run(["ogr2ogr", "-f", "GeoJSON", out, shp,
                        "-where", f"COUSUBFP='{C.COUSUBFP}'", "-t_srs", crs], check=True)
    print("Download + cousub extraction complete.")


if __name__ == "__main__":
    main()
