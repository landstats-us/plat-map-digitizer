"""Stage 0: download the Town of Leeds, ME tax-map PDFs and extract the Census
TIGER county-subdivision boundary for Leeds (cousubfp=38565, Androscoggin Co).

Source page:  https://townofleeds.com/tax-information
The 15 "Map N" PDFs are hosted on the town's GoDaddy site (img1.wsimg.com blobby
storage); each has an opaque per-file UUID, so the URLs are pinned here (scraped
2026-06-26). Files are saved as Map_<n>.pdf.
"""
from __future__ import annotations
import os, subprocess, urllib.request, zipfile, io
import config as C

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"
_BLOBBY = "https://img1.wsimg.com/blobby/go/82556ba6-563f-4c97-82bf-3a2eae0d2620/downloads"

# sheet number -> download UUID (the filename "Map N.pdf" is appended)
MAP_UUID = {
    "1":  "866b2e27-068b-4a59-9ac1-69078eb64fc7",
    "2":  "5343c48b-544d-4142-b1b3-9bc33409e09f",
    "3":  "8e703ff6-5e9e-46ab-8b43-944453c473d7",
    "4":  "1c3407c5-832f-4c9f-8e79-c6c6d282c2a9",
    "5":  "8492dfc4-63e4-4db7-aaa9-41219c96236c",
    "6":  "c39fb50c-5872-40d2-9f7a-33015edd61c1",
    "7":  "72ac1dd2-b8e9-450d-8b73-5d26c6e928c3",
    "8":  "592e48ab-de02-45cd-a78b-c8d8c3b92ad7",
    "9":  "850ef840-e1cd-47c6-b297-e6fc037f2dff",
    "10": "22a09bc5-8fc0-4d9e-b08e-7007d4755716",
    "11": "16a9d10c-e95c-4278-9251-eeccae3cf2bc",
    "12": "e4600002-db77-4680-b457-6bd044050faf",
    "13": "d32fb772-7c10-4c05-bb5f-1ea74e3ae5b4",
    "14": "41eb6aa7-9234-45e1-b75c-48426cb16b3e",
    "15": "28f82b65-dd80-4a82-b450-5a8cc676ec14",
}


def map_url(sheet: str) -> str:
    return f"{_BLOBBY}/{MAP_UUID[sheet]}/Map%20{sheet}.pdf"


def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 50000:
        return False
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        f.write(r.read())
    print("  downloaded", os.path.basename(dest))
    return True


def download_pdfs():
    for s in C.SHEETS:
        fetch(map_url(s), C.pdf_path(s))
    have = sum(1 for s in C.SHEETS if os.path.exists(C.pdf_path(s)))
    print(f"PDFs present: {have}/{len(C.SHEETS)}")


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
    print("Leeds cousub extracted ->", os.path.basename(C.COUSUB_GEO),
          "+", os.path.basename(C.COUSUB_UTM))


def extract_water():
    """Fetch TIGER AREAWATER (Androscoggin Co) if absent, then clip to the cousub and
    write the in-town water (UTM 19N) used to exclude lakes/rivers from the parcels."""
    shp = C.TIGER_AREAWATER_SHP
    if not os.path.exists(shp):
        print("  fetching AREAWATER ...")
        req = urllib.request.Request(C.AREAWATER_URL, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=120) as r:
            zf = zipfile.ZipFile(io.BytesIO(r.read()))
            zf.extractall(C.SHARED_REF_DIR)
    # clip AREAWATER to the cousub, in UTM
    tmp = os.path.join(C.REF_DIR, "_aw_utm.geojson")
    if os.path.exists(tmp):
        os.remove(tmp)
    subprocess.run(["ogr2ogr", "-f", "GeoJSON", tmp, shp, "-t_srs", C.CRS_WORK], check=True)
    import json
    from shapely.geometry import shape, mapping
    from shapely.ops import unary_union
    cou = shape(json.load(open(C.COUSUB_UTM))["features"][0]["geometry"])
    aw = json.load(open(tmp))
    parts = [shape(f["geometry"]).intersection(cou) for f in aw["features"]
             if shape(f["geometry"]).intersects(cou)]
    water = unary_union([p for p in parts if not p.is_empty])
    fc = {"type": "FeatureCollection",
          "features": [{"type": "Feature", "properties": {}, "geometry": mapping(water)}]}
    json.dump(fc, open(C.WATER_UTM, "w"))
    os.remove(tmp)
    print("Leeds water clipped ->", os.path.basename(C.WATER_UTM))


def main():
    download_pdfs()
    extract_cousub()
    extract_water()


if __name__ == "__main__":
    main()
