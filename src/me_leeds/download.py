"""Stage 0: download the Town of Leeds, ME 2026-08-17 tax-map PDFs (Maps 1-15)
and 2027 Real Estate Tax Commitment Book PDF from townofleeds.com, plus extract
the Census TIGER county-subdivision boundary and AREAWATER for Leeds (38565).

Source page: https://townofleeds.com/tax-information/
"""
from __future__ import annotations
import io, json, os, subprocess, urllib.request, zipfile
import config as C

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"


def fetch(url: str, dest: str) -> bool:
    if os.path.exists(dest) and os.path.getsize(dest) > 50000:
        return False
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        f.write(r.read())
    print("  downloaded", os.path.basename(dest))
    return True


def download_pdfs():
    for s in C.SHEETS:
        fetch(C.pdf_url(s), C.pdf_path(s))
    fetch(C.TAX_ROLL_URL, C.TAX_ROLL_PDF)
    have = sum(1 for s in C.SHEETS if os.path.exists(C.pdf_path(s)))
    print(f"PDFs present: {have}/{len(C.SHEETS)}, commitment book: {os.path.exists(C.TAX_ROLL_PDF)}")


def extract_cousub():
    shp = C.TIGER_COUSUB_SHP
    if not os.path.exists(shp):
        raise FileNotFoundError(f"{shp} missing")
    for crs, out in [(C.CRS_GEO, C.COUSUB_GEO), (C.CRS_WORK, C.COUSUB_UTM)]:
        if os.path.exists(out):
            os.remove(out)
        subprocess.run(["ogr2ogr", "-f", "GeoJSON", out, shp,
                        "-where", f"COUSUBFP='{C.COUSUBFP}'", "-t_srs", crs], check=True)
    print("Leeds cousub extracted ->", os.path.basename(C.COUSUB_GEO),
          "+", os.path.basename(C.COUSUB_UTM))


def extract_water():
    shp = C.TIGER_AREAWATER_SHP
    if not os.path.exists(shp):
        print("  fetching AREAWATER ...")
        req = urllib.request.Request(C.AREAWATER_URL, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=120) as r:
            zf = zipfile.ZipFile(io.BytesIO(r.read()))
            zf.extractall(C.SHARED_REF_DIR)
    tmp = os.path.join(C.REF_DIR, "_aw_utm.geojson")
    if os.path.exists(tmp):
        os.remove(tmp)
    subprocess.run(["ogr2ogr", "-f", "GeoJSON", tmp, shp, "-t_srs", C.CRS_WORK], check=True)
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
