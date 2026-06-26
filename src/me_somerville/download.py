"""Stage 0: download the Somerville, ME 2024 Property Maps (hosted on Google Drive)
and extract the Census TIGER county-subdivision boundary for Somerville (cousubfp
=69645, Lincoln County).
"""
from __future__ import annotations
import os, subprocess, urllib.request
import config as C

# clean sheet name -> Google Drive file id
DRIVE_IDS = {
    "Map01": "1oQsS67lWfLB_-3QafdR02Dng4ESNRDwh", "Map02": "1CHdUwl-o-e9oAd3eDQ1efrRmYmN-P0iT",
    "Map03": "11uvakhXRR3YlaJRNHhKsWrAjv6YixGat", "Map04": "16j-Ri4aK3QihFyle2jS59Sa3tP2jjWsW",
    "Map05": "1ylN5pZIAGZqEWkXF2zQDmoY-fNWL2ev1", "Map06": "1miZfq9eUFZufzfWeAxVWZKnFbih4MJUr",
    "Map07": "1MyHEeahynCDIHFOP9nTE7-1Bm7TrehDd", "Map08": "1sMgR8EY5_sR2thX6ZlQ2GzPbz0NDWcuU",
    "Map09": "1XXl5AfrJdk7K3NSUTFLW6Dhoggt_rl4k", "Map10": "11FR9gAge3Ab1j7o4JjUPkaM88JZZ58Lr",
    "Map11": "1uZ83rRKpRFlYstbGbiPmFbnUOzFjSYYO", "Map12": "1WdLSZfF3yPOyKacR9MPj2qhX2Dnk-lhj",
    "Map13": "1D8rrDZ5zv0jw9ygv9MGeuNtemphP0AOS", "Map14": "1NJh2b3qJkZ8_ZSAnkLY4ZlN0yV9SBZZi",
    "Map15": "1HyyCYbMKIIyk9xV4r-okXssVrRGlfuch", "Map16": "1VQj2UPCvF4kVsOBsq4t7gC4z3MChvv6-",
    "Index": "1S9oacPyYc0XDhj06899c-9CFySfI4sz4",
}


def fetch(fid, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 5000:
        return
    url = f"https://drive.google.com/uc?export=download&id={fid}"
    urllib.request.urlretrieve(url, dest)
    print("  downloaded", os.path.basename(dest))


def download_pdfs():
    for name, fid in DRIVE_IDS.items():
        fetch(fid, C.pdf_path(name))
    print(f"PDFs present: {len(DRIVE_IDS)}")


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
    print("Somerville cousub extracted ->", os.path.basename(C.COUSUB_GEO),
          "+", os.path.basename(C.COUSUB_UTM))


def main():
    download_pdfs()
    extract_cousub()


if __name__ == "__main__":
    main()
