"""Render all 27 Millinocket tax map PDFs + Tax-Map-Index to 200 dpi grayscale PNGs.

Also exports TIGER roads, rail, hydro, water polygons, and town boundary in UTM 19N
to data/millinocket/reference/tiger_features_utm.json for automated georeferencing.
"""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
import psycopg2
import pymupdf
import config as C
from geo_utils import load_boundary_utm


def render_all():
    C.ensure_dirs()
    for sheet in ["INDEX"] + C.ALL_SHEETS:
        pdf_path = C.sheet_pdf_path(sheet)
        out_path = C.sheet_png_path(sheet)
        doc = pymupdf.open(pdf_path)
        pg = doc[0]
        pix = pg.get_pixmap(dpi=C.RENDER_DPI, colorspace=pymupdf.csGRAY)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
        if sheet == "R07" and arr.shape[0] > arr.shape[1]:
            # R07 is rotated 90 deg CCW (portrait, NORTH pointing left); rotate 90 deg CW.
            arr = cv2.rotate(arr, cv2.ROTATE_90_CLOCKWISE)
        cv2.imwrite(out_path, arr)
        print(f"Rendered {sheet:5s}: {arr.shape[1]}x{arr.shape[0]}  ink<200={(arr<200).mean()*100:.2f}%")


def export_tiger():
    C.ensure_dirs()
    conn = psycopg2.connect(
        host=os.environ.get("PGHOST", "graybase"),
        dbname=os.environ.get("PGDATABASE", "landstats"),
        user=os.environ.get("PGUSER", "claude"),
    )
    with conn.cursor() as cur:
        cur.execute(
            """
            with b as (
              select st_transform(geom, 4269) as g4269
              from public.scratch_me_cousub
              where cosbidfp = %s
            )
            select roadflg, railflg, hydroflg, fullname,
                   st_asgeojson(st_transform(e.the_geom, 26919))
            from tiger_data.me_edges e, b
            where e.statefp = '23' and e.countyfp = '019'
              and (e.roadflg = 'Y' or e.railflg = 'Y' or e.hydroflg = 'Y')
              and st_intersects(e.the_geom, st_expand(b.g4269, 0.005))
            """,
            (C.COSUBFP,),
        )
        roads, rails, hydro = [], [], []
        for rf, rlf, hf, name, gj in cur.fetchall():
            feat = {"name": name or "", "geom": json.loads(gj)}
            if rf == "Y":
                roads.append(feat)
            if rlf == "Y":
                rails.append(feat)
            if hf == "Y":
                hydro.append(feat)
        cur.execute(
            """
            with b as (
              select st_transform(geom, 4269) as g4269
              from public.scratch_me_cousub
              where cosbidfp = %s
            )
            select st_asgeojson(st_transform(st_union(f.the_geom), 26919))
            from tiger_data.me_faces f, b
            where f.statefp = '23' and f.countyfp = '019'
              and f.lwflag = 'P'
              and st_intersects(f.the_geom, st_expand(b.g4269, 0.005))
            """,
            (C.COSUBFP,),
        )
        water_gj = json.loads(cur.fetchone()[0])
    conn.close()

    from shapely.geometry import mapping
    bnd = load_boundary_utm()
    out = {
        "boundary": mapping(bnd),
        "roads": roads,
        "rails": rails,
        "hydro": hydro,
        "water": water_gj,
    }
    with open(C.TIGER_REF_JSON, "w") as f:
        json.dump(out, f)
    print(f"Exported TIGER: roads={len(roads)}, rails={len(rails)}, hydro={len(hydro)}")


if __name__ == "__main__":
    render_all()
    export_tiger()
