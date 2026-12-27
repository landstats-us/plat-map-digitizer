"""Fetch TIGER town boundary, neighboring towns, roads, and water for Otis, ME."""
from __future__ import annotations
import json
import os
import psycopg2
import config as C


def fetch() -> None:
    C.ensure_dirs()
    conn = psycopg2.connect(
        host=os.environ.get("PGHOST", "graybase"),
        dbname=os.environ.get("PGDATABASE", "landstats"),
        user=os.environ.get("PGUSER", "claude"),
    )
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT ST_AsGeoJSON(ST_Transform(geom, 4326)),
                       ST_AsText(ST_Transform(ST_Buffer(ST_Transform(geom, 26919), 1000), 4326))
                FROM public.scratch_me_cousub
                WHERE cosbidfp = %s
                """,
                (C.COSUBFP,),
            )
            row = cur.fetchone()
            if not row:
                raise RuntimeError(f"Boundary not found for cosbidfp={C.COSUBFP}")
            b_json, buf_wkt = row
            fc_bdy = {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"cosbidfp": C.COSUBFP, "name": C.TOWN_NAME},
                        "geometry": json.loads(b_json),
                    }
                ],
            }
            with open(C.COUSUB_GEO, "w") as f:
                json.dump(fc_bdy, f)

            cur.execute(
                """
                SELECT cosbidfp, name, ST_AsGeoJSON(ST_Transform(geom, 4326))
                FROM public.scratch_me_cousub
                WHERE cosbidfp <> %s
                  AND ST_Intersects(geom, ST_Buffer(
                        (SELECT geom FROM public.scratch_me_cousub WHERE cosbidfp = %s), 0.02))
                """,
                (C.COSUBFP, C.COSUBFP),
            )
            neighbors = [
                {
                    "type": "Feature",
                    "properties": {"cosbidfp": r[0], "name": r[1]},
                    "geometry": json.loads(r[2]),
                }
                for r in cur.fetchall()
            ]
            with open(C.NEIGHBORS_GEO, "w") as f:
                json.dump({"type": "FeatureCollection", "features": neighbors}, f)

            roads = []
            try:
                cur.execute(
                    """
                    SELECT class::text, names::text, ST_AsGeoJSON(ST_Transform(geom, 4326))
                    FROM public.overture_road
                    WHERE ST_Intersects(geom, ST_GeomFromText(%s, 4326))
                      AND ST_GeometryType(geom) IN ('ST_LineString', 'ST_MultiLineString')
                    """,
                    (buf_wkt,),
                )
                for cls, nm, gj in cur.fetchall():
                    roads.append({
                        "type": "Feature",
                        "properties": {"class": cls, "name": nm},
                        "geometry": json.loads(gj),
                    })
            except Exception as e:
                conn.rollback()
                print(f"overture_road skip: {e}")
            with open(C.ROADS_GEO, "w") as f:
                json.dump({"type": "FeatureCollection", "features": roads}, f)

            water = []
            try:
                cur.execute(
                    """
                    SELECT class, names::text, ST_AsGeoJSON(geom)
                    FROM public.overture_water
                    WHERE ST_Intersects(geom, ST_GeomFromText(%s, 4326))
                      AND ST_GeometryType(geom) IN ('ST_Polygon', 'ST_MultiPolygon')
                    """,
                    (buf_wkt,),
                )
                for cls, nm, gj in cur.fetchall():
                    water.append({
                        "type": "Feature",
                        "properties": {"class": cls, "name": nm},
                        "geometry": json.loads(gj),
                    })
            except Exception as e:
                conn.rollback()
                print(f"overture_water skip: {e}")
            with open(C.WATER_POLYS_GEO, "w") as f:
                json.dump({"type": "FeatureCollection", "features": water}, f)

            print(
                f"Fetched Otis ref: boundary={C.COUSUB_GEO}, "
                f"neighbors={[f['properties']['name'] for f in neighbors]}, "
                f"roads={len(roads)}, water_polys={len(water)}"
            )
    finally:
        conn.close()


if __name__ == "__main__":
    fetch()
