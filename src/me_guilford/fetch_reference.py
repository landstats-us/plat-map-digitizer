"""Fetch reference roads, hydrography, and neighboring town lines for Guilford, ME from Postgres."""
from __future__ import annotations
import json
import os
import psycopg2
import config as C


def fetch():
    C.ensure_dirs()
    conn = psycopg2.connect(
        host=os.environ.get("PGHOST", "graybase"),
        dbname=os.environ.get("PGDATABASE", "landstats"),
        user=os.environ.get("PGUSER", "claude"),
    )
    try:
        with conn.cursor() as cur:
            # 1. Town boundary bbox (+1.2 km buffer) in 4326
            cur.execute("""
                SELECT ST_AsGeoJSON(ST_Transform(geom, 4326)),
                       ST_AsText(ST_Transform(ST_Buffer(ST_Transform(geom, 26919), 1200), 4326))
                FROM public.scratch_me_cousub
                WHERE cosbidfp = %s
            """, (C.COUSUB_FULL,))
            b_json, buf_wkt = cur.fetchone()
            bdy_feat = {
                "type": "Feature",
                "properties": {"cosbidfp": C.COUSUB_FULL, "name": C.TOWN_NAME},
                "geometry": json.loads(b_json),
            }
            with open(C.COUSUB_GEO, "w") as f:
                json.dump(bdy_feat, f)

            # 2. Neighboring town boundaries touching/near Guilford
            cur.execute("""
                SELECT cosbidfp, name, ST_AsGeoJSON(ST_Transform(geom, 4326))
                FROM public.scratch_me_cousub
                WHERE cosbidfp <> %s
                  AND ST_Intersects(geom, ST_Buffer(
                        (SELECT geom FROM public.scratch_me_cousub WHERE cosbidfp = %s), 0.02))
            """, (C.COUSUB_FULL, C.COUSUB_FULL))
            n_feats = [
                {"type": "Feature", "properties": {"cosbidfp": r[0], "name": r[1]}, "geometry": json.loads(r[2])}
                for r in cur.fetchall()
            ]
            with open(C.NEIGHBORS_GEO, "w") as f:
                json.dump({"type": "FeatureCollection", "features": n_feats}, f)

            # 3. Roads from public.overture_road + fallback tiger.roads if empty
            edges = []
            # Check column names of overture_road, overture_water, usgs_nhdplus
            def cols(schema, table):
                cur.execute("""
                    SELECT column_name FROM information_schema.columns
                    WHERE table_schema=%s AND table_name=%s
                """, (schema, table))
                return {r[0] for r in cur.fetchall()}

            ov_r_cols = cols("public", "overture_road")
            gcol_r = "geom" if "geom" in ov_r_cols else "geometry"
            name_r = "names" if "names" in ov_r_cols else ("name" if "name" in ov_r_cols else "NULL")
            cls_r = "class" if "class" in ov_r_cols else ("subtype" if "subtype" in ov_r_cols else "NULL")
            n_ov_road = 0
            try:
                cur.execute(f"""
                    SELECT {cls_r}::text, {name_r}::text, ST_AsGeoJSON(ST_Transform({gcol_r}, 4326))
                    FROM public.overture_road
                    WHERE ST_Intersects({gcol_r}, ST_GeomFromText(%s, 4326))
                      AND ST_GeometryType({gcol_r}) IN ('ST_LineString', 'ST_MultiLineString')
                """, (buf_wkt,))
                for cls, nm, gj in cur.fetchall():
                    edges.append({
                        "type": "Feature",
                        "properties": {"kind": "road", "source": "overture_road", "class": cls, "name": nm},
                        "geometry": json.loads(gj),
                    })
                    n_ov_road += 1
            except Exception as e:
                conn.rollback()
                print(f"overture_road skip: {e}")

            n_tg_road = 0
            try:
                cur.execute("""
                    SELECT fullname, mtfcc, ST_AsGeoJSON(geom)
                    FROM tiger.roads
                    WHERE statefp = '23' AND countyfp = '021'
                      AND ST_Intersects(geom, ST_GeomFromText(%s, 4326))
                """, (buf_wkt,))
                for nm, mtfcc, gj in cur.fetchall():
                    edges.append({
                        "type": "Feature",
                        "properties": {"kind": "tiger_road", "source": "tiger.roads", "class": mtfcc, "name": nm},
                        "geometry": json.loads(gj),
                    })
                    n_tg_road += 1
            except Exception as e:
                conn.rollback()
                print(f"tiger.roads skip: {e}")

            # 4. Water lines/shorelines from public.overture_water and public.usgs_nhdplus
            water_polys = []
            n_ov_w = 0
            try:
                cur.execute("""
                    SELECT class, names::text, ST_GeometryType(geom),
                           ST_AsGeoJSON(geom),
                           CASE WHEN ST_GeometryType(geom) IN ('ST_Polygon', 'ST_MultiPolygon')
                                THEN ST_AsGeoJSON(ST_Boundary(geom))
                                ELSE NULL END
                    FROM public.overture_water
                    WHERE ST_Intersects(geom, ST_GeomFromText(%s, 4326))
                """, (buf_wkt,))
                for cls, nm, gt, gj, bgj in cur.fetchall():
                    if gt in ("ST_Polygon", "ST_MultiPolygon"):
                        water_polys.append({
                            "type": "Feature",
                            "properties": {"source": "overture_water", "class": cls, "name": nm},
                            "geometry": json.loads(gj),
                        })
                        if bgj:
                            edges.append({
                                "type": "Feature",
                                "properties": {"kind": "hydro", "source": "overture_water_shore", "class": cls, "name": nm},
                                "geometry": json.loads(bgj),
                            })
                    elif gt in ("ST_LineString", "ST_MultiLineString"):
                        edges.append({
                            "type": "Feature",
                            "properties": {"kind": "hydro", "source": "overture_water_line", "class": cls, "name": nm},
                            "geometry": json.loads(gj),
                        })
                    n_ov_w += 1
            except Exception as e:
                conn.rollback()
                print(f"overture_water skip: {e}")

            n_nhd = 0
            try:
                cur.execute("""
                    SELECT gnisidlabel, featuretypelabel, ST_AsGeoJSON(ST_Transform(ST_Force2D(shape), 4326))
                    FROM public.usgs_nhdplus
                    WHERE shape && ST_Transform(ST_GeomFromText(%s, 4326), 6350)
                      AND ST_Intersects(shape, ST_Transform(ST_GeomFromText(%s, 4326), 6350))
                """, (buf_wkt, buf_wkt))
                for nm, ft, gj in cur.fetchall():
                    edges.append({
                        "type": "Feature",
                        "properties": {"kind": "hydro_stream", "source": "usgs_nhdplus", "name": nm, "class": ft},
                        "geometry": json.loads(gj),
                    })
                    n_nhd += 1
            except Exception as e:
                conn.rollback()
                print(f"usgs_nhdplus skip: {e}")

            with open(C.EDGES_GEO, "w") as f:
                json.dump({"type": "FeatureCollection", "features": edges}, f)
            with open(C.WATER_POLYS_GEO, "w") as f:
                json.dump({"type": "FeatureCollection", "features": water_polys}, f)

            print(
                f"Fetched Guilford ref: neighbors={[f['properties']['name'] for f in n_feats]}, "
                f"overture_road={n_ov_road}, tiger_road={n_tg_road}, "
                f"overture_water={n_ov_w} (polys={len(water_polys)}), nhd_streams={n_nhd}"
            )
    finally:
        conn.close()


if __name__ == "__main__":
    fetch()
