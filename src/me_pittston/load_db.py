"""Load output/pittston/parcels.geojsonl into acquire.pittston_me on graybase.

Follows repo conventions (acquire.albion_me / acquire.rome_me / acquire.belmont_me):
  - id integer primary key (NOT serial)
  - taxyear integer
  - geom geometry(MultiPolygon,4326) not null
  - GIST + attribute indexes
  - Atomic replace inside a transaction
  - Post-load verification queries
"""
from __future__ import annotations
import json
import os
import psycopg2
from psycopg2.extras import execute_values, Json
import config as C

PARCELS_PATH = os.path.join(C.OUTPUT_DIR, "parcels.geojsonl")
TABLE = "acquire.pittston_me"
STAGE = "acquire.pittston_me_new"

DDL_CREATE = f"""
DROP TABLE IF EXISTS {STAGE};
CREATE TABLE {STAGE} (
    id                 integer PRIMARY KEY,
    parcelid           text,
    map                text,
    lot                text,
    calcacres          double precision,
    taxacres           double precision,
    area_ratio         double precision,
    tax_roll_match     text NOT NULL,
    tax_account        integer,
    map_lot_raw        text,
    taxyear            integer,
    owner              text,
    mailing_addr       text,
    situs_addr         text,
    land_value         integer,
    building_value     integer,
    exempt_value       integer,
    total_value        integer,
    tax_amount         numeric(12,2),
    exemptions         text[],
    deed_ref           text,
    secondary_accounts jsonb,
    source_sheets      text[],
    label_raw          text,
    label_verified     boolean NOT NULL DEFAULT false,
    note               text,
    source_page        integer,
    source_url         text NOT NULL,
    tax_roll_url       text,
    geom               geometry(MultiPolygon,4326) NOT NULL
);
"""

DDL_INDEXES = f"""
CREATE INDEX pittston_me_geom_gist ON {TABLE} USING gist (geom);
CREATE INDEX pittston_me_parcelid_idx ON {TABLE} (parcelid);
CREATE INDEX pittston_me_map_idx ON {TABLE} (map);
CREATE INDEX pittston_me_map_lot_raw_idx ON {TABLE} (map_lot_raw);
CREATE INDEX pittston_me_tax_account_idx ON {TABLE} (tax_account);
CREATE INDEX pittston_me_owner_idx ON {TABLE} (owner);
"""


def main():
    with open(PARCELS_PATH) as f:
        feats = [json.loads(line) for line in f if line.strip()]

    rows = []
    for ft in feats:
        p = ft["properties"]
        rows.append((
            p["id"],
            p["parcelid"],
            p["map"],
            p["lot"],
            p["calcacres"],
            p["taxacres"],
            p["area_ratio"],
            p["tax_roll_match"],
            p["tax_account"],
            p["map_lot_raw"],
            p["taxyear"],
            p["owner"],
            p["mailing_addr"],
            p["situs_addr"],
            p["land_value"],
            p["building_value"],
            p["exempt_value"],
            p["total_value"],
            p["tax_amount"],
            p["exemptions"],
            p["deed_ref"],
            Json(p["secondary_accounts"]) if p["secondary_accounts"] is not None else None,
            p["source_sheets"],
            p["label_raw"],
            p["label_verified"],
            p["note"],
            p["source_page"],
            p["source_url"],
            p["tax_roll_url"],
            json.dumps(ft["geometry"]),
        ))

    conn = psycopg2.connect(
        host=os.environ.get("PGHOST", "graybase"),
        dbname=os.environ.get("PGDATABASE", "landstats"),
        user=os.environ.get("PGUSER", "claude"),
    )
    conn.autocommit = False
    try:
        with conn.cursor() as cur:
            cur.execute(DDL_CREATE)
            execute_values(
                cur,
                f"""
                INSERT INTO {STAGE} (
                    id, parcelid, map, lot, calcacres, taxacres, area_ratio,
                    tax_roll_match, tax_account, map_lot_raw, taxyear, owner,
                    mailing_addr, situs_addr, land_value, building_value,
                    exempt_value, total_value, tax_amount, exemptions, deed_ref,
                    secondary_accounts, source_sheets, label_raw, label_verified,
                    note, source_page, source_url, tax_roll_url, geom
                ) VALUES %s
                """,
                rows,
                template=(
                    "(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,"
                    "ST_Multi(ST_SetSRID(ST_GeomFromGeoJSON(%s),4326)))"
                ),
                page_size=200,
            )
            cur.execute(f"DROP TABLE IF EXISTS {TABLE};")
            cur.execute(f"ALTER TABLE {STAGE} RENAME TO pittston_me;")
            cur.execute(f"ALTER INDEX acquire.pittston_me_new_pkey RENAME TO pittston_me_pkey;")
            cur.execute(DDL_INDEXES)
        conn.commit()

        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT
                    count(*) AS total_rows,
                    count(DISTINCT id) AS distinct_ids,
                    count(*) FILTER (WHERE NOT ST_IsValid(geom)) AS invalid_geoms,
                    count(*) FILTER (WHERE ST_SRID(geom) <> 4326) AS bad_srid,
                    count(*) FILTER (WHERE parcelid IS NOT NULL) AS with_parcelid,
                    count(DISTINCT parcelid) AS distinct_parcelid,
                    count(*) FILTER (WHERE owner IS NOT NULL) AS with_owner,
                    count(*) FILTER (WHERE total_value IS NOT NULL) AS with_value,
                    min(taxyear) AS min_taxyear,
                    max(taxyear) AS max_taxyear,
                    sum(total_value) AS primary_total_value,
                    sum(calcacres)::numeric(10,1) AS sum_calcacres
                FROM {TABLE};
            """)
            cols = [d[0] for d in cur.description]
            print("DB VERIFY:", dict(zip(cols, cur.fetchone())))

            cur.execute(f"""
                SELECT tax_roll_match, count(*), sum(total_value)
                FROM {TABLE}
                GROUP BY 1 ORDER BY 2 DESC;
            """)
            print("BY MATCH TYPE:", cur.fetchall())

            # Check overlaps > 1 m2 directly in PostGIS (geography/UTM 19N)
            cur.execute(f"""
                SELECT count(*), coalesce(round(sum(ST_Area(ST_Intersection(a.geom::geography, b.geom::geography)))::numeric, 2), 0)
                FROM {TABLE} a
                JOIN {TABLE} b ON a.id < b.id AND a.geom && b.geom
                WHERE ST_Intersects(a.geom, b.geom)
                  AND ST_Area(ST_Intersection(ST_Transform(a.geom, 26919), ST_Transform(b.geom, 26919))) > 1.0;
            """)
            print("POSTGIS OVERLAPS > 1 m2:", cur.fetchone())
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    main()
