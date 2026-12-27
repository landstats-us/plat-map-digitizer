"""Load validated Roxbury, ME digitized parcels into acquire.roxbury_me."""
from __future__ import annotations
import json
import os
import sys
import psycopg2
from psycopg2.extras import execute_values
import config as C
from geo_utils import read_geojsonl

DDL = f"""
create schema if not exists acquire;

drop table if exists {C.DB_TABLE};
create table {C.DB_TABLE} (
    id integer primary key,
    parcelid text not null,
    map text not null,
    lot text,
    taxacres double precision,
    calcacres double precision,
    area_ratio double precision,
    tax_roll_match text not null,
    label_raw text,
    label_verified boolean not null default false,
    source_sheets text[],
    source_page integer not null,
    source_url text not null,
    geom geometry(MultiPolygon, 4326) not null
);

create index roxbury_me_geom_gist on {C.DB_TABLE} using gist (geom);
create index roxbury_me_parcelid_idx on {C.DB_TABLE} (parcelid);
create index roxbury_me_map_idx on {C.DB_TABLE} (map);
"""


def load(geojsonl_path: str = C.PARCELS_GEOJSONL):
    feats = read_geojsonl(geojsonl_path)
    if not feats:
        raise RuntimeError(f"No features found in {geojsonl_path}")

    rows = []
    for idx, ft in enumerate(feats, 1):
        p = ft["properties"]
        g = ft["geometry"]
        if not g:
            continue
        rows.append((
            idx,
            p["parcelid"],
            str(p["map"]),
            p.get("lot"),
            p.get("taxacres"),
            p.get("calcacres"),
            p.get("area_ratio"),
            p.get("tax_roll_match", "unavailable"),
            p.get("label_raw"),
            bool(p.get("label_verified", False)),
            p.get("source_sheets") or [str(p["map"])],
            int(p.get("source_page", 1)),
            p.get("source_url", C.SOURCE_URL),
            json.dumps(g),
        ))

    conn = psycopg2.connect(
        host=os.environ.get("PGHOST", "graybase"),
        dbname=os.environ.get("PGDATABASE", "landstats"),
        user=os.environ.get("PGUSER", "claude"),
    )
    try:
        conn.autocommit = False
        with conn.cursor() as cur:
            cur.execute(DDL)
            execute_values(
                cur,
                f"""
                insert into {C.DB_TABLE}
                    (id, parcelid, map, lot, taxacres, calcacres, area_ratio,
                     tax_roll_match, label_raw, label_verified, source_sheets,
                     source_page, source_url, geom)
                values %s
                """,
                rows,
                template=(
                    "(%s, %s, %s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s, %s, %s, "
                    "st_multi(st_collectionextract(st_makevalid(st_setsrid(st_geomfromgeojson(%s), 4326)), 3)))"
                ),
                page_size=200,
            )
            cur.execute(f"analyze {C.DB_TABLE}")
            cur.execute(f"""
                select count(*),
                       count(lot) as with_lot,
                       round(sum(calcacres)::numeric, 1) as sum_calcacres,
                       count(*) filter (where not st_isvalid(geom)) as invalid,
                       count(*) filter (where st_isempty(geom)) as empty
                from {C.DB_TABLE}
            """)
            summary = cur.fetchone()
        conn.commit()
    finally:
        conn.close()
    print(
        f"Loaded {C.DB_TABLE}: {summary[0]} rows, {summary[1]} with lot, "
        f"sum_calcacres={summary[2]}, invalid={summary[3]}, empty={summary[4]}"
    )


if __name__ == "__main__":
    load(sys.argv[1] if len(sys.argv) > 1 else C.PARCELS_GEOJSONL)
