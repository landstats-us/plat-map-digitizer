"""Load validated Grand Isle, Maine digitized parcels into acquire.grandisle_me."""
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
    lot_raw text,
    tier text not null,
    calcacres double precision,
    tax_roll_match text not null,
    taxyear integer,
    owner text,
    deed_ref text,
    book text,
    page text,
    note text,
    label_raw text,
    source_sheet text not null,
    source_url text not null,
    tax_roll_url text,
    loaded_at timestamptz not null default now(),
    geom geometry(MultiPolygon, 4326) not null
);

create index grandisle_me_geom_gist on {C.DB_TABLE} using gist (geom);
create index grandisle_me_parcelid_idx on {C.DB_TABLE} (parcelid);
create index grandisle_me_map_idx on {C.DB_TABLE} (map);
create index grandisle_me_owner_idx on {C.DB_TABLE} (owner);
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
            p.get("lot_raw"),
            p.get("tier", "rural"),
            p.get("calcacres"),
            p.get("tax_roll_match", "unmatched"),
            p.get("taxyear"),
            p.get("owner"),
            p.get("deed_ref"),
            p.get("book"),
            p.get("page"),
            p.get("note"),
            p.get("label_raw"),
            str(p["source_sheet"]),
            p.get("source_url", C.MAPS_PAGE_URL),
            C.COMMITMENT_URL,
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
                    (id, parcelid, map, lot, lot_raw, tier, calcacres,
                     tax_roll_match, taxyear, owner, deed_ref, book, page,
                     note, label_raw, source_sheet, source_url, tax_roll_url, geom)
                values %s
                """,
                rows,
                template=(
                    "(%s, %s, %s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s, %s, "
                    "st_multi(st_collectionextract(st_makevalid(st_setsrid(st_geomfromgeojson(%s), 4326)), 3)))"
                ),
                page_size=200,
            )
            cur.execute(f"analyze {C.DB_TABLE}")
            cur.execute(f"""
                select count(*),
                       count(*) filter (where parcelid not like 'UNK_%%'),
                       count(owner),
                       count(deed_ref),
                       round(sum(calcacres)::numeric, 1),
                       count(*) filter (where not st_isvalid(geom)),
                       count(*) filter (where st_isempty(geom))
                from {C.DB_TABLE}
            """)
            sm = cur.fetchone()
        conn.commit()
    finally:
        conn.close()
    print(
        f"Loaded {C.DB_TABLE}: {sm[0]} rows, labeled={sm[1]}, owner={sm[2]}, "
        f"deed_ref={sm[3]}, sum_calcacres={sm[4]}, invalid={sm[5]}, empty={sm[6]}"
    )


if __name__ == "__main__":
    load(sys.argv[1] if len(sys.argv) > 1 else C.PARCELS_GEOJSONL)
