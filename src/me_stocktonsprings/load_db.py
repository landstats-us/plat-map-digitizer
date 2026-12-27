"""Load validated Stockton Springs, ME digitized parcels + 2026 commitment book into acquire.stocktonsprings_me."""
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
    is_partial boolean not null default false,
    calcacres double precision,
    map_acres double precision,
    taxacres double precision,
    area_ratio double precision,
    tax_roll_match text not null,
    tax_account integer,
    map_lot_raw text,
    taxyear integer,
    owner text,
    mailing_addr text,
    owner_city text,
    owner_state text,
    owner_zip text,
    situs_addr text,
    land_value integer,
    building_value integer,
    exempt_value integer,
    total_value integer,
    tax_amount numeric(12, 2),
    exemptions text[],
    deed_ref text,
    book text,
    page text,
    sale_date date,
    secondary_accounts jsonb,
    source_sheet text not null,
    source_url text not null,
    tax_roll_url text,
    note text,
    loaded_at timestamptz not null default now(),
    geom geometry(MultiPolygon, 4326) not null
);

create index stocktonsprings_me_geom_gist on {C.DB_TABLE} using gist (geom);
create index stocktonsprings_me_parcelid_idx on {C.DB_TABLE} (parcelid);
create index stocktonsprings_me_map_idx on {C.DB_TABLE} (map);
create index stocktonsprings_me_tax_account_idx on {C.DB_TABLE} (tax_account);
create index stocktonsprings_me_owner_idx on {C.DB_TABLE} (owner);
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
        sec = p.get("secondary_accounts")
        ex = p.get("exemptions")
        rows.append((
            idx, p["parcelid"], str(p["map"]), p.get("lot"), p.get("lot_raw"),
            bool(p.get("is_partial", False)), p.get("calcacres"), p.get("map_acres"),
            p.get("taxacres"), p.get("area_ratio"), p.get("tax_roll_match", "unmatched"),
            p.get("tax_account"), p.get("map_lot_raw"), p.get("taxyear"),
            p.get("owner"), p.get("mailing_addr"), p.get("owner_city"),
            p.get("owner_state"), p.get("owner_zip"), p.get("situs_addr"),
            p.get("land_value"), p.get("building_value"), p.get("exempt_value"),
            p.get("total_value"), p.get("tax_amount"), ex if ex else None,
            p.get("deed_ref"), p.get("book"), p.get("page"), p.get("sale_date"),
            json.dumps(sec) if sec else None, p["source_sheet"],
            p.get("source_url", C.SOURCE_URL), p.get("tax_roll_url"), p.get("note"),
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
                    (id, parcelid, map, lot, lot_raw, is_partial, calcacres, map_acres,
                     taxacres, area_ratio, tax_roll_match, tax_account, map_lot_raw, taxyear,
                     owner, mailing_addr, owner_city, owner_state, owner_zip, situs_addr,
                     land_value, building_value, exempt_value, total_value, tax_amount,
                     exemptions, deed_ref, book, page, sale_date, secondary_accounts,
                     source_sheet, source_url, tax_roll_url, note, geom)
                values %s
                """,
                rows,
                template=(
                    "(%s, %s, %s, %s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s, %s, %s::jsonb, "
                    "%s, %s, %s, %s, "
                    "st_multi(st_collectionextract(st_makevalid(st_setsrid(st_geomfromgeojson(%s), 4326)), 3)))"
                ),
                page_size=200,
            )
            cur.execute(f"analyze {C.DB_TABLE}")
            cur.execute(f"""
                select count(*), count(lot), count(tax_account),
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
        f"Loaded {C.DB_TABLE}: {sm[0]} rows, {sm[1]} with lot, linked={sm[2]}, "
        f"sum_calcacres={sm[3]}, invalid={sm[4]}, empty={sm[5]}"
    )


if __name__ == "__main__":
    load(sys.argv[1] if len(sys.argv) > 1 else C.PARCELS_GEOJSONL)
