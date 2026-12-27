"""Load validated Caratunk, ME parcels into acquire.caratunk_me."""
from __future__ import annotations

import json
import os
import sys

import psycopg2
from psycopg2.extras import execute_values

import config as C

DDL = f"""
create schema if not exists acquire;

drop table if exists {C.DB_TABLE};
create table {C.DB_TABLE} (
    id integer primary key,
    parcelid text not null,
    map text,
    lot text,
    map_lot_raw text,
    mls_key text,
    mls_raw text,
    owner text,
    co_owner text,
    mailing_addr text,
    situs_addr text,
    prop_notes text,
    comments text,
    taxacres double precision,
    gis_acres double precision,
    calcacres double precision,
    land_value integer,
    building_value integer,
    personal_prop_value integer,
    exempt_value integer,
    exempt_code text,
    net_assess integer,
    total_value integer,
    tax_2025 double precision,
    deed_ref text,
    book text,
    page text,
    edit_date text,
    source_layer text,
    parts_dissolved integer,
    account_shared_parcels integer,
    roll_matched boolean,
    match_method text,
    kmz_newer_than_roll boolean,
    source_url text not null,
    portal_url text,
    geom geometry(MultiPolygon, 4326) not null
);

create index caratunk_me_geom_gist on {C.DB_TABLE} using gist (geom);
create index caratunk_me_parcelid_idx on {C.DB_TABLE} (parcelid);
create index caratunk_me_mls_key_idx on {C.DB_TABLE} (mls_key);
create index caratunk_me_owner_idx on {C.DB_TABLE} (owner);
"""


def load(geojsonl_path: str = C.PARCELS_GEOJSONL) -> None:
    with open(geojsonl_path) as f:
        feats = [json.loads(line) for line in f if line.strip()]
    if not feats:
        raise RuntimeError(f"No features in {geojsonl_path}")

    rows = []
    for row_id, ft in enumerate(feats, 1):
        p = ft["properties"]
        g = ft["geometry"]
        if not g:
            continue
        rows.append(
            (
                row_id,
                p["parcelid"],
                p.get("map"),
                p.get("lot"),
                p.get("map_lot_raw"),
                p.get("mls_key"),
                p.get("mls_raw"),
                p.get("owner"),
                p.get("co_owner"),
                p.get("mailing_addr"),
                p.get("situs_addr"),
                p.get("prop_notes"),
                p.get("comments"),
                p.get("taxacres"),
                p.get("gis_acres"),
                p.get("calcacres"),
                p.get("land_value"),
                p.get("building_value"),
                p.get("personal_prop_value"),
                p.get("exempt_value"),
                p.get("exempt_code"),
                p.get("net_assess"),
                p.get("total_value"),
                p.get("tax_2025"),
                p.get("deed_ref"),
                p.get("book"),
                p.get("page"),
                p.get("edit_date"),
                p.get("source_layer"),
                p.get("parts_dissolved"),
                p.get("account_shared_parcels"),
                p.get("roll_matched"),
                p.get("match_method"),
                p.get("kmz_newer_than_roll"),
                p.get("source_url", C.KMZ_URL),
                p.get("portal_url", C.PORTAL_URL),
                json.dumps(g),
            )
        )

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
                    (id, parcelid, map, lot, map_lot_raw, mls_key, mls_raw,
                     owner, co_owner, mailing_addr, situs_addr, prop_notes, comments,
                     taxacres, gis_acres, calcacres,
                     land_value, building_value, personal_prop_value, exempt_value, exempt_code,
                     net_assess, total_value, tax_2025,
                     deed_ref, book, page, edit_date, source_layer,
                     parts_dissolved, account_shared_parcels, roll_matched, match_method,
                     kmz_newer_than_roll, source_url, portal_url, geom)
                values %s
                """,
                rows,
                template=(
                    "(%s,%s,%s,%s,%s,%s,%s,"
                    "%s,%s,%s,%s,%s,%s,"
                    "%s,%s,%s,"
                    "%s,%s,%s,%s,%s,"
                    "%s,%s,%s,"
                    "%s,%s,%s,%s,%s,"
                    "%s,%s,%s,%s,"
                    "%s,%s,%s,"
                    "st_multi(st_collectionextract(st_makevalid(st_setsrid(st_geomfromgeojson(%s),4326)),3)))"
                ),
                page_size=250,
            )
            cur.execute(f"analyze {C.DB_TABLE}")
            cur.execute(
                f"""
                select count(*),
                       count(distinct parcelid),
                       count(owner),
                       count(mailing_addr),
                       count(total_value),
                       round(sum(calcacres)::numeric, 2),
                       count(*) filter (where not st_isvalid(geom)),
                       count(*) filter (where st_isempty(geom))
                from {C.DB_TABLE}
                """
            )
            print(f"Loaded {C.DB_TABLE}:", cur.fetchone())
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    load(sys.argv[1] if len(sys.argv) > 1 else C.PARCELS_GEOJSONL)
