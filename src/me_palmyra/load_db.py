"""Load validated Palmyra, ME parcels into acquire.palmyra_me."""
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
    roll_map_lot text,
    tax_account integer,
    kml_account integer,
    owner text,
    co_owner text,
    mailing_addr text,
    situs_addr text,
    taxacres double precision,
    gis_acres double precision,
    calcacres double precision,
    land_value integer,
    building_value integer,
    exempt_value integer,
    exempt_code text,
    net_assess integer,
    total_value integer,
    tax_2026 double precision,
    deed_ref text,
    book text,
    page text,
    sale_date text,
    softwood_acres double precision,
    mixedwood_acres double precision,
    hardwood_acres double precision,
    other_acres double precision,
    source_layer text,
    parts_dissolved integer,
    account_shared_parcels integer,
    roll_matched boolean,
    match_method text,
    source_url text not null,
    portal_url text,
    commitment_url text,
    geom geometry(MultiPolygon, 4326) not null
);

create index palmyra_me_geom_gist on {C.DB_TABLE} using gist (geom);
create index palmyra_me_parcelid_idx on {C.DB_TABLE} (parcelid);
create index palmyra_me_tax_account_idx on {C.DB_TABLE} (tax_account);
create index palmyra_me_owner_idx on {C.DB_TABLE} (owner);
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
                p.get("roll_map_lot"),
                p.get("tax_account"),
                p.get("kml_account"),
                p.get("owner"),
                p.get("co_owner"),
                p.get("mailing_addr"),
                p.get("situs_addr"),
                p.get("taxacres"),
                p.get("gis_acres"),
                p.get("calcacres"),
                p.get("land_value"),
                p.get("building_value"),
                p.get("exempt_value"),
                p.get("exempt_code"),
                p.get("net_assess"),
                p.get("total_value"),
                p.get("tax_2026"),
                p.get("deed_ref"),
                p.get("book"),
                p.get("page"),
                p.get("sale_date"),
                p.get("softwood_acres"),
                p.get("mixedwood_acres"),
                p.get("hardwood_acres"),
                p.get("other_acres"),
                p.get("source_layer"),
                p.get("parts_dissolved"),
                p.get("account_shared_parcels"),
                p.get("roll_matched"),
                p.get("match_method"),
                p.get("source_url", C.KML_URL),
                p.get("portal_url", C.PORTAL_URL),
                p.get("commitment_url", C.COMMITMENT_ML_URL),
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
                    (id, parcelid, map, lot, map_lot_raw, roll_map_lot, tax_account, kml_account,
                     owner, co_owner, mailing_addr, situs_addr,
                     taxacres, gis_acres, calcacres,
                     land_value, building_value, exempt_value, exempt_code,
                     net_assess, total_value, tax_2026,
                     deed_ref, book, page, sale_date,
                     softwood_acres, mixedwood_acres, hardwood_acres, other_acres,
                     source_layer, parts_dissolved, account_shared_parcels,
                     roll_matched, match_method,
                     source_url, portal_url, commitment_url, geom)
                values %s
                """,
                rows,
                template=(
                    "(%s,%s,%s,%s,%s,%s,%s,%s,"
                    "%s,%s,%s,%s,"
                    "%s,%s,%s,"
                    "%s,%s,%s,%s,"
                    "%s,%s,%s,"
                    "%s,%s,%s,%s,"
                    "%s,%s,%s,%s,"
                    "%s,%s,%s,"
                    "%s,%s,"
                    "%s,%s,%s,"
                    "st_multi(st_collectionextract(st_makevalid(st_setsrid(st_geomfromgeojson(%s),4326)),3)))"
                ),
                page_size=250,
            )
            cur.execute(f"analyze {C.DB_TABLE}")
            cur.execute(
                f"""
                select count(*),
                       count(tax_account),
                       count(distinct tax_account),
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
