"""Load validated Eagle Lake, ME parcels into acquire.eaglelake_me."""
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
    tax_account integer,
    owner text,
    co_owner text,
    mailing_addr text,
    situs_addr text,
    taxacres double precision,
    calcacres double precision,
    land_value integer,
    building_value integer,
    exempt_value integer,
    net_assess integer,
    total_value integer,
    card_year integer,
    card_total_value integer,
    card_date text,
    card_multi_lot boolean,
    card_match_kind text,
    deed_ref text,
    book text,
    page text,
    sale_date text,
    sale_price integer,
    year_built integer,
    year_remodeled integer,
    sqft_footprint integer,
    zone text,
    neighborhood text,
    parts_dissolved integer,
    source_url text not null,
    cards_url text,
    geom geometry(MultiPolygon, 4326) not null
);

create index eaglelake_me_geom_gist on {C.DB_TABLE} using gist (geom);
create index eaglelake_me_parcelid_idx on {C.DB_TABLE} (parcelid);
create index eaglelake_me_tax_account_idx on {C.DB_TABLE} (tax_account);
create index eaglelake_me_owner_idx on {C.DB_TABLE} (owner);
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
                p.get("tax_account"),
                p.get("owner"),
                p.get("co_owner"),
                p.get("mailing_addr"),
                p.get("situs_addr"),
                p.get("taxacres"),
                p.get("calcacres"),
                p.get("land_value"),
                p.get("building_value"),
                p.get("exempt_value"),
                p.get("net_assess"),
                p.get("total_value"),
                p.get("card_year"),
                p.get("card_total_value"),
                p.get("card_date"),
                p.get("card_multi_lot"),
                p.get("card_match_kind"),
                p.get("deed_ref"),
                p.get("book"),
                p.get("page"),
                p.get("sale_date"),
                p.get("sale_price"),
                p.get("year_built"),
                p.get("year_remodeled"),
                p.get("sqft_footprint"),
                p.get("zone"),
                p.get("neighborhood"),
                p.get("parts_dissolved"),
                p.get("source_url", C.KMZ_URL),
                p.get("cards_url", C.TAX_CARDS_URL),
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
                    (id, parcelid, map, lot, map_lot_raw, tax_account, owner, co_owner,
                     mailing_addr, situs_addr, taxacres, calcacres,
                     land_value, building_value, exempt_value, net_assess, total_value,
                     card_year, card_total_value, card_date, card_multi_lot, card_match_kind,
                     deed_ref, book, page, sale_date, sale_price,
                     year_built, year_remodeled, sqft_footprint,
                     zone, neighborhood, parts_dissolved,
                     source_url, cards_url, geom)
                values %s
                """,
                rows,
                template=(
                    "(%s,%s,%s,%s,%s,%s,%s,%s,"
                    "%s,%s,%s,%s,"
                    "%s,%s,%s,%s,%s,"
                    "%s,%s,%s,%s,%s,"
                    "%s,%s,%s,%s,%s,"
                    "%s,%s,%s,"
                    "%s,%s,%s,"
                    "%s,%s,"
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
