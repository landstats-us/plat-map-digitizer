"""Load validated Ashland, ME parcels into acquire.ashland_me."""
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
    account integer,
    taxacres double precision,
    calcacres double precision,
    area_ratio double precision,
    tax_roll_match text not null,
    map_lot_raw text,
    owner text,
    mailing_addr text,
    situs_addr text,
    land_value integer,
    building_value integer,
    exempt_value integer,
    total_value integer,
    tax_year integer,
    deed_ref text,
    sale_date text,
    sale_price integer,
    zone_land_use text,
    secondary_records jsonb,
    label_raw text,
    label_verified boolean not null default false,
    source_page integer not null,
    source_url text not null,
    tax_card_url text,
    geom geometry(MultiPolygon, 4326) not null
);

create index ashland_me_geom_gist on {C.DB_TABLE} using gist (geom);
create index ashland_me_parcelid_idx on {C.DB_TABLE} (parcelid);
create index ashland_me_map_idx on {C.DB_TABLE} (map);
create index ashland_me_owner_idx on {C.DB_TABLE} (owner);
create index ashland_me_map_lot_raw_idx on {C.DB_TABLE} (map_lot_raw);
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
        sec = p.get("secondary_records")
        rows.append((
            idx,
            p["parcelid"],
            str(p["map"]),
            p.get("lot"),
            p.get("account"),
            p.get("taxacres"),
            p.get("calcacres"),
            p.get("area_ratio"),
            p.get("tax_roll_match", "unmatched"),
            p.get("map_lot_raw"),
            p.get("owner"),
            p.get("mailing_addr"),
            p.get("situs_addr"),
            p.get("land_value"),
            p.get("building_value"),
            p.get("exempt_value"),
            p.get("total_value"),
            p.get("tax_year"),
            p.get("deed_ref"),
            p.get("sale_date"),
            p.get("sale_price"),
            p.get("zone_land_use"),
            json.dumps(sec) if sec else None,
            p.get("label_raw"),
            bool(p.get("label_verified", False)),
            int(p["source_page"]),
            p.get("source_url", C.MAPS_DRIVE_URL),
            p.get("tax_card_url", C.TAX_CARDS_DRIVE_URL),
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
                    (id, parcelid, map, lot, account, taxacres, calcacres, area_ratio,
                     tax_roll_match, map_lot_raw,
                     owner, mailing_addr, situs_addr, land_value, building_value,
                     exempt_value, total_value, tax_year, deed_ref, sale_date, sale_price,
                     zone_land_use, secondary_records, label_raw, label_verified,
                     source_page, source_url, tax_card_url, geom)
                values %s
                """,
                rows,
                template=(
                    "(%s, %s, %s, %s, %s, %s, %s, %s, "
                    "%s, %s, "
                    "%s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s, %s, %s, "
                    "%s, %s::jsonb, %s, %s, "
                    "%s, %s, %s, "
                    "st_multi(st_collectionextract(st_makevalid(st_setsrid(st_geomfromgeojson(%s), 4326)), 3)))"
                ),
                page_size=200,
            )
            cur.execute(f"analyze {C.DB_TABLE}")
            cur.execute(f"""
                select count(*),
                       count(lot) as with_lot,
                       count(taxacres) as with_taxacres,
                       count(*) filter (where tax_roll_match = 'matched') as matched,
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
        f"{summary[2]} with taxacres, {summary[3]} matched to tax roll, "
        f"sum_calcacres={summary[4]}, invalid={summary[5]}, empty={summary[6]}"
    )


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else C.PARCELS_GEOJSONL
    load(path)
