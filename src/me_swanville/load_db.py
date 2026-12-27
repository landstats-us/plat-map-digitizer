"""Load validated Swanville, ME April 2025 official KMZ parcels into acquire.swanville_me."""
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
    prev_owner text,
    situs_addr text,
    taxacres double precision,
    gis_acres double precision,
    calcacres double precision,
    land_value integer,
    building_value integer,
    exempt_value integer,
    net_assess integer,
    total_value integer,
    deed_ref text,
    book text,
    page text,
    sale_date text,
    year_built integer,
    zone text,
    topography text,
    utilities text,
    street_surface text,
    softwood_acres double precision,
    mixedwood_acres double precision,
    hardwood_acres double precision,
    moho text,
    upd_date text,
    parts_dissolved integer,
    source_url text not null,
    portal_url text,
    geom geometry(MultiPolygon, 4326) not null
);

create index swanville_me_geom_gist on {C.DB_TABLE} using gist (geom);
create index swanville_me_parcelid_idx on {C.DB_TABLE} (parcelid);
create index swanville_me_tax_account_idx on {C.DB_TABLE} (tax_account);
create index swanville_me_owner_idx on {C.DB_TABLE} (owner);
"""


def load(geojsonl_path: str = C.PARCELS_GEOJSONL):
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
        rows.append((
            row_id,
            p["parcelid"],
            p.get("map"),
            p.get("lot"),
            p.get("map_lot_raw"),
            p.get("tax_account"),
            p.get("owner"),
            p.get("prev_owner"),
            p.get("situs_addr"),
            p.get("taxacres"),
            p.get("gis_acres"),
            p.get("calcacres"),
            p.get("land_value"),
            p.get("building_value"),
            p.get("exempt_value"),
            p.get("net_assess"),
            p.get("total_value"),
            p.get("deed_ref"),
            p.get("book"),
            p.get("page"),
            p.get("sale_date"),
            p.get("year_built"),
            p.get("zone"),
            p.get("topography"),
            p.get("utilities"),
            p.get("street_surface"),
            p.get("softwood_acres"),
            p.get("mixedwood_acres"),
            p.get("hardwood_acres"),
            p.get("moho"),
            p.get("upd_date"),
            p.get("parts_dissolved"),
            p.get("source_url", C.KMZ_URL),
            p.get("portal_url", C.PORTAL_URL),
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
                    (id, parcelid, map, lot, map_lot_raw, tax_account, owner, prev_owner,
                     situs_addr, taxacres, gis_acres, calcacres,
                     land_value, building_value, exempt_value, net_assess, total_value,
                     deed_ref, book, page, sale_date, year_built,
                     zone, topography, utilities, street_surface,
                     softwood_acres, mixedwood_acres, hardwood_acres,
                     moho, upd_date, parts_dissolved, source_url, portal_url, geom)
                values %s
                """,
                rows,
                template=(
                    "(%s,%s,%s,%s,%s,%s,%s,%s,"
                    "%s,%s,%s,%s,"
                    "%s,%s,%s,%s,%s,"
                    "%s,%s,%s,%s,%s,"
                    "%s,%s,%s,%s,"
                    "%s,%s,%s,"
                    "%s,%s,%s,%s,%s,"
                    "st_multi(st_collectionextract(st_makevalid(st_setsrid(st_geomfromgeojson(%s),4326)),3)))"
                ),
                page_size=250,
            )
            cur.execute(f"analyze {C.DB_TABLE}")
            cur.execute(f"""
                select count(*),
                       count(tax_account),
                       count(distinct tax_account),
                       count(owner),
                       count(total_value),
                       round(sum(calcacres)::numeric, 1),
                       count(*) filter (where not st_isvalid(geom)),
                       count(*) filter (where st_isempty(geom))
                from {C.DB_TABLE}
            """)
            print("Loaded acquire.swanville_me:", cur.fetchone())
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    load(sys.argv[1] if len(sys.argv) > 1 else C.PARCELS_GEOJSONL)
