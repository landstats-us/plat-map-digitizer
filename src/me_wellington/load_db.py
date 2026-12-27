"""Load validated Wellington, ME parcels into acquire.wellington_me."""
from __future__ import annotations

import json
import sys

from psycopg2.extras import Json, execute_values

import config as C
import geo_utils as G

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
    mailing_addr text,
    situs_addr text,
    calcacres double precision,
    land_value double precision,
    building_value double precision,
    exempt_value double precision,
    net_value double precision,
    total_value double precision,
    tax_2026 double precision,
    exemptions text,
    deed_ref text,
    book text,
    page text,
    softwood_acres double precision,
    hardwood_acres double precision,
    mixedwood_acres double precision,
    tg_total_acres double precision,
    source_sheets text,
    parts_dissolved integer,
    roll_matched boolean,
    secondary_accounts jsonb,
    n_secondary_accounts integer,
    source_url text not null,
    portal_url text,
    geom geometry(MultiPolygon, 4326) not null
);

create index wellington_me_geom_gist on {C.DB_TABLE} using gist (geom);
create index wellington_me_parcelid_idx on {C.DB_TABLE} (parcelid);
create index wellington_me_tax_account_idx on {C.DB_TABLE} (tax_account);
create index wellington_me_owner_idx on {C.DB_TABLE} (owner);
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
        sec = p.get("secondary_accounts")
        rows.append((
            row_id,
            p["parcelid"],
            p.get("map"),
            p.get("lot"),
            p.get("map_lot_raw"),
            p.get("tax_account"),
            p.get("owner"),
            p.get("mailing_addr"),
            p.get("situs_addr"),
            p.get("calcacres"),
            p.get("land_value"),
            p.get("building_value"),
            p.get("exempt_value"),
            p.get("net_value"),
            p.get("total_value"),
            p.get("tax_2026"),
            p.get("exemptions"),
            p.get("deed_ref"),
            p.get("book"),
            p.get("page"),
            p.get("softwood_acres"),
            p.get("hardwood_acres"),
            p.get("mixedwood_acres"),
            p.get("tg_total_acres"),
            p.get("source_sheets"),
            p.get("parts_dissolved"),
            p.get("roll_matched"),
            Json(sec) if sec else None,
            p.get("n_secondary_accounts", 0),
            p.get("source_url", C.PORTAL_URL),
            p.get("portal_url", C.PORTAL_URL),
            json.dumps(g),
        ))

    conn = G.pg_connect()
    try:
        conn.autocommit = False
        with conn.cursor() as cur:
            cur.execute(DDL)
            execute_values(
                cur,
                f"""
                insert into {C.DB_TABLE}
                    (id, parcelid, map, lot, map_lot_raw, tax_account, owner, mailing_addr,
                     situs_addr, calcacres, land_value, building_value, exempt_value,
                     net_value, total_value, tax_2026, exemptions, deed_ref, book, page,
                     softwood_acres, hardwood_acres, mixedwood_acres, tg_total_acres,
                     source_sheets, parts_dissolved, roll_matched, secondary_accounts,
                     n_secondary_accounts, source_url, portal_url, geom)
                values %s
                """,
                rows,
                template=(
                    "(%s,%s,%s,%s,%s,%s,%s,%s,"
                    "%s,%s,%s,%s,%s,"
                    "%s,%s,%s,%s,%s,%s,%s,"
                    "%s,%s,%s,%s,"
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
                       count(tax_account),
                       count(distinct tax_account),
                       count(owner),
                       count(total_value),
                       round(sum(calcacres)::numeric, 2),
                       count(*) filter (where not st_isvalid(geom)),
                       count(*) filter (where st_isempty(geom))
                from {C.DB_TABLE}
                """
            )
            print(f"Loaded {C.DB_TABLE}:", cur.fetchone())
            cur.execute(
                f"""
                select count(*) from {C.DB_TABLE} a
                join {C.DB_TABLE} b on a.id < b.id and st_intersects(a.geom, b.geom)
                where st_area(st_intersection(a.geom, b.geom)::geography) > 1.0
                """
            )
            print("PostGIS overlaps > 1 m2:", cur.fetchone()[0])
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    load(sys.argv[1] if len(sys.argv) > 1 else C.PARCELS_GEOJSONL)
