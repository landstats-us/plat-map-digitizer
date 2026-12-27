"""Load validated 2026 Willimantic, ME digitized parcels + valuation-book links into acquire.willimantic_me."""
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
    map_acres double precision,
    calcacres double precision,
    area_ratio double precision,
    tax_roll_match text not null,
    tax_account integer,
    map_lot_raw text,
    is_multi_lot boolean not null default false,
    owner text,
    mailing_addr text,
    situs_addr text,
    land_value integer,
    building_value integer,
    exempt_value integer,
    total_value integer,
    tax_amount numeric(12, 2),
    exemptions text[],
    deed_ref text,
    secondary_accounts jsonb,
    label_raw text,
    label_verified boolean not null default false,
    source_page integer not null,
    source_url text not null,
    tax_roll_url text,
    geom geometry(MultiPolygon, 4326) not null
);

create index willimantic_me_geom_gist on {C.DB_TABLE} using gist (geom);
create index willimantic_me_parcelid_idx on {C.DB_TABLE} (parcelid);
create index willimantic_me_map_idx on {C.DB_TABLE} (map);
create index willimantic_me_tax_account_idx on {C.DB_TABLE} (tax_account);
create index willimantic_me_owner_idx on {C.DB_TABLE} (owner);
create index willimantic_me_map_lot_raw_idx on {C.DB_TABLE} (map_lot_raw);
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
            idx,
            p["parcelid"],
            str(p["map"]),
            p.get("lot"),
            p.get("taxacres"),
            p.get("map_acres"),
            p.get("calcacres"),
            p.get("area_ratio"),
            p.get("tax_roll_match", "unmatched"),
            p.get("tax_account"),
            p.get("map_lot_raw"),
            bool(p.get("is_multi_lot", False)),
            p.get("owner"),
            p.get("mailing_addr"),
            p.get("situs_addr"),
            p.get("land_value"),
            p.get("building_value"),
            p.get("exempt_value"),
            p.get("total_value"),
            p.get("tax_amount"),
            ex if ex else None,
            p.get("deed_ref"),
            json.dumps(sec) if sec else None,
            p.get("label_raw"),
            bool(p.get("label_verified", False)),
            int(p["source_page"]),
            p.get("source_url", C.SOURCE_URL),
            p.get("tax_roll_url", C.COMMITMENT_URL),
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
                    (id, parcelid, map, lot, taxacres, map_acres, calcacres, area_ratio,
                     tax_roll_match, tax_account, map_lot_raw, is_multi_lot,
                     owner, mailing_addr, situs_addr, land_value, building_value,
                     exempt_value, total_value, tax_amount, exemptions, deed_ref,
                     secondary_accounts, label_raw, label_verified,
                     source_page, source_url, tax_roll_url, geom)
                values %s
                """,
                rows,
                template="(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s,%s,ST_Multi(ST_SetSRID(ST_GeomFromGeoJSON(%s),4326)))",
                page_size=200,
            )
            cur.execute(f"""
                select count(*),
                       sum(case when not ST_IsValid(geom) then 1 else 0 end),
                       sum(case when ST_IsEmpty(geom) then 1 else 0 end),
                       count(tax_account),
                       round((sum(ST_Area(geom::geography))/4046.8564224)::numeric, 2)
                from {C.DB_TABLE}
            """)
            cnt, n_inv, n_emp, n_linked, ac = cur.fetchone()
        conn.commit()
        print(f"Loaded {cnt} rows into {C.DB_TABLE} (invalid={n_inv}, empty={n_emp}, linked={n_linked}, area={ac} ac)")
    finally:
        conn.close()


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else C.PARCELS_GEOJSONL
    load(p)
