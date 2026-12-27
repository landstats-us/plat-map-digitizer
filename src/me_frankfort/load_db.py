"""Load validated Frankfort, ME digitized parcels + 2026 commitment-book links into acquire.frankfort_me."""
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
    source_sheet text,
    source_sheets text[],
    taxacres double precision,
    calcacres double precision,
    area_ratio double precision,
    tax_roll_match text not null,
    tax_account integer,
    map_lot_raw text,
    owner text,
    owner_list text,
    owner_street text,
    owner_city text,
    owner_state text,
    owner_zip text,
    mailing_addr text,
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
    sale_date text,
    secondary_accounts jsonb,
    raw_label text,
    confidence text,
    notes text,
    source_url text not null,
    tax_roll_url text,
    geom geometry(MultiPolygon, 4326) not null
);

create index frankfort_me_geom_gist on {C.DB_TABLE} using gist (geom);
create index frankfort_me_parcelid_idx on {C.DB_TABLE} (parcelid);
create index frankfort_me_map_idx on {C.DB_TABLE} (map);
create index frankfort_me_tax_account_idx on {C.DB_TABLE} (tax_account);
create index frankfort_me_owner_idx on {C.DB_TABLE} (owner);
"""


def load(geojsonl_path: str = C.PARCELS_GEOJSONL):
    feats = read_geojsonl(geojsonl_path)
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
            str(p["map"]),
            p.get("lot"),
            p.get("source_sheet"),
            p.get("source_sheets") or None,
            p.get("taxacres"),
            p.get("calcacres"),
            p.get("area_ratio"),
            p.get("tax_roll_match", "unmatched"),
            p.get("tax_account"),
            p.get("map_lot_raw"),
            p.get("owner"),
            p.get("owner_list"),
            p.get("owner_street"),
            p.get("owner_city"),
            p.get("owner_state"),
            p.get("owner_zip"),
            p.get("mailing_addr"),
            p.get("situs_addr"),
            p.get("land_value"),
            p.get("building_value"),
            p.get("exempt_value"),
            p.get("total_value"),
            p.get("tax_amount"),
            p.get("exemptions") or None,
            p.get("deed_ref"),
            p.get("book"),
            p.get("page"),
            p.get("sale_date"),
            json.dumps(p["secondary_accounts"]) if p.get("secondary_accounts") else None,
            p.get("raw_label"),
            p.get("confidence"),
            p.get("notes"),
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
                    (id, parcelid, map, lot, source_sheet, source_sheets, taxacres, calcacres, area_ratio,
                     tax_roll_match, tax_account, map_lot_raw, owner, owner_list,
                     owner_street, owner_city, owner_state, owner_zip, mailing_addr, situs_addr,
                     land_value, building_value, exempt_value, total_value, tax_amount,
                     exemptions, deed_ref, book, page, sale_date, secondary_accounts,
                     raw_label, confidence, notes, source_url, tax_roll_url, geom)
                values %s
                """,
                rows,
                template=(
                    "(%s,%s,%s,%s,%s,%s,%s,%s,%s,"
                    "%s,%s,%s,%s,%s,"
                    "%s,%s,%s,%s,%s,%s,"
                    "%s,%s,%s,%s,%s,"
                    "%s,%s,%s,%s,%s,%s::jsonb,"
                    "%s,%s,%s,%s,%s,"
                    "st_multi(st_collectionextract(st_makevalid(st_setsrid(st_geomfromgeojson(%s),4326)),3)))"
                ),
                page_size=200,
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
            print("Loaded acquire.frankfort_me:", cur.fetchone())
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    load(sys.argv[1] if len(sys.argv) > 1 else C.PARCELS_GEOJSONL)
