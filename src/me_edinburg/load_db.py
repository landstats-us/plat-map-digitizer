"""Load validated Edinburg, ME parcels + 2026 ValuationBook + Hamlin LandCard & BuildingCard data into acquire.edinburg_me."""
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
    calcacres double precision,
    area_ratio double precision,
    tax_roll_match text not null,
    tax_account integer,
    cama_account text,
    map_lot_raw text,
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
    book text,
    page text,
    sale_amt bigint,
    sale_date date,
    property_type text,
    usedesc text,
    numbldgs integer,
    bldgsqft integer,
    numfloors integer,
    fullbaths integer,
    halfbaths integer,
    heating text,
    roofcover text,
    foundation text,
    siding text,
    cama_card jsonb,
    secondary_accounts jsonb,
    source_sheets text[],
    label_raw text,
    label_verified boolean not null default false,
    note text,
    source_page integer not null,
    source_url text not null,
    tax_roll_url text,
    geom geometry(MultiPolygon, 4326) not null
);

create index edinburg_me_geom_gist on {C.DB_TABLE} using gist (geom);
create index edinburg_me_parcelid_idx on {C.DB_TABLE} (parcelid);
create index edinburg_me_map_idx on {C.DB_TABLE} (map);
create index edinburg_me_tax_account_idx on {C.DB_TABLE} (tax_account);
create index edinburg_me_cama_account_idx on {C.DB_TABLE} (cama_account);
create index edinburg_me_owner_idx on {C.DB_TABLE} (owner);
create index edinburg_me_map_lot_raw_idx on {C.DB_TABLE} (map_lot_raw);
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
        cc = p.get("cama_card")
        ex = p.get("exemptions")
        ss = p.get("source_sheets")
        rows.append((
            idx,
            p["parcelid"],
            str(p["map"]),
            p.get("lot"),
            p.get("taxacres"),
            p.get("calcacres"),
            p.get("area_ratio"),
            p.get("tax_roll_match", "unmatched"),
            p.get("tax_account"),
            p.get("cama_account"),
            p.get("map_lot_raw"),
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
            p.get("book"),
            p.get("page"),
            p.get("sale_amt"),
            p.get("sale_date"),
            p.get("property_type"),
            p.get("usedesc"),
            p.get("numbldgs"),
            p.get("bldgsqft"),
            p.get("numfloors"),
            p.get("fullbaths"),
            p.get("halfbaths"),
            p.get("heating"),
            p.get("roofcover"),
            p.get("foundation"),
            p.get("siding"),
            json.dumps(cc) if cc else None,
            json.dumps(sec) if sec else None,
            ss if ss else None,
            p.get("label_raw"),
            bool(p.get("label_verified", False)),
            p.get("note"),
            int(p["source_page"]),
            p.get("source_url", C.SOURCE_URL),
            p.get("tax_roll_url"),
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
                    (id, parcelid, map, lot, taxacres, calcacres, area_ratio,
                     tax_roll_match, tax_account, cama_account, map_lot_raw,
                     owner, mailing_addr, situs_addr, land_value, building_value,
                     exempt_value, total_value, tax_amount, exemptions, deed_ref,
                     book, page, sale_amt, sale_date, property_type, usedesc,
                     numbldgs, bldgsqft, numfloors, fullbaths, halfbaths,
                     heating, roofcover, foundation, siding, cama_card,
                     secondary_accounts, source_sheets, label_raw, label_verified,
                     note, source_page, source_url, tax_roll_url, geom)
                values %s
                """,
                rows,
                template=(
                    "(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s::date, %s, %s, "
                    "%s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s, %s::jsonb, "
                    "%s::jsonb, %s, %s, %s, %s, %s, %s, %s, "
                    "st_multi(st_collectionextract(st_makevalid(st_setsrid(st_geomfromgeojson(%s), 4326)), 3)))"
                ),
                page_size=200,
            )
            cur.execute(f"analyze {C.DB_TABLE}")
            cur.execute(f"""
                select count(*),
                       count(tax_account) as linked,
                       count(situs_addr) as situs,
                       count(book) as book,
                       count(sale_amt) as sale_amt,
                       count(sale_date) as sale_date,
                       count(bldgsqft) as sqft,
                       count(heating) as heating,
                       count(usedesc) as usedesc,
                       round(sum(calcacres)::numeric, 2) as sum_ac,
                       count(*) filter (where not st_isvalid(geom)) as inv,
                       count(*) filter (where st_isempty(geom)) as emp,
                       round(avg(st_npoints(geom))::numeric, 1) as avg_pts,
                       max(st_npoints(geom)) as max_pts
                from {C.DB_TABLE}
            """)
            s = cur.fetchone()
        conn.commit()
    finally:
        conn.close()
    print(
        f"Loaded {C.DB_TABLE}: {s[0]} rows, linked={s[1]}, situs={s[2]}, book={s[3]}, "
        f"sale_amt={s[4]}, sale_date={s[5]}, sqft={s[6]}, heating={s[7]}, usedesc={s[8]}, "
        f"sum_ac={s[9]}, inv={s[10]}, emp={s[11]}, avg_pts={s[12]}, max_pts={s[13]}"
    )


if __name__ == "__main__":
    load(sys.argv[1] if len(sys.argv) > 1 else C.PARCELS_GEOJSONL)
