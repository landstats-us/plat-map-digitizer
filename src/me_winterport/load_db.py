"""Load validated Winterport, ME digitized parcels + 2023-2024 & 2027 commitment-book links
into acquire.winterport_me."""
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
    kind text,
    is_partial boolean not null default false,
    calcacres double precision,
    taxacres double precision,
    area_ratio double precision,
    tax_roll_match_2023 text not null,
    tax_roll_match_2027 text not null,
    tax_account integer,
    tax_account_2023 integer,
    tax_account_2027 integer,
    map_lot_raw_2023 text,
    map_lot_raw_2027 text,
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
    owner_2023 text,
    land_value_2023 integer,
    building_value_2023 integer,
    exempt_value_2023 integer,
    total_value_2023 integer,
    tax_amount_2023 numeric(12, 2),
    secondary_accounts_2023 jsonb,
    secondary_accounts_2027 jsonb,
    source_sheet text not null,
    source_url text not null,
    tax_roll_2023_url text,
    tax_roll_2027_url text,
    note text,
    loaded_at timestamptz not null default now(),
    geom geometry(MultiPolygon, 4326) not null
);

create index winterport_me_geom_gist on {C.DB_TABLE} using gist (geom);
create index winterport_me_parcelid_idx on {C.DB_TABLE} (parcelid);
create index winterport_me_map_idx on {C.DB_TABLE} (map);
create index winterport_me_tax_account_idx on {C.DB_TABLE} (tax_account);
create index winterport_me_owner_idx on {C.DB_TABLE} (owner);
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
        sec23 = p.get("secondary_accounts_2023")
        sec27 = p.get("secondary_accounts_2027")
        ex = p.get("exemptions")
        rows.append((
            idx,
            p["parcelid"],
            str(p["map"]),
            p.get("lot"),
            p.get("lot_raw"),
            p.get("kind"),
            bool(p.get("is_partial", False)),
            p.get("calcacres"),
            p.get("taxacres"),
            p.get("area_ratio"),
            p.get("tax_roll_match_2023", "unmatched"),
            p.get("tax_roll_match_2027", "unmatched"),
            p.get("tax_account"),
            p.get("tax_account_2023"),
            p.get("tax_account_2027"),
            p.get("map_lot_raw_2023"),
            p.get("map_lot_raw_2027"),
            p.get("taxyear"),
            p.get("owner"),
            p.get("mailing_addr"),
            p.get("owner_city"),
            p.get("owner_state"),
            p.get("owner_zip"),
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
            p.get("sale_date"),
            p.get("owner_2023"),
            p.get("land_value_2023"),
            p.get("building_value_2023"),
            p.get("exempt_value_2023"),
            p.get("total_value_2023"),
            p.get("tax_amount_2023"),
            json.dumps(sec23) if sec23 else None,
            json.dumps(sec27) if sec27 else None,
            p["source_sheet"],
            p.get("source_url", C.SOURCE_URL),
            p.get("tax_roll_2023_url"),
            p.get("tax_roll_2027_url"),
            p.get("note"),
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
                    (id, parcelid, map, lot, lot_raw, kind, is_partial, calcacres, taxacres, area_ratio,
                     tax_roll_match_2023, tax_roll_match_2027, tax_account, tax_account_2023, tax_account_2027,
                     map_lot_raw_2023, map_lot_raw_2027, taxyear, owner, mailing_addr, owner_city, owner_state,
                     owner_zip, situs_addr, land_value, building_value, exempt_value, total_value, tax_amount,
                     exemptions, deed_ref, book, page, sale_date, owner_2023, land_value_2023,
                     building_value_2023, exempt_value_2023, total_value_2023, tax_amount_2023,
                     secondary_accounts_2023, secondary_accounts_2027, source_sheet, source_url,
                     tax_roll_2023_url, tax_roll_2027_url, note, geom)
                values %s
                """,
                rows,
                template=(
                    "(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s, "
                    "%s::jsonb, %s::jsonb, %s, %s, "
                    "%s, %s, %s, "
                    "st_multi(st_collectionextract(st_makevalid(st_setsrid(st_geomfromgeojson(%s), 4326)), 3)))"
                ),
                page_size=200,
            )
            cur.execute(f"analyze {C.DB_TABLE}")
            cur.execute(f"""
                select count(*),
                       count(lot) as with_lot,
                       count(tax_account_2023) as linked_2023,
                       count(tax_account_2027) as linked_2027,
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
        f"linked_2023={summary[2]}, linked_2027={summary[3]}, "
        f"sum_calcacres={summary[4]}, invalid={summary[5]}, empty={summary[6]}"
    )


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else C.PARCELS_GEOJSONL
    load(path)
