"""Load validated Passadumkeag, ME parcels + 2025 commitment-book links into acquire.passadumkeag_me."""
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
    map_lot_raw text,
    owner text,
    mailing_addr text,
    situs_addr text,
    land_class text,
    land_value numeric(14, 2),
    building_value numeric(14, 2),
    exempt_value numeric(14, 2),
    total_value numeric(14, 2),
    taxable_value numeric(14, 2),
    tax_amount numeric(12, 2),
    exemptions text[],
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

create index passadumkeag_me_geom_gist on {C.DB_TABLE} using gist (geom);
create index passadumkeag_me_parcelid_idx on {C.DB_TABLE} (parcelid);
create index passadumkeag_me_map_idx on {C.DB_TABLE} (map);
create index passadumkeag_me_tax_account_idx on {C.DB_TABLE} (tax_account);
create index passadumkeag_me_owner_idx on {C.DB_TABLE} (owner);
create index passadumkeag_me_map_lot_raw_idx on {C.DB_TABLE} (map_lot_raw);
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
            p.get("map_lot_raw"),
            p.get("owner"),
            p.get("mailing_addr"),
            p.get("situs_addr"),
            p.get("land_class"),
            p.get("land_value"),
            p.get("building_value"),
            p.get("exempt_value"),
            p.get("total_value"),
            p.get("taxable_value"),
            p.get("tax_amount"),
            ex if ex else None,
            json.dumps(sec) if sec else None,
            ss if ss else None,
            p.get("label_raw"),
            bool(p.get("label_verified", False)),
            p.get("note"),
            int(p["source_page"]),
            p.get("source_url", C.MAPS_PAGE_URL),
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
                    (id, parcelid, map, lot, taxacres, calcacres, area_ratio,
                     tax_roll_match, tax_account, map_lot_raw,
                     owner, mailing_addr, situs_addr, land_class,
                     land_value, building_value, exempt_value, total_value,
                     taxable_value, tax_amount, exemptions,
                     secondary_accounts, source_sheets, label_raw, label_verified,
                     note, source_page, source_url, tax_roll_url, geom)
                values %s
                """,
                rows,
                template=(
                    "(%s, %s, %s, %s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s::jsonb, %s, %s, %s, "
                    "%s, %s, %s, %s, "
                    "st_multi(st_collectionextract(st_makevalid(st_setsrid(st_geomfromgeojson(%s), 4326)), 3)))"
                ),
                page_size=200,
            )
            cur.execute(f"analyze {C.DB_TABLE}")
            cur.execute(f"""
                select count(*),
                       count(lot) as with_lot,
                       count(taxacres) as with_taxacres,
                       count(tax_account) as linked_tax_roll,
                       count(distinct tax_account) as distinct_accounts,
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
        f"{summary[2]} with taxacres, {summary[3]} linked to tax roll "
        f"({summary[4]} distinct primary accounts), sum_calcacres={summary[5]}, "
        f"invalid={summary[6]}, empty={summary[7]}"
    )


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else C.PARCELS_GEOJSONL
    load(path)
