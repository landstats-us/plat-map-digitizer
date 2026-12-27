"""Load validated Livermore, ME 2026 tax-map parcels + JEO CAMA accounts into acquire.livermore_me."""
from __future__ import annotations
import json
import os
import sys
import psycopg2
from psycopg2.extras import execute_values
import config as C
import geo_utils as G


DDL = f"""
create schema if not exists acquire;

drop table if exists {C.DB_TABLE};
create table {C.DB_TABLE} (
    id integer primary key,
    parcelid text not null,
    map text not null,
    lot text,
    lot_raw text,
    sheet_kind text,
    calcacres double precision,
    map_acres double precision,
    taxacres double precision,
    area_ratio double precision,
    tax_roll_match text not null,
    tax_account integer,
    map_lot_raw text,
    taxyear integer,
    owner text,
    mailing_addr text,
    situs_addr text,
    land_value integer,
    building_value integer,
    exempt_value integer,
    total_value integer,
    net_taxable_value integer,
    tax_amount numeric(12, 2),
    exemptions text[],
    deed_ref text,
    book text,
    page text,
    owner_since text,
    purchase_price integer,
    tree_growth boolean not null default false,
    secondary_accounts jsonb,
    label_raw text,
    label_verified boolean not null default false,
    source_sheet text not null,
    source_url text not null,
    tax_roll_url text,
    edge_touch boolean not null default false,
    loaded_at timestamp with time zone not null default now(),
    geom geometry(MultiPolygon, 4326) not null
);

create index livermore_me_geom_gist on {C.DB_TABLE} using gist (geom);
create index livermore_me_parcelid_idx on {C.DB_TABLE} (parcelid);
create index livermore_me_map_idx on {C.DB_TABLE} (map);
create index livermore_me_map_lot_raw_idx on {C.DB_TABLE} (map_lot_raw);
create index livermore_me_tax_account_idx on {C.DB_TABLE} (tax_account);
create index livermore_me_owner_idx on {C.DB_TABLE} (owner);
"""


def load(geojsonl_path: str = C.PARCELS_GEOJSONL):
    feats = G.read_geojsonl(geojsonl_path)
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
        sheet = str(p.get("sheet") or p.get("source_sheet") or p.get("map") or "")
        parcelid = str(p.get("parcelid") or f"{sheet}_UNLABELED_{idx}")
        rows.append((
            idx,
            parcelid,
            str(p.get("map") or sheet),
            p.get("lot"),
            p.get("lot_raw") or p.get("lot_id"),
            p.get("kind") or p.get("sheet_kind"),
            p.get("calcacres") if p.get("calcacres") is not None else p.get("area_acres_geom"),
            p.get("map_acres") if p.get("map_acres") is not None else p.get("area_acres_scale"),
            p.get("taxacres"),
            p.get("area_ratio"),
            p.get("tax_roll_match", "unmatched"),
            p.get("tax_account"),
            p.get("map_lot_raw"),
            p.get("taxyear") or C.TAX_YEAR,
            p.get("owner"),
            p.get("mailing_addr"),
            p.get("situs_addr"),
            p.get("land_value"),
            p.get("building_value"),
            p.get("exempt_value"),
            p.get("total_value"),
            p.get("net_taxable_value"),
            p.get("tax_amount"),
            ex if ex else None,
            p.get("deed_ref"),
            p.get("book"),
            p.get("page"),
            p.get("owner_since"),
            p.get("purchase_price"),
            bool(p.get("tree_growth", False)),
            json.dumps(sec) if sec else None,
            p.get("label_raw"),
            bool(p.get("label_verified", False)),
            sheet,
            p.get("source_url") or C.SOURCE_URL,
            p.get("tax_roll_url") or C.SOURCE_URL,
            bool(p.get("edge_touch", False)),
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
                    (id, parcelid, map, lot, lot_raw, sheet_kind,
                     calcacres, map_acres, taxacres, area_ratio,
                     tax_roll_match, tax_account, map_lot_raw, taxyear,
                     owner, mailing_addr, situs_addr,
                     land_value, building_value, exempt_value, total_value,
                     net_taxable_value, tax_amount, exemptions,
                     deed_ref, book, page, owner_since, purchase_price,
                     tree_growth, secondary_accounts, label_raw, label_verified,
                     source_sheet, source_url, tax_roll_url, edge_touch, geom)
                values %s
                """,
                rows,
                template=(
                    "(%s, %s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s, "
                    "%s, %s, %s, %s, "
                    "%s, %s, %s, "
                    "%s, %s, %s, %s, "
                    "%s, %s, %s, "
                    "%s, %s, %s, %s, %s, "
                    "%s, %s::jsonb, %s, %s, "
                    "%s, %s, %s, %s, "
                    "st_multi(st_collectionextract(st_makevalid(st_setsrid(st_geomfromgeojson(%s), 4326)), 3)))"
                ),
                page_size=200,
            )
            cur.execute(f"analyze {C.DB_TABLE}")
            cur.execute(f"""
                select count(*),
                       count(distinct id),
                       count(distinct parcelid),
                       count(tax_account),
                       count(distinct tax_account),
                       count(owner),
                       sum(coalesce(total_value, 0)),
                       count(*) filter (where not st_isvalid(geom)),
                       count(*) filter (where st_isempty(geom)),
                       round(sum(calcacres)::numeric, 1),
                       min(taxyear), max(taxyear)
                from {C.DB_TABLE}
            """)
            s = cur.fetchone()
        conn.commit()
    finally:
        conn.close()
    print(
        f"Loaded {C.DB_TABLE}: rows={s[0]}, unique_id={s[1]}, unique_parcelid={s[2]}, "
        f"linked_acct={s[3]} ({s[4]} distinct), with_owner={s[5]}, sum_total_val=${s[6]:,}, "
        f"invalid={s[7]}, empty={s[8]}, sum_calcacres={s[9]}, taxyear={s[10]}..{s[11]}"
    )


if __name__ == "__main__":
    load(sys.argv[1] if len(sys.argv) > 1 else C.PARCELS_GEOJSONL)
