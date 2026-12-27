"""Load output/windsor/parcels.geojsonl into acquire.windsor_me (PostGIS EPSG:4326).

Follows acquire.etna_me schema conventions with id integer PRIMARY KEY (not serial),
valid MultiPolygon geometries in EPSG:4326, and indexes on geom/parcelid/map/owner/tax_account.
"""
from __future__ import annotations
import json
import os
import sys
import psycopg2
from psycopg2.extras import execute_values

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import geo_utils as G


def main():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    if not feats:
        raise RuntimeError(f"No features in {C.PARCELS_GEOJSONL}")

    conn = psycopg2.connect(
        host=os.environ.get("PGHOST", "graybase"),
        dbname=os.environ.get("PGDATABASE", "landstats"),
        user=os.environ.get("PGUSER", "claude"),
        password=os.environ.get("PGPASSWORD"),
    )
    conn.autocommit = False
    cur = conn.cursor()

    cur.execute(f"DROP TABLE IF EXISTS {C.DB_TABLE} CASCADE")
    cur.execute(f"""
        CREATE TABLE {C.DB_TABLE} (
            id integer PRIMARY KEY,
            parcelid text,
            map text,
            lot text,
            lot_raw text,
            is_partial boolean,
            calcacres double precision,
            map_acres double precision,
            taxacres double precision,
            area_ratio double precision,
            tax_roll_match text,
            tax_account integer,
            map_lot_raw text,
            taxyear integer,
            owner text,
            mailing_addr text,
            owner_city text,
            owner_state text,
            owner_zip text,
            situs_addr text,
            land_value bigint,
            building_value bigint,
            exempt_value bigint,
            total_value bigint,
            tax_amount double precision,
            exemptions jsonb,
            deed_ref text,
            book text,
            page text,
            sale_date text,
            secondary_accounts jsonb,
            source_sheet text,
            source_url text,
            tax_roll_url text,
            note text,
            loaded_at timestamptz DEFAULT now(),
            geom geometry(MultiPolygon, 4326)
        )
    """)

    rows = []
    for idx, ft in enumerate(feats, 1):
        p = ft["properties"]
        rows.append((
            idx,
            p.get("parcelid"), p.get("map"), p.get("lot"), p.get("lot_raw"), p.get("is_partial"),
            p.get("calcacres"), p.get("map_acres"), p.get("taxacres"), p.get("area_ratio"),
            p.get("tax_roll_match"), p.get("tax_account"), p.get("map_lot_raw"), p.get("taxyear"),
            p.get("owner"), p.get("mailing_addr"), p.get("owner_city"), p.get("owner_state"), p.get("owner_zip"),
            p.get("situs_addr"), p.get("land_value"), p.get("building_value"), p.get("exempt_value"),
            p.get("total_value"), p.get("tax_amount"),
            json.dumps(p["exemptions"]) if p.get("exemptions") is not None else None,
            p.get("deed_ref"), p.get("book"), p.get("page"), p.get("sale_date"),
            json.dumps(p["secondary_accounts"]) if p.get("secondary_accounts") is not None else None,
            p.get("source_sheet"), p.get("source_url"), p.get("tax_roll_url"), p.get("note"),
            json.dumps(ft["geometry"]),
        ))

    sql = f"""
        INSERT INTO {C.DB_TABLE} (
            id, parcelid, map, lot, lot_raw, is_partial,
            calcacres, map_acres, taxacres, area_ratio,
            tax_roll_match, tax_account, map_lot_raw, taxyear,
            owner, mailing_addr, owner_city, owner_state, owner_zip,
            situs_addr, land_value, building_value, exempt_value,
            total_value, tax_amount, exemptions,
            deed_ref, book, page, sale_date, secondary_accounts,
            source_sheet, source_url, tax_roll_url, note, geom
        ) VALUES %s
    """
    tmpl = "(" + ",".join(["%s"] * 35) + ", ST_Multi(ST_MakeValid(ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326))))"
    execute_values(cur, sql, rows, template=tmpl, page_size=200)
    cur.execute(f"CREATE INDEX ON {C.DB_TABLE} USING gist (geom)")
    cur.execute(f"CREATE INDEX ON {C.DB_TABLE} (parcelid)")
    cur.execute(f"CREATE INDEX ON {C.DB_TABLE} (map)")
    cur.execute(f"CREATE INDEX ON {C.DB_TABLE} (tax_account)")
    cur.execute(f"CREATE INDEX ON {C.DB_TABLE} (owner)")

    cur.execute(f"""
        SELECT count(*),
               count(DISTINCT id),
               count(*) FILTER (WHERE parcelid IS NOT NULL),
               count(*) FILTER (WHERE tax_account IS NOT NULL),
               count(*) FILTER (WHERE owner IS NOT NULL AND owner <> ''),
               round(sum(calcacres)::numeric, 1),
               coalesce(sum(total_value), 0),
               count(*) FILTER (WHERE NOT ST_IsValid(geom)),
               count(*) FILTER (WHERE ST_IsEmpty(geom)),
               min(taxyear), max(taxyear)
        FROM {C.DB_TABLE}
    """)
    n, nid, npid, nlink, nown, sumac, sumval, ninv, nemp, y0, y1 = cur.fetchone()
    conn.commit()
    print(f"Loaded {C.DB_TABLE}: rows={n} (unique_id={nid}) parcelid={npid} linked={nlink} owner={nown} "
          f"sum_calcacres={sumac} linked_val=${sumval:,} invalid={ninv} empty={nemp} taxyear={y0}-{y1}")


if __name__ == "__main__":
    main()
