"""Load output/newfield/parcels.geojsonl into acquire.newfield_me (PostGIS EPSG:4326).

Follows acquire.etna_me repo conventions:
  - id integer PRIMARY KEY (not serial)
  - geom geometry(MultiPolygon, 4326), all valid & non-empty
  - Indexes on geom (GiST), parcelid, tax_account, owner, map
"""
from __future__ import annotations
import json
import os
import psycopg2
from psycopg2.extras import execute_values
import config as C
import geo_utils as G

DB_TABLE = "acquire.newfield_me"
PARCELS_GEOJSONL = os.path.join(C.OUTPUT_DIR, "parcels.geojsonl")


def main():
    feats = G.read_geojsonl(PARCELS_GEOJSONL)
    if not feats:
        raise RuntimeError(f"No features in {PARCELS_GEOJSONL}")

    conn = psycopg2.connect(
        host=os.environ.get("PGHOST", "graybase"),
        dbname=os.environ.get("PGDATABASE", "landstats"),
        user=os.environ.get("PGUSER", "claude"),
        password=os.environ.get("PGPASSWORD"),
    )
    conn.autocommit = False
    cur = conn.cursor()

    cur.execute(f"DROP TABLE IF EXISTS {DB_TABLE} CASCADE")
    cur.execute(f"""
        CREATE TABLE {DB_TABLE} (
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
            geom geometry(MultiPolygon, 4326) NOT NULL
        )
    """)

    rows = []
    for idx, ft in enumerate(feats, 1):
        p = ft["properties"]
        rows.append((
            idx,
            p.get("parcelid"),
            p.get("map"),
            p.get("lot"),
            p.get("lot_raw"),
            p.get("is_partial"),
            p.get("calcacres"),
            p.get("map_acres"),
            p.get("taxacres"),
            p.get("area_ratio"),
            p.get("tax_roll_match"),
            p.get("tax_account"),
            p.get("map_lot_raw"),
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
            json.dumps(p["exemptions"]) if p.get("exemptions") is not None else None,
            p.get("deed_ref"),
            p.get("book"),
            p.get("page"),
            p.get("sale_date"),
            json.dumps(p["secondary_accounts"]) if p.get("secondary_accounts") is not None else None,
            p.get("source_sheet"),
            p.get("source_url"),
            p.get("tax_roll_url"),
            p.get("note"),
            json.dumps(ft["geometry"]),
        ))

    sql = f"""
        INSERT INTO {DB_TABLE} (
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

    cur.execute(f"CREATE INDEX newfield_me_geom_idx ON {DB_TABLE} USING gist (geom)")
    cur.execute(f"CREATE INDEX newfield_me_parcelid_idx ON {DB_TABLE} (parcelid)")
    cur.execute(f"CREATE INDEX newfield_me_tax_account_idx ON {DB_TABLE} (tax_account)")
    cur.execute(f"CREATE INDEX newfield_me_map_idx ON {DB_TABLE} (map)")
    cur.execute(f"CREATE INDEX newfield_me_owner_idx ON {DB_TABLE} (owner)")

    cur.execute(f"""
        SELECT count(*),
               count(DISTINCT id),
               count(*) FILTER (WHERE parcelid IS NOT NULL),
               count(DISTINCT parcelid) FILTER (WHERE parcelid IS NOT NULL),
               count(*) FILTER (WHERE tax_account IS NOT NULL),
               count(DISTINCT tax_account) FILTER (WHERE tax_account IS NOT NULL),
               coalesce(sum(total_value), 0),
               round(sum(calcacres)::numeric, 1),
               count(*) FILTER (WHERE NOT ST_IsValid(geom)),
               count(*) FILTER (WHERE ST_IsEmpty(geom))
        FROM {DB_TABLE}
    """)
    row = cur.fetchone()
    conn.commit()
    print(
        f"Loaded {DB_TABLE}: rows={row[0]}, dist_id={row[1]}, "
        f"with_parcelid={row[2]} (distinct={row[3]}), "
        f"linked_accts={row[4]} (distinct={row[5]}), "
        f"sum_total_value=${row[6]:,}, sum_calcacres={row[7]}, "
        f"invalid={row[8]}, empty={row[9]}"
    )


if __name__ == "__main__":
    main()
