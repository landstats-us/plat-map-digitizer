"""Load output/parsonsfield/parcels.geojsonl into acquire.parsonsfield_me.

Follows repo conventions (matching acquire.etna_me):
  - id integer primary key (NOT serial)
  - geom geometry(MultiPolygon, 4326) (valid, 0 invalid)
  - taxyear integer
  - btree + gist indexes on parcelid, map, owner, tax_account, geom

Connection via env vars: PGHOST=graybase PGDATABASE=landstats PGUSER=claude.
"""
from __future__ import annotations

import json
import os

import psycopg2
from psycopg2.extras import execute_values

import config as C

TABLE = "acquire.parsonsfield_me"
GEOJSONL = os.path.join(C.OUTPUT_DIR, "parcels.geojsonl")


DDL = f"""
DROP TABLE IF EXISTS {TABLE};
CREATE TABLE {TABLE} (
    id integer PRIMARY KEY,
    parcelid text NOT NULL,
    map text NOT NULL,
    lot text,
    lot_raw text,
    is_partial boolean NOT NULL DEFAULT false,
    calcacres double precision,
    map_acres double precision,
    taxacres double precision,
    area_ratio double precision,
    tax_roll_match text NOT NULL,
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
    loaded_at timestamp with time zone DEFAULT now(),
    geom geometry(MultiPolygon, 4326) NOT NULL
);
CREATE INDEX parsonsfield_me_geom_idx ON {TABLE} USING gist (geom);
CREATE INDEX parsonsfield_me_parcelid_idx ON {TABLE} (parcelid);
CREATE INDEX parsonsfield_me_map_idx ON {TABLE} (map);
CREATE INDEX parsonsfield_me_owner_idx ON {TABLE} (owner);
CREATE INDEX parsonsfield_me_tax_account_idx ON {TABLE} (tax_account);
"""


def main():
    feats = []
    with open(GEOJSONL) as f:
        for line in f:
            line = line.strip()
            if line:
                feats.append(json.loads(line))
    print(f"Loaded {len(feats)} features from {GEOJSONL}")

    conn = psycopg2.connect(
        host=os.environ.get("PGHOST", "graybase"),
        dbname=os.environ.get("PGDATABASE", "landstats"),
        user=os.environ.get("PGUSER", "claude"),
    )
    conn.autocommit = False
    cur = conn.cursor()
    cur.execute(DDL)

    rows = []
    for ft in feats:
        p = ft["properties"]
        gjson = json.dumps(ft["geometry"])
        ex = json.dumps(p["exemptions"]) if p.get("exemptions") is not None else None
        sec = json.dumps(p["secondary_accounts"]) if p.get("secondary_accounts") is not None else None
        rows.append((
            int(p["id"]),
            p["parcelid"],
            p["map"],
            p.get("lot"),
            p.get("lot_raw"),
            bool(p.get("is_partial", False)),
            p.get("calcacres"),
            p.get("map_acres"),
            p.get("taxacres"),
            p.get("area_ratio"),
            p["tax_roll_match"],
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
            ex,
            p.get("deed_ref"),
            p.get("book"),
            p.get("page"),
            p.get("sale_date"),
            sec,
            p.get("source_sheet"),
            p.get("source_url"),
            p.get("tax_roll_url"),
            p.get("note"),
            gjson,
        ))

    insert_sql = f"""
        INSERT INTO {TABLE} (
            id, parcelid, map, lot, lot_raw, is_partial,
            calcacres, map_acres, taxacres, area_ratio,
            tax_roll_match, tax_account, map_lot_raw, taxyear,
            owner, mailing_addr, owner_city, owner_state, owner_zip, situs_addr,
            land_value, building_value, exempt_value, total_value, tax_amount,
            exemptions, deed_ref, book, page, sale_date, secondary_accounts,
            source_sheet, source_url, tax_roll_url, note, geom
        ) VALUES %s
    """
    template = (
        "(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,"
        "%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s,"
        "ST_Multi(ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326)))"
    )
    execute_values(cur, insert_sql, rows, template=template, page_size=250)
    conn.commit()

    # Verify
    cur.execute(f"""
        SELECT
            count(*),
            count(DISTINCT id),
            count(DISTINCT parcelid),
            sum(CASE WHEN NOT ST_IsValid(geom) THEN 1 ELSE 0 END),
            min(taxyear), max(taxyear),
            sum(CASE WHEN owner IS NOT NULL THEN 1 ELSE 0 END),
            coalesce(sum(total_value), 0),
            round(sum(calcacres)::numeric, 1),
            round((sum(ST_Area(geom::geography))/4046.8564224)::numeric, 1),
            max(pg_typeof(id)::text)
        FROM {TABLE};
    """)
    stats = cur.fetchone()
    print("DB VERIFY:", stats)
    cur.execute(f"""
        SELECT count(*)
        FROM {TABLE} a JOIN {TABLE} b
          ON a.id < b.id AND ST_Intersects(a.geom, b.geom)
         AND ST_Area(ST_Intersection(a.geom, b.geom)::geography) > 1.0;
    """)
    print("DB OVERLAPS > 1 m^2:", cur.fetchone()[0])
    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
