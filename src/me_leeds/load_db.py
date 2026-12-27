"""Load joined Leeds, ME parcels (output/leeds/parcels_joined.geojsonl) into
acquire.leeds_me on PGHOST=graybase PGDATABASE=landstats PGUSER=claude.

Follows acquire.etna_me column conventions:
  - id integer PRIMARY KEY (NOT serial)
  - geom geometry(MultiPolygon,4326), guaranteed ST_IsValid + ST_Multi
  - GiST index on geom, btree index on parcelid
"""
from __future__ import annotations
import json, os
import psycopg2
from psycopg2.extras import execute_values
from shapely.geometry import shape
import config as C

DDL = f"""
DROP TABLE IF EXISTS {C.DB_TABLE};
CREATE TABLE {C.DB_TABLE} (
    id                 integer PRIMARY KEY,
    parcelid           text,
    map                text,
    lot                text,
    lot_raw            text,
    is_partial         boolean,
    calcacres          double precision,
    map_acres          double precision,
    taxacres           double precision,
    area_ratio         double precision,
    tax_roll_match     text,
    tax_account        integer,
    map_lot_raw        text,
    taxyear            integer,
    owner              text,
    mailing_addr       text,
    owner_city         text,
    owner_state        text,
    owner_zip          text,
    situs_addr         text,
    land_value         bigint,
    building_value     bigint,
    exempt_value       bigint,
    total_value        bigint,
    tax_amount         double precision,
    exemptions         jsonb,
    deed_ref           text,
    book               text,
    page               text,
    sale_date          text,
    secondary_accounts jsonb,
    source_sheet       text,
    source_url         text,
    tax_roll_url       text,
    note               text,
    loaded_at          timestamp with time zone DEFAULT now(),
    geom               geometry(MultiPolygon,4326) NOT NULL
);
CREATE INDEX leeds_me_geom_idx ON {C.DB_TABLE} USING gist (geom);
CREATE INDEX leeds_me_parcelid_idx ON {C.DB_TABLE} (parcelid);
"""


def main():
    path = os.path.join(C.OUTPUT_DIR, "parcels_joined.geojsonl")
    feats = [json.loads(ln) for ln in open(path) if ln.strip()]
    conn = psycopg2.connect(
        host=os.environ.get("PGHOST", "graybase"),
        dbname=os.environ.get("PGDATABASE", "landstats"),
        user=os.environ.get("PGUSER", "claude"),
    )
    conn.autocommit = False
    cur = conn.cursor()
    cur.execute(DDL)

    rows = []
    for f in feats:
        p = f["properties"]
        g = shape(f["geometry"])
        if not g.is_valid:
            g = g.buffer(0)
        wkb_hex = g.wkb_hex
        rows.append((
            int(p["id"]),
            p.get("parcelid"),
            p.get("map"),
            p.get("lot"),
            p.get("lot_raw"),
            bool(p.get("is_partial", False)),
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
            wkb_hex,
        ))

    sql = f"""
    INSERT INTO {C.DB_TABLE} (
        id, parcelid, map, lot, lot_raw, is_partial, calcacres, map_acres, taxacres,
        area_ratio, tax_roll_match, tax_account, map_lot_raw, taxyear, owner,
        mailing_addr, owner_city, owner_state, owner_zip, situs_addr, land_value,
        building_value, exempt_value, total_value, tax_amount, exemptions, deed_ref,
        book, page, sale_date, secondary_accounts, source_sheet, source_url,
        tax_roll_url, note, geom
    ) VALUES %s
    """
    tpl = "(" + ",".join(["%s"] * 35) + ", ST_Multi(ST_MakeValid(ST_SetSRID(ST_GeomFromWKB(decode(%s, 'hex')), 4326))))"
    execute_values(cur, sql, rows, template=tpl, page_size=250)

    # Final safety normalization on geom type to MultiPolygon
    cur.execute(f"""
        UPDATE {C.DB_TABLE}
        SET geom = ST_Multi(ST_CollectionExtract(ST_MakeValid(geom), 3))
        WHERE NOT ST_IsValid(geom) OR GeometryType(geom) <> 'MULTIPOLYGON';
    """)
    conn.commit()

    cur.execute(f"""
        SELECT
            count(*) AS n_rows,
            count(DISTINCT id) AS n_unique_id,
            count(*) FILTER (WHERE NOT ST_IsValid(geom)) AS n_invalid,
            count(*) FILTER (WHERE ST_SRID(geom) <> 4326) AS n_bad_srid,
            count(*) FILTER (WHERE owner IS NOT NULL AND owner <> '') AS n_owner,
            count(*) FILTER (WHERE total_value IS NOT NULL) AS n_val,
            coalesce(sum(total_value), 0) AS sum_val,
            count(DISTINCT parcelid) FILTER (WHERE parcelid IS NOT NULL) AS n_unique_pid,
            min(taxyear) AS min_ty,
            max(taxyear) AS max_ty,
            round(sum(calcacres)::numeric, 1) AS sum_calcacres
        FROM {C.DB_TABLE};
    """)
    res = cur.fetchone()
    print(f"Loaded {C.DB_TABLE}: n_rows={res[0]} unique_id={res[1]} invalid={res[2]} bad_srid={res[3]} "
          f"n_owner={res[4]} n_val={res[5]} sum_val=${res[6]:,} unique_pid={res[7]} "
          f"taxyear={res[8]}-{res[9]} sum_calcacres={res[10]}")
    # Check duplicate parcelids
    cur.execute(f"""
        SELECT parcelid, count(*) FROM {C.DB_TABLE}
        WHERE parcelid IS NOT NULL
        GROUP BY 1 HAVING count(*) > 1 ORDER BY 2 DESC LIMIT 15;
    """)
    dups = cur.fetchall()
    print(f"Duplicate parcelids (>1 row): {len(dups)} sample={dups[:10]}")
    # Check overlaps > 1 m2 inside DB using geography
    cur.execute(f"""
        SELECT count(*), round(coalesce(sum(ST_Area(ST_Intersection(a.geom, b.geom)::geography)), 0)::numeric, 2)
        FROM {C.DB_TABLE} a
        JOIN {C.DB_TABLE} b ON a.id < b.id AND a.geom && b.geom
        WHERE ST_Intersects(a.geom, b.geom)
          AND ST_Area(ST_Intersection(a.geom, b.geom)::geography) > 1.0;
    """)
    ov = cur.fetchone()
    print(f"DB overlaps > 1 m2: pairs={ov[0]} area_m2={ov[1]}")
    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
