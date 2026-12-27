"""Load output/cornish/parcels.geojsonl into acquire.cornish_me on graybase/landstats.

Follows repo conventions (acquire.etna_me):
  - id integer PRIMARY KEY (NOT serial)
  - geom geometry(MultiPolygon,4326) NOT NULL with GiST index
  - B-tree indexes on parcelid, map, tax_account, owner
  - Atomic DROP + CREATE + INSERT inside a single transaction, then ANALYZE and verify.
"""
from __future__ import annotations
import json, os
import psycopg2
from psycopg2.extras import execute_values
from shapely.geometry import shape, MultiPolygon
import config as C
import geo_utils as G

TABLE = "acquire.cornish_me"
GEOJSONL = os.path.join(C.OUTPUT_DIR, "parcels.geojsonl")


def main():
    feats = G.read_geojsonl(GEOJSONL)
    conn = psycopg2.connect(
        host=os.environ.get("PGHOST", "graybase"),
        dbname=os.environ.get("PGDATABASE", "landstats"),
        user=os.environ.get("PGUSER", "claude"),
    )
    conn.autocommit = False
    cur = conn.cursor()

    cur.execute(f"DROP TABLE IF EXISTS {TABLE};")
    cur.execute(f"""
        CREATE TABLE {TABLE} (
            id                 integer PRIMARY KEY,
            parcelid           text,
            map                text,
            lot                text,
            lot_raw            text,
            calcacres          double precision,
            map_acres          double precision,
            taxacres           double precision,
            area_ratio         double precision,
            tax_roll_match     text NOT NULL,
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
            source_sheet       text NOT NULL,
            source_url         text NOT NULL,
            tax_roll_url       text,
            note               text,
            loaded_at          timestamp with time zone DEFAULT now(),
            geom               geometry(MultiPolygon,4326) NOT NULL
        );
    """)

    rows = []
    for ft in feats:
        p = ft["properties"]
        g = shape(ft["geometry"])
        if g.geom_type == "Polygon":
            g = MultiPolygon([g])
        rows.append((
            int(p["id"]),
            p.get("parcelid"),
            p.get("map"),
            p.get("lot"),
            p.get("lot_raw"),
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
            json.dumps(p.get("exemptions") or []),
            p.get("deed_ref"),
            p.get("book"),
            p.get("page"),
            p.get("sale_date"),
            json.dumps(p["secondary_accounts"]) if p.get("secondary_accounts") is not None else None,
            p["source_sheet"],
            p["source_url"],
            p.get("tax_roll_url"),
            p.get("note"),
            g.wkt,
        ))

    execute_values(
        cur,
        f"""
        INSERT INTO {TABLE} (
            id, parcelid, map, lot, lot_raw, calcacres, map_acres, taxacres, area_ratio,
            tax_roll_match, tax_account, map_lot_raw, taxyear, owner, mailing_addr,
            owner_city, owner_state, owner_zip, situs_addr, land_value, building_value,
            exempt_value, total_value, tax_amount, exemptions, deed_ref, book, page,
            sale_date, secondary_accounts, source_sheet, source_url, tax_roll_url, note, geom
        ) VALUES %s
        """,
        rows,
        template="(" + ",".join(["%s"] * 34) + ",ST_Multi(ST_CollectionExtract(ST_MakeValid(ST_GeomFromText(%s,4326)),3)))",
        page_size=200,
    )

    cur.execute(f"CREATE INDEX cornish_me_geom_idx ON {TABLE} USING gist (geom);")
    cur.execute(f"CREATE INDEX cornish_me_parcelid_idx ON {TABLE} (parcelid);")
    cur.execute(f"CREATE INDEX cornish_me_map_idx ON {TABLE} (map);")
    cur.execute(f"CREATE INDEX cornish_me_tax_account_idx ON {TABLE} (tax_account);")
    cur.execute(f"CREATE INDEX cornish_me_owner_idx ON {TABLE} (owner);")
    conn.commit()
    cur.execute(f"ANALYZE {TABLE};")
    conn.commit()

    # Verify
    cur.execute(f"""
        SELECT
            count(*) AS rows,
            count(DISTINCT id) AS distinct_ids,
            count(*) FILTER (WHERE NOT ST_IsValid(geom)) AS invalid_geom,
            count(*) FILTER (WHERE ST_SRID(geom) <> 4326) AS bad_srid,
            min(taxyear) AS min_ty,
            max(taxyear) AS max_ty,
            count(tax_account) AS linked_accts,
            count(owner) FILTER (WHERE owner IS NOT NULL AND tax_account IS NOT NULL) AS linked_owners,
            coalesce(sum(total_value) FILTER (WHERE tax_account IS NOT NULL), 0) AS linked_value,
            round(sum(calcacres)::numeric, 1) AS total_calcacres
        FROM {TABLE};
    """)
    print("DB verify:", cur.fetchone())
    cur.execute(f"SELECT tax_roll_match, count(*) FROM {TABLE} GROUP BY 1 ORDER BY 2 DESC;")
    print("By match:", cur.fetchall())
    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
