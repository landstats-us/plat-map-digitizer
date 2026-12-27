"""Load output/otisfield/parcels.geojsonl into acquire.otisfield_me (PostGIS EPSG:4326).

Follows acquire.etna_me / acquire.belmont_me conventions:
  - id integer PRIMARY KEY (not serial)
  - valid MultiPolygon EPSG:4326 geometries
  - full FY2027 (2026 assessment year, committed 08/05/2026) RE commitment attributes
"""
from __future__ import annotations
import json
import os
import sys
import psycopg2
from psycopg2.extras import execute_values
import config as C
import geo_utils as G

DB_TABLE = "acquire.otisfield_me"
PARCELS_GEOJSONL = os.path.join(C.OUTPUT_DIR, "parcels.geojsonl")
MAPS_SOURCE_URL = "https://jeodonnell.com/cama/otisfield/"
ROLL_SOURCE_URL = "https://otisfieldparcelreview.org/docs/2027_RE_Commitment.pdf"


def load(geojsonl_path: str = PARCELS_GEOJSONL):
    feats = G.read_geojsonl(geojsonl_path)
    if not feats:
        raise RuntimeError(f"No features in {geojsonl_path}")

    conn = psycopg2.connect(
        host=os.environ.get("PGHOST", "graybase"),
        dbname=os.environ.get("PGDATABASE", "landstats"),
        user=os.environ.get("PGUSER", "claude"),
        password=os.environ.get("PGPASSWORD"),
    )
    conn.autocommit = False
    try:
        with conn.cursor() as cur:
            cur.execute("CREATE SCHEMA IF NOT EXISTS acquire")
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
                    source_kind text,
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
                g = ft["geometry"]
                if not g:
                    continue
                rows.append((
                    idx,
                    p.get("parcelid"),
                    p.get("map") or p.get("sheet"),
                    p.get("lot") or p.get("lot_id"),
                    p.get("lot_raw"),
                    bool(p.get("is_partial", False)),
                    p.get("calcacres") if p.get("calcacres") is not None else p.get("area_acres_geom"),
                    p.get("map_acres") if p.get("map_acres") is not None else p.get("acreage_label"),
                    p.get("taxacres"),
                    p.get("area_ratio"),
                    p.get("tax_roll_match", "unmatched"),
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
                    p.get("source_sheet") or p.get("sheet"),
                    p.get("source_kind") or p.get("kind"),
                    p.get("source_url") or MAPS_SOURCE_URL,
                    p.get("tax_roll_url") or ROLL_SOURCE_URL,
                    p.get("note"),
                    json.dumps(g),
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
                    source_sheet, source_kind, source_url, tax_roll_url, note, geom
                ) VALUES %s
            """
            tmpl = (
                "(" + ",".join(["%s"] * 36) + ", "
                "ST_Multi(ST_CollectionExtract(ST_MakeValid(ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326)), 3)))"
            )
            execute_values(cur, sql, rows, template=tmpl, page_size=200)
            cur.execute(f"CREATE INDEX otisfield_me_geom_gist ON {DB_TABLE} USING gist (geom)")
            cur.execute(f"CREATE INDEX otisfield_me_parcelid_idx ON {DB_TABLE} (parcelid)")
            cur.execute(f"CREATE INDEX otisfield_me_map_idx ON {DB_TABLE} (map)")
            cur.execute(f"CREATE INDEX otisfield_me_tax_account_idx ON {DB_TABLE} (tax_account)")
            cur.execute(f"CREATE INDEX otisfield_me_owner_idx ON {DB_TABLE} (owner)")
            cur.execute(f"ANALYZE {DB_TABLE}")

            cur.execute(f"""
                SELECT count(*),
                       count(DISTINCT id),
                       count(*) FILTER (WHERE parcelid IS NOT NULL),
                       count(*) FILTER (WHERE tax_account IS NOT NULL),
                       count(*) FILTER (WHERE owner IS NOT NULL),
                       count(*) FILTER (WHERE total_value IS NOT NULL),
                       round(sum(calcacres)::numeric, 1),
                       coalesce(sum(total_value), 0),
                       count(*) FILTER (WHERE NOT ST_IsValid(geom)),
                       count(*) FILTER (WHERE ST_IsEmpty(geom)),
                       min(taxyear), max(taxyear)
                FROM {DB_TABLE}
            """)
            stats = cur.fetchone()
        conn.commit()
    finally:
        conn.close()

    print(
        f"Loaded {DB_TABLE}: rows={stats[0]}, distinct_id={stats[1]}, "
        f"with_parcelid={stats[2]}, linked_acct={stats[3]}, with_owner={stats[4]}, "
        f"with_val={stats[5]}, sum_calcacres={stats[6]}, primary_val=${stats[7]:,}, "
        f"invalid={stats[8]}, empty={stats[9]}, taxyear={stats[10]}..{stats[11]}"
    )


if __name__ == "__main__":
    load(sys.argv[1] if len(sys.argv) > 1 else PARCELS_GEOJSONL)
