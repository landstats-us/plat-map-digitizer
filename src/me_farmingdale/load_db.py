"""Load output/farmingdale/parcels.geojsonl into acquire.farmingdale_me.

Schema matches acquire.etna_me conventions:
  * id integer PRIMARY KEY (NOT serial)
  * geom geometry(MultiPolygon, 4326) with GiST index
  * 0 invalid geometries, unique id, complete FY2026/2027 tax roll columns

Connection uses standard PGHOST/PGDATABASE/PGUSER env vars
(defaults: graybase / landstats / claude).
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile

import config as C

PARCELS_JSONL = os.path.join(C.OUTPUT_DIR, "parcels.geojsonl")
TABLE = "acquire.farmingdale_me"

PGHOST = os.environ.get("PGHOST", "graybase")
PGDATABASE = os.environ.get("PGDATABASE", "landstats")
PGUSER = os.environ.get("PGUSER", "claude")


def _sql_lit(v) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, (int, float)):
        return str(v)
    s = str(v).replace("'", "''")
    return f"'{s}'"


def _sql_jsonb(v) -> str:
    if v is None:
        return "NULL"
    s = json.dumps(v, ensure_ascii=False).replace("'", "''")
    return f"'{s}'::jsonb"


def main():
    feats = []
    with open(PARCELS_JSONL) as f:
        for line in f:
            line = line.strip()
            if line:
                feats.append(json.loads(line))
    assert feats, "No features in parcels.geojsonl"

    with tempfile.NamedTemporaryFile("w", suffix=".sql", prefix="farmingdale_load_", delete=False) as tf:
        sql_path = tf.name
        tf.write("BEGIN;\n")
        tf.write(f"DROP TABLE IF EXISTS {TABLE};\n")
        tf.write(f"""
CREATE TABLE {TABLE} (
    id integer PRIMARY KEY,
    parcelid text NOT NULL,
    map text,
    lot text,
    lot_raw text,
    is_partial boolean DEFAULT false,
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
    loaded_at timestamp with time zone DEFAULT now(),
    geom geometry(MultiPolygon, 4326)
);
""")
        cols = [
            "id", "parcelid", "map", "lot", "lot_raw", "is_partial",
            "calcacres", "map_acres", "taxacres", "area_ratio",
            "tax_roll_match", "tax_account", "map_lot_raw", "taxyear",
            "owner", "mailing_addr", "owner_city", "owner_state", "owner_zip",
            "situs_addr", "land_value", "building_value", "exempt_value",
            "total_value", "tax_amount", "exemptions", "deed_ref", "book",
            "page", "sale_date", "secondary_accounts", "source_sheet",
            "source_url", "tax_roll_url", "note", "geom",
        ]
        col_list = ", ".join(cols)
        for ft in feats:
            p = ft["properties"]
            geom_json = json.dumps(ft["geometry"]).replace("'", "''")
            geom_expr = f"ST_Multi(ST_CollectionExtract(ST_MakeValid(ST_SetSRID(ST_GeomFromGeoJSON('{geom_json}'), 4326)), 3))"
            vals = [
                _sql_lit(int(p["id"])),
                _sql_lit(p["parcelid"]),
                _sql_lit(p.get("map")),
                _sql_lit(p.get("lot")),
                _sql_lit(p.get("lot_raw")),
                _sql_lit(bool(p.get("is_partial", False))),
                _sql_lit(p.get("calcacres")),
                _sql_lit(p.get("map_acres")),
                _sql_lit(p.get("taxacres")),
                _sql_lit(p.get("area_ratio")),
                _sql_lit(p.get("tax_roll_match")),
                _sql_lit(p.get("tax_account")),
                _sql_lit(p.get("map_lot_raw")),
                _sql_lit(p.get("taxyear")),
                _sql_lit(p.get("owner")),
                _sql_lit(p.get("mailing_addr")),
                _sql_lit(p.get("owner_city")),
                _sql_lit(p.get("owner_state")),
                _sql_lit(p.get("owner_zip")),
                _sql_lit(p.get("situs_addr")),
                _sql_lit(p.get("land_value")),
                _sql_lit(p.get("building_value")),
                _sql_lit(p.get("exempt_value")),
                _sql_lit(p.get("total_value")),
                _sql_lit(p.get("tax_amount")),
                _sql_jsonb(p.get("exemptions")),
                _sql_lit(p.get("deed_ref")),
                _sql_lit(p.get("book")),
                _sql_lit(p.get("page")),
                _sql_lit(p.get("sale_date")),
                _sql_jsonb(p.get("secondary_accounts")),
                _sql_lit(p.get("source_sheet")),
                _sql_lit(p.get("source_url")),
                _sql_lit(p.get("tax_roll_url")),
                _sql_lit(p.get("note")),
                geom_expr,
            ]
            tf.write(f"INSERT INTO {TABLE} ({col_list}) VALUES ({', '.join(vals)});\n")

        tf.write(f"CREATE INDEX farmingdale_me_geom_idx ON {TABLE} USING gist (geom);\n")
        tf.write(f"CREATE INDEX farmingdale_me_parcelid_idx ON {TABLE} (parcelid);\n")
        tf.write(f"CREATE INDEX farmingdale_me_tax_account_idx ON {TABLE} (tax_account);\n")
        tf.write("COMMIT;\n")

    try:
        env = dict(os.environ, PGHOST=PGHOST, PGDATABASE=PGDATABASE, PGUSER=PGUSER)
        subprocess.run(
            ["psql", "-v", "ON_ERROR_STOP=1", "-f", sql_path],
            env=env,
            check=True,
        )
        # Verify loaded table
        verify_sql = f"""
SELECT
    count(*) AS rows,
    count(DISTINCT id) AS distinct_ids,
    count(*) FILTER (WHERE NOT ST_IsValid(geom)) AS invalid_geoms,
    count(*) FILTER (WHERE ST_IsEmpty(geom) OR geom IS NULL) AS empty_geoms,
    count(DISTINCT parcelid) AS distinct_parcelids,
    min(taxyear) AS min_taxyear,
    max(taxyear) AS max_taxyear,
    count(*) FILTER (WHERE owner IS NOT NULL AND owner <> '') AS with_owner,
    count(*) FILTER (WHERE total_value IS NOT NULL) AS with_value,
    round((sum(ST_Area(geom::geography)) / 4046.8564224)::numeric, 1) AS total_acres,
    sum(total_value) AS primary_total_value
FROM {TABLE};
SELECT a.id, b.id, round(ST_Area(ST_Intersection(a.geom, b.geom)::geography)::numeric, 2) AS ov_m2
FROM {TABLE} a JOIN {TABLE} b ON a.id < b.id AND ST_Intersects(a.geom, b.geom)
WHERE ST_Area(ST_Intersection(a.geom, b.geom)::geography) > 1.0
ORDER BY ov_m2 DESC
LIMIT 10;
"""
        subprocess.run(["psql", "-v", "ON_ERROR_STOP=1", "-c", verify_sql], env=env, check=True)
    finally:
        if os.path.exists(sql_path):
            os.remove(sql_path)


if __name__ == "__main__":
    main()
