"""Load validated New Canada, Maine parcels into acquire.newcanada_me on graybase."""

from __future__ import annotations

import json
import subprocess

from .config import (
    DB_HOST,
    DB_NAME,
    DB_TABLE,
    DB_USER,
    FINAL_PARCELS_GEOJSON,
    SOURCE_PDF_URL,
)


def sql_lit(val) -> str:
    if val is None:
        return "NULL"
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, (int, float)):
        return str(val)
    s = str(val).replace("'", "''")
    return f"'{s}'"


def main() -> None:
    fc = json.loads(FINAL_PARCELS_GEOJSON.read_text())["features"]
    lines = [
        "BEGIN;",
        f"DROP TABLE IF EXISTS {DB_TABLE};",
        f"""CREATE TABLE {DB_TABLE} (
    id integer PRIMARY KEY,
    parcelid text NOT NULL,
    map text NOT NULL,
    lot text,
    map_lot_raw text,
    source_sheet text NOT NULL,
    calcacres double precision,
    taxacres double precision,
    area_ratio double precision,
    tax_roll_match text NOT NULL,
    owner text,
    deed_ref text,
    book text,
    page text,
    n_parts integer NOT NULL DEFAULT 1,
    raw_label text,
    confidence text NOT NULL,
    notes text,
    source_url text NOT NULL,
    tax_roll_url text,
    loaded_at timestamptz NOT NULL DEFAULT now(),
    geom geometry(MultiPolygon, 4326) NOT NULL
);""",
    ]

    for f in fc:
        p = f["properties"]
        gj = json.dumps(f["geometry"]).replace("'", "''")
        vals = ", ".join(
            [
                sql_lit(p["id"]),
                sql_lit(p["parcelid"]),
                sql_lit(p["map"]),
                sql_lit(p["lot"]),
                sql_lit(p["map_lot_raw"]),
                sql_lit(p["source_sheet"]),
                sql_lit(p["calcacres"]),
                "NULL",
                "NULL",
                sql_lit(p["tax_roll_match"]),
                sql_lit(p["owner"]),
                sql_lit(p["deed_ref"]),
                sql_lit(p["book"]),
                sql_lit(p["page"]),
                sql_lit(p["n_parts"]),
                sql_lit(p["raw_label"]),
                sql_lit(p["confidence"]),
                sql_lit(p["notes"]),
                sql_lit(SOURCE_PDF_URL),
                "NULL",
                f"ST_Multi(ST_MakeValid(ST_SetSRID(ST_GeomFromGeoJSON('{gj}'), 4326)))",
            ]
        )
        lines.append(
            f"INSERT INTO {DB_TABLE} (id, parcelid, map, lot, map_lot_raw, source_sheet, "
            f"calcacres, taxacres, area_ratio, tax_roll_match, owner, deed_ref, book, page, "
            f"n_parts, raw_label, confidence, notes, source_url, tax_roll_url, geom) VALUES ({vals});"
        )

    tbl_short = DB_TABLE.split(".")[1]
    lines.extend(
        [
            f"CREATE INDEX {tbl_short}_geom_gist ON {DB_TABLE} USING gist (geom);",
            f"CREATE INDEX {tbl_short}_parcelid_idx ON {DB_TABLE} (parcelid);",
            f"CREATE INDEX {tbl_short}_map_idx ON {DB_TABLE} (map);",
            f"CREATE INDEX {tbl_short}_owner_idx ON {DB_TABLE} (owner);",
            f"ANALYZE {DB_TABLE};",
            "COMMIT;",
            f"SELECT count(*) AS rows, count(DISTINCT parcelid) AS unique_pids, "
            f"round((sum(ST_Area(geom::geography))/4046.8564224)::numeric, 2) AS geog_acres, "
            f"count(*) FILTER (WHERE NOT ST_IsValid(geom)) AS invalid_geom "
            f"FROM {DB_TABLE};",
        ]
    )

    sql = "\n".join(lines) + "\n"
    proc = subprocess.run(
        ["psql", "-h", DB_HOST, "-d", DB_NAME, "-U", DB_USER, "-v", "ON_ERROR_STOP=1"],
        input=sql,
        text=True,
        capture_output=True,
        check=False,
    )
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr)
        raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
