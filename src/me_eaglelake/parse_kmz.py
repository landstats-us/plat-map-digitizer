"""Parse official Eagle Lake, ME KMZ (EagleLakeParcels2024.kmz / doc.kml)
into raw parcel GeoJSONL.
"""
from __future__ import annotations

import html as htmllib
import json
import re
import zipfile

from shapely.geometry import MultiPolygon, Polygon, mapping

import config as C
import geo_utils as G

_BP_RE = re.compile(r"B(\d+)\s*P([0-9A-Za-z\-]+)", re.I)
_SPACE_RE = re.compile(r"\s+")


def _clean_str(val: str | None) -> str | None:
    if val is None:
        return None
    s = _SPACE_RE.sub(" ", val).strip()
    if not s or s.lower() == "<null>":
        return None
    return s


def _to_int(val: str | None) -> int | None:
    s = _clean_str(val)
    if s is None:
        return None
    try:
        return int(round(float(s.replace(",", ""))))
    except ValueError:
        return None


def _to_float(val: str | None) -> float | None:
    s = _clean_str(val)
    if s is None:
        return None
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def _parse_ring(coord_txt: str) -> list[tuple[float, float]]:
    pts = []
    for tok in coord_txt.strip().split():
        parts = tok.split(",")
        if len(parts) >= 2:
            pts.append((float(parts[0]), float(parts[1])))
    if len(pts) >= 3 and pts[0] != pts[-1]:
        pts.append(pts[0])
    return pts


def _parse_deed(raw_bp: str | None) -> tuple[str | None, str | None, str | None]:
    s = _clean_str(raw_bp)
    if not s:
        return None, None, None
    mb = _BP_RE.search(s)
    if mb:
        return s, mb.group(1), mb.group(2)
    return s, None, None


def _extract_geom(body: str) -> MultiPolygon | None:
    polys: list[Polygon] = []
    for pm_g in re.finditer(r"<Polygon[^>]*>(.*?)</Polygon>", body, re.S):
        pb = pm_g.group(1)
        ob = re.search(
            r"<outerBoundaryIs>.*?<coordinates>(.*?)</coordinates>.*?</outerBoundaryIs>",
            pb,
            re.S,
        )
        if not ob:
            continue
        ext = _parse_ring(ob.group(1))
        if len(ext) < 4:
            continue
        holes = []
        for ib in re.finditer(
            r"<innerBoundaryIs>.*?<coordinates>(.*?)</coordinates>.*?</innerBoundaryIs>",
            pb,
            re.S,
        ):
            hr = _parse_ring(ib.group(1))
            if len(hr) >= 4:
                holes.append(hr)
        p = Polygon(ext, holes)
        if not p.is_valid:
            p = p.buffer(0)
        if not p.is_empty:
            polys.append(p)
    if not polys:
        return None
    raw_g = MultiPolygon(polys) if len(polys) > 1 else polys[0]
    return G.clean_geom(raw_g, precision=1e-7)


def run() -> dict:
    C.ensure_dirs()
    with zipfile.ZipFile(C.KMZ_PATH) as z:
        kml = z.read("doc.kml").decode("utf-8", errors="replace")

    raw_feats = []
    unk_counter = 0

    for pm in re.finditer(r"<Placemark[^>]*>(.*?)</Placemark>", kml, re.S):
        body = pm.group(1)
        dm = re.search(r"<description><!\[CDATA\[(.*?)\]\]></description>", body, re.S)
        if not dm:
            continue
        d = {
            htmllib.unescape(k).strip(): htmllib.unescape(v).strip()
            for k, v in re.findall(r"<td>([^<]*)</td>\s*<td>([^<]*)</td>", dm.group(1))
        }
        g = _extract_geom(body)
        if g is None:
            continue

        mbl_raw = _clean_str(d.get("Map_Lot"))
        if not mbl_raw:
            unk_counter += 1
            pid = f"000-UNK{unk_counter:02d}"
            special = True
        else:
            pid = mbl_raw
            special = False

        acct = _to_int(d.get("Acct"))
        if acct is not None and acct <= 0:
            acct = None

        deed_ref, book, page = _parse_deed(d.get("BookPage_1"))
        kmz_acres = _to_float(d.get("Acreage"))
        if kmz_acres is not None and kmz_acres <= 0:
            kmz_acres = None

        land_v = _to_int(d.get("Land"))
        bldg_v = _to_int(d.get("Building"))
        exempt_v = _to_int(d.get("Exemptio_1"))
        total_v = _to_int(d.get("Total"))
        net_v = total_v

        props = {
            "fid": _to_int(d.get("FID")),
            "parcelid_raw": pid,
            "special": special,
            "map_lot_raw": mbl_raw,
            "tax_account": acct,
            "owner": _clean_str(d.get("Name")),
            "situs_addr": _clean_str(d.get("Address")),
            "taxacres": kmz_acres,
            "land_value": land_v,
            "building_value": bldg_v,
            "exempt_value": exempt_v,
            "net_assess": net_v,
            "total_value": total_v,
            "deed_ref": deed_ref,
            "book": book,
            "page": page,
        }
        raw_feats.append({"type": "Feature", "properties": props, "geometry": mapping(g)})

    with open(C.RAW_PARCELS_GEOJSONL, "w") as f:
        for ft in raw_feats:
            f.write(json.dumps(ft) + "\n")

    summary = {
        "raw_parcel_features": len(raw_feats),
        "with_acct": sum(1 for ft in raw_feats if ft["properties"]["tax_account"]),
        "with_owner": sum(1 for ft in raw_feats if ft["properties"]["owner"]),
        "with_deed_ref": sum(1 for ft in raw_feats if ft["properties"]["deed_ref"]),
        "unknown_map_lot": unk_counter,
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
