"""Parse official Caratunk, ME KMZ (Maine Assessment & Appraisal Services Inc.,
doc.kml dated 2026-05-11) into raw parcel GeoJSONL plus non-parcel context layers.

Layers in CaratunkParcels.kmz:
  - Parcel: 327 placemarks -> parcels_raw.geojsonl
  - Water:  18 placemarks -> context_layers.geojsonl
  - Road:    1 placemark  -> context_layers.geojsonl
"""
from __future__ import annotations

import html as htmllib
import json
import re
import zipfile
from collections import Counter

from shapely.geometry import MultiPolygon, Polygon, mapping

import config as C
import geo_utils as G


def _clean_str(val: str | None) -> str | None:
    if val is None:
        return None
    s = re.sub(r"\s+", " ", val).strip()
    if not s or s.lower() == "<null>":
        return None
    return s


def _to_int_round(val: str | None) -> int | None:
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


def _parse_attrs(desc_html: str) -> dict[str, str]:
    pairs = re.findall(r"<td[^>]*>(.*?)</td>\s*<td[^>]*>(.*?)</td>", desc_html, re.S)
    d: dict[str, str] = {}
    for k, v in pairs:
        kk = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", htmllib.unescape(k))).strip()
        vv = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", htmllib.unescape(v))).strip()
        # First key merges the banner title cell (e.g. "004-005-000 TOWN")
        if kk.endswith("TOWN"):
            kk = "TOWN"
        d[kk] = vv
    return d


def run() -> dict:
    C.ensure_dirs()
    with zipfile.ZipFile(C.KMZ_PATH) as z:
        info = z.getinfo("doc.kml")
        kml_date = f"{info.date_time[0]:04d}-{info.date_time[1]:02d}-{info.date_time[2]:02d}"
        kml = z.read("doc.kml").decode("utf-8", errors="replace")

    layer_counts = Counter()
    raw_parcel_feats = []
    context_feats = []
    special_counters = Counter()

    for pm in re.finditer(r"<Placemark[^>]*>(.*?)</Placemark>", kml, re.S):
        body = pm.group(1)
        dm = re.search(r"<description><!\[CDATA\[(.*?)\]\]></description>", body, re.S)
        if not dm:
            continue
        d = _parse_attrs(dm.group(1))
        lyr = _clean_str(d.get("Layer")) or "Unknown"
        g = _extract_geom(body)
        if g is None:
            continue

        if lyr != "Parcel":
            layer_counts[f"context:{lyr}"] += 1
            context_feats.append(
                {
                    "type": "Feature",
                    "properties": {"layer": lyr, "kmz_acres": _to_float(d.get("GISAcreage"))},
                    "geometry": mapping(g),
                }
            )
            continue

        layer_counts[f"parcel:{lyr}"] += 1
        mbl_raw = _clean_str(d.get("MapBkLot")) or "UNK"
        up = mbl_raw.upper()
        if up in ("UNK", "UNKNOWN"):
            special_counters["UNK"] += 1
            pid = f"000-UNK{special_counters['UNK']:02d}"
            special = True
        elif up == "ROW":
            special_counters["ROW"] += 1
            pid = f"000-ROW{special_counters['ROW']:02d}"
            special = True
        else:
            pid = mbl_raw
            special = False

        book = _clean_str(d.get("Book"))
        page = _clean_str(d.get("Page"))
        deed_ref = f"B{book}P{page}" if (book and page) else None

        props = {
            "parcelid_raw": pid,
            "special": special,
            "layer": lyr,
            "map_lot_raw": mbl_raw,
            "map_sheet": _clean_str(d.get("MapSheet")),
            "mls_raw": _clean_str(d.get("MLS")) or _clean_str(d.get("MBL_CAMA")),
            "props_owned": _clean_str(d.get("PropsOwned")),
            "owner": _clean_str(d.get("Owner")),
            "co_owner": _clean_str(d.get("CoOwner")),
            "situs_addr": _clean_str(d.get("Location")),
            "kmz_notes": _clean_str(d.get("PropLocation")),
            "comments": _clean_str(d.get("Comments")),
            "kmz_acres": _to_float(d.get("GISAcreage")),
            "taxacres": _to_float(d.get("Acres")),
            "land_value": _to_int_round(d.get("LandValue")),
            "building_value": _to_int_round(d.get("BldgValue")),
            "total_value": _to_int_round(d.get("TotalValue")),
            "deed_ref": deed_ref,
            "book": book,
            "page": page,
            "edit_date": _clean_str(d.get("Edit_Date")),
        }
        raw_parcel_feats.append({"type": "Feature", "properties": props, "geometry": mapping(g)})

    with open(C.RAW_PARCELS_GEOJSONL, "w") as f:
        for ft in raw_parcel_feats:
            f.write(json.dumps(ft) + "\n")
    with open(C.CONTEXT_LAYERS_GEOJSONL, "w") as f:
        for ft in context_feats:
            f.write(json.dumps(ft) + "\n")

    summary = {
        "kml_date": kml_date,
        "raw_parcel_features": len(raw_parcel_feats),
        "context_features": len(context_feats),
        "layer_counts": dict(layer_counts),
        "special_counters": dict(special_counters),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
