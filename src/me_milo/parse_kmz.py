"""Parse official Milo, ME KMZ (Maine Assessment & Appraisal Services Inc.,
doc.kml dated 2026-03-25) into raw parcel GeoJSONL plus non-parcel context layers.

Includes all 1,800 `Parcel` placemarks plus the 1 taxed parcel (`005-047`, account 371,
LADD, KENT L) stored on the `Island` layer. Writes Water, Road, Proposed Road,
Railroad, Dam, and unlabeled Island polygons to `context_layers.geojsonl` for QA.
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

_BP_RE = re.compile(r"B(\d+)\s*P([0-9A-Za-z\-]+)", re.I)
_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b")


def _clean_str(val: str | None) -> str | None:
    if val is None:
        return None
    s = val.strip()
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


def _parse_deed(raw_bp: str | None) -> tuple[str | None, str | None, str | None, str | None]:
    s = _clean_str(raw_bp)
    if not s:
        return None, None, None, None
    book = page = sale_date = None
    mb = _BP_RE.search(s)
    if mb:
        book, page = mb.group(1), mb.group(2)
    md = _DATE_RE.search(s)
    if md:
        mm, dd, yy = int(md.group(1)), int(md.group(2)), md.group(3)
        if len(yy) == 2:
            yy = ("20" if int(yy) <= 30 else "19") + yy
        sale_date = f"{mm:02d}/{dd:02d}/{yy}"
    return s, book, page, sale_date


def _norm_date(s: str | None) -> str | None:
    s = _clean_str(s)
    if not s:
        return None
    md = _DATE_RE.search(s)
    if not md:
        return s
    mm, dd, yy = int(md.group(1)), int(md.group(2)), md.group(3)
    if len(yy) == 2:
        yy = ("20" if int(yy) <= 30 else "19") + yy
    return f"{mm:02d}/{dd:02d}/{yy}"


def _build_situs(st_num: str | None, street: str | None) -> str | None:
    num = _clean_str(st_num)
    st = _clean_str(street)
    if not st:
        return None
    if num and num != "0":
        return f"{num} {st}"
    return st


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

    layer_counts = Counter()
    raw_parcel_feats = []
    context_feats = []
    special_counters = Counter()
    included_island_parcels = 0

    for pm in re.finditer(r"<Placemark[^>]*>(.*?)</Placemark>", kml, re.S):
        body = pm.group(1)
        dm = re.search(r"<description><!\[CDATA\[(.*?)\]\]></description>", body, re.S)
        if not dm:
            continue
        d = {
            htmllib.unescape(k).strip(): htmllib.unescape(v).strip()
            for k, v in re.findall(r"<td>([^<]*)</td>\s*<td>([^<]*)</td>", dm.group(1))
        }
        lyr = _clean_str(d.get("Layer")) or "Unknown"
        g = _extract_geom(body)
        if g is None:
            continue

        acct = _to_int(d.get("Account")) or 0
        mbl_raw = _clean_str(d.get("Map_Bk_Lot"))
        is_taxed_island = lyr == "Island" and (acct > 0 or bool(mbl_raw))

        if lyr != "Parcel" and not is_taxed_island:
            layer_counts[f"context:{lyr}"] += 1
            context_feats.append(
                {
                    "type": "Feature",
                    "properties": {"layer": lyr, "kmz_acres": _to_float(d.get("Acreage"))},
                    "geometry": mapping(g),
                }
            )
            continue

        if is_taxed_island:
            included_island_parcels += 1
        layer_counts[f"parcel:{lyr}"] += 1

        mbl_key = mbl_raw or _clean_str(d.get("MBL_CAMA")) or "Unknown"
        tag_map = {
            "ROW": "ROW",
            "CEMETERY": "CEM",
            "UNKNOWN": "UNK",
            "WATER DISTRICT": "WTR",
        }
        up = mbl_key.upper()
        if up in tag_map:
            tag = tag_map[up]
            special_counters[tag] += 1
            pid = f"000-{tag}{special_counters[tag]:02d}"
            special = True
        else:
            pid = mbl_key
            special = False

        deed_ref, book, page, bp_date = _parse_deed(d.get("Book_Page"))
        sale_date = _norm_date(d.get("SaleDate")) or bp_date
        sale_price = _to_int(d.get("SalePrice"))
        if sale_price == 0:
            sale_price = None

        props = {
            "parcelid_raw": pid,
            "special": special,
            "layer": lyr,
            "map_lot_raw": _clean_str(d.get("TRMapBkLot")) or mbl_raw,
            "map_sheet": _clean_str(d.get("MapSheet")),
            "tax_account": acct if acct > 0 else None,
            "owner": _clean_str(d.get("Owner")),
            "situs_addr": _build_situs(d.get("StNumber"), d.get("StreetName")),
            "kmz_acres": _to_float(d.get("Acreage")),
            "taxacres": _to_float(d.get("TRIOAcres")),
            "land_value": _to_int(d.get("LandValue")),
            "building_value": _to_int(d.get("BldgValue")),
            "exempt_value": _to_int(d.get("Exemption")),
            "net_assess": _to_int(d.get("NetAssess")),
            "total_value": _to_int(d.get("TotalValue")),
            "deed_ref": deed_ref,
            "book": book,
            "page": page,
            "sale_date": sale_date,
            "sale_price": sale_price,
            "year_built": _to_int(d.get("Year_Built")) or None,
            "zone": _clean_str(d.get("Zone")),
            "softwood_acres": _to_float(d.get("SoftwoodAc")),
            "mixedwood_acres": _to_float(d.get("MixedWoodA")),
            "hardwood_acres": _to_float(d.get("HardwoodAc")),
            "other_acres": _to_float(d.get("OtherAcr")),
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
        "raw_parcel_features": len(raw_parcel_feats),
        "included_taxed_island_parcels": included_island_parcels,
        "context_features": len(context_feats),
        "layer_counts": dict(layer_counts),
        "special_counters": dict(special_counters),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
