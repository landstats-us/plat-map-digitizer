"""Parse official Swanville, ME April 2025 KMZ (Maine Assessment & Appraisal Services Inc.)
into validated WGS84 GeoJSONL with dissolved split parcels and parsed deed/situs fields.

Excludes non-parcel Water (11 polygons, incl. Swan Lake) and Road (3 polygons) layers.
"""
from __future__ import annotations
import html as htmllib
import json
import os
import re
import zipfile
from collections import Counter
import pyproj
import shapely
from shapely import STRtree
from shapely.geometry import Polygon, MultiPolygon, mapping, shape
from shapely.ops import transform as shp_transform, unary_union
import config as C

_TO_UTM = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26919", always_xy=True).transform
_BP_RE = re.compile(r"B(\d+)\s*P([0-9A-Za-z\-]+)", re.I)
_DATE_RE = re.compile(r"\b(\d{2})/(\d{2})/(\d{2,4})\b")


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


def _to_multipolygon(g) -> MultiPolygon | None:
    if g is None or g.is_empty:
        return None
    if isinstance(g, Polygon):
        return MultiPolygon([g]) if g.area > 0 else None
    if isinstance(g, MultiPolygon):
        parts = [p for p in g.geoms if p.area > 0]
        return MultiPolygon(parts) if parts else None
    if hasattr(g, "geoms"):
        parts = []
        for sub in g.geoms:
            mp = _to_multipolygon(sub)
            if mp is not None:
                parts.extend(mp.geoms)
        return MultiPolygon(parts) if parts else None
    return None


def _clean_geom(g) -> MultiPolygon | None:
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = shapely.make_valid(g)
    try:
        g = shapely.set_precision(g, 1e-7)
    except shapely.errors.GEOSException:
        g = shapely.make_valid(g.buffer(0))
    if not g.is_valid:
        g = shapely.make_valid(g).buffer(0)
    return _to_multipolygon(g)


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
        mm, dd, yy = md.group(1), md.group(2), md.group(3)
        if len(yy) == 2:
            yy = ("20" if int(yy) <= 30 else "19") + yy
        sale_date = f"{mm}/{dd}/{yy}"
    return s, book, page, sale_date


def _build_situs(st_num: str | None, street: str | None) -> str | None:
    num = _clean_str(st_num)
    st = _clean_str(street)
    if not st:
        return None
    if num and num != "0":
        return f"{num} {st}"
    return st


def _norm_map_lot(mbl: str, map_sheet: str | None) -> tuple[str | None, str | None]:
    m = re.match(r"^0*(\d+)-(.+)$", mbl.strip())
    if m:
        return m.group(1), m.group(2).strip()
    ms = _clean_str(map_sheet)
    return (ms, mbl.strip()) if ms else (None, mbl.strip())


def run():
    C.ensure_dirs()
    with zipfile.ZipFile(C.KMZ_PATH) as z:
        kml = z.read("doc.kml").decode("utf-8", errors="replace")

    skipped_layers = Counter()
    raw_items = []
    special_counters = Counter()
    for pm in re.finditer(r"<Placemark[^>]*>(.*?)</Placemark>", kml, re.S):
        body = pm.group(1)
        dm = re.search(r"<description><!\[CDATA\[(.*?)\]\]></description>", body, re.S)
        if not dm:
            continue
        d = {
            htmllib.unescape(k).strip(): htmllib.unescape(v).strip()
            for k, v in re.findall(r"<td>([^<]*)</td>\s*<td>([^<]*)</td>", dm.group(1))
        }
        lyr = _clean_str(d.get("Layer")) or ""
        if lyr != "Parcel":
            skipped_layers[lyr] += 1
            continue

        polys = []
        for pm_g in re.finditer(r"<Polygon[^>]*>(.*?)</Polygon>", body, re.S):
            pb = pm_g.group(1)
            ob = re.search(r"<outerBoundaryIs>.*?<coordinates>(.*?)</coordinates>.*?</outerBoundaryIs>", pb, re.S)
            if not ob:
                continue
            ext = _parse_ring(ob.group(1))
            if len(ext) < 4:
                continue
            holes = []
            for ib in re.finditer(r"<innerBoundaryIs>.*?<coordinates>(.*?)</coordinates>.*?</innerBoundaryIs>", pb, re.S):
                hr = _parse_ring(ib.group(1))
                if len(hr) >= 4:
                    holes.append(hr)
            p = Polygon(ext, holes)
            if not p.is_valid:
                p = p.buffer(0)
            if not p.is_empty:
                polys.append(p)
        if not polys:
            continue
        g = _clean_geom(MultiPolygon(polys) if len(polys) > 1 else polys[0])
        if g is None:
            continue

        mbl_raw = _clean_str(d.get("MapBkLot")) or _clean_str(d.get("MBL_CAMA")) or "UNK"
        if mbl_raw.upper() in ("ROW", "CEMETERY", "UNK"):
            tag = {"ROW": "ROW", "CEMETERY": "CEM", "UNK": "UNK"}[mbl_raw.upper()]
            special_counters[tag] += 1
            pid = f"000-{tag}{special_counters[tag]:02d}"
            dissolve_key = ("__SPECIAL__", pid)
        else:
            pid = mbl_raw
            acct = _to_int(d.get("Account")) or _to_int(d.get("TRAccount")) or 0
            dissolve_key = (pid, acct)
        raw_items.append((dissolve_key, pid, d, g))

    # Dissolve split parcels sharing the exact same (MapBkLot, Account) into one MultiPolygon
    grouped: dict[tuple, list] = {}
    for item in raw_items:
        grouped.setdefault(item[0], []).append(item)

    features = []
    used_pids = set()
    geoms_utm = []
    invalid = empty = 0
    for (_, _), grp in sorted(grouped.items(), key=lambda kv: kv[1][0][1]):
        _, pid, d, _ = grp[0]
        if pid in used_pids:
            suffix = 2
            while f"{pid}-D{suffix}" in used_pids:
                suffix += 1
            pid = f"{pid}-D{suffix}"
        used_pids.add(pid)

        merged_g = grp[0][3] if len(grp) == 1 else _clean_geom(unary_union([x[3] for x in grp]))
        if merged_g is None or merged_g.is_empty:
            empty += 1
            continue
        if not merged_g.is_valid:
            invalid += 1
            merged_g = _clean_geom(merged_g)

        gu = shp_transform(_TO_UTM, merged_g)
        geoms_utm.append(gu)
        calcacres = round(gu.area / 4046.8564224, 4)

        mbl_orig = _clean_str(d.get("MapBkLot"))
        map_num, lot = _norm_map_lot(mbl_orig or pid, d.get("MapSheet"))
        deed_ref, book, page, sale_date = _parse_deed(d.get("Book_Page"))
        acct = _to_int(d.get("Account")) or _to_int(d.get("TRAccount"))
        if acct == 0:
            acct = None
        land_v = _to_int(d.get("LandValue"))
        bldg_v = _to_int(d.get("BldgValue"))
        total_v = _to_int(d.get("TotalValue"))
        exempt_v = _to_int(d.get("Exemption"))
        net_v = _to_int(d.get("NetAssess"))
        # Treat zeroed unassessed placeholder parcels as NULL values when no owner
        owner = _clean_str(d.get("Owner"))
        if not owner and total_v == 0:
            land_v = bldg_v = total_v = exempt_v = net_v = None
        taxacres = _to_float(d.get("TRIOAcres"))
        if taxacres is not None and taxacres <= 0:
            taxacres = None
        gis_ac_sum = round(sum(_to_float(x[2].get("GISAcreage")) or 0.0 for x in grp), 4) or None

        props = {
            "parcelid": pid,
            "map": map_num,
            "lot": lot,
            "map_lot_raw": _clean_str(d.get("TRMapBkLot")) or mbl_orig,
            "tax_account": acct,
            "owner": owner,
            "prev_owner": _clean_str(d.get("PrevOwner")),
            "situs_addr": _build_situs(d.get("StNumber"), d.get("Street")),
            "taxacres": taxacres,
            "gis_acres": gis_ac_sum,
            "calcacres": calcacres,
            "land_value": land_v,
            "building_value": bldg_v,
            "exempt_value": exempt_v,
            "net_assess": net_v,
            "total_value": total_v,
            "deed_ref": deed_ref,
            "book": book,
            "page": page,
            "sale_date": sale_date,
            "year_built": _to_int(d.get("Year_Built")) or None,
            "zone": _clean_str(d.get("Zone")),
            "topography": _clean_str(d.get("Topography")),
            "utilities": _clean_str(d.get("Utilities")),
            "street_surface": _clean_str(d.get("Street_Sur")),
            "softwood_acres": _to_float(d.get("Softwood")),
            "mixedwood_acres": _to_float(d.get("MixedWood")),
            "hardwood_acres": _to_float(d.get("Hardwood")),
            "moho": _clean_str(d.get("MOHO")),
            "upd_date": _clean_str(d.get("Upd_Date")),
            "parts_dissolved": len(grp),
            "source_url": C.KMZ_URL,
            "portal_url": C.PORTAL_URL,
        }
        features.append({"type": "Feature", "properties": props, "geometry": mapping(merged_g)})

    with open(C.PARCELS_GEOJSONL, "w") as f:
        for ft in features:
            f.write(json.dumps(ft) + "\n")

    # Pairwise overlap check (> 5 m^2)
    tree = STRtree(geoms_utm)
    overlaps = 0
    max_ov = 0.0
    for i, g in enumerate(geoms_utm):
        for j in tree.query(g):
            if j <= i:
                continue
            ov = g.intersection(geoms_utm[j]).area
            if ov > 5.0:
                overlaps += 1
                max_ov = max(max_ov, ov)

    rep = {
        "raw_parcel_polygons": len(raw_items),
        "skipped_layers": dict(skipped_layers),
        "parcels_total": len(features),
        "dissolved_split_groups": sum(1 for grp in grouped.values() if len(grp) > 1),
        "invalid_geoms": invalid,
        "empty_geoms": empty,
        "pairwise_overlaps_gt5m2": overlaps,
        "max_overlap_m2": round(max_ov, 2),
        "total_calcacres": round(sum(f["properties"]["calcacres"] for f in features), 2),
        "with_owner": sum(1 for f in features if f["properties"]["owner"]),
        "with_total_value": sum(1 for f in features if f["properties"]["total_value"] is not None),
        "with_situs_addr": sum(1 for f in features if f["properties"]["situs_addr"]),
        "with_book": sum(1 for f in features if f["properties"]["book"]),
        "with_sale_date": sum(1 for f in features if f["properties"]["sale_date"]),
        "with_taxacres": sum(1 for f in features if f["properties"]["taxacres"] is not None),
    }
    with open(C.VALIDATION_JSON, "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    run()
