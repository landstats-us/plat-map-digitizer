"""Parse Palmyra2021.kml (official Town of Palmyra tax map overlay hosted by
Maine Assessment & Appraisal Services Inc.) into raw WGS84 GeoJSONL.
"""
from __future__ import annotations

import html
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter

from shapely.geometry import Polygon, mapping

import config as C
import geo_utils as G

_NS = {"k": "http://www.opengis.net/kml/2.2"}
_KV_RE = re.compile(r"<b>([^<]+)</b>\s*<i>([^<]*)</i>")
_NAME_ML_RE = re.compile(r"^M(\d+)L(.+)$", re.I)


def _parse_coords(text: str) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for tok in text.strip().split():
        parts = tok.split(",")
        if len(parts) >= 2:
            pts.append((float(parts[0]), float(parts[1])))
    return pts


def _to_int(val: str | None) -> int | None:
    if not val:
        return None
    s = val.replace(",", "").replace("$", "").strip()
    if not s:
        return None
    try:
        return int(round(float(s)))
    except ValueError:
        return None


def _to_float(val: str | None) -> float | None:
    if not val:
        return None
    s = val.replace(",", "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _name_to_canonical_mbl(name: str) -> str | None:
    """Convert KML placemark label like 'M1L23-A' or 'M5L41-8' to '001-023-A' / '005-041-8'."""
    m = _NAME_ML_RE.match(name.strip())
    if not m:
        return None
    m_num = int(m.group(1))
    rest = m.group(2).strip()
    parts = rest.split("-")
    lot_head = parts[0]
    if lot_head.isdigit():
        lot_head = f"{int(lot_head):03d}"
    return "-".join([f"{m_num:03d}", lot_head] + parts[1:])


def run() -> dict:
    C.ensure_dirs()
    raw_bytes = open(C.KML_PATH, "rb").read()
    root = ET.fromstring(raw_bytes)

    features: list[dict] = []
    nodata_idx = 0
    invalid_repaired = 0
    dropped_empty = 0

    for pm in root.findall(".//k:Placemark", _NS):
        name = (pm.findtext("k:name", "", _NS) or "").strip()
        desc_raw = pm.findtext("k:description", "", _NS) or ""
        desc = html.unescape(desc_raw)
        kv = {k.strip().rstrip(":").strip(): v.strip() for k, v in _KV_RE.findall(desc)}

        polys: list[Polygon] = []
        for pe in pm.findall(".//k:Polygon", _NS):
            outer_el = pe.find("k:outerBoundaryIs/k:LinearRing/k:coordinates", _NS)
            if outer_el is None or not outer_el.text:
                continue
            outer = _parse_coords(outer_el.text)
            if len(outer) < 3:
                continue
            inners = []
            for ir in pe.findall("k:innerBoundaryIs/k:LinearRing/k:coordinates", _NS):
                if ir.text:
                    ring = _parse_coords(ir.text)
                    if len(ring) >= 3:
                        inners.append(ring)
            pg = Polygon(outer, inners)
            if not pg.is_valid:
                invalid_repaired += 1
            polys.append(pg)

        if not polys:
            dropped_empty += 1
            continue

        # Clean via UTM round-trip to avoid self-intersections
        g_wgs = polys[0] if len(polys) == 1 else G.to_multipolygon(polys[0])
        if len(polys) > 1:
            from shapely.geometry import MultiPolygon
            g_wgs = MultiPolygon(polys)
        g_utm = G.clean_geom(G.to_utm(g_wgs), precision=None)
        if g_utm is None or g_utm.is_empty:
            dropped_empty += 1
            continue
        g_out = G.clean_geom(G.to_wgs84(g_utm), precision=None)
        if g_out is None or g_out.is_empty:
            dropped_empty += 1
            continue

        ml_attr = kv.get("Map/Lot") or None
        acct_raw = _to_int(kv.get("Account Number"))
        owner_raw = kv.get("Owner's Name") or None
        if owner_raw and owner_raw.lower() in {"unknown", "n/a", "none"}:
            owner_raw = None

        st_num = (kv.get("Street Number") or "").strip()
        apt = (kv.get("Apartment") or "").strip()
        st_name = (kv.get("Street Name") or "").strip()
        situs_parts = [p for p in [st_num, st_name, f"Apt {apt}" if apt else ""] if p]
        situs_kml = " ".join(situs_parts) if situs_parts else None

        addr1 = (kv.get("Address 1") or "").strip()
        addr2 = (kv.get("Address 2") or "").strip()
        city = (kv.get("City") or "").strip()
        state = (kv.get("State") or "").strip()
        zipc = (kv.get("Zip") or "").strip()
        zip4 = (kv.get("Zip4") or "").strip()
        if zipc and zipc.isdigit() and len(zipc) < 5:
            zipc = zipc.zfill(5)
        full_zip = f"{zipc}-{zip4}" if zipc and zip4 else zipc
        street_mail = ", ".join(p for p in [addr1, addr2] if p)
        if street_mail and city:
            mail_kml = f"{street_mail}, {city}, {state} {full_zip}".strip()
        elif city:
            mail_kml = f"{city}, {state} {full_zip}".strip()
        else:
            mail_kml = street_mail or None

        source_layer = "Parcel"
        special = False
        if ml_attr:
            pid_raw = ml_attr
            map_sheet = ml_attr.split("-")[0].lstrip("0") or "0"
        else:
            canon = _name_to_canonical_mbl(name)
            if canon:
                pid_raw = canon
                map_sheet = canon.split("-")[0].lstrip("0") or "0"
                source_layer = "Parcel (unattributed KML)"
            else:
                nodata_idx += 1
                pid_raw = f"000-NODATA-{nodata_idx:02d}"
                map_sheet = "0"
                source_layer = "NO DATA"
                special = True

        land_v = _to_int(kv.get("Land Value"))
        bldg_v = _to_int(kv.get("Building Value"))
        tot_v = _to_int(kv.get("Total (Billing Value)"))
        ex_v = _to_int(kv.get("Exemption"))
        taxacres_kml = _to_float(kv.get("Acreage"))

        props = {
            "kml_name": name,
            "parcelid_raw": pid_raw,
            "map_sheet": map_sheet,
            "map_lot_raw": ml_attr,
            "tax_account": acct_raw,
            "owner": owner_raw,
            "situs_addr": situs_kml,
            "mailing_addr": mail_kml,
            "taxacres": taxacres_kml if taxacres_kml and taxacres_kml > 0 else None,
            "land_value": land_v,
            "building_value": bldg_v,
            "exempt_value": ex_v,
            "total_value": tot_v,
            "gis_acres": round(G.area_acres(g_utm), 4),
            "source_layer": source_layer,
            "special": special,
            "has_kml_attrs": bool(kv),
        }
        features.append({"type": "Feature", "properties": props, "geometry": mapping(g_out)})

    with open(C.RAW_PARCELS_GEOJSONL, "w") as f:
        for ft in features:
            f.write(json.dumps(ft) + "\n")

    summary = {
        "raw_features": len(features),
        "dropped_empty": dropped_empty,
        "invalid_repaired": invalid_repaired,
        "source_layers": dict(Counter(ft["properties"]["source_layer"] for ft in features)),
        "with_tax_account": sum(1 for ft in features if ft["properties"]["tax_account"]),
        "unique_tax_accounts": len({ft["properties"]["tax_account"] for ft in features if ft["properties"]["tax_account"]}),
        "total_gis_acres": round(sum(ft["properties"]["gis_acres"] for ft in features), 2),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
