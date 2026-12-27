"""Download the live public Otis, ME ArcGIS FeatureServer layer + 2027 commitment PDF."""
from __future__ import annotations
import json
import urllib.parse
import urllib.request
import config as C


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_featureserver(out_path: str = C.ARCGIS_GEOJSON) -> int:
    C.ensure_dirs()
    meta = _get_json(f"{C.FEATURESERVER_URL}?f=json")
    page_size = int(meta.get("maxRecordCount") or 1000)
    oid_field = meta.get("objectIdField") or "OBJECTID"
    count_resp = _get_json(
        f"{C.FEATURESERVER_URL}/query?where=1%3D1&returnCountOnly=true&f=json"
    )
    expected = int(count_resp["count"])

    features = []
    offset = 0
    while True:
        params = urllib.parse.urlencode({
            "where": "1=1",
            "outFields": "*",
            "outSR": "4326",
            "orderByFields": oid_field,
            "resultOffset": offset,
            "resultRecordCount": page_size,
            "f": "geojson",
        })
        page = _get_json(f"{C.FEATURESERVER_URL}/query?{params}")
        batch = page.get("features") or []
        features.extend(batch)
        if not batch or (not page.get("exceededTransferLimit") and len(batch) < page_size):
            break
        offset += len(batch)

    fc = {"type": "FeatureCollection", "features": features}
    with open(out_path, "w") as f:
        json.dump(fc, f)
    print(
        f"Downloaded {len(features)} features (expected {expected}) "
        f"from {meta.get('name')} -> {out_path}"
    )
    return len(features)


def fetch_commitment_pdf(out_path: str = C.COMMITMENT_PDF) -> None:
    C.ensure_dirs()
    req = urllib.request.Request(C.COMMITMENT_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    with open(out_path, "wb") as f:
        f.write(data)
    print(f"Downloaded {len(data):,} bytes -> {out_path}")


if __name__ == "__main__":
    fetch_featureserver()
    fetch_commitment_pdf()
