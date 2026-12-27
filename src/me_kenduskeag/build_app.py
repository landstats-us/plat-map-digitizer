"""Build standalone Leaflet viewer.html for digitized Kenduskeag, ME parcels."""
from __future__ import annotations
import json
import os
import config as C
import geo_utils as G


def build():
    feats = G.read_geojsonl(C.PARCELS_GEOJSONL)
    bdy = json.load(open(C.COUSUB_GEO))
    out_path = os.path.join(C.OUTPUT_DIR, "viewer.html")
    # Inline GeoJSON data so viewer.html works straight off file:// with zero server
    fc_json = json.dumps({"type": "FeatureCollection", "features": feats}, separators=(",", ":"))
    bdy_json = json.dumps(bdy, separators=(",", ":"))

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Kenduskeag, ME — Digitized Tax Maps (2025 Maps + 2026 Commitment)</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html, body, #map {{ margin: 0; padding: 0; height: 100%; width: 100%; font-family: system-ui, sans-serif; }}
  .panel {{
    position: absolute; top: 10px; right: 10px; z-index: 1000;
    background: rgba(255,255,255,0.95); padding: 10px 14px; border-radius: 8px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.2); font-size: 13px; max-width: 280px;
  }}
  .panel h3 {{ margin: 0 0 6px; font-size: 14px; }}
  .panel input, .panel select {{ width: 100%; box-sizing: border-box; margin: 4px 0; padding: 4px 6px; }}
  .stat {{ color: #444; font-size: 12px; margin-top: 6px; line-height: 1.4; }}
</style>
</head>
<body>
<div id="map"></div>
<div class="panel">
  <h3>Town of Kenduskeag, ME</h3>
  <input id="search" placeholder="Search parcel ID or owner..." />
  <select id="mapFilter"><option value="">All maps (1–10)</option></select>
  <div class="stat" id="stats"></div>
</div>
<script>
const PARCELS = {fc_json};
const BOUNDARY = {bdy_json};
const PALETTE = {{
  "1":"#6366f1","2":"#10b981","3":"#f97316","4":"#06b6d4","5":"#a855f7",
  "6":"#eab308","7":"#3b82f6","8":"#22c55e","9":"#ec4899","10":"#ef4444"
}};
const map = L.map("map");
const osm = L.tileLayer("https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png", {{
  attribution: "&copy; OpenStreetMap", maxZoom: 20
}}).addTo(map);
const sat = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}", {{
  attribution: "Esri World Imagery", maxZoom: 20
}});
L.control.layers({{"OSM": osm, "Satellite": sat}}, null, {{position: "topleft"}}).addTo(map);

const bLayer = L.geoJSON(BOUNDARY, {{
  style: {{color: "#dc2626", weight: 2.5, fill: false, dashArray: "6,4"}}
}}).addTo(map);

const pLayer = L.geoJSON(null, {{
  style: f => ({{
    color: "#1f2937", weight: 0.9,
    fillColor: PALETTE[f.properties.map] || "#9ca3af",
    fillOpacity: f.properties.tax_account ? 0.35 : 0.15
  }}),
  onEachFeature: (f, layer) => {{
    const p = f.properties;
    const val = p.total_value != null ? "$" + p.total_value.toLocaleString() : "—";
    const sec = p.secondary_accounts ? `<br><b>+${{p.secondary_accounts.length}} sub-account(s)</b>` : "";
    layer.bindPopup(
      `<b>${{p.parcelid}}</b> (${{p.tax_roll_match}})<br>` +
      `Owner: ${{p.owner || "—"}}<br>` +
      `Situs: ${{p.situs_addr || "—"}}<br>` +
      `Assessed: ${{val}}<br>` +
      `Calc: ${{p.calcacres}} ac | Roll: ${{p.taxacres ?? "—"}} ac (ratio ${{p.area_ratio ?? "—"}})${{sec}}`
    );
  }}
}}).addTo(map);

const sel = document.getElementById("mapFilter");
["1","2","3","4","5","6","7","8","9","10"].forEach(m => {{
  const opt = document.createElement("option"); opt.value = m; opt.textContent = "Map " + m; sel.appendChild(opt);
}});

function render() {{
  const q = document.getElementById("search").value.trim().toUpperCase();
  const mf = sel.value;
  const sub = PARCELS.features.filter(f => {{
    const p = f.properties;
    if (mf && String(p.map) !== mf) return false;
    if (q) {{
      const hay = ((p.parcelid||"") + " " + (p.owner||"") + " " + (p.situs_addr||"")).toUpperCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});
  pLayer.clearLayers();
  pLayer.addData({{type:"FeatureCollection", features: sub}});
  const ac = sub.reduce((s, f) => s + (f.properties.calcacres||0), 0);
  const lk = sub.filter(f => f.properties.tax_account != null).length;
  document.getElementById("stats").innerHTML =
    `Showing <b>${{sub.length}}</b> / ${{PARCELS.features.length}} parcels<br>` +
    `Area: <b>${{ac.toFixed(1)}}</b> ac | Linked: <b>${{lk}}</b>`;
}}
document.getElementById("search").addEventListener("input", render);
sel.addEventListener("change", render);
render();
map.fitBounds(bLayer.getBounds());
</script>
</body>
</html>"""
    with open(out_path, "w") as f:
        f.write(html)
    print(f"Wrote {out_path} ({os.path.getsize(out_path)//1024} KB)")


if __name__ == "__main__":
    build()
