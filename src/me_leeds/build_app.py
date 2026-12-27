"""Stage 9: build the Leeds plat-map digitizer viewer (output/leeds/viewer.html)."""
from __future__ import annotations
import json, os, shutil
from shapely.geometry import mapping
import config as C
import geo_utils as G


def build_geojson():
    src = os.path.join(C.OUTPUT_DIR, "parcels_joined.geojsonl")
    if not os.path.exists(src):
        src = os.path.join(C.OUTPUT_DIR, "parcels.geojsonl")
    feats = G.read_geojsonl(src)
    G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, "parcels_view.geojsonl"), ndigits=6)
    shutil.copy(C.COUSUB_GEO, os.path.join(C.OUTPUT_DIR, "leeds_boundary.geojson"))
    water = G.load_water_utm()
    if not water.is_empty:
        wg = G.to_geo(water)
        json.dump({"type": "FeatureCollection",
                   "features": [{"type": "Feature", "properties": {}, "geometry": mapping(wg)}]},
                  open(os.path.join(C.OUTPUT_DIR, "leeds_water.geojson"), "w"))
    nlinked = sum(1 for f in feats if f["properties"].get("tax_roll_match") not in (None, "unmatched"))
    return len(feats), nlinked


def build_html(n, nlinked):
    val = json.load(open(os.path.join(C.QA_DIR, "validation_report.json")))
    cc = val["containment_coverage"]
    tr = val.get("tax_roll_link", {})
    gr = val.get("georef", {})
    stats = {
        "n_parcels": n,
        "with_roll": nlinked,
        "linked_accts": tr.get("linked_accounts", 0),
        "mappable_accts": tr.get("roll_mappable_accounts", 0),
        "linked_val_pct": tr.get("linked_value_pct", 0),
        "tax_year": tr.get("tax_year", 2027),
        "containment": cc["containment_pct_inside_cousub"],
        "coverage_land": cc["coverage_pct_of_land"],
        "overlap_pairs": val["overlaps"]["overlapping_pairs_gt_1m2"],
        "median_chamfer_m": gr.get("median_chamfer_m"),
        "hit_30m": gr.get("mean_hit_30m_pct"),
        "lat": C.CENTROID_LATLON[0],
        "lon": C.CENTROID_LATLON[1],
    }
    html = VIEWER_HTML.replace("__STATS__", json.dumps(stats))
    with open(os.path.join(C.OUTPUT_DIR, "viewer.html"), "w") as f:
        f.write(html)


VIEWER_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Leeds, ME — Plat Map Digitizer</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html,body{margin:0;height:100%;font-family:system-ui,Arial,sans-serif}
  #map{position:absolute;inset:0}
  .panel{position:absolute;z-index:1000;background:rgba(255,255,255,.95);
    border-radius:8px;box-shadow:0 1px 6px rgba(0,0,0,.3);padding:10px 12px;font-size:13px}
  #info{top:10px;left:10px;max-width:340px}
  #info h2{margin:0 0 4px;font-size:15px}
  .kv{display:flex;justify-content:space-between;gap:12px}
  .kv b{font-variant-numeric:tabular-nums}
  button{font-size:12px;margin:2px 2px 0 0;padding:3px 7px;border:1px solid #aaa;
    border-radius:5px;background:#f6f6f6;cursor:pointer}
  button.active{background:#2b6cb0;color:#fff;border-color:#2b6cb0}
  .muted{color:#666;font-size:11px}
</style></head><body>
<div id="map"></div>
<div id="info" class="panel">
  <h2>Leeds, ME — Plat Digitizer (2026 Maps + FY27 Roll)</h2>
  <div class="muted">15 Sewall sheets (Map 15 = 1"=200' inset of Map 12), TIGER-anchored, joined with 2027 RE Tax Commitment Book</div>
  <div id="stats" style="margin-top:6px"></div>
  <div style="margin-top:8px">Color by:
    <button id="byMatch" class="active">roll linked</button>
    <button id="bySheet">sheet</button></div>
  <div id="hover" class="muted" style="margin-top:6px">hover a parcel…</div>
</div>
<script>
const STATS = __STATS__;
const map = L.map('map',{preferCanvas:true}).setView([STATS.lat,STATS.lon],12);
const osm = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'© OpenStreetMap'});
const sat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',{maxZoom:19,attribution:'Esri'});
osm.addTo(map);
L.control.layers({'OpenStreetMap':osm,'Satellite':sat},{},{collapsed:true}).addTo(map);
function hashColor(s){let h=0;for(const c of String(s))h=(h*37+c.charCodeAt(0))%360;return `hsl(${h},65%,55%)`;}
let mode='match', layer;
function style(f){const p=f.properties;
  const linked = p.tax_roll_match && p.tax_roll_match !== 'unmatched';
  const c = mode==='sheet'? hashColor(p.source_sheet||p.sheet) : (linked?'#2e9e3f':'#9aa0a6');
  return {color:c,weight:1,fillColor:c,fillOpacity:0.42};}
function fmtMoney(v){return v!=null ? '$'+Number(v).toLocaleString() : '—';}
function load(gj){
  layer=L.geoJSON(gj,{style,onEachFeature:(f,l)=>{const p=f.properties;
    l.on('mouseover',()=>{l.setStyle({weight:3,fillOpacity:.65});
      document.getElementById('hover').innerHTML=
        `<b>${p.parcelid||'(unlabeled)'}</b> <span class=muted>[${p.source_sheet||p.sheet}]</span><br>`+
        `${p.owner||'—'}<br>Value: ${fmtMoney(p.total_value)} · geom ${p.calcacres??p.area_acres_geom} ac / tax ${p.taxacres??'—'} ac`;});
    l.on('mouseout',()=>layer.resetStyle(l));
    l.bindPopup(`<b>${p.parcelid||'?'}</b> (${p.source_sheet||p.sheet})<br>`+
      `Owner: ${p.owner||'—'}<br>Situs: ${p.situs_addr||'—'}<br>`+
      `Total value: ${fmtMoney(p.total_value)}<br>Tax acres: ${p.taxacres??'—'} / Geom acres: ${p.calcacres??p.area_acres_geom}<br>`+
      `Match: ${p.tax_roll_match||'unmatched'}`);
  }}).addTo(map);
}
fetch('leeds_water.geojson').then(r=>r.json()).then(gj=>
  L.geoJSON(gj,{style:{color:'#4a90d9',weight:1,fillColor:'#a9d3f0',fillOpacity:.75}}).addTo(map)).catch(()=>{});
fetch('parcels_view.geojsonl').then(r=>r.text()).then(txt=>{
  const features=txt.split('\n').filter(l=>l.trim()).map(l=>JSON.parse(l));
  load({type:'FeatureCollection',features});
  try{map.fitBounds(layer.getBounds());}catch(e){}});
fetch('leeds_boundary.geojson').then(r=>r.json()).then(gj=>
  L.geoJSON(gj,{style:{color:'#d11',weight:3,fill:false,dashArray:'6 4'}}).addTo(map));
document.getElementById('byMatch').onclick=function(){mode='match';this.classList.add('active');bySheet.classList.remove('active');layer.setStyle(style);};
document.getElementById('bySheet').onclick=function(){mode='sheet';this.classList.add('active');byMatch.classList.remove('active');layer.setStyle(style);};
document.getElementById('stats').innerHTML=
  `<div class=kv><span>Parcels digitized</span><b>${STATS.n_parcels}</b></div>`+
  `<div class=kv><span>Linked accounts</span><b>${STATS.linked_accts}/${STATS.mappable_accts}</b></div>`+
  `<div class=kv><span>Linked value (${STATS.tax_year})</span><b>${STATS.linked_val_pct}%</b></div>`+
  `<div class=kv><span>Median TIGER chamfer</span><b>${STATS.median_chamfer_m} m (${STATS.hit_30m}% ≤30m)</b></div>`+
  `<div class=kv><span>Area inside town</span><b>${STATS.containment}%</b></div>`+
  `<div class=kv><span>Coverage of land</span><b>${STATS.coverage_land}%</b></div>`+
  `<div class=kv><span>Overlaps &gt;1 m²</span><b>${STATS.overlap_pairs}</b></div>`;
</script></body></html>"""


def main():
    n, nlinked = build_geojson()
    build_html(n, nlinked)
    print(f"Built viewer: output/leeds/viewer.html ({n} parcels, {nlinked} roll-linked)")


if __name__ == "__main__":
    main()
