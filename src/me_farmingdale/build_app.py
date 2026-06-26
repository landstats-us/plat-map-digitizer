"""Stage 5: build the Farmingdale plat-map digitizer viewer.

Produces:
  output/farmingdale/parcels_view.geojsonl    - parcels (thinned coords)
  output/farmingdale/farmingdale_boundary.geojson - the cousub reference (WGS84)
  output/farmingdale/viewer.html               - a Leaflet web app (serve statically)
"""
from __future__ import annotations
import json, os, shutil
import config as C
import geo_utils as G


def build_geojson():
    feats = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, "parcels_view.geojsonl"), ndigits=6)
    shutil.copy(C.COUSUB_GEO, os.path.join(C.OUTPUT_DIR, "farmingdale_boundary.geojson"))
    return len(feats)


def build_html(n):
    val = json.load(open(os.path.join(C.QA_DIR, "validation_report.json")))
    geo = val["georeferenced"]; fit = val["global_fit"]; cap = val["capture"]
    stats = {"n_parcels": n, "capture_pct": cap.get("capture_pct"),
             "n_labels": cap.get("n_labels"),
             "containment": geo["containment_pct_inside_cousub"],
             "coverage": geo["town_coverage_pct"],
             "overlap_ac": val["overlaps"]["overlap_acres"],
             "median_m": fit["median_m"], "rms_m": fit["rms_m"],
             "in_town_ac": geo["digitized_in_town_acres"],
             "cousub_ac": geo["cousub_geodesic_acres"],
             "lat": C.CENTROID_LATLON[0], "lon": C.CENTROID_LATLON[1]}
    html = VIEWER_HTML.replace("__STATS__", json.dumps(stats))
    with open(os.path.join(C.OUTPUT_DIR, "viewer.html"), "w") as f:
        f.write(html)


VIEWER_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Farmingdale, ME — Plat Map Digitizer</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html,body{margin:0;height:100%;font-family:system-ui,Arial,sans-serif}
  #map{position:absolute;inset:0}
  .panel{position:absolute;z-index:1000;background:rgba(255,255,255,.95);
    border-radius:8px;box-shadow:0 1px 6px rgba(0,0,0,.3);padding:10px 12px;font-size:13px}
  #info{top:10px;left:10px;max-width:300px}
  #legend{bottom:18px;left:10px}
  #info h2{margin:0 0 4px;font-size:15px}
  .kv{display:flex;justify-content:space-between;gap:12px}
  .kv b{font-variant-numeric:tabular-nums}
  .muted{color:#666;font-size:11px}
  button{font-size:12px;margin:2px 2px 0 0;padding:3px 7px;border:1px solid #aaa;
    border-radius:5px;background:#f6f6f6;cursor:pointer}
  button.active{background:#2b6cb0;color:#fff;border-color:#2b6cb0}
</style></head><body>
<div id="map"></div>
<div id="info" class="panel">
  <h2>Farmingdale, ME — Plat Digitizer</h2>
  <div class="muted">2024 tax maps (vector) → georeferenced parcels · Census cousub 24670 reference</div>
  <div id="stats" style="margin-top:6px"></div>
  <div style="margin-top:8px">Color by:
    <button id="bySheet" class="active">sheet</button>
    <button id="byLot">has lot #</button></div>
  <div id="hover" class="muted" style="margin-top:6px">hover a parcel…</div>
</div>
<div id="legend" class="panel"></div>
<script>
const STATS = __STATS__;
const map = L.map('map',{preferCanvas:true}).setView([STATS.lat,STATS.lon],13);
const osm = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'© OpenStreetMap'});
const sat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',{maxZoom:19,attribution:'Esri'});
osm.addTo(map);
L.control.layers({'OpenStreetMap':osm,'Satellite':sat},{},{collapsed:true}).addTo(map);
function hashColor(s){let h=0;for(const c of s)h=(h*37+c.charCodeAt(0))%360;return `hsl(${h},65%,55%)`;}
let mode='sheet', layer;
function style(f){const p=f.properties;
  const c = mode==='sheet'? hashColor(p.sheet) : (p.lot_id? '#2e9e3f':'#9aa0a6');
  return {color:c,weight:1,fillColor:c,fillOpacity:0.4};}
function load(gj){
  layer=L.geoJSON(gj,{style,onEachFeature:(f,l)=>{const p=f.properties;
    l.on('mouseover',()=>{l.setStyle({weight:3,fillOpacity:.6});
      document.getElementById('hover').innerHTML=
        `<b>Lot ${p.lot_id||'(none)'}</b> <span class=muted>[${p.sheet}]</span><br>`+
        `digitized: ${p.area_acres_geom} ac (geodesic)`;});
    l.on('mouseout',()=>layer.resetStyle(l));
    l.bindPopup(`<b>Lot ${p.lot_id||'?'}</b><br>Sheet: ${p.sheet}<br>`+
      `Digitized: ${p.area_acres_geom} ac (geodesic)<br>Map-scale: ${p.area_acres_scale} ac`);
  }}).addTo(map);
}
fetch('parcels_view.geojsonl').then(r=>r.text()).then(txt=>{
  const features=txt.split('\n').filter(l=>l.trim()).map(l=>JSON.parse(l));
  load({type:'FeatureCollection',features});
  try{map.fitBounds(layer.getBounds());}catch(e){}});
fetch('farmingdale_boundary.geojson').then(r=>r.json()).then(gj=>
  L.geoJSON(gj,{style:{color:'#d11',weight:3,fill:false,dashArray:'6 4'}}).addTo(map));
document.getElementById('bySheet').onclick=function(){mode='sheet';this.classList.add('active');byLot.classList.remove('active');layer.setStyle(style);legend();};
document.getElementById('byLot').onclick=function(){mode='lot';this.classList.add('active');bySheet.classList.remove('active');layer.setStyle(style);legend();};
document.getElementById('stats').innerHTML=
  `<div class=kv><span>Parcels digitized</span><b>${STATS.n_parcels}</b></div>`+
  `<div class=kv><span>Parcel capture (of lot labels)</span><b>${STATS.capture_pct}%</b></div>`+
  `<div class=kv><span>Town-line fit median</span><b>${STATS.median_m} m</b></div>`+
  `<div class=kv><span>Area inside town</span><b>${STATS.containment}%</b></div>`+
  `<div class=kv><span>Town coverage</span><b>${STATS.coverage}%</b></div>`+
  `<div class=kv><span>Overlap</span><b>${STATS.overlap_ac} ac</b></div>`;
function legend(){const el=document.getElementById('legend');
  if(mode==='lot'){el.innerHTML='<b>Lot label</b><br>'+
    '<span style="color:#2e9e3f">■</span> has OCR lot #<br><span style="color:#9aa0a6">■</span> none';}
  else{el.innerHTML='<b>By home sheet</b><br><span class=muted>33 sheets · 1"=200\' inland, 1"=100\' village</span>';}}
legend();
</script></body></html>"""


def main():
    n = build_geojson()
    build_html(n)
    print(f"Built viewer: output/farmingdale/viewer.html ({n} parcels)")
    print("Serve: cd output/farmingdale && python3 -m http.server 8000 -> http://localhost:8000/viewer.html")


if __name__ == "__main__":
    main()
