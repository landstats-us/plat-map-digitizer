"""Stage 8: build the Temple plat-map digitizer viewer.

Produces:
  output/temple/parcels_view.geojsonl   - parcels (thinned coords) for the web app
  output/temple/temple_boundary.geojson - the cousub reference (WGS84)
  output/temple/temple_water.geojson    - in-town water (WGS84), shown as a mask
  output/temple/viewer.html             - a Leaflet web app (serve statically)
"""
from __future__ import annotations
import json, os, shutil
from shapely.geometry import mapping
import config as C
import geo_utils as G


def build_geojson():
    feats = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, "parcels_view.geojsonl"), ndigits=6)
    shutil.copy(C.COUSUB_GEO, os.path.join(C.OUTPUT_DIR, "temple_boundary.geojson"))
    water = G.load_water_utm()
    if not water.is_empty:
        wg = G.to_geo(water)
        json.dump({"type": "FeatureCollection",
                   "features": [{"type": "Feature", "properties": {}, "geometry": mapping(wg)}]},
                  open(os.path.join(C.OUTPUT_DIR, "temple_water.geojson"), "w"))
    nlot = sum(1 for f in feats if f["properties"].get("lot_id"))
    nac = sum(1 for f in feats if f["properties"].get("acreage_label"))
    return len(feats), nlot, nac


def build_html(n, nlot, nac):
    val = json.load(open(os.path.join(C.QA_DIR, "validation_report.json")))
    cc = val["containment_coverage"]; fit = val.get("global_fit", {})
    ar = val.get("area_reconciliation", {}); dim = val.get("dimension_reconciliation", {})
    stats = {"n_parcels": n, "with_lot": nlot, "with_ac": nac,
             "containment": cc["containment_pct_inside_cousub"],
             "coverage_land": cc["coverage_pct_of_land"],
             "coverage_cousub": cc["coverage_pct_of_cousub"],
             "overlap_ac": val["overlaps"]["overlap_acres"],
             "phi": fit.get("phi_deg"),
             "area_ratio": ar.get("median_ratio"), "area_n": ar.get("n", 0),
             "dim_ratio": dim.get("median_ratio"), "dim_n": dim.get("n", 0),
             "land_ac": cc["land_ALAND_acres"], "water_ac": cc["water_AWATER_acres"],
             "town_ac": cc["cousub_geodesic_acres"],
             "lat": C.CENTROID_LATLON[0], "lon": C.CENTROID_LATLON[1]}
    html = VIEWER_HTML.replace("__STATS__", json.dumps(stats))
    with open(os.path.join(C.OUTPUT_DIR, "viewer.html"), "w") as f:
        f.write(html)


VIEWER_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Temple, ME — Plat Map Digitizer</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html,body{margin:0;height:100%;font-family:system-ui,Arial,sans-serif}
  #map{position:absolute;inset:0}
  .panel{position:absolute;z-index:1000;background:rgba(255,255,255,.95);
    border-radius:8px;box-shadow:0 1px 6px rgba(0,0,0,.3);padding:10px 12px;font-size:13px}
  #info{top:10px;left:10px;max-width:330px}
  #legend{bottom:18px;left:10px}
  #info h2{margin:0 0 4px;font-size:15px}
  .kv{display:flex;justify-content:space-between;gap:12px}
  .kv b{font-variant-numeric:tabular-nums}
  .sw{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:6px;vertical-align:-1px}
  button{font-size:12px;margin:2px 2px 0 0;padding:3px 7px;border:1px solid #aaa;
    border-radius:5px;background:#f6f6f6;cursor:pointer}
  button.active{background:#2b6cb0;color:#fff;border-color:#2b6cb0}
  .muted{color:#666;font-size:11px}
</style></head><body>
<div id="map"></div>
<div id="info" class="panel">
  <h2>Temple, ME — Plat Digitizer</h2>
  <div class="muted">Acme Engineering 1976 / R. Mitchell &amp; Assoc. tax maps (raster, 9 rural sheets, 3×3 grid) → georeferenced parcels · Census cousub 75980 · areas geodesic (GRS80)</div>
  <div id="stats" style="margin-top:6px"></div>
  <div style="margin-top:8px">Color by:
    <button id="byMap" class="active">map sheet</button>
    <button id="byLot">lot labeled</button></div>
  <div id="hover" class="muted" style="margin-top:6px">hover a parcel…</div>
</div>
<div id="legend" class="panel"></div>
<script>
const STATS = __STATS__;
const map = L.map('map',{preferCanvas:true}).setView([STATS.lat,STATS.lon],12);
const osm = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'© OpenStreetMap'});
const sat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',{maxZoom:19,attribution:'Esri'});
osm.addTo(map);
L.control.layers({'OpenStreetMap':osm,'Satellite':sat},{},{collapsed:true}).addTo(map);
function hashColor(s){let h=0;for(const c of String(s))h=(h*53+c.charCodeAt(0))%360;return `hsl(${h},65%,55%)`;}
let mode='map', layer;
function style(f){const p=f.properties;
  const c = mode==='map'? hashColor(p.map) : (p.lot_id?'#2e9e3f':'#9aa0a6');
  return {color:c,weight:1,fillColor:c,fillOpacity:0.38};}
function load(gj){
  layer=L.geoJSON(gj,{style,onEachFeature:(f,l)=>{const p=f.properties;
    l.on('mouseover',()=>{l.setStyle({weight:3,fillOpacity:.6});
      document.getElementById('hover').innerHTML=
        `<b>Lot ${p.lot_id||'(unlabeled)'}</b> <span class=muted>[map ${p.map}]</span><br>`+
        `digitized: ${p.area_acres_geom} ac` + (p.acreage_label?` · printed: ${p.acreage_label} ac`:'');});
    l.on('mouseout',()=>layer.resetStyle(l));
    l.bindPopup(`<b>Map ${p.map}, Lot ${p.lot_id||'?'}</b><br>`+
      `Digitized area (geodesic): ${p.area_acres_geom} ac<br>`+
      (p.acreage_label?`Printed acreage: ${p.acreage_label} ac<br>`:'')+
      `Map-scale area: ${p.area_acres_scale} ac`);
  }}).addTo(map);
}
fetch('temple_water.geojson').then(r=>r.json()).then(gj=>
  L.geoJSON(gj,{style:{color:'#4a90d9',weight:1,fillColor:'#a9d3f0',fillOpacity:.75}}).addTo(map)).catch(()=>{});
fetch('parcels_view.geojsonl').then(r=>r.text()).then(txt=>{
  const features=txt.split('\n').filter(l=>l.trim()).map(l=>JSON.parse(l));
  load({type:'FeatureCollection',features});
  try{map.fitBounds(layer.getBounds());}catch(e){}});
fetch('temple_boundary.geojson').then(r=>r.json()).then(gj=>
  L.geoJSON(gj,{style:{color:'#d11',weight:3,fill:false,dashArray:'6 4'}}).addTo(map));
document.getElementById('byMap').onclick=function(){mode='map';this.classList.add('active');byLot.classList.remove('active');layer.setStyle(style);legend();};
document.getElementById('byLot').onclick=function(){mode='lot';this.classList.add('active');byMap.classList.remove('active');layer.setStyle(style);legend();};
document.getElementById('stats').innerHTML=
  `<div class=kv><span>Parcels digitized</span><b>${STATS.n_parcels}</b></div>`+
  `<div class=kv><span>With OCR lot id / acreage</span><b>${STATS.with_lot} / ${STATS.with_ac}</b></div>`+
  `<div class=kv><span>Grid orientation φ</span><b>${STATS.phi}°</b></div>`+
  `<div class=kv><span>Area check (digit/printed)</span><b>${STATS.area_ratio??'—'} (n=${STATS.area_n})</b></div>`+
  `<div class=kv><span>Dimension check ratio</span><b>${STATS.dim_ratio??'—'} (n=${STATS.dim_n})</b></div>`+
  `<div class=kv><span>Area inside town</span><b>${STATS.containment}%</b></div>`+
  `<div class=kv><span>Coverage of land</span><b>${STATS.coverage_land}%</b></div>`+
  `<div class=kv><span>Overlap</span><b>${STATS.overlap_ac} ac</b></div>`+
  `<div class=kv muted><span>Town (geodesic)</span><b>${STATS.town_ac} ac</b></div>`;
function legend(){const el=document.getElementById('legend');
  if(mode==='lot'){el.innerHTML='<b>Lot label</b><br>'+
    `<span class=sw style="background:#2e9e3f"></span>has OCR lot id<br>`+
    `<span class=sw style="background:#9aa0a6"></span>unlabeled`;}
  else{el.innerHTML='<b>By home map sheet</b> (9 rural sheets R1–R9)<br>'+
    `<span class=sw style="background:#a9d3f0"></span>water (not parcelled)`;}}
legend();
</script></body></html>"""


def main():
    n, nlot, nac = build_geojson()
    build_html(n, nlot, nac)
    print(f"Built viewer: output/temple/viewer.html  ({n} parcels, {nlot} lot id, {nac} acreage)")
    print("Serve:  cd output/temple && python3 -m http.server 8000  ->  http://localhost:8000/viewer.html")


if __name__ == "__main__":
    main()
