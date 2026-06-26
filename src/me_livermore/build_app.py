"""Stage 9: build the Livermore plat-map digitizer viewer.

Produces:
  output/livermore/parcels_view.geojsonl     - parcels + a 'qflag' area-check field
  output/livermore/livermore_boundary.geojson  - the cousub reference (WGS84)
  output/livermore/viewer.html               - a Leaflet web app (serve statically)
"""
from __future__ import annotations
import json, os
import config as C
import geo_utils as G


def qflag(p):
    lab = p.get("acreage_label")
    if not lab or float(lab) <= 0:
        return "unlabeled"
    ratio = float(p.get("area_acres_scale") or p["area_acres_geom"]) / float(lab)
    if 0.75 <= ratio <= 1.25:
        return "ok"
    return "under" if ratio < 0.75 else "over"


def build_geojson():
    feats = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    flags = {}
    for f in feats:
        p = f["properties"]
        p["qflag"] = qflag(p); flags[p["qflag"]] = flags.get(p["qflag"], 0) + 1
        if p.get("acreage_label"):
            p["ratio"] = round(float(p.get("area_acres_scale") or p["area_acres_geom"]) / float(p["acreage_label"]), 2)
    G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, "parcels_view.geojsonl"), ndigits=6)
    # livermore_boundary.geojson is written by clip.py (the exact polygon parcels were cut to)
    if not os.path.exists(os.path.join(C.OUTPUT_DIR, "livermore_boundary.geojson")):
        import shutil
        shutil.copy(C.COUSUB_GEO, os.path.join(C.OUTPUT_DIR, "livermore_boundary.geojson"))
    return len(feats), flags


def build_html(n, flags):
    val = json.load(open(os.path.join(C.QA_DIR, "validation_report.json")))
    ar = val.get("area_reconciliation", {}); geo = val["georeferenced"]; fit = val.get("global_fit", {})
    stats = {"n_parcels": n, "with_acreage": ar.get("n", 0), "median_ratio": ar.get("median_ratio"),
             "median_abs_pct_err": ar.get("median_abs_pct_err"), "pct_within_25": ar.get("pct_within_25"),
             "containment": geo["containment_pct_inside_cousub"],
             "coverage": geo["town_coverage_pct_of_cousub"],
             "coverage_land": geo.get("town_coverage_pct_of_land"),
             "overlap_ac": val["overlaps"]["overlap_acres"],
             "rms_m": fit.get("rms_m"), "rotation_deg": fit.get("theta_deg"),
             "flags": flags, "lat": C.CENTROID_LATLON[0], "lon": C.CENTROID_LATLON[1]}
    html = VIEWER_HTML.replace("__STATS__", json.dumps(stats))
    with open(os.path.join(C.OUTPUT_DIR, "viewer.html"), "w") as f:
        f.write(html)


VIEWER_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Livermore, ME — Plat Map Digitizer</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html,body{margin:0;height:100%;font-family:system-ui,Arial,sans-serif}
  #map{position:absolute;inset:0}
  .panel{position:absolute;z-index:1000;background:rgba(255,255,255,.95);
    border-radius:8px;box-shadow:0 1px 6px rgba(0,0,0,.3);padding:10px 12px;font-size:13px}
  #info{top:10px;left:10px;max-width:310px}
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
  <h2>Livermore, ME — Plat Digitizer</h2>
  <div class="muted">2025 O'Donnell tax maps (raster) → georeferenced parcels · Census cousub 40665 reference</div>
  <div id="stats" style="margin-top:6px"></div>
  <div style="margin-top:8px">Color by:
    <button id="bySheet" class="active">sheet</button>
    <button id="byQual">area check</button></div>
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
function hashColor(s){let h=0;for(const c of s)h=(h*37+c.charCodeAt(0))%360;return `hsl(${h},65%,55%)`;}
const qualColor={ok:'#2e9e3f',under:'#e8a33d',over:'#c0392b',unlabeled:'#9aa0a6'};
let mode='sheet', layer;
function style(f){const p=f.properties;
  const c = mode==='sheet'? hashColor(p.sheet) : qualColor[p.qflag];
  return {color:c,weight:1,fillColor:c,fillOpacity:0.35};}
function load(gj){
  layer=L.geoJSON(gj,{style,onEachFeature:(f,l)=>{const p=f.properties;
    l.on('mouseover',()=>{l.setStyle({weight:3,fillOpacity:.6});
      document.getElementById('hover').innerHTML=
        `<b>Lot ${p.lot_id||'(none)'}</b> <span class=muted>[${p.sheet}]</span><br>`+
        `labeled: ${p.acreage_label??'—'} ac · digitized: ${p.area_acres_scale??p.area_acres_geom} ac`+(p.ratio?` · ratio ${p.ratio}`:'');});
    l.on('mouseout',()=>layer.resetStyle(l));
    l.bindPopup(`<b>Lot ${p.lot_id||'?'}</b><br>Home sheet: ${p.sheet}<br>`+
      `Labeled: ${p.acreage_label??'—'} ac<br>Digitized (geodesic): ${p.area_acres_geom} ac<br>`+
      `Map-scale area: ${p.area_acres_scale} ac<br>Area check: ${p.qflag}${p.ratio?` (${p.ratio}×)`:''}`);
  }}).addTo(map);
}
fetch('parcels_view.geojsonl').then(r=>r.text()).then(txt=>{
  const features=txt.split('\n').filter(l=>l.trim()).map(l=>JSON.parse(l));
  load({type:'FeatureCollection',features});
  try{map.fitBounds(layer.getBounds());}catch(e){}});
fetch('livermore_boundary.geojson').then(r=>r.json()).then(gj=>
  L.geoJSON(gj,{style:{color:'#d11',weight:3,fill:false,dashArray:'6 4'}}).addTo(map));
document.getElementById('bySheet').onclick=function(){mode='sheet';this.classList.add('active');byQual.classList.remove('active');layer.setStyle(style);legend();};
document.getElementById('byQual').onclick=function(){mode='qual';this.classList.add('active');bySheet.classList.remove('active');layer.setStyle(style);legend();};
document.getElementById('stats').innerHTML=
  `<div class=kv><span>Parcels digitized</span><b>${STATS.n_parcels}</b></div>`+
  `<div class=kv><span>Town-line fit RMS</span><b>${STATS.rms_m} m</b></div>`+
  `<div class=kv><span>Area-check median err</span><b>${STATS.median_abs_pct_err}%</b></div>`+
  `<div class=kv><span>Within ±25% of label</span><b>${STATS.pct_within_25}%</b></div>`+
  `<div class=kv><span>Area inside town</span><b>${STATS.containment}%</b></div>`+
  `<div class=kv><span>Town coverage</span><b>${STATS.coverage}%</b></div>`+
  `<div class=kv><span>Land coverage</span><b>${STATS.coverage_land}%</b></div>`;
function legend(){const el=document.getElementById('legend');
  if(mode==='qual'){el.innerHTML='<b>Area check</b> (digitized vs labeled)<br>'+
    Object.entries({ok:'within ±25%',under:'under <0.75×',over:'over >1.25×',unlabeled:'no acreage label'})
    .map(([k,v])=>`<span class=sw style="background:${qualColor[k]}"></span>${v} (${STATS.flags[k]||0})`).join('<br>');}
  else{el.innerHTML='<b>By home sheet</b><br><span class=muted>14 rural (R, 1"=500\') + 28 urban (U, 1"=100\')</span>';}}
legend();
</script></body></html>"""


def main():
    n, flags = build_geojson()
    build_html(n, flags)
    print(f"Built viewer: output/livermore/viewer.html  ({n} parcels, flags={flags})")
    print("Serve:  cd output/livermore && python3 -m http.server 8000  ->  http://localhost:8000/viewer.html")


if __name__ == "__main__":
    main()
