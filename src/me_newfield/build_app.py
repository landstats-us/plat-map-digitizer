"""Stage 9: build the Newfield plat-map digitizer viewer.

Produces:
  output/newfield/parcels_view.geojsonl   - thinned parcels + a 'qflag' quality
                                             field (ok/under/over/unlabeled) for styling
  output/newfield/newfield_boundary.geojson - the cousub reference boundary (WGS84)
  output/newfield/viewer.html              - a Leaflet web app (run via static server)
"""
from __future__ import annotations
import json, os, shutil
import config as C
import geo_utils as G


def round_coords(geom, nd=6):
    def r(c):
        if isinstance(c[0], (int, float)):
            return [round(c[0], nd), round(c[1], nd)]
        return [r(x) for x in c]
    geom["coordinates"] = r(geom["coordinates"])
    return geom


def qflag(p):
    lab = p.get("acreage_label")
    if not lab:
        return "unlabeled"
    lab = float(lab); sc = float(p.get("area_acres_scale") or 0)
    if lab <= 0 or sc <= 0:
        return "unlabeled"
    ratio = sc / lab
    if 0.75 <= ratio <= 1.25:
        return "ok"
    return "under" if ratio < 0.75 else "over"


def build_geojson():
    features = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    for f in features:
        round_coords(f["geometry"])
        p = f["properties"]
        p["qflag"] = qflag(p)
        if p.get("acreage_label") and p.get("area_acres_scale"):
            p["ratio"] = round(float(p["area_acres_scale"]) / float(p["acreage_label"]), 2)
    G.write_geojsonl(features, os.path.join(C.OUTPUT_DIR, "parcels_view.geojsonl"))
    shutil.copy(C.COUSUB_GEO, os.path.join(C.OUTPUT_DIR, "newfield_boundary.geojson"))
    flags = {}
    for f in features:
        q = f["properties"]["qflag"]; flags[q] = flags.get(q, 0) + 1
    return len(features), flags


def build_html(n, flags):
    val = json.load(open(os.path.join(C.QA_DIR, "validation_report.json")))
    ar = val["area_reconciliation"]; geo = val["georeferenced"]
    stats = {"n_parcels": n, "with_acreage": ar["n"], "median_ratio": ar["median_ratio"],
             "median_abs_pct_err": ar["median_abs_pct_err"], "pct_within_25": ar["pct_within_25"],
             "containment": geo["containment_pct_inside_cousub"], "coverage": geo["town_coverage_pct"],
             "rms_m": val["global_fit"]["rms_m"], "rotation": val["global_fit"]["rotation_deg"],
             "cousub_acres": geo["cousub_geodesic_acres"], "in_town_acres": geo["digitized_in_town_acres"],
             "flags": flags, "centroid": list(C.CENTROID_LATLON)}
    html = VIEWER_HTML.replace("__STATS__", json.dumps(stats))
    with open(os.path.join(C.OUTPUT_DIR, "viewer.html"), "w") as f:
        f.write(html)


VIEWER_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Newfield, ME — Plat Map Digitizer</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html,body{margin:0;height:100%;font-family:system-ui,Arial,sans-serif}
  #map{position:absolute;top:0;left:0;right:0;bottom:0}
  .panel{position:absolute;z-index:1000;background:rgba(255,255,255,.95);
    border-radius:8px;box-shadow:0 1px 6px rgba(0,0,0,.3);padding:10px 12px;font-size:13px}
  #info{top:10px;left:10px;max-width:290px}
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
  <h2>Newfield, ME — Plat Digitizer</h2>
  <div class="muted">O'Donnell &amp; Assoc. 1977 tax maps → georeferenced parcels (Census cousub 48750 reference)</div>
  <div id="stats" style="margin-top:6px"></div>
  <div style="margin-top:8px">Color by:
    <button id="bySheet" class="active">sheet</button>
    <button id="byQual">area check</button>
  </div>
  <div id="hover" class="muted" style="margin-top:6px">hover a parcel…</div>
</div>
<div id="legend" class="panel"></div>
<script>
const STATS = __STATS__;
const map = L.map('map',{preferCanvas:true}).setView(STATS.centroid,12);
const osm = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
  {maxZoom:19, attribution:'© OpenStreetMap'});
const sat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  {maxZoom:19, attribution:'Esri'});
osm.addTo(map);
L.control.layers({'OpenStreetMap':osm,'Satellite':sat},{},{collapsed:true}).addTo(map);

function hashColor(s){let h=0;for(const c of s)h=(h*31+c.charCodeAt(0))%360;return `hsl(${h},65%,55%)`;}
const qualColor={ok:'#2e9e3f',under:'#e8a33d',over:'#c0392b',unlabeled:'#9aa0a6'};
let mode='sheet';
function style(f){const p=f.properties;
  const c = mode==='sheet'? hashColor(p.sheet||'x') : qualColor[p.qflag];
  return {color:c,weight:1,fillColor:c,fillOpacity:0.4};}

let layer;
function load(gj){
  layer=L.geoJSON(gj,{style,onEachFeature:(f,l)=>{
    const p=f.properties;
    l.on('mouseover',()=>{l.setStyle({weight:3,fillOpacity:.65});
      document.getElementById('hover').innerHTML=
        `<b>Lot ${p.lot_id||'(no #)'}</b> <span class=muted>[${p.sheet}]</span><br>`+
        `labeled: ${p.acreage_label??'—'} ac · digitized: ${p.area_acres_geom} ac`+
        (p.ratio?` · ratio ${p.ratio}×`:'');});
    l.on('mouseout',()=>{layer.resetStyle(l);});
    l.bindPopup(`<b>Lot ${p.lot_id||'?'}</b><br>Sheet: ${p.sheet}<br>`+
      `Labeled: ${p.acreage_label??'—'} ac<br>Digitized (map-scale): ${p.area_acres_scale} ac<br>`+
      `Digitized (geodesic): ${p.area_acres_geom} ac<br>Area check: ${p.qflag}${p.ratio?` (${p.ratio}×)`:''}`);
  }}).addTo(map);
}
fetch('parcels_view.geojsonl').then(r=>r.text()).then(txt=>{
  const features = txt.split('\n').filter(l=>l.trim()).map(l=>JSON.parse(l));
  load({type:'FeatureCollection',features});
  try{map.fitBounds(layer.getBounds());}catch(e){}});
fetch('newfield_boundary.geojson').then(r=>r.json()).then(gj=>{
  L.geoJSON(gj,{style:{color:'#d11',weight:3,fill:false,dashArray:'6 4'}}).addTo(map);});

function redraw(){if(layer){layer.setStyle(style);}}
document.getElementById('bySheet').onclick=function(){mode='sheet';this.classList.add('active');
  byQual.classList.remove('active');redraw();legend();};
document.getElementById('byQual').onclick=function(){mode='qual';this.classList.add('active');
  bySheet.classList.remove('active');redraw();legend();};

document.getElementById('stats').innerHTML=
  `<div class=kv><span>Parcels digitized</span><b>${STATS.n_parcels}</b></div>`+
  `<div class=kv><span>Global fit RMS (vs cousub)</span><b>${STATS.rms_m} m</b></div>`+
  `<div class=kv><span>Map rotation vs UTM</span><b>${STATS.rotation}°</b></div>`+
  `<div class=kv><span>Area-check median err</span><b>${STATS.median_abs_pct_err}%</b></div>`+
  `<div class=kv><span>Within ±25% of label</span><b>${STATS.pct_within_25}%</b></div>`+
  `<div class=kv><span>Area inside town</span><b>${STATS.containment}%</b></div>`+
  `<div class=kv><span>Town coverage</span><b>${STATS.coverage}%</b></div>`;

function legend(){const el=document.getElementById('legend');
  if(mode==='qual'){el.innerHTML='<b>Area check</b> (digitized vs labeled acreage)<br>'+
    Object.entries({ok:'within ±25%',under:'under-traced <0.75×',over:'over >1.25× / merged',unlabeled:'no acreage label'})
    .map(([k,v])=>`<span class=sw style="background:${qualColor[k]}"></span>${v} (${STATS.flags[k]||0})`).join('<br>');}
  else{el.innerHTML='<b>By sheet</b> — Maps 1–63<br><span class=muted>63 tax-map sheets, 1"=200\' (orig.)</span>';}}
legend();
</script></body></html>"""


if __name__ == "__main__":
    n, flags = build_geojson()
    build_html(n, flags)
    print(f"Built viewer: output/newfield/viewer.html  ({n} parcels, flags={flags})")
    print("Run locally:  cd output/newfield && python3 -m http.server 8000  -> http://localhost:8000/viewer.html")
