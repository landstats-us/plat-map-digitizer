"""Build the Parsonsfield, ME plat-map digitizer viewer application.

Produces (in C.OUTPUT_DIR = project_root/output/parsonsfield/):
  parcels_view.geojsonl  - coordinate-thinned copy of parcels.geojsonl for fast
                           web rendering (coords rounded to ~6 decimals; tiny
                           slivers < 0.05 acre dropped)
  viewer.html            - a self-contained Leaflet web app (run via a local
                           static server; see the note in the HTML head)

The boundary (parsonsfield_boundary.geojson) and parcels (parcels.geojsonl)
already exist in C.OUTPUT_DIR; this module only derives the thinned view layer
and the viewer page. The headline QA metrics are read from validation_report.json
at build time and inlined into the HTML so the page is fully self-describing.

Parsonsfield uses FLAT imports — run this from the me_parsonsfield folder
(or via run_all.py, which puts this dir on the subprocess path).
"""
from __future__ import annotations
import json, os
import config as C
import geo_utils as G

# parcels smaller than this are render-only slivers (hatch fragments, fill
# crumbs); dropping them keeps the web layer light without losing real lots.
MIN_VIEW_ACRES = 0.05


def round_coords(geom, nd=6):
    """Round every coordinate in a (possibly nested) geometry in place."""
    def r(c):
        if isinstance(c[0], (int, float)):
            return [round(c[0], nd), round(c[1], nd)]
        return [r(x) for x in c]
    geom["coordinates"] = r(geom["coordinates"])
    return geom


def build_view():
    """Read parcels.geojsonl, thin it, and write parcels_view.geojsonl.

    Returns (n_kept, n_dropped, sheets) for the build summary.
    """
    features = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))
    kept, dropped = [], 0
    sheets = set()
    for f in features:
        # drop tiny slivers that only add weight to the web layer
        if float(f["properties"].get("area_acres_geom") or 0) < MIN_VIEW_ACRES:
            dropped += 1
            continue
        round_coords(f["geometry"], 6)
        sheets.add(f["properties"].get("sheet"))
        kept.append(f)
    # newline-delimited GeoJSON for the viewer (one Feature per line); coords are
    # already 6-dp, so keep write_geojsonl from re-expanding precision.
    G.write_geojsonl(kept, os.path.join(C.OUTPUT_DIR, "parcels_view.geojsonl"),
                     ndigits=6)
    return len(kept), dropped, sorted(s for s in sheets if s)


def load_stats(n_view):
    """Read validation_report.json and distil the headline metrics for the UI."""
    val = json.load(open(os.path.join(C.QA_DIR, "validation_report.json")))
    return {
        "n_parcels": val.get("n_parcels_clipped", n_view),
        "n_view": n_view,
        "coverage": val.get("coverage_pct"),
        "containment": val.get("containment_clipped_pct"),
        "overlap": val.get("overlap_pct"),
        "n_clipped": val.get("n_parcels_clipped"),
        "town_acres": val.get("cousub_area_acres"),
        "digitized_acres": val.get("digitized_area_acres_geodesic"),
    }


def build_html(stats, sheets):
    html = (VIEWER_HTML
            .replace("__STATS__", json.dumps(stats))
            .replace("__SHEETS__", json.dumps(sheets))
            .replace("__CENTER__", json.dumps(list(C.CENTROID_LATLON))))
    with open(os.path.join(C.OUTPUT_DIR, "viewer.html"), "w") as f:
        f.write(html)


# A self-contained single-file Leaflet viewer. Leaflet itself is pulled from the
# unpkg CDN (fine for a local viewer); all parcel/boundary data is fetched from
# the sibling files at runtime. The page MUST be served over http:// — browsers
# block fetch() under file://. See the comment in <head>.
VIEWER_HTML = r"""<!doctype html>
<!--
  Parsonsfield, ME plat-map digitizer viewer.
  This page fetch()es ./parcels_view.geojsonl and ./parsonsfield_boundary.geojson
  at runtime, so it CANNOT be opened directly as a file:// URL (browsers block
  cross-origin/local fetches). Serve the output dir over HTTP instead:

      cd output/parsonsfield && python3 -m http.server 8000
      # then open http://localhost:8000/viewer.html
-->
<html><head><meta charset="utf-8"><title>Parsonsfield, ME — Plat Map Digitizer</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html,body{margin:0;height:100%;font-family:system-ui,Arial,sans-serif}
  #map{position:absolute;top:0;left:0;right:0;bottom:0}
  .panel{position:absolute;z-index:1000;background:rgba(255,255,255,.95);
    border-radius:8px;box-shadow:0 1px 6px rgba(0,0,0,.3);padding:10px 12px;font-size:13px}
  #info{top:10px;left:10px;max-width:300px}
  #legend{bottom:18px;left:10px;max-width:300px}
  #info h2{margin:0 0 4px;font-size:15px}
  .kv{display:flex;justify-content:space-between;gap:12px}
  .kv b{font-variant-numeric:tabular-nums}
  .sw{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:6px;vertical-align:-1px}
  .muted{color:#666;font-size:11px}
</style></head><body>
<div id="map"></div>
<div id="info" class="panel">
  <h2>Parsonsfield, ME — Plat Digitizer</h2>
  <div class="muted">2025 tax maps → georeferenced parcels (Census cousub 56870 reference)</div>
  <div id="stats" style="margin-top:6px"></div>
  <div id="hover" class="muted" style="margin-top:6px">hover a parcel…</div>
</div>
<div id="legend" class="panel"></div>
<script>
const STATS  = __STATS__;     // headline QA metrics, inlined at build time
const SHEETS = __SHEETS__;    // tax-map sheet ids present in the data
const CENTER = __CENTER__;    // [lat, lon] town centroid

const map = L.map('map',{preferCanvas:true}).setView(CENTER,12);
const osm = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
  {maxZoom:19, attribution:'© OpenStreetMap'});
const sat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  {maxZoom:19, attribution:'Esri'});
osm.addTo(map);
L.control.layers({'OpenStreetMap':osm,'Satellite':sat},{},{collapsed:true}).addTo(map);

// stable per-sheet colour from a hash of the sheet id
function hashColor(s){let h=0;for(const c of String(s))h=(h*31+c.charCodeAt(0))%360;return `hsl(${h},65%,55%)`;}
const sheetColor=Object.fromEntries(SHEETS.map(s=>[s,hashColor(s)]));

function style(f){const c=sheetColor[f.properties.sheet]||'#888';
  return {color:c,weight:1,fillColor:c,fillOpacity:0.35};}

// helper: show '—' for null/undefined values in popups & hover text
function show(v){return (v===null||v===undefined||v==='')?'—':v;}

let layer;
function load(gj){
  layer=L.geoJSON(gj,{style,onEachFeature:(f,l)=>{
    const p=f.properties;
    l.on('mouseover',()=>{l.setStyle({weight:3,fillOpacity:.6});
      document.getElementById('hover').innerHTML=
        `<b>${show(p.lot_id||p.uid)}</b> <span class=muted>[${show(p.sheet)}]</span><br>`+
        `digitized: ${show(p.area_acres_geom)} ac`+
        (p.acreage_label?` · labeled: ${p.acreage_label} ac`:'');});
    l.on('mouseout',()=>{layer.resetStyle(l);});
    l.bindPopup(
      `<b>${show(p.uid)}</b><br>`+
      `Sheet: ${show(p.sheet)}<br>`+
      `Lot #: ${show(p.lot_id)}<br>`+
      `Labeled acreage: ${show(p.acreage_label)}<br>`+
      `Digitized area: ${show(p.area_acres_geom)} ac`);
  }}).addTo(map);
}

// parcels are newline-delimited GeoJSON (one Feature per line)
fetch('./parcels_view.geojsonl').then(r=>r.text()).then(txt=>{
  const features = txt.split('\n').filter(l=>l.trim()).map(l=>JSON.parse(l));
  load({type:'FeatureCollection',features});
  try{map.fitBounds(layer.getBounds());}catch(e){}
}).catch(e=>{document.getElementById('hover').textContent=
  'Could not load parcels — serve over http:// (python3 -m http.server).';});

// town (cousub) boundary on top, bold red outline
fetch('./parsonsfield_boundary.geojson').then(r=>r.json()).then(gj=>{
  L.geoJSON(gj,{style:{color:'#d11',weight:3,fill:false}}).addTo(map);
}).catch(e=>{});

// headline stats (read from the inlined validation report)
function pct(v){return (v===null||v===undefined)?'—':v+'%';}
function num(v){return (v===null||v===undefined)?'—':Number(v).toLocaleString();}
document.getElementById('stats').innerHTML=
  `<div class=kv><span>Parcels digitized</span><b>${num(STATS.n_parcels)}</b></div>`+
  `<div class=kv><span>Town coverage</span><b>${pct(STATS.coverage)}</b></div>`+
  `<div class=kv><span>Containment (clipped)</span><b>${pct(STATS.containment)}</b></div>`+
  `<div class=kv><span>Parcel overlap</span><b>${pct(STATS.overlap)}</b></div>`+
  `<div class=kv><span>Town area</span><b>${num(STATS.town_acres)} ac</b></div>`+
  `<div class=kv><span>Digitized area</span><b>${num(STATS.digitized_acres)} ac</b></div>`;

// legend: one swatch per sheet (compact, wraps within the panel)
function legend(){const el=document.getElementById('legend');
  el.innerHTML='<b>By sheet</b> <span class=muted>('+SHEETS.length+' tax-map sheets)</span><br>'+
    SHEETS.map(s=>`<span style="white-space:nowrap;margin-right:8px">`+
      `<span class=sw style="background:${sheetColor[s]}"></span>${s}</span>`).join('');}
legend();
</script></body></html>"""


def main():
    n_view, dropped, sheets = build_view()
    stats = load_stats(n_view)
    build_html(stats, sheets)
    out = C.OUTPUT_DIR
    print("Built Parsonsfield plat-map viewer:")
    print(f"  {os.path.join(out, 'parcels_view.geojsonl')}  "
          f"({n_view} parcels kept, {dropped} slivers <{MIN_VIEW_ACRES}ac dropped, "
          f"{len(sheets)} sheets)")
    print(f"  {os.path.join(out, 'viewer.html')}")
    print(f"  metrics: coverage {stats['coverage']}% · containment "
          f"{stats['containment']}% · overlap {stats['overlap']}% · "
          f"town {stats['town_acres']} ac · digitized {stats['digitized_acres']} ac")
    print("Run locally:  cd output/parsonsfield && python3 -m http.server 8000  "
          "then open http://localhost:8000/viewer.html")


if __name__ == "__main__":
    main()
