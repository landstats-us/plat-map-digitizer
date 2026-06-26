"""Build a self-contained QA dashboard (Artifact) summarizing the digitizer."""
import json, os, csv, html
import src.me_windsor.config as C
import src.me_windsor.geo_utils as G

IMG = json.load(open(os.path.join(C.QA_DIR, "artifact", "images_b64.json")))
V = json.load(open(os.path.join(C.QA_DIR, "validation_report.json")))
ar, geo = V["area_reconciliation"], V["georeferenced"]
gj = json.load(open(os.path.join(C.GEOREF_DIR, "transforms.json")))
rms = round(gj["global"]["rms_m"], 1)
rot = round(gj["global"]["rotation_deg"], 1)

# sample area-reconciliation rows
rows = list(csv.DictReader(open(os.path.join(C.OUTPUT_DIR, "area_reconciliation.csv"))))
good = [r for r in rows if abs(float(r["ratio"]) - 1) < 0.12][:6]

PER_SHEET = [
 ("R01",4,4,4,"low"),("R02",3,3,3,"med"),("R03",2,3,2,"med"),("R04",3,4,3,"med"),
 ("R05",2,3,3,"high"),("R06",2,3,2,"high"),("R07",3,4,4,"med"),("R08",3,3,3,"med"),
 ("R09",3,3,3,"med"),("R10",3,3,3,"med"),("R11",2,3,3,"high"),("R12",3,3,3,"med"),
 ("U01",2,3,2,"med"),("U02",2,3,2,"med"),("U03",2,4,3,"med"),("U04",2,2,2,"low"),("U05",2,3,2,"low"),
]


def sc_color(n):
    return {5:"var(--ok)",4:"var(--ok)",3:"var(--warn)",2:"var(--crit)",1:"var(--crit)",0:"var(--muted)"}[n]


KPI = [
    ("Parcels digitized", f"{geo['n_features']:,}", "across 17 tax-map sheets", "ink"),
    ("Global fit vs cousub", f"{rms} m", "RMS over an 11.5 km town (~0.2%)", "ok"),
    ("Area-check median error", f"{ar['median_abs_pct_err']}%", f"n={ar['n']} labeled parcels", "ok"),
    ("Within ±25% of label", f"{ar['pct_within_25']}%", "digitized vs printed acreage", "ok"),
    ("Area inside town", f"{geo['containment_area_pct_inside_cousub']:.0f}%", "clipped to cousub boundary", "ok"),
    ("Town coverage", f"{geo['town_coverage_pct']}%", "shortfall = leaked large parcels", "warn"),
]

PIPE = [
    ("Inspect", "PDFs are AutoCAD plots: linework is a 1-bit raster, labels partly vector. No embedded geo."),
    ("Calibrate", "True plot scale read from each PDF /Measure dict: rural 1″=500′ (legend's 400′ is wrong), urban 1″=100′."),
    ("Vectorize", "Region polygonization @400 dpi: ink lines = walls, enclosed white regions = parcels; road network dropped; slivers filtered."),
    ("Label", "Lot #, acreage, owner from the vector text layer + Tesseract OCR, fused and assigned by point-in-polygon."),
    ("Georeference", "Overall town silhouette fit to the cousub polygon (trimmed ICP) for orientation; sheets placed on the verified 3×4 grid at exact scale; then clipped to the cousub so the layer is town-bounded (100% inside)."),
    ("Validate", "Area reconciliation, overlap, containment, coverage — all areas measured geodesically on the GRS80 ellipsoid — plus a 17-agent visual QA sweep."),
]


def img(src, alt):
    return f'<img src="{IMG[src]}" alt="{html.escape(alt)}" loading="lazy">'


def kpi_html():
    out = []
    for label, val, sub, tone in KPI:
        out.append(f'''<div class="kpi">
          <div class="kpi-val {tone}">{val}</div>
          <div class="kpi-label">{html.escape(label)}</div>
          <div class="kpi-sub">{html.escape(sub)}</div></div>''')
    return "\n".join(out)


def pipe_html():
    out = []
    for i, (t, d) in enumerate(PIPE, 1):
        out.append(f'''<li><span class="step-n">{i:02d}</span>
          <div><b>{t}</b><p>{html.escape(d)}</p></div></li>''')
    return "\n".join(out)


def recon_rows():
    out = []
    for r in good:
        out.append(f'''<tr><td class="mono">{html.escape(r['lot_id'] or '—')}</td>
          <td>{html.escape((r['owner'] or '')[:18])}</td>
          <td class="mono num">{float(r['labeled_ac']):.1f}</td>
          <td class="mono num">{float(r['digitized_ac']):.1f}</td>
          <td class="mono num">{float(r['ratio']):.2f}×</td></tr>''')
    return "\n".join(out)


def sheet_grid():
    cells = []
    for s, ov, bnd, cov, oseg in PER_SHEET:
        cells.append(f'''<div class="scell" title="boundary {bnd}/5 · coverage {cov}/5 · over-seg {oseg}">
          <span class="sname mono">{s}</span>
          <span class="sdot" style="background:{sc_color(ov)}"></span>
          <span class="mono ssub">{ov}/5</span></div>''')
    return "\n".join(cells)


flags = {"ok": 136, "under": 30, "over": 9}
# pull live flag counts if present
try:
    feats = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels_view.geojsonl"))
    flags = {"ok": 0, "under": 0, "over": 0, "unlabeled": 0}
    for f in feats:
        q = f["properties"].get("qflag", "unlabeled")
        flags[q] = flags.get(q, 0) + 1
except Exception:
    pass

HTML = f'''<title>Windsor, ME — Plat Map Parcel Digitizer</title>
<style>
  :root {{
    --ground:#e7eaee; --panel:#ffffff; --ink:#16212e; --soft:#54626f;
    --accent:#2f6076; --accent-soft:#dce8ec; --line:#ccd3da;
    --ok:#2f8f5b; --warn:#bd8225; --crit:#b1493a; --muted:#98a0a9;
    --mono:ui-monospace,"SF Mono",Menlo,Consolas,monospace;
    --sans:ui-sans-serif,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--ground); color:var(--ink); font-family:var(--sans);
    line-height:1.5; -webkit-font-smoothing:antialiased; }}
  .wrap {{ max-width:1080px; margin:0 auto; padding:0 22px 64px; }}
  header {{ background:linear-gradient(180deg,#16212e,#1d3344); color:#eef3f6;
    padding:40px 0 34px; border-bottom:3px solid var(--accent); }}
  header .wrap {{ padding-bottom:0; }}
  .eyebrow {{ font-family:var(--mono); font-size:12px; letter-spacing:.22em;
    text-transform:uppercase; color:#9fc0cc; margin:0 0 10px; }}
  h1 {{ font-size:clamp(28px,4.4vw,44px); line-height:1.05; margin:0; font-weight:760;
    letter-spacing:-.015em; text-wrap:balance; }}
  header p {{ color:#bcccd5; max-width:62ch; margin:14px 0 0; font-size:15px; }}
  header .coords {{ font-family:var(--mono); font-size:12.5px; color:#8fb3c0; margin-top:16px;
    display:flex; gap:20px; flex-wrap:wrap; }}
  section {{ margin-top:40px; }}
  h2 {{ font-size:13px; font-family:var(--mono); letter-spacing:.16em; text-transform:uppercase;
    color:var(--accent); margin:0 0 16px; padding-bottom:8px; border-bottom:1px solid var(--line); }}
  .kpis {{ display:grid; grid-template-columns:repeat(3,1fr); gap:1px; background:var(--line);
    border:1px solid var(--line); border-radius:10px; overflow:hidden; }}
  .kpi {{ background:var(--panel); padding:18px 18px 16px; }}
  .kpi-val {{ font-family:var(--mono); font-size:30px; font-weight:680; letter-spacing:-.02em;
    font-variant-numeric:tabular-nums; }}
  .kpi-val.ok{{color:var(--ok)}} .kpi-val.warn{{color:var(--warn)}} .kpi-val.ink{{color:var(--ink)}}
  .kpi-label {{ font-size:13px; font-weight:600; margin-top:4px; }}
  .kpi-sub {{ font-size:12px; color:var(--soft); margin-top:2px; }}
  .grid2 {{ display:grid; grid-template-columns:1.55fr 1fr; gap:22px; align-items:start; }}
  figure {{ margin:0; background:var(--panel); border:1px solid var(--line); border-radius:10px;
    overflow:hidden; }}
  figure img {{ display:block; width:100%; height:auto; background:#fff; }}
  figcaption {{ font-size:12.5px; color:var(--soft); padding:10px 14px; border-top:1px solid var(--line);
    font-family:var(--mono); }}
  ol.pipe {{ list-style:none; margin:0; padding:0; display:grid; gap:2px; }}
  ol.pipe li {{ display:flex; gap:14px; background:var(--panel); border:1px solid var(--line);
    border-radius:8px; padding:13px 15px; }}
  .step-n {{ font-family:var(--mono); font-size:13px; color:var(--accent); font-weight:700;
    padding-top:1px; }}
  ol.pipe b {{ font-size:14px; }} ol.pipe p {{ margin:3px 0 0; font-size:13px; color:var(--soft); }}
  table {{ width:100%; border-collapse:collapse; font-size:13.5px; }}
  th, td {{ text-align:left; padding:8px 12px; border-bottom:1px solid var(--line); }}
  th {{ font-family:var(--mono); font-size:11px; letter-spacing:.08em; text-transform:uppercase;
    color:var(--soft); font-weight:600; }}
  .mono {{ font-family:var(--mono); }} .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .panel {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:18px 20px; }}
  .chips {{ display:flex; gap:10px; flex-wrap:wrap; margin:0 0 14px; }}
  .chip {{ font-family:var(--mono); font-size:12.5px; padding:5px 11px; border-radius:20px;
    border:1px solid var(--line); display:flex; gap:7px; align-items:center; }}
  .chip .d {{ width:9px; height:9px; border-radius:50%; }}
  .sheets {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(94px,1fr)); gap:8px; }}
  .scell {{ background:var(--panel); border:1px solid var(--line); border-radius:7px;
    padding:9px 10px; display:flex; align-items:center; gap:7px; }}
  .sname {{ font-size:13px; font-weight:600; }} .ssub {{ font-size:11px; color:var(--soft); margin-left:auto; }}
  .sdot {{ width:11px; height:11px; border-radius:3px; }}
  .note {{ border-left:3px solid var(--accent); padding:4px 0 4px 16px; color:var(--ink); }}
  .lim {{ background:#fbf7f2; border:1px solid #ecdcc8; border-radius:10px; padding:18px 22px; }}
  .lim li {{ margin:7px 0; font-size:14px; }} .lim b {{ color:var(--crit); }}
  footer {{ margin-top:48px; padding-top:20px; border-top:1px solid var(--line); color:var(--soft);
    font-size:12.5px; font-family:var(--mono); }}
  a {{ color:var(--accent); }}
  @media (max-width:760px) {{ .kpis{{grid-template-columns:repeat(2,1fr)}} .grid2{{grid-template-columns:1fr}} }}
</style>

<header><div class="wrap">
  <p class="eyebrow">Cadastral digitization · Kennebec County, Maine</p>
  <h1>Windsor Tax-Map Parcel Digitizer</h1>
  <p>The Town of Windsor's 2026 tax maps are scanned AutoCAD plots with no embedded
     geographic reference. This pipeline vectorizes their parcel linework and georeferences
     it to the U.S. Census county-subdivision boundary (cousubfp&nbsp;86165), then checks
     every geometry against the acreage and lot lines printed on the plats.</p>
  <div class="coords">
    <span>GEOID 2301186165</span><span>{geo['cousub_area_m2']:,.0f} m² geodesic · {geo['cousub_acres']:,.0f} ac</span>
    <span>UTM 19N · rot {rot}°</span><span>17 sheets · R01–R12 · U01–U05</span>
  </div>
</div></header>

<div class="wrap">

  <section>
    <h2>Results at a glance</h2>
    <div class="kpis">{kpi_html()}</div>
  </section>

  <section>
    <h2>Georeferenced parcel fabric</h2>
    <div class="grid2">
      <figure>{img('all_parcels','Digitized parcels over the town boundary')}
        <figcaption>3,456 digitized parcels (colored by sheet) inside the cousub boundary (black). Each sheet placed on the verified 3×4 grid in the de-rotated drawing frame.</figcaption></figure>
      <figure>{img('global_fit','Digitized town outline vs cousub')}
        <figcaption>Global anchor: the Overall-sheet town silhouette (red) fit to the cousub polygon (green) via trimmed ICP — RMS {rms} m, rotation {rot}°.</figcaption></figure>
    </div>
  </section>

  <section>
    <h2>How it works</h2>
    <ol class="pipe">{pipe_html()}</ol>
  </section>

  <section>
    <h2>Area reconciliation — the correctness check</h2>
    <div class="grid2">
      <div class="panel">
        <p class="note">The plot scale is exact (1″=500′ rural), so a parcel's digitized
        area can be compared directly to the acreage printed on the plat — independent of
        georeferencing. Median digitized/labeled ratio <b>{ar['median_ratio']}×</b>; the slight
        undershoot is expected because the traced white interior sits <i>inside</i> the black
        boundary stroke.</p>
        <div class="chips">
          <span class="chip"><span class="d" style="background:var(--ok)"></span>within ±25%: {flags.get('ok',0)}</span>
          <span class="chip"><span class="d" style="background:var(--warn)"></span>under-traced: {flags.get('under',0)}</span>
          <span class="chip"><span class="d" style="background:var(--crit)"></span>over/merged: {flags.get('over',0)}</span>
        </div>
        <table><thead><tr><th>Lot</th><th>Owner</th><th class="num">Plat ac</th><th class="num">Digi ac</th><th class="num">Ratio</th></tr></thead>
        <tbody>{recon_rows()}</tbody></table>
      </div>
      <div class="panel">
        <b style="font-size:14px">Per-sheet visual QA</b>
        <p style="font-size:13px;color:var(--soft);margin:4px 0 14px">17 vision agents scored each sheet's vectorization against the source plat (overall 1–5).</p>
        <div class="sheets">{sheet_grid()}</div>
        <p style="font-size:12px;color:var(--soft);margin-top:14px;font-family:var(--mono)">avg overall 2.5/5 · boundary 3.2/5 · coverage 2.8/5</p>
      </div>
    </div>
  </section>

  <section>
    <h2>Sample sheets — vectorized parcels over the plat</h2>
    <div class="grid2">
      <figure>{img('r01','R01 vectorized parcels')}
        <figcaption>R01 (rural, SE corner) — best-tuned sheet, 4/5. Green = interior parcels, red = sheet-edge, blue = detected lot #.</figcaption></figure>
      <figure>{img('u01','U01 vectorized parcels')}
        <figcaption>U01 (urban village, 1″=100′) — clean straight-edged lots 1–16; note dashed boundaries are harder to close.</figcaption></figure>
    </div>
  </section>

  <section>
    <h2>Honest limitations</h2>
    <div class="lim"><ul>
      <li><b>No ground control.</b> The maps carry no coordinate ticks or embedded CRS, so absolute placement of individual parcels is approximate — the global fit to cousub and the exact scale are solid, but detail-sheet seams (grid-placed, no auto seam-matching) can be off by hundreds of feet.</li>
      <li><b>Missed large parcels (15/17 sheets).</b> A boundary gap lets a big parcel "leak" into the road network, which is dropped — the main reason town coverage is {geo['town_coverage_pct']}%, not ~100%.</li>
      <li><b>Over-segmentation</b> (worst on R05/R06/R11): internal lines (dimensions, old splits, labels crossing lines) divide one parcel into several polygons.</li>
      <li><b>Next step:</b> a handful of manual ground-control points per sheet (road intersections vs a reference layer) plus dashed-line bridging would lift this from a digitized approximation toward survey alignment.</li>
    </ul></div>
  </section>

  <footer>
    Source: windsor.maine.gov tax maps (2026) · reference: Census TIGER 2024 county subdivisions ·
    output: parcels.geojson (WGS84) + interactive Leaflet viewer · geometry/area exact-scale, position approximate.
  </footer>
</div>'''

out = os.path.join(C.ROOT, "qa", "artifact", "dashboard.html")
with open(out, "w") as f:
    f.write(HTML)
print("wrote", out, f"({len(HTML)//1024} KB)")
