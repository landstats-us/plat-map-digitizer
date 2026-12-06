---
type: "Concept"
title: "Scale Calibration: Trust the Measure Dict, Scale Bar, or Printed Dimensions"
description: "How each town digitizer derives its true ground scale — the embedded PDF /Measure dict (Windsor, Cornish, Otisfield, Livermore), the drawn scale bar (Newfield, Farmingdale, Pittston), printed frontage dimensions (Leeds), cousub-fit recovery (Parsonsfield) — and why the printed legend/title scale is never trusted."
tags: [scale-calibration, georeferencing, plat-maps, o-donnell, pdf-measure-dict, scale-bar, maine-tax-maps]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T14:35:40.650Z
sources:
  - id: openwiki-source-6eb8f185d665a0e6f79a5c02
    resource: repo://qa/leeds/validation_report.json
  - id: openwiki-source-88d5b98a89119ff85b25b9cf
    resource: repo://src/me_cornish/calibrate.py
  - id: openwiki-source-ab908be40980ce0e469772b8
    resource: repo://src/me_farmingdale/config.py
  - id: openwiki-source-8fd6957df28e70e1c374cb7a
    resource: repo://src/me_leeds/georeference.py
  - id: openwiki-source-e81d9bf2a86aa629b23f1a9a
    resource: repo://src/me_livermore/calibrate.py
  - id: openwiki-source-471824f448ad5ea78c5d24a1
    resource: repo://src/me_newfield/calibrate.py
  - id: openwiki-source-3b34c38075adf727a5717e8b
    resource: repo://src/me_otisfield/calibrate.py
  - id: openwiki-source-67cf6a4cb7ea9f6bd461b190
    resource: repo://src/me_otisfield/config.py
  - id: openwiki-source-61a989762b328a0efb4c4587
    resource: repo://src/me_otisfield/georeference.py
  - id: openwiki-source-0619b4db35154fe3c6277258
    resource: repo://src/me_otisfield/README.md
  - id: openwiki-source-e89ce0c4757c8559ab64a3ff
    resource: repo://src/me_otisfield/render.py
  - id: openwiki-source-266ec6cbacb1321e0b957dbc
    resource: repo://src/me_otisfield/run_all.py
  - id: openwiki-source-23612b9f58db81dc5e26b795
    resource: repo://src/me_otisfield/vectorize.py
  - id: openwiki-source-fbead4e3e666cba6a1e8d6dd
    resource: repo://src/me_parsonsfield/config.py
  - id: openwiki-source-40e22145b95f8f9844e02486
    resource: repo://src/me_parsonsfield/georeference.py
  - id: openwiki-source-b2241096626282dfdd3ee416
    resource: repo://src/me_parsonsfield/README.md
  - id: openwiki-source-10a7c4ddef2f7ab38d07d401
    resource: repo://src/me_pittston/config.py
  - id: openwiki-source-d5598e86c9ba16d539aed960
    resource: repo://src/me_pittston/extract.py
  - id: openwiki-source-de3bb0a25cf2cce3fc9cff00
    resource: repo://src/me_pittston/georeference.py
  - id: openwiki-source-7dd4460cbd6dee62693a215e
    resource: repo://src/me_temple/calibrate.py
  - id: openwiki-source-23db08ad02d1e1026f86bd87
    resource: repo://src/me_temple/config.py
  - id: openwiki-source-9d44161b1194d81b864ae0f6
    resource: repo://src/me_temple/georeference.py
  - id: openwiki-source-e0a97dc540201e7cee6130f5
    resource: repo://src/me_temple/validate.py
  - id: openwiki-source-c08e6f9c85d9104d0dc5ba90
    resource: repo://src/me_windsor/calibrate.py
  - id: openwiki-source-e84cb4bd46ef399e50520e7c
    resource: repo://src/me_windsor/config.py
  - id: openwiki-source-c912aef6b06afe7f8a6677b7
    resource: repo://src/me_windsor/render.py
  - id: openwiki-source-5a41be00d4dd21b6b9ed7bcb
    resource: repo://src/me_windsor/vectorize.py
generated: { by: "openwiki/0.9.0", at: "2026-12-06T14:35:40.650Z" }
---

# Scale Calibration: Trust the Measure Dict, Scale Bar, or Printed Dimensions

> **Repo-wide rule: never trust the title/legend text.** Windsor's printed legend says
> rural `1in = 400 ft`, but its embedded `/Measure` dict proves `1in = 500 ft`
> (cross-validated by parcel area vs labeled acreage). Farmingdale's title block says
> `1 INCH = 200 FEET`, but the plotted scale bar measures 200 ft across 32.7 pt — the
> sheets were photo-reduced ~2.20×, so the true scale is `1in = 440 ft`. Every package
> under `src/me_<town>/` therefore calibrates from a *measurement of the artifact*, in
> one of four ways, and demotes printed text to a fallback or a cross-check.

Scale calibration is stage 2 of every raster pipeline (after `render.py`) and stage 0
for the vector ones (the scale is baked into `config.py` there). It writes the ground
scale into each sheet's frame metadata — `scale_ft_per_in` (or `ft_per_px`) — which
`vectorize.py` uses for scale-aware area filters and the `area_acres_scale` property,
and which `georeference.py` uses to convert sheet pixels into ground metres. Getting it
wrong silently rescales every acreage in the town, which is why the reconciliation
checks in `validate.py` (printed acreages, printed frontage dimensions) exist as the
second line of defense.

```mermaid
flowchart TD
    A["Sheet PDF"] --> B{"Embedded /Measure dict?"}
    B -- "yes" --> C["measure_ft_per_in: C x 72 ft/pt"]
    C --> D{"ft_per_in above 10?"}
    D -- "yes" --> E["scale_source = measure"]
    D -- "no, degenerate" --> F["group fallback"]
    B -- "no" --> G{"Drawn scale bar in raster?"}
    G -- "yes" --> H["measure bar px, ft_per_px = BAR_FEET / px"]
    G -- "no" --> I{"Printed dimensions or title scale?"}
    I -- "printed dimensions" --> J["median printed-ft / drawn-ft ratio, clamped"]
    I -- "title scale only" --> K["per-sheet title value, cross-checked"]
    I -- "neither" --> L["cousub fit recovers the scale"]
    E --> M["frame.json: scale_ft_per_in + scale_source"]
    F --> M
    H --> N["calib.json: ft_per_px + scales.json"]
    J --> O["georeference fit.json: dual scale"]
    K --> M
    L --> P["transform.json: fit-recovered m_per_px"]
```

*The calibration decision tree: /Measure dict first, then the drawn scale bar, then
printed dimensions/title, with the cousub fit as the last-resort scale source.*

## Source 1 — the embedded PDF `/Measure` dict (Windsor, Cornish, Livermore, Otisfield)

The O'Donnell 1-bit sheets embed a PDF *rectilinear coordinate system* dict: a
`/Measure` object with an `/RL` (rectilinear) matrix whose `/X << /C ... >>` entry gives
feet per page-point. This is the authoritative scale because it was written into the
PDF by the plotting software, independent of any legend text. `measure_ft_per_in()` in
each town's `calibrate.py` is the same routine:

1. scan every xref object in the PDF for `/Measure` + `/RL`;
2. parse `/X [ << /C <c>` and compute `ft_per_in = c × 72` (feet per page-point × 72 pt/in);
3. **reject degenerate dicts**: if `ft_per_in ≤ 10` the dict is an identity measure
   (e.g. Windsor R06 carries `C = 1/72` → "1 ft/in"), which is meaningless as a plot
   scale — the sheet falls through to the fallback;
4. otherwise record `scale_source = "measure"`.

If no usable dict exists, `calibrate()` falls back to the per-group scale from the
town's `config.py` and records `scale_source = "fallback"`. The flattened-RGB sheets
(no vector text, no `/Measure`) always take this path; their 1-bit siblings prove the
group scale across the board:

| Town | Rural (R) | Urban (U) | Config fallback home |
|---|---|---|---|
| Windsor | 500 ft/in (legend lies: 400) | 100 ft/in | `SHEET_SCALE_FT_PER_IN` in [config.py](../../src/me_windsor/config.py) |
| Cornish | 500 ft/in (`C = 6.94439`) | 100 ft/in (`C = 1.38888`) | `SHEET_SCALE_FT_PER_IN` / `scale_ft_per_in()` |
| Livermore | 500 ft/in | 100 ft/in | `SHEET_SCALE_FT_PER_IN` / `scale_ft_per_in()` |
| Otisfield | 500 ft/in | 100 ft/in — **except `U21` = 200 ft/in** | `RURAL_FALLBACK_FT_PER_IN` / `URBAN_FALLBACK_FT_PER_IN` |

The result lands in each `data/<town>/raster/<sheet>.frame.json` as
`scale_ft_per_in` + `scale_source`, and `vectorize.py` divides it by the render ppi to
get `ft_per_px` for every scale-aware geometry decision (minimum parcel area, sliver
widths, `area_acres_scale`). Note the per-sheet exception Otisfield `U21` (200 ft/in):
it survives because the `/Measure` read is per-sheet, not per-group — a group-level
fallback would silently mis-scale it. Windsor's rural scale is the canonical legend-lie
case: `me_windsor/calibrate.py` and `me_windsor/config.py` both state the legend says
400 ft while the `/Measure` dict gives 500 ft.

## Source 2 — the drawn scale bar, measured in points or pixels (Newfield, Farmingdale, Pittston)

When there is no `/Measure` dict, the *graphic* scale bar baked into the drawing is the
next best source — it encodes the true rendered scale regardless of how the scan was
rescaled into the PDF page.

**Newfield** (pure raster scans, no `/Measure`, no `/GEO`) measures the bar
*in pixels*: `calibrate.py` crops the bottom-right title strip of each sheet render,
binarizes, and uses morphology (a 61×1 horizontal opening + connected components,
excluding the full-width title border) to find the "SCALE IN FEET 0–200–400" baseline.
The finding across all 63 sheets: the bar is **269 ± 2 px for 400 ft at 300 dpi**,
identical on every sheet, giving `ft_per_px = 400/269 ≈ 1.487` (1in = 400 ft). Because
the per-sheet readings agree to ±2 px, `main()` also computes a robust median of all
bars and uses it as the fallback for sheets where the read fails, writing a roll-up to
`data/georef/scales.json`. The per-sheet result (`data/work/<sheet>.calib.json`) feeds
`vectorize.py`'s `ft_per_px` and `georeference.py`'s `m_per_px`. Identical bar width on
every sheet is itself evidence: all 63 sheets are windows of one 1977 photogrammetric
compilation with shared scale and orientation.

**Farmingdale** (vector product) measures the bar *in PDF points*. The title block
reads "1 INCH = 200 FEET", but the plotted bar is 200 ft across 32.7 pt →
`FT_PER_PT_200 = 200/32.7 ≈ 6.116 ft/pt ≈ 440 ft/in`: a **2.20× photo-reduction** of
the labelled 1975 O'Donnell scale — the same trap Windsor hit (400 that was really
500). The village "100 FEET" sheets reduce identically to ~220 ft/in
(`FT_PER_PT_100 = FT_PER_PT_200 / 2`). Sheet groups live in `config.py`:
`SHEETS_200 = Map01..Map20`, `SHEETS_100 = Map21..Map33`, dispatched by `ft_per_pt()`;
the Index's `FT_PER_PT_INDEX = 1000/72` is a placeholder — the Index scale is actually
*solved* in georeferencing (see below). Downstream, `georeference.py` places each
sheet's parcels at its own known detail scale and locks the whole frame to the Census
cousub with a trimmed rigid ICP in Maine State Plane West, with the feet→meter factor
fixed; only the Index-cell spacing `s_idx` and translation remain unknown.

**Pittston** (vector GIS product) sidesteps per-sheet measurement: the drawn scale bar
is a fixed **144 pt (2 in) on every sheet**, and OCR of its printed label gives the
two group scales — R-sheets read "500-0-500" → `FT_PER_PT_RURAL = 500/72`, U-sheets
read "100-0-100" → `FT_PER_PT_URBAN = 100/72` (both in `me_pittston/config.py`,
dispatched by `ft_per_pt()`). Because these are native vector plots with no
photo-reduction, the printed group values are trustworthy here — the difference from
Farmingdale is that Pittston's bar was *verified* by OCR rather than assumed. The scale
then flows through `extract.py` (every extracted parcel ring is multiplied by `ft_per_pt`)
into `georeference.py`'s feet frame, where the cousub ICP runs with scale fixed at
`M_PER_FT`.

## Source 3 — printed frontage dimensions and title scales (Leeds, Temple)

**Leeds** has no `/Measure` dict, no scale bar, and a title block that says only
"1 INCH = 500 +/- FEET" (Sewall's photo-reduction wobble). `config.py` keeps 500 ft/in
as the nominal, but `georeference.py` recovers the true parcel scale from the maps' own
printed **frontage dimensions** (feet): `scale_from_dimensions()` OCR-matches each
dimension token (100–3000 ft) to the nearest drawn parcel edge whose *nominal* length
is closest, takes the ratio `printed_ft / nominal_digitized_ft`, and uses the median —
**clamped to ±12% of the printed 500 ft/in** and falling back to
`scale_from_geometry()` (6 reconstructed sheet-rows spanning the cousub oriented-bbox
long axis, ≈0.92) if fewer than 40 dimensions match. This is placement-independent
(pixel space only), so it is the authoritative signal. The committed fit
(`qa/leeds/validation_report.json`) shows `scale_source = "dimensions"`,
`scale_parcel ≈ 1.047` from **427 dimensions** → `scale_ft_per_in ≈ 523.6`, i.e.
printed-ft/drawn-ft ≈ 0.98 confirming the 500 ft/in nominal within a few percent.
Leeds is the only town carrying a **decoupled dual scale** in `fit.json`:
`s_parcel` (areas, from dimensions) and `s_layout` (inter-sheet spacing, from geometry)
applied separately in `townframe_xy()` — see [Georeferencing](georeferencing.md).

**Temple** is the inverse case: its 1-bit sheets have *no* `/Measure` dict and *no*
scale-bar graphic, so the only scale statement is the printed title block
`"Scale 1" = NNN'` — and it **varies per sheet**:

| Sheet group | Scales (ft/in) |
|---|---|
| Rural R1..R9 (3×3 tiling) | R1/R3 = 500, R2/R6/R7/R9 = 600, **R4/R5/R8 = 800** |
| Urban blow-ups of R9 | U1/U2/U4 = 200, U6 = 100 |

These live in `SHEET_SCALE_FT_PER_IN` / `scale_ft_per_in()` in
`me_temple/config.py`; `calibrate.py` simply converts each to `ft_per_px = ftin / dpi`
and records `scale_source = "titleblock"`. Because the title is the *only* source,
`validate.py` cross-checks it two ways: **area reconciliation** (digitized geodesic
acres vs OCR'd "154 AC." labels — median ratio confirms the scale) and **dimension
reconciliation** (each OCR'd frontage dimension matched to the nearest drawn edge).
The mixed scales are also why Temple placement is a true-scale grid assignment rather
than equal-area tiling: the 800′ sheets each draw ~11,000 ac of in-town content, so
cells are sized from the cousub thirds, not the drawn extents (`georeference.py`).

## Source 4 — scale recovered from the cousub fit (Parsonsfield)

Parsonsfield's scanned 1976 sheets carry no `/Measure`, no `/GEO`, and — critically —
their printed bar is *also* a lie: the README records that the "SCALE IN FEET
0–500–1000" bar does not mean 1″=400′; area reconciliation shows the true rural scale
is ≈2 ft/px at 400 dpi (≈800 ft/in). `config.py`'s `FT_PER_PT_RURAL/URBAN` values are
explicitly provisional ("overridden per-sheet by calibration when present"), and
`inspect_pdfs.py` confirms no dict is recoverable. So the scale is not trusted from any
printed source at all: `georeference.py` assembles the reconstructed 3×7 grid and
**recovers the scale from the fit itself** — an anisotropic bbox fit of the mosaic onto
the cousub produces `m_per_px_x/y`, written to `georef/transform.json` as the
fit-recovered scale. The lesson mirrors Windsor/Farmingdale: when the printed artifact
is wrong and nothing internal is trustworthy, the authoritative boundary is the only
scale control.

## Where per-sheet-group scales live

Group scales are almost always declared in each town's `config.py`, keyed by sheet
prefix, because the rural-vs-urban split is a compilation convention:

- **Prefix dispatch**: `ft_per_pt(sheet)` in Farmingdale and Pittston;
  `scale_ft_per_in(sheet)` in Cornish/Livermore/Otisfield (urban if `sheet.startswith("U")`).
- **Explicit dict**: Windsor's `SHEET_SCALE_FT_PER_IN`, Temple's per-sheet
  `SHEET_SCALE_FT_PER_IN` (the only town with no single town scale).
- **Fallback constants**: `RURAL_FALLBACK_FT_PER_IN` / `URBAN_FALLBACK_FT_PER_IN` in
  Otisfield and Cornish/Livermore, used only when `/Measure` reads fail (flattened
  sheets).
- **Render-time seeds**: `render.py` seeds `frame.json` with the config scale
  (e.g. Temple marks it provisional); `calibrate.py` then overwrites it with the
  measured value plus `scale_source`.

The recurring rural values across the O'Donnell lineage are 500 (sometimes printed as
400) and 800 ft/in; urban blow-ups are 100/200 ft/in. Treat any of these as a *prior*,
never a fact: every package that can measure the artifact does, and the measured
`scale_source` field is the audit trail.

## Failure modes and invariants

- **Degenerate `/Measure` dicts**: identity matrices (`C = 1/72` → 1 ft/in) are rejected
  by the `ft_per_in > 10` guard in every `measure_ft_per_in()`; the sheet falls back to
  its group scale instead of collapsing to a 1-foot-per-inch world.
- **Missing dicts on flattened sheets**: the fallback is only safe because 1-bit siblings
  prove the group scale; a genuinely new sheet scale would be silently mis-set until
  area reconciliation catches it.
- **Bar-read misses**: Newfield's median-bar fallback keeps one bad scan from breaking
  the town; the ±2 px spread across 63 sheets is the sanity bound.
- **Clamps guard the fit**: Leeds clamps the dimension-derived ratio to ±12% of the
  printed nominal and to [0.88, 1.12], so a handful of OCR misreads cannot rescale the
  town; the layout scale is separately bounded by the 6-row geometry.
- **Never fit scale by IoU-to-land**: sheets legitimately draw content into their
  neighbours (Sewall, Temple), so an overlap penalty punishes correct geometry; the
  scale signal is fixed-scale boundary ICP, dimensions, or printed-label reconciliation.
- **Scale fixes the whole fabric**: `ft_per_px` drives `area_acres_scale` on every
  parcel and every scale-aware rejection threshold, so a calibration error propagates
  into acreages, min-area filters, and coverage metrics — which is why `validate.py`
  reconciliation (median ratio ≈ 1.0 vs printed acreages/dimensions) is the standard
  acceptance check for this stage.

## See also

- [Georeferencing](georeferencing.md) — how the calibrated scale feeds the cousub anchor
  and sheet placement (fixed-scale ICP, Leeds dual scale, Temple true-scale grid).
- [Raster digitizers](../towns/raster-digitizers.md) and
  [vector digitizers](../towns/vector-digitizers.md) — where calibration sits in each
  pipeline.
