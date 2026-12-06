---
type: concept
title: Labels, OCR, and Vector-Text Fusion
description: How each Maine town digitizer harvests parcel labels (lot ids, acreages, owner names, frontage dimensions) from raster/outline labels via Tesseract OCR and from PDF vector text layers with font-size classification, fuses the two sources for mixed sheets, and attaches tokens to vectorized parcels by point-in-polygon.
tags: [ocr, tesseract, label-extraction, text-layer, point-in-polygon, validation, attribute-assignment]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T14:35:40.650Z
sources:
  - id: openwiki-source-7207f367494d8c3d5564dd9d
    resource: repo://src/me_cornish/labels.py
  - id: openwiki-source-973788fd2ac0e10b56195ea8
    resource: repo://src/me_farmingdale/extract.py
  - id: openwiki-source-12c14d75e3364dc5d5a0f6fd
    resource: repo://src/me_leeds/clip.py
  - id: openwiki-source-8fd6957df28e70e1c374cb7a
    resource: repo://src/me_leeds/georeference.py
  - id: openwiki-source-b9e45672e396e06d3b76ddb9
    resource: repo://src/me_leeds/labels.py
  - id: openwiki-source-285f56189f5b10a30d39bb0d
    resource: repo://src/me_leeds/validate.py
  - id: openwiki-source-a6a4c871d2c3f2eb7fdcae22
    resource: repo://src/me_otisfield/labels.py
  - id: openwiki-source-a162d8978ef1c4d6be9080e7
    resource: repo://src/me_pittston/ocr.py
  - id: openwiki-source-fdc15f7e9a784b7587c7b420
    resource: repo://src/me_temple/clip.py
  - id: openwiki-source-9d44161b1194d81b864ae0f6
    resource: repo://src/me_temple/georeference.py
  - id: openwiki-source-c9374b8261784d81cfc960ce
    resource: repo://src/me_temple/labels.py
  - id: openwiki-source-344d30b32bb54ddd36eb0637
    resource: repo://src/me_windsor/attributes.py
  - id: openwiki-source-e84cb4bd46ef399e50520e7c
    resource: repo://src/me_windsor/config.py
  - id: openwiki-source-f1c02e6b25d8db65d659b5fd
    resource: repo://src/me_windsor/extract_labels.py
  - id: openwiki-source-e3eacdc7af556de6f61d75dc
    resource: repo://src/me_windsor/ocr.py
generated: { by: "openwiki/0.9.0", at: "2026-12-06T14:35:40.650Z" }
---

# Labels, OCR, and Vector-Text Fusion

Plat maps carry the ground truth the digitizer cannot compute: the lot id that
identifies a parcel, the printed acreage used for area reconciliation, owner names,
and printed frontage dimensions in feet. But *how* that text is available on the page
varies by map series — some PDFs carry an extractable text layer, some bake labels
into the raster, and some print them as vector glyph outlines. Each town's label
stage picks the right source(s) accordingly, classifies raw tokens into typed values,
and attaches them to vectorized parcels by **point-in-polygon** into the same
`<sheet>.polys.json` that later georeferencing and validation consume.

Related: [Output format & area contracts](data-format-and-area.md),
[Validation and QA](../workflows/validation-and-qa.md),
[Scale calibration](../concepts/scale-calibration.md).

## Three label sources

1. **Baked-in raster OCR (Tesseract).** For sheets whose PDFs have no text layer at
   all (Leeds, Temple scans; Pittston prints labels as vector *outlines*, not font
   text; Windsor's 1976 raster keeps most labels out of the vector layer), the face is
   rasterized/rendered and Tesseract runs in sparse-text mode — `--psm 11 --oem 1`
   everywhere — with a confidence floor (`conf >= 35`, `>= 30` in Pittston). Heavy-
   linework scans get extra preprocessing (below).
2. **Extractable PDF vector text.** Where the PDF keeps a real text layer, PyMuPDF
   (`page.get_text("dict")`) reads every span with exact coordinates. Windsor's plat
   PDFs classify spans by **font size** (`me_windsor/config.py`):
   `FONT_LOT_MIN = 13.5` pt (lot numbers, ~15 pt), `FONT_ATTR_MAX = 13.0` pt
   (acreage/owner), `FONT_ROAD_MAX = 9.0` pt (roads/notes).
3. **Fusion of both.** Cornish and Otisfield's 1-bit linework sheets carry a *sparse*
   vector text layer while the flattened RGB sheets have none, so each stage extracts
   vector tokens and OCR tokens and merges them: OCR tokens are added only when no
   vector token of the same kind sits within a proximity window (40 px dedupe radius
   in Cornish, 60 px in Otisfield). Vector tokens are preferred because they have
   exact coordinates.

## Label pipeline flow

```mermaid
flowchart TD
    PDF["plat sheet PDF"] --> Q{"Text layer present?"}
    Q -- "yes (sparse or full)" --> VEC["vector_tokens: PyMuPDF spans"]
    Q -- "no / outlines" --> RAST["rasterize or load scan"]
    RAST --> PRE["optional linework stripping (Leeds, Temple)"]
    PRE --> TESS["Tesseract --psm 11, conf floor"]
    VEC --> CLS["classify into lot / acreage / dimension / owner / road tokens"]
    TESS --> CLS
    CLS --> DEDUP["fusion: add OCR tokens not near a vector token of same kind"]
    DEDUP --> LJ["work/sheet.labels.json or ocr.json"]
    POLY["vectorized parcels in work/sheet.polys.json"] --> PIP["point-in-polygon attach via STRtree"]
    LJ --> PIP
    PIP --> PROPS["polys.json parcels gain lot_id / acreage_label / owner / attr_source"]
    PROPS --> DOWN["georeference.py placement, validate.py area or dimension reconciliation"]
```

Caption: the shared label-harvest flow — source selection, classification, fusion,
and point-in-polygon attachment into each sheet's polygon fabric.

## Token classification

All stages regex-classify raw spans into typed tokens (`kind` + numeric `val`), with
town-specific plausibility guards:

- **Acreage.** Inline `"88 AC"` / `"79.79 AC."` matches `AC_RE`. When OCR splits the
  value from its unit, a second pass pairs a bare number with a following noisy
  `Ac`-like marker (`ACMARK_RE`) on the same row — same line (|Δy| < ~1.4× glyph
  height) and to its left. Temple additionally sanity-bounds the value
  (`0.05 ≤ v ≤ 5000`); Otisfield rejects anything above `MAX_ACREAGE = 650` acres
  because its largest lot is ~575 acres.
- **Lot id.** Digits with optional letter/dash suffix (`20A`, `59-1`, `22B`) always
  qualify. A *plain integer* is ambiguous — it could be a frontage dimension — so
  Leeds and Temple cap lot candidates at `LOT_MAX_INT = 150`; anything larger falls
  to `dimension`. Otisfield uses `LOT_MAX_INT = 900`; Pittston instead uses glyph
  height (`h_pt >= 12.0`) to accept large plain integers as lot ids.
- **Dimension.** Bare numbers (and >`LOT_MAX_INT` integers in Leeds/Temple) are
  frontage feet values. Pittston keeps unpaired numbers as `number` and also tags
  adjacent-map references (`R-8/12B` pattern) as `adjref`.
- **Owner.** Only Windsor harvests owner names — vector spans in the medium font
  band, or OCR tokens matching an all-caps letters pattern.

## Linework stripping before OCR (Leeds, Temple)

Leeds and Temple share `_text_layer()`: threshold the scan at `C.INK_THRESH`, run
`cv2.connectedComponentsWithStats`, and keep only glyph-sized blobs
(`max(w,h) <= 110`, `h >= 10`, `18 <= area <= 2500` px), dropping the long parcel-
boundary strokes so Tesseract sees labels, not linework. The kept layer is upscaled
1.6× (cubic) before `image_to_data`, and token coordinates are mapped back to
full-image pixels by undoing the scale and adding the neatline origin.

## Coordinate frames

Tokens are stored in whatever frame the stage's polygon data uses, and the attach
step relies on that match:

| Town | Frame | Notes |
| --- | --- | --- |
| Leeds, Temple | full-image raster px | matches `polys.json` rings; coords = 1.6× undo + neatline origin |
| Cornish, Otisfield, Windsor-OCR | cropped-face px @ RENDER_DPI | both vector spans and OCR boxes converted into the face frame (PDF pts × DPI/72 minus frame origin + pad) |
| Pittston | PDF page points | matches `extract.json` parcel rings; georeference converts to a common feet frame |
| Windsor-vector | PDF points | `attributes.py` converts via `pt_to_facepx()` at attach time |

Pittston masks off the title-block column (`x < neatline_pt[2]`) before OCR so legend
notes don't pollute tokens; Farmingdale drops edge-hugging tokens (neighbour-sheet
"M14" references whose "M" OCR drops) and a legend band (`BAND_CUT_Y`).

## Attachment: point-in-polygon into the parcel fabric

The universal pattern is an `shapely.strtree.STRtree` over the sheet's parcel rings:
for each token, query candidate polygons and take the one whose geometry
`contains(pt)`; break at the first hit.

- **Cornish / Otisfield** (`labels.py::assign_to_polys`): write `lot_id` and
  `acreage_label` straight into `<sheet>.polys.json` parcels (first token wins;
  fields reset to `None` first). Georeference then reads the properties directly.
- **Windsor** (`attributes.py`): the richest variant. It merges vector and OCR label
  lists (each tag carries `source`), buckets tokens by containing parcel, and picks
  per parcel preferring **vector over OCR**, then proximity to the parcel centroid.
  Each parcel gets `lot_id`, `acreage_label`, `owner`, and an `attr_source` string
  (`"ocr"`, `"vector"`, or `"ocr+vector"`); `polys.json` also gains an `attr_stats`
  roll-up.
- **Leeds / Temple** (`clip.py::assign_attributes`): attachment happens after the
  town-wide mosaic exists — tokens are transformed from each sheet's px frame into
  UTM via the global fit and matched against final parcel polygons. Temple adds a
  refinement: the nearest candidate *lot* token becomes the anchor, and the
  *acreage nearest that anchor* wins, because cross-sheet "Total of … = N AC"
  roll-ups print farther away than the per-lot acreage.
- **Pittston** (`georeference.py::assign_attributes`): tokens are placed into a
  common feet frame first, then attached; a duplicate-sheet parcel may take a token
  from any of its home sheets (`dup_sheets`).
- **Temple** also uses labels *upstream*: `georeference.py::labelled_parcels` picks
  the parcels containing a lot/acreage token to define a sheet's in-town content
  centroid for placement.

## What each town's maps actually print

The printed content differs per map series, and that difference dictates each town's
validation strategy:

| Town | Prints | Validation consequence |
| --- | --- | --- |
| **Windsor** | lot id + acreage + owner name (vector text; raster for most) | acreage vs digitized area; owner shown in the app |
| **Cornish, Otisfield** | lot id + acreage (fused vector+OCR) | acreage is the area-reconciliation signal |
| **Leeds** | lot id + frontage dimensions — **no acreages** | area reconciliation must use *dimensions*: `georeference.py` calibrates scale from printed frontages (median printed/nominal ratio, clamped ±12%) and `validate.py` writes `dimension_reconciliation.csv` (edge-length ratio, % within 15%) |
| **Temple** | lot id + acreages **and** dimensions | both signals available; acreage drives reconciliation |
| **Pittston** | lot id + acreage + dimensions, all as vector outlines (no font text, no owner names) | OCR-only labels; acreage reconciliation |
| **Farmingdale** | lot ids only, as label-glyph outlines in the line network | lot-id capture rate is the coverage metric; OCR also spares thin road faces that carry a lot label |

## Invariants and failure modes

- **Token and polygon frames must match** at attach time; every mismatched conversion
  (points→px, px→UTM) is explicit and per-town.
- **First-hit attachment**: once a parcel has a `lot_id`/`acreage_label`, later
  tokens for it are ignored (Cornish/Otisfield/Leeds) — duplicates across overlapping
  sheets resolve by sheet order or centroid distance (Windsor) or dup-sheet preference
  (Pittston).
- **Confidence floors and noise guards** (Temple's acreage bounds, Otisfield's
  `MAX_ACREAGE`, Farmingdale's `NOISE_TOKENS` and edge drop, Leeds' `LOT_MAX_INT`)
  exist because Tesseract confuses large dimension numbers and scale-bar text for lot
  ids.
- **Labels are advisory, not fabricating**: a missing label leaves `lot_id`/
  `acreage_label` as `null`; nothing invents attributes, matching the "honest gaps"
  principle of the geometry stages.

## Extension points

A new town needs: a source-selection decision (text layer vs raster vs outlines),
regexes tuned to that series' lot-id/acreage grammar, the coordinate frame that matches
its `vectorize.py` output, and an `assign_attributes` step that writes the standard
`lot_id` / `acreage_label` property names so georeference, validate, and the web
viewer keep working unchanged.
