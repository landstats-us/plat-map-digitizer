---
type: "Concept"
title: "Raster Parcel Extraction: Watershed Vectorization and Non-Parcel Filters"
description: "How the eight raster towns recover parcel polygons from scanned plat ink — binarize, gap-seal, distance-transform cores, cv2.watershed basins with RETR_CCOMP — plus the road-sealing/neck-cutting variants and the filters that keep roads, water, and map lettering out of the parcel fabric."
tags: ["raster-vectorization", "watershed", "parcel-extraction", "image-processing", "opencv"]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-06T14:35:40.650Z
sources:
  - id: openwiki-source-bad9cf81b404a8f9d677928f
    resource: repo://src/me_cornish/README.md
  - id: openwiki-source-f16ae5be9f01651a2a9b1693
    resource: repo://src/me_cornish/vectorize.py
  - id: openwiki-source-12c14d75e3364dc5d5a0f6fd
    resource: repo://src/me_leeds/clip.py
  - id: openwiki-source-07fbc2aecdae6676d3381f58
    resource: repo://src/me_leeds/config.py
  - id: openwiki-source-be335257f9e2a616c8efa41c
    resource: repo://src/me_leeds/README.md
  - id: openwiki-source-564784cbdfe13df8ecd93981
    resource: repo://src/me_leeds/vectorize.py
  - id: openwiki-source-b2993ce3b37d3200f2795327
    resource: repo://src/me_livermore/georeference.py
  - id: openwiki-source-5ea80439f1683a9dca5c6edb
    resource: repo://src/me_livermore/vectorize.py
  - id: openwiki-source-ae020f76584a3286142377c3
    resource: repo://src/me_newfield/config.py
  - id: openwiki-source-943de130b4ad3f41275bbc06
    resource: repo://src/me_newfield/vectorize.py
  - id: openwiki-source-67cf6a4cb7ea9f6bd461b190
    resource: repo://src/me_otisfield/config.py
  - id: openwiki-source-23612b9f58db81dc5e26b795
    resource: repo://src/me_otisfield/vectorize.py
  - id: openwiki-source-fbead4e3e666cba6a1e8d6dd
    resource: repo://src/me_parsonsfield/config.py
  - id: openwiki-source-b2241096626282dfdd3ee416
    resource: repo://src/me_parsonsfield/README.md
  - id: openwiki-source-626cc69fc5ddc459d159651c
    resource: repo://src/me_parsonsfield/vectorize.py
  - id: openwiki-source-23db08ad02d1e1026f86bd87
    resource: repo://src/me_temple/config.py
  - id: openwiki-source-09824a81d03cf0e16777736f
    resource: repo://src/me_temple/vectorize.py
  - id: openwiki-source-5a41be00d4dd21b6b9ed7bcb
    resource: repo://src/me_windsor/vectorize.py
generated: { by: "openwiki/0.9.0", at: "2026-12-06T14:35:40.650Z" }
---

# Raster Parcel Extraction: Watershed Vectorization and Non-Parcel Filters

The raster towns (Windsor, Newfield, Parsonsfield, Cornish, Leeds, Otisfield,
Temple, Livermore) start from PDFs whose parcel linework is a **baked-in image** —
a 1-bit CCITT or flattened RGB raster in which `page.get_drawings()` returns
nothing usable. Their geometry is recovered purely by image processing in each
town's `vectorize.py`: the sheet's grayscale face is cropped to the neatline,
binarized into a binary ink mask, morphologically sealed into continuous walls,
partitioned into one basin per parcel by `cv2.watershed`, and traced into rings
that are written to `data/<town>/work/<sheet>.polys.json` in **cropped-frame
pixel** coordinates (real-world scale is applied later from `calibrate`).

Two methods share the stage-3 slot, in a clear lineage:

| Method | Towns | Idea |
|---|---|---|
| **Region polygonization** | Windsor, Parsonsfield | Each enclosed white region is a candidate parcel; the largest background component (the connected road/exterior network) is dropped. Gaps in boundary lines are the failure mode. |
| **Watershed tiling** | Newfield, Leeds, Otisfield, Temple, Livermore | Tile the whole face into basins seeded by distance-transform cores, so no parcel can leak into the road network. |
| **Road-sealing watershed + neck recovery** | Cornish | Seal road corridors as walls, flood the exterior, then *recover* interior parcels the flood swallowed by cutting at distance-transform "necks". |

All three are documented in the
[Pipeline Stage Map](../architecture/pipeline-stages.md); this page covers the
raster branch only (the born-digital towns read `page.get_drawings()` instead —
see [Parcel Extraction: Vector](../concepts/parcel-extraction-vector.md)).

## The core watershed sequence

The watershed method (Newfield lineage, reused by Leeds, Otisfield, Temple,
Livermore) exists because *"enclosed white region = parcel, drop the largest
background = road"* loses every large rural lot whose boundary has **one gap at a
road frontage**: the lot's interior merges into the open road corridor and is
dropped with it (Newfield's naive approach topped out near ~44% coverage). The
fix is to stop asking "which regions are enclosed?" and instead **partition the
whole face**:

```mermaid
flowchart TD
    A["Grayscale sheet face, cropped to neatline"] --> B["Binarize ink: face &lt; INK_THRESH"]
    B --> C["Clear tiny specks (noise, text dots)"]
    C --> D["Seal gaps: morphological close + directional dash-bridge"]
    D --> E["Optional: seal dense-ink title block, legend, stippled water as walls"]
    E --> F["Distance transform over the free space"]
    F --> G["Cores = components of DT &gt; neck"]
    G --> H["cv2.watershed from core markers, flooded on the grayscale image"]
    H --> I["Trace each basin with RETR_CCOMP"]
    I --> J["Keep a hole only where another basin's centroid sits inside"]
    J --> K{"Non-parcel rejection filters"}
    K -- "area / sliver / textblock" --> X["Reject basin"]
    K -- "road ribbon / lettering / container" --> X
    K -- "passes all" --> Y["Parcel ring in full-image pixel coordinates"]
```

*The watershed vectorization sequence: binarize → seal → core-seed → watershed →
basin tracing with RETR_CCOMP → rejection filters → parcel rings.*

Step by step (representative: `src/me_newfield/vectorize.py`):

1. **Binarize ink.** `ink = face < C.INK_THRESH` — a grayscale threshold, not a
   fixed 128. **The threshold is the key knob.** It varies per town with the scan
   quality: Leeds/Otisfield `140`, Temple `150`, Newfield `160`, and
   **Parsonsfield `195`**, because the 1976 linework is faint and anti-aliased —
   a strict `<128` leaves boundaries broken and lets large parcels leak together.
   Cornish and Livermore pick the threshold from the raster class instead
   (`flattened` RGB sheets get ~160–165, crisp 1-bit sheets ~128–135, in their own
   `build_walls`).
2. **Clear specks.** Connected components smaller than a dpi-scaled area
   (`max(4, (dpi/400)² · 6)` px) are zeroed so text dots and scan noise don't
   fragment the line work into fake basins.
3. **Seal boundary gaps.** An isotropic `MORPH_CLOSE` with an ellipse kernel
   (`max(5, dpi/90)`) bridges hairline breaks, then two short **directional
   closes** (horizontal and vertical rectangles of `max(11, dpi/26)` px) bridge
   dashed lot lines. Parsonsfield uses deliberately wider kernels (`dpi/40`
   isotropic, `dpi/13` directional) because its faint lines break more often; the
   watershed later re-separates any parcels the aggressive sealing merges.
4. **Distance-transform cores.** `cv2.distanceTransform` over the whole free
   (non-wall) space; `cores = DT > neck` where `neck = max(4, dpi/55)`. A parcel
   interior is a distance-transform maximum, so each wide lot yields exactly one
   core while thin road corridors and casing strips fall below the threshold and
   seed nothing. Livermore frames the same idea from the physical side:
   `CORE_RADIUS_FT = 16.0`, *"~just above a drawn road half-width"*.
5. **Watershed.** The cores become integer markers and `cv2.watershed` floods
   them back to the original ink ridges on the grayscale face. The result is a
   **partition of the sheet**: basins are disjoint by construction, so there are
   **zero within-sheet overlaps by construction** — no post-hoc overlap cleanup
   is needed at this stage.
6. **Trace basins with `RETR_CCOMP`.** Each basin is traced as
   outer-ring + holes so an enclosing lot becomes a polygon *with a hole* where
   an inner parcel sits, rather than overlapping it. One refinement keeps the
   coverage honest without reintroducing overlap: **a hole is kept only where
   another basin's marker occupies it** (the hole centroid is sampled in the
   marker image); holes that are road/exterior/noise leftovers are filled, buying
   coverage without overlap.

### The region methods and their ceilings

Windsor (`src/me_windsor/vectorize.py`) is the pre-watershed baseline: close the
ink, 4-connectivity connected components of the background, **drop the largest
component** as "road network + exterior", keep the rest subject to area and
inscribed-radius filters. It works, and it sets the ceiling the watershed towns
beat: Windsor reports ~67% coverage because every big road-fronting rural lot
with one gap leaks into that largest blob. Parsonsfield keeps the region/exterior
framing (flood from the border to define a single "exterior" sink = roads, river,
margins, off-town content) but adds watershed cores for the interior, so it gets
disjointness plus the honest **roads-excluded vs. lots-to-centreline** coverage
split its README documents.

## Cornish: road sealing, exterior flood, and neck cutting

Cornish (`src/me_cornish/vectorize.py`) attacks road leakage head-on and is the
only town that *seals the roads themselves*. Its docstring names the dominant
coverage-loss mode — ROAD LEAKAGE — and its five-step recipe:

1. **Walls**: same binarize/speck/close/dash-bridge as above (`ROAD_SEAL_FT = 20.0`,
   roughly half the typical drawn road corridor).
2. **Seal**: any white pixel within `R = ROAD_SEAL_FT / ft_per_px` of a wall
   becomes wall. This fills the thin road corridors **and, crucially, the road
   intersections**, so every parcel becomes a disconnected white "core", eroded
   inward by R, separated from neighbours and exterior.
3. **Exterior by flood fill**, not by "largest component": connected components
   of the remaining free space; cores touching the frame border are the exterior
   (off-town + un-parcelled margins), the rest are parcel cores.
4. **Watershed** from those seeds back to the original ink ridges — parcels
   regrow to their drawn boundaries and meet neighbours at road midlines.
5. **Neck cutting (recovery)**: the exterior flood reaches some interior parcels
   through thin gap "necks" and swallows them. Cornish distance-transforms the
   exterior mask, keeps `DT > RECOVER_NECK_FT` (55 ft) as the *true* exterior core,
   and every other component that does **not** touch the frame border and is above
   a ~0.05-acre core floor becomes a **fresh watershed marker**, with the necks
   blanked to unknown. One watershed pass then grows both the true exterior and
   the recovered lots.

This refinement is what lifted Cornish from **~64% (a naïve region method) to
~82% coverage** (measured 81.3% of 14,317.5 geodesic acres; see
`src/me_cornish/README.md`), beating the comparable Windsor layer's 67%. The
residual shortfall is structural, not tunable: the largest rural lots are drawn
with open/dashed boundaries that no region method can enclose, and Cornish leaves
them as honest gaps rather than fabricating them.

## Leeds: dense-ink mask for title blocks, legends, stippled water

Leeds (`src/me_leeds/vectorize.py`) runs the standard watershed but adds a
**dense-ink mask** for the printed furniture on its Sewall sheets: each sheet
carries a bottom-centre title block, a bottom-left legend, and **stippled water**
(Androscoggin Lake's edge stipple). Unmasked, these regions vectorize into giant
fake parcels or fragment the real ones. `textblock_walls()`:

- restricts attention to a **bottom band** (bottom 24% of the face — Leeds;
  Temple uses 26%, Otisfield 20%, each matching where its furniture sits);
- box-blurs the band with a ~0.7-inch kernel and marks pixels of local ink
  **density > 0.20** as dense text (title/legend/stipple text inks ~20–40% of
  local area; open parcel linework is < ~8%);
- morphologically closes the mask, **keeps only components ≥ ~0.81 in²** (so a
  dense cluster of small lot labels isn't sealed), dilates it, and ORs it into
  the wall mask.

A second, coarser guard operates after tiling: any basin that is **>50% inside
the textblock mask** is rejected (`rej["textblock"]`). Water itself is never
resolved at the raster stage — Leeds excludes it authoritatively later with the
TIGER AREAWATER mask, so coverage is measured against land only.

Temple applies the identical `textblock_walls` mechanism to its title block and
assessor's note; Otisfield does the same for its title block/legend. Windsor,
Newfield, Parsonsfield, Cornish, and Livermore do not (their crops and frame
handling leave the furniture outside the face or it doesn't vectorize badly).

## The standing non-parcel requirement, and how each filter enforces it

Across all towns the user requirement is invariant: **never emit roads/right-of-way,
water, or alphanumeric map lettering as parcels.** Since the watershed deliberately
*absorbs* road corridors to their centreline, every rejected basin's land must be
reclaimed later — and it is, by the downstream **gap-fill**: each town's
georeference/clip stage grows every still-empty land pixel to its nearest parcel
label (Leeds `fill_gaps` in `clip.py`, Livermore's gap-fill inside
`georeference.py`), so roads become part of the flanking lots (lots run to the road
centreline) and coverage stays high *without* roads ever being a parcel.

The raster-stage rejection filters, as a standing rule set:

| Filter | Rule | Where it lives |
|---|---|---|
| **Area floor/ceiling** | Drop basins below `MIN_PARCEL_FT2` (Newfield 4000 ft² ≈ 0.09 ac; Temple 0.12 ac; Leeds/Otisfield 0.18 ac; Cornish/Livermore use 0.02–0.04 ac) or above a page-fraction cap (~0.92–0.985 of the face) | every `vectorize.py` |
| **Inscribed-radius sliver test** | Drop a basin whose max inscribed radius (`cv2.distanceTransform(...).max()`) is below a floor — road casings, stream traces, thin river outlines are thin *everywhere* (12 ft floor in Newfield/Leeds/Temple; 16 ft in Livermore) | every `vectorize.py` |
| **Road-ribbon test** | Two dialects. **min-area-rect**: `aspect > ROAD_ASPECT (5–6)` **and** short side `< ROAD_MAX_WIDTH_FT (70–80 ft)` — tied to small width so big *irregular* but wide lots survive (Cornish, Livermore). **Inscribed-radius**: `dmax < ROAD_SLIVER_HALFWIDTH_FT (18–22 ft)` or (`dmax < ROAD_NARROW_HALFWIDTH_FT (30–40 ft)` and Polsby-Popper compactness `< 0.20`) — Newfield/Leeds/Otisfield/Temple | Cornish, Livermore, Newfield, Leeds, Otisfield, Temple |
| **Text-lettering test** | Map lettering traces as a **small, low-compactness snaking outline**: reject when Polsby-Popper `4πA/P² < TEXT_MAX_COMPACT (0.11–0.12)` **and** area `< TEXT_MAX_ACRES (0.8–1.0 ac)`; the size cap protects large irregular real lots (river-following woodlots, long panhandles), which can also have low compactness | Cornish, Livermore |
| **Dense-text-block test** | Basins mostly (>50%) inside the sealed title-block/legend/stipple mask are rejected | Leeds, Temple, Otisfield |
| **Container filter** | A boundary curve or block outline that closes into one basin **enclosing many real lots is not a lot**: reject any basin whose polygon contains the centroids of ≥ `CONTAINER_MIN_ENCLOSED` other basins (4 in Leeds/Otisfield, 5 in Temple), tested with a Shapely `STRtree` over centroids. In Leeds this kills the **zoning-district boundary curves** — the big rounded blobs around the LR/RR/PA letters — and block outlines; a real large rural lot encloses 0 | Leeds, Temple, Otisfield |
| **Water-snake test** | Large + very concave snaking outlines (solidity `< 0.10` and area `> 80×` the min-area floor) are river/stream traces, not parcels | Cornish |

Leeds' zoning blobs are the canonical container-filter case: overprinted zoning
curves close into basins that geographically *contain* dozens of real lots; the
filter drops the blob and the gap-fill hands its land back to the inner lots.

## Downstream handoff: pixels → fabric

`vectorize.py` ends at per-sheet rings in pixel space plus honest bookkeeping
(`n_parcels`, `total_acres` at map scale, and a `rejected` dict counting every
filter's kills — `area`, `sliver`, `road`, `text`, `textblock`, `container`,
`water`, `degenerate`). Nothing downstream re-derives geometry from the image:

- `georeference`/`assemble`/`clip` transform rings into UTM at the calibrated
  `ft_per_px`, then run the **gap-fill** (nearest-parcel grow over empty land
  pixels) that reclaims rejected-road territory and closes seam gaps;
- overlap-freedom is re-established *fabric-wide* (across sheet seams too): Leeds'
  `fill_gaps` re-rasterizes the whole land domain, re-traces labels with
  `RETR_CCOMP`, and carves 1-px seams between differently-labelled neighbours so
  adjacent parcels share a boundary exactly; Livermore's georeference does the
  same over a 3.5 m/px fabric raster with a sheet-Voronoi first pass;
- `clip.py` intersects the fabric with the cousub and excludes in-town water, so
  no open-water "parcel" survives;
- `validate.py` then measures overlaps, containment, geodesic coverage, and
  area/acreage reconciliation honestly rather than fixing gaps by fabrication.

## Invariants and failure semantics

- **Disjointness is structural, not repaired.** Watershed basins partition the
  image, and `RETR_CCOMP` + the "hole only where another basin lives" rule make
  nesting overlap-free. Every town reports 0 overlapping pairs / 0 acres after
  assembly.
- **The threshold and the seal kernels are the tuning surface; everything else is
  geometry.** Faint scans need a high `INK_THRESH` (Parsonsfield 195) and wider
  seals; crisp 1-bit sheets tolerate tighter ones. A too-low threshold breaks
  walls (leakage returns); a too-high one thickens lines into neighbouring parcels.
- **Rejection never deletes coverage.** Every filter only re-classifies a basin;
  the gap-fill downstream converts the freed land into adjacent-lot area. That is
  why "roads excluded" costs *edge* coverage (Parsonsfield's honest ~35% vs ~99%
  lots-to-centreline split) rather than losing whole lots.
- **Failure mode without sealing**: a single undetected frontage gap leaks a lot
  into the exterior — this is exactly the Windsor ~67% ceiling, and the reason
  Cornish seals intersections (not just corridors) and adds neck cutting.
- **Standalone runs**: each `vectorize.py` reads the previous stage's on-disk
  artifacts (`<sheet>.frame.json` / `render.json` + `calib.json` from render and
  calibrate) and a missing prerequisite fails at file-open; `--dbg` renders a QA
  overlay of kept polygons (red = touches the sheet edge) under `qa/<town>/vectorize/`.

## See also

- [Pipeline Stage Map](../architecture/pipeline-stages.md) — where stage 3 sits in each town's `run_all.py`.
- [Parcel Extraction: Vector](../concepts/parcel-extraction-vector.md) — the born-digital sibling method.
- [Raster Digitizers](../towns/raster-digitizers.md) — per-town raster facts and results.
- [Georeferencing](../concepts/georeferencing.md) — how the pixel rings get placed and gap-filled.
