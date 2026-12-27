# Van Buren, Maine (`acquire.vanburen_me`)

Automated digitization of the Town of Van Buren, Maine (Aroostook County, `cosbidfp=2300378570`) municipal tax maps joined to the official 2023–24 TRIO Real Estate Tax Commitment Book.

## Sources
- **Official website:** https://www.vanburenmaine.com/
- **Assessor's Office / Tax Maps & Commitments:** https://www.vanburenmaine.com/government/assessor_s_office.php
- **Tax maps (31 PDFs: 2 index maps + 29 parcel sheets):** `CoverMap_1.pdf`, `CoverMap_2.pdf`, `Map_1.pdf`–`Map_25.pdf` including `3A`, `12A`, `12B`, `18B`, `18C` (digitized from April 1, 2003 revision, updated 2013; rasterized at 450 DPI, 7650×4950 px).
  - Rural sheets `1`–`11`: `1" = 500'` nominal (~`0.757 m/px` empirical).
  - Urban/inset sheets `3A`, `12A`, `12B`, `13`–`25`: `1" = 100'` nominal (~`0.152 m/px` empirical).
- **Tax roll / commitment book:** `VB_2023-24_RE_Tax_Commitment.pdf` (09/05/2023, mill rate `20.500`, 234 pages, 1,347 accounts / 1,345 with map-lot IDs; parsed totals match printed Final Totals to the exact penny: Land `$15,744,142`, Building `$63,023,528`, Exempt `$13,296,500`, Total `$65,471,170`, Tax `$1,340,498.45`).
- **Reference data:** Town boundary from `public.scratch_me_cousub` (`cosbidfp = '2300378570'`, 22,365.1 ac UTM 19N); TIGER/Line 2024 Aroostook County edges clipped to town + 1.2 km buffer (`data/vanburen/reference/tiger_edges_utm.geojson`).

## Pipeline (`src/me_vanburen/`)
1. `parse_tax_roll.py` — Parses the 234-page TRIO PDF into `data/vanburen/intermediate/tax_roll.json` with exact Final Totals reconciliation.
2. `georeference.py` — Measures neatlines and compass-rose north arrows on all 29 sheets, then fits similarity transforms (`tx, ty, m_per_px, rot_deg`) against sheet-specific named TIGER roads, rail, St. John River hydro, and town boundary (`data/vanburen/intermediate/transforms.json`). `M12A` is pinned directly to the `State St` / `Tower Dr` intersection and bearing.
3. `vectorize.py` — Masks outside each neatline, bridges collinear dashed match lines via `HoughLinesP`, applies light morphological closing (`7×7`), flood-fills backgrounds, extracts closed contours to `EPSG:26919`, carves island lots as holes, and filters road/rail ROW corridors (`data/vanburen/intermediate/raw_polys/`).
4. `ocr_labels.py` — Reads bold lot numbers using local `glm-ocr` (`http://localhost:8000/v1/chat/completions`, `<= 4` workers) with native `"Text Recognition:"` prompt and morphological border restoration so digits touching the close kernel are preserved.
5. `ocr_refine.py` — Targeted second-pass multi-crop `glm-ocr` (`<= 4` workers) on unmatched/missing polygons (full polygon resized to 1024 px + up to 3 compact bold text clusters, recovering +62 additional tax-roll lots including 100% on `M12A`, `M12B`, `M18B`, `M18C`).
6. `clip_merge.py` — Merges split multi-part parcels, enforces urban/inset-over-rural priority and TIGER town boundary clipping, runs interior-hole sliver guard + strict STRtree zero-overlap passes, validates WGS84 geometries via `make_valid`, joins 2023–24 commitment attributes, and writes `output/vanburen/parcels.geojsonl` + `output/vanburen/sheets/sheet_<S>.geojsonl`.
7. `validate.py` — Produces `qa/vanburen/validation_report.json` and `qa/vanburen/final_parcels_vs_tiger.png`.
8. `load_db.py` — Loads validated `MultiPolygon` features (`EPSG:4326`) into `acquire.vanburen_me` with `id integer primary key` and indexes on `geom`, `parcelid`, `map`, `tax_account`, and `owner`.

## Validation Summary
- **Parcels loaded:** `1,757` (`1,757` unique `parcelid`)
- **Exact tax-roll matches:** `1,070 / 1,345` mapped roll PIDs (`79.55%`), covering `81.84%` of total assessed value
- **Geometry checks:** `0` invalid, `0` empty, `0` pairwise overlaps `> 1 m²` (`0.0 m²`), `0.0 ac` outside town boundary
- **Area coverage:** `18,788.2 ac` (`95.1%` of `19,765.5 ac` tax-roll acreage; `84.0%` of `22,365.1 ac` TIGER town area — gap is primarily St. John River channel, roads, rail, and unmapped civic/ROW areas)
- **Area ratio (`calcacres / taxacres`):** median `0.924` (`67.1%` within ±20%, `83.4%` within ±50%)
- **Interior holes:** `569` total (`325` flagged as narrow slivers < 5,000 m²; remaining are mostly road/rail/brook corridors and unmapped cutouts)

## Caveats & Follow-up
- Note the 10-year vintage gap between the 2003/2013 tax maps and the 2023–24 commitment book; several large labeled map lots (e.g., `4-4`, `4-17`, `4-21`, `3-37`, `3-30`, `6-27`, `6-25B`, `5-12`, `5-32`, `1-20`) do not appear in the taxable commitment book (tax-exempt municipal/state/utility/conservation land or subsequently consolidated/renumbered parcels) and are preserved as `tax_roll_match = 'unmatched'`.
- Two commitment accounts (`796`, `1261`) lack a map-lot reference in the PDF.
- Maps `M2` (48/85 roll lots initially), `M8` (40/72), and `M3` (32/42) contain dense split/subdivided rural lots and original-lotting lines; manual review or individual tax-card cross-referencing (also posted on the town's assessor page) could further lift match rates on those three sheets.
- Note: `http://vanburenmaine.org/Parcels/index.html` (linked from the town page) is a dead parked domain redirecting to `/lander`; Maine GeoLibrary does not serve parcel polygons for Van Buren.
