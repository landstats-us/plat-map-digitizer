# Files

- [Adding a New Town Digitizer](add-a-new-town.md) - Step-by-step change guide for extending the Maine plat-map digitizer repo — inspect the new town's PDFs first, copy the self-contained package pattern, pick the raster or vector path and placement strategy, wire config.py, and stand up the index/layout, clip, validate, and build_app stages.
- [Running a Town Pipeline End-to-End](run-pipeline.md) - How to set up dependencies, download source PDFs, run each town's stage-by-stage pipeline (download → render/vectorize → georeference → validate → viewer), and serve the Leaflet viewer locally.
- [Validation, QA Renders, and Acceptance Criteria](validation-and-qa.md) - How every town's digitized parcel fabric is checked — standard metrics (overlaps, containment, coverage, area/dimension reconciliation), the qa/<town>/validation_report.json output, qa_overlay.py render checks, the water-excluded land coverage convention, and the target thresholds each town reports against.
