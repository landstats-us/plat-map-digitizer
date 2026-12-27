"""Run the full Town of Kenduskeag, ME tax-map digitization pipeline end-to-end."""
from __future__ import annotations
import calibrate
import parse_tax_roll
import vectorize
import georeference
import ocr_labels
import build_topology
import validate
import build_app


def main():
    print("=== 1. Parse & reconcile 2026 Real Estate Tax Commitment Book ===")
    parse_tax_roll.parse_commitment()
    print("=== 2. Calibrate neatlines & north arrows ===")
    calibrate.main()
    print("=== 3. Vectorize all 10 sheets (Maps 1-9 rural, Map 10 village) ===")
    vectorize.main()
    print("=== 4. Georeference sheets to TIGER boundary, roads & Kenduskeag Stream ===")
    georeference.main()
    print("=== 5. OCR parcel labels via local glm-ocr ===")
    ocr_labels.main()
    print("=== 6. Build zero-leak shared-arc coverage & link 2026 commitment book ===")
    build_topology.run()
    print("=== 7. Validate final GeoJSONL ===")
    validate.validate()
    print("=== 8. Build standalone Leaflet viewer.html ===")
    build_app.build()


if __name__ == "__main__":
    main()
