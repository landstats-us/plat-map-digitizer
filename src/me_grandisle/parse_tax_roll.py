"""Tax roll / commitment book availability note for Grand Isle, Maine.

The Town of Grand Isle does not publish a downloadable real-estate tax commitment book
or tax roll PDF online (checked https://grandislemaine.com/, /online-payments,
/contact-us, /accessibility, maineassessment.com, hamlinassociatesinc.com, and NMDC).
Maine ePayment (sid=1895) is a payment-only portal.

However, every parcel on Matthew MacDonald's 2018 AutoCAD-exported tax maps prints
the parcel ID (`map/lot`), owner name, and Northern Aroostook Registry deed reference
(`book/page`) directly inside the parcel. Those attributes are extracted directly from
the high-DPI vector PDFs by `ocr_labels.py`.
"""
from __future__ import annotations
import json
import os
import config as C


def main():
    C.ensure_dirs()
    meta = {
        "town": C.TOWN_NAME,
        "cosbidfp": C.COUSUB_FULL,
        "official_website": C.OFFICIAL_WEBSITE,
        "maps_url": C.MAPS_PAGE_URL,
        "commitment_url": None,
        "source": "embedded_map_labels",
        "note": "No online tax commitment book PDF published; map/lot, owner, and deed book/page extracted from 2018 vector PDFs via local glm-ocr.",
    }
    out = os.path.join(C.WORK_DIR, "tax_roll_meta.json")
    with open(out, "w") as f:
        json.dump(meta, f, indent=2)
    print("Saved", out)


if __name__ == "__main__":
    main()
