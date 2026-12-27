"""Parse the embedded 'Tax Lot Information' tables from 2026_Tax_Map_Set.pdf.

New Canada has no standalone downloadable real-estate tax commitment book online;
each tax map sheet (Maps 1, 2A, 2B, 2C, 3) embeds a vector table listing Lot,
Owner Name, Deed Book, and Deed Page for small lots whose full text does not
fit on the map face.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict

import pymupdf

from .config import INTERMEDIATE_DIR, SHEET_PAGES, SHEET_TABLES_JSON, TAX_MAP_PDF

LOT_RE = re.compile(r"^\d+[A-Z]?$")
NUM_RE = re.compile(r"^\d+$")


def normalize_lot(raw: str) -> str:
    return re.sub(r"\s+", "", raw.strip().upper())


def parse_sheet_table(page: pymupdf.Page, map_name: str) -> list[dict]:
    """Parse right-panel 'Tax Lot Information' table rows from a tax map page."""
    spans = []
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            for s in ln.get("spans", []):
                txt = s["text"].strip()
                if not txt:
                    continue
                x0, y0, x1, y1 = s["bbox"]
                # Right panel table sits above the legend (y < 1200) and right of x=2590
                if x0 >= 2590 and 95 <= y0 <= 1180:
                    spans.append((y0, x0, x1, txt))

    spans.sort(key=lambda t: (round(t[0], 1), t[1]))

    # Group spans into horizontal visual lines (tolerance 4.5 pts)
    lines: list[list[tuple[float, float, float, str]]] = []
    for sp in spans:
        if not lines or abs(sp[0] - lines[-1][0][0]) > 4.5:
            lines.append([sp])
        else:
            lines[-1].append(sp)

    rows: list[dict] = []
    current: dict | None = None
    for line in lines:
        line.sort(key=lambda t: t[1])
        lot_parts, name_parts, book_parts, page_parts = [], [], [], []
        for y0, x0, x1, txt in line:
            if x0 < 2635:
                lot_parts.append(txt)
            elif x0 < 2748:
                name_parts.append(txt)
            elif x0 < 2784:
                book_parts.append(txt)
            else:
                page_parts.append(txt)

        lot_txt = normalize_lot(" ".join(lot_parts))
        name_txt = " ".join(name_parts).strip()
        book_txt = " ".join(book_parts).strip()
        page_txt = " ".join(page_parts).strip()

        if lot_txt and LOT_RE.match(lot_txt):
            if current is not None:
                rows.append(current)
            current = {
                "map": map_name,
                "lot": lot_txt,
                "owner_parts": [name_txt] if name_txt else [],
                "book": book_txt if book_txt and book_txt != "---" else None,
                "page": page_txt if page_txt and page_txt != "---" else None,
            }
        elif current is not None:
            # Continuation line for wrapped owner name (or book/page if wrapped)
            if name_txt:
                current["owner_parts"].append(name_txt)
            if book_txt and not current["book"] and NUM_RE.match(book_txt):
                current["book"] = book_txt
            if page_txt and not current["page"] and NUM_RE.match(page_txt):
                current["page"] = page_txt

    if current is not None:
        rows.append(current)

    cleaned = []
    for r in rows:
        owner = re.sub(r"\s+", " ", " ".join(r["owner_parts"])).strip()
        # Clean hyphenated wrap like "Lugdon- Bossie" -> "Lugdon-Bossie"
        owner = re.sub(r"-\s+", "-", owner)
        # Clean trailing comma or extra spaces around commas
        owner = re.sub(r"\s+,", ",", owner)
        book = r["book"]
        page_num = r["page"]
        deed_ref = f"Book {book} Page {page_num}" if (book and page_num) else (
            f"Book {book}" if book else None
        )
        cleaned.append(
            {
                "map": r["map"],
                "lot": r["lot"],
                "owner": owner or None,
                "book": book,
                "page": page_num,
                "deed_ref": deed_ref,
            }
        )
    return cleaned


def main() -> None:
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(TAX_MAP_PDF)

    all_rows: list[dict] = []
    by_sheet: dict[str, list[dict]] = {}
    by_key: dict[str, list[dict]] = defaultdict(list)

    for map_name, page_1idx in SHEET_PAGES.items():
        rows = parse_sheet_table(doc[page_1idx - 1], map_name)
        by_sheet[map_name] = rows
        all_rows.extend(rows)
        for r in rows:
            by_key[f"{map_name}-{r['lot']}"].append(r)
        print(f"Map {map_name} (p{page_1idx}): {len(rows)} table rows")

    dups = {k: v for k, v in by_key.items() if len(v) > 1}
    print(f"Total table rows: {len(all_rows)}, unique (map, lot): {len(by_key)}, duplicates: {list(dups.keys())}")
    for k, v in dups.items():
        print(f"  DUP {k}: {v}")

    payload = {
        "source": str(TAX_MAP_PDF.name),
        "total_rows": len(all_rows),
        "unique_keys": len(by_key),
        "by_sheet": by_sheet,
        "by_key": dict(by_key),
    }
    SHEET_TABLES_JSON.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {SHEET_TABLES_JSON}")


if __name__ == "__main__":
    main()
