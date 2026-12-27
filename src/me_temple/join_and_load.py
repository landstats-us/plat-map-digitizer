"""Join Temple's 13-sheet digitized parcels (R1..R9 + U1/U2/U4/U6) with:
  - glm-ocr per-parcel labels (data/temple/work/glm_ocr_cache.json) + cached Tesseract
  - 2026 Town of Temple CAMA cards from jeodonnell.com (703/703 accounts)
Then verify topology (0 invalid, 0 overlaps > 1 m^2), render QA figures using
matplotlib PathPatch + Path([exterior, *interiors]), write qa/temple/validation_report.json,
and load acquire.temple_me (id integer primary key, EPSG:4326 MultiPolygon).
"""
from __future__ import annotations
import csv
import json
import os
import re
import sys
import numpy as np
import openpyxl
import psycopg2
from psycopg2.extras import execute_values
from shapely.geometry import shape, mapping, Polygon, MultiPolygon
from shapely.ops import unary_union
from shapely.strtree import STRtree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path
import config as C
import geo_utils as G
import ocr_glm_labels as OGL

DB_TABLE = "acquire.temple_me"
SOURCE_URL = "https://townoftemple.org/tax-maps/"
TAX_ROLL_URL = "https://jeodonnell.com/cama/temple/"
TAX_YEAR = 2026
COMMITMENT_DATE = "2026-10-08"
DUE_DATE = "2026-11-30"
TAX_RATE = 0.010000
CERTIFIED_RATIO = 1.00

SHEET_TO_PAGE = {s: i + 1 for i, s in enumerate(C.ALL_SHEETS)}

_BOILERPLATE_PATTERNS = [
    r"acme\s+engineering",
    r"r\.?\s*mitchell\s*&\s*associates",
    r"for\s+assessment\s+purposes",
    r"not\s+for\s+conveyance",
    r"tax\s+assessors\s+of\s+temple",
    r"franklin\s+count?y",
    r"state\s+of\s+maine",
    r"updated\s+(january|march|december)",
    r"scale:\s*1",
]
_BOILERPLATE_RE = re.compile("|".join(_BOILERPLATE_PATTERNS), re.I)


def _scrub_owner(val: str | None) -> tuple[str | None, bool]:
    if not val:
        return None, False
    if _BOILERPLATE_RE.search(val):
        cleaned = _BOILERPLATE_RE.sub("", val).strip(" ,;-")
        return (cleaned or None), True
    return val.strip(), False


def _load_cama():
    p = os.path.join(C.REF_DIR, "jeo_cama_cards.jsonl")
    cards = {}
    by_sheet = {}
    for line in open(p):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("error"):
            continue
        k = r["key"]
        cards[k] = r
        parts = k.split("-")
        if len(parts) >= 3:
            sh = f"{parts[0]}{int(parts[1])}"
            by_sheet.setdefault(sh, {})[k] = r
    return cards, by_sheet


def _parent_key(key: str) -> str | None:
    """R-02-002-W-07 -> R-02-002, R-06-075-H -> R-06-075, R-04-001-A -> R-04-001."""
    parts = key.split("-")
    if len(parts) >= 4:
        return "-".join(parts[:3])
    return None


def _canon_sheet_key(sheet: str, raw_lot: str | None, valid_keys: dict[str, dict]) -> list[str]:
    if not raw_lot:
        return []
    out = []
    for ck in OGL._canon_key(sheet, raw_lot):
        if ck in valid_keys and ck not in out:
            out.append(ck)
    return out


def _sec_dict(card: dict, reason: str) -> dict:
    return {
        "key": card["key"],
        "tax_account": card.get("tax_account"),
        "owner": card.get("owner"),
        "taxacres": card.get("taxacres"),
        "land_value": card.get("land_value"),
        "building_value": card.get("building_value"),
        "exempt_value": card.get("exempt_value"),
        "total_value": card.get("total_real_value"),
        "net_taxable_value": card.get("net_taxable_value"),
        "tax_amount": card.get("tax_amount"),
        "deed_ref": card.get("deed_ref"),
        "tree_growth": bool(card.get("tree_growth", False)),
        "reason": reason,
    }


def _effective_acres(cards: dict) -> dict[str, float]:
    """Sum base parcel taxacres + all descendant sub-account taxacres (e.g. R-02-002*)."""
    eff = {k: float(c.get("taxacres") or 0.0) for k, c in cards.items()}
    for k, c in cards.items():
        parts = k.split("-")
        if len(parts) >= 4:
            parent = "-".join(parts[:3])
            if parent in eff:
                eff[parent] += float(c.get("taxacres") or 0.0)
    return eff


def _area_score(geom_ac: float, card: dict, eff_ac: float, printed_ac: float | None = None) -> float:
    """Lower is better. Uses printed acreage when available & reasonable, otherwise effective taxacres."""
    ref = eff_ac
    # For multi-sheet roll-up parents (e.g. R-02-002 whose 83 sub-accounts span 5,375 ac across sheets)
    # prefer printed acreage or geom_ac closeness directly to the drawn lot!
    if printed_ac and printed_ac >= 0.5:
        if ref <= 0 or abs(np.log(max(0.1, ref) / printed_ac)) > 1.2:
            ref = printed_ac
    if ref <= 0:
        # Cross-sheet $0 / 0-acre pointer records (e.g. R-02-011, R-04-006): prefer larger basin
        return 50.0 / (1.0 + geom_ac)
    if geom_ac <= 0:
        return 999.0
    return abs(np.log(geom_ac / ref))


def link_parcels(feats: list[dict], cards: dict, by_sheet: dict, ocr_cache: dict):
    eff_acres = _effective_acres(cards)
    # Step 1: Collect candidate CAMA keys per feature from glm-ocr + cached Tesseract
    cands_per_feat = []
    for f in feats:
        pr = f["properties"]
        sh = pr["map"]
        rid = pr.get("raw_id")
        valid = by_sheet.get(sh, {})
        ocr_rec = ocr_cache.get(f"{sh}:{rid}", {}) if (rid is not None and rid >= 0) else {}
        ocr_txt = ocr_rec.get("text", "")
        if ocr_txt and OGL._HALLUCINATION_RE.search(ocr_txt):
            ocr_txt = ""
        best_glm, ac_glm, hits_glm = OGL.parse_ocr_text(sh, ocr_txt, valid)
        # Keep Tesseract fallback too
        tess_lot = pr.get("lot_id")
        hits_tess = _canon_sheet_key(sh, tess_lot, valid)
        all_hits = []
        for k in hits_glm + hits_tess:
            if k not in all_hits:
                all_hits.append(k)
        ac_label = ac_glm if ac_glm is not None else pr.get("acreage_label")
        # For restored R2 Lot 11, force exact match to R-02-011
        if sh == "R2" and rid == -11 and "R-02-011" in valid:
            hits_glm = ["R-02-011"]
            all_hits = ["R-02-011"]
            ac_label = 472.0
            ocr_txt = "[restored R2 Lot 11 interior hole]"
        # Explicit R-02-002 cross-sheet total text check (glm-ocr truncated "1163" to "11")
        if sh == "R2" and ocr_txt and "R2-2" in ocr_txt.replace(" ", "") and "R-02-002" in valid:
            if "R-02-002" not in hits_glm:
                hits_glm.insert(0, "R-02-002")
            if "R-02-002" not in all_hits:
                all_hits.insert(0, "R-02-002")
            if float(pr.get("area_acres_geom") or 0) > 500:
                ac_label = 1163.0
        raw_lbl = None
        if ocr_txt:
            raw_lbl = " | ".join(l.strip() for l in ocr_txt.splitlines() if l.strip())[:160]
        elif tess_lot:
            raw_lbl = str(tess_lot)
        cands_per_feat.append({
            "hits_glm": hits_glm,
            "hits_tess": hits_tess,
            "all_hits": all_hits,
            "ac_label": ac_label,
            "raw_lbl": raw_lbl,
            "ocr_txt": ocr_txt,
            "best_glm": best_glm,
            "tess_lot": tess_lot,
        })

    assigned_feat: dict[int, tuple[str, str]] = {}   # feat_idx -> (cama_key, match_type)
    assigned_key: dict[str, int] = {}                # cama_key -> feat_idx

    # Tier 1: strict glm-ocr matches FIRST (Tesseract can NEVER steal from glm-ocr!)
    t1_pairs = []
    for i, f in enumerate(feats):
        gac = float(f["properties"].get("area_acres_geom") or 0.0)
        info = cands_per_feat[i]
        n_glm = len(info["hits_glm"])
        for k in info["hits_glm"]:
            card = cards[k]
            eac = eff_acres.get(k, 0.0)
            sc = _area_score(gac, card, eac, info["ac_label"])
            # For R-02-002 (multi-sheet parent > 500 ac drawn), reward largest matching basin strongly
            if k == "R-02-002" and gac > 500:
                sc -= 2.0
            # Slight bonus for unambiguous single-token parcel
            if n_glm == 1:
                sc -= 0.30
            t1_pairs.append((sc, i, k))
    t1_pairs.sort(key=lambda x: x[0])
    for sc, i, k in t1_pairs:
        if i in assigned_feat or k in assigned_key:
            continue
        card = cards[k]
        gac = float(feats[i]["properties"].get("area_acres_geom") or 0.0)
        eac = eff_acres.get(k, 0.0)
        tax_ac = card.get("taxacres") or 0.0
        # Guard against tiny sliver stealing a huge lot (unless multi-sheet parent where printed_ac fits)
        if eac >= 1.0 and gac > 0 and k != "R-02-002":
            ratio_e = gac / eac
            ratio_p = (gac / info_ac) if (info_ac := cands_per_feat[i]["ac_label"]) and info_ac > 0 else ratio_e
            if (ratio_e > 12.0 or ratio_e < 0.08) and (ratio_p > 3.0 or ratio_p < 0.33):
                # Allow parent parcel with sub-lot acres if base taxacres matches
                if not (tax_ac > 0 and 0.15 <= gac / tax_ac <= 6.0):
                    continue
        assigned_feat[i] = (k, "exact_glm")
        assigned_key[k] = i

    # Tier 2: truncated suffix + acreage cross-check (e.g. "3F2 | 18 AC." -> R-09-023-F2)
    t2_pairs = []
    for i, f in enumerate(feats):
        if i in assigned_feat:
            continue
        sh = f["properties"]["map"]
        gac = float(f["properties"].get("area_acres_geom") or 0.0)
        info = cands_per_feat[i]
        txt = info["ocr_txt"] or ""
        pac = info["ac_label"]
        if not txt or not pac or pac <= 0:
            continue
        valid = by_sheet.get(sh, {})
        for k, card in valid.items():
            if k in assigned_key:
                continue
            tac = card.get("taxacres") or 0.0
            if tac <= 0:
                continue
            if abs(pac - tac) / tac > 0.15:
                continue
            # Require the suffix or digit run of the key to appear in OCR text
            lot_part = "-".join(k.split("-")[2:]).replace("-", "")
            if len(lot_part) >= 2 and (lot_part[-2:].upper() in txt.upper().replace("-", "").replace(" ", "")):
                if 0.4 <= gac / tac <= 2.5:
                    t2_pairs.append((abs(np.log(gac / tac)), i, k))
    t2_pairs.sort(key=lambda x: x[0])
    for sc, i, k in t2_pairs:
        if i in assigned_feat or k in assigned_key:
            continue
        assigned_feat[i] = (k, "exact_glm")
        assigned_key[k] = i

    # Tier 2b: unique exact printed-acreage match (e.g. "60 | 6.64AC" -> R-09-060-D = 6.64 ac)
    # Only fires when base lot digits match AND printed_ac agrees to within 2% AND uniquely!
    for i, f in enumerate(feats):
        if i in assigned_feat:
            continue
        sh = f["properties"]["map"]
        gac = float(f["properties"].get("area_acres_geom") or 0.0)
        info = cands_per_feat[i]
        pac = info["ac_label"]
        txt = (info["ocr_txt"] or "").upper()
        if not pac or pac < 1.0 or pac == round(pac) and pac in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10):
            continue
        valid = by_sheet.get(sh, {})
        cands_2b = []
        for k, card in valid.items():
            if k in assigned_key:
                continue
            tac = card.get("taxacres") or 0.0
            if tac <= 0:
                continue
            if abs(pac - tac) / tac <= 0.02 and 0.45 <= gac / tac <= 2.2:
                base_num = str(int(k.split("-")[2]))
                if re.search(rf"\b{base_num}\b", txt):
                    cands_2b.append(k)
        if len(cands_2b) == 1:
            assigned_feat[i] = (cands_2b[0], "exact_glm")
            assigned_key[cands_2b[0]] = i

    # Tier 3: cached Tesseract fallback for remaining unclaimed keys (strict area guard!)
    t3_pairs = []
    for i, f in enumerate(feats):
        if i in assigned_feat:
            continue
        gac = float(f["properties"].get("area_acres_geom") or 0.0)
        info = cands_per_feat[i]
        for k in info["hits_tess"]:
            if k in assigned_key:
                continue
            eac = eff_acres.get(k, 0.0)
            if eac >= 0.5 and gac > 0:
                ratio = gac / eac
                if ratio > 3.5 or ratio < 0.28:
                    continue
            sc = _area_score(gac, cards[k], eac, info["ac_label"])
            t3_pairs.append((sc, i, k))
    t3_pairs.sort(key=lambda x: x[0])
    for sc, i, k in t3_pairs:
        if i in assigned_feat or k in assigned_key:
            continue
        assigned_feat[i] = (k, "exact_tess")
        assigned_key[k] = i

    # Step 2b: Attach split sibling polygons whose ONLY OCR key is already claimed (primary won!)
    for i, f in enumerate(feats):
        if i in assigned_feat:
            continue
        info = cands_per_feat[i]
        if info["hits_glm"]:
            k0 = info["hits_glm"][0]
            if k0 in assigned_key:
                assigned_feat[i] = (k0, "split_secondary")

    # Step 2c: Also assign remaining unclaimed multi-letter/sub-lot keys ONLY if their exact
    # lot number appears inside the raw OCR text as a second token on a matching parent parcel!
    # Unclaimed sub-accounts (e.g. R-02-002-01..83, R-06-075-H, R-05-046-B) attach to parent's secondary_accounts.
    secondary_by_key: dict[str, list[dict]] = {}
    unmatched_cards = [k for k in sorted(cards) if k not in assigned_key]
    for k in unmatched_cards:
        pk = _parent_key(k)
        if pk and pk in assigned_key:
            secondary_by_key.setdefault(pk, []).append(_sec_dict(cards[k], "sub_account_of_parent"))
        else:
            # Check grandparent (e.g. R-02-002-W-07 -> R-02-002)
            parts = k.split("-")
            if len(parts) >= 5:
                gp = "-".join(parts[:3])
                if gp in assigned_key:
                    secondary_by_key.setdefault(gp, []).append(_sec_dict(cards[k], "sub_account_of_parent"))

    # Also check if a matched parcel had OTHER matched OCR keys on the same sheet that weren't assigned anywhere
    # (e.g. a merged lot drawn as one basin on the 2005 map)
    already_secondary = {s["key"] for lst in secondary_by_key.values() for s in lst}
    for i, f in enumerate(feats):
        if i not in assigned_feat:
            continue
        prim_k, mtype = assigned_feat[i]
        if mtype == "split_secondary":
            continue
        gac = float(f["properties"].get("area_acres_geom") or 0.0)
        prim_ac = cards[prim_k].get("taxacres") or 0.0
        for extra_k in cands_per_feat[i]["hits_glm"]:
            if extra_k != prim_k and extra_k not in assigned_key and extra_k not in already_secondary:
                extra_ac = cards[extra_k].get("taxacres") or 0.0
                # Attach only if the combined acreage fits reasonably well (not a neighboring label leak)
                if extra_ac > 0 and prim_ac > 0 and (gac / (prim_ac + extra_ac)) >= 0.45 and (gac / (prim_ac + extra_ac)) <= 2.2:
                    secondary_by_key.setdefault(prim_k, []).append(_sec_dict(cards[extra_k], "co_located_in_basin"))
                    already_secondary.add(extra_k)

    # Step 3: Build final enriched features with unique parcelid + scrubbed owner
    used_parcelids: dict[str, int] = {}
    scrubbed_count = 0
    enriched = []
    for i, f in enumerate(feats):
        pr = dict(f["properties"])
        sh = pr["map"]
        info = cands_per_feat[i]
        geom_ac = float(pr.get("area_acres_geom") or 0.0)
        g = shape(f["geometry"])
        if not g.is_valid:
            g = g.buffer(0)
        if g.geom_type == "Polygon":
            g = MultiPolygon([g])
        elif g.geom_type == "GeometryCollection":
            polys = [p for p in g.geoms if p.geom_type == "Polygon" and p.area > 0]
            g = MultiPolygon(polys) if polys else MultiPolygon()

        note_parts = []
        if pr.get("raw_id") == -11:
            note_parts.append("restored R2 Lot 11 interior hole")
        if pr.get("is_urban"):
            note_parts.append(f"urban blow-up {sh} placed in R9 cutout")

        if i in assigned_feat:
            ck, mtype = assigned_feat[i]
            card = cards[ck]
            lot_part = "-".join(ck.split("-")[2:])
            base_pid = ck
            cnt = used_parcelids.get(base_pid, 0) + 1
            used_parcelids[base_pid] = cnt
            pid = base_pid if cnt == 1 else f"{base_pid}-P{cnt}"

            owner, was_scrub = _scrub_owner(card.get("owner"))
            if was_scrub:
                scrubbed_count += 1

            is_primary = (mtype != "split_secondary")
            tax_ac = card.get("taxacres")
            area_ratio = round(geom_ac / tax_ac, 4) if (tax_ac and tax_ac > 0) else None
            if mtype == "split_secondary":
                note_parts.append(f"split piece of {ck}")

            sec = secondary_by_key.get(ck) if is_primary else None
            props = {
                "parcelid": pid,
                "map": sh,
                "lot": lot_part,
                "taxacres": tax_ac if is_primary else None,
                "map_acres": info["ac_label"],
                "calcacres": round(geom_ac, 3),
                "area_ratio": area_ratio if is_primary else None,
                "tax_roll_match": mtype,
                "tax_account": card.get("tax_account") if is_primary else None,
                "map_lot_raw": ck,
                "taxyear": TAX_YEAR,
                "owner": owner,
                "mailing_addr": card.get("mailing_addr") if is_primary else None,
                "situs_addr": card.get("situs_addr") if is_primary else None,
                "land_value": card.get("land_value") if is_primary else None,
                "building_value": card.get("building_value") if is_primary else None,
                "exempt_value": card.get("exempt_value") if is_primary else None,
                "total_value": card.get("total_real_value") if is_primary else None,
                "net_taxable_value": card.get("net_taxable_value") if is_primary else None,
                "tax_amount": card.get("tax_amount") if is_primary else None,
                "exemptions": card.get("exemptions") if (is_primary and card.get("exemptions")) else None,
                "deed_ref": card.get("deed_ref") if is_primary else None,
                "owner_since": card.get("owner_since") if is_primary else None,
                "purchase_price": card.get("purchase_price") if is_primary else None,
                "tree_growth": bool(card.get("tree_growth", False)) if is_primary else False,
                "secondary_accounts": sec if sec else None,
                "source_sheet": sh,
                "source_sheets": [sh],
                "label_raw": info["raw_lbl"],
                "label_verified": bool(mtype == "exact_glm"),
                "note": "; ".join(note_parts) if note_parts else None,
                "source_page": SHEET_TO_PAGE[sh],
                "source_url": SOURCE_URL,
                "tax_roll_url": card.get("url") or TAX_ROLL_URL,
            }
        else:
            raw_lot = info["best_glm"] or info["tess_lot"]
            kind = sh[0]
            snum = int(sh[1:])
            base_pid = f"{kind}-{snum:02d}-UNM-{i:03d}"
            cnt = used_parcelids.get(base_pid, 0) + 1
            used_parcelids[base_pid] = cnt
            pid = base_pid if cnt == 1 else f"{base_pid}-P{cnt}"
            props = {
                "parcelid": pid,
                "map": sh,
                "lot": raw_lot,
                "taxacres": None,
                "map_acres": info["ac_label"],
                "calcacres": round(geom_ac, 3),
                "area_ratio": None,
                "tax_roll_match": "unmatched",
                "tax_account": None,
                "map_lot_raw": f"{sh}-{raw_lot}" if raw_lot else None,
                "taxyear": TAX_YEAR,
                "owner": None,
                "mailing_addr": None,
                "situs_addr": None,
                "land_value": None,
                "building_value": None,
                "exempt_value": None,
                "total_value": None,
                "net_taxable_value": None,
                "tax_amount": None,
                "exemptions": None,
                "deed_ref": None,
                "owner_since": None,
                "purchase_price": None,
                "tree_growth": False,
                "secondary_accounts": None,
                "source_sheet": sh,
                "source_sheets": [sh],
                "label_raw": info["raw_lbl"],
                "label_verified": False,
                "note": "; ".join(note_parts) if note_parts else None,
                "source_page": SHEET_TO_PAGE[sh],
                "source_url": SOURCE_URL,
                "tax_roll_url": TAX_ROLL_URL,
            }

        enriched.append({"type": "Feature", "properties": props, "geometry": mapping(g)})

    return enriched, assigned_key, secondary_by_key, scrubbed_count


def _plot_pathpatch(ax, geom, **kw):
    """Render Polygon/MultiPolygon with accurate interior holes using PathPatch."""
    if geom.is_empty:
        return
    polys = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
    for pg in polys:
        if pg.geom_type != "Polygon":
            continue
        rings = [np.asarray(pg.exterior.coords, float)] + [np.asarray(h.coords, float) for h in pg.interiors]
        verts = np.vstack(rings)
        codes = []
        for r in rings:
            codes.append(Path.MOVETO)
            codes.extend([Path.LINETO] * (len(r) - 2))
            codes.append(Path.CLOSEPOLY)
        ax.add_patch(PathPatch(Path(verts, codes), **kw))


def render_final_qa(enriched: list[dict], cou_utm, water_utm, stats: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 9), gridspec_kw={"width_ratios": [1.25, 1.0]})
    color_map = {
        "exact_glm": "#2e7d32",
        "exact_tess": "#66bb6a",
        "split_secondary": "#ffb300",
        "unmatched": "#cfd8dc",
    }
    for ax in (ax1, ax2):
        _plot_pathpatch(ax, cou_utm, facecolor="#f5f5f5", edgecolor="none", zorder=0)
        for ft in enriched:
            g = G.to_utm(shape(ft["geometry"]))
            m = ft["properties"]["tax_roll_match"]
            is_u = ft["properties"]["source_sheet"] in C.URBAN_SHEETS
            ec = "#1b5e20" if is_u else "#37474f"
            lw = 0.55 if is_u else 0.32
            fc = color_map.get(m, "#cfd8dc")
            _plot_pathpatch(ax, g, facecolor=fc, edgecolor=ec, lw=lw, alpha=0.80, zorder=2)
        if not water_utm.is_empty:
            _plot_pathpatch(ax, water_utm, facecolor="#42a5f5", edgecolor="#0d47a1", lw=0.7, alpha=0.90, zorder=3)
        _plot_pathpatch(ax, cou_utm, facecolor="none", edgecolor="black", lw=2.0, zorder=4)
        ax.set_aspect("equal")

    minx, miny, maxx, maxy = cou_utm.bounds
    ax1.set_xlim(minx - 300, maxx + 300)
    ax1.set_ylim(miny - 300, maxy + 300)
    ax1.set_title(
        f"Temple, ME — Final Parcels vs TIGER (2026 CAMA)\n"
        f"{stats['n_parcels']} parcels | {stats['total_calcacres']:.1f} ac "
        f"({stats['acres_vs_aland_pct']:.2f}% of ALAND) | "
        f"containment {stats['containment_pct']:.2f}% | ov>1m²: {stats['overlaps_gt_1m2']} | invalid: {stats['invalid_geoms']}\n"
        f"Linked: {stats['linked_accounts_total']}/{stats['cama_total_accounts']} accts "
        f"(${stats['linked_value_total']:,.0f} / ${stats['cama_total_value']:,.0f} = {stats['linked_value_pct']:.1f}%)",
        fontsize=10.5,
    )
    # Legend on ax1
    from matplotlib.patches import Patch
    handles = [
        Patch(fc="#2e7d32", ec="#37474f", label=f"CAMA linked (glm-ocr): {stats['match_counts'].get('exact_glm',0)}"),
        Patch(fc="#66bb6a", ec="#37474f", label=f"CAMA linked (Tesseract): {stats['match_counts'].get('exact_tess',0)}"),
        Patch(fc="#ffb300", ec="#37474f", label=f"Split piece of linked lot: {stats['match_counts'].get('split_secondary',0)}"),
        Patch(fc="#cfd8dc", ec="#37474f", label=f"Unmatched / ROW / unlabeled: {stats['match_counts'].get('unmatched',0)}"),
        Patch(fc="#42a5f5", ec="#0d47a1", label="TIGER AREAWATER (9 ponds, 147.6 ac)"),
    ]
    ax1.legend(handles=handles, loc="lower left", fontsize=8.5, framealpha=0.92)

    # ax2: Zoom into R9 + U1/U2/U4/U6 village area
    r9_pts = [G.to_utm(shape(ft["geometry"])) for ft in enriched if ft["properties"]["source_sheet"] in C.URBAN_SHEETS]
    if r9_pts:
        ub = unary_union(r9_pts).bounds
        ax2.set_xlim(ub[0] - 450, ub[2] + 450)
        ax2.set_ylim(ub[1] - 450, ub[3] + 450)
    ax2.set_title("Village Zoom — U1, U2, U4, U6 merged into R9\n(True 100'/200' urban detail, zero R9 duplication)", fontsize=10.5)
    # Label urban sheets
    for us in C.URBAN_SHEETS:
        us_gs = [G.to_utm(shape(ft["geometry"])) for ft in enriched if ft["properties"]["source_sheet"] == us]
        if us_gs:
            uu = unary_union(us_gs)
            c = uu.centroid
            ax2.text(c.x, c.y, us, fontsize=11, fontweight="bold", color="white",
                     ha="center", va="center", zorder=5,
                     bbox=dict(fc="#111111", alpha=0.65, lw=0, pad=2))
    plt.tight_layout()
    out_png = os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png")
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_png}")


def validate_and_report(enriched: list[dict], cards: dict, assigned_key: dict, secondary_by_key: dict, scrubbed: int):
    cou_utm = G.load_cousub_utm()
    water_utm = G.load_water_utm()
    land_utm = cou_utm.difference(water_utm.buffer(0)) if not water_utm.is_empty else cou_utm
    cou_geo = G.load_cousub_geo()

    geoms_utm = []
    invalid_geoms = 0
    empty_geoms = 0
    for ft in enriched:
        g = shape(ft["geometry"])
        if not g.is_valid:
            invalid_geoms += 1
        if g.is_empty:
            empty_geoms += 1
        gu = G.to_utm(g)
        geoms_utm.append(gu)

    # Audit *empty* non-water interior holes (ignoring holes occupied by a real nested child parcel)
    cents_utm = [g.representative_point() for g in geoms_utm]
    ctree = STRtree(cents_utm)
    hole_slivers = 0
    for i, gu in enumerate(geoms_utm):
        for pg in (gu.geoms if gu.geom_type == "MultiPolygon" else [gu]):
            for h in pg.interiors:
                hg = Polygon(h)
                if hg.area < 2000.0:
                    has_child = any(int(j) != i and hg.contains(cents_utm[int(j)]) for j in ctree.query(hg))
                    if not has_child and (water_utm.is_empty or hg.intersection(water_utm).area < 0.4 * hg.area):
                        hole_slivers += 1

    # Overlap check > 1.0 m^2 in UTM 19N
    tree = STRtree(geoms_utm)
    ov_pairs_gt1 = 0
    ov_m2_gt1 = 0.0
    max_ov_m2 = 0.0
    for i, g in enumerate(geoms_utm):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            if not g.intersects(geoms_utm[j]):
                continue
            inter = g.intersection(geoms_utm[j])
            if inter.is_empty or inter.geom_type not in ("Polygon", "MultiPolygon", "GeometryCollection"):
                continue
            if inter.geom_type == "GeometryCollection":
                a = sum(p.area for p in inter.geoms if p.geom_type in ("Polygon", "MultiPolygon"))
            else:
                a = inter.area
            if a > 1.0:
                ov_pairs_gt1 += 1
                ov_m2_gt1 += a
                if a > max_ov_m2:
                    max_ov_m2 = a

    # Containment & coverage
    inside = total = 0.0
    mostly_out = 0
    for g in geoms_utm:
        a = g.area
        total += a
        ina = g.intersection(cou_utm).area
        inside += ina
        if a > 0 and ina / a < 0.5:
            mostly_out += 1
    u = unary_union(geoms_utm)
    u_in = u.intersection(cou_utm)
    tot_calcacres = sum(ft["properties"]["calcacres"] for ft in enriched)
    aland_ac = C.ALAND_M2 * G.ACRES_PER_M2
    cousub_ac = G.geodesic_area_acres(cou_geo)

    # Duplicate parcelids
    pids = [ft["properties"]["parcelid"] for ft in enriched]
    dup_pids = len(pids) - len(set(pids))

    # Match stats
    match_counts = {}
    for ft in enriched:
        m = ft["properties"]["tax_roll_match"]
        match_counts[m] = match_counts.get(m, 0) + 1

    prim_keys = set(assigned_key.keys())
    sec_keys = {s["key"] for lst in secondary_by_key.values() for s in lst}
    all_linked_keys = prim_keys | sec_keys

    cama_total_accts = len(cards)
    cama_total_val = sum(c.get("total_real_value") or 0 for c in cards.values())
    cama_total_net = sum(c.get("net_taxable_value") or 0 for c in cards.values())
    cama_total_tax = sum(c.get("tax_amount") or 0.0 for c in cards.values())
    cama_total_acres = sum(c.get("taxacres") or 0.0 for c in cards.values())

    linked_val_prim = sum(cards[k].get("total_real_value") or 0 for k in prim_keys)
    linked_val_tot = sum(cards[k].get("total_real_value") or 0 for k in all_linked_keys)
    linked_tax_tot = sum(cards[k].get("tax_amount") or 0.0 for k in all_linked_keys)

    # Area reconciliation (digitized geodesic acres vs CAMA taxacres for exact 1-to-1 matches)
    ratios = []
    area_rows = []
    for ft in enriched:
        p = ft["properties"]
        if p["tax_roll_match"] in ("exact_glm", "exact_tess") and p.get("taxacres") and p["taxacres"] > 0:
            # Include secondary sub-account acres in comparison!
            sub_ac = sum((s.get("taxacres") or 0.0) for s in (p.get("secondary_accounts") or []))
            tot_ref_ac = p["taxacres"] + sub_ac
            r = p["calcacres"] / tot_ref_ac
            ratios.append(r)
            area_rows.append({
                "parcelid": p["parcelid"],
                "map": p["map"],
                "lot": p["lot"],
                "taxacres": round(tot_ref_ac, 3),
                "calcacres": p["calcacres"],
                "ratio": round(r, 3),
                "match": p["tax_roll_match"],
            })
    if area_rows:
        with open(os.path.join(C.OUTPUT_DIR, "area_reconciliation.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(area_rows[0].keys()))
            w.writeheader()
            w.writerows(area_rows)
    rarr = np.asarray(ratios) if ratios else np.array([])

    # 2025 xlsx cross-check
    xlsx_path = os.path.join(C.REF_DIR, "Temple-2025-Values-for-website.xlsx")
    xlsx_info = {}
    if os.path.exists(xlsx_path):
        wb = openpyxl.load_workbook(xlsx_path, data_only=True)
        ws = wb[wb.sheetnames[0]]
        xrows = [[ws.cell(r, c).value for c in range(1, ws.max_column + 1)] for r in range(2, ws.max_row + 1)]
        xlsx_info = {
            "rows": sum(1 for r in xrows if r[0]),
            "total_value": int(sum((r[4] or 0) + (r[5] or 0) for r in xrows if r[0])),
            "net_value": int(sum((r[7] or 0) for r in xrows if r[0])),
        }

    # Check per-sheet summary
    by_sh = {}
    for ft in enriched:
        p = ft["properties"]
        sh = p["map"]
        d = by_sh.setdefault(sh, {"parcels": 0, "linked": 0, "calcacres": 0.0})
        d["parcels"] += 1
        if p["tax_roll_match"] in ("exact_glm", "exact_tess"):
            d["linked"] += 1
        d["calcacres"] = round(d["calcacres"] + p["calcacres"], 1)

    fit_m = json.load(open(os.path.join(C.GEOREF_DIR, "fit_mosaic.json")))
    fit_u = json.load(open(os.path.join(C.GEOREF_DIR, "fit_urban.json")))

    report = {
        "town": "Temple, ME",
        "geoid": C.GEOID,
        "cousubfp": C.COUSUBFP,
        "maps_source": "Town of Temple 2005 Tax Maps (13 sheets: R1..R9, U1, U2, U4, U6; townoftemple.org behind sg-captcha, local cached PDFs reused)",
        "roll_source": f"John E. O'Donnell & Associates live 2026 CAMA ({TAX_ROLL_URL}), committed {COMMITMENT_DATE}, rate {TAX_RATE:.6f}, ratio {CERTIFIED_RATIO:.2f}",
        "tax_year": TAX_YEAR,
        "validity": {
            "n_parcels": len(enriched),
            "invalid_geoms": invalid_geoms,
            "empty_geoms": empty_geoms,
            "hole_slivers_lt_2000m2_nonwater": hole_slivers,
            "duplicate_parcelids": dup_pids,
            "owner_boilerplate_scrubbed": scrubbed,
        },
        "overlaps": {
            "overlapping_pairs_gt_1m2": ov_pairs_gt1,
            "overlap_m2_gt_1m2": round(ov_m2_gt1, 2),
            "max_overlap_m2": round(max_ov_m2, 2),
        },
        "containment_coverage": {
            "area_method": "geodesic (GRS80 ellipsoid)",
            "total_calcacres": round(tot_calcacres, 1),
            "cousub_geodesic_acres": round(cousub_ac, 1),
            "land_ALAND_acres": round(aland_ac, 1),
            "water_AWATER_acres": round(water_utm.area * G.ACRES_PER_M2, 1),
            "acres_vs_aland_pct": round(100.0 * tot_calcacres / aland_ac, 2),
            "containment_pct_inside_cousub": round(100.0 * inside / total, 2) if total else 0,
            "parcels_mostly_outside": mostly_out,
            "coverage_pct_of_land": round(100.0 * u_in.area / land_utm.area, 2),
            "coverage_pct_of_cousub": round(100.0 * u_in.area / cou_utm.area, 2),
        },
        "mosaic_fit": {
            "method": fit_m["method"],
            "theta0_deg": fit_m["theta0_deg"],
            "exact_coverage_pct_pre_fill": fit_m["exact_coverage_pct"],
            "exact_outside_acres_pre_fill": fit_m["exact_outside_acres"],
            "exact_overlap_acres_pre_fill": fit_m["exact_overlap_acres"],
            "urban_iou": {s: fit_u["sheets"][s]["iou"] for s in C.URBAN_SHEETS},
        },
        "cama_reconciliation": {
            "accounts_total": cama_total_accts,
            "total_real_value": cama_total_val,
            "total_net_taxable_value": cama_total_net,
            "total_last_committed_tax": round(cama_total_tax, 2),
            "expected_tax_at_10mills": round(cama_total_net * TAX_RATE, 2),
            "tax_exact_matches": sum(1 for c in cards.values() if abs((c.get("net_taxable_value") or 0) * TAX_RATE - (c.get("tax_amount") or 0.0)) <= 0.05),
            "total_taxacres": round(cama_total_acres, 2),
            "reval_2025_xlsx": xlsx_info,
        },
        "linkage": {
            "match_counts": match_counts,
            "primary_accounts_linked": len(prim_keys),
            "secondary_accounts_attached": len(sec_keys),
            "total_accounts_linked": len(all_linked_keys),
            "accounts_linked_pct": round(100.0 * len(all_linked_keys) / cama_total_accts, 1),
            "primary_value_linked": linked_val_prim,
            "total_value_linked": linked_val_tot,
            "value_linked_pct": round(100.0 * linked_val_tot / cama_total_val, 1),
            "total_tax_linked": round(linked_tax_tot, 2),
        },
        "area_reconciliation": {
            "n": len(area_rows),
            "median_ratio": round(float(np.median(rarr)), 3) if len(rarr) else None,
            "within_25pct": int((np.abs(rarr - 1.0) <= 0.25).sum()) if len(rarr) else 0,
            "pct_within_25": round(float((np.abs(rarr - 1.0) <= 0.25).mean() * 100), 1) if len(rarr) else 0.0,
        },
        "by_sheet": by_sh,
    }

    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    render_final_qa(enriched, cou_utm, water_utm, {
        "n_parcels": len(enriched),
        "total_calcacres": tot_calcacres,
        "acres_vs_aland_pct": report["containment_coverage"]["acres_vs_aland_pct"],
        "containment_pct": report["containment_coverage"]["containment_pct_inside_cousub"],
        "overlaps_gt_1m2": ov_pairs_gt1,
        "invalid_geoms": invalid_geoms,
        "linked_accounts_total": len(all_linked_keys),
        "cama_total_accounts": cama_total_accts,
        "linked_value_total": linked_val_tot,
        "cama_total_value": cama_total_val,
        "linked_value_pct": report["linkage"]["value_linked_pct"],
        "match_counts": match_counts,
    })
    return report


DDL = f"""
create schema if not exists acquire;

drop table if exists {DB_TABLE};
create table {DB_TABLE} (
    id integer primary key,
    parcelid text not null,
    map text not null,
    lot text,
    taxacres double precision,
    map_acres double precision,
    calcacres double precision,
    area_ratio double precision,
    tax_roll_match text not null,
    tax_account integer,
    map_lot_raw text,
    taxyear integer,
    owner text,
    mailing_addr text,
    situs_addr text,
    land_value integer,
    building_value integer,
    exempt_value integer,
    total_value integer,
    net_taxable_value integer,
    tax_amount numeric(12, 2),
    exemptions text[],
    deed_ref text,
    owner_since text,
    purchase_price integer,
    tree_growth boolean not null default false,
    secondary_accounts jsonb,
    source_sheet text,
    source_sheets text[],
    label_raw text,
    label_verified boolean not null default false,
    note text,
    source_page integer not null,
    source_url text not null,
    tax_roll_url text,
    loaded_at timestamp with time zone default now(),
    geom geometry(MultiPolygon, 4326) not null
);

create index temple_me_geom_gist on {DB_TABLE} using gist (geom);
create index temple_me_parcelid_idx on {DB_TABLE} (parcelid);
create index temple_me_map_idx on {DB_TABLE} (map);
create index temple_me_tax_account_idx on {DB_TABLE} (tax_account);
create index temple_me_owner_idx on {DB_TABLE} (owner);
create index temple_me_map_lot_raw_idx on {DB_TABLE} (map_lot_raw);
"""


def load_db(enriched: list[dict]):
    rows = []
    for idx, ft in enumerate(enriched, 1):
        p = ft["properties"]
        g = ft["geometry"]
        sec = p.get("secondary_accounts")
        ex = p.get("exemptions")
        ss = p.get("source_sheets")
        rows.append((
            idx,
            p["parcelid"],
            str(p["map"]),
            p.get("lot"),
            p.get("taxacres"),
            p.get("map_acres"),
            p.get("calcacres"),
            p.get("area_ratio"),
            p.get("tax_roll_match", "unmatched"),
            p.get("tax_account"),
            p.get("map_lot_raw"),
            p.get("taxyear"),
            p.get("owner"),
            p.get("mailing_addr"),
            p.get("situs_addr"),
            p.get("land_value"),
            p.get("building_value"),
            p.get("exempt_value"),
            p.get("total_value"),
            p.get("net_taxable_value"),
            p.get("tax_amount"),
            ex if ex else None,
            p.get("deed_ref"),
            p.get("owner_since"),
            p.get("purchase_price"),
            bool(p.get("tree_growth", False)),
            json.dumps(sec) if sec else None,
            p.get("source_sheet"),
            ss if ss else None,
            p.get("label_raw"),
            bool(p.get("label_verified", False)),
            p.get("note"),
            int(p["source_page"]),
            p.get("source_url", SOURCE_URL),
            p.get("tax_roll_url"),
            json.dumps(g),
        ))

    conn = psycopg2.connect(
        host=os.environ.get("PGHOST", "graybase"),
        dbname=os.environ.get("PGDATABASE", "landstats"),
        user=os.environ.get("PGUSER", "claude"),
    )
    try:
        conn.autocommit = False
        with conn.cursor() as cur:
            cur.execute(DDL)
            execute_values(
                cur,
                f"""
                insert into {DB_TABLE}
                    (id, parcelid, map, lot, taxacres, map_acres, calcacres, area_ratio,
                     tax_roll_match, tax_account, map_lot_raw, taxyear,
                     owner, mailing_addr, situs_addr, land_value, building_value,
                     exempt_value, total_value, net_taxable_value, tax_amount,
                     exemptions, deed_ref, owner_since, purchase_price, tree_growth,
                     secondary_accounts, source_sheet, source_sheets, label_raw, label_verified,
                     note, source_page, source_url, tax_roll_url, geom)
                values %s
                """,
                rows,
                template=(
                    "(%s, %s, %s, %s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, "
                    "%s::jsonb, %s, %s, %s, %s, %s, %s, %s, %s, "
                    "st_multi(st_collectionextract(st_makevalid(st_setsrid(st_geomfromgeojson(%s), 4326)), 3)))"
                ),
                page_size=200,
            )
            cur.execute(f"analyze {DB_TABLE}")
            cur.execute(f"""
                select count(*),
                       count(distinct id),
                       count(distinct parcelid),
                       count(*) filter (where not st_isvalid(geom)) as invalid,
                       count(*) filter (where st_isempty(geom)) as empty,
                       count(*) filter (where st_srid(geom) <> 4326) as bad_srid,
                       count(owner) as with_owner,
                       count(total_value) as with_value,
                       round(sum(calcacres)::numeric, 1) as sum_calcacres,
                       min(taxyear), max(taxyear),
                       sum(coalesce(total_value, 0)) as prim_val
                from {DB_TABLE}
            """)
            summary = cur.fetchone()
        conn.commit()
    finally:
        conn.close()
    print(f"DB LOAD {DB_TABLE}: rows={summary[0]} distinct_id={summary[1]} distinct_pid={summary[2]} "
          f"invalid={summary[3]} empty={summary[4]} bad_srid={summary[5]} "
          f"owner={summary[6]} val={summary[7]} sum_ac={summary[8]} "
          f"taxyear={summary[9]}..{summary[10]} prim_val=${summary[11]:,}")


def main():
    do_load = "--no-load" not in sys.argv
    feats = G.read_geojsonl(os.path.join(C.OUTPUT_DIR, "parcels_raw.geojsonl"))
    cards, by_sheet = _load_cama()
    ocr_cache = json.load(open(OGL.CACHE_PATH)) if os.path.exists(OGL.CACHE_PATH) else {}
    print(f"Linking {len(feats)} parcels to {len(cards)} CAMA accounts ({len(ocr_cache)} cached glm-ocr entries)...")
    # Final zero-overlap pass in UTM right before WGS84 (ndigits=8) export guarantees 0 overlaps > 1 m^2
    from shapely.ops import unary_union as _uu
    utms = [G.to_utm(shape(f["geometry"])).buffer(0) for f in feats]
    order = sorted(range(len(feats)), key=lambda i: (0 if feats[i]["properties"].get("is_urban") else 1, utms[i].area))
    kept_g = [None] * len(feats)
    tree = STRtree(utms)
    cleaned_feats = []
    for i in order:
        g = utms[i]
        ov = [kept_g[int(j)] for j in tree.query(g) if kept_g[int(j)] is not None and kept_g[int(j)].intersects(g)]
        if ov:
            g = g.difference(_uu(ov)).buffer(0)
        if g.is_empty or g.area < 150.0:
            continue
        if g.geom_type == "GeometryCollection":
            ps = [p for p in g.geoms if p.geom_type in ("Polygon", "MultiPolygon") and p.area > 0]
            if not ps:
                continue
            g = _uu(ps)
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda p: p.area)
        kept_g[i] = g
        ft = dict(feats[i])
        gg = G.to_geo(g)
        if not gg.is_valid:
            gg = gg.buffer(0)
        ft["geometry"] = mapping(gg)
        ft["properties"] = {**ft["properties"], "area_acres_geom": round(G.geodesic_area_acres(gg), 3)}
        cleaned_feats.append(ft)
    feats = cleaned_feats
    enriched, assigned_key, secondary_by_key, scrubbed = link_parcels(feats, cards, by_sheet, ocr_cache)
    G.write_geojsonl(enriched, os.path.join(C.OUTPUT_DIR, "parcels_linked.geojsonl"), ndigits=8)
    G.write_geojsonl(feats, os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"), ndigits=8)
    report = validate_and_report(enriched, cards, assigned_key, secondary_by_key, scrubbed)
    print(json.dumps({
        "validity": report["validity"],
        "overlaps": report["overlaps"],
        "containment_coverage": report["containment_coverage"],
        "linkage": report["linkage"],
        "area_reconciliation": report["area_reconciliation"],
    }, indent=2))
    if do_load:
        load_db(enriched)


if __name__ == "__main__":
    main()
