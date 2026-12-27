"""Stage 7 (upgraded): join kept parcels to the 2026 RE Tax Commitment Book,
scrub boilerplate, check duplicate parcelids, validate topology (0 invalid,
0 overlaps > 1 m^2, geodesic GRS80 area vs ALAND, TIGER containment), and render
qa/cornish/final_parcels_vs_tiger.png using matplotlib PathPatch + Path([ext, *holes]).

Outputs:
  output/cornish/parcels.geojsonl
  output/cornish/area_reconciliation.csv
  qa/cornish/validation_report.json
  qa/cornish/final_parcels_vs_tiger.png
"""
from __future__ import annotations
import csv, json, os, re
from collections import Counter, defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from shapely.geometry import shape, mapping, Polygon, MultiPolygon
from shapely.ops import unary_union
from shapely.strtree import STRtree
import config as C
import geo_utils as G

KEPT_PATH = os.path.join(C.WORK_DIR, "kept_parcels.json")
GLM_CACHE_PATH = os.path.join(C.WORK_DIR, "glm_ocr_cache.json")
ROLL_PATH = os.path.join(C.DATA_DIR, "tax_roll_2026.json")
ROADS_PATH = os.path.join(C.REF_DIR, "overture_roads_utm19n.geojson")
HYDRO_PATH = os.path.join(C.REF_DIR, "tiger_hydro_utm19n.geojson")

PDF_BASE_URL = "https://www.cornishme.com/wp-content/uploads/2024/09"

# Boilerplate phrases that must never appear in owner names (belt-and-suspenders scrub)
BOILERPLATE_RE = re.compile(
    r"(FOR\s+ASSESSMENT\s+PURPOSES|NOT\s+FOR\s+PROPERTY|CONVEYANCES|TOWN\s+OF\s+CORNISH\s+TAX\s+MAP|"
    r"O'DONNELL|PAGE\s+\d+|COMMITMENT\s+BOOK|PERSONAL\s+PROPERTY|NO\s+PARCEL)",
    re.I,
)


def norm_lot(lot: str) -> str:
    s = lot.strip().upper().replace(" ", "")
    s = re.sub(r"^([RU]\d{2})-?", "", s)
    s = s.replace("—", "-").replace("–", "-").replace("_", "-")
    s = re.sub(r"^0+(\d)", r"\1", s)
    return s


def strip_subzeros(lot: str) -> str:
    """e.g. '29D-001' -> '29D-1', '060B-01' -> '60B-1'."""
    parts = norm_lot(lot).split("-")
    return "-".join(re.sub(r"^0+(\d)", r"\1", p) for p in parts)


def ocr_variants(lot: str):
    """Conservative single-char OCR confusion variants."""
    base = norm_lot(lot)
    out = {base, strip_subzeros(base)}
    # Strip trailing punctuation
    c = base.rstrip(".,;:")
    out.add(c)
    # Try common confusions
    subs = [("O", "0"), ("I", "1"), ("L", "1"), ("S", "5"), ("B", "8"), ("Z", "2"), ("l", "1")]
    for a, b in subs:
        if a in c:
            out.add(c.replace(a, b))
    # Collapse missing hyphen like 29D1 -> 29D-1 or 12B1 -> 12B-1
    m = re.match(r"^(\d+[A-Z]+)(\d+)$", c)
    if m:
        out.add(f"{m.group(1)}-{m.group(2)}")
    # Lowercase-like letter misread as uppercase digit (e.g., 3h -> 3A? no, skip risky ones)
    return [v for v in out if v]


def parse_glm_response(txt: str):
    """Extract candidate (lot_ids, acreages) from raw glm-ocr 'Text Recognition:' output.
    Carefully strips dimension tokens like 100', 175'±, 82.5't, road/river labels, and
    sheet match-line tags (R-1, U-2, M.L.) BEFORE extracting lot numbers so lines like
    "100' 15 100'" or "10 C" or "IOC\\n27.95 AC" recover cleanly!
    """
    if not txt or txt.startswith("ERROR:"):
        return [], []
    up = txt.strip().upper()
    if up in ("NONE", "N/A", "BLANK", "NO LOT") or up.startswith("THE IMAGE PROVIDED") or up.startswith("```"):
        return [], []
    lots = []
    acres = []
    # Normalize spaces/OCR quirks across lines
    cleaned = txt.replace("—", "-").replace("–", "-").replace("_", " ").replace("′", "'").replace("’", "'")
    for raw_ln in cleaned.splitlines():
        s = raw_ln.strip()
        if not s:
            continue
        # Handle legacy "LOT: ..." / "AC: ..." just in case
        ml = re.match(r"^LOT\s*[:#-]?\s*([A-Za-z0-9-]+)", s, re.I)
        if ml:
            v = ml.group(1).strip().upper()
            if not re.match(r"^[RU]-?0?[1-8]$", v) and v != "NONE":
                lots.append(v)
            continue
        # Extract acreage first (tolerate IO/I0/l0 -> 10, missing space before AC)
        s_ac = re.sub(r"\b([Il])[Oo0](\s*AC)", r"10\2", s)
        s_ac = re.sub(r"\b([Il])(\d?\s*AC)", r"1\2", s_ac)
        ma = re.findall(r"\b(\d+(?:\.\d+)?)\s*AC(?:RES?)?\b", s_ac, re.I)
        if ma:
            for m_str in ma:
                try:
                    acres.append(float(m_str))
                except ValueError:
                    pass
            # Remove acreage tokens so they aren't mistaken for lot numbers
            s = re.sub(r"\b[0-9IlOo]+(?:\.\d+)?\s*AC(?:RES?)?\b", " ", s, flags=re.I)
        # Skip boilerplate / road / river / sheet-label phrases
        s_up = s.upper()
        if any(w in s_up for w in ("ASSESSMENT", "CONVEYANCE", "PROTECTION", "PROBABILITY", "DISCONTINUED", "PUBLIC WATER", "CEMETERY")):
            continue
        # Strip dimension tokens: 175'±, 100', 82.5't, 20°, 195' t, etc.
        s_up = re.sub(r"\b\d+(?:\.\d+)?\s*['°±]+\s*[T±]*", " ", s_up)
        # Strip match-line tags like U-4-30, R-1-34, R-2, U-5, M.L.
        s_up = re.sub(r"\b[RU]-\d+(?:-\d+[A-Z]?)?\b", " ", s_up)
        s_up = re.sub(r"\bM\.?\s*L\.?\b", " ", s_up)
        # Strip route labels like "ROUTE 25", "RT. 5", "RT 5"
        s_up = re.sub(r"\b(?:ROUTE|RT\.?)\s*\d+\b", " ", s_up)
        # Strip road/river words
        s_up = re.sub(r"\b(ROAD|RD|STREET|ST|LANE|LN|DRIVE|DR|WAY|AVE|TRAIL|HIGH|MAIN|MAPLE|SCHOOL|KING|BACK|BRIDGE|OLD|RIVER|POND|BROOK|HALEY|SACO|OSSIPEE|LITTLE|PEASE|PEACE|OAK|ROCKY|HILL|TOWLES|LONG|JOE|BERRY|HESSIAN|POUND|KIMBALL|NORTH|SOUTH|CUMBERLAND|GRANGE|HALL|FIDDLE|THOMPSON|COLCORD|TRAFTON|SPUR|EVERGREEN|BRACKETT|MOFFITT|OLIVER|WARREN|COLE|WATSON|DUNN|HIRAM|BALDWIN|LIMINGTON|LIMERICK|PARSONSFIELD|UTE|MA|ME)\b", " ", s_up)
        # Join split lot+suffix like "10 C" -> "10C", "5 A" -> "5A", "6 D" -> "6D"
        s_up = re.sub(r"\b([0-9IOl]{1,3})\s+([A-Z])\b", r"\1\2", s_up)
        # Also convert pure IOC / IOB / IOA style tokens -> 10C / 10B / 10A
        s_up = re.sub(r"\bI[O0]([A-Z])\b", r"10\1", s_up)
        # Extract candidate lot tokens
        for tok in re.findall(r"\b([0-9IOL]{1,3}[A-Z]{0,2}(?:-[0-9A-Z]{1,3})?)\b", s_up):
            if tok in ("A", "I", "O", "L", "NO", "IN", "TO", "AT", "OF", "ON", "BY", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "U1", "U2", "U3", "U4", "U5", "U6", "U7"):
                continue
            # Reject bare decimal-looking trailing fragments and pure letter words
            if not re.search(r"\d", tok) and not re.match(r"^[IO]+$", tok):
                continue
            lots.append(tok)
    lots = list(dict.fromkeys(lots))
    return lots, acres


def is_nonparcel_polygon(glm_txt: str, ac_geom: float) -> str | None:
    """Detect definite non-parcel features (Haley Pond, pure river/boilerplate margin)."""
    if not glm_txt:
        return None
    up = glm_txt.upper()
    if "HALEY" in up and "POND" in up:
        return "water: Haley Pond"
    if ("SACO RIVER" in up or "OSSIPEE R" in up) and not re.search(r"\b\d+\s*AC", up) and not re.search(r"\b\d{1,3}[A-Z]?\b", re.sub(r"[RU]-\d+", "", up)):
        return "water: river corridor"
    if ("FOR ASSESSMENT PURPOSES" in up or "NOT FOR PROPERTY" in up) and not re.search(r"\b\d+\s*AC", up):
        return "boilerplate: title/margin"
    return None


def scrub_owner(val):
    if not val:
        return val
    s = BOILERPLATE_RE.sub("", val).strip(" /-,")
    s = re.sub(r"\s{2,}", " ", s)
    return s or None


def make_mpl_path(poly: Polygon) -> MplPath:
    """Build a matplotlib Path with exterior CCW and interiors CW so holes render accurately."""
    def _signed_area(coords):
        a = 0.0
        for i in range(len(coords) - 1):
            a += coords[i][0] * coords[i + 1][1] - coords[i + 1][0] * coords[i][1]
        return a * 0.5

    verts = []
    codes = []
    ext = list(poly.exterior.coords)
    if _signed_area(ext) < 0:
        ext = ext[::-1]
    verts.extend(ext)
    codes.extend([MplPath.MOVETO] + [MplPath.LINETO] * (len(ext) - 2) + [MplPath.CLOSEPOLY])
    for ring in poly.interiors:
        hr = list(ring.coords)
        if _signed_area(hr) > 0:
            hr = hr[::-1]
        verts.extend(hr)
        codes.extend([MplPath.MOVETO] + [MplPath.LINETO] * (len(hr) - 2) + [MplPath.CLOSEPOLY])
    return MplPath(verts, codes)


def plot_final_vs_tiger(features, cousub_geo, out_png):
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), dpi=150, gridspec_kw={"width_ratios": [1.0, 1.15]})
    # Load roads & hydro in WGS84 for context
    roads_utm = json.load(open(ROADS_PATH))["features"]
    hydro_utm = json.load(open(HYDRO_PATH))["features"]
    roads_geo = [G.to_geo(shape(f["geometry"])) for f in roads_utm]
    hydro_geo = [G.to_geo(shape(f["geometry"])) for f in hydro_utm]

    def draw_panel(ax, xlim=None, ylim=None, title=""):
        # Cousub boundary
        ex, ey = cousub_geo.exterior.xy
        ax.plot(ex, ey, color="#111111", lw=1.6, zorder=1, label="TIGER cousub")
        # Parcels with PathPatch + holes!
        for f in features:
            g = shape(f["geometry"])
            linked = f["properties"].get("tax_roll_match") in ("exact", "norm_match", "ocr_fuzzy", "acreage_unique", "split_part")
            is_u = f["properties"]["sheet"].startswith("U")
            fc = ("#2e7d32" if is_u else "#4caf50") if linked else "#e57373"
            ec = "#1b5e20" if linked else "#b71c1c"
            parts = [g] if g.geom_type == "Polygon" else list(g.geoms)
            for p in parts:
                if p.geom_type != "Polygon":
                    continue
                patch = PathPatch(make_mpl_path(p), facecolor=fc, edgecolor=ec, lw=0.3, alpha=0.68, zorder=2)
                ax.add_patch(patch)
        # Overlay hydro and roads lightly
        for hg in hydro_geo:
            ps = [hg] if hg.geom_type == "LineString" else getattr(hg, "geoms", [])
            for ln in ps:
                if ln.geom_type == "LineString":
                    lx, ly = ln.xy
                    ax.plot(lx, ly, color="#1565c0", lw=0.55, alpha=0.6, zorder=3)
        for rg in roads_geo:
            ps = [rg] if rg.geom_type == "LineString" else getattr(rg, "geoms", [])
            for ln in ps:
                if ln.geom_type == "LineString":
                    rx, ry = ln.xy
                    ax.plot(rx, ry, color="#212121", lw=0.35, alpha=0.45, zorder=4)
        # Redraw cousub border crisp on top
        ax.plot(ex, ey, color="#000000", lw=1.6, zorder=5)
        if xlim and ylim:
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
        else:
            b = cousub_geo.bounds
            pad = 0.004
            ax.set_xlim(b[0] - pad, b[2] + pad)
            ax.set_ylim(b[1] - pad, b[3] + pad)
        ax.set_aspect(1.0 / np.cos(np.radians(43.77)))
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.tick_params(labelsize=7)

    draw_panel(axes[0], title="Cornish, ME — Full Town (green=linked 2026 roll, red=unmatched)")
    # Zoom village corridor (U01..U07)
    draw_panel(
        axes[1],
        xlim=(-70.838, -70.778),
        ylim=(43.788, 43.816),
        title="Village Detail (U01–U07, dark green=linked urban, blue=rivers, black=roads)",
    )
    # Legend handles
    handles = [
        PathPatch(MplPath([(0, 0), (1, 0), (1, 1), (0, 0)], [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY]), facecolor="#4caf50", edgecolor="#1b5e20", alpha=0.7, label="Linked rural"),
        PathPatch(MplPath([(0, 0), (1, 0), (1, 1), (0, 0)], [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY]), facecolor="#2e7d32", edgecolor="#1b5e20", alpha=0.7, label="Linked urban"),
        PathPatch(MplPath([(0, 0), (1, 0), (1, 1), (0, 0)], [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY]), facecolor="#e57373", edgecolor="#b71c1c", alpha=0.7, label="Unmatched/unlabeled"),
    ]
    axes[0].legend(handles=handles, loc="lower left", fontsize=8, framealpha=0.9)
    fig.suptitle("Cornish, ME (2024 Tax Maps + 2026 RE Commitment Book) vs TIGER Cousub", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    print(f"Wrote {out_png}")


def main():
    kept = json.load(open(KEPT_PATH))
    glm_cache = json.load(open(GLM_CACHE_PATH)) if os.path.exists(GLM_CACHE_PATH) else {}
    roll_data = json.load(open(ROLL_PATH))
    roll_recs = roll_data["records"]
    tax_roll_url = roll_data["source_url"]
    tax_year = roll_data["tax_year"]

    # Index roll by map and normalized lot keys
    roll_by_map = defaultdict(list)
    roll_key = {}          # (map, norm_lot) -> rec
    roll_subkey = {}       # (map, strip_subzeros) -> rec
    for r in roll_recs:
        m = r["map"]
        roll_by_map[m].append(r)
        roll_key[(m, norm_lot(r["lot"]))] = r
        roll_subkey[(m, strip_subzeros(r["lot"]))] = r

    # Pass 0: drop obvious non-parcel water/boilerplate polygons before joining
    filtered_kept = []
    dropped_nonparcel = Counter()
    for k in kept:
        key = f"{k['sheet']}:{k['orig_poly_id']}"
        reason = is_nonparcel_polygon(glm_cache.get(key, ""), float(k["area_acres_geom"]))
        if reason:
            dropped_nonparcel[reason] += 1
            continue
        filtered_kept.append(k)
    if dropped_nonparcel:
        print("Dropped non-parcel polygons:", dict(dropped_nonparcel))
    kept = filtered_kept

    # Pass 1: score each kept parcel's candidate lot_ids from glm-ocr + existing vec/tess
    candidates = []  # (score, parcel_idx, tax_account, method, map_lot_lbl, map_ac_lbl)
    parcel_info = []
    for i, k in enumerate(kept):
        sheet = k["sheet"]
        key = f"{sheet}:{k['orig_poly_id']}"
        glm_txt = glm_cache.get(key, "")
        g_lots, g_acs = parse_glm_response(glm_txt)
        v_lot = k.get("lot_id")
        v_ac = k.get("acreage_label")
        ac_geom = float(k["area_acres_geom"])
        ac_scale = float(k["area_acres_scale"])
        # Prefer GLM printed acreage if reasonable vs parcel scale area, else existing
        best_map_ac = None
        ac_cands = list(g_acs) + ([float(v_ac)] if v_ac else [])
        if ac_cands:
            best_map_ac = min(ac_cands, key=lambda a: abs(np.log(max(a, 0.01) / max(ac_scale, 0.01))))
            # Reject wildly off acreage OCR (e.g., 10x error from reading a dim or neighbor)
            if not (0.2 <= best_map_ac / max(ac_scale, 0.01) <= 5.0):
                best_map_ac = float(v_ac) if (v_ac and 0.2 <= float(v_ac) / max(ac_scale, 0.01) <= 5.0) else None
        ref_ac = best_map_ac or ac_scale

        # Build candidate list of (lot_str, source_rank)
        raw_lots = [(l, "glm", 0) for l in g_lots]
        if v_lot:
            raw_lots.append((str(v_lot), "vec_tess", 1))
        parcel_info.append({
            "g_lots": g_lots, "g_acs": g_acs, "v_lot": v_lot, "v_ac": v_ac,
            "map_ac": best_map_ac, "glm_raw": glm_txt[:120],
        })

        seen_acct = set()
        for lstr, src, src_rank in raw_lots:
            nl = norm_lot(lstr)
            rec = roll_key.get((sheet, nl))
            match_type = "exact"
            if rec is None:
                rec = roll_subkey.get((sheet, strip_subzeros(lstr)))
                match_type = "norm_match"
            if rec is None:
                for var in ocr_variants(lstr):
                    if (sheet, var) in roll_key:
                        rec = roll_key[(sheet, var)]
                        match_type = "ocr_fuzzy"
                        break
                    if (sheet, var) in roll_subkey:
                        rec = roll_subkey[(sheet, var)]
                        match_type = "ocr_fuzzy"
                        break
            if rec is None:
                continue
            if rec["tax_account"] in seen_acct:
                continue
            seen_acct.add(rec["tax_account"])
            # Area consistency score (log ratio vs book deeded acres)
            bk_ac = rec.get("acres")
            if bk_ac and bk_ac > 0:
                log_err = abs(np.log(max(ref_ac, 0.01) / bk_ac))
                # Reject wildly inconsistent (>4.5x off) unless clipped/partial
                if log_err > np.log(4.5) and not k.get("clipped") and k.get("area_frac_kept", 1.0) > 0.7:
                    continue
            else:
                log_err = 0.5
            # Lower score is better: prefer glm exact with tight area match
            type_pen = {"exact": 0.0, "norm_match": 0.15, "ocr_fuzzy": 0.45}[match_type]
            score = src_rank * 0.4 + type_pen + log_err * 0.8
            candidates.append((score, i, rec["tax_account"], match_type, lstr))

    # Greedy best-first 1-to-1 assignment so duplicate false steals don't happen
    candidates.sort(key=lambda x: x[0])
    used_parcels = {}
    used_accts = {}
    acct_to_rec = {r["tax_account"]: r for r in roll_recs}
    for score, pi, acct, mtype, lstr in candidates:
        if pi in used_parcels or acct in used_accts:
            continue
        used_parcels[pi] = (acct, mtype, lstr, round(score, 3))
        used_accts[acct] = pi

    # Pass 2: for unmatched parcels that HAVE a printed map acreage (rural especially),
    # match uniquely to an unmatched book account on the same sheet with close acreage AND scale area.
    ac_cands = []
    for i, k in enumerate(kept):
        if i in used_parcels:
            continue
        sheet = k["sheet"]
        mac = parcel_info[i]["map_ac"]
        if not mac or sheet.startswith("U"):
            continue
        for r in roll_by_map[sheet]:
            if r["tax_account"] in used_accts:
                continue
            ba = r.get("acres")
            if not ba or ba < 0.5:
                continue
            err_m = abs(mac - ba) / ba
            err_s = abs(k["area_acres_scale"] - ba) / ba
            if err_m <= 0.05 and err_s <= 0.30:
                ac_cands.append((err_m + 0.3 * err_s, i, r["tax_account"]))
    ac_cands.sort()
    for err, pi, acct in ac_cands:
        if pi in used_parcels or acct in used_accts:
            continue
        used_parcels[pi] = (acct, "acreage_unique", parcel_info[pi]["map_ac"], round(err, 3))
        used_accts[acct] = pi

    # Pass 2b: drop pure unlabeled rural noise scraps (< 0.25 ac, except R08 >= 0.035 ac)
    # and pure unlabeled urban slivers (< 0.025 ac) that never matched any roll account.
    keep_idx = []
    dropped_noise = 0
    for i, k in enumerate(kept):
        if i in used_parcels:
            keep_idx.append(i)
            continue
        sh = k["sheet"]
        ac = float(k["area_acres_geom"])
        l_disp = parcel_info[i]["g_lots"][0] if parcel_info[i]["g_lots"] else parcel_info[i]["v_lot"]
        if not l_disp:
            if not sh.startswith("U") and sh != "R08" and ac < 0.28:
                dropped_noise += 1
                continue
            if sh == "R08" and ac < 0.035:
                dropped_noise += 1
                continue
            if sh.startswith("U") and ac < 0.025:
                dropped_noise += 1
                continue
        keep_idx.append(i)
    if dropped_noise:
        print(f"Dropped {dropped_noise} unlabeled tiny noise scraps")
    # Remap indices cleanly
    kept_new = []
    parcel_info_new = []
    used_parcels_new = {}
    for new_i, old_i in enumerate(keep_idx):
        kept_new.append(kept[old_i])
        parcel_info_new.append(parcel_info[old_i])
        if old_i in used_parcels:
            used_parcels_new[new_i] = used_parcels[old_i]
    kept, parcel_info, used_parcels = kept_new, parcel_info_new, used_parcels_new

    # Pass 3: check if any still-unmatched parcel legitimately reads the SAME lot_id
    # as an already-assigned parcel (e.g., split by a road/river) -> mark as split_part
    # (keep secondary account link blank or copy with note + mark parcelid distinct if needed?
    # Better: keep primary parcelid and set tax_roll_match='split_part', tax_account=NULL
    # so tax value is NEVER double-counted! Record primary parcelid in note.)
    for i, k in enumerate(kept):
        if i in used_parcels:
            continue
        sheet = k["sheet"]
        pi_info = parcel_info[i]
        lstr = pi_info["g_lots"][0] if pi_info["g_lots"] else pi_info["v_lot"]
        if not lstr:
            continue
        rec = roll_key.get((sheet, norm_lot(lstr))) or roll_subkey.get((sheet, strip_subzeros(lstr)))
        if rec and rec["tax_account"] in used_accts:
            bk_ac = rec.get("acres")
            if bk_ac and 0.08 <= k["area_acres_scale"] / bk_ac <= 1.2:
                used_parcels[i] = (rec["tax_account"], "split_part", lstr, 9.0)

    # Assemble final GeoJSONL features
    features = []
    match_counts = Counter()
    linked_accts_set = set()
    linked_val = 0
    seen_parcelids = Counter()

    for i, k in enumerate(kept):
        sheet = k["sheet"]
        g = shape(k["geometry"])
        ac_geom = round(G.geodesic_area_acres(g), 3)
        map_ac = parcel_info[i]["map_ac"]
        l_disp = parcel_info[i]["g_lots"][0] if parcel_info[i]["g_lots"] else parcel_info[i]["v_lot"]

        base_props = {
            "id": i + 1,
            "source_sheet": sheet,
            "sheet": sheet,
            "source_url": f"{PDF_BASE_URL}/{C.PREFIX}{sheet}.pdf",
            "tax_roll_url": tax_roll_url,
            "taxyear": tax_year,
            "calcacres": ac_geom,
            "area_acres_geom": ac_geom,
            "area_acres_scale": k["area_acres_scale"],
            "map_acres": round(float(map_ac), 3) if map_ac else None,
            "acreage_label": round(float(map_ac), 3) if map_ac else None,
            "clipped": k["clipped"],
            "edge_touch": k["edge_touch"],
            "note": None,
        }

        if i in used_parcels:
            acct, mtype, lbl, sc = used_parcels[i]
            r = acct_to_rec[acct]
            match_counts[mtype] += 1
            if mtype != "split_part":
                linked_accts_set.add(acct)
                linked_val += r["total_value"]
                tax_ac = r["acres"]
                ratio = round(ac_geom / tax_ac, 3) if (tax_ac and tax_ac > 0) else None
                seen_parcelids[r["parcelid"]] += 1
                props = {
                    **base_props,
                    "parcelid": r["parcelid"],
                    "map": r["map"],
                    "lot": r["lot"],
                    "lot_raw": r["lot_raw"],
                    "lot_id": r["lot"],
                    "taxacres": tax_ac,
                    "area_ratio": ratio,
                    "tax_roll_match": mtype,
                    "tax_account": r["tax_account"],
                    "map_lot_raw": r["map_lot_raw"],
                    "owner": scrub_owner(r["owner"]),
                    "mailing_addr": r["mailing_addr"],
                    "owner_city": r["owner_city"],
                    "owner_state": r["owner_state"],
                    "owner_zip": r["owner_zip"],
                    "situs_addr": r["situs_addr"],
                    "land_value": r["land_value"],
                    "building_value": r["building_value"],
                    "exempt_value": r["exempt_value"],
                    "total_value": r["total_value"],
                    "tax_amount": r["tax_amount"],
                    "exemptions": r["exemptions"],
                    "deed_ref": r["deed_ref"],
                    "book": r["book"],
                    "page": r["page"],
                    "sale_date": r["sale_date"],
                    "secondary_accounts": None,
                }
            else:
                # Split piece of an already-linked parcel: do NOT double count assessed value!
                props = {
                    **base_props,
                    "parcelid": r["parcelid"],
                    "map": r["map"],
                    "lot": r["lot"],
                    "lot_raw": r["lot_raw"],
                    "lot_id": r["lot"],
                    "taxacres": None,
                    "area_ratio": None,
                    "tax_roll_match": "split_part",
                    "tax_account": None,
                    "map_lot_raw": r["map_lot_raw"],
                    "owner": scrub_owner(r["owner"]),
                    "mailing_addr": r["mailing_addr"],
                    "owner_city": r["owner_city"],
                    "owner_state": r["owner_state"],
                    "owner_zip": r["owner_zip"],
                    "situs_addr": r["situs_addr"],
                    "land_value": None,
                    "building_value": None,
                    "exempt_value": None,
                    "total_value": None,
                    "tax_amount": None,
                    "exemptions": [],
                    "deed_ref": r["deed_ref"],
                    "book": r["book"],
                    "page": r["page"],
                    "sale_date": r["sale_date"],
                    "secondary_accounts": None,
                    "note": f"Secondary split polygon of {r['parcelid']} (acct {r['tax_account']}); value held on primary polygon.",
                }
        else:
            mtype = "unmatched" if l_disp else "unlabeled"
            match_counts[mtype] += 1
            pid = f"{sheet}-{norm_lot(l_disp)}" if l_disp else None
            props = {
                **base_props,
                "parcelid": pid,
                "map": sheet,
                "lot": norm_lot(l_disp) if l_disp else None,
                "lot_raw": l_disp,
                "lot_id": norm_lot(l_disp) if l_disp else None,
                "taxacres": None,
                "area_ratio": None,
                "tax_roll_match": mtype,
                "tax_account": None,
                "map_lot_raw": None,
                "owner": None,
                "mailing_addr": None,
                "owner_city": None,
                "owner_state": None,
                "owner_zip": None,
                "situs_addr": None,
                "land_value": None,
                "building_value": None,
                "exempt_value": None,
                "total_value": None,
                "tax_amount": None,
                "exemptions": [],
                "deed_ref": None,
                "book": None,
                "page": None,
                "sale_date": None,
                "secondary_accounts": None,
            }
        # Ensure MultiPolygon for DB consistency
        if g.geom_type == "Polygon":
            mg = MultiPolygon([g])
        else:
            mg = g
        features.append({"type": "Feature", "properties": props, "geometry": mapping(mg)})

    # Write final GeoJSONL (preserve Polygon/MultiPolygon exact coords)
    G.write_geojsonl(features, os.path.join(C.OUTPUT_DIR, "parcels.geojsonl"))

    # Full validation (strictly on final output file!)
    geoms = [shape(f["geometry"]) for f in features]
    invalid = sum(1 for g in geoms if not g.is_valid)
    tree = STRtree(geoms)
    ov_gt_1m2 = 0
    ov_m2_tot = 0.0
    for i, gi in enumerate(geoms):
        for j in tree.query(gi):
            j = int(j)
            if j <= i:
                continue
            inter = gi.intersection(geoms[j])
            if inter.is_empty:
                continue
            a = G.geodesic_area_m2(inter)
            if a > 1.0:
                ov_gt_1m2 += 1
                ov_m2_tot += a

    cou_geo = G.load_cousub_geo()
    cou_m2 = G.geodesic_area_m2(cou_geo)
    tot_m2 = 0.0
    inside_m2 = 0.0
    mostly_out = 0
    for g in geoms:
        a = G.geodesic_area_m2(g)
        ina = G.geodesic_area_m2(g.intersection(cou_geo))
        tot_m2 += a
        inside_m2 += ina
        if a > 0 and ina / a < 0.5:
            mostly_out += 1
    tot_ac = tot_m2 * G.ACRES_PER_M2
    aland_ac = C.ALAND_M2 * G.ACRES_PER_M2
    cou_ac = cou_m2 * G.ACRES_PER_M2

    # Area reconciliation CSV (digitized map-scale area vs printed map acreage & deeded book acres)
    recon_rows = []
    for f in features:
        p = f["properties"]
        ref = p.get("taxacres") or p.get("map_acres")
        if ref and ref > 0:
            dig = float(p.get("area_acres_scale") or p["calcacres"])
            recon_rows.append({
                "id": p["id"], "sheet": p["sheet"], "parcelid": p.get("parcelid"),
                "tax_roll_match": p["tax_roll_match"],
                "ref_acres": ref, "map_acres": p.get("map_acres"), "tax_acres": p.get("taxacres"),
                "digitized_scale_ac": round(dig, 3), "digitized_geom_ac": p["calcacres"],
                "ratio": round(dig / ref, 3),
                "abs_pct_err": round(abs(dig - ref) / ref * 100, 1),
            })
    recon_stats = {"n": len(recon_rows)}
    if recon_rows:
        with open(os.path.join(C.OUTPUT_DIR, "area_reconciliation.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(recon_rows[0].keys()))
            w.writeheader()
            w.writerows(recon_rows)
        rs = np.array([x["ratio"] for x in recon_rows])
        es = np.array([x["abs_pct_err"] for x in recon_rows])
        recon_stats = {
            "n": len(recon_rows),
            "median_ratio": round(float(np.median(rs)), 3),
            "mean_ratio": round(float(np.mean(rs)), 3),
            "median_abs_pct_err": round(float(np.median(es)), 1),
            "within_10pct": int((es <= 10).sum()),
            "within_25pct": int((es <= 25).sum()),
            "pct_within_25": round(float((es <= 25).mean() * 100), 1),
        }

    # Duplicate parcelids (excluding NULL and split_part)
    dup_pids = {k: v for k, v in seen_parcelids.items() if v > 1}
    total_book_val = roll_data["totals"]["total_value"]
    total_book_accts = roll_data["totals"]["accounts"]

    report = {
        "town": "Cornish, ME",
        "geoid": C.GEOID,
        "maps_source": f"{PDF_BASE_URL}/Cornish-2024-*.pdf",
        "maps_vintage": "2024 (latest public PDF maps; 2026-11 town AxisGIS viewer is reCAPTCHA-gated/private)",
        "roll_source": tax_roll_url,
        "roll_vintage": f"{tax_year} Real Estate Tax Commitment Book (committed 2026-08-01, rate $10.25/$1,000)",
        "roll_reconciliation": roll_data["totals"],
        "validity": {
            "invalid_geoms": invalid,
            "duplicate_primary_parcelids": len(dup_pids),
            "duplicate_parcelid_list": dup_pids,
        },
        "overlaps": {
            "overlaps_gt_1m2": ov_gt_1m2,
            "overlap_m2_gt_1m2": round(ov_m2_tot, 2),
        },
        "coverage_and_containment": {
            "n_features": len(features),
            "area_method": "geodesic (GRS80 ellipsoid)",
            "digitized_acres": round(tot_ac, 1),
            "tiger_aland_m2": C.ALAND_M2,
            "tiger_aland_acres": round(aland_ac, 1),
            "acres_vs_aland_pct": round(tot_ac / aland_ac * 100, 1),
            "cousub_geodesic_acres": round(cou_ac, 1),
            "town_coverage_pct_of_cousub": round(tot_ac / cou_ac * 100, 1),
            "containment_pct_inside_cousub": round(inside_m2 / tot_m2 * 100, 2) if tot_m2 else 0.0,
            "parcels_mostly_outside": mostly_out,
        },
        "tax_roll_join": {
            "match_breakdown": dict(match_counts),
            "dropped_nonparcel": dict(dropped_nonparcel),
            "dropped_unlabeled_noise": dropped_noise,
            "linked_accounts": len(linked_accts_set),
            "total_book_accounts": total_book_accts,
            "linked_accounts_pct": round(len(linked_accts_set) / total_book_accts * 100, 1),
            "linked_value": linked_val,
            "total_book_value": total_book_val,
            "linked_value_pct": round(linked_val / total_book_val * 100, 1),
        },
        "area_reconciliation": recon_stats,
        "by_sheet": dict(sorted(Counter(f["properties"]["sheet"] for f in features).items())),
        "linked_by_sheet": dict(sorted(Counter(f["properties"]["sheet"] for f in features if f["properties"].get("tax_account") is not None).items())),
    }

    with open(os.path.join(C.QA_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))

    plot_final_vs_tiger(features, cou_geo, os.path.join(C.QA_DIR, "final_parcels_vs_tiger.png"))


if __name__ == "__main__":
    main()
