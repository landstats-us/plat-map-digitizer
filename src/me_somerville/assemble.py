"""Stage 3 (Somerville): assemble sheets into one common ground-feet frame.

Somerville sheets do NOT share parcels (neighbours are shown as blank "Adjacent
Maps" shading, not duplicated lots), so the Pittston shared-parcel stitch does not
apply. Instead we use the INDEX sheet: it carries a vector "Map N" label at the
centre of each sheet's box, which gives every sheet's RELATIVE world centre. We:

  1. read each sheet's centre from the Index label positions (page pts, y-flipped)
  2. place each sheet's parcels (true ground feet, correct per-sheet scale) so the
     sheet's map-face centre lands on its index centre, scaled by `s` ft per index pt
  3. search `s` (feet per index point) so the assembled town line best matches the
     cousub shape — the one true scale makes the perimeter town-lines form the town

Output: data/georef/offsets.json (per-sheet offset in the common true-feet frame),
consumed unchanged by georeference.py.
"""
from __future__ import annotations
import json, os, re
import numpy as np
from scipy.spatial import cKDTree
import fitz
from shapely.geometry import Polygon
import config as C
import geo_utils as G

LABEL_RE = re.compile(r"^\d{1,2}$")


def index_centers():
    """Map sheet name -> (x, y) of its label on the Index, y-flipped to north-up."""
    doc = fitz.open(C.pdf_path("Index")); page = doc[0]; Hidx = page.rect.height
    out = {}
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                t = s["text"].strip()
                if LABEL_RE.match(t) and s["size"] >= 40:     # 72pt main, 48pt insets
                    n = int(t)
                    if 1 <= n <= 16:
                        x0, y0, x1, y1 = s["bbox"]            # glyph bbox centre = box centre
                        out[f"Map{n:02d}"] = ((x0 + x1) / 2, Hidx - (y0 + y1) / 2)
    doc.close()
    return out


def sheet_local(sheet):
    """Map-face centre (true feet, y-up) of a sheet, plus its extract dict."""
    ex = json.load(open(os.path.join(C.WORK_DIR, f"{sheet}.extract.json")))
    H = ex["page_pts"][1]; W = ex["page_pts"][0]; ftpt = ex["ft_per_pt"]
    x_div = ex["neatline_pt"][0]
    cx = (x_div + W) / 2.0 * ftpt
    cy = (H / 2.0) * ftpt
    return ex, np.array([cx, cy])


def townline_pts_local(ex):
    H = ex["page_pts"][1]; ftpt = ex["ft_per_pt"]
    return [(x * ftpt, (H - y) * ftpt) for pl in ex["townline"] for (x, y) in pl]


def main():
    centers = index_centers()
    sheets = [s for s in C.PARCEL_SHEETS if s in centers]
    missing = [s for s in C.PARCEL_SHEETS if s not in centers]
    print(f"index centers: {len(centers)}; placing {len(sheets)} sheets" +
          (f"; MISSING {missing}" if missing else ""))

    data = {}; cxs = []
    for s in sheets:
        ex, face_c = sheet_local(s)
        data[s] = {"face_c": face_c, "idx_c": np.array(centers[s]), "town": townline_pts_local(ex)}
        cxs.append(centers[s])
    idx_centroid = np.mean(cxs, axis=0)

    def offsets_for(scale):
        return {sh: (scale * (data[sh]["idx_c"] - idx_centroid) - data[sh]["face_c"]) for sh in sheets}

    cou = G.load_cousub_utm()
    tgt = G.resample_ring(np.array(cou.exterior.coords), 2000)
    tree = cKDTree(tgt)

    def rigid(A, B):
        mA, mB = A.mean(0), B.mean(0); M = (A - mA).T @ (B - mB)
        U, S, Vt = np.linalg.svd(M); R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1; R = Vt.T @ U.T
        return R, mB - R @ mA

    def evaluate(scale):
        offs = offsets_for(scale)
        pts = [(x + offs[sh][0], y + offs[sh][1]) for sh in sheets for (x, y) in data[sh]["town"]]
        if len(pts) < 20:
            return 1e18, None
        src = np.array(pts) * C.M_PER_FT
        mu_s, mu_t = src.mean(0), tgt.mean(0); best = 1e18
        for deg in range(-25, 26, 3):
            th = np.radians(deg); c, sn = np.cos(th), np.sin(th)
            R = np.array([[c, -sn], [sn, c]]); t = mu_t - R @ mu_s
            for _ in range(30):
                m = (R @ src.T).T + t; d, idx = tree.query(m)
                sel = d <= np.quantile(d, 0.7); R, t = rigid(src[sel], tgt[idx][sel])
            m = (R @ src.T).T + t; d, _ = tree.query(m)
            best = min(best, float(np.median(d)))
        return best, offs

    best = None
    for scale in np.arange(12.0, 45.0, 1.0):
        med, offs = evaluate(scale)
        if best is None or med < best[1]:
            best = (scale, med, offs)
    for scale in np.arange(best[0] - 1.0, best[0] + 1.01, 0.2):
        med, offs = evaluate(scale)
        if med < best[1]:
            best = (scale, med, offs)
    scale, med, offs = best
    print(f"best feet/index-pt = {scale:.2f}  town-line median fit ~{med:.0f} m")

    out = {"frame": "town_local_feet (north up; index-placed)",
           "feet_per_index_pt": round(float(scale), 3),
           "offsets": {s: [float(offs[s][0]), float(offs[s][1])] for s in sheets},
           "unplaced": missing}
    with open(os.path.join(C.GEOREF_DIR, "offsets.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"placed {len(sheets)}/{len(C.PARCEL_SHEETS)} sheets; wrote offsets.json")


if __name__ == "__main__":
    main()
