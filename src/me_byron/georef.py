"""Stage 1: Georeference Byron2023-Index.pdf (and Map18/Map001) to EPSG:26919 via the 4 town corners.

The AutoCAD Map 3D 2023 Index PDF plots the entire town of Byron orthogonally with its
four straight town lines (Roxbury, Andover / Andover North Surplus, Twp D / E, and
Twp 6 North of Weld) drawn cleanly inside the page frame. We detect the four exact
outer edges from the rendered non-white mask inside the map frame, fit robust lines
to each side, intersect them to obtain the four town corners to sub-point accuracy,
and fit both a 4-parameter similarity and 6-parameter affine transform to the Census
TIGER 2024 county subdivision corners (cosbidfp=2301709550). We also cross-check the
fitted scale against the printed 0-1600-3200 ft scale bar.
"""
from __future__ import annotations
import json
import os
import cv2
import numpy as np
import pymupdf
from shapely.geometry import LineString, Polygon
import config as C
import geo_utils as G


def _render_index_gray(dpi: int = 100) -> tuple[np.ndarray, float]:
    """Render Byron2023-Index.pdf upright (rotation applied by PyMuPDF) and return (img_rgb, pts_per_px)."""
    doc = pymupdf.open(C.INDEX_PDF)
    page = doc[0]
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    # Use unrotated PDF coordinates by applying derotation? No: work consistently in
    # page.rect (upright visual space) — wait, get_drawings() returns UNROTATED coords,
    # while get_pixmap() applies page.rotation! We store the exact rotation matrix too.
    pts_per_px = 72.0 / dpi
    return img, pts_per_px


def _fit_line_ransac(pts: np.ndarray, dep_is_x: bool = False) -> tuple[float, float, float, float]:
    """Fit ax + by + d = 0 robustly (a^2 + b^2 = 1) using iterative trimming."""
    x, y = pts[:, 0], pts[:, 1]
    keep = np.ones(len(pts), dtype=bool)
    for _ in range(8):
        if dep_is_x:
            m, c = np.polyfit(y[keep], x[keep], 1)
            res = np.abs(x - (m * y + c)) / np.hypot(1.0, m)
        else:
            m, c = np.polyfit(x[keep], y[keep], 1)
            res = np.abs(y - (m * x + c)) / np.hypot(1.0, m)
        thr = max(1.0, np.percentile(res[keep], 70) * 2.0)
        new_keep = res <= thr
        if new_keep.sum() < 10:
            break
        keep = new_keep
    if dep_is_x:
        m, c = np.polyfit(y[keep], x[keep], 1)
        a, b, d = 1.0, -m, -c
    else:
        m, c = np.polyfit(x[keep], y[keep], 1)
        a, b, d = -m, 1.0, -c
    nrm = np.hypot(a, b)
    a, b, d = a / nrm, b / nrm, d / nrm
    max_res = float(np.max(np.abs(a * x[keep] + b * y[keep] + d)))
    return float(a), float(b), float(d), max_res


def _intersect_lines(L1, L2) -> tuple[float, float]:
    a1, b1, d1 = L1[:3]
    a2, b2, d2 = L2[:3]
    det = a1 * b2 - a2 * b1
    return (float((b1 * d2 - b2 * d1) / det), float((d1 * a2 - d2 * a1) / det))


def find_index_town_corners_raw() -> dict[str, tuple[float, float]]:
    """Find the 4 town corners in raw (unrotated) PyMuPDF drawing coordinates of Byron2023-Index.pdf."""
    doc = pymupdf.open(C.INDEX_PDF)
    page = doc[0]
    # Collect ALL vertices of pastel fills + magenta parcel lines + blue water + brown ROW
    # inside the map area (excluding the right-hand legend panel where raw y > 2320)
    # Use the actual vector dashed/colored lines that lie on the perimeter of the town!
    # In raw PDF coords:
    #   South (Roxbury) ~ x ≈ 113, spanning y ∈ [150, 2130]
    #   North (Twp D/E) ~ x ≈ 1640, spanning y ∈ [158, 2295]
    #   West (Andover)  ~ y ≈ 140..158, spanning x ∈ [120, 1640]
    #   East (Twp 6)    ~ slanted from (115, 2132) to (1640, 2300)
    pts = []
    for d in page.get_drawings():
        r = d["rect"]
        if r.y1 > 2320 or r.x0 < 80:
            continue
        c = tuple(round(x, 2) for x in d["color"]) if d.get("color") else None
        f = tuple(round(x, 2) for x in d["fill"]) if d.get("fill") else None
        if f in (
            (0.9, 1.0, 0.95),
            (1.0, 0.9, 0.9),
            (0.93, 0.93, 0.93),
            (0.9, 0.93, 1.0),
            (1.0, 0.9, 1.0),
        ) or c in ((1.0, 0.0, 1.0), (0.45, 0.22, 0.28), (0.33, 0.33, 0.33)):
            for it in d["items"]:
                if it[0] == "l":
                    pts.append((it[1].x, it[1].y))
                    pts.append((it[2].x, it[2].y))
    arr = np.array(pts, dtype=np.float64)

    # Also render the exact page at 72 dpi (1 px = 1 pt) to find the outer town polygon cleanly!
    # Using the unrotated page? No, use derotation_matrix inverse to map upright pixels -> raw PDF pts.
    pix = page.get_pixmap(dpi=72, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    # In upright view (2592 wide x 1728 tall), the town fills ~ x ∈ [110, 2320], y ∈ [60, 1650].
    # Convert to grayscale, find non-white pixels (pastel fills are < 252 in at least one channel, lines much darker)
    nonwhite = (img.min(axis=2) < 250).astype(np.uint8) * 255
    # Crop out the map frame & title block on the right (upright x > 2310 or x < 110 or y < 60 or y > 1650)
    nonwhite[:, :110] = 0
    nonwhite[:, 2310:] = 0
    nonwhite[:60, :] = 0
    nonwhite[1650:, :] = 0
    # Close small dashed-line gaps & exclude outer text labels by taking connected components?
    # Better: find the four exact straight edges of the town boundary using the magenta/fill/dashed envelope!
    # First check raw vector extreme points using smaller bins AND exact edge filtering around known lines.
    rot = page.rotation_matrix
    inv_rot = ~rot

    # Extreme points per bin on raw vector cloud:
    def extreme_bins(coord_idx, val_idx, lo, hi, step, take_max):
        out = []
        for v0 in range(lo, hi, step):
            m = (arr[:, coord_idx] >= v0) & (arr[:, coord_idx] < v0 + step)
            if m.sum() == 0:
                continue
            sub = arr[m]
            idx = np.argmax(sub[:, val_idx]) if take_max else np.argmin(sub[:, val_idx])
            out.append(sub[idx])
        return np.array(out)

    # Note: white/unfilled map areas still have the dashed dark-gray outer town line!
    # Let's check actual outer envelope across 20-pt bins, keeping bins near the true straight line!
    # S edge (Roxbury): min x for y in [200, 2100]
    s_pts = extreme_bins(1, 0, 200, 2100, 20, take_max=False)
    # N edge (Twp D/E): max x for y in [200, 2260]
    n_pts = extreme_bins(1, 0, 200, 2260, 20, take_max=True)
    # W edge (Andover): min y for x in [150, 1600]
    w_pts = extreme_bins(0, 1, 150, 1600, 20, take_max=False)
    # E edge (Twp 6): max y for x in [150, 1600]
    e_pts = extreme_bins(0, 1, 150, 1600, 20, take_max=True)

    # Keep only the points within 15 pt of the extreme envelope (drops bins that fell inside unfilled area)
    def keep_outer(pts_b, val_idx, is_max, pct=85, band=15.0):
        # First fit rough line using top/bottom 25% of extreme-val points? Better: use convex hull!
        return pts_b

    # Fit line strictly from the outer boundary dashes! Check which line fits ALL 4 sides using
    # Hough-like best-support line on the extreme-bin points (maximize inliers within 2.5 pt!).
    def fit_support_line(pts_b, dep_is_x: bool, tol: float = 2.5):
        a = pts_b[:, 1] if dep_is_x else pts_b[:, 0]
        b = pts_b[:, 0] if dep_is_x else pts_b[:, 1]
        best_in = None
        best_cnt = -1
        n = len(pts_b)
        for i in range(n):
            for j in range(i + 1, n):
                if abs(a[j] - a[i]) < 200:
                    continue
                m = (b[j] - b[i]) / (a[j] - a[i])
                c = b[i] - m * a[i]
                res = np.abs(b - (m * a + c)) / np.hypot(1.0, m)
                inl = res <= tol
                cnt = int(inl.sum())
                if cnt > best_cnt:
                    best_cnt = cnt
                    best_in = inl
        m, c = np.polyfit(a[best_in], b[best_in], 1)
        if dep_is_x:
            L = (1.0, -m, -c)
        else:
            L = (-m, 1.0, -c)
        nrm = np.hypot(L[0], L[1])
        L = (float(L[0] / nrm), float(L[1] / nrm), float(L[2] / nrm))
        res_in = np.abs(L[0] * pts_b[best_in, 0] + L[1] * pts_b[best_in, 1] + L[2])
        return (*L, best_cnt, float(np.max(res_in)))

    LS = fit_support_line(s_pts, dep_is_x=True, tol=2.0)
    LN = fit_support_line(n_pts, dep_is_x=True, tol=2.0)
    LW = fit_support_line(w_pts, dep_is_x=False, tol=2.0)
    LE = fit_support_line(e_pts, dep_is_x=False, tol=2.0)

    print("Town boundary edge line fits (a, b, d, n_inliers, max_res_pt):")
    for lbl, L in [("S (Roxbury)", LS), ("N (Twp D/E)", LN), ("W (Andover)", LW), ("E (Twp 6)  ", LE)]:
        print(f"  {lbl}: a={L[0]:+.6f} b={L[1]:+.6f} d={L[2]:+.2f}  inliers={L[3]}  max_res={L[4]:.2f} pt")

    corners = {
        "SW": _intersect_lines(LS, LW),
        "NW": _intersect_lines(LN, LW),
        "NE": _intersect_lines(LN, LE),
        "SE": _intersect_lines(LS, LE),
    }
    return corners


def get_scale_bar_m_per_pt() -> float:
    """Measure the printed 0-1600-3200 ft scale bar in Byron2023-Index.pdf."""
    doc = pymupdf.open(C.INDEX_PDF)
    page = doc[0]
    xs = []
    for d in page.get_drawings():
        r = d["rect"]
        if 2430 <= r.y0 <= 2455 and 445 <= r.x0 <= 610 and (r.width > 100 or r.height > 10):
            xs.extend([r.x0, r.x1])
    span_pt = max(xs) - min(xs)
    return 3200.0 * C.M_PER_FT / span_pt


def fit_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Fit 2D similarity (scale, rotation, translation) mapping src (N,2) -> dst (N,2)."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    sc = src - mu_s
    dc = dst - mu_d
    # Complex least squares: z_d = a * z_s
    zs = sc[:, 0] + 1j * sc[:, 1]
    zd = dc[:, 0] + 1j * dc[:, 1]
    a = np.vdot(zs, zd) / np.vdot(zs, zs)
    M = np.array([
        [a.real, -a.imag, mu_d[0] - (a.real * mu_s[0] - a.imag * mu_s[1])],
        [a.imag,  a.real, mu_d[1] - (a.imag * mu_s[0] + a.real * mu_s[1])],
    ], dtype=np.float64)
    return M


def fit_affine(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Fit 6-parameter affine mapping src (N,2) -> dst (N,2)."""
    A = np.column_stack([src, np.ones(len(src))])
    px, *_ = np.linalg.lstsq(A, dst[:, 0], rcond=None)
    py, *_ = np.linalg.lstsq(A, dst[:, 1], rcond=None)
    return np.vstack([px, py])


def apply_affine(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    A = np.column_stack([pts, np.ones(len(pts))])
    return A @ M.T


def get_tiger_corners() -> dict[str, tuple[float, float]]:
    b_utm = G.load_cousub_utm()
    # Simplify to 4 corners
    simp = b_utm.simplify(100.0)
    coords = list(simp.exterior.coords)[:-1]
    if len(coords) != 4:
        raise RuntimeError(f"Expected 4 TIGER corners, got {len(coords)}: {coords}")
    # Identify NW (min x), NE (max y), SE (max x), SW (min y)
    pts = np.array(coords)
    return {
        "NW": tuple(pts[np.argmin(pts[:, 0])]),
        "NE": tuple(pts[np.argmax(pts[:, 1])]),
        "SE": tuple(pts[np.argmax(pts[:, 0])]),
        "SW": tuple(pts[np.argmin(pts[:, 1])]),
    }


def main():
    C.ensure_dirs()
    pdf_corners = find_index_town_corners_raw()
    tiger_corners = get_tiger_corners()
    scale_bar = get_scale_bar_m_per_pt()

    print("\nCorner coordinates:")
    order = ["NW", "NE", "SE", "SW"]
    for k in order:
        print(f"  {k}: PDF=({pdf_corners[k][0]:.2f}, {pdf_corners[k][1]:.2f})  UTM=({tiger_corners[k][0]:.1f}, {tiger_corners[k][1]:.1f})")

    src = np.array([pdf_corners[k] for k in order], dtype=np.float64)
    dst = np.array([tiger_corners[k] for k in order], dtype=np.float64)

    # Check edge lengths
    print("\nEdge lengths comparison (scale bar =", f"{scale_bar:.5f} m/pt):")
    for i in range(4):
        k1, k2 = order[i], order[(i + 1) % 4]
        l_pdf = float(np.linalg.norm(src[(i + 1) % 4] - src[i])) * scale_bar
        l_tgr = float(np.linalg.norm(dst[(i + 1) % 4] - dst[i]))
        print(f"  {k1}->{k2}: PDF={l_pdf:.1f} m  TIGER={l_tgr:.1f} m  diff={l_pdf - l_tgr:+.1f} m ({100*(l_pdf/l_tgr-1):+.2f}%)")

    # Note: raw PDF y runs West->East while x runs South->North (proper right-handed? check det!)
    # Compute signed area in PDF vs UTM to verify reflection!
    pdf_area = Polygon(src).area
    # signed area:
    def signed_area(xy):
        x, y = xy[:, 0], xy[:, 1]
        return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    sa_pdf = signed_area(src)
    sa_dst = signed_area(dst)
    print(f"\nSigned areas: PDF={sa_pdf:.1f}, UTM={sa_dst:.1f} (same sign = no flip)")

    # Fit similarity (flip src[:,0] if opposite orientation)
    src_fit = src.copy()
    M_aff = fit_affine(src, dst)
    res_aff = np.linalg.norm(apply_affine(M_aff, src) - dst, axis=1)
    # Check similarity with optional x-reflection handled automatically via affine SVD
    A2 = M_aff[:, :2]
    det = float(np.linalg.det(A2))
    print(f"Affine det={det:.4f} (sqrt(|det|)={abs(det)**0.5:.5f} m/pt vs scale bar {scale_bar:.5f} m/pt)")
    print(f"Affine corner residuals (m): {[round(float(r), 2) for r in res_aff]}, RMS={float(np.sqrt(np.mean(res_aff**2))):.2f} m")

    # If det < 0, reflect y before similarity fit
    if det < 0:
        src_r = np.column_stack([src[:, 0], -src[:, 1]])
        Mr = fit_similarity(src_r, dst)
        M_sim = np.array([[Mr[0, 0], -Mr[0, 1], Mr[0, 2]], [Mr[1, 0], -Mr[1, 1], Mr[1, 2]]], dtype=np.float64)
    else:
        M_sim = fit_similarity(src, dst)
    res_sim = np.linalg.norm(apply_affine(M_sim, src) - dst, axis=1)
    print(f"Similarity corner residuals (m): {[round(float(r), 2) for r in res_sim]}, RMS={float(np.sqrt(np.mean(res_sim**2))):.2f} m")

    # Check transformed PDF town polygon area vs TIGER area
    poly_pdf_utm = Polygon(apply_affine(M_aff, src))
    b_utm = G.load_cousub_utm()
    print(f"Area: affine PDF town={poly_pdf_utm.area/4046.8564224:.1f} ac vs TIGER={b_utm.area/4046.8564224:.1f} ac")
    iou = poly_pdf_utm.intersection(b_utm).area / poly_pdf_utm.union(b_utm).area
    print(f"Town boundary IoU (affine): {iou:.4f}")

    # Save affine (exact 4-corner fit) and similarity metrics
    out = {
        "index_pdf": C.INDEX_PDF,
        "crs_work": C.CRS_WORK,
        "scale_bar_m_per_pt": scale_bar,
        "pdf_corners_raw": {k: [round(v, 4) for v in pdf_corners[k]] for k in order},
        "tiger_corners_utm": {k: [round(v, 2) for v in tiger_corners[k]] for k in order},
        "affine_raw_to_utm": M_aff.tolist(),
        "similarity_raw_to_utm": M_sim.tolist(),
        "affine_corner_rms_m": round(float(np.sqrt(np.mean(res_aff**2))), 2),
        "similarity_corner_rms_m": round(float(np.sqrt(np.mean(res_sim**2))), 2),
        "town_boundary_iou": round(float(iou), 5),
    }
    with open(C.GEOREF_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {C.GEOREF_JSON}")


if __name__ == "__main__":
    main()
