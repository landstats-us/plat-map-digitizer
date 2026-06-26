"""Stage 2: calibrate the neatline (map-face rectangle) across sheets.

All landscape sheets (1224x792pt) come from one CAD plot template, so the neatline
sits at a near-constant page-point rectangle. Per-sheet detection in render.py can
snap to a strong internal line (e.g. a long road or matchline) on sparse sheets, so
here we compute the robust CONSENSUS neatline (median of each edge, in normalized
page fractions) over all sheets of the same page size and override outliers with it.
R7 has a different page size (612x792 portrait) and is handled in its own group.

Updates each data/parsonsfield/raster/<sheet>.frame.json in place: adds
`frame_px_detected` (original) and overwrites `frame_px` with the consensus.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import config as C

TOL = 0.04   # a detected edge within 4% of the consensus is considered "good"


def load(sheet):
    return json.load(open(os.path.join(C.RASTER_DIR, f"{sheet}.frame.json")))


def main():
    metas = {s: load(s) for s in C.PARCEL_SHEETS}
    # group by page size
    groups = {}
    for s, m in metas.items():
        key = tuple(round(v) for v in m["page_pts"])
        groups.setdefault(key, []).append(s)

    def modal_extreme(fracs, want_outer_min, bin_w=0.004, lo=0.0, hi=1.0, min_count=3):
        """Bin the per-sheet edge fractions; among bins with >= min_count members
        and within [lo,hi], return the most-extreme bin center (the template border:
        the neatline is the *outermost* line, and it recurs on many sheets even when
        sparse sheets fall back to an inner line)."""
        vals = [v for v in fracs if lo <= v <= hi]
        bins = {}
        for v in vals:
            bins.setdefault(round(v / bin_w), []).append(v)
        good = [(k, np.mean(vs)) for k, vs in bins.items() if len(vs) >= min_count]
        if not good:
            good = [(k, np.mean(vs)) for k, vs in bins.items()]
        centers = [c for _, c in good]
        return min(centers) if want_outer_min else max(centers)

    consensus = {}
    for key, sheets in groups.items():
        F = [[metas[s]["frame_px"][i] / (metas[s]["w"] if i % 2 == 0 else metas[s]["h"])
              for i in range(4)] for s in sheets]
        F = np.array(F)
        x0 = modal_extreme(F[:, 0], True, hi=0.30)
        y0 = modal_extreme(F[:, 1], True, hi=0.30)
        x1 = modal_extreme(F[:, 2], False, lo=0.70)
        # bottom = face/title divider: most common horizontal in [0.85,0.94] of page
        y1 = modal_extreme(F[:, 3], False, lo=0.85, hi=0.945, min_count=2)
        med = np.array([x0, y0, x1, y1])
        consensus[key] = med
        print(f"page {key}: {len(sheets)} sheets  consensus frac="
              f"[{med[0]:.3f},{med[1]:.3f},{med[2]:.3f},{med[3]:.3f}]")

    for s, m in metas.items():
        key = tuple(round(v) for v in m["page_pts"])
        med = consensus[key]
        w, h = m["w"], m["h"]
        cons_px = [int(med[0] * w), int(med[1] * h), int(med[2] * w), int(med[3] * h)]
        det = m["frame_px"]
        det_frac = [det[i] / (w if i % 2 == 0 else h) for i in range(4)]
        dev = max(abs(det_frac[i] - med[i]) for i in range(4))
        m["frame_px_detected"] = det
        m["frame_px"] = cons_px
        m["frame_consensus"] = True
        m["frame_dev_from_consensus"] = round(dev, 4)
        json.dump(m, open(os.path.join(C.RASTER_DIR, f"{s}.frame.json"), "w"), indent=2)
        flag = "  <-- overrode outlier" if dev > TOL else ""
        print(f"  {s:4} consensus_frame={cons_px} dev={dev:.3f}{flag}")


if __name__ == "__main__":
    main()
