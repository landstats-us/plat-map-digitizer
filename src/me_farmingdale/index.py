"""Stage 2 (placement): position every detail sheet in one common ground-feet frame
using the INDEX sheet layout.

Farmingdale's detail sheets do NOT share parcels (they tile the town without overlap),
so we cannot stitch them by shared geometry the way Pittston does. Instead we use the
Index "Property Map Index" sheet, which shows all 33 numbered cells in one north-up
Maine-State-Plane-West frame at 1in=1000ft.

OCR of the bold cell numbers on the 1000ft Index is unreliable (only ~13/33 read, the
dense village numbers too small) — the same problem the Newfield layer hit — so the
cell centres are a REVIEWED lookup (fraction of the Index display page), cross-checked
with `python3 index.py verify` (renders the numbers at the lookup positions). Because
every sheet shares the Index's scale and orientation, placing a sheet = translating its
face centre onto its Index cell centre; georeference.py then locks the whole frame to
the Census cousub via the drawn town boundary.

Output: data/georef/offsets.json (per-sheet [dx,dy] in Index ground feet, north-up).
"""
from __future__ import annotations
import json, os
import numpy as np
import config as C

# Index display page (after /Rotate=90): 1224 x 792 pt; fractions are of that page.
IDX_W, IDX_H = 1224.0, 792.0
FT_PER_PT_IDX = C.FT_PER_PT_INDEX
PAGE_H = 792.0
FACE = (238.0, 21.0, 1183.0, 770.0)   # detail-sheet map face (display pts)

# Reviewed cell-centre lookup: Map## -> (x_frac, y_frac) on the Index display page.
SHEET_CENTERS_FRAC = {
    "Map01": (0.215, 0.570), "Map02": (0.360, 0.740), "Map03": (0.500, 0.740),
    "Map04": (0.640, 0.710), "Map05": (0.720, 0.720), "Map06": (0.220, 0.500),
    "Map07": (0.370, 0.550), "Map08": (0.500, 0.620), "Map09": (0.620, 0.618),
    "Map10": (0.730, 0.600), "Map11": (0.220, 0.408), "Map12": (0.341, 0.418),
    "Map13": (0.514, 0.448), "Map14": (0.651, 0.453), "Map15": (0.710, 0.520),
    "Map16": (0.290, 0.270), "Map17": (0.375, 0.270), "Map18": (0.479, 0.300),
    "Map19": (0.640, 0.342), "Map20": (0.732, 0.356), "Map21": (0.780, 0.725),
    "Map22": (0.875, 0.725), "Map23": (0.800, 0.652), "Map24": (0.860, 0.675),
    "Map25": (0.800, 0.592), "Map26": (0.875, 0.585), "Map27": (0.764, 0.465),
    "Map28": (0.810, 0.482), "Map29": (0.860, 0.515), "Map30": (0.764, 0.410),
    "Map31": (0.820, 0.422), "Map32": (0.749, 0.310), "Map33": (0.785, 0.335),
}


def index_ground_center(sheet):
    fx, fy = SHEET_CENTERS_FRAC[sheet]
    return np.array([fx * IDX_W * FT_PER_PT_IDX,
                     (1.0 - fy) * IDX_H * FT_PER_PT_IDX])


def face_center_local(sheet):
    ftpt = C.ft_per_pt(sheet)
    cx = (FACE[0] + FACE[2]) / 2.0
    cy = (FACE[1] + FACE[3]) / 2.0
    return np.array([cx * ftpt, (PAGE_H - cy) * ftpt])


def build():
    offsets = {}
    for s in C.PARCEL_SHEETS:
        offsets[s] = (index_ground_center(s) - face_center_local(s)).tolist()
    out = {"frame": "index ground feet (north-up, Maine SP West aligned)",
           "method": "index-cell-centre placement (reviewed lookup)",
           "offsets": offsets, "centers_frac": SHEET_CENTERS_FRAC}
    with open(os.path.join(C.GEOREF_DIR, "offsets.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"Placed {len(offsets)} sheets via Index cell centres -> offsets.json")
    return out


def verify():
    """Render the Index with each sheet number drawn at its lookup position +
    its sheet footprint rectangle, to eyeball the cell assignment."""
    import fitz, cv2
    doc = fitz.open(C.pdf_path("Index")); pg = doc[0]
    pix = pg.get_pixmap(dpi=200)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
    H, W = img.shape[:2]
    for s, (fx, fy) in SHEET_CENTERS_FRAC.items():
        x, y = int(fx * W), int(fy * H)
        ftpt = C.ft_per_pt(s)
        # footprint half-size in Index display px = (face size in ft) / (idx ft/pt) / 2
        hw = (FACE[2] - FACE[0]) * ftpt / FT_PER_PT_IDX / 2 / IDX_W * W
        hh = (FACE[3] - FACE[1]) * ftpt / FT_PER_PT_IDX / 2 / IDX_H * H
        cv2.rectangle(img, (int(x - hw), int(y - hh)), (int(x + hw), int(y + hh)),
                      (255, 0, 0), 1)
        cv2.putText(img, s[3:], (x - 8, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255), 2)
    out = os.path.join(C.QA_DIR, "index_placement_verify.png")
    cv2.imwrite(out, img); doc.close()
    print("Wrote", out)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        verify()
    else:
        build()
