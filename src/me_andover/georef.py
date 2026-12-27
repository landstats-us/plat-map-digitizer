"""Stage 1: Parse embedded ArcMap GeoPDF transforms for Andover IndexMap + sheets 001..017."""
from __future__ import annotations
import json
import os
import config as C
import geo_utils as G


def main():
    C.ensure_dirs()
    georef = {"index": G.parse_geopdf_transform(C.INDEX_PDF)}
    print(
        f"index: max_resid={georef['index']['max_resid_m']:.3f}m  "
        f"scale=1\":{georef['index']['ft_per_in']:.1f}ft  "
        f"m/pt={georef['index']['m_per_pt']:.4f}",
        flush=True,
    )
    for s in C.ALL_SHEETS:
        tr = G.parse_geopdf_transform(C.SHEETS[s]["pdf"])
        georef[s] = tr
        print(
            f"  sheet {s}: max_resid={tr['max_resid_m']:.3f}m  "
            f"scale=1\":{tr['ft_per_in']:.1f}ft  "
            f"m/pt={tr['m_per_pt']:.4f}",
            flush=True,
        )
    out = os.path.join(C.WORK_DIR, "georef.json")
    with open(out, "w") as f:
        json.dump(georef, f, indent=2)
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
