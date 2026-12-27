"""Build parcelid -> WGS84/UTM19N ground-control points from Maine E911 addresses
matched to the 2026-2027 Real Estate Tax Commitment Book.

Outputs: data/windsor/work/e911_gcps.json
"""
from __future__ import annotations
import collections
import json
import os
import re
import sys
from pyproj import Transformer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

_to_utm = Transformer.from_crs(C.CRS_GEO, C.CRS_WORK, always_xy=True)


def norm_addr(s: str | None) -> str:
    if not s:
        return ""
    s = s.upper().strip()
    s = s.replace("'", "").replace("-", " ")
    s = re.sub(r"[.,#()]", " ", s)
    s = re.sub(r"\bMARY\s+BETH\b", "MARYBETH", s)
    s = re.sub(r"\bMAXCYS\s+MILLS?\b", "MAXCYS MILL", s)
    s = re.sub(r"\bROAD\b", "RD", s)
    s = re.sub(r"\bLANE\b", "LN", s)
    s = re.sub(r"\bDRIVE\b", "DR", s)
    s = re.sub(r"\bSTREET\b", "ST", s)
    s = re.sub(r"\bAVENUE\b", "AVE", s)
    s = re.sub(r"\bCOURT\b", "CT", s)
    s = re.sub(r"\bSOUTH\b", "S", s)
    s = re.sub(r"\bNORTH\b", "N", s)
    s = re.sub(r"\bEAST\b", "E", s)
    s = re.sub(r"\bWEST\b", "W", s)
    s = re.sub(r"\bPOINT\b", "PT", s)
    s = re.sub(r"\bBROOK\b", "BK", s)
    s = re.sub(r"\bPVT\b|\bPRIVATE\b|\bEXT\b", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Add RD suffix for known bare road names in Windsor's Trio book
    s = re.sub(r"^(\d+[A-Z]?\s+(?:AUGUSTA ROCKLAND|S BELFAST|WEEKS MILLS|COOPERS MILLS|MARYBETH SANTRY))$", r"\1 RD", s)
    return s


def norm_e911_mbl(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip().upper()
    if not s or s == "0" or "TAX MAP" in s:
        return None
    s = s.replace("/", "-").strip()
    s = re.sub(r"^R(\d)", r"\1", s)
    s = re.sub(r"^U-(\d+)-", r"U\1-", s)
    s = re.sub(r"^(\d+)\s+(\d+)\s*([A-Z]?)$", r"\1-\2\3", s)
    s = re.sub(r"-T$", "", s)
    s = re.sub(r"([0-9])T$", r"\1", s)
    m = re.match(r"^(U\d+|\d+)-(.+)$", s)
    if not m:
        return None
    mp_raw, lot_raw = m.group(1), m.group(2)
    if mp_raw.startswith("U"):
        mp = f"U{int(mp_raw[1:]):02d}"
    else:
        mp = f"R{int(mp_raw):02d}"
    # Normalize leading zeros and split letter suffixes consistently with tax roll
    # e.g. '008-007-A' -> 'R08-7-A', tax roll has 'R08-7-A'
    parts = []
    for p in lot_raw.split("-"):
        pm = re.match(r"^0*(\d+)([A-Z]*)$", p)
        if pm:
            parts.append(f"{pm.group(1)}{pm.group(2)}")
        elif p:
            parts.append(p)
    return f"{mp}-" + "-".join(parts)


def main():
    tr = json.load(open(C.TAX_ROLL_JSON))
    ea = json.load(open(C.E911_ADDRESSES))

    # Build normalized indexes for Windsor E911 points
    e_by_addr: dict[str, list[dict]] = collections.defaultdict(list)
    e_by_num_st: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    e_by_mbl: dict[str, list[dict]] = collections.defaultdict(list)

    all_pts = []
    for f in ea["features"]:
        p = f["properties"]
        if (p.get("TOWN") or "").upper() != "WINDSOR":
            continue
        geom = f["geometry"]
        if not geom or geom["type"] != "Point":
            continue
        lon, lat = geom["coordinates"][:2]
        ex, ey = _to_utm.transform(lon, lat)
        addr_raw = p.get("ADDRESS") or ""
        na = norm_addr(addr_raw)
        mbl_pid = norm_e911_mbl(p.get("MAP_BK_LOT"))
        rec = {
            "lon": round(lon, 7),
            "lat": round(lat, 7),
            "utm_x": round(ex, 2),
            "utm_y": round(ey, 2),
            "address": addr_raw,
            "address_norm": na,
            "mbl_raw": p.get("MAP_BK_LOT"),
            "mbl_pid": mbl_pid,
            "place_type": p.get("PLACE_TYPE"),
        }
        all_pts.append(rec)
        if na:
            e_by_addr[na].append(rec)
            parts = na.split()
            if len(parts) >= 2 and re.match(r"^\d+$", parts[0]):
                e_by_num_st[(parts[0], parts[1])].append(rec)
        if mbl_pid:
            e_by_mbl[mbl_pid].append(rec)

    # Match each tax roll record to E911 point(s)
    # Priority: (1) exact normalized situs addr, (2) exact MAP_BK_LOT, (3) house_num + first street token (if unique)
    gcps_by_pid: dict[str, dict] = {}
    stats = collections.Counter()
    for r in tr["records"]:
        pid = r["parcelid"]
        if not pid or r["map"] == "R00":
            continue
        sa = norm_addr(r["situs_addr"])
        pts = None
        src = None
        if sa and sa in e_by_addr:
            pts = e_by_addr[sa]
            src = "situs_addr"
        elif pid in e_by_mbl:
            pts = e_by_mbl[pid]
            src = "e911_mbl"
        elif sa:
            sp = sa.split()
            if len(sp) >= 2 and re.match(r"^\d+$", sp[0]) and len(sp[1]) >= 4:
                cands = e_by_num_st.get((sp[0], sp[1]), [])
                if len(cands) == 1:
                    pts = cands
                    src = "num_prefix"
        if not pts:
            continue
        stats[src] += 1
        # If multiple points for same parcel (e.g. mobile home park or duplex), take median or store all
        if pid in gcps_by_pid:
            gcps_by_pid[pid]["points"].extend(pts)
            gcps_by_pid[pid]["accounts"].append(r["account"])
        else:
            gcps_by_pid[pid] = {
                "parcelid": pid,
                "map": r["map"],
                "lot": r["lot"],
                "match_source": src,
                "accounts": [r["account"]],
                "owner": r["owner"],
                "situs_addr": r["situs_addr"],
                "acres": r["acres"],
                "points": list(pts),
            }

    # Compute representative (lon, lat, utm_x, utm_y) for each parcelid, checking spread
    gcps = []
    high_spread = 0
    for pid, g in sorted(gcps_by_pid.items()):
        xs = [p["utm_x"] for p in g["points"]]
        ys = [p["utm_y"] for p in g["points"]]
        lons = [p["lon"] for p in g["points"]]
        lats = [p["lat"] for p in g["points"]]
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
        spread = max(((x - cx) ** 2 + (y - cy) ** 2) ** 0.5 for x, y in zip(xs, ys)) if len(xs) > 1 else 0.0
        if spread > 150:
            high_spread += 1
        gcps.append({
            "parcelid": pid,
            "map": g["map"],
            "lot": g["lot"],
            "match_source": g["match_source"],
            "n_points": len(g["points"]),
            "spread_m": round(spread, 1),
            "lon": round(sum(lons) / len(lons), 7),
            "lat": round(sum(lats) / len(lats), 7),
            "utm_x": round(cx, 2),
            "utm_y": round(cy, 2),
            "accounts": g["accounts"],
            "owner": g["owner"],
            "situs_addr": g["situs_addr"],
            "acres": g["acres"],
            "all_points": [{"lon": p["lon"], "lat": p["lat"], "utm_x": p["utm_x"], "utm_y": p["utm_y"], "address": p["address"], "mbl_pid": p["mbl_pid"]} for p in g["points"]],
        })

    by_map = collections.Counter(g["map"] for g in gcps)
    out = {
        "n_e911_windsor_points": len(all_pts),
        "n_matched_parcelids": len(gcps),
        "high_spread_gt_150m": high_spread,
        "by_source": dict(stats),
        "by_map": dict(sorted(by_map.items())),
        "gcps": gcps,
        "all_e911_points": all_pts,
    }
    out_path = os.path.join(C.WORK_DIR, "e911_gcps.json")
    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"E911 Windsor pts: {len(all_pts)}  Matched parcelids: {len(gcps)}  High spread (>150m): {high_spread}")
    print("By source:", dict(stats))
    print("By map:", dict(sorted(by_map.items())))


if __name__ == "__main__":
    main()
