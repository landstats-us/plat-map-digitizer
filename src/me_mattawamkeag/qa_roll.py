"""QA helper: compare OCR labels & polygon areas against 2026 Valuation Book per sheet."""
from __future__ import annotations
import json
import os
import re
from collections import Counter, defaultdict
import config as C
from clip_merge import _norm_lot_key, _tax_map_for_sheet


def main():
    roll = json.load(open(C.TAX_ROLL_JSON))
    by_tmap: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in roll["records"]:
        if r.get("is_personal_only") or r.get("map") == "27":
            continue
        by_tmap[r["map"]][_norm_lot_key(r["lot"])].append(r)

    seen_by_tmap: dict[str, Counter] = defaultdict(Counter)
    sheet_stats = []
    for s in C.ALL_SHEETS:
        pp = os.path.join(C.WORK_DIR, f"map_{s}.polys.json")
        lp = os.path.join(C.WORK_DIR, f"map_{s}.labels.json")
        if not (os.path.exists(pp) and os.path.exists(lp)):
            continue
        polys = json.load(open(pp))["parcels"]
        labels = json.load(open(lp))
        tm = _tax_map_for_sheet(s)
        valid = by_tmap[tm]
        matched = unlabeled = off_roll = 0
        for p in polys:
            l = labels.get(str(p["id"]), {})
            lk = _norm_lot_key(l.get("lot"))
            if not lk:
                unlabeled += 1
            elif lk in valid:
                matched += 1
                seen_by_tmap[tm][lk] += 1
            else:
                off_roll += 1
        sheet_stats.append((s, C.SHEETS[s]["code"], len(polys), matched, off_roll, unlabeled, len(valid)))

    print(f"{'M':>2s} {'Code':>4s} {'Poly':>4s} {'OnRoll':>6s} {'OffRoll':>7s} {'NoLbl':>5s} {'RollLots':>8s}")
    for row in sheet_stats:
        print(f"{row[0]:>2s} {row[1]:>4s} {row[2]:4d} {row[3]:6d} {row[4]:7d} {row[5]:5d} {row[6]:8d}")

    print("\nMissing roll lots by tax map (excluding -9x trailer subs):")
    for tm in sorted(by_tmap.keys(), key=int):
        miss = []
        for lk, recs in sorted(by_tmap[tm].items()):
            if seen_by_tmap[tm][lk] == 0:
                if re.search(r"-9\d$", lk) and recs[0].get("taxacres") is None:
                    continue
                miss.append(f"{lk}({recs[0].get('taxacres')})")
        if miss:
            print(f"  map {tm:>2s} ({len(miss):2d}): {', '.join(miss[:20])}{' ...' if len(miss)>20 else ''}")


if __name__ == "__main__":
    main()
