"""Parse Hudson, ME 2026 Real Estate Tax Commitment Book PDF (ActiveReports 11 TRIO)
and join it to acquire.axisgis_parcel_hudsonme_3ce732ae, writing output/hudson/parcels.geojsonl
and loading acquire.hudson_me (idempotent).

Reconciles penny-for-penny against page 207 Final Totals:
  Land:       $45,474,400
  Building:   $74,053,400
  Exempt:      $7,324,760
  Assessment: $112,203,040
  Tax:        $1,935,505.25
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict

import psycopg2
from psycopg2.extras import execute_values

ROOT = "/mnt/big2/home/tjwebb/workspace/landstats/plat-map-digitizer"
PDF_PATH = os.path.join(ROOT, "data/hudson/pdfs/hudson_2026_commitment.pdf")
WORK_DIR = os.path.join(ROOT, "data/hudson/work")
OUT_DIR = os.path.join(ROOT, "output/hudson")
COMMITMENT_URL = "https://townofhudson.me/wp-content/uploads/2026-Tax-Commitment-Book.pdf"
AXISGIS_URL = "https://www.axisgis.com/HudsonME/"
DB_TABLE = "acquire.hudson_me"

_HEADER_RE = re.compile(
    r"^\s*(\d+)\s+(.+?)\s{2,}([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})\s*$"
)
_TOTALS_RE = re.compile(
    r"^Final Totals:\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+\.\d{2})"
)
_ACRES_RE = re.compile(r"Acres\s+([\d,]+\.\d+|[\d,]+)")
_STATE_ZIP_RE = re.compile(r",\s*[A-Z]{2}\s+\d{5}|\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b")
_EXEMPT_CODE_RE = re.compile(r"^\d{2}\s+\S")
_DEED_RE = re.compile(r"B(\d+)\s*P(\d+)(?:\s+(\d{2}/\d{2}/\d{4}))?", re.I)
_MAPLOT_RE = re.compile(r"^0*(\d{1,2})\s*-\s*([0-9A-Za-z.\-/,& ]+)$")


def norm_lot(raw: str) -> str:
    s = re.sub(r"\s+", "", str(raw or "").strip().upper())
    parts = re.split(r"([.\-])", s)
    out = []
    for p in parts:
        if p in (".", "-"):
            out.append(p)
        elif p.isdigit():
            out.append(str(int(p)))
        else:
            m = re.match(r"^0*(\d+)([A-Z]+\d*)$", p)
            out.append(f"{int(m.group(1))}{m.group(2)}" if m else p)
    return "".join(out)


def canonical_key(map_s: str, lot_s: str) -> str | None:
    if not map_s or not lot_s:
        return None
    m = str(int(map_s)) if str(map_s).strip().isdigit() else str(map_s).strip().upper()
    l = norm_lot(lot_s)
    # Collapse "-A" -> "A" only for loose key; canonical preserves hyphen
    return f"{m}-{l}"


def loose_key(map_s: str, lot_s: str) -> str | None:
    ck = canonical_key(map_s, lot_s)
    if not ck:
        return None
    m, l = ck.split("-", 1)
    l2 = re.sub(r"(?<=\d)-(?=[A-Z])", "", l)
    l2 = re.sub(r"-(?=ON\d*$)", "-ON", l2)
    return f"{m}-{l2}"


def parse_map_lot(rl: str) -> tuple[str | None, str | None, str | None]:
    s = rl.strip()
    if not s or re.match(r"^B\d+P\d+", s, re.I) or re.fullmatch(r"\d{2}/\d{2}/\d{4}", s):
        return None, None, None
    if re.fullmatch(r"0+-0+", s):
        return None, None, None
    # Reject street addresses or phone numbers
    if re.search(r"\b(RD|ROAD|ST|STREET|AVE|LN|LANE|DR|DRIVE|WAY|CT|PL|TRL|RT|ROUTE|PO\s*BOX|BOX)\b", s, re.I):
        return None, None, None
    m = _MAPLOT_RE.match(s)
    if not m:
        return None, None, None
    mn = str(int(m.group(1)))
    if not (1 <= int(mn) <= 30):
        return None, None, None
    rest = m.group(2).strip()
    if re.fullmatch(r"\d{2}-\d{4}", rest):
        return None, None, None
    if not re.fullmatch(r"[0-9A-Za-z.\-/ ]+", rest):
        return None, None, None
    # Detect trailing space-separated unit token like "10-03 MH" or "02-12 B"
    toks = rest.split()
    unit = None
    lot = rest
    if len(toks) == 2 and toks[1].upper() in ("ON", "MH", "LOT", "B", "A", "C", "D", "T", "Z"):
        if toks[1].upper() in ("A", "B", "C", "D"):
            lot = toks[0] + toks[1].upper()
        else:
            lot = toks[0]
            unit = toks[1].upper()
    elif len(toks) > 1:
        return None, None, None
    return mn, norm_lot(lot), unit


def parse_pdf(pdf_path: str = PDF_PATH) -> dict:
    txt = subprocess.check_output(["pdftotext", "-layout", pdf_path, "-"], text=True)
    records = []
    cur = None
    expected = None

    def flush():
        nonlocal cur
        if cur is None:
            return
        raw_left = [l.strip() for l in cur["left_lines"] if l.strip()]
        ml_idx = None
        mn = ln = unit = None
        ml_raw = None
        for idx, rl in enumerate(raw_left):
            cm, cl, cu = parse_map_lot(rl)
            if cm and cl:
                ml_idx, mn, ln, unit, ml_raw = idx, cm, cl, cu, rl
                break
        if ml_idx is not None:
            before_ml = raw_left[:ml_idx]
            deed_parts = raw_left[ml_idx + 1:]
        else:
            before_ml = raw_left
            deed_parts = []
            for idx, rl in enumerate(raw_left):
                if re.fullmatch(r"0+-0+(?:-\d+)?", rl):
                    ml_raw = rl
                    before_ml = raw_left[:idx]
                    deed_parts = raw_left[idx + 1:]
                    break
        owner_parts, mail_parts, situs = [], [], None
        if before_ml:
            sz_idx = None
            for idx, rl in enumerate(before_ml):
                if _STATE_ZIP_RE.search(rl):
                    sz_idx = idx
            if sz_idx is not None and sz_idx + 1 < len(before_ml):
                situs = before_ml[sz_idx + 1]
                pre = before_ml[:sz_idx + 1]
            else:
                pre = before_ml
            if pre:
                owner_parts.append(pre[0])
                addr_start = len(pre)
                for idx in range(1, len(pre)):
                    rl = pre[idx]
                    if (
                        re.match(r"^(?:\d+|P\.?\s*O\.?\s*BOX|PO\s*B(?:OX)?\b|C/O|ATTN|RR\s+\d|HC\s+\d)", rl, re.I)
                        or _STATE_ZIP_RE.search(rl)
                        or re.search(r"\b(RD|ROAD|ST|STREET|AVE|AVENUE|LN|LANE|DR|DRIVE|WAY|TRL|TRAIL|HWY|BOX|ROUTE|RT|COVE|LOOP|PATH|CIR|CIRCLE|PL|PLACE)\b", rl, re.I)
                    ):
                        addr_start = idx
                        break
                    owner_parts.append(rl)
                mail_parts = pre[addr_start:]
        deed_ref = " ".join(deed_parts) if deed_parts else None
        dm = _DEED_RE.search(deed_ref or "")
        book, page, sdate = (dm.group(1), dm.group(2), dm.group(3)) if dm else (None, None, None)
        owner = "; ".join(owner_parts) if owner_parts else None
        owner_street = owner_city = owner_state = owner_zip = None
        mailing_addr = ", ".join(mail_parts) if mail_parts else None
        if mail_parts:
            last = mail_parts[-1]
            msz = re.match(r"^(.+?)[,\s]+([A-Z]{2})\s+(\d{5}(?:-\d{4})?)$", last, re.I)
            if msz:
                owner_city = msz.group(1).strip(" ,")
                owner_state = msz.group(2).upper()
                owner_zip = msz.group(3)
                owner_street = ", ".join(mail_parts[:-1]).strip(" ,") or None
            else:
                owner_street = mailing_addr
        is_sub = bool(unit) or bool(ln and (
            re.search(r"(?:ON\d*|-?99|-?98)$", ln, re.I)
            or (cur["acres"] is None and re.search(r"-?\d+H$", ln, re.I))
        ))
        records.append({
            "account": int(cur["account"]),
            "owner": owner,
            "mailing_addr": mailing_addr,
            "owner_street": owner_street,
            "owner_city": owner_city,
            "owner_state": owner_state,
            "owner_zip": owner_zip,
            "situs_addr": situs,
            "map_lot_raw": ml_raw,
            "map": mn,
            "lot": ln,
            "unit": unit,
            "is_sub": is_sub,
            "canonical_key": canonical_key(mn, ln) if mn and ln else None,
            "loose_key": loose_key(mn, ln) if mn and ln else None,
            "taxacres": cur["acres"],
            "land_value": cur["land"],
            "building_value": cur["building"],
            "exempt_value": cur["exempt"],
            "total_value": cur["land"] + cur["building"],
            "net_value": cur["assessment"],
            "tax_amount": cur["tax"],
            "exemptions": cur["exemptions"],
            "deed_ref": deed_ref,
            "book": book,
            "page": page,
            "sale_date": sdate,
        })
        cur = None

    in_footer = False
    for line in txt.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("Page Totals:") or s.startswith("Subtotals:"):
            in_footer = True
            flush()
            continue
        mt = _TOTALS_RE.match(s)
        if mt:
            in_footer = True
            flush()
            expected = {
                "land": int(mt.group(1).replace(",", "")),
                "building": int(mt.group(2).replace(",", "")),
                "exempt": int(mt.group(3).replace(",", "")),
                "net": int(mt.group(4).replace(",", "")),
                "tax": round(float(mt.group(5).replace(",", "")), 2),
            }
            continue
        if (
            (s.startswith("Hudson") and "Real Estate Tax Commitment Book" in s)
            or ("2026 Tax Commitment" in s and "Page" in s)
            or (s.startswith("Account") and "Name & Address" in s)
            or (s.startswith("Land") and "Building" in s and "Exempt" in s)
        ):
            in_footer = False
            continue
        if in_footer:
            continue
        mh = _HEADER_RE.match(line)
        if mh:
            flush()
            cur = {
                "account": mh.group(1),
                "left_lines": [mh.group(2).strip()],
                "land": int(mh.group(3).replace(",", "")),
                "building": int(mh.group(4).replace(",", "")),
                "exempt": int(mh.group(5).replace(",", "")),
                "assessment": int(mh.group(6).replace(",", "")),
                "tax": round(float(mh.group(7).replace(",", "")), 2),
                "acres": None,
                "exemptions": [],
            }
            continue
        if cur is None:
            continue
        ma = _ACRES_RE.search(line[24:])
        if ma:
            cur["acres"] = float(ma.group(1).replace(",", ""))
            lp = line[:24 + ma.start()].strip()
            if lp:
                cur["left_lines"].append(lp)
            after_ac = line[24 + ma.end():].strip()
            if after_ac and _EXEMPT_CODE_RE.match(after_ac):
                cur["exemptions"].append(after_ac)
            continue
        if len(line) > 52 and _EXEMPT_CODE_RE.match(line[52:].strip()):
            cur["exemptions"].append(line[52:].strip())
            lp = line[:52].strip()
            if lp:
                cur["left_lines"].append(lp)
            continue
        cur["left_lines"].append(s)
    flush()

    sums = {
        "land": sum(r["land_value"] for r in records),
        "building": sum(r["building_value"] for r in records),
        "exempt": sum(r["exempt_value"] for r in records),
        "net": sum(r["net_value"] for r in records),
        "tax": round(sum(r["tax_amount"] for r in records), 2),
    }
    print(f"Parsed {len(records)} Hudson 2026 accounts ({sum(1 for r in records if r['map'])} w/ map-lot)")
    print("Expected:", expected)
    print("Sums:    ", sums)
    reconciled = (sums == expected)
    print("Reconciled:", reconciled)
    if not reconciled:
        diffs = {k: round(sums[k] - expected[k], 2) for k in sums}
        print("DIFFS:", diffs)
        raise RuntimeError(f"Hudson commitment book failed reconciliation: {diffs}")
    return {"source_url": COMMITMENT_URL, "year": 2026, "n_accounts": len(records), "expected_totals": expected, "parsed_sums": sums, "records": records}


def join_and_load(roll: dict, dry_run: bool = False):
    os.makedirs(WORK_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(WORK_DIR, "tax_roll_2026.json"), "w") as f:
        json.dump(roll, f, indent=2)

    by_ck, by_lk, by_base = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in roll["records"]:
        if not r["map"]:
            continue
        by_ck[r["canonical_key"]].append(r)
        by_lk[r["loose_key"]].append(r)
        base_lot = re.sub(r"(?:-?ON\d*|-?9[89]|-?MH\d*)$", "", r["lot"], flags=re.I)
        if base_lot == r["lot"] and r["taxacres"] is None:
            base_lot = re.sub(r"-?\d+H$", "", r["lot"], flags=re.I)
        if base_lot and base_lot != r["lot"]:
            by_base[loose_key(r["map"], base_lot)].append(r)

    def sort_key(r):
        return (1 if r["is_sub"] else 0, 0 if r["land_value"] > 0 else 1, -r["total_value"], r["account"])

    for d in (by_ck, by_lk, by_base):
        for k in d:
            d[k].sort(key=sort_key)

    conn = psycopg2.connect(host="graybase", dbname="landstats", user="claude")
    cur = conn.cursor()
    cur.execute("""
        select coalesce(nullif(btrim(full_num),''), nullif(btrim(parcel_num),''), map || '-' || lot),
               map, lot, type, st_asgeojson(st_multi(st_collectionextract(st_makevalid(st_setsrid(geom,4326)),3)))
        from acquire.axisgis_parcel_hudsonme_3ce732ae
        where geom is not null and not st_isempty(geom)
        order by map, lot, full_num
    """)
    polys = cur.fetchall()
    print(f"Fetched {len(polys)} AxisGIS Hudson polygons")

    used_accts = set()
    rows = []
    match_counts = Counter()
    used_pids = {}
    for idx, (pid_raw, mp_raw, lt_raw, ptype, geom_gj) in enumerate(polys, 1):
        m_num = str(int(mp_raw)) if (mp_raw and str(mp_raw).strip().isdigit()) else (mp_raw or "").strip()
        l_norm = norm_lot(lt_raw or "")
        ck = canonical_key(m_num, l_norm) if m_num and l_norm else None
        lk = loose_key(m_num, l_norm) if m_num and l_norm else None
        # Also try splitting pid_raw directly if map/lot missing
        if not ck and pid_raw and "-" in pid_raw:
            cm, cl, _ = parse_map_lot(pid_raw)
            if cm and cl:
                m_num, l_norm = cm, cl
                ck, lk = canonical_key(m_num, l_norm), loose_key(m_num, l_norm)
        mk = "unmatched"
        recs = []
        if ck and ck in by_ck:
            recs = list(by_ck[ck]); mk = "exact"
        elif lk and lk in by_lk:
            recs = list(by_lk[lk]); mk = "loose"
        if recs:
            have = {r["account"] for r in recs}
            for br in by_base.get(lk, []):
                if br["account"] not in have:
                    recs.append(br); have.add(br["account"])
            used_accts.update(r["account"] for r in recs)
        match_counts[mk] += 1
        pid = ck or (pid_raw or f"HUD-{idx}")
        if pid in used_pids:
            used_pids[pid] += 1
            pid = f"{pid}-D{used_pids[pid]}"
        else:
            used_pids[pid] = 1
        primary = recs[0] if recs else None
        secondary = [
            {"account": r["account"], "map_lot_raw": r["map_lot_raw"], "owner": r["owner"],
             "taxacres": r["taxacres"], "land_value": r["land_value"], "building_value": r["building_value"],
             "exempt_value": r["exempt_value"], "total_value": r["total_value"], "tax_amount": r["tax_amount"]}
            for r in recs[1:]
        ] if len(recs) > 1 else None
        rows.append((
            idx, pid, m_num or None, l_norm or None, mk,
            primary["account"] if primary else None,
            primary["map_lot_raw"] if primary else None,
            primary["owner"] if primary else None,
            primary["mailing_addr"] if primary else None,
            primary["owner_street"] if primary else None,
            primary["owner_city"] if primary else None,
            primary["owner_state"] if primary else None,
            primary["owner_zip"] if primary else None,
            primary["situs_addr"] if primary else None,
            primary["taxacres"] if primary else None,
            primary["land_value"] if primary else None,
            primary["building_value"] if primary else None,
            primary["exempt_value"] if primary else None,
            primary["total_value"] if primary else None,
            primary["net_value"] if primary else None,
            primary["tax_amount"] if primary else None,
            primary["exemptions"] if (primary and primary["exemptions"]) else None,
            primary["deed_ref"] if primary else None,
            primary["book"] if primary else None,
            primary["page"] if primary else None,
            primary["sale_date"] if primary else None,
            json.dumps(secondary) if secondary else None,
            ptype, AXISGIS_URL, COMMITMENT_URL, geom_gj,
        ))

    mappable = [r for r in roll["records"] if r["map"]]
    unlinked = [r for r in mappable if r["account"] not in used_accts]
    linked_val = sum(r["total_value"] for r in mappable if r["account"] in used_accts)
    tot_val = sum(r["total_value"] for r in mappable)
    print(f"Join match_counts: {dict(match_counts)}")
    print(f"Roll accounts linked: {len(used_accts)}/{len(mappable)} ({100*len(used_accts)/max(1,len(mappable)):.2f}%)")
    print(f"Gross value linked: ${linked_val:,.0f} / ${tot_val:,.0f} ({100*linked_val/max(1,tot_val):.2f}%)")
    print(f"Top 15 unlinked mappable accounts ({len(unlinked)} total):")
    for r in sorted(unlinked, key=lambda x: -x["total_value"])[:15]:
        print(f"  acct={r['account']} raw={r['map_lot_raw']} ck={r['canonical_key']} ac={r['taxacres']} val=${r['total_value']:,} owner={r['owner']}")

    if dry_run:
        conn.close()
        return

    cur.execute(f"""
        create schema if not exists acquire;
        drop table if exists {DB_TABLE};
        create table {DB_TABLE} (
            id integer primary key,
            parcelid text not null,
            map text,
            lot text,
            tax_roll_match text not null,
            tax_account integer,
            map_lot_raw text,
            owner text,
            mailing_addr text,
            owner_street text,
            owner_city text,
            owner_state text,
            owner_zip text,
            situs_addr text,
            taxacres double precision,
            land_value integer,
            building_value integer,
            exempt_value integer,
            total_value integer,
            net_value integer,
            tax_amount numeric(12, 2),
            exemptions text[],
            deed_ref text,
            book text,
            page text,
            sale_date text,
            secondary_accounts jsonb,
            axisgis_type text,
            source_url text not null,
            tax_roll_url text,
            geom geometry(MultiPolygon, 4326) not null
        );
        create index hudson_me_geom_gist on {DB_TABLE} using gist (geom);
        create index hudson_me_parcelid_idx on {DB_TABLE} (parcelid);
        create index hudson_me_tax_account_idx on {DB_TABLE} (tax_account);
        create index hudson_me_owner_idx on {DB_TABLE} (owner);
    """)
    execute_values(
        cur,
        f"""
        insert into {DB_TABLE} (
            id, parcelid, map, lot, tax_roll_match, tax_account, map_lot_raw,
            owner, mailing_addr, owner_street, owner_city, owner_state, owner_zip,
            situs_addr, taxacres, land_value, building_value, exempt_value,
            total_value, net_value, tax_amount, exemptions, deed_ref, book, page, sale_date,
            secondary_accounts, axisgis_type, source_url, tax_roll_url, geom
        ) values %s
        """,
        rows,
        template="(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,st_multi(st_collectionextract(st_makevalid(st_setsrid(st_geomfromgeojson(%s),4326)),3)))",
        page_size=250,
    )
    cur.execute(f"analyze {DB_TABLE}")
    cur.execute(f"select count(*), count(tax_account), count(distinct tax_account), count(owner), count(total_value), count(*) filter (where not st_isvalid(geom)) from {DB_TABLE}")
    print("Loaded acquire.hudson_me:", cur.fetchone())
    conn.commit()
    conn.close()


if __name__ == "__main__":
    dry = "--dry-run" in sys.argv
    roll = parse_pdf()
    join_and_load(roll, dry_run=dry)
