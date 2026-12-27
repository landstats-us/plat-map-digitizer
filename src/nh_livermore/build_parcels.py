"""Digitize WMNF Tract 91 Exceptions 1 & 2 and Parcel 3 in Livermore, NH (Grafton 33009).

Source:
  - Grafton County Registry of Deeds Plan 17007 (recorded 2024-10-24)
    HEB Engineers project 2022-089, Sheet V1.01, dated 2024-09-11, LLS #1123
    Grid CRS: EPSG:6525 (NAD83(2011) / New Hampshire ftUS), combined factor 0.99990987
  - Warranty Deed BK 4345 PG 744-748 (dated 2018-02-15, recorded 2018-02-27)
  - Prior Warranty Deed BK 4339 PG 154-158 (dated 2018-01-10, recorded 2018-01-22)

Outputs three non-overlapping, valid EPSG:4326 MultiPolygon features:
  - T91-EXC1    : Tract 91 Exception 1 ("House Lot", Parcel 1)
  - T91-EXC2    : Tract 91 Exception 2 ("10 Acre Lot", Parcel 2 net of Parcel 3)
  - T91-EXC2-P3 : Parcel 3 (former Campbell Lot, 100 ft x 150 ft at Exc. 2 Corner 1)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from pyproj import Transformer
from shapely.geometry import MultiPolygon, Polygon, mapping
from shapely.ops import transform as shp_transform

SOURCE_CRS = "EPSG:6525"
COMBINED_FACTOR = 0.99990987
SQFT_PER_ACRE = 43560.0

PLAN_URL = "https://tapestry.fidlar.com/Tapestry2/LinkToTapestry.aspx?County=Grafton&State=NH&DocNum=17007"
DEED_URL = "https://tapestry.fidlar.com/Tapestry2/LinkToTapestry.aspx?County=Grafton&State=NH&DocNum=4345-0744"


def bearing_to_azimuth(quad: str, deg: int, minute: int, sec: float) -> float:
    angle = deg + minute / 60.0 + sec / 3600.0
    return {"NE": angle, "SE": 180.0 - angle, "SW": 180.0 + angle, "NW": 360.0 - angle}[quad]


def step_en(pt: tuple[float, float], quad: str, deg: int, minute: int, sec: float, dist: float) -> tuple[float, float]:
    az = math.radians(bearing_to_azimuth(quad, deg, minute, sec))
    return (pt[0] + dist * math.sin(az), pt[1] + dist * math.cos(az))


def bowditch_traverse(
    start_en: tuple[float, float],
    legs: list[tuple[str, int, int, float, float]],
) -> tuple[list[tuple[float, float]], float, float]:
    raw = [start_en]
    for q, d, m, s, dist in legs:
        raw.append(step_en(raw[-1], q, d, m, s, dist))
    perim = sum(leg[4] for leg in legs)
    de = raw[-1][0] - start_en[0]
    dn = raw[-1][1] - start_en[1]
    acc = 0.0
    adj = [start_en]
    for i, (_, _, _, _, dist) in enumerate(legs[:-1]):
        acc += dist
        frac = acc / perim
        adj.append((raw[i + 1][0] - frac * de, raw[i + 1][1] - frac * dn))
    return adj, math.hypot(de, dn), perim


def unit_vec(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    return (dx / length, dy / length)


def build_features() -> dict:
    # Tract 91 Exception 1 ("House Lot"), starting at published Corner 11 (E, N ftUS).
    exc1_c11 = (1061078.44, 574278.21)
    exc1_c4_pub = (1061394.16, 574691.17)
    exc1_legs = [
        ("NE", 10, 16, 58, 76.63),   # C11 -> C1
        ("NE", 63, 3, 41, 21.63),    # C1 -> C2
        ("NE", 39, 0, 31, 198.96),   # C2 -> C3
        ("NE", 42, 17, 35, 234.09),  # C3 -> C4
        ("SE", 53, 32, 20, 37.09),   # C4 -> C5
        ("SW", 13, 46, 22, 200.67),  # C5 -> C6
        ("SW", 43, 23, 22, 133.34),  # C6 -> C7
        ("SW", 12, 4, 22, 107.60),   # C7 -> C8
        ("SW", 33, 21, 22, 92.41),   # C8 -> C9
        ("SW", 69, 31, 22, 110.24),  # C9 -> C10
        ("NW", 13, 38, 53, 9.84),    # C10 -> WC10 (collinear)
        ("NW", 13, 38, 53, 115.56),  # WC10 -> C11
    ]
    e1_pts, e1_err, e1_perim = bowditch_traverse(exc1_c11, exc1_legs)
    e1_c4_check = math.hypot(e1_pts[4][0] - exc1_c4_pub[0], e1_pts[4][1] - exc1_c4_pub[1])
    # Drop collinear witness corner WC10 (index 11) for a clean 11-vertex boundary.
    poly_e1 = Polygon(e1_pts[:11] + [e1_pts[0]])

    # Tract 91 Exception 2 ("10 Acre Lot"), starting at published Corner 1 (E, N ftUS).
    exc2_c1 = (1060910.84, 574457.25)
    exc2_c3_pub = (1060823.67, 575391.34)
    exc2_legs = [
        ("NE", 40, 43, 54, 674.23),  # C1 -> C2
        ("NW", 51, 14, 34, 675.97),  # C2 -> C3
        ("SW", 39, 53, 52, 663.59),  # C3 -> C4
        ("SE", 50, 21, 1, 666.03),   # C4 -> C1
    ]
    e2_pts, e2_err, e2_perim = bowditch_traverse(exc2_c1, exc2_legs)
    e2_c3_check = math.hypot(e2_pts[2][0] - exc2_c3_pub[0], e2_pts[2][1] - exc2_c3_pub[1])
    c1, c2, c3, c4 = e2_pts
    poly_e2_gross = Polygon([c1, c2, c3, c4, c1])

    # Survey tie from Exc. 2 C1 to Exc. 1 C1 (plan labels N60°14'28"W 208.81' pointing toward Exc. 2 C1).
    e1_c1_tie = step_en(c1, "SE", 60, 14, 28, 208.81)
    tie_check = math.hypot(e1_pts[1][0] - e1_c1_tie[0], e1_pts[1][1] - e1_c1_tie[1])

    # Parcel 3 (former Campbell Lot, 100 ft x 150 ft at Exc. 2 Corner 1).
    # Both 2018 deeds call cardinal easterly 100 ft / northerly 150 ft without bearings;
    # Plan 17007 draws the dashed rectangle 150 ft along C1->C4 and 100 ft along C1->C2.
    u14 = unit_vec(c1, c4)
    u12 = unit_vec(c1, c2)
    p3_w = (c1[0] + 150.0 * u14[0], c1[1] + 150.0 * u14[1])
    p3_e = (c1[0] + 100.0 * u12[0], c1[1] + 100.0 * u12[1])
    p3_n = (p3_w[0] + 100.0 * u12[0], p3_w[1] + 100.0 * u12[1])
    poly_p3 = Polygon([c1, p3_e, p3_n, p3_w, c1])
    poly_e2_net = Polygon([p3_e, c2, c3, c4, p3_w, p3_n, p3_e])

    assert poly_e1.is_valid and poly_e2_net.is_valid and poly_p3.is_valid
    assert not poly_e1.intersects(poly_e2_gross)
    assert poly_e2_net.intersection(poly_p3).area == 0.0
    assert abs((poly_e2_net.area + poly_p3.area) - poly_e2_gross.area) < 1e-6

    tr = Transformer.from_crs(SOURCE_CRS, "EPSG:4326", always_xy=True)

    def to_mp4326(pg: Polygon) -> MultiPolygon:
        return MultiPolygon([shp_transform(tr.transform, pg)])

    common_extras = {
        "source": "nh_livermore_plan_17007",
        "source_crs": SOURCE_CRS,
        "combined_factor": COMBINED_FACTOR,
        "plan_doc_no": "17007",
        "plan_recorded_date": "2024-10-24",
        "plan_date": "2024-09-11",
        "surveyor": "HEB Engineers, Jacob Therriault LLS #1123 (Project 2022-089, Sheet V1.01)",
        "deed_doc_no": "4345-0744",
        "deed_date": "2018-02-15",
        "recorded_date": "2018-02-27",
        "prior_deed_ref": "BK 4339 PG 154 (rec. 2018-01-22)",
        "trustees": "GARY L. SHACKFORD, PAUL E. SHACKFORD, MARK E. SHACKFORD",
        "deed_note": "Grantor lists Mark R. Shackford; grantee trustee lists Mark E. Shackford.",
        "transfer_tax_note": "Exempt per N.H. R.S.A. 78-B:2 XXII (non-contractual trust transfer)",
        "condemnation_ref": "WMNF Tract 91, US Dist Ct NH No. 919 at Law (1935/1936), GCRD BK 656 PG 457",
    }

    records = [
        (
            "T91-EXC1",
            "EXC 1",
            1.70,
            poly_e1,
            "WMNF Tract 91 Exception 1 (House Lot); Plan 17007; GCRD BK 4345 PG 744 Parcel 1",
            {
                **common_extras,
                "deed_parcel": "Parcel One",
                "deed_acres": 1.70,
                "survey_acres_grid": round(poly_e1.area / SQFT_PER_ACRE, 4),
                "survey_acres_ground": round(poly_e1.area / (SQFT_PER_ACRE * COMBINED_FACTOR**2), 4),
                "perimeter_ft": round(e1_perim, 2),
                "misclosure_ft": round(e1_err, 4),
                "pub_c4_check_ft": round(e1_c4_check, 4),
                "tie_from_exc2_c1_check_ft": round(tie_check, 4),
                "control_corner": "C11 (N 574278.21, E 1061078.44) & C4 (N 574691.17, E 1061394.16)",
            },
        ),
        (
            "T91-EXC2",
            "EXC 2",
            9.76,
            poly_e2_net,
            "WMNF Tract 91 Exception 2 (10 Acre Lot, net of Parcel 3); Plan 17007; GCRD BK 4345 PG 744 Parcel 2",
            {
                **common_extras,
                "deed_parcel": "Parcel Two (net of Parcel Three)",
                "deed_acres": 9.76,
                "deed_acres_gross": 10.10,
                "survey_acres_grid": round(poly_e2_net.area / SQFT_PER_ACRE, 4),
                "survey_acres_ground": round(poly_e2_net.area / (SQFT_PER_ACRE * COMBINED_FACTOR**2), 4),
                "gross_survey_acres_grid": round(poly_e2_gross.area / SQFT_PER_ACRE, 4),
                "gross_survey_acres_ground": round(poly_e2_gross.area / (SQFT_PER_ACRE * COMBINED_FACTOR**2), 4),
                "gross_perimeter_ft": round(e2_perim, 2),
                "misclosure_ft": round(e2_err, 4),
                "pub_c3_check_ft": round(e2_c3_check, 4),
                "control_corner": "C1 (N 574457.25, E 1060910.84) & C3 (N 575391.34, E 1060823.67)",
            },
        ),
        (
            "T91-EXC2-P3",
            "EXC 2 PARCEL 3",
            0.34,
            poly_p3,
            "Parcel 3 (former Campbell Lot, 100 ft x 150 ft at Exc. 2 C1); Plan 17007; GCRD BK 4345 PG 744 Parcel 3",
            {
                **common_extras,
                "deed_parcel": "Parcel Three",
                "deed_acres": round(15000.0 / SQFT_PER_ACRE, 4),
                "survey_acres_grid": round(poly_p3.area / SQFT_PER_ACRE, 4),
                "survey_acres_ground": round(poly_p3.area / (SQFT_PER_ACRE * COMBINED_FACTOR**2), 4),
                "orientation_note": (
                    "Deed calls cardinal easterly 100 ft / northerly 150 ft without bearings; "
                    "Plan 17007 draws dashed rectangle 150 ft along Exc. 2 C1->C4 by 100 ft along C1->C2."
                ),
                "history_refs": "Shackford to Campbell 1964-06-23 BK 1096 PG 488; Campbell to Shackford 1995-08-17 BK 2156 PG 912",
            },
        ),
    ]

    features = []
    for parcelid, lot, deed_ac, pg_6525, legaldesc, extras in records:
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "parcelid": parcelid,
                    "lot": lot,
                    "ownername": "LIVERMORE LEGACY TRUST",
                    "owneraddr": "PO BOX 33",
                    "ownercity": "CONWAY",
                    "ownerstate": "NH",
                    "ownerzip": "03818",
                    "parceladdr": "SAWYER RIVER RD",
                    "parcelcity": "Livermore",
                    "parcelstate": "NH",
                    "taxacres": deed_ac,
                    "book": "4345",
                    "page": "744",
                    "saledate": "2018-02-27",
                    "legaldesc": legaldesc,
                    "sourceurl": PLAN_URL,
                    "deed_url": DEED_URL,
                    "extras": extras,
                },
                "geometry": mapping(to_mp4326(pg_6525)),
            }
        )

    return {
        "type": "FeatureCollection",
        "name": "nh_livermore_plan_17007",
        "features": features,
    }


def main() -> None:
    fc = build_features()
    out_path = Path(__file__).resolve().parents[2] / "output" / "nh_livermore" / "parcels.geojson"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(fc, indent=2) + "\n")
    print(f"Wrote {len(fc['features'])} features to {out_path}")
    for feat in fc["features"]:
        p = feat["properties"]
        e = p["extras"]
        print(f"  {p['parcelid']:12s} deed={p['taxacres']:.2f} ac  grid={e['survey_acres_grid']:.4f} ac  ground={e['survey_acres_ground']:.4f} ac")


if __name__ == "__main__":
    main()
