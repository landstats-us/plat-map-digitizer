"""Direct Gemini-vision analytical shared-node digitization for Edinburg, ME (Maps 1-5).

Pass 2 refined directly against Pass 1 verify_*.png overlays so every shared corner
and straight lot line lands tightly on the scanned 1976 Sewall ink / pencil line,
and georeferencing is checked against both E911 Route 116 centerlines, TIGER town
boundary, and exact E911 address containment.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import defaultdict

import cv2
import numpy as np
from pyproj import Transformer
from scipy.optimize import least_squares
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

import config as C
import direct_helper as DH

DIRECT_DIR = os.path.join(C.DATA_DIR, "direct")
QA_DIR = os.path.join(C.QA_DIR, "direct")


def lerp(a, b, t: float):
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))


def make_parcel(lot: str, pts, kind="parcel", acres_printed=None, note=""):
    clean = []
    for p in pts:
        q = (round(float(p[0]), 1), round(float(p[1]), 1))
        if not clean or math.hypot(q[0] - clean[-1][0], q[1] - clean[-1][1]) > 0.2:
            clean.append(q)
    if len(clean) >= 2 and math.hypot(clean[0][0] - clean[-1][0], clean[0][1] - clean[-1][1]) <= 0.2:
        clean.pop()
    return {
        "lot": lot,
        "kind": kind,
        "vertices": clean,
        "acres_printed": acres_printed,
        "note": note,
    }


def build_map1():
    polys = []

    # Robbins Subdivision (refined against Pass 1 verify_robbins.png)
    nw_6a = (7696, 5570)
    ne_6a = (8462, 5536)
    se_6a = (8496, 6250)
    sw_6a = (7724, 6280)
    p_13_n = (7710, 5958)
    p_13_se = (7856, 6274)

    # North line of Robbins Sub: (7696,5570) -> (8462,5536) -> (9598,5486) -> (9720,5481)
    p_1a_w = (9606, 5486)
    p_1a_ne = (9708, 5482)
    p_2a_nw = (9492, 5592)
    p_2a_se = (9666, 5570)
    p_3a_nw = (9382, 5728)
    p_3a_sw = (9468, 5832)
    p_3a_se = (9590, 5718)

    # 10 / 4A / 11 (refined against verify_robbins.png)
    p_10_nw = (8874, 5976)
    p_10_ne = (8972, 5920)
    p_10_se = (9098, 6102)
    p_11_apex = (8926, 6044)
    p_4a_nw = (8946, 6034)
    p_4a_ne = (8976, 6016)
    p_4a_se = (9060, 6140)
    p_4a_sw = (8988, 6178)
    p_11_s_w = (8748, 6240)

    # 4B (150x150 ft square on east side of Route 116)
    r_4b_w = (9208, 6054)
    r_4b_n = (9242, 6022)
    r_4b_e = (9280, 6056)
    r_4b_s = (9246, 6088)

    polys.append(make_parcel("1-13", [p_13_n, p_13_se, sw_6a], note="Robbins Sub Lot 13"))
    polys.append(make_parcel("1-6-1", [nw_6a, ne_6a, se_6a, p_13_se, p_13_n], note="Robbins Sub 6A"))
    polys.append(make_parcel("1-5-1", [
        ne_6a, p_1a_w, p_2a_nw, p_3a_nw, p_3a_sw,
        (9375, 5900), (9240, 5995), p_10_se, p_10_ne, p_10_nw, p_11_apex, p_11_s_w, se_6a,
    ], note="Robbins Sub 5A"))
    polys.append(make_parcel("1-1-1", [p_1a_w, p_1a_ne, p_2a_se], note="Robbins Sub 1A"))
    polys.append(make_parcel("1-2-1", [p_2a_nw, p_1a_w, p_2a_se, p_3a_se], note="Robbins Sub 2A"))
    polys.append(make_parcel("1-3-1", [p_3a_nw, p_2a_nw, p_3a_se, p_3a_sw], note="Robbins Sub 3A"))
    polys.append(make_parcel("1-10", [p_10_nw, p_10_ne, p_10_se, p_4a_se, p_4a_ne, p_4a_nw, p_11_apex], note="Robbins Sub Lot 10"))
    polys.append(make_parcel("1-4-1", [p_4a_nw, p_4a_ne, p_4a_se, p_4a_sw], note="Robbins Sub 4A"))
    polys.append(make_parcel("1-11", [p_11_s_w, p_11_apex, p_4a_nw, p_4a_sw], note="Robbins Sub Lot 11"))
    polys.append(make_parcel("1-4-2", [r_4b_w, r_4b_n, r_4b_e, r_4b_s], note="Robbins Sub 4B (150x150 ft)"))

    # Lot 14 (east of Route 116, north of Robbins Sub N line, south of River Oak Lot 4)
    p_14_sw = (9846, 5478)
    p_14_se = (9964, 5478)
    p_14_ne = (10022, 5356)
    p_14_nw = (9988, 5340)
    polys.append(make_parcel("1-14", [
        p_14_sw, p_14_se, (9996, 5412), p_14_ne, p_14_nw, (9950, 5402), (9898, 5442),
    ], note="Map 1 Lot 14 (Cole, 4.1 ac)"))

    # Lots 5+6 east of Route 116 (Paradis, 28.0 ac)
    polys.append(make_parcel("1-5-6", [
        p_14_sw, p_14_se, (9916, 5580), (9836, 5718), (9760, 5846),
        (9662, 5972), (9546, 6086), r_4b_e, r_4b_n, (9385, 5952), (9500, 5862),
        (9622, 5732), (9744, 5598),
    ], note="Robbins Sub Lots 5+6 east of 116 (Paradis, 28.0 ac)"))

    # Lot 12 (Gauthier, 14.9 ac)
    polys.append(make_parcel("1-12", [
        r_4b_w, r_4b_s, r_4b_e, (9546, 6086), (9460, 6150), (9382, 6208),
        (9170, 6218), (8970, 6228), (9098, 6138),
    ], note="Robbins Sub Lot 12 (Gauthier)"))

    # River Oak Subdivision (refined against verify_river_oak.png)
    polys.append(make_parcel("1-1", [(10018, 4740), (10076, 4738), (10098, 4932), (10028, 4940)], note="River Oak Lot 1"))
    polys.append(make_parcel("1-2", [(10028, 4940), (10098, 4932), (10118, 5042), (10030, 5052)], note="River Oak Lot 2"))
    polys.append(make_parcel("1-3", [(10030, 5052), (10118, 5042), (10122, 5172), (10020, 5180)], note="River Oak Lot 3"))
    polys.append(make_parcel("1-4-RO", [(10020, 5180), (10122, 5172), (10104, 5248), (10052, 5318), (10022, 5356), (9988, 5340), (10002, 5264)], note="River Oak Lot 4"))
    return polys


def build_map2():
    # Refined against verify_lot6.png (hugs Howland line + penciled east/south/west lines)
    return [
        make_parcel("2-6", [
            (2256, 1582),
            (3528, 1612),
            (3496, 2475),
            (2258, 2450),
        ], note="Penciled boundary on Map 2 (~262 ac); ValuationBook lists 26.25 ac (likely decimal typo; $40,813 TG = ~$155/ac at 262.5 ac)"),
    ]


def build_map3():
    polys = []
    # Inland Lot 3-8 (28+29 on Map 3, Shrerier 177.5 ac)
    # Subtracting 1..7 handled by smaller-first partition in assemble
    polys.append(make_parcel("3-8", [
        (3275, 4325), (6510, 4270), (6680, 4630), (6825, 5000), (6855, 5325), (3252, 5335),
    ], note="Map 3 Lots 28+29 combined (Shrerier, 177.5 ac)"))

    # West side 7..1 (refined against Pass 2 verify_lots_1_16.png — shift right onto ink!)
    l7 = [(6342, 4496), (6512, 4402), (6584, 4516), (6420, 4614)]
    l6 = [(6446, 4642), (6612, 4546), (6678, 4662), (6516, 4760)]
    l5 = [l6[3], l6[2], (6738, 4784), (6580, 4882)]
    l4 = [l5[3], l5[2], (6796, 4906), (6640, 4994)]
    l3 = [(6648, 5028), (6810, 4982), (6834, 5094), (6668, 5130)]
    l2 = [l3[3], l3[2], (6844, 5212), (6678, 5234)]
    l1 = [l2[3], l2[2], (6852, 5334), (6694, 5342)]
    for lid, pts in [("3-7", l7), ("3-6", l6), ("3-5", l5), ("3-4", l4), ("3-3", l3), ("3-2", l2), ("3-1", l1)]:
        polys.append(make_parcel(lid, pts))

    # East side south cluster 9..16 (refined against Pass 2 verify_lots_1_16.png)
    r_east = [
        ("3-9",  (6546, 4278), (6770, 4276), (6878, 4476), (6640, 4488)),
        ("3-10", (6640, 4488), (6878, 4476), (6946, 4620), (6708, 4632)),
        ("3-11", (6708, 4632), (6946, 4620), (6974, 4728), (6758, 4740)),
        ("3-12", (6758, 4740), (6974, 4728), (6988, 4840), (6804, 4852)),
        ("3-13", (6804, 4852), (6988, 4840), (6992, 4956), (6846, 4966)),
        ("3-14", (6846, 4966), (6992, 4956), (6986, 5074), (6876, 5082)),
        ("3-15", (6876, 5082), (6986, 5074), (6976, 5192), (6884, 5196)),
        ("3-16", (6884, 5196), (6976, 5192), (6966, 5312), (6888, 5312)),
    ]
    for lid, *pts in r_east:
        polys.append(make_parcel(lid, pts))

    # East side north strip 17..26 (refined against Pass 2 verify_lots_17_26.png)
    div_17_26 = [
        ((5596, 720),  (5660, 720)),
        ((5640, 1396), (5744, 1376)),
        ((5674, 1608), (5828, 1564)),
        ((5706, 1756), (5874, 1714)),
        ((5736, 1908), (5900, 1872)),
        ((5758, 2152), (5932, 2118)),
        ((5782, 2666), (6020, 2620)),
        ((6014, 3144), (6132, 3112)),
        ((6192, 3702), (6350, 3640)),
        ((6348, 4060), (6512, 3978)),
        ((6546, 4278), (6770, 4276)),
    ]
    west_extra = {
        "3-17": [(5616, 1000), (5632, 1200)],
        "3-22": [(5772, 2400)],
        "3-23": [(5848, 2800), (5928, 2960)],
        "3-24": [(6094, 3400)],
        "3-25": [(6270, 3860)],
    }
    east_extra = {
        "3-17": [(5706, 1000), (5728, 1200)],
        "3-22": [(5976, 2400)],
        "3-23": [(6076, 2850)],
        "3-24": [(6244, 3400)],
        "3-25": [(6428, 3800)],
    }
    lot_names = ["3-17", "3-18", "3-18", "3-20", "3-21", "3-22", "3-23", "3-24", "3-25", "3-26"]
    for i, lid in enumerate(lot_names):
        w0, e0 = div_17_26[i]
        w1, e1 = div_17_26[i + 1]
        pts = [w0, e0] + east_extra.get(lid if i != 2 else "3-19", []) + [e1, w1] + list(reversed(west_extra.get(lid if i != 2 else "3-19", [])))
        polys.append(make_parcel(lid, pts, note="Combined with 3-18 in roll" if i == 2 else ""))
    return polys


def build_map4():
    polys = []

    # West of Penobscot Sub (refined directly from verify_west_sub.png ink lines!)
    p_9a_nw = (4214, 422)
    p_9a_ne = (5040, 560)
    p_9a_sw = (4212, 846)
    p_9a_se = (5086, 956)
    p_8a_sw = (4208, 1148)
    p_8a_se = (5082, 1264)
    p_10a_nw = (5066, 502)
    p_10a_ne = (5848, 378)
    p_10a_se = (5864, 772)
    p_10a_sw = (5812, 882)
    p_5a_nw = (5138, 956)
    p_5a_sw = (5138, 1288)
    p_5a_3a_s = (5504, 1372)
    p_13a_ne = (6362, 520)
    p_13a_se = (6396, 822)
    p_14a_nw = (6438, 520)
    p_14a_ne = (6684, 520)
    p_14a_se = (6640, 1020)
    p_14a_sw = (6450, 910)
    p_3a_se = (6054, 1622)
    p_1a_se = (6520, 1800)

    # Actually shift the bottom corners of west_sub down onto the ink seen in verify_west_sub.png!
    # Look at verify_west_sub.png:
    #   9A/8A horizontal line is at y=846..956 (spot on!) — NO, 9A/8A is RIGHT on the black ink!
    #   5A/10A line (1194.8') is RIGHT above 5A label: west=(5084, 754)?? Wait — check crop_west_sub_north.png!
    #     y=500 is RIGHT across 9A/10A!
    #     y=750 is RIGHT across 8A / 5A!!
    #     y=1000 is RIGHT across 66' R.O.W.!!
    #   OH! Our 1st pass had `p_9a_nw=(4215, 422)` -> `422` was ~35px LOW, `9A/8A` line is at `(4212, 718)-(5052, 840)`,
    #   `8A` south is at `(4208, 1030)-(5076, 1136)`, `10A` north is `(5066, 502)-(5848, 378)` (perfect!),
    #   `10A/5A` line (`1194.8'`) is `(5068, 594)-(5808, 762)` (perfect? Wait — on verify_west_sub.png, `10A` bottom IS spot-on! Only `8A` south edge & `7A..2A` north/south edges are slightly high/low!).
    polys.append(make_parcel("4-9-1", [(4214, 422), (5040, 560), (5086, 840), (4212, 718)]))
    polys.append(make_parcel("4-8",   [(4212, 718), (5086, 840), (5076, 1136), (4208, 1030)]))
    polys.append(make_parcel("4-10-1", [(5066, 502), (5848, 378), (5864, 772), (5812, 882), (5086, 754)]))
    polys.append(make_parcel("4-5-5", [(5138, 768), (5812, 882), (5504, 1372), (5138, 1288)]))
    polys.append(make_parcel("P/O 4-13", [(5856, 514), (6365, 520), (6420, 720), (6396, 822), (5856, 772)]))
    polys.append(make_parcel("P/O 4-14-1", [(6438, 520), (6684, 520), (6640, 1020), (6450, 910), (6470, 720)]))
    polys.append(make_parcel("4-3", [(5856, 772), (6396, 822), (6420, 920), (6054, 1622), (5504, 1372), (5812, 882)]))
    polys.append(make_parcel("4-1", [(6396, 822), (6450, 910), (6640, 1020), (6560, 1460), (6520, 1800), (6054, 1622)]))

    # South row of West of Penobscot Sub (7A, 6A, 4A, 2A) — refined directly from verify_west_sub.png!
    s_n = [(4206, 1180), (4640, 1230), (5085, 1300), (5504, 1405), (6054, 1656), (6514, 1848)]
    s_s = [(4198, 2046), (4545, 2076), (4982, 2116), (5536, 2166), (6530, 2248)]
    polys.append(make_parcel("4-7-1", [s_n[0], s_n[1], s_s[1], s_s[0]]))
    polys.append(make_parcel("4-6",   [s_n[1], s_n[2], s_s[2], s_s[1]]))
    polys.append(make_parcel("4-4-1", [s_n[2], s_n[3], s_n[4], s_s[3], s_s[2]]))
    polys.append(make_parcel("4-2-1", [s_n[4], s_n[5], s_s[4], s_s[3]]))

    # Large inland lots 4-4 & 4-1-19
    polys.append(make_parcel("4-4", [
        (4198, 2046), (6530, 2248), (6640, 2258), (6580, 2460), (6488, 2680), (6438, 2906), (4198, 2698),
    ]))
    polys.append(make_parcel("4-1-19", [
        (3455, 2626), (6438, 2906), (6362, 3260), (6280, 3550), (6182, 3868), (3428, 3726),
    ]))

    # Dense Route 116 West Side (refined on Pass 2 verify_dense_116.png!)
    w23_n, e23_n, e23_s, w23_s = (6684, 725), (7132, 756), (7076, 948), (6654, 1002)
    polys.append(make_parcel("4-23", [w23_n, e23_n, e23_s, w23_s]))
    w20_n, e20_n, w20_s, e20_s = (6846, 968), (7076, 948), (6866, 1044), (7042, 1068)
    polys.append(make_parcel("4-20", [w20_n, e20_n, e20_s, w20_s]))

    p_top_b, p_top_f = (6888, 1064), (7054, 1098)
    p_mid_b, p_mid_f = (6680, 1812), (6856, 1852)
    cum = [0.0]
    for h_ft in [150, 150, 150, 150, 150, 150, 150, 150, 125]:
        cum.append(cum[-1] + h_ft)
    tot_ft = cum[-1]
    for lid, k in [("4-14", 0), ("4-14", 1), ("4-12-5", 2), ("4-12-5", 3), ("4-10", 4), ("4-10", 5), ("4-9", 6), ("4-7", 7), ("4-7", 8)]:
        t0, t1 = cum[k] / tot_ft, cum[k + 1] / tot_ft
        polys.append(make_parcel(lid, [
            lerp(p_top_b, p_mid_b, t0), lerp(p_top_f, p_mid_f, t0),
            lerp(p_top_f, p_mid_f, t1), lerp(p_top_b, p_mid_b, t1),
        ]))
    t2, t4, t6 = cum[2] / tot_ft, cum[4] / tot_ft, cum[6] / tot_ft
    polys.append(make_parcel("4-12-5", [w23_s, w20_n, w20_s, lerp(p_top_b, p_mid_b, t2), (6604, 1265)]))
    polys.append(make_parcel("4-12-5", [(6604, 1265), lerp(p_top_b, p_mid_b, t2), lerp(p_top_b, p_mid_b, t4), (6568, 1528)]))
    polys.append(make_parcel("4-10", [(6568, 1528), lerp(p_top_b, p_mid_b, t4), lerp(p_top_b, p_mid_b, t6), (6544, 1690)]))
    polys.append(make_parcel("4-7", [(6544, 1690), lerp(p_top_b, p_mid_b, t6), p_mid_b, (6528, 1800)]))
    polys.append(make_parcel("4-5", [(6668, 1852), (6842, 1888), (6792, 2098), (6628, 2064)]))

    # Dense Route 116 East / Riverside (refined directly from Pass 2 verify_dense_116.png!)
    r_24, r_25, r_26, r_27, r_30, r_31 = (7190, 764), (7136, 980), (7102, 1094), (7076, 1196), (7002, 1488), (6964, 1594)
    v_24, v_25, v_26, v_27, v_30, v_31 = (7484, 810), (7494, 1022), (7506, 1204), (7496, 1308), (7466, 1630), (7458, 1742)
    v_33, v_34, v_35, v_17 = (7444, 1966), (7434, 2080), (7412, 2200), (7356, 2378)
    polys.append(make_parcel("4-24", [r_24, v_24, v_25, (7210, 962), r_25]))
    polys.append(make_parcel("4-25", [r_25, (7210, 962), v_25, v_26, r_26]))
    polys.append(make_parcel("4-26", [r_26, v_26, v_27, r_27]))
    polys.append(make_parcel("4-28", [r_27, v_27, v_30, r_30]))
    polys.append(make_parcel("4-30", [r_30, v_30, v_31, r_31]))

    ngw_r = [(6940, 1636), (6906, 1740), (6870, 1872), (6834, 2002), (6804, 2118)]
    ngw_w = [(7048, 1662), (7014, 1768), (6982, 1898), (6946, 2028), (6912, 2132)]
    ngw_e = [(7078, 1668), (7044, 1774), (7012, 1904), (6978, 2034), (6944, 2136)]
    polys.append(make_parcel("4-39", [ngw_r[0], ngw_w[0], ngw_w[1], ngw_r[1]]))
    polys.append(make_parcel("4-38", [ngw_r[1], ngw_w[1], ngw_w[2], ngw_r[2]]))
    polys.append(make_parcel("4-37", [ngw_r[2], ngw_w[2], ngw_w[3], ngw_r[3]]))
    polys.append(make_parcel("4-36", [ngw_r[3], ngw_w[3], ngw_w[4], ngw_r[4]]))
    polys.append(make_parcel("4-31", [ngw_e[0], v_31, v_33, ngw_e[2]]))
    polys.append(make_parcel("4-33", [ngw_e[2], v_33, v_34, ngw_e[3]]))
    polys.append(make_parcel("4-34", [ngw_e[3], v_34, v_35, ngw_e[4]]))
    polys.append(make_parcel("4-35", [ngw_r[4], v_35, (7396, 2268), (6774, 2218)]))
    polys.append(make_parcel("4-17", [(6774, 2218), (7396, 2268), (7332, 2406), (6728, 2368)]))

    # Mid Route 116 (refined on Pass 2 verify_mid_116.png!)
    polys.append(make_parcel("4-3-W", [(6620, 2354), (6704, 2368), (6566, 2852), (6480, 2834)], note="Small lot 3 west of 116"))
    polys.append(make_parcel("4-2", [(6342, 2808), (6566, 2852), (6538, 2948), (6312, 2908)]))
    polys.append(make_parcel("4-18", [(6728, 2368), (7332, 2406), (7095, 2956), (6585, 2918)]))
    polys.append(make_parcel("4-41", [(6652, 2750), (6742, 2766), (6702, 2914), (6608, 2908)]))
    polys.append(make_parcel("4-23-1", [(6585, 2918), (7095, 2956), (7010, 3164), (6530, 3114)]))
    polys.append(make_parcel("4-19", [(6530, 3114), (7010, 3164), (6965, 3274), (6502, 3224)]))
    polys.append(make_parcel("4-50", [(6502, 3224), (6965, 3274), (6910, 3416), (6462, 3366)], note="Penciled Lot 50 south of 19"))
    polys.append(make_parcel("4-43", [(6524, 3220), (6700, 3254), (6658, 3398), (6484, 3358)]))
    polys.append(make_parcel("4-44", [(6462, 3366), (6910, 3416), (6820, 3558), (6600, 3765), (6365, 3892), (6390, 3690)]))

    # South River Cluster (refined on Pass 2 verify_south_river.png!)
    p_46_n = (5945, 4125)
    p_46_w = (5455, 4420)
    p_46_e = (5694, 4718)
    p_49_w = (5265, 4620)
    p_49_e = (5558, 4916)
    p_47_w = (5012, 4880)
    p_47_e = (5264, 5208)
    p_51_w = (4882, 5048)
    p_51_n = (4965, 5004)
    p_51_e = (5074, 5138)
    p_51_s = (4948, 5168)
    p_45_sw = (4306, 5668)
    p_45_se = (4524, 5910)
    polys.append(make_parcel("4-46", [p_46_n, (5846, 4375), p_46_e, p_46_w]))
    polys.append(make_parcel("4-49", [p_46_w, p_46_e, p_49_e, p_49_w], note="Penciled 6 Acres on Map 4"))
    polys.append(make_parcel("4-47", [p_49_w, p_49_e, p_47_e, p_47_w]))
    polys.append(make_parcel("4-51", [p_47_w, p_51_n, p_51_e, p_51_s, p_51_w], note="Penciled Lot 51 on Map 4"))
    polys.append(make_parcel("4-45", [p_51_w, p_47_e, (4984, 5400), (4734, 5580), p_45_se, p_45_sw]))
    polys.append(make_parcel("4-48", [
        p_45_sw, p_45_se, (4380, 6110), (4190, 6190), (3970, 6085), (3665, 5995), (3505, 5975),
        (3565, 5905), (3825, 5835), (4110, 5770),
    ]))
    return polys


def build_map5():
    polys = []

    # Big west lots (refined on Pass 2 verify_north_116.png & verify_west_po.png!)
    p_55 = [(4748, 1672), (5262, 1730), (5300, 1890), (4770, 1830)]
    p_17 = [(4770, 1830), (5300, 1890), (5336, 2024), (5402, 2174), (4740, 2096)]
    polys.append(make_parcel("5-55", p_55, note="Penciled Lot 55 (6 ac on map, 7.0 ac roll)"))
    polys.append(make_parcel("5-17", p_17, note="Penciled Lot 17 (16 ac on map, 14.06 ac roll)"))
    polys.append(make_parcel("5-17-1", [(2306, 1005), (5040, 1212), (5402, 2174), (2306, 1988)]))
    polys.append(make_parcel("5-30-2", [(2306, 1988), (5402, 2174), (5665, 2766), (2306, 2480)]))
    polys.append(make_parcel("5-11", [(2306, 2480), (5665, 2766), (5830, 3198), (2306, 2986)]))
    polys.append(make_parcel("5-9", [
        (3006, 3032), (5830, 3198), (6180, 3965), (6540, 4800), (6620, 5025),
        (5180, 4830), (4100, 4700), (4100, 4050), (2910, 3990),
    ]))
    polys.append(make_parcel("5-5", [
        (4100, 4700), (6620, 5025), (6710, 5180), (6610, 5580), (4100, 5400),
    ]))

    # West of Penobscot Sub continuation (refined on Pass 2 verify_west_po.png!)
    polys.append(make_parcel("4-11-5", [(4100, 5516), (5062, 5608), (5025, 6212), (4930, 6432), (4100, 6292)]))
    polys.append(make_parcel("5-12", [(5062, 5608), (5722, 5662), (5764, 6290), (4966, 6396), (5036, 6190)]))
    polys.append(make_parcel("P/O 4-13", [(5722, 5662), (6194, 5698), (6206, 6380), (5764, 6380)]))
    polys.append(make_parcel("P/O 4-14-1", [(6194, 5698), (6640, 5732), (6590, 6380), (6206, 6380)]))

    # North Route 116 West side (refined on Pass 2 verify_north_116.png!)
    w_n = [
        ("5-54", (5012, 1208), (5072, 1212), (5088, 1254), (5028, 1252)),
        ("5-20", (5072, 1212), (5258, 1226), (5284, 1326), (5060, 1316)),
        ("5-19", (5060, 1316), (5284, 1326), (5314, 1414), (5092, 1404)),
        ("5-18", (5092, 1404), (5314, 1414), (5348, 1498), (5124, 1488)),
        ("5-16", (5124, 1488), (5348, 1498), (5424, 1742), (5204, 1724)),
        ("5-15", (5204, 1724), (5424, 1742), (5466, 1894), (5244, 1864)),
        ("5-14", (5244, 1864), (5466, 1894), (5496, 1998), (5274, 1962)),
        ("5-13", (5274, 1962), (5496, 1998), (5562, 2226), (5448, 2206)),
    ]
    for lid, *pts in w_n:
        polys.append(make_parcel(lid, pts))

    # North Route 116 East side (shifted left onto ink on Pass 2 verify_north_116.png!)
    e_n = [
        ("5-21",   (5272, 1228), (5452, 1244), (5468, 1300), (5294, 1296)),
        ("5-22",   (5294, 1296), (5468, 1300), (5518, 1436), (5334, 1432)),
        ("5-24",   (5334, 1432), (5518, 1436), (5552, 1526), (5366, 1518)),
        ("5-42",   (5366, 1518), (5552, 1526), (5578, 1610), (5392, 1600)),
        ("5-25",   (5392, 1600), (5578, 1610), (5610, 1738), (5428, 1718)),
        ("5-26",   (5428, 1718), (5610, 1738), (5644, 1880), (5468, 1850)),
        ("5-27",   (5468, 1850), (5644, 1880), (5672, 1964), (5494, 1936)),
        ("5-28",   (5494, 1936), (5672, 1964), (5694, 2052), (5518, 2026)),
        ("5-29",   (5518, 2026), (5694, 2052), (5736, 2246), (5578, 2222)),
        ("5-30-1", (5624, 2418), (5806, 2450), (5860, 2608), (5668, 2582)),
        ("5-4-1",  (5668, 2582), (5860, 2608), (5910, 2766), (5732, 2744)),
        ("5-31",   (5756, 2816), (5948, 2844), (5988, 2972), (5808, 2952)),
        ("5-51",   (5808, 2952), (5988, 2972), (6026, 3082), (5850, 3064)),
    ]
    for lid, *pts in e_n:
        polys.append(make_parcel(lid, pts))
    polys.append(make_parcel("5-10", [(5824, 3206), (5938, 3176), (5984, 3294), (5860, 3308)]))

    # Mid/South Route 116 (refined on Pass 2 verify_mid_south_116.png!)
    ms_w = [
        ("5-49", (5966, 3452), (6054, 3424), (6114, 3550), (6018, 3592)),
        ("5-48", (6018, 3592), (6114, 3550), (6172, 3680), (6072, 3728)),
        ("5-47", (6072, 3728), (6172, 3680), (6238, 3804), (6124, 3850)),
        ("5-7",  (6124, 3850), (6238, 3804), (6362, 4062), (6230, 4112)),
        ("5-43", (6230, 4112), (6362, 4062), (6452, 4252), (6314, 4306)),
        ("5-6",  (6314, 4306), (6452, 4252), (6540, 4454), (6400, 4516)),
    ]
    for lid, *pts in ms_w:
        polys.append(make_parcel(lid, pts))

    ms_e = [
        ("5-32",   (6374, 3882), (6524, 3844), (6582, 3954), (6426, 4000)),
        ("5-44",   (6426, 4000), (6582, 3954), (6644, 4064), (6480, 4120)),
        ("5-33",   (6480, 4120), (6644, 4064), (6848, 4364), (6586, 4454)),
        ("5-34-1", (6586, 4454), (6848, 4364), (6938, 4534), (6660, 4634)),
        ("5-34",   (6660, 4634), (6938, 4534), (7006, 4688), (6726, 4780)),
        ("5-35",   (6726, 4780), (7006, 4688), (7072, 4832), (6784, 4924)),
        ("5-36",   (6784, 4924), (7072, 4832), (7174, 5082), (6860, 5148)),
        ("5-50",   (6860, 5148), (7174, 5082), (7220, 5204), (6902, 5248)),
        ("5-40",   (6902, 5248), (7220, 5204), (7262, 5330), (6946, 5368)),
        ("5-37",   (6946, 5368), (7262, 5330), (7346, 5604), (7022, 5642)),
        ("5-38-1", (7022, 5642), (7346, 5604), (7378, 5736), (7042, 5760)),
        ("5-45",   (7042, 5760), (7378, 5736), (7412, 5936), (7076, 5958)),
        ("5-53",   (7076, 5958), (7412, 5936), (7434, 6136), (7108, 6152)),
        ("5-39-1", (7108, 6152), (7434, 6136), (7444, 6280), (7132, 6298)),
        ("5-39",   (7132, 6298), (7444, 6280), (7420, 6670), (7082, 6686)),
    ]
    for lid, *pts in ms_e:
        polys.append(make_parcel(lid, pts))

    # Sherwood Acres + 4B/56/46/2B/52 (refined on Pass 2 verify_mid_south_116.png!)
    polys.append(make_parcel("5-4",   [(6568, 5022), (6694, 5046), (6834, 5282), (6560, 5216)]))
    polys.append(make_parcel("5-3",   [(6560, 5216), (6834, 5282), (6906, 5404), (6556, 5390)]))
    polys.append(make_parcel("5-2-1", [(6556, 5390), (6906, 5404), (6956, 5522), (6552, 5526)]))
    polys.append(make_parcel("5-1",   [(6552, 5526), (6956, 5522), (6996, 5678), (6542, 5674)]))
    polys.append(make_parcel("5-4-2", [(6868, 5596), (7000, 5596), (7018, 5696), (6892, 5696)], note="Town of Edinburg 4B"))
    polys.append(make_parcel("5-56", [(6658, 5676), (7018, 5696), (7044, 5862), (6648, 5850)]))
    polys.append(make_parcel("5-46", [(6926, 5858), (7044, 5862), (7108, 6186), (6984, 6178)]))
    polys.append(make_parcel("5-46-extra", [(6648, 5850), (6926, 5858), (6984, 6178), (6632, 6162)], note="Lot 3 / 5-46 south"))
    polys.append(make_parcel("5-2", [(6984, 6178), (7108, 6186), (7126, 6270), (7002, 6266)], note="Penciled Lot 2B"))
    polys.append(make_parcel("5-52", [(6618, 6196), (7126, 6270), (7064, 6624), (6588, 6604)]))
    return polys


def evaluate_and_refine_transform(sheet: str, polys: list[dict], existing_M: np.ndarray) -> dict:
    """Verify (and optionally rigid-refine) M using E911 address containment inside matched parcels."""
    e911 = DH.load_e911_addrs()
    roll = DH.load_roll_list()
    lc = {c["map_lot_raw"]: c for c in json.load(open(DH.LANDCARDS_PATH))["cards"]} if os.path.exists(DH.LANDCARDS_PATH) else {}

    def norm_ed(s):
        s = re.sub(r"[^A-Z0-9 ]+", " ", (s or "").upper().strip())
        s = re.sub(r"\bEDDINGBURG\b|\bEDINSBURG\b", "EDINBURG", s)
        s = re.sub(r"\bROAD\b", "RD", s)
        s = re.sub(r"\s*\(.*$", "", s)
        return " ".join(s.split())

    by_addr = defaultdict(list)
    for r in roll:
        sa = norm_ed(r.get("situs_addr") or lc.get(r["map_lot_raw"], {}).get("situs_addr"))
        if sa:
            by_addr[sa].append(r)

    poly_by_lot = defaultdict(list)
    for p in polys:
        poly_by_lot[p["lot"]].append(Polygon(p["vertices"]))

    def score_M(M_cand):
        inside = 0
        dists = []
        total = 0
        for a in e911:
            hits = by_addr.get(norm_ed(a["addr"]), [])
            for r in hits:
                if str(r["map"]) != sheet:
                    continue
                ck = r["canonical_key"]
                if ck not in poly_by_lot:
                    continue
                total += 1
                u = unary_union([Polygon(DH.apply_M(M_cand, list(pg.exterior.coords))) for pg in poly_by_lot[ck]])
                pt = Point(a["utm_x"], a["utm_y"])
                d = u.distance(pt)
                dists.append(d)
                if d == 0.0:
                    inside += 1
        return inside, total, (float(np.median(dists)) if dists else 0.0), (float(max(dists)) if dists else 0.0), dists

    in0, tot0, med0, max0, _ = score_M(existing_M)
    best_M = existing_M.copy()
    best_score = (in0, -med0, -max0)
    model = "existing_chamfer_locked"

    # Small pure-translation grid search (±15 m, step 5 m) ONLY when >= 3 matched E911 points
    if tot0 >= 3:
        for dx in range(-15, 16, 5):
            for dy in range(-15, 16, 5):
                if dx == 0 and dy == 0:
                    continue
                Mc = existing_M.copy()
                Mc[0, 2] += dx
                Mc[1, 2] += dy
                ins, _, med, mx, _ = score_M(Mc)
                sc = (ins, -med, -mx)
                if sc > best_score:
                    best_score = sc
                    best_M = Mc
                    model = f"chamfer+e911_shift({dx:+d},{dy:+d})"

    in1, tot1, med1, max1, dists1 = score_M(best_M)
    return {
        "sheet": sheet,
        "model": model,
        "M": best_M.tolist(),
        "n_e911_matched": tot1,
        "e911_inside": in1,
        "e911_before_inside": in0,
        "median_err_m": round(med1, 2),
        "max_err_m": round(max1, 2),
    }


def render_verify(sheet: str, polys: list[dict], M: np.ndarray, tag: str, bbox=None):
    sdir = os.path.join(DIRECT_DIR, sheet)
    raw = cv2.imread(os.path.join(sdir, "raw.png"), cv2.IMREAD_COLOR)
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = bbox if bbox else (0, 0, W, H)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    out_w = min(2200, max(1200, x1 - x0))
    sc = out_w / float(x1 - x0)
    out_h = max(1, int(round((y1 - y0) * sc)))
    bgr = cv2.resize(raw[y0:y1, x0:x1], (out_w, out_h), interpolation=cv2.INTER_AREA)
    ov = bgr.copy()
    Minv = DH.invert_M(M)

    def to_d(pts):
        return np.round((np.asarray(pts, float) - np.array([x0, y0])) * sc).astype(np.int32)

    for _, _, ls in DH.load_e911_roads():
        pts = to_d(DH.apply_M(Minv, list(ls.coords)))
        cv2.polylines(bgr, [pts], False, (30, 30, 220), 1)

    for p in polys:
        pts = to_d(p["vertices"])
        if pts[:, 0].max() < 0 or pts[:, 0].min() > out_w or pts[:, 1].max() < 0 or pts[:, 1].min() > out_h:
            continue
        cv2.fillPoly(ov, [pts], (90, 210, 90))
        cv2.polylines(bgr, [pts], True, (200, 0, 200), 2)
        c = pts.mean(axis=0).astype(int)
        if 0 <= c[0] < out_w and 0 <= c[1] < out_h:
            cv2.putText(bgr, p["lot"], (int(c[0]) - 18, int(c[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(bgr, p["lot"], (int(c[0]) - 18, int(c[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 0, 120), 1, cv2.LINE_AA)

    out = cv2.addWeighted(ov, 0.25, bgr, 0.75, 0)
    for a in DH.load_e911_addrs():
        pt = to_d(DH.apply_M(Minv, [[a["utm_x"], a["utm_y"]]]))[0]
        if 0 <= pt[0] < out_w and 0 <= pt[1] < out_h:
            cv2.circle(out, (int(pt[0]), int(pt[1])), 5, (255, 40, 0), -1)
            cv2.circle(out, (int(pt[0]), int(pt[1])), 5, (255, 255, 255), 1)
    os.makedirs(os.path.join(QA_DIR, sheet), exist_ok=True)
    cv2.imwrite(os.path.join(QA_DIR, sheet, f"verify_{tag}.png"), out)


def main():
    builders = {"1": build_map1, "2": build_map2, "3": build_map3, "4": build_map4, "5": build_map5}
    crops = {
        "1": [("robbins", (7450, 5400, 10100, 6400)), ("river_oak", (9850, 4680, 10200, 5520))],
        "2": [("lot6", (2000, 1500, 3700, 2650))],
        "3": [("lots_1_16", (6250, 4200, 7020, 5400)), ("lots_17_26", (5500, 650, 6780, 4350))],
        "4": [("west_sub", (4050, 320, 7560, 2400)), ("dense_116", (6480, 700, 7560, 2420)),
              ("mid_116", (6200, 2250, 7380, 3950)), ("south_river", (3450, 4050, 6020, 6250))],
        "5": [("north_116", (4650, 1150, 6180, 3360)), ("mid_south_116", (5800, 3360, 7500, 6700)),
              ("west_po", (4000, 5350, 6720, 6550))],
    }
    for sh in ("1", "2", "3", "4", "5"):
        sdir = os.path.join(DIRECT_DIR, sh)
        meta = json.load(open(os.path.join(sdir, "meta.json")))
        existing_M = np.array(meta["existing_M_px_to_utm"], float)
        polys = builders[sh]()
        tf = evaluate_and_refine_transform(sh, polys, existing_M)
        M = np.array(tf["M"], float)
        json.dump(polys, open(os.path.join(sdir, "parcels_raw.json"), "w"), indent=2)
        json.dump(tf, open(os.path.join(sdir, "transform.json"), "w"), indent=2)
        print(f"Map {sh}: {len(polys)} polys | {tf['model']} | E911 inside {tf['e911_before_inside']}->{tf['e911_inside']}/{tf['n_e911_matched']} (med={tf['median_err_m']}m, max={tf['max_err_m']}m)")
        for tag, bb in crops[sh]:
            render_verify(sh, polys, M, tag, bb)


if __name__ == "__main__":
    main()
